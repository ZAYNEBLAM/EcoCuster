import os
import csv

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    IntegerType,
    DoubleType
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = "/app/data/parquet_clean/vm_telemetry.parquet"

OUTPUT_PATH = "/app/data/parquet_clean/vm_hourly.parquet"

CATALOG_DIR = "/app/data/catalogs"
PRICING_CSV = os.path.join(CATALOG_DIR, "pricing_catalog.csv")
TAGS_CSV = os.path.join(CATALOG_DIR, "vm_tags.csv")

# PostgreSQL configuration
DB_HOST = os.getenv("POSTGRES_HOST", "EcoCluster_postgres")
DB_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
DB_NAME = os.getenv("POSTGRES_DB", "finops_db")
DB_USER = os.getenv("POSTGRES_USER", "finops")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")

# ============================================================
# 2. START SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("EcoCluster-Phase3-Enrichment")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# 3. CLASSIFY CLOUD INSTANCE TYPE
# ============================================================

def classify_instance_type(vcpu, mem_gb):

    vcpu = int(vcpu or 1)
    mem_gb = float(mem_gb or 1.0)

    if vcpu <= 1 and mem_gb <= 2:
        return "t3.small"

    elif vcpu <= 2 and mem_gb <= 4:
        return "t3.medium"

    elif vcpu <= 2 and mem_gb <= 8:
        return "m5.large"

    elif vcpu <= 4 and mem_gb <= 16:
        return "m5.xlarge"

    elif vcpu <= 8 and mem_gb <= 32:
        return "m5.2xlarge"

    elif vcpu <= 16 and mem_gb <= 64:
        return "r5.4xlarge"

    else:
        return "c5.9xlarge"


# ============================================================
# 4. INFER BUSINESS METADATA
# ============================================================

def infer_metadata(row):

    vm_id = row["vm_id"]
    source = row["dataset_source"]

    vcpu = int(row["vcpu_count"] or 1)
    mem_gb = float(row["mem_gb"] or 1.0)

    cpu_avg = float(row["vm_cpu_avg"] or 0.0)
    cpu_p95 = float(row["vm_cpu_p95"] or 0.0)
    cpu_max = float(row["vm_cpu_max"] or 0.0)

    mem_avg = float(row["vm_mem_avg"] or 0.0)
    mem_p95 = float(row["vm_mem_p95"] or 0.0)

    net_avg = float(row["vm_net_avg_mb"] or 0.0)

    # Hardware and pricing
    instance_type = classify_instance_type(vcpu, mem_gb)

    hourly_price = round(
        vcpu * 0.04 + mem_gb * 0.005,
        4
    )

    # Behavioral ratios
    mem_per_vcpu = mem_gb / max(vcpu, 1)

    burst_ratio = cpu_p95 / max(cpu_avg, 0.5)

    # Workload role
    if (
        cpu_p95 < 5.0
        and mem_p95 < 15.0
        and net_avg < 1.0
    ):
        role = "idle-standby"

    elif net_avg >= 5.0:
        role = "web-api-server"

    elif cpu_max >= 40.0 and burst_ratio >= 2.5:
        role = "batch-compute"

    elif mem_per_vcpu >= 4.0 or mem_p95 >= 35.0:
        role = "database-cache"

    else:
        role = "app-worker"

    # Environment
    if source == "bitbrains_fast":
        env = "prod"

    elif source == "bitbrains_rnd":
        env = (
            "test"
            if burst_ratio >= 2.5 or cpu_avg < 2.0
            else "dev"
        )

    elif source == "materna":
        env = (
            "prod"
            if (
                cpu_avg >= 3.0
                or mem_avg >= 20.0
                or net_avg >= 2.0
            )
            else "staging"
        )

    else:
        raise ValueError(f"Unknown dataset source: {source}")

    # Owner
    if source == "bitbrains_fast":

        owner = (
            "bitbrains-fin-compute"
            if role in ("batch-compute", "app-worker")
            else "bitbrains-fin-storage"
        )

    elif source == "bitbrains_rnd":
        owner = "bitbrains-rnd-lab"

    else:
        owner = (
            "materna-net-services"
            if role == "web-api-server"
            else "materna-gov-core"
        )

    return {
        "vm_id": vm_id,
        "owner": owner,
        "env": env,
        "role": role,
        "instance_type": instance_type,
        "vcpu_count": vcpu,
        "mem_gb": mem_gb,
        "hourly_price": hourly_price
    }


# ============================================================
# 5. MAIN PIPELINE
# ============================================================

try:

    print("\n========== PHASE 3 STARTED ==========\n")

    # --------------------------------------------------------
    # STEP 1: Read Phase 2 Silver data
    # --------------------------------------------------------

    print("STEP 1: Reading Silver Parquet...")

    df = spark.read.parquet(INPUT_PATH)

    print("Input rows:", df.count())
    print("Distinct VMs:", df.select("vm_id").distinct().count())

    # --------------------------------------------------------
    # STEP 2: Profile each VM
    # --------------------------------------------------------

    print("\nSTEP 2: Profiling VM behavior...")

    df_profiles = (
        df.groupBy("vm_id", "dataset_source")
        .agg(
            F.max("vcpu_count").alias("vcpu_count"),
            F.max("mem_gb").alias("mem_gb"),

            F.avg("cpu_usage_pct").alias("vm_cpu_avg"),
            F.percentile_approx(
                "cpu_usage_pct", 0.95
            ).alias("vm_cpu_p95"),
            F.max("cpu_usage_pct").alias("vm_cpu_max"),

            F.avg("mem_usage_pct").alias("vm_mem_avg"),
            F.percentile_approx(
                "mem_usage_pct", 0.95
            ).alias("vm_mem_p95"),

            F.avg(
                F.col("net_in_mb") + F.col("net_out_mb")
            ).alias("vm_net_avg_mb")
        )
    )

    print("VM profiles:", df_profiles.count())

    # --------------------------------------------------------
    # STEP 3: Infer metadata for each VM
    # --------------------------------------------------------

    print("\nSTEP 3: Inferring VM metadata...")

    profile_rows = df_profiles.collect()

    tags_rows = [
        infer_metadata(row)
        for row in profile_rows
    ]

    tags_schema = StructType([
        StructField("vm_id", StringType(), False),
        StructField("owner", StringType(), True),
        StructField("env", StringType(), True),
        StructField("role", StringType(), True),
        StructField("instance_type", StringType(), True),
        StructField("vcpu_count", IntegerType(), True),
        StructField("mem_gb", DoubleType(), True),
        StructField("hourly_price", DoubleType(), True)
    ])

    df_tags = spark.createDataFrame(
        [
            (
                r["vm_id"],
                r["owner"],
                r["env"],
                r["role"],
                r["instance_type"],
                r["vcpu_count"],
                r["mem_gb"],
                r["hourly_price"]
            )
            for r in tags_rows
        ],
        schema=tags_schema
    )

    print("\nInferred VM Classifications:")

    df_tags.orderBy("vm_id").show(
        100,
        truncate=False
    )

    # --------------------------------------------------------
    # STEP 4: Generate pricing_catalog.csv
    # --------------------------------------------------------

    print("\nSTEP 4: Generating pricing catalog...")

    os.makedirs(CATALOG_DIR, exist_ok=True)

    pricing_rows = sorted({
        (
            r["instance_type"],
            r["vcpu_count"],
            r["mem_gb"],
            r["hourly_price"]
        )
        for r in tags_rows
    })

    with open(
        PRICING_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "instance_type",
            "vcpu_count",
            "mem_gb",
            "hourly_price"
        ])

        writer.writerows(pricing_rows)

    print("Pricing catalog saved:", PRICING_CSV)
    print("Distinct pricing configurations:", len(pricing_rows))

    # --------------------------------------------------------
    # STEP 5: Generate vm_tags.csv
    # --------------------------------------------------------

    print("\nSTEP 5: Generating VM tags catalog...")

    with open(
        TAGS_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "vm_id",
                "owner",
                "env",
                "role",
                "instance_type",
                "vcpu_count",
                "mem_gb",
                "hourly_price"
            ]
        )

        writer.writeheader()
        writer.writerows(tags_rows)

    print("VM tags saved:", TAGS_CSV)
    print("Classified VMs:", len(tags_rows))

    print("\nRole distribution:")

    df_tags.groupBy("role").count().orderBy(
        "role"
    ).show(truncate=False)

    # --------------------------------------------------------
    # STEP 6: Calculate VM lifecycle
    # --------------------------------------------------------

    print("\nSTEP 6: Calculating VM lifecycle...")

    df_lifecycle = (
        df.groupBy("vm_id")
        .agg(
            F.min("timestamp").alias("created_at"),
            F.max("timestamp").alias("deleted_at")
        )
    )

    # --------------------------------------------------------
    # STEP 7: Aggregate telemetry by hour
    # --------------------------------------------------------

    print("\nSTEP 7: Aggregating telemetry hourly...")

    df_hourly = (
        df.withColumn(
            "hour_timestamp",
            F.date_trunc("hour", F.col("timestamp"))
        )
        .groupBy("vm_id", "hour_timestamp")
        .agg(
            F.round(
                F.avg("cpu_usage_pct"), 2
            ).alias("cpu_avg"),

            F.round(
                F.max("cpu_usage_pct"), 2
            ).alias("cpu_max"),

            F.round(
                F.percentile_approx(
                    "cpu_usage_pct", 0.95
                ), 2
            ).alias("cpu_p95"),

            F.round(
                F.avg("mem_usage_pct"), 2
            ).alias("mem_avg"),

            F.round(
                F.percentile_approx(
                    "mem_usage_pct", 0.95
                ), 2
            ).alias("mem_p95"),

            F.round(
                F.sum("net_in_mb"), 2
            ).alias("net_in_mb"),

            F.round(
                F.sum("net_out_mb"), 2
            ).alias("net_out_mb")
        )
        .withColumn(
            "is_idle",
            (
                (F.col("cpu_avg") < 5.0)
                & (F.col("mem_avg") < 10.0)
                & (
                    F.col("net_in_mb")
                    + F.col("net_out_mb") < 5.0
                )
            )
        )
        .join(
            F.broadcast(df_tags),
            on="vm_id",
            how="inner"
        )
        .join(
            F.broadcast(df_lifecycle),
            on="vm_id",
            how="inner"
        )
    )

    # Explicit final column order
    final_columns = [
        "vm_id",
        "hour_timestamp",
        "cpu_avg",
        "cpu_max",
        "cpu_p95",
        "mem_avg",
        "mem_p95",
        "net_in_mb",
        "net_out_mb",
        "is_idle",
        "instance_type",
        "vcpu_count",
        "mem_gb",
        "hourly_price",
        "owner",
        "env",
        "role",
        "created_at",
        "deleted_at"
    ]

    df_hourly = df_hourly.select(*final_columns)

    hourly_count = df_hourly.count()

    print("Hourly rows generated:", hourly_count)

    # --------------------------------------------------------
    # STEP 8: Save Gold Parquet
    # --------------------------------------------------------

    print("\nSTEP 8: Saving Gold Parquet...")

    (
        df_hourly.write
        .mode("overwrite")
        .parquet(OUTPUT_PATH)
    )

    print("Gold Parquet saved:", OUTPUT_PATH)

    # --------------------------------------------------------
    # STEP 9: Load data into PostgreSQL
    # --------------------------------------------------------

    print("\nSTEP 9: Loading data into PostgreSQL...")

    if not DB_PASSWORD:
        raise RuntimeError(
            "POSTGRES_PASSWORD is missing. "
            "Pass the PostgreSQL password using docker exec -e."
        )

    import psycopg2
    from psycopg2.extras import execute_values

    conn = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD
    )

    cur = conn.cursor()

    # Automatic schema migration
    cur.execute("""
        ALTER TABLE vm_hourly
        ADD COLUMN IF NOT EXISTS instance_type VARCHAR(64);
    """)

    cur.execute("""
        ALTER TABLE vm_hourly
        ALTER COLUMN role TYPE VARCHAR(64);
    """)

    # Prepare rows in the exact insertion order
    values = [
        tuple(row[column] for column in final_columns)
        for row in df_hourly.toLocalIterator()
    ]

    insert_sql = """
        INSERT INTO vm_hourly (
            vm_id,
            hour_timestamp,
            cpu_avg,
            cpu_max,
            cpu_p95,
            mem_avg,
            mem_p95,
            net_in_mb,
            net_out_mb,
            is_idle,
            instance_type,
            vcpu_count,
            mem_gb,
            hourly_price,
            owner,
            env,
            role,
            created_at,
            deleted_at
        )
        VALUES %s
    """

    print("Rows ready for PostgreSQL:", len(values))

    # Replace old results only after the new Parquet was saved
    cur.execute("TRUNCATE TABLE vm_hourly;")

    execute_values(
        cur,
        insert_sql,
        values,
        page_size=2000
    )

    conn.commit()

    print("\nSuccessfully loaded PostgreSQL!")
    print("Inserted rows:", len(values))

    cur.close()
    conn.close()

    # --------------------------------------------------------
    # STEP 10: Final summary
    # --------------------------------------------------------

    print("\n========== PHASE 3 COMPLETED ==========")

    print("Input telemetry rows:", df.count())
    print("VMs classified:", len(tags_rows))
    print("Pricing configurations:", len(pricing_rows))
    print("Hourly rows:", hourly_count)

    print("\nGenerated files:")
    print(PRICING_CSV)
    print(TAGS_CSV)
    print(OUTPUT_PATH)

    print("\nPostgreSQL table: finops_db.public.vm_hourly")

    print("\n=======================================\n")

finally:
    spark.stop()