
# ==========================================
# PHASE 2: INGESTION AND NORMALIZATION
# EcoCluster Project
# ==========================================

# 1. Import libraries

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# 2. Initialize Spark

spark = (
    SparkSession.builder
    .appName("EcoCluster_Phase2_Ingestion")
    .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

print("Spark session initialized successfully!")

def clean_num(col_name):
    cleaned = F.regexp_replace(
        F.col(col_name).cast("string"),
        r"\s",
        ""
    )

    cleaned = F.regexp_replace(cleaned, '"', "")
    cleaned = F.regexp_replace(cleaned, ",", ".")

    return F.coalesce(
        cleaned.cast("double"),
        F.lit(0.0)
    )


# ==========================================
# 3. INSPECT THE RAW DATASETS
# ==========================================

datasets = {
    "BITBRAINS FAST": "/app/data/raw/bitbrains",
    "BITBRAINS RND": "/app/data/raw/bitbrains_rnd",
    "MATERNA": "/app/data/raw/materna"
}

for dataset_name, folder_path in datasets.items():

    print("\n" + "=" * 60)
    print(f"DATASET: {dataset_name}")
    print("=" * 60)

    df = (
        spark.read
        .option("header", True)
        .option("sep", ";")
        .option("inferSchema", False)
        .csv(folder_path)
    )

    # Remove tabs, spaces and quotes from column names
    for old_name in df.columns:
        new_name = old_name.strip().replace("\t", "").strip('"')

        if old_name != new_name:
            df = df.withColumnRenamed(old_name, new_name)
    
    print("\nFirst 5 rows:")
    df.show(5, truncate=False)


    print("\nColumns:")
    print(df.columns)

    print("\nSchema:")
    df.printSchema()

    print("\nFirst 3 rows:")
    df.show(3, truncate=False)



# ==========================================
# 4. TRANSFORM BITBRAINS FAST
# ==========================================

print("\nStarting BITBRAINS FAST transformation...")

df_fast = (
    spark.read
    .option("header", True)
    .option("sep", ";")
    .option("inferSchema", False)
    .csv("/app/data/raw/bitbrains/*.csv")
    .withColumn("source_file", F.input_file_name())
)

# Clean column names
for old_name in df_fast.columns:
    new_name = old_name.strip().replace("\t", "").strip('"')
    new_name = " ".join(new_name.split())

    if old_name != new_name:
        df_fast = df_fast.withColumnRenamed(old_name, new_name)

# Standardize CPU usage column name
for col_name in df_fast.columns:
    if col_name.replace(" ", "").lower() == "cpuusage[%]":
        df_fast = df_fast.withColumnRenamed(col_name, "CPU usage [%]")

# Clean numeric columns
df_fast = (
    df_fast
    .withColumn("cpu_usage_pct", clean_num("CPU usage [%]"))
    .withColumn("vcpu_count", clean_num("CPU cores").cast("int"))
    .withColumn("mem_capacity_kb", clean_num("Memory capacity provisioned [KB]"))
    .withColumn("mem_used_kb", clean_num("Memory usage [KB]"))
    .withColumn("net_in_kbps", clean_num("Network received throughput [KB/s]"))
    .withColumn("net_out_kbps", clean_num("Network transmitted throughput [KB/s]"))
)
# Calculate memory usage percentage
df_fast = df_fast.withColumn(
    "mem_usage_pct",
    F.when(
        F.col("mem_capacity_kb") > 0,
        (F.col("mem_used_kb") / F.col("mem_capacity_kb")) * 100
    ).otherwise(0.0)
)
# Convert memory capacity from KB to GB
df_fast = df_fast.withColumn(
    "mem_gb",
    F.round(
        F.col("mem_capacity_kb") / (1024 * 1024),
        2
    )
)
# Convert network throughput from KB/s to MB per 5-minute interval
df_fast = (
    df_fast
    .withColumn(
        "net_in_mb",
        F.round((F.col("net_in_kbps") * 300) / 1024, 5)
    )
    .withColumn(
        "net_out_mb",
        F.round((F.col("net_out_kbps") * 300) / 1024, 5)
    )
)
# Convert Bitbrains timestamp to Unix seconds
df_fast = df_fast.withColumn(
    "raw_ts",
    clean_num("Timestamp [ms]").cast("long")
)
# Find the earliest timestamp in the FAST dataset
first_ts = df_fast.agg(
    F.min("raw_ts").alias("first_ts")
).first()["first_ts"]

# Align timestamps to 2026-03-01 00:00:00 UTC
df_fast = df_fast.withColumn(
    "aligned_epoch",
    F.col("raw_ts") - F.lit(first_ts) + F.lit(1772323200)
)

# Convert aligned Unix seconds into Spark timestamp
df_fast = df_fast.withColumn(
    "timestamp",
    F.to_timestamp(F.from_unixtime("aligned_epoch"))
)

# Extract original CSV filename
df_fast = df_fast.withColumn(
    "file_name",
    F.regexp_extract(
        F.col("source_file"),
        r"([^/]+)\.csv$",
        1
    )
)

# Create unique VM identifier
df_fast = df_fast.withColumn(
    "vm_id",
    F.concat(
        F.lit("bb_fast_"),
        F.col("file_name")
    )
)

# Add dataset source
df_fast = df_fast.withColumn(
    "dataset_source",
    F.lit("bitbrains_fast")
)

# Keep only the standardized columns required for the final dataset
df_fast = df_fast.select(
    "vm_id",
    "timestamp",
    "cpu_usage_pct",
    "mem_usage_pct",
    "net_in_mb",
    "net_out_mb",
    "vcpu_count",
    "mem_gb",
    "dataset_source"
)



#print("\n========== TRANSFORMATION CHECK ==========")
#print("BITBRAINS FAST numeric columns cleaned!")
#df_fast.select(
#    "cpu_usage_pct",
#    "vcpu_count",
#    "mem_capacity_kb",
#    "mem_used_kb",
#    "net_in_kbps",
#    "net_out_kbps"
#).show(5, truncate=False)
#
#print("========== END OF TRANSFORMATION CHECK ==========")

#print("\n========== MEMORY CALCULATION CHECK ==========")
#
#df_fast.select(
#    "cpu_usage_pct",
#    "mem_capacity_kb",
#    "mem_used_kb",
#    "mem_usage_pct"
#).show(5, truncate=False)
#
#print("========== END OF MEMORY CALCULATION CHECK ==========")


#print("\n========== MEMORY CONVERSION CHECK ==========")
#df_fast.select(
#    "mem_capacity_kb",
#    "mem_used_kb",
#    "mem_usage_pct",
#    "mem_gb"
#).show(5, truncate=False)

#print("========== END OF MEMORY CONVERSION CHECK ==========")

#print("\n========== NETWORK CONVERSION CHECK ==========")

#df_fast.select(
#    "net_in_kbps",
#    "net_in_mb",
#    "net_out_kbps",
#    "net_out_mb"
#).show(5, truncate=False)

#print("========== END OF NETWORK CONVERSION CHECK ==========")

#print("\n========== TIMESTAMP CONVERSION CHECK ==========")

#df_fast.select(
#    "Timestamp [ms]",
#    "raw_ts",
#    "aligned_epoch",
#    "timestamp"
#).show(10, truncate=False)

#print("========== END OF TIMESTAMP CHECK ==========")

#print("\n========== VM IDENTIFICATION CHECK ==========")

#df_fast.select(
#    "source_file",
#    "file_name",
#    "vm_id",
#    "dataset_source",
#    "timestamp"
#).show(15, truncate=False)

#print("\nVM count:")
#df_fast.select("vm_id").distinct().show(20, truncate=False)

#print("========== END OF VM IDENTIFICATION CHECK ==========")

print("\n========== FINAL BITBRAINS FAST CHECK ==========")

df_fast.printSchema()
df_fast.show(5, truncate=False)

print("Total FAST rows:", df_fast.count())
print("Total FAST VMs:", df_fast.select("vm_id").distinct().count())

print("========== END OF FAST CHECK ==========")

#*******************BITBRAINS RND********************
# ==========================================
# 5. TRANSFORM BITBRAINS RND
# ==========================================

print("\nStarting BITBRAINS RND transformation...")

df_rnd = (
    spark.read
    .option("header", True)
    .option("sep", ";")
    .option("inferSchema", False)
    .csv("/app/data/raw/bitbrains_rnd/*.csv")
    .withColumn("source_file", F.input_file_name())
)

# Clean column names
for old_name in df_rnd.columns:
    new_name = old_name.strip().replace("\t", "").strip('"')
    new_name = " ".join(new_name.split())

    if old_name != new_name:
        df_rnd = df_rnd.withColumnRenamed(old_name, new_name)

# Standardize CPU usage column name
for col_name in df_rnd.columns:
    if col_name.replace(" ", "").lower() == "cpuusage[%]":
        df_rnd = df_rnd.withColumnRenamed(
            col_name,
            "CPU usage [%]"
        )

# Clean numeric columns
df_rnd = (
    df_rnd
    .withColumn("cpu_usage_pct", clean_num("CPU usage [%]"))
    .withColumn("vcpu_count", clean_num("CPU cores").cast("int"))
    .withColumn("mem_capacity_kb", clean_num("Memory capacity provisioned [KB]"))
    .withColumn("mem_used_kb", clean_num("Memory usage [KB]"))
    .withColumn("net_in_kbps", clean_num("Network received throughput [KB/s]"))
    .withColumn("net_out_kbps", clean_num("Network transmitted throughput [KB/s]"))
)

#Calculate memory usage percentage
df_rnd = df_rnd.withColumn(
    "mem_usage_pct",
    F.when(
        F.col("mem_capacity_kb") > 0,
        (F.col("mem_used_kb") / F.col("mem_capacity_kb")) * 100
    ).otherwise(0.0)
)

#Convert memory capacity to GB
df_rnd = df_rnd.withColumn(
    "mem_gb",
    F.round(
        F.col("mem_capacity_kb") / (1024 * 1024),
        2
    )
)

#Convert network throughput from KB/s to MB per 5-minute interval
df_rnd = (
    df_rnd
    .withColumn(
        "net_in_mb",
        F.round((F.col("net_in_kbps") * 300) / 1024, 5)
    )
    .withColumn(
        "net_out_mb",
        F.round((F.col("net_out_kbps") * 300) / 1024, 5)
    )
)

# Convert Bitbrains timestamp to Unix seconds
df_rnd = df_rnd.withColumn(
    "raw_ts",
    clean_num("Timestamp [ms]").cast("long")
)

# Find earliest timestamp in the RND dataset
first_ts = df_rnd.agg(
    F.min("raw_ts").alias("first_ts")
).first()["first_ts"]

# Align timestamps to 2026-03-01 00:00:00 UTC
df_rnd = df_rnd.withColumn(
    "aligned_epoch",
    F.col("raw_ts") - F.lit(first_ts) + F.lit(1772323200)
)

# Convert to Spark timestamp
df_rnd = df_rnd.withColumn(
    "timestamp",
    F.to_timestamp(F.from_unixtime("aligned_epoch"))
)

# Extract original CSV filename
df_rnd = df_rnd.withColumn(
    "file_name",
    F.regexp_extract(
        F.col("source_file"),
        r"([^/]+)\.csv$",
        1
    )
)

# Create unique VM identifier
df_rnd = df_rnd.withColumn(
    "vm_id",
    F.concat(
        F.lit("bb_rnd_"),
        F.col("file_name")
    )
)

# Add dataset source
df_rnd = df_rnd.withColumn(
    "dataset_source",
    F.lit("bitbrains_rnd")
)

#Select the nine final columns
df_rnd = df_rnd.select(
    "vm_id",
    "timestamp",
    "cpu_usage_pct",
    "mem_usage_pct",
    "net_in_mb",
    "net_out_mb",
    "vcpu_count",
    "mem_gb",
    "dataset_source"
)


print("\n========== FINAL BITBRAINS RND CHECK ==========")

df_rnd.printSchema()
df_rnd.show(5, truncate=False)

print("Total RND rows:", df_rnd.count())
print("Total RND VMs:", df_rnd.select("vm_id").distinct().count())

print("RND VM IDs:")
df_rnd.select("vm_id").distinct().orderBy("vm_id").show(20, truncate=False)

print("========== END OF RND CHECK ==========")



#****************************MATERNA****************************

# ==========================================
# PHASE 2: MATERNA INGESTION AND NORMALIZATION
# ==========================================

print("\nStarting MATERNA transformation...")

df_mat = (
    spark.read
    .option("header", True)
    .option("sep", ";")
    .option("inferSchema", False)
    .csv("/app/data/raw/materna")
    .withColumn("source_file", F.input_file_name())
)
# 1. Clean column names
for old_name in df_mat.columns:
    new_name = old_name.strip().replace("\t", "").strip('"')
    new_name = " ".join(new_name.split())

    if old_name != new_name:
        df_mat = df_mat.withColumnRenamed(old_name, new_name)

# 2. Convert numeric columns
df_mat = (
    df_mat
    .withColumn(
        "cpu_usage_pct",
        clean_num("CPU usage [%]")
    )
    .withColumn(
        "vcpu_count",
        clean_num("CPU cores").cast("int")
    )
    .withColumn(
        "mem_usage_pct",
        clean_num("Memory usage [%]")
    )
    .withColumn(
        "mem_capacity_kb",
        clean_num("Memory capacity provisioned [KB]")
    )
    .withColumn(
        "net_in_kbps",
        clean_num("Network received throughput [KB/s]")
    )
    .withColumn(
        "net_out_kbps",
        clean_num("Network transmitted throughput [KB/s]")
    )
)

# 3. Convert memory capacity from KB to GB
df_mat = df_mat.withColumn(
    "mem_gb",
    F.round(
        F.col("mem_capacity_kb") / (1024 * 1024),
        2
    )
)

# 4. Convert network throughput to MB per 5-minute interval
df_mat = (
    df_mat
    .withColumn(
        "net_in_mb",
        F.round((F.col("net_in_kbps") * 300) / 1024, 5)
    )
    .withColumn(
        "net_out_mb",
        F.round((F.col("net_out_kbps") * 300) / 1024, 5)
    )
)

# 5. Convert Materna timestamp strings to Unix seconds
df_mat = df_mat.withColumn(
    "raw_ts",
    F.unix_timestamp(
        F.trim(F.col("Timestamp")),
        "dd.MM.yyyy HH:mm:ss"
    )
)

# 6. Align Materna timestamps to March 1, 2026
window_mat = Window.partitionBy(
    F.lit("materna")
)

df_mat = df_mat.withColumn(
    "first_ts",
    F.min("raw_ts").over(window_mat)
)

df_mat = df_mat.withColumn(
    "aligned_epoch",
    F.col("raw_ts") - F.col("first_ts") + F.lit(1772323200)
)

df_mat = df_mat.withColumn(
    "timestamp",
    F.to_timestamp(F.from_unixtime("aligned_epoch"))
)

# 7. Identify each VM from its original filename
df_mat = (
    df_mat
    .withColumn(
        "file_name",
        F.regexp_extract(
            F.col("source_file"),
            r"([^/]+)\.csv$",
            1
        )
    )
    .withColumn(
        "vm_id",
        F.concat(F.lit("mat_"), F.col("file_name"))
    )
    .withColumn(
        "dataset_source",
        F.lit("materna")
    )
)

# 8. Apply data-quality limits
df_mat = (
    df_mat
    .withColumn(
        "cpu_usage_pct",
        F.least(F.greatest(F.col("cpu_usage_pct"), F.lit(0.0)), F.lit(100.0))
    )
    .withColumn(
        "mem_usage_pct",
        F.least(F.greatest(F.col("mem_usage_pct"), F.lit(0.0)), F.lit(100.0))
    )
    .withColumn(
        "net_in_mb",
        F.greatest(F.col("net_in_mb"), F.lit(0.0))
    )
    .withColumn(
        "net_out_mb",
        F.greatest(F.col("net_out_mb"), F.lit(0.0))
    )
    .withColumn(
        "vcpu_count",
        F.greatest(F.col("vcpu_count"), F.lit(1))
    )
)

# 9. Keep exactly the required nine columns
df_mat = df_mat.select(
    "vm_id",
    "timestamp",
    "cpu_usage_pct",
    "mem_usage_pct",
    "net_in_mb",
    "net_out_mb",
    "vcpu_count",
    "mem_gb",
    "dataset_source"
)

print("\n========== FINAL MATERNA CHECK ==========")

df_mat.printSchema()

print("\nFirst 5 Materna rows:")
df_mat.show(5, truncate=False)

print("Total Materna rows:", df_mat.count())

print(
    "Total Materna VMs:",
    df_mat.select("vm_id").distinct().count()
)

print("\nMaterna VM IDs:")
df_mat.select("vm_id").distinct().orderBy("vm_id").show(20, truncate=False)

print("========== END OF MATERNA CHECK ==========")

# ==========================================
# APPLY FINAL DATA QUALITY RULES
# ==========================================

def apply_quality_rules(df):
    return (
        df
        .withColumn(
            "cpu_usage_pct",
            F.least(F.greatest(F.col("cpu_usage_pct"), F.lit(0.0)), F.lit(100.0))
        )
        .withColumn(
            "mem_usage_pct",
            F.least(F.greatest(F.col("mem_usage_pct"), F.lit(0.0)), F.lit(100.0))
        )
        .withColumn(
            "net_in_mb",
            F.greatest(F.col("net_in_mb"), F.lit(0.0))
        )
        .withColumn(
            "net_out_mb",
            F.greatest(F.col("net_out_mb"), F.lit(0.0))
        )
        .withColumn(
            "vcpu_count",
            F.greatest(F.col("vcpu_count"), F.lit(1))
        )
    )


df_fast = apply_quality_rules(df_fast)
df_rnd = apply_quality_rules(df_rnd)
df_mat = apply_quality_rules(df_mat)

print("Quality rules applied to all three datasets!")



# ==========================================
# COMBINE ALL DATASETS INTO ONE SILVER DATASET
# ==========================================

print("\nCombining all three datasets...")

df_silver = (
    df_fast
    .unionByName(df_rnd)
    .unionByName(df_mat)
)

print("All datasets successfully combined!")


# ==========================================
# FINAL SILVER DATASET CHECK
# ==========================================

print("\n========== FINAL SILVER DATASET CHECK ==========")

df_silver.printSchema()

print("\nFirst 10 rows:")
df_silver.show(10, truncate=False)

print("\nTotal rows:", df_silver.count())

print(
    "Total unique VMs:",
    df_silver.select("vm_id").distinct().count()
)

print("\nRows and VMs per dataset:")
df_silver.groupBy("dataset_source").agg(
    F.count("*").alias("total_rows"),
    F.countDistinct("vm_id").alias("total_vms")
).show(truncate=False)

print("========== END OF SILVER CHECK ==========")



# ==========================================
# DATA QUALITY VALIDATION
# ==========================================

print("\n========== DATA QUALITY VALIDATION ==========")

# Check missing values
df_silver.select(
    F.sum(F.col("vm_id").isNull().cast("int")).alias("null_vm_id"),
    F.sum(F.col("timestamp").isNull().cast("int")).alias("null_timestamp"),
    F.sum(F.col("cpu_usage_pct").isNull().cast("int")).alias("null_cpu"),
    F.sum(F.col("mem_usage_pct").isNull().cast("int")).alias("null_memory"),
    F.sum(F.col("net_in_mb").isNull().cast("int")).alias("null_net_in"),
    F.sum(F.col("net_out_mb").isNull().cast("int")).alias("null_net_out"),
    F.sum(F.col("vcpu_count").isNull().cast("int")).alias("null_vcpu"),
    F.sum(F.col("mem_gb").isNull().cast("int")).alias("null_mem_gb"),
    F.sum(F.col("dataset_source").isNull().cast("int")).alias("null_source")
).show()

# Check percentage limits
print("\nChecking CPU and memory percentages:")

df_silver.filter(
    (F.col("cpu_usage_pct") < 0) |
    (F.col("cpu_usage_pct") > 100) |
    (F.col("mem_usage_pct") < 0) |
    (F.col("mem_usage_pct") > 100)
).count()

print("Invalid percentage rows:",
      df_silver.filter(
          (F.col("cpu_usage_pct") < 0) |
          (F.col("cpu_usage_pct") > 100) |
          (F.col("mem_usage_pct") < 0) |
          (F.col("mem_usage_pct") > 100)
      ).count()
)

# Check negative network values
print("Negative network rows:",
      df_silver.filter(
          (F.col("net_in_mb") < 0) |
          (F.col("net_out_mb") < 0)
      ).count()
)

# Check invalid vCPU counts
print("Invalid vCPU rows:",
      df_silver.filter(F.col("vcpu_count") < 1).count()
)

print("========== END OF DATA QUALITY VALIDATION ==========")



# ==========================================
# SAVE THE FINAL SILVER DATASET AS PARQUET
# ==========================================

print("\nSaving Silver dataset as Parquet...")

output_path = "/app/data/parquet_clean/vm_telemetry.parquet"

(
    df_silver.write
    .mode("overwrite")
    .parquet(output_path)
)

print("Silver dataset successfully saved!")
print("Output location:", output_path)


# ==========================================
# VERIFY THE SAVED PARQUET DATASET
# ==========================================

print("\n========== PARQUET VERIFICATION ==========")

df_check = spark.read.parquet(output_path)
print("\n========== VM IDs IN SAVED PARQUET ==========")

df_check.select(
    "dataset_source",
    "vm_id"
).distinct().orderBy(
    "dataset_source",
    "vm_id"
).show(50, False)

print("=============================================")

print("Rows saved:", df_check.count())

print(
    "Unique VMs saved:",
    df_check.select("vm_id").distinct().count()
)

print("\nSaved dataset schema:")
df_check.printSchema()

print("\nFirst 5 saved rows:")
df_check.show(5, truncate=False)

print("========== END OF PARQUET VERIFICATION ==========")


# Stop Spark
spark.stop()
print("Spark session stopped.")


