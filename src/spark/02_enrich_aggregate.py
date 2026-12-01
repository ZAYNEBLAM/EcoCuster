
import os
import csv
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType,
    IntegerType, DoubleType
)

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = "/app/data/parquet_clean/vm_telemetry.parquet"
OUTPUT_PATH = "/app/data/parquet_clean/vm_hourly.parquet"
CATALOG_DIR = "/app/data/catalogs"

DB_HOST = "EcoCluster_postgres"
DB_PORT = 5432
DB_NAME = "finops_db"
DB_USER = "finops"
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")

if not DB_PASSWORD:
    raise ValueError("POSTGRES_PASSWORD n'est pas définie.")

os.makedirs(CATALOG_DIR, exist_ok=True)

spark = (
    SparkSession.builder
    .appName("EcoCluster-Phase3-Enrichment")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


def log(message):
    print(f"\n{'=' * 65}\n{message}\n{'=' * 65}", flush=True)


# ============================================================
# 1. LECTURE DES DONNEES DE LA PHASE 2
# ============================================================

log("STEP 1 - Lecture des données nettoyées")

df = spark.read.parquet(INPUT_PATH)

required_columns = [
    "vm_id", "timestamp", "cpu_usage_pct", "mem_usage_pct",
    "net_in_mb", "net_out_mb", "vcpu_count", "mem_gb",
    "dataset_source"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Colonnes manquantes : {missing}")

df = df.select(*required_columns)

total_rows = df.count()
total_vms = df.select("vm_id").distinct().count()

print(f"Nombre de lignes : {total_rows}", flush=True)
print(f"Nombre de VM : {total_vms}", flush=True)


# ============================================================
# 2. PROFILAGE DES MACHINES VIRTUELLES
# ============================================================

log("STEP 2 - Profilage comportemental des VM")

profiles = (
    df.groupBy("vm_id", "dataset_source")
    .agg(
        F.max("vcpu_count").alias("vcpu_count"),
        F.max("mem_gb").alias("mem_gb"),
        F.avg("cpu_usage_pct").alias("cpu_avg"),
        F.expr("percentile_approx(cpu_usage_pct, 0.95)").alias("cpu_p95"),
        F.max("cpu_usage_pct").alias("cpu_max"),
        F.avg("mem_usage_pct").alias("mem_avg"),
        F.expr("percentile_approx(mem_usage_pct, 0.95)").alias("mem_p95"),
        F.avg(F.col("net_in_mb") + F.col("net_out_mb")).alias("net_avg_mb")
    )
)

profile_rows = profiles.collect()

print(f"VM profilées : {len(profile_rows)}", flush=True)


# ============================================================
# 3. CLASSIFICATION ET ENRICHISSEMENT DES VM
# ============================================================

log("STEP 3 - Classification des VM et attribution des métadonnées")


def infer_instance_type(vcpu, mem):
    if vcpu <= 1 and mem <= 2:
        return "t3.small"
    elif vcpu <= 2 and mem <= 4:
        return "t3.medium"
    elif vcpu <= 2 and mem <= 8:
        return "m5.large"
    elif vcpu <= 4 and mem <= 16:
        return "m5.xlarge"
    elif vcpu <= 8 and mem <= 32:
        return "m5.2xlarge"
    elif vcpu <= 16 and mem <= 64:
        return "r5.4xlarge"
    else:
        return "c5.9xlarge"


def infer_metadata(row):
    vm_id = row["vm_id"]
    source = row["dataset_source"]

    vcpu = max(int(row["vcpu_count"] or 1), 1)
    mem = float(row["mem_gb"] or 0)

    cpu_avg = float(row["cpu_avg"] or 0)
    cpu_p95 = float(row["cpu_p95"] or 0)
    cpu_max = float(row["cpu_max"] or 0)

    mem_avg = float(row["mem_avg"] or 0)
    mem_p95 = float(row["mem_p95"] or 0)
    net_avg = float(row["net_avg_mb"] or 0)

    burst_ratio = cpu_p95 / max(cpu_avg, 0.5)
    mem_per_vcpu = mem / vcpu

    # Type d'instance
    instance_type = infer_instance_type(vcpu, mem)

    # Prix horaire estimé
    hourly_price = round(vcpu * 0.04 + mem * 0.005, 4)

    # Rôle comportemental
    if cpu_p95 < 5 and mem_p95 < 15 and net_avg < 1:
        role = "idle-standby"
    elif net_avg >= 5:
        role = "web-api-server"
    elif cpu_max >= 40 and burst_ratio >= 2.5:
        role = "batch-compute"
    elif mem_per_vcpu >= 4 or mem_p95 >= 35:
        role = "database-cache"
    else:
        role = "app-worker"

    # Environnement
    if source == "bitbrains_fast":
        env = "prod"
    elif source == "bitbrains_rnd":
        if burst_ratio >= 2.5 or cpu_avg < 2:
            env = "test"
        else:
            env = "dev"
    elif source == "materna":
        if cpu_avg >= 3 or mem_avg >= 20 or net_avg >= 2:
            env = "prod"
        else:
            env = "staging"
    else:
        env = "unknown"

    # Propriétaire
    if source == "bitbrains_fast":
        if role in ("batch-compute", "app-worker"):
            owner = "bitbrains-fin-compute"
        else:
            owner = "bitbrains-fin-storage"
    elif source == "bitbrains_rnd":
        owner = "bitbrains-rnd-lab"
    elif source == "materna":
        if role == "web-api-server":
            owner = "materna-net-services"
        else:
            owner = "materna-gov-core"
    else:
        owner = "unknown"

    return {
        "vm_id": vm_id,
        "owner": owner,
        "env": env,
        "role": role,
        "instance_type": instance_type,
        "vcpu_count": vcpu,
        "mem_gb": mem,
        "hourly_price": hourly_price
    }


tags = [infer_metadata(row) for row in profile_rows]

tag_schema = StructType([
    StructField("vm_id", StringType(), False),
    StructField("owner", StringType(), True),
    StructField("env", StringType(), True),
    StructField("role", StringType(), True),
    StructField("instance_type", StringType(), True),
    StructField("vcpu_count", IntegerType(), True),
    StructField("mem_gb", DoubleType(), True),
    StructField("hourly_price", DoubleType(), True)
])

df_tags = spark.createDataFrame(tags, schema=tag_schema)


# ============================================================
# 4. GENERATION DES CATALOGUES CSV
# ============================================================

log("STEP 4 - Création des catalogues CSV")

tags_path = os.path.join(CATALOG_DIR, "vm_tags.csv")
pricing_path = os.path.join(CATALOG_DIR, "pricing_catalog.csv")

tag_columns = [
    "vm_id", "owner", "env", "role",
    "instance_type", "vcpu_count", "mem_gb", "hourly_price"
]

with open(tags_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=tag_columns)
    writer.writeheader()
    writer.writerows(tags)

pricing_columns = [
    "instance_type", "vcpu_count", "mem_gb", "hourly_price"
]

pricing_catalog = {}

for tag in tags:
    key = (tag["instance_type"], tag["vcpu_count"], tag["mem_gb"])
    pricing_catalog[key] = {
        "instance_type": tag["instance_type"],
        "vcpu_count": tag["vcpu_count"],
        "mem_gb": tag["mem_gb"],
        "hourly_price": tag["hourly_price"]
    }

with open(pricing_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=pricing_columns)
    writer.writeheader()
    writer.writerows(pricing_catalog.values())

print(f"Catalogue VM : {tags_path}", flush=True)
print(f"Catalogue prix : {pricing_path}", flush=True)


# ============================================================
# 5. CYCLE DE VIE DES VM
# ============================================================

log("STEP 5 - Calcul du cycle de vie des VM")

df_lifecycle = (
    df.groupBy("vm_id")
    .agg(
        F.min("timestamp").alias("created_at"),
        F.max("timestamp").alias("deleted_at")
    )
)


# ============================================================
# 6. AGRÉGATION HORAIRE
# ============================================================

log("STEP 6 - Agrégation des métriques par heure")

df_hourly = (
    df.withColumn(
        "hour_timestamp",
        F.date_trunc("hour", F.col("timestamp"))
    )
    .groupBy("vm_id", "hour_timestamp")
    .agg(
        F.round(F.avg("cpu_usage_pct"), 2).alias("cpu_avg"),
        F.round(F.max("cpu_usage_pct"), 2).alias("cpu_max"),
        F.round(
            F.expr("percentile_approx(cpu_usage_pct, 0.95)"), 2
        ).alias("cpu_p95"),
        F.round(F.avg("mem_usage_pct"), 2).alias("mem_avg"),
        F.round(
            F.expr("percentile_approx(mem_usage_pct, 0.95)"), 2
        ).alias("mem_p95"),
        F.round(F.sum("net_in_mb"), 2).alias("net_in_mb"),
        F.round(F.sum("net_out_mb"), 2).alias("net_out_mb")
    )
    .withColumn(
        "is_idle",
        (F.col("cpu_avg") < 5) &
        (F.col("mem_avg") < 10) &
        ((F.col("net_in_mb") + F.col("net_out_mb")) < 5)
    )
)


# ============================================================
# 7. ENRICHISSEMENT FINAL ET EXPORT PARQUET
# ============================================================

log("STEP 7 - Enrichissement final et export Parquet")

df_final = (
    df_hourly
    .join(df_tags, on="vm_id", how="left")
    .join(df_lifecycle, on="vm_id", how="left")
)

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

df_final = df_final.select(*final_columns)

df_final.write.mode("overwrite").parquet(OUTPUT_PATH)

hourly_count = df_final.count()

print(f"Nombre de lignes horaires : {hourly_count}", flush=True)
print(f"Fichier Parquet créé : {OUTPUT_PATH}", flush=True)


# ============================================================
# 8. CHARGEMENT DANS POSTGRESQL
# ============================================================

log("STEP 8 - Chargement des données dans PostgreSQL")

import psycopg2
from psycopg2.extras import execute_values

connection = None

insert_columns = final_columns

insert_sql = """
INSERT INTO vm_hourly (
    vm_id, hour_timestamp,
    cpu_avg, cpu_max, cpu_p95,
    mem_avg, mem_p95,
    net_in_mb, net_out_mb,
    is_idle, instance_type,
    vcpu_count, mem_gb, hourly_price,
    owner, env, role,
    created_at, deleted_at
) VALUES %s
"""

try:
    connection = psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD
    )

    cursor = connection.cursor()

    cursor.execute("""
        ALTER TABLE vm_hourly
        ADD COLUMN IF NOT EXISTS instance_type VARCHAR(64)
    """)

    cursor.execute("""
        ALTER TABLE vm_hourly
        ALTER COLUMN role TYPE VARCHAR(64)
    """)

    cursor.execute("TRUNCATE TABLE vm_hourly")

    batch = []
    inserted = 0

    for row in df_final.select(*insert_columns).toLocalIterator():
        batch.append(tuple(row[column] for column in insert_columns))

        if len(batch) >= 2000:
            execute_values(cursor, insert_sql, batch, page_size=2000)
            inserted += len(batch)
            print(f"Lignes insérées : {inserted}", flush=True)
            batch = []

    if batch:
        execute_values(cursor, insert_sql, batch, page_size=2000)
        inserted += len(batch)

    connection.commit()
    cursor.close()

    print(f"Total inséré dans PostgreSQL : {inserted}", flush=True)

except Exception:
    if connection:
        connection.rollback()
    raise

finally:
    if connection:
        connection.close()


# ============================================================
# 9. VERIFICATION FINALE
# ============================================================

log("STEP 9 - Résumé de la Phase 3")

print(f"Lignes initiales : {total_rows}", flush=True)
print(f"VM traitées : {total_vms}", flush=True)
print(f"Lignes horaires : {hourly_count}", flush=True)
print(f"Tags générés : {len(tags)}", flush=True)
print("Catalogues CSV créés.", flush=True)
print("Parquet horaire créé.", flush=True)
print("Données chargées dans PostgreSQL.", flush=True)

log("PHASE 3 COMPLETED")

spark.stop()
