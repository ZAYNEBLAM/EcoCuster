from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import os

spark = (
    SparkSession.builder
    .appName("EcoCluster_Phase2_Final_Verification")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

path = "/app/data/parquet_clean/vm_telemetry.parquet"

print("\n========== PHASE 2 FINAL VERIFICATION ==========\n")

# 1. Check that the output exists
print("1. OUTPUT FILE CHECK")

if not os.path.isdir(path):
    raise Exception("ERROR: Parquet output directory does not exist!")

files = os.listdir(path)
parquet_files = [f for f in files if f.endswith(".snappy.parquet")]

print("Output directory:", path)
print("Parquet part files:", len(parquet_files))
print("_SUCCESS exists:", "_SUCCESS" in files)

# 2. Read the saved Parquet dataset
df = spark.read.parquet(path)

print("\n2. SCHEMA CHECK")
df.printSchema()

expected_columns = [
    "vm_id", "timestamp", "cpu_usage_pct", "mem_usage_pct",
    "net_in_mb", "net_out_mb", "vcpu_count", "mem_gb",
    "dataset_source"
]

print("Actual columns:", df.columns)
print("Schema matches expected columns:", set(df.columns) == set(expected_columns))

# 3. Summary by dataset source
print("\n3. VERIFICATION SUMMARY BY DATASET SOURCE")

summary = (
    df.groupBy("dataset_source")
    .agg(
        F.count("*").alias("total_rows"),
        F.countDistinct("vm_id").alias("vm_count"),
        F.min("timestamp").alias("start_time"),
        F.max("timestamp").alias("end_time"),
        F.round(F.avg("cpu_usage_pct"), 2).alias("avg_cpu_pct"),
        F.round(F.avg("mem_usage_pct"), 2).alias("avg_mem_pct")
    )
    .orderBy("dataset_source")
)

summary.show(20, truncate=False)

# 4. Overall counts
print("\n4. OVERALL COUNTS")

print("Total rows:", df.count())
print("Unique VMs:", df.select("vm_id").distinct().count())

# 5. Data quality checks
print("\n5. DATA QUALITY CHECKS")

checks = df.agg(
    F.sum(F.when(F.col("vm_id").isNull(), 1).otherwise(0)).alias("null_vm_id"),
    F.sum(F.when(F.col("timestamp").isNull(), 1).otherwise(0)).alias("null_timestamp"),
    F.sum(F.when(F.col("dataset_source").isNull(), 1).otherwise(0)).alias("null_source"),
    F.sum(F.when(
        (F.col("cpu_usage_pct") < 0) | (F.col("cpu_usage_pct") > 100)
        | F.col("cpu_usage_pct").isNull(), 1
    ).otherwise(0)).alias("invalid_cpu"),
    F.sum(F.when(
        (F.col("mem_usage_pct") < 0) | (F.col("mem_usage_pct") > 100)
        | F.col("mem_usage_pct").isNull(), 1
    ).otherwise(0)).alias("invalid_memory"),
    F.sum(F.when(
        (F.col("net_in_mb") < 0) | (F.col("net_out_mb") < 0)
        | F.col("net_in_mb").isNull() | F.col("net_out_mb").isNull(), 1
    ).otherwise(0)).alias("invalid_network"),
    F.sum(F.when(
        (F.col("vcpu_count") < 1) | F.col("vcpu_count").isNull(), 1
    ).otherwise(0)).alias("invalid_vcpu")
)

checks.show(truncate=False)

# 6. VM count by source
print("\n6. VM DISTRIBUTION")

df.select("dataset_source", "vm_id").distinct() \
  .groupBy("dataset_source") \
  .count() \
  .orderBy("dataset_source") \
  .show(truncate=False)

print("\n========== VERIFICATION FINISHED ==========\n")

spark.stop()