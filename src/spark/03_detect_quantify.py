"""
EcoCluster - Phase 4: FinOps Rule Engine & Executive Cost Cube
Input : /app/data/parquet_clean/vm_hourly.parquet
Output: /app/data/parquet_clean/vm_findings.parquet
PostgreSQL: vm_findings, spike_alerts, savings_summary

The exported evaluate_finops_rules(row) function returns exactly 20 values.
finding_type is at tuple index 14, as required by Phase 5.
"""

import os
from typing import Any, Dict

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StringType, IntegerType, DoubleType, StructType, StructField
)

import psycopg2
from psycopg2.extras import execute_values


INPUT_PATH = "/app/data/parquet_clean/vm_hourly.parquet"
FINDINGS_PATH = "/app/data/parquet_clean/vm_findings.parquet"

# (next smaller instance type, reference hourly price in USD)
DOWNSIZE_LADDER = {
    "c5.9xlarge": ("r5.4xlarge", 0.48),
    "r5.4xlarge": ("m5.2xlarge", 0.32),
    "m5.2xlarge": ("m5.xlarge", 0.16),
    "m5.xlarge": ("m5.large", 0.10),
    "m5.large": ("t3.medium", 0.06),
    "t3.medium": ("t3.small", 0.045),
    "t3.small": ("t3.small", 0.045),
}

FINDINGS_COLUMNS = [
    "vm_id", "owner", "env", "role", "instance_type",
    "vcpu_count", "mem_gb", "hourly_price", "total_hours",
    "idle_pct", "weekday_idle_pct", "cpu_avg", "cpu_p95", "mem_p95",
    "finding_type", "recommended_instance", "recommendation",
    "total_spend_usd", "potential_savings_usd", "confidence"
]


def _get(row: Any, key: str, default=None):
    """Read a value from a dict, Spark Row, or other mapping-like object."""
    if hasattr(row, "asDict"):
        row = row.asDict(recursive=True)
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        return row[key]
    except Exception:
        return getattr(row, key, default)


def evaluate_finops_rules(row):
    """
    Apply the FinOps decision rules to one VM monthly summary.

    Accepts a dict or Spark Row and returns a 20-element tuple.
    Contract: tuple[14] is finding_type.
    """
    vm_id = str(_get(row, "vm_id", ""))
    owner = str(_get(row, "owner", "unknown"))
    env = str(_get(row, "env", "unknown"))
    role = str(_get(row, "role", "unknown"))
    instance_type = str(_get(row, "instance_type", "unknown"))

    vcpu_count = int(_get(row, "vcpu_count", 0) or 0)
    mem_gb = float(_get(row, "mem_gb", 0.0) or 0.0)
    hourly_price = float(_get(row, "hourly_price", 0.0) or 0.0)
    total_hours = int(_get(row, "total_hours", 0) or 0)

    idle_pct = float(_get(row, "idle_pct", 0.0) or 0.0)
    weekday_idle_pct = float(_get(row, "weekday_idle_pct", 0.0) or 0.0)
    cpu_avg = float(_get(row, "cpu_avg_30d", _get(row, "cpu_avg", 0.0)) or 0.0)
    cpu_p95 = float(_get(row, "cpu_p95_30d", _get(row, "cpu_p95", 0.0)) or 0.0)
    mem_p95 = float(_get(row, "mem_p95_30d", _get(row, "mem_p95", 0.0)) or 0.0)
    total_spend = float(_get(row, "total_spend_usd", 0.0) or 0.0)

    # Rule 1: Zombie detection. All four conditions must be true.
    if (
        idle_pct >= 90.0
        and weekday_idle_pct >= 90.0
        and cpu_p95 < 5.0
        and mem_p95 < 15.0
    ):
        finding_type = "ZOMBIE"
        recommended_instance = "TERMINATED"
        potential_savings = round(total_spend, 2)
        recommendation = (
            f"terminate: idle {idle_pct:.1f}% overall and "
            f"{weekday_idle_pct:.1f}% weekdays; CPU p95 {cpu_p95:.1f}%, "
            f"RAM p95 {mem_p95:.1f}%"
        )
        confidence = "HIGH"

    # Rule 2: Right-size only when the VM has sufficient peak headroom
    # and a valid smaller tier exists.
    elif (
        cpu_p95 < 40.0
        and mem_p95 < 45.0
        and instance_type != "t3.small"
        and hourly_price > 0.05
        and instance_type in DOWNSIZE_LADDER
        and DOWNSIZE_LADDER[instance_type][0] != instance_type
    ):
        rec_instance, rec_price = DOWNSIZE_LADDER[instance_type]
        effective_rec_price = min(rec_price, round(hourly_price * 0.55, 4))
        if hourly_price > 0:
            potential_savings = round(
                total_spend * (hourly_price - effective_rec_price) / hourly_price,
                2
            )
        else:
            potential_savings = 0.0

        finding_type = "RIGHT_SIZING"
        recommended_instance = rec_instance
        if cpu_p95 < 40.0 and mem_p95 >= 35.0:
            reason = f"low CPU headroom (CPU p95 {cpu_p95:.1f}%)"
        elif mem_p95 < 35.0 and cpu_p95 >= 25.0:
            reason = f"low RAM usage (RAM p95 {mem_p95:.1f}%)"
        else:
            reason = f"low peak utilization (CPU p95 {cpu_p95:.1f}%, RAM p95 {mem_p95:.1f}%)"
        recommendation = (
            f"rightsize {instance_type} to {rec_instance}: {reason}; "
            f"estimated monthly saving ${potential_savings:.2f}"
        )
        confidence = "MEDIUM"

    # Rule 3: Keep the current instance.
    else:
        finding_type = "OPTIMIZED"
        recommended_instance = instance_type
        potential_savings = 0.0
        recommendation = (
            f"keep {instance_type}: peak CPU p95 {cpu_p95:.1f}% "
            f"and RAM p95 {mem_p95:.1f}% do not meet safe downsizing rules"
        )
        confidence = "HIGH"

    # Exact 20-field contract. finding_type is field/index 14.
    return (
        vm_id, owner, env, role, instance_type,
        vcpu_count, mem_gb, hourly_price, total_hours,
        round(idle_pct, 2), round(weekday_idle_pct, 2),
        round(cpu_avg, 2), round(cpu_p95, 2), round(mem_p95, 2),
        finding_type, recommended_instance, recommendation[:255],
        round(total_spend, 2), round(potential_savings, 2), confidence
    )


FINDINGS_SCHEMA = StructType([
    StructField("vm_id", StringType(), False),
    StructField("owner", StringType(), True),
    StructField("env", StringType(), True),
    StructField("role", StringType(), True),
    StructField("instance_type", StringType(), True),
    StructField("vcpu_count", IntegerType(), True),
    StructField("mem_gb", DoubleType(), True),
    StructField("hourly_price", DoubleType(), True),
    StructField("total_hours", IntegerType(), True),
    StructField("idle_pct", DoubleType(), True),
    StructField("weekday_idle_pct", DoubleType(), True),
    StructField("cpu_avg", DoubleType(), True),
    StructField("cpu_p95", DoubleType(), True),
    StructField("mem_p95", DoubleType(), True),
    StructField("finding_type", StringType(), True),
    StructField("recommended_instance", StringType(), True),
    StructField("recommendation", StringType(), True),
    StructField("total_spend_usd", DoubleType(), True),
    StructField("potential_savings_usd", DoubleType(), True),
    StructField("confidence", StringType(), True),
])


def load_postgres(findings_rows, spike_rows, summary_rows):
    """Recreate the three Phase 4 tables and bulk-load their rows."""
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "EcoCluster_postgres"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.getenv("POSTGRES_DB", "finops_db"),
        user=os.getenv("POSTGRES_USER", "finops"),
        password=os.getenv("POSTGRES_PASSWORD", "finops123"),
    )

    try:
        with conn:
            with conn.cursor() as cur:
                # These are Phase 4 output tables only. Bronze/Silver/Phase 3
                # tables are not modified.
                cur.execute("DROP TABLE IF EXISTS vm_findings CASCADE;")
                cur.execute("DROP TABLE IF EXISTS spike_alerts CASCADE;")
                cur.execute("DROP TABLE IF EXISTS savings_summary CASCADE;")

                cur.execute("""
                    CREATE TABLE vm_findings (
                        vm_id VARCHAR(64) PRIMARY KEY,
                        owner VARCHAR(64),
                        env VARCHAR(32),
                        role VARCHAR(64),
                        instance_type VARCHAR(64),
                        vcpu_count INT,
                        mem_gb DOUBLE PRECISION,
                        hourly_price DOUBLE PRECISION,
                        total_hours INT,
                        idle_pct DOUBLE PRECISION,
                        weekday_idle_pct DOUBLE PRECISION,
                        cpu_avg DOUBLE PRECISION,
                        cpu_p95 DOUBLE PRECISION,
                        mem_p95 DOUBLE PRECISION,
                        finding_type VARCHAR(32),
                        recommended_instance VARCHAR(64),
                        recommendation VARCHAR(255),
                        total_spend_usd DOUBLE PRECISION,
                        potential_savings_usd DOUBLE PRECISION,
                        confidence VARCHAR(16)
                    );
                """)

                cur.execute("""
                    CREATE TABLE spike_alerts (
                        alert_id SERIAL PRIMARY KEY,
                        vm_id VARCHAR(64),
                        owner VARCHAR(64),
                        env VARCHAR(32),
                        role VARCHAR(64),
                        hour_timestamp TIMESTAMP,
                        cpu_max DOUBLE PRECISION,
                        vm_cpu_mean DOUBLE PRECISION,
                        vm_cpu_stddev DOUBLE PRECISION,
                        z_score DOUBLE PRECISION,
                        severity VARCHAR(16)
                    );
                """)

                cur.execute("""
                    CREATE TABLE savings_summary (
                        owner VARCHAR(64),
                        env VARCHAR(32),
                        role VARCHAR(64),
                        total_vms INT,
                        zombie_vms INT,
                        rightsize_vms INT,
                        optimized_vms INT,
                        total_spend_usd DOUBLE PRECISION,
                        potential_savings_usd DOUBLE PRECISION,
                        savings_pct DOUBLE PRECISION
                    );
                """)

                if findings_rows:
                    execute_values(
                        cur,
                        """INSERT INTO vm_findings (
                            vm_id, owner, env, role, instance_type, vcpu_count,
                            mem_gb, hourly_price, total_hours, idle_pct,
                            weekday_idle_pct, cpu_avg, cpu_p95, mem_p95,
                            finding_type, recommended_instance, recommendation,
                            total_spend_usd, potential_savings_usd, confidence
                        ) VALUES %s""",
                        findings_rows,
                        page_size=1000
                    )

                if spike_rows:
                    execute_values(
                        cur,
                        """INSERT INTO spike_alerts (
                            vm_id, owner, env, role, hour_timestamp, cpu_max,
                            vm_cpu_mean, vm_cpu_stddev, z_score, severity
                        ) VALUES %s""",
                        spike_rows,
                        page_size=1000
                    )

                if summary_rows:
                    execute_values(
                        cur,
                        """INSERT INTO savings_summary (
                            owner, env, role, total_vms, zombie_vms,
                            rightsize_vms, optimized_vms, total_spend_usd,
                            potential_savings_usd, savings_pct
                        ) VALUES %s""",
                        summary_rows,
                        page_size=1000
                    )
        print(f">>> Loaded {len(findings_rows)} rows into 'vm_findings'")
        print(f">>> Loaded {len(spike_rows)} rows into 'spike_alerts'")
        print(f">>> Loaded {len(summary_rows)} rows into 'savings_summary'")
    finally:
        conn.close()


def main():
    spark = (
        SparkSession.builder
        .appName("EcoCluster-Phase4-FinOps-Rule-Engine")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    print(">>> Reading Phase 3 hourly Gold data...")
    df_hourly = spark.read.parquet(INPUT_PATH)

    required_columns = {
        "vm_id", "hour_timestamp", "owner", "env", "role",
        "instance_type", "vcpu_count", "mem_gb", "hourly_price",
        "is_idle", "cpu_avg", "cpu_max", "cpu_p95", "mem_p95"
    }
    missing = sorted(required_columns - set(df_hourly.columns))
    if missing:
        raise ValueError(
            "Phase 3 vm_hourly Parquet is missing required columns: "
            + ", ".join(missing)
        )

    print(f">>> Input hourly rows: {df_hourly.count()}")
    print(f">>> Distinct VMs: {df_hourly.select('vm_id').distinct().count()}")

    # STEP 1: VM-level monthly statistics with weekday-only idle percentage.
    df_hourly = df_hourly.withColumn(
        "is_weekday",
        F.dayofweek("hour_timestamp").between(2, 6)
    )

    df_vm_stats = (
        df_hourly
        .groupBy(
            "vm_id", "owner", "env", "role", "instance_type",
            "vcpu_count", "mem_gb", "hourly_price"
        )
        .agg(
            F.count("*").alias("total_hours"),
            F.sum(F.when(F.col("is_idle"), 1).otherwise(0)).alias("idle_hours"),
            F.sum(F.when(F.col("is_weekday"), 1).otherwise(0)).alias("weekday_hours"),
            F.sum(
                F.when(F.col("is_weekday") & F.col("is_idle"), 1).otherwise(0)
            ).alias("weekday_idle_hours"),
            F.round(F.avg("cpu_avg"), 2).alias("cpu_avg_30d"),
            F.round(F.percentile_approx("cpu_p95", 0.95), 2).alias("cpu_p95_30d"),
            F.round(F.percentile_approx("mem_p95", 0.95), 2).alias("mem_p95_30d"),
            F.round(F.sum("hourly_price"), 2).alias("total_spend_usd")
        )
        .withColumn(
            "idle_pct",
            F.round(F.col("idle_hours") / F.col("total_hours") * 100.0, 2)
        )
        .withColumn(
            "weekday_idle_pct",
            F.round(
                F.col("weekday_idle_hours")
                / F.greatest(F.col("weekday_hours"), F.lit(1)) * 100.0,
                2
            )
        )
    )

    # Evaluate on the driver: only one summary row per VM (30 rows here).
    findings_rows = [
        evaluate_finops_rules(row.asDict(recursive=True))
        for row in df_vm_stats.collect()
    ]
    df_findings = spark.createDataFrame(findings_rows, schema=FINDINGS_SCHEMA)

    print(">>> Findings classification:")
    df_findings.groupBy("finding_type").count().orderBy("finding_type").show()
    print(">>> Safety check for bb_fast_1 (must not be ZOMBIE):")
    df_findings.filter(F.col("vm_id") == "bb_fast_1").select(
        "vm_id", "idle_pct", "weekday_idle_pct", "cpu_p95",
        "mem_p95", "finding_type", "recommended_instance"
    ).show(truncate=False)

    # STEP 2: Hourly Z-score anomaly detection, per VM.
    w_vm = Window.partitionBy("vm_id")
    df_spikes = (
        df_hourly
        .withColumn("vm_cpu_mean", F.avg("cpu_max").over(w_vm))
        .withColumn("vm_cpu_stddev", F.stddev("cpu_max").over(w_vm))
        .withColumn(
            "z_score",
            F.when(
                F.col("vm_cpu_stddev") > 0.5,
                F.round(
                    (F.col("cpu_max") - F.col("vm_cpu_mean"))
                    / F.col("vm_cpu_stddev"),
                    2
                )
            ).otherwise(F.lit(0.0))
        )
        .filter(
            (F.col("z_score") >= 3.0)
            & (F.col("cpu_max") >= 20.0)
        )
        .withColumn(
            "severity",
            F.when(
                (F.col("z_score") >= 4.5) | (F.col("cpu_max") >= 85.0),
                F.lit("CRITICAL")
            ).otherwise(F.lit("HIGH"))
        )
        .select(
            "vm_id", "owner", "env", "role", "hour_timestamp",
            "cpu_max", "vm_cpu_mean", "vm_cpu_stddev", "z_score", "severity"
        )
    )

    print(">>> Spike alert counts:")
    df_spikes.groupBy("severity").count().orderBy("severity").show()

    # STEP 3: Executive cost cube grouped by owner, environment, and role.
    df_summary = (
        df_findings
        .groupBy("owner", "env", "role")
        .agg(
            F.count("*").alias("total_vms"),
            F.sum(F.when(F.col("finding_type") == "ZOMBIE", 1).otherwise(0))
                .alias("zombie_vms"),
            F.sum(F.when(F.col("finding_type") == "RIGHT_SIZING", 1).otherwise(0))
                .alias("rightsize_vms"),
            F.sum(F.when(F.col("finding_type") == "OPTIMIZED", 1).otherwise(0))
                .alias("optimized_vms"),
            F.round(F.sum("total_spend_usd"), 2).alias("total_spend_usd"),
            F.round(F.sum("potential_savings_usd"), 2)
                .alias("potential_savings_usd")
        )
        .withColumn(
            "savings_pct",
            F.round(
                F.col("potential_savings_usd")
                / F.greatest(F.col("total_spend_usd"), F.lit(0.01))
                * 100.0,
                2
            )
        )
        .select(
            "owner", "env", "role", "total_vms", "zombie_vms",
            "rightsize_vms", "optimized_vms", "total_spend_usd",
            "potential_savings_usd", "savings_pct"
        )
    )

    print(">>> Executive Savings Summary by Owner / Env / Role:")
    df_summary.orderBy(
        F.desc("potential_savings_usd"), "owner", "env", "role"
    ).show(100, truncate=False)

    # STEP 4: Persist the Phase 5 Parquet contract and load all 3 SQL tables.
    df_findings.write.mode("overwrite").parquet(FINDINGS_PATH)

    # collect() is safe here: 30 findings, usually a small number of alerts,
    # and a small executive summary. PostgreSQL generates alert_id itself.
    spike_rows = [
        (
            r["vm_id"], r["owner"], r["env"], r["role"],
            r["hour_timestamp"], float(r["cpu_max"]),
            float(r["vm_cpu_mean"]), float(r["vm_cpu_stddev"]),
            float(r["z_score"]), r["severity"]
        )
        for r in df_spikes.collect()
    ]
    summary_rows = [tuple(r[c] for c in [
        "owner", "env", "role", "total_vms", "zombie_vms",
        "rightsize_vms", "optimized_vms", "total_spend_usd",
        "potential_savings_usd", "savings_pct"
    ]) for r in df_summary.collect()]

    load_postgres(findings_rows, spike_rows, summary_rows)

    print(f">>> Parquet written successfully: {FINDINGS_PATH}")
    print(">>> Phase 4 completed.")
    spark.stop()


if __name__ == "__main__":
    main()
