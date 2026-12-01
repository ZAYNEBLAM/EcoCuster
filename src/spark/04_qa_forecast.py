import os
import sys
from datetime import timedelta
from importlib import import_module

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

import psycopg2
from psycopg2.extras import execute_values


# ============================================================
# CONFIGURATION
# ============================================================

BASE_PATH = "/app/data/parquet_clean"

HOURLY_PATH = f"{BASE_PATH}/vm_hourly.parquet"
FINDINGS_PATH = f"{BASE_PATH}/vm_findings.parquet"

sys.path.append("/app/src/spark")
phase4 = import_module("03_detect_quantify")


# ============================================================
# 1. CANARY QA TEST CASES
# ============================================================

def build_canaries():

    canaries = []

    # 5 ZOMBIE cases
    for i in range(1, 6):
        canaries.append({
            "vm_id": f"canary_z{i}",
            "instance_type": "m5.large",
            "vcpu_count": 2,
            "mem_gb": 8,
            "hourly_price": 0.10,
            "total_hours": 720,
            "idle_pct": 95,
            "weekday_idle_pct": 95,
            "cpu_avg": 2,
            "cpu_p95": 3,
            "mem_p95": 10,
            "total_spend_usd": 72,
            "expected": "ZOMBIE"
        })

    # 5 RIGHT_SIZING cases
    for i in range(1, 6):
        canaries.append({
            "vm_id": f"canary_r{i}",
            "instance_type": "m5.xlarge",
            "vcpu_count": 4,
            "mem_gb": 16,
            "hourly_price": 0.20,
            "total_hours": 720,
            "idle_pct": 50,
            "weekday_idle_pct": 50,
            "cpu_avg": 25,
            "cpu_p95": 30,
            "mem_p95": 30,
            "total_spend_usd": 144,
            "expected": "RIGHT_SIZING"
        })

    # 5 OPTIMIZED cases
    canaries.extend([
        {
            "vm_id": "canary_o1",
            "instance_type": "m5.large",
            "vcpu_count": 2,
            "mem_gb": 8,
            "hourly_price": 0.10,
            "total_hours": 720,
            "idle_pct": 91,
            "weekday_idle_pct": 92,
            "cpu_avg": 70,
            "cpu_p95": 88,
            "mem_p95": 20,
            "total_spend_usd": 72,
            "expected": "OPTIMIZED"
        },
        {
            "vm_id": "canary_o2",
            "instance_type": "m5.xlarge",
            "vcpu_count": 4,
            "mem_gb": 16,
            "hourly_price": 0.20,
            "total_hours": 720,
            "idle_pct": 20,
            "weekday_idle_pct": 20,
            "cpu_avg": 65,
            "cpu_p95": 75,
            "mem_p95": 60,
            "total_spend_usd": 144,
            "expected": "OPTIMIZED"
        },
        {
            "vm_id": "canary_o3",
            "instance_type": "t3.small",
            "vcpu_count": 2,
            "mem_gb": 2,
            "hourly_price": 0.045,
            "total_hours": 720,
            "idle_pct": 30,
            "weekday_idle_pct": 30,
            "cpu_avg": 20,
            "cpu_p95": 20,
            "mem_p95": 25,
            "total_spend_usd": 32.40,
            "expected": "OPTIMIZED"
        },
        {
            "vm_id": "canary_o4",
            "instance_type": "m5.large",
            "vcpu_count": 2,
            "mem_gb": 8,
            "hourly_price": 0.10,
            "total_hours": 720,
            "idle_pct": 10,
            "weekday_idle_pct": 10,
            "cpu_avg": 70,
            "cpu_p95": 80,
            "mem_p95": 70,
            "total_spend_usd": 72,
            "expected": "OPTIMIZED"
        },
        {
            "vm_id": "canary_o5",
            "instance_type": "m5.large",
            "vcpu_count": 2,
            "mem_gb": 8,
            "hourly_price": 0.10,
            "total_hours": 720,
            "idle_pct": 92,
            "weekday_idle_pct": 75,
            "cpu_avg": 4,
            "cpu_p95": 4.2,
            "mem_p95": 20,
            "total_spend_usd": 72,
            "expected": "OPTIMIZED"
        }
    ])

    return canaries


# ============================================================
# 2. RUN CANARY QA SUITE
# ============================================================

def run_canary_qa_suite():

    print("\n" + "=" * 65)
    print("PHASE 5 - CANARY QA VALIDATION")
    print("=" * 65)

    canaries = build_canaries()
    results = []

    for case in canaries:
        result = phase4.evaluate_finops_rules(case)
        predicted = result[14]
        expected = case["expected"]

        results.append({
            "expected": expected,
            "predicted": predicted
        })

        status = "PASS" if predicted == expected else "CHECK"
        print(
            f"{case['vm_id']:12s} | "
            f"Expected: {expected:12s} | "
            f"Predicted: {predicted:12s} | {status}"
        )

    classes = ["ZOMBIE", "RIGHT_SIZING", "OPTIMIZED"]
    metrics = []

    for label in classes:
        tp = sum(
            1 for r in results
            if r["expected"] == label and r["predicted"] == label
        )

        fp = sum(
            1 for r in results
            if r["expected"] != label and r["predicted"] == label
        )

        fn = sum(
            1 for r in results
            if r["expected"] == label and r["predicted"] != label
        )

        precision = (tp / (tp + fp) * 100) if tp + fp else 0
        recall = (tp / (tp + fn) * 100) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        metrics.append((
            label,
            tp,
            fp,
            fn,
            round(precision, 2),
            round(recall, 2),
            round(f1, 2)
        ))

    print("\nCANARY METRICS")
    print("-" * 65)

    for row in metrics:
        print(
            f"{row[0]:12s} | TP={row[1]} FP={row[2]} FN={row[3]} "
            f"| Precision={row[4]}% Recall={row[5]}% F1={row[6]}%"
        )

    return metrics


# ============================================================
# 3. BUILD 30-DAY HISTORY + 14-DAY FORECAST
# ============================================================

def build_spend_forecast(spark):

    print("\n" + "=" * 65)
    print("PHASE 5 - COUNTERFACTUAL SPEND FORECAST")
    print("=" * 65)

    hourly = spark.read.parquet(HOURLY_PATH)
    findings = spark.read.parquet(FINDINGS_PATH)

    # Savings ratio calculated from real Phase 4 findings
    totals = findings.agg(
        F.sum("total_spend_usd").alias("total_spend"),
        F.sum("potential_savings_usd").alias("potential_savings")
    ).first()

    total_spend = float(totals["total_spend"] or 0)
    potential_savings = float(totals["potential_savings"] or 0)

    savings_ratio = (
        potential_savings / max(total_spend, 0.01)
    )

    print(f"Total spend:       ${total_spend:,.2f} USD")
    print(f"Potential savings: ${potential_savings:,.2f} USD")
    print(f"Savings ratio:     {savings_ratio * 100:.2f}%")

    # Daily historical spend
    daily = (
        hourly
        .withColumn("forecast_date", F.to_date("hour_timestamp"))
        .groupBy("forecast_date")
        .agg(
            F.sum("hourly_price").alias("actual_spend_usd"),
            F.countDistinct("vm_id").alias("active_vms")
        )
        
        .orderBy("forecast_date")
    )

    historical = daily.collect()

    if not historical:
        raise ValueError("No historical daily spend found.")

    mean_daily_spend = sum(
        float(row["actual_spend_usd"]) for row in historical
    ) / len(historical)

    last_date = historical[-1]["forecast_date"]

    print(f"\nHistorical days: {len(historical)}")
    print(f"Average daily spend: ${mean_daily_spend:.2f} USD")
    print(f"Last historical date: {last_date}")

    forecast_rows = []

    # Historical rows
    for row in historical:
        baseline = float(row["actual_spend_usd"])
        optimized = baseline * (1 - savings_ratio)

        forecast_rows.append((
            row["forecast_date"],
            "HISTORICAL",
            round(baseline, 2),
            round(optimized, 2),
            round(baseline - optimized, 2)
        ))

    # Next 14 days
    for i in range(1, 15):

        forecast_date = last_date + timedelta(days=i)

        baseline = mean_daily_spend * (1 + 0.003 * i)
        optimized = baseline * (1 - savings_ratio)
        daily_savings = baseline - optimized

        forecast_rows.append((
            forecast_date,
            "FORECAST",
            round(baseline, 2),
            round(optimized, 2),
            round(daily_savings, 2)
        ))

    print(f"\nForecast days: 14")
    print(f"Total output rows: {len(forecast_rows)}")

    print("\nFORECAST PREVIEW")
    print("-" * 85)
    print(
        f"{'Date':12s} | {'Period':12s} | "
        f"{'Baseline USD':14s} | {'Optimized USD':14s} | {'Savings USD'}"
    )

    for row in forecast_rows[-5:]:
        print(
            f"{str(row[0]):12s} | {row[1]:12s} | "
            f"${row[2]:12.2f} | ${row[3]:12.2f} | ${row[4]:.2f}"
        )

    return forecast_rows


# ============================================================
# 4. SAVE PHASE 5 TABLES TO POSTGRESQL
# ============================================================

def save_phase5_to_postgres(metrics, forecast_rows):

    print("\n" + "=" * 65)
    print("SAVING PHASE 5 RESULTS TO POSTGRESQL")
    print("=" * 65)

    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "EcoCluster_postgres"),
        database=os.getenv("POSTGRES_DB", "finops_db"),
        user=os.getenv("POSTGRES_USER", "finops"),
        password=os.getenv("POSTGRES_PASSWORD", "finops123"),
        port=int(os.getenv("POSTGRES_PORT", "5432"))
    )

    try:
        with conn:
            with conn.cursor() as cur:

                # Only Phase 5 tables are replaced
                cur.execute("""
                    DROP TABLE IF EXISTS qa_validation_metrics;
                    DROP TABLE IF EXISTS cost_forecast;

                    CREATE TABLE qa_validation_metrics (
                        finding_class VARCHAR(32) PRIMARY KEY,
                        true_positives INT,
                        false_positives INT,
                        false_negatives INT,
                        precision_pct DOUBLE PRECISION,
                        recall_pct DOUBLE PRECISION,
                        f1_score DOUBLE PRECISION
                    );

                    CREATE TABLE cost_forecast (
                        forecast_date DATE PRIMARY KEY,
                        period_type VARCHAR(16),
                        baseline_spend_usd DOUBLE PRECISION,
                        optimized_spend_usd DOUBLE PRECISION,
                        daily_savings_usd DOUBLE PRECISION
                    );
                """)

                execute_values(
                    cur,
                    """
                    INSERT INTO qa_validation_metrics (
                        finding_class,
                        true_positives,
                        false_positives,
                        false_negatives,
                        precision_pct,
                        recall_pct,
                        f1_score
                    ) VALUES %s
                    """,
                    metrics
                )

                execute_values(
                    cur,
                    """
                    INSERT INTO cost_forecast (
                        forecast_date,
                        period_type,
                        baseline_spend_usd,
                        optimized_spend_usd,
                        daily_savings_usd
                    ) VALUES %s
                    """,
                    forecast_rows
                )

        print("Tables created and populated successfully.")

    finally:
        conn.close()


# ============================================================
# 5. MAIN
# ============================================================

def main():

    spark = (
        SparkSession.builder
        .appName("EcoCluster-Phase5-QA-Forecast")
        .getOrCreate()
    )

    try:
        metrics = run_canary_qa_suite()
        forecast_rows = build_spend_forecast(spark)

        save_phase5_to_postgres(metrics, forecast_rows)

        print("\n" + "=" * 65)
        print("PHASE 5 COMPLETED")
        print("=" * 65)
        print(f"Canaries tested: {len(build_canaries())}")
        print(f"QA metric rows: {len(metrics)}")
        print(f"Forecast rows: {len(forecast_rows)}")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()