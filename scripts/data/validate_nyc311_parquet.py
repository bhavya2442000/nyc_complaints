from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    sum as spark_sum,
    when,
    min as spark_min,
    max as spark_max,
    avg,
    percentile_approx
)
from pathlib import Path

spark = (
    SparkSession.builder
    .appName("NYC311 Parquet Validation")
    .getOrCreate()
)

ROOT = Path(__file__).resolve().parents[2]
parquet_path = str(ROOT / "data/processed/nyc_311_closed_parquet")

df = spark.read.parquet(parquet_path)

print("\n==============================")
print("BASIC DATASET INFO")
print("==============================")

row_count = df.count()
column_count = len(df.columns)

print(f"Rows: {row_count:,}")
print(f"Columns: {column_count}")
print("\nColumns:")
for c in df.columns:
    print(f" - {c}")

print("\n==============================")
print("SCHEMA")
print("==============================")
df.printSchema()

print("\n==============================")
print("SAMPLE ROWS")
print("==============================")
df.show(5, truncate=False)

print("\n==============================")
print("STATUS CHECK")
print("==============================")
df.groupBy("status").count().orderBy(col("count").desc()).show(truncate=False)

print("\n==============================")
print("BOROUGH CHECK")
print("==============================")
df.groupBy("borough").count().orderBy(col("count").desc()).show(truncate=False)

print("\n==============================")
print("DATE RANGE")
print("==============================")
df.select(
    spark_min("created_date").alias("min_created_date"),
    spark_max("created_date").alias("max_created_date"),
    spark_min("closed_date").alias("min_closed_date"),
    spark_max("closed_date").alias("max_closed_date")
).show(truncate=False)

print("\n==============================")
print("RESPONSE TIME SUMMARY")
print("==============================")
df.select(
    spark_min("response_time_hours").alias("min_response_hours"),
    percentile_approx("response_time_hours", 0.25).alias("p25_response_hours"),
    percentile_approx("response_time_hours", 0.50).alias("median_response_hours"),
    percentile_approx("response_time_hours", 0.75).alias("p75_response_hours"),
    percentile_approx("response_time_hours", 0.95).alias("p95_response_hours"),
    spark_max("response_time_hours").alias("max_response_hours"),
    avg("response_time_hours").alias("avg_response_hours")
).show(truncate=False)

print("\n==============================")
print("BAD RESPONSE TIME CHECK")
print("==============================")
bad_response_count = df.filter(col("response_time_hours") < 0).count()
print(f"Rows with negative response time: {bad_response_count:,}")

print("\n==============================")
print("MISSING VALUE CHECK")
print("==============================")

important_cols = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "complaint_type",
    "borough",
    "status",
    "response_time_hours",
    "response_time_days"
]

existing_important_cols = [c for c in important_cols if c in df.columns]

missing_exprs = [
    spark_sum(when(col(c).isNull(), 1).otherwise(0)).alias(c)
    for c in existing_important_cols
]

df.select(missing_exprs).show(truncate=False)

spark.stop()
