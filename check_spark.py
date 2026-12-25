"""Check lag features and key uniqueness locally without an external cluster."""

from pyspark.sql import SparkSession

from spark_job import transform

if __name__ == "__main__":
    spark = (
        SparkSession.builder.master("local[2]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        d = spark.range(32).selectExpr(
            "'P' as sku",
            "id as day",
            "cast(id as double) as units",
            "date_add(date'2024-01-01',cast(id as int)) as date",
        )
        row = transform(d).filter("day=28").first()
        assert row.lag14 == 14 and row.prior_28_mean == 13.5
        try:
            transform(d.union(d))
        except ValueError:
            pass
        else:
            raise AssertionError("Expected duplicate keys to be rejected")
        print("Lag, rolling mean and duplicate checks passed.")
    finally:
        spark.stop()
