"""Spark or Databricks job entry point. Publish an audited planning extract."""

import argparse

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


def transform(daily):
    w = Window.partitionBy("sku").orderBy("day")
    if daily.groupBy("sku", "day").count().filter("count > 1").limit(1).count():
        raise ValueError("Duplicate SKU and date")
    return (
        daily.withColumn("weekday", F.dayofweek("date"))
        .withColumn("lag14", F.lag("units", 14).over(w))
        .withColumn("prior_28_mean", F.avg("units").over(w.rowsBetween(-28, -1)))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--format", choices=["parquet", "delta"], default="parquet")
    opts = parser.parse_args()
    spark = SparkSession.builder.appName("StockPilot").getOrCreate()
    df = spark.read.option("header", True).option("inferSchema", True).csv(opts.source)
    transform(df).write.format(opts.format).mode("errorifexists").partitionBy(
        "sku"
    ).save(opts.destination)
