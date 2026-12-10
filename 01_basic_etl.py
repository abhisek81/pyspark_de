"""
01 - BASIC ETL: raw orders CSV -> daily revenue Parquet
=======================================================

PROBLEM STATEMENT
-----------------
An online store drops its raw order exports as CSV files into
s3://my-bucket/raw/orders/. Each row is one order, and an order can be
COMPLETED, CANCELLED or PENDING.

The finance team wants a small daily report: for every day, how many
orders were completed and how much revenue they brought in. Cancelled
and pending orders are not revenue, so they must be left out.

Build a Spark job that:
  1. reads the raw CSV files from S3,
  2. keeps only COMPLETED orders,
  3. turns the order timestamp into a plain date,
  4. counts orders and sums the amount per date,
  5. writes the result to s3://my-bucket/curated/daily_revenue/ as Parquet.

CONCEPTS: SparkSession, DataFrame read/write, filter, withColumn,
groupBy + agg, lazy evaluation (transformations vs actions).

EXAMPLE INPUT  (s3://my-bucket/raw/orders/orders_2026_12.csv)
-------------
order_id,customer_id,status,order_ts,amount
1,C1,COMPLETED,2026-12-01 09:15:00,120.00
2,C2,CANCELLED,2026-12-01 10:30:00,50.00
3,C1,COMPLETED,2026-12-01 18:45:00,80.00
4,C3,PENDING,2026-12-02 08:00:00,200.00
5,C2,COMPLETED,2026-12-02 11:20:00,60.00

EXAMPLE OUTPUT  (s3://my-bucket/curated/daily_revenue/, shown with .show())
--------------
+----------+-----------+-------------+
|order_date|order_count|total_revenue|
+----------+-----------+-------------+
|2026-12-01|          2|        200.0|   <- orders 1 and 3 (order 2 was cancelled)
|2026-12-02|          1|         60.0|   <- order 5 only (order 4 is still pending)
+----------+-----------+-------------+
(Row order is not guaranteed after groupBy; add .orderBy("order_date") if it matters.)

HOW TO RUN (on the EMR master node)
----------
spark-submit 01_basic_etl.py
"""

# SparkSession is the single entry point to every Spark feature (read, SQL, write).
from pyspark.sql import SparkSession
# functions holds every built-in column function (col, sum, count, to_date, ...).
# Importing it as F is the standard convention and avoids clashing with Python's sum().
from pyspark.sql import functions as F

# ------------------------------------------------------------------
# 1. Create the SparkSession (entry point to Spark)
#    On EMR we do NOT call .master(...): YARN already provides the
#    cluster manager, and spark-submit passes in the resources.
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("basic_etl")      # name shown in the YARN / Spark UI
    .getOrCreate()             # reuse an existing session if one exists
)

# ------------------------------------------------------------------
# 2. EXTRACT: read raw CSV from S3 into a DataFrame
#    On EMR, data lives in S3 (s3://), not on local disk.
#    Nothing is processed yet: Spark only records WHAT to do (lazy evaluation).
#    (inferSchema is the exception: it scans the files once to guess types.)
# ------------------------------------------------------------------
#orders_df = (
#    spark.read                         # DataFrameReader: configures how to read
#    .option("header", True)            # first line contains column names
#    .option("inferSchema", True)       # let Spark guess data types (demo only, see 02)
#    .csv("s3://my-bucket/raw/orders/") # reads every CSV file in this folder
#)

#orders_df = spark.read.load(
#    "s3://my-bucket/raw/orders/",
#    format="csv",
#    header=True,
#    inferSchema=True,
#)

orders_df = (
    spark.read
    .format("csv")
    .option("header", True)
    .option("inferSchema", True)
    .load("s3://my-bucket/raw/orders/")
)

# Resulting columns: order_id INT, customer_id STRING, status STRING,
#                    order_ts TIMESTAMP, amount DOUBLE

# ------------------------------------------------------------------
# 3. TRANSFORM (every step below is lazy: it builds a plan, runs nothing)
# ------------------------------------------------------------------

# 3a. Keep only completed orders (cancelled/pending are not revenue)
#     F.col("status") refers to the column; == builds a boolean condition.
#     Example: 5 input rows -> 3 rows (orders 1, 3, 5).
completed_orders_df = orders_df.filter(F.col("status") == "COMPLETED")

# 3b. Derive a date column from the timestamp (drops the time part)
#     withColumn ADDS a new column (or replaces one with the same name).
#     Example: 2026-12-01 18:45:00 -> 2026-12-01
orders_with_date_df = completed_orders_df.withColumn(
    "order_date", F.to_date("order_ts")
)

# 3c. Aggregate: one row per day with order count and total revenue
daily_revenue_df = (
    orders_with_date_df
    .groupBy("order_date")                              # group rows by day
    .agg(                                               # one output column per expression
        F.count("*").alias("order_count"),              # number of orders in the group
        F.sum("amount").alias("total_revenue")          # sum of order amounts in the group
    )                                                   # alias() names the result column
)

# ------------------------------------------------------------------
# 4. LOAD: write result to S3 as Parquet (this is the ACTION that
#    triggers the whole plan to execute across the cluster)
#    Parquet = columnar, compressed, keeps the schema. Standard for curated data.
# ------------------------------------------------------------------
#(
#    daily_revenue_df
#    .write                                              # DataFrameWriter: configures how to write
#    .mode("overwrite")                                  # replace existing output
#    .parquet("s3://my-bucket/curated/daily_revenue/")   # output is a FOLDER of part-*.parquet files
#)

#daily_revenue_df.write.save(
#    "s3://my-bucket/curated/daily_revenue/",
#    format="parquet",
#    mode="overwrite",
#)

(
    daily_revenue_df
    .write
    .format("parquet")
    .mode("overwrite")
    .save("s3://my-bucket/curated/daily_revenue/")
)

# ------------------------------------------------------------------
# 5. Release cluster resources (executors go back to YARN)
# ------------------------------------------------------------------
spark.stop()
