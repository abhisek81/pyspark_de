"""
06 - PARTITIONING AND WRITES: partitionBy, repartition vs coalesce,
     small files, dynamic partition overwrite, partition pruning
===================================================================

PROBLEM STATEMENT
-----------------
Orders now arrive as a NEW BATCH every day in s3://my-bucket/raw/orders_batch/.
A batch mostly holds yesterday's orders, but some orders arrive late, so a
batch can also contain rows for older dates.

The curated table s3://my-bucket/curated/orders_by_date/ already holds
months of history. Analysts almost always query ONE day or a few days, and
complain that every query scans the whole table.

Build a daily Spark job that:
  1. reads the new batch and derives an order_date column,
  2. shows how Spark splits data in memory (partitions), and how
     repartition and coalesce change that,
  3. writes the batch into one S3 folder per date (partitionBy), with one
     reasonably sized file per folder instead of hundreds of tiny ones,
  4. replaces ONLY the dates present in the batch and leaves every other
     date untouched (dynamic partition overwrite), so the job can be
     rerun safely,
  5. proves that reading one date reads only that date's folder (partition pruning).

CONCEPTS: in-memory partitions vs output folders, getNumPartitions,
spark_partition_id, repartition vs coalesce, spark.sql.shuffle.partitions,
partitionBy, the small files problem, maxRecordsPerFile,
static vs dynamic overwrite, idempotent jobs, late data, PartitionFilters.

EXAMPLE STATE BEFORE THE RUN  (s3://my-bucket/curated/orders_by_date/)
----------------------------
order_date=2026-12-01/part-0000.parquet   (3 orders)
order_date=2026-12-02/part-0000.parquet   (2 orders: ids 90 and 91)

EXAMPLE INPUT: today's batch  (s3://my-bucket/raw/orders_batch/batch_2026_12_04.csv)
----------------------------
order_id,customer_id,status,order_ts,amount
1,C1,COMPLETED,2026-12-03 09:00:00,100.0
2,C2,COMPLETED,2026-12-03 14:00:00,50.0
3,C3,COMPLETED,2026-12-04 10:00:00,70.0
4,C1,PENDING,2026-12-02 23:50:00,30.0      <- LATE: belongs to 2026-12-02

EXAMPLE OUTPUT: printed while the job runs (one small CSV file = 1 partition)
-----------------------------------------
partitions after read: 1
+------------+---------+
|partition_id|row_count|
+------------+---------+
|0           |4        |
+------------+---------+
repartition(8): 8
coalesce(2):    1          <- coalesce can only REDUCE; 1 partition stays 1

EXAMPLE STATE AFTER THE RUN  (dynamic overwrite)
---------------------------
order_date=2026-12-01/   untouched (3 orders)       <- not in the batch, left alone
order_date=2026-12-02/   REPLACED: only order 4     <- orders 90 and 91 are GONE (see step 7)
order_date=2026-12-03/   new: orders 1 and 2
order_date=2026-12-04/   new: order 3

With a STATIC overwrite (the default), 2026-12-01 would have been deleted too.

EXAMPLE OUTPUT: partition pruning (step 8)
--------------
one_day_df.explain()  (trimmed)
  FileScan parquet [...] PartitionFilters: [isnotnull(order_date#5), (order_date#5 = 2026-12-03)]
orders on 2026-12-03: 2

HOW TO RUN (on the EMR master node)
----------
spark-submit 06_partitioning_and_writes.py
"""

# SparkSession = entry point; F = built-in column functions.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ------------------------------------------------------------------
# 1. Create the SparkSession (no .master() on EMR, YARN provides it)
#    spark.sql.shuffle.partitions = how many partitions Spark creates
#    after ANY shuffle (groupBy, join, repartition by column).
#    Default is 200, which is too many for small data and creates
#    hundreds of tiny output files.
#    (With AQE on, Spark can also merge small shuffle partitions by itself.)
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("partitioning_and_writes")             # name shown in the YARN / Spark UI
    .config("spark.sql.shuffle.partitions", "50")   # partitions after a shuffle
    .getOrCreate()                                  # reuse an existing session if one exists
)

# ------------------------------------------------------------------
# 2. EXTRACT: read a NEW BATCH of orders (e.g. today's landing folder).
#    A batch often holds a few days of data, because some orders
#    arrive late. Keep that in mind for step 7.
# ------------------------------------------------------------------
orders_batch_df = (
    spark.read
    .schema("order_id INT, customer_id STRING, status STRING, order_ts TIMESTAMP, amount DOUBLE")
    .option("header", True)                            # skip the header line
    .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")  # expected timestamp layout
    .csv("s3://my-bucket/raw/orders_batch/")
)

# Derive the column we will partition the output by.
# Rule of thumb: partition by a LOW-cardinality column that queries
# filter on (date, country). Never by order_id or customer_id: that
# creates one folder per value, millions of tiny files.
# Example: 2026-12-02 23:50:00 -> 2026-12-02
orders_batch_df = orders_batch_df.withColumn("order_date", F.to_date("order_ts"))

# ------------------------------------------------------------------
# 3. IN-MEMORY PARTITIONS: how Spark splits the data across tasks.
#    These are NOT the same as the folders written in step 6.
#    Each in-memory partition = one task = (at most) one file per output folder.
#    When reading files, Spark makes roughly one partition per 128 MB
#    (spark.sql.files.maxPartitionBytes), so one small file = 1 partition.
#    (getNumPartitions() is metadata only; the .show() below is an ACTION
#    that reads the data, fine for learning, skip it in production jobs.)
# ------------------------------------------------------------------
print("partitions after read:", orders_batch_df.rdd.getNumPartitions())

# How many rows sit in each partition? Uneven counts = uneven work.
(
    orders_batch_df
    .groupBy(F.spark_partition_id().alias("partition_id"))   # spark_partition_id() = which partition a row is in
    .agg(F.count("*").alias("row_count"))                    # rows in that partition
    .orderBy("partition_id")                                 # sort for readable output
    .show()                                                  # ACTION: prints the table
)

# ------------------------------------------------------------------
# 4. REPARTITION vs COALESCE
#    repartition(n)   -> FULL SHUFFLE, can go up or down, gives evenly sized partitions
#    repartition(col) -> FULL SHUFFLE, puts all rows with the same value in the
#                        same partition (count = spark.sql.shuffle.partitions)
#    coalesce(n)      -> NO shuffle, only merges existing partitions, can only go DOWN,
#                        sizes may be uneven. Cheap way to reduce file count at the end.
# ------------------------------------------------------------------
even_df = orders_batch_df.repartition(8)                # 8 balanced partitions
by_date_df = orders_batch_df.repartition("order_date")  # same date -> same partition
fewer_df = orders_batch_df.coalesce(2)                  # merge down to 2, no shuffle
                                                        # (stays 1 if there was only 1)

print("repartition(8):", even_df.rdd.getNumPartitions())   # 8
print("coalesce(2):   ", fewer_df.rdd.getNumPartitions())  # min(2, current count)

# ------------------------------------------------------------------
# 5. THE SMALL FILES PROBLEM
#    With partitionBy("order_date") on write, EVERY task writes one file
#    into EVERY date folder it has rows for.
#      50 tasks x 30 dates = up to 1,500 small files.
#    Small files make S3 listing and every later read slow.
#    Fix: repartition by the SAME column first, so each date lives in
#    one task, which writes one file per date folder.
#    (Trade-off: one very busy date = one big task. maxRecordsPerFile in
#     step 6 at least splits its output into several files.)
# ------------------------------------------------------------------
write_ready_df = orders_batch_df.repartition("order_date")

# ------------------------------------------------------------------
# 6. PARTITIONED WRITE (this is the ACTION)
#    Output layout on S3:
#      s3://my-bucket/curated/orders_by_date/order_date=2026-12-03/part-....parquet
#      s3://my-bucket/curated/orders_by_date/order_date=2026-12-04/part-....parquet
#    The order_date column is moved into the folder name, not stored in the file.
#    When the folder is read back, Spark turns the folder name into the
#    order_date column again.
#
#    maxRecordsPerFile caps file size, so one very busy date cannot
#    produce a single huge file (it gets split into several).
#
#    STATIC vs DYNAMIC OVERWRITE (the important part for daily jobs)
#    static  (default): mode("overwrite") deletes the WHOLE output folder,
#                       every date, then writes this batch. Today's run
#                       would wipe out all history.
#    dynamic:           only the date folders PRESENT in this batch are
#                       replaced. Every other date is left alone.
#    This makes the job IDEMPOTENT: rerunning the same batch gives the
#    same result, with no duplicates (append would add them twice).
#    The same setting can be made for the whole session with
#    .config("spark.sql.sources.partitionOverwriteMode", "dynamic").
# ------------------------------------------------------------------
(
    write_ready_df
    .write
    .mode("overwrite")                             # overwrite... (scope set by the next line)
    .option("partitionOverwriteMode", "dynamic")   # ...only the dates in this batch
    .option("maxRecordsPerFile", 1_000_000)        # split files above 1M rows
    .partitionBy("order_date")                     # one folder per date
    .parquet("s3://my-bucket/curated/orders_by_date/")
)

# ------------------------------------------------------------------
# 7. LATE DATA: why dynamic overwrite is not the whole answer
#    In the example, the batch contains order 4 for 2026-12-02 (arrived
#    late). Dynamic overwrite REPLACES the 2026-12-02 folder with ONLY the
#    rows in this batch, so orders 90 and 91 written earlier for that date
#    are lost.
#    Safe pattern: build each affected date fully before writing, e.g.
#    read the existing rows for those dates, union with the batch,
#    dedupe (row_number from 05), then write with dynamic overwrite.
#    Table formats like Delta Lake / Apache Iceberg solve this with
#    MERGE INTO (a good next lesson).
# ------------------------------------------------------------------

# ------------------------------------------------------------------
# 8. PARTITION PRUNING: the payoff of partitioned data.
#    Filtering on the partition column makes Spark read ONLY the
#    matching folders instead of the whole dataset.
# ------------------------------------------------------------------
curated_orders_df = spark.read.parquet("s3://my-bucket/curated/orders_by_date/")   # whole table (lazy)

# Compare a DATE column with a DATE value (cast the string literal) so
# Spark can match folders directly. Example: only order_date=2026-12-03/ is read.
one_day_df = curated_orders_df.filter(F.col("order_date") == F.lit("2026-12-03").cast("date"))

# In the physical plan, look for:
#   PartitionFilters: [isnotnull(order_date), (order_date = 2026-12-03)]
# That means folder-level skipping. A filter on a NON-partition column
# (e.g. amount > 100) shows up under PushedFilters instead: Spark still
# opens the files, but can skip row groups using Parquet min/max stats.
one_day_df.explain()

print("orders on 2026-12-03:", one_day_df.count())   # count() is an ACTION -> 2 in the example

spark.stop()   # release cluster resources
