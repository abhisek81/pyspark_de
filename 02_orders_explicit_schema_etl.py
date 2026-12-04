"""
02 - ORDERS ETL WITH AN EXPLICIT SCHEMA AND A QUARANTINE ZONE
=============================================================

PROBLEM STATEMENT
-----------------
The job in 01 used inferSchema, which has two problems in production:
  - Spark reads the files an extra time just to guess the types (slow on S3).
  - The guess can change from day to day (a column that is "1, 2, 3" today
    becomes STRING tomorrow if one bad value shows up), breaking later jobs.

Real raw files also contain broken lines: text where a number should be,
dates in the wrong format, and so on. We must NOT silently drop them
(that is invisible data loss) and must NOT let them crash the job.

Build a Spark job that:
  1. reads the raw orders CSV with a FIXED, explicitly defined schema,
  2. separates rows that match the schema (good) from rows that don't (bad),
  3. writes good rows to s3://my-bucket/curated/orders/,
  4. writes bad rows, with the raw text and a rejection time, to
     s3://my-bucket/quarantine/orders/ so someone can investigate and reprocess them.

CONCEPTS: StructType schema, read modes (PERMISSIVE / DROPMALFORMED / FAILFAST),
_corrupt_record, cache/unpersist, writing to two outputs.

EXAMPLE INPUT  (s3://my-bucket/raw/orders/orders_2026_12.csv)
-------------
order_id,customer_id,status,order_ts,amount
1,C1,COMPLETED,2026-12-01 09:15:00,120.00
2,C2,CANCELLED,2026-12-01 10:30:00,50.00
abc,C3,COMPLETED,2026-12-01 11:00:00,75.00        <- order_id is not an integer
4,C4,PENDING,01/12/2026 12:00,40.00               <- timestamp in the wrong format
5,C5,COMPLETED,2026-12-02 08:00:00,ninety         <- amount is not a number

EXAMPLE OUTPUT 1: good rows  (s3://my-bucket/curated/orders/)
----------------
+--------+-----------+---------+-------------------+------+
|order_id|customer_id|status   |order_ts           |amount|
+--------+-----------+---------+-------------------+------+
|1       |C1         |COMPLETED|2026-12-01 09:15:00|120.0 |
|2       |C2         |CANCELLED|2026-12-01 10:30:00|50.0  |
+--------+-----------+---------+-------------------+------+

EXAMPLE OUTPUT 2: bad rows  (s3://my-bucket/quarantine/orders/)
----------------
+-------------------------------------------+--------------------------+
|_corrupt_record                            |rejected_at               |
+-------------------------------------------+--------------------------+
|abc,C3,COMPLETED,2026-12-01 11:00:00,75.00 |2026-12-04 06:00:12.345   |
|4,C4,PENDING,01/12/2026 12:00,40.00        |2026-12-04 06:00:12.345   |
|5,C5,COMPLETED,2026-12-02 08:00:00,ninety  |2026-12-04 06:00:12.345   |
+-------------------------------------------+--------------------------+
(rejected_at is whenever the job ran.)

HOW TO RUN (on the EMR master node)
----------
spark-submit 02_orders_explicit_schema_etl.py
"""

# SparkSession = entry point; F = built-in column functions.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
# Type classes used to describe the schema column by column.
from pyspark.sql.types import (
    StructType, StructField,                        # StructType = whole row, StructField = one column
    IntegerType, StringType, DoubleType, TimestampType
)

# ------------------------------------------------------------------
# 1. Create the SparkSession (no .master() on EMR, YARN provides it)
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("orders_explicit_schema_etl")   # name shown in the YARN / Spark UI
    .getOrCreate()                           # reuse an existing session if one exists
)

# ------------------------------------------------------------------
# 2. Define the schema explicitly (this is a plain Python object,
#    not a DataFrame, so no _df suffix)
#    StructField(name, type, nullable): nullable=True allows empty values.
#    - The last field, _corrupt_record, is a special column where Spark
#      stores the raw line of any row it fails to parse.
#    - It MUST be StringType and must be part of the schema.
# ------------------------------------------------------------------
orders_schema = StructType([
    StructField("order_id",        IntegerType(),   True),   # order identifier
    StructField("customer_id",     StringType(),    True),   # customer identifier
    StructField("status",          StringType(),    True),   # COMPLETED / CANCELLED / PENDING
    StructField("order_ts",        TimestampType(), True),   # when the order was placed
    StructField("amount",          DoubleType(),    True),   # order value
    StructField("_corrupt_record", StringType(),    True),   # raw text of bad rows
])

# ------------------------------------------------------------------
# 3. EXTRACT: read CSV with the explicit schema
#    mode options:
#      PERMISSIVE   (default) keep bad rows, put raw line in _corrupt_record
#      DROPMALFORMED silently drop bad rows (data loss, avoid in prod)
#      FAILFAST     fail the whole job on the first bad row
#    We use PERMISSIVE so we can route bad rows to a quarantine location.
#    In the example, rows "abc...", "4,...01/12/2026..." and "5,...ninety"
#    end up with nulls in the typed columns and their raw text in _corrupt_record.
# ------------------------------------------------------------------
raw_orders_df = (
    spark.read
    .schema(orders_schema)                                # use OUR types, no inference pass
    .option("header", True)                               # first line is the header
    .option("mode", "PERMISSIVE")                         # keep malformed rows
    .option("columnNameOfCorruptRecord", "_corrupt_record")  # where to put the raw bad line
    .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")     # expected timestamp layout
    .csv("s3://my-bucket/raw/orders/")                    # every CSV file in the folder
)

# ------------------------------------------------------------------
# 4. Cache the DataFrame. Spark restricts queries that touch only the
#    _corrupt_record column on raw files, and we will use this DF twice
#    (good rows and bad rows), so caching also avoids re-reading S3.
#    cache() is lazy too: data is stored in executor memory the first
#    time an action (the first write below) computes it.
# ------------------------------------------------------------------
raw_orders_df = raw_orders_df.cache()

# ------------------------------------------------------------------
# 5. SPLIT into good rows and bad rows
# ------------------------------------------------------------------

# 5a. Good rows: _corrupt_record is null, then drop the helper column
#     Example: keeps orders 1 and 2.
valid_orders_df = (
    raw_orders_df
    .filter(F.col("_corrupt_record").isNull())    # parsed successfully
    .drop("_corrupt_record")                      # no longer needed
)

# 5b. Bad rows: keep only the raw text plus when we rejected it
#     Example: keeps the 3 broken lines.
rejected_orders_df = (
    raw_orders_df
    .filter(F.col("_corrupt_record").isNotNull())            # failed to parse
    .select("_corrupt_record")                               # raw original line
    .withColumn("rejected_at", F.current_timestamp())        # audit timestamp (job run time)
)

# ------------------------------------------------------------------
# 6. LOAD: write both outputs (each write is an ACTION)
# ------------------------------------------------------------------

# 6a. Clean data to the curated zone
(
    valid_orders_df
    .write
    .mode("overwrite")                              # curated = latest full snapshot
    .parquet("s3://my-bucket/curated/orders/")
)

# 6b. Bad data to a quarantine zone for investigation / reprocessing
(
    rejected_orders_df
    .write
    .mode("append")                                 # keep history of rejects
    .parquet("s3://my-bucket/quarantine/orders/")
)

# ------------------------------------------------------------------
# 7. Release cached data and cluster resources
# ------------------------------------------------------------------
raw_orders_df.unpersist()   # free the executor memory used by cache()
spark.stop()                # executors go back to YARN
