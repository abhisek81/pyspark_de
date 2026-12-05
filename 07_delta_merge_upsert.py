"""
07 - DELTA LAKE MERGE: upserts, deletes, late data, history, time travel
========================================================================

PROBLEM STATEMENT
-----------------
Lesson 06 ended with a trap: a daily batch can contain late or CHANGED rows
for old dates, and dynamic partition overwrite replaces a whole date folder,
so rows written earlier for that date are lost.

Real order feeds behave like this:
  - an order is first sent as PENDING, later sent again as COMPLETED
    (same order_id, newer updated_at),
  - the same order can appear twice in one batch (retries),
  - an old, out-of-date copy of an order can arrive AFTER a newer one,
  - an order can be removed (sent with status = DELETED).

Plain Parquet files cannot update or delete single rows. Delta Lake adds a
transaction log on top of Parquet, which gives us MERGE (upsert),
ACID writes, a version history and time travel.

Build a daily Spark job that:
  1. reads the new batch and keeps only the newest version of each order,
  2. creates the Delta table on the very first run,
  3. on later runs MERGEs the batch into the table:
       - order exists, batch copy is newer, status DELETED -> delete it
       - order exists, batch copy is newer                 -> update it
       - order exists, batch copy is older or the same     -> ignore (stale)
       - order does not exist, status is not DELETED       -> insert it
  4. prints the table history and reads an older version (time travel).
The job must be IDEMPOTENT: rerunning the same batch changes nothing.

CONCEPTS: Delta Lake format, DeltaTable API, MERGE (whenMatchedDelete,
whenMatchedUpdateAll, whenNotMatchedInsertAll), clause order, conditional
merge to reject stale data, deduplicating the source before MERGE,
history(), time travel (versionAsOf).

EXAMPLE STATE BEFORE THE RUN  (Delta table, version 0)
----------------------------
+--------+-----------+---------+-------------------+------+-------------------+----------+
|order_id|customer_id|status   |order_ts           |amount|updated_at         |order_date|
+--------+-----------+---------+-------------------+------+-------------------+----------+
|1       |C1         |PENDING  |2026-12-02 10:00:00|100.0 |2026-12-02 10:00:00|2026-12-02|
|2       |C2         |COMPLETED|2026-12-02 11:00:00|50.0  |2026-12-02 11:05:00|2026-12-02|
|3       |C3         |PENDING  |2026-12-02 12:00:00|70.0  |2026-12-02 12:00:00|2026-12-02|
+--------+-----------+---------+-------------------+------+-------------------+----------+

EXAMPLE INPUT: today's batch  (s3://my-bucket/raw/orders_changes/batch_2026_12_03.csv)
----------------------------
order_id,customer_id,status,order_ts,amount,updated_at
1,C1,PENDING,2026-12-02 10:00:00,100.0,2026-12-02 10:00:00     <- duplicate of the old copy
1,C1,COMPLETED,2026-12-02 10:00:00,100.0,2026-12-03 09:00:00   <- newest copy of order 1: UPDATE
2,C2,COMPLETED,2026-12-02 11:00:00,45.0,2026-12-02 11:01:00    <- older than the table's copy: IGNORE
3,C3,DELETED,2026-12-02 12:00:00,70.0,2026-12-03 10:00:00      <- DELETE
4,C4,COMPLETED,2026-12-03 08:00:00,200.0,2026-12-03 08:00:00   <- new order: INSERT

EXAMPLE OUTPUT: table after the MERGE  (version 1)
--------------
+--------+-----------+---------+-------------------+------+-------------------+----------+
|order_id|customer_id|status   |order_ts           |amount|updated_at         |order_date|
+--------+-----------+---------+-------------------+------+-------------------+----------+
|1       |C1         |COMPLETED|2026-12-02 10:00:00|100.0 |2026-12-03 09:00:00|2026-12-02|  <- updated
|2       |C2         |COMPLETED|2026-12-02 11:00:00|50.0  |2026-12-02 11:05:00|2026-12-02|  <- unchanged (stale copy ignored)
|4       |C4         |COMPLETED|2026-12-03 08:00:00|200.0 |2026-12-03 08:00:00|2026-12-03|  <- inserted
+--------+-----------+---------+-------------------+------+-------------------+----------+
Order 3 is gone (deleted). The other order of 2026-12-02 (order 2) survived,
which is exactly what dynamic overwrite in lesson 06 could NOT guarantee.

EXAMPLE OUTPUT: history  (newest first)
--------------
+-------+---------+--------+-------+-------+
|version|operation|inserted|updated|deleted|
+-------+---------+--------+-------+-------+
|1      |MERGE    |1       |1      |1      |
|0      |WRITE    |null    |null   |null   |
+-------+---------+--------+-------+-------+

EXAMPLE OUTPUT: time travel to version 0 = the 3 rows of the "before" table.

Rerun the same batch -> a new version 2 with inserted=0, updated=0, deleted=0.

HOW TO RUN (on EMR 6.9+ / 7.x)
----------
Delta Lake ships with EMR, but must be enabled on the cluster, e.g. with the
configuration classification:  delta-defaults -> delta.enabled = true
Then:
spark-submit 07_delta_merge_upsert.py
(The two Delta SQL settings below are set in code; they can also be passed
 with --conf on spark-submit.)
"""

# SparkSession = entry point; F = built-in column functions.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
# Window is needed to keep the newest copy of each order (same idea as lesson 05).
from pyspark.sql.window import Window
# DeltaTable is the Python API for an existing Delta table (merge, history, delete, ...).
# It comes from the delta-spark package, available on EMR once Delta is enabled.
from delta.tables import DeltaTable

# ------------------------------------------------------------------
# 1. Create the SparkSession with Delta Lake turned on
#    spark.sql.extensions        -> adds Delta's SQL commands (MERGE INTO, DESCRIBE HISTORY, ...)
#    spark.sql.catalog.spark_catalog -> lets the Spark catalog understand Delta tables
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("delta_merge_upsert")                     # name shown in the YARN / Spark UI
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .getOrCreate()                                     # reuse an existing session if one exists
)

# Where the Delta table lives. A Delta table = a folder of Parquet files
# PLUS a _delta_log/ folder of JSON commit files that records every change.
orders_table_path = "s3://my-bucket/curated/orders_delta/"

# ------------------------------------------------------------------
# 2. EXTRACT: read today's batch of new / changed orders
#    updated_at = when the SOURCE system last changed the order.
#    It decides which copy of an order is the newest.
# ------------------------------------------------------------------
orders_batch_df = (
    spark.read
    .schema(
        "order_id INT, customer_id STRING, status STRING, "
        "order_ts TIMESTAMP, amount DOUBLE, updated_at TIMESTAMP"
    )
    .option("header", True)                            # skip the header line
    .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")  # expected timestamp layout
    .csv("s3://my-bucket/raw/orders_changes/")
)

# ------------------------------------------------------------------
# 3. DEDUPLICATE THE BATCH: keep the newest copy of each order_id
#    MERGE FAILS if two source rows match the same target row
#    ("multiple source rows matched and attempted to modify the same
#    target row"). So the source must have ONE row per key.
#    Same row_number pattern as lesson 05, keyed on order_id.
#    Example: the two rows for order 1 -> only the 2026-12-03 09:00 copy stays.
# ------------------------------------------------------------------
w_newest = Window.partitionBy("order_id").orderBy(F.col("updated_at").desc())

latest_changes_df = (
    orders_batch_df
    .withColumn("rn", F.row_number().over(w_newest))       # 1 = newest copy of the order
    .filter(F.col("rn") == 1)                              # keep one row per order_id
    .drop("rn")                                            # helper column no longer needed
    .withColumn("order_date", F.to_date("order_ts"))       # partition column, as in lesson 06
)

# ------------------------------------------------------------------
# 4. FIRST RUN: create the table if it does not exist yet
#    isDeltaTable checks for a valid _delta_log/ at the path.
#    DELETED rows are dropped: there is nothing to delete in an empty table.
#    format("delta") is the only change from a normal Parquet write.
# ------------------------------------------------------------------
if not DeltaTable.isDeltaTable(spark, orders_table_path):
    (
        latest_changes_df
        .filter(F.col("status") != "DELETED")    # never insert a deleted order
        .write
        .format("delta")                         # write Parquet files + a commit in _delta_log/
        .partitionBy("order_date")               # same folder layout as lesson 06
        .mode("overwrite")                       # table is new, nothing to lose
        .save(orders_table_path)                 # becomes version 0
    )

# ------------------------------------------------------------------
# 5. LATER RUNS: MERGE the batch into the table (upsert + delete)
#    alias("t") = target (the Delta table), alias("s") = source (the batch).
#    The ON condition decides which source rows "match" a target row.
#
#    For each source row Spark checks the clauses IN ORDER and applies the
#    FIRST one whose condition is true:
#      whenMatchedDelete       -> matched, newer, and DELETED  -> remove the row
#      whenMatchedUpdateAll    -> matched and newer            -> overwrite every column
#      whenNotMatchedInsertAll -> no match and not DELETED     -> add the row
#    A matched row that fits no clause (a stale, older copy) is left untouched.
#
#    The "s.updated_at > t.updated_at" check is what protects us from
#    out-of-order data AND makes reruns safe (idempotent): a second run
#    finds nothing newer, so nothing changes.
#
#    This branch is skipped on the first run (step 4 wrote the table instead).
# ------------------------------------------------------------------
else:
    orders_table = DeltaTable.forPath(spark, orders_table_path)   # handle to the existing table

    (
        orders_table.alias("t")
        .merge(
            latest_changes_df.alias("s"),
            "t.order_id = s.order_id"                              # join key between table and batch
        )
        .whenMatchedDelete(                                        # clause 1
            condition="s.status = 'DELETED' AND s.updated_at > t.updated_at"
        )
        .whenMatchedUpdateAll(                                     # clause 2
            condition="s.updated_at > t.updated_at"                # only if the batch copy is newer
        )
        .whenNotMatchedInsertAll(                                  # clause 3
            condition="s.status != 'DELETED'"                      # do not insert a deleted order
        )
        .execute()                                                 # ACTION: runs the MERGE, writes a new version
    )
    # SQL equivalent, for reference:
    #   MERGE INTO delta.`s3://.../orders_delta/` t
    #   USING latest_changes s ON t.order_id = s.order_id
    #   WHEN MATCHED AND s.status = 'DELETED' AND s.updated_at > t.updated_at THEN DELETE
    #   WHEN MATCHED AND s.updated_at > t.updated_at THEN UPDATE SET *
    #   WHEN NOT MATCHED AND s.status != 'DELETED' THEN INSERT *
    #
    # Performance note: MERGE has to find matching rows in the table.
    # On big tables, add the partition column to the ON condition
    # (e.g. "t.order_id = s.order_id AND t.order_date = s.order_date")
    # so Delta only scans the affected date folders.

# ------------------------------------------------------------------
# 6. HISTORY: every write is a numbered version in _delta_log/
#    operationMetrics is a map of counters about each commit;
#    ["key"] pulls one value out of the map.
# ------------------------------------------------------------------
history_df = DeltaTable.forPath(spark, orders_table_path).history()   # one row per version, newest first

(
    history_df
    .select(
        "version",                                                         # 0, 1, 2, ...
        "operation",                                                       # WRITE, MERGE, DELETE, ...
        F.col("operationMetrics")["numTargetRowsInserted"].alias("inserted"),
        F.col("operationMetrics")["numTargetRowsUpdated"].alias("updated"),
        F.col("operationMetrics")["numTargetRowsDeleted"].alias("deleted"),
    )
    .show(truncate=False)                                                  # ACTION: print the table
)

# ------------------------------------------------------------------
# 7. TIME TRAVEL: read the table as it was at an older version
#    Useful for audits, debugging a bad load, or rolling back.
#    (timestampAsOf works the same way with a date/time instead.)
#    Old versions stay readable until VACUUM removes their files
#    (default retention: 7 days).
# ------------------------------------------------------------------
current_df = spark.read.format("delta").load(orders_table_path)          # latest version
version_0_df = (
    spark.read.format("delta")
    .option("versionAsOf", 0)                                            # the table at its first write
    .load(orders_table_path)
)

print("rows now:      ", current_df.count())     # ACTION -> 3 in the example
print("rows version 0:", version_0_df.count())   # ACTION -> 3 in the example (orders 1, 2, 3)
current_df.orderBy("order_id").show(truncate=False)   # ACTION: show the current table

spark.stop()   # release cluster resources
