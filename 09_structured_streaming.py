"""
09 - STRUCTURED STREAMING: windows, watermarks, checkpoints, foreachBatch MERGE
===============================================================================

PROBLEM STATEMENT
-----------------
Until now every job was a BATCH: run once a day, read everything, stop.
The business now wants fresher numbers:
  - revenue per 10-minute window, to spot sales spikes during the day,
  - an always-up-to-date "current status of every order" table.

Order events (JSON, one event per line) land in s3://my-bucket/landing/order_events/
all day long. Each event is either a new order or a status change of an
existing order. Events can arrive out of order and late (mobile app offline,
retries, ...).

Build a streaming job with two queries over the same event stream:
  A. WINDOWED REVENUE: sum COMPLETED orders per 10-minute window of
     order time, allow events to be up to 15 minutes late, and write each
     window ONCE, when it is final, to a Delta table.
  B. CURRENT ORDER STATUS: upsert every micro-batch into a Delta table with
     MERGE (lesson 07), so the table always holds the newest status per order.
The job must survive restarts without losing or double-counting data.

CONCEPTS: readStream / writeStream, micro-batches, schema required for file
streams, maxFilesPerTrigger, event time vs processing time, tumbling windows,
withWatermark and late data, output modes (append / update / complete),
checkpointLocation, triggers (availableNow vs processingTime),
foreachBatch, why window functions only work inside foreachBatch,
monitoring with lastProgress.

EXAMPLE INPUT: files arriving over time in s3://my-bucket/landing/order_events/
-------------
events_001.json   (arrives first)
{"order_id":1,"customer_id":"C1","status":"PENDING","amount":100.0,"order_ts":"2026-12-05 10:01:00","updated_at":"2026-12-05 10:01:00"}
{"order_id":2,"customer_id":"C2","status":"COMPLETED","amount":50.0,"order_ts":"2026-12-05 10:04:00","updated_at":"2026-12-05 10:04:00"}
{"order_id":3,"customer_id":"C3","status":"COMPLETED","amount":70.0,"order_ts":"2026-12-05 10:12:00","updated_at":"2026-12-05 10:12:00"}

events_002.json   (arrives later)
{"order_id":1,"customer_id":"C1","status":"COMPLETED","amount":100.0,"order_ts":"2026-12-05 10:01:00","updated_at":"2026-12-05 10:20:00"}   <- order 1 completes
{"order_id":4,"customer_id":"C3","status":"COMPLETED","amount":30.0,"order_ts":"2026-12-05 10:08:00","updated_at":"2026-12-05 10:08:00"}    <- late, but within 15 min
{"order_id":5,"customer_id":"C2","status":"COMPLETED","amount":40.0,"order_ts":"2026-12-05 10:31:00","updated_at":"2026-12-05 10:31:00"}

events_003.json   (arrives last)
{"order_id":6,"customer_id":"C4","status":"COMPLETED","amount":90.0,"order_ts":"2026-12-05 10:05:00","updated_at":"2026-12-05 10:05:00"}    <- TOO late (see below)

HOW THE WATERMARK MOVES  (watermark = latest order_ts seen - 15 minutes)
-----------------------
after events_001: latest 10:12 -> watermark 09:57
after events_002: latest 10:31 -> watermark 10:16
  -> window 10:00-10:10 ends before 10:16: it is FINAL and gets written.
  -> windows 10:10-10:20 and 10:30-10:40 are still OPEN (more data may come).
events_003: order 6 at 10:05 is older than the watermark (10:16), and its window
  was already written, so it is DROPPED from query A.

EXAMPLE OUTPUT A: windowed revenue table (append mode, final windows only)
----------------
+-------------------+-------------------+-----------+-------+
|window_start       |window_end         |order_count|revenue|
+-------------------+-------------------+-----------+-------+
|2026-12-05 10:00:00|2026-12-05 10:10:00|3          |180.0  |   <- orders 2, 1 (completed later) and 4
+-------------------+-------------------+-----------+-------+
(10:10 and 10:30 windows are written later, once newer events push the
 watermark past 10:20 and 10:40.)

EXAMPLE OUTPUT B: current order status table (after all three files)
----------------
+--------+-----------+---------+------+-------------------+-------------------+
|order_id|customer_id|status   |amount|order_ts           |updated_at         |
+--------+-----------+---------+------+-------------------+-------------------+
|1       |C1         |COMPLETED|100.0 |2026-12-05 10:01:00|2026-12-05 10:20:00|   <- PENDING replaced
|2       |C2         |COMPLETED|50.0  |2026-12-05 10:04:00|2026-12-05 10:04:00|
|3       |C3         |COMPLETED|70.0  |2026-12-05 10:12:00|2026-12-05 10:12:00|
|4       |C3         |COMPLETED|30.0  |2026-12-05 10:08:00|2026-12-05 10:08:00|
|5       |C2         |COMPLETED|40.0  |2026-12-05 10:31:00|2026-12-05 10:31:00|
|6       |C4         |COMPLETED|90.0  |2026-12-05 10:05:00|2026-12-05 10:05:00|   <- kept: no watermark here
+--------+-----------+---------+------+-------------------+-------------------+

EXAMPLE OUTPUT: progress printed by the job (one line per query, values vary)
--------------
windowed_revenue   batches run: 3  rows read: 7
order_status_upsert batches run: 3  rows read: 7

HOW TO RUN (on EMR 6.9+ / 7.x with Delta enabled, as in lesson 07)
----------
spark-submit 09_structured_streaming.py
With trigger(availableNow=True) the job processes every file that is
waiting, then stops: schedule it every few minutes like a batch job.
Switch to trigger(processingTime="1 minute") to keep it running non-stop.
"""

# SparkSession = entry point; F = built-in column functions.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
# Window (the window-FUNCTION spec) is only usable inside foreachBatch, see step 6.
from pyspark.sql.window import Window
# DeltaTable: MERGE into the status table (lesson 07).
from delta.tables import DeltaTable

# ------------------------------------------------------------------
# 1. Create the SparkSession with Delta Lake turned on (same as lesson 07)
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("structured_streaming")                   # name shown in the YARN / Spark UI
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .config("spark.sql.shuffle.partitions", "8")       # small state store, small files (lesson 06)
    .getOrCreate()
)

# Output tables and their CHECKPOINT folders.
# A checkpoint stores which input files were already processed, the
# watermark, and the running aggregation STATE. On restart the query
# continues exactly where it stopped: no lost and no double-counted data.
# Rule: ONE checkpoint per query, never shared, never deleted casually
# (deleting it = the query starts from scratch and reprocesses everything).
revenue_table_path = "s3://my-bucket/curated/revenue_10min/"
revenue_checkpoint = "s3://my-bucket/checkpoints/revenue_10min/"
status_table_path = "s3://my-bucket/curated/order_status/"
status_checkpoint = "s3://my-bucket/checkpoints/order_status/"

# ------------------------------------------------------------------
# 2. EXTRACT: readStream instead of read
#    A streaming DataFrame is an UNBOUNDED table: new files = new rows.
#    Spark checks the folder, and each check that finds new files becomes
#    a MICRO-BATCH processed like a small batch job.
#    - A schema is REQUIRED for file streams (no inferSchema): new files
#      must not be able to change the types of a running query.
#    - maxFilesPerTrigger caps how many new files go into one micro-batch,
#      so a backlog of 10,000 files does not become one giant batch.
# ------------------------------------------------------------------
order_events_df = (
    spark.readStream                                       # streaming reader
    .schema(
        "order_id INT, customer_id STRING, status STRING, amount DOUBLE, "
        "order_ts TIMESTAMP, updated_at TIMESTAMP"
    )
    .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")      # layout of the JSON timestamps
    .option("maxFilesPerTrigger", 1)                       # 1 file per micro-batch (demo; use more in prod)
    .json("s3://my-bucket/landing/order_events/")          # one JSON object per line
)
# Kafka alternative (same DataFrame code afterwards):
#   spark.readStream.format("kafka")
#     .option("kafka.bootstrap.servers", "broker1:9092")
#     .option("subscribe", "order_events")
#     .load()
#     .select(F.from_json(F.col("value").cast("string"), "<same DDL schema>").alias("e"))
#     .select("e.*")

# ------------------------------------------------------------------
# 3. QUERY A: WINDOWED REVENUE WITH A WATERMARK
#
#    EVENT TIME (order_ts, when the order happened) vs PROCESSING TIME
#    (when Spark sees the event). Business windows must use event time,
#    otherwise a late event would land in the wrong window.
#
#    F.window("order_ts", "10 minutes") = TUMBLING window: fixed,
#    non-overlapping 10-minute buckets (10:00-10:10, 10:10-10:20, ...).
#    (A third argument makes a SLIDING window, e.g. "10 minutes", "5 minutes".)
#
#    withWatermark("order_ts", "15 minutes") tells Spark:
#      "events can be up to 15 minutes late; after that, a window is final."
#    watermark = max(order_ts seen so far) - 15 minutes. Then Spark:
#      - can WRITE a window once watermark > window end (append mode),
#      - can DELETE that window's state, so memory does not grow forever,
#      - drops events older than the watermark (too late to count).
#    Trade-off: longer watermark = more late data accepted, but results
#    appear later and more state is kept.
# ------------------------------------------------------------------
revenue_10min_df = (
    order_events_df
    .filter(F.col("status") == "COMPLETED")                        # only revenue events
    .withWatermark("order_ts", "15 minutes")                       # lateness allowed (before groupBy!)
    .groupBy(F.window("order_ts", "10 minutes"))                   # 10-minute buckets of order time
    .agg(
        F.count("*").alias("order_count"),                         # completed orders in the window
        F.sum("amount").alias("revenue"),                          # revenue in the window
    )
    .select(
        F.col("window.start").alias("window_start"),               # window is a struct(start, end):
        F.col("window.end").alias("window_end"),                   # flatten it for the output table
        "order_count",
        "revenue",
    )
)

# ------------------------------------------------------------------
# 4. WRITE QUERY A
#    OUTPUT MODES (what is written each micro-batch):
#      append   -> only rows that are FINAL; each window written exactly once.
#                  Needs a watermark for aggregations. Right choice for files/Delta.
#      update   -> rows that CHANGED this batch (a window can be written many times).
#      complete -> the WHOLE result table every batch (only for small results).
#
#    TRIGGERS (when micro-batches run):
#      availableNow=True       -> process everything waiting, then STOP (scheduled jobs)
#      processingTime="1 minute" -> run a micro-batch every minute, forever
#      (no trigger)            -> start the next micro-batch as soon as one ends
#
#    Nothing runs until start(). start() returns a StreamingQuery handle
#    and the query runs in the background.
# ------------------------------------------------------------------
revenue_query = (
    revenue_10min_df
    .writeStream                                           # streaming writer
    .format("delta")                                       # Delta sink: exactly-once with the checkpoint
    .outputMode("append")                                  # write each window once, when final
    .option("checkpointLocation", revenue_checkpoint)      # progress + state, survives restarts
    .trigger(availableNow=True)                            # drain the backlog, then stop
    .queryName("windowed_revenue")                         # name shown in the Spark UI
    .start(revenue_table_path)                             # ACTION: the query starts here
)

# ------------------------------------------------------------------
# 5. QUERY B: CURRENT ORDER STATUS WITH foreachBatch + MERGE
#    Some things are NOT supported directly on a streaming DataFrame:
#    MERGE into a table, window FUNCTIONS like row_number (lesson 05),
#    writing to two places, calling a JDBC database, ...
#    foreachBatch solves this: Spark calls OUR function once per
#    micro-batch with a normal (static) DataFrame, so every batch
#    feature from lessons 01-08 works inside it.
# ------------------------------------------------------------------
def upsert_order_status(batch_df, batch_id):
    """Called once per micro-batch.
    batch_df = the new events of this micro-batch (a normal DataFrame)
    batch_id = increasing number of the micro-batch (0, 1, 2, ...)
    """
    batch_spark = batch_df.sparkSession          # the session that owns this batch

    # 5a. Dedupe inside the batch: newest event per order (lesson 05 / 07).
    #     row_number is allowed here because batch_df is NOT a streaming DataFrame.
    w_newest = Window.partitionBy("order_id").orderBy(F.col("updated_at").desc())
    latest_df = (
        batch_df
        .withColumn("rn", F.row_number().over(w_newest))   # 1 = newest event of the order
        .filter(F.col("rn") == 1)                          # one row per order_id (MERGE needs this)
        .drop("rn")
    )

    # 5b. First batch ever: create the table.
    if not DeltaTable.isDeltaTable(batch_spark, status_table_path):
        latest_df.write.format("delta").mode("overwrite").save(status_table_path)
        return                                             # nothing to merge into yet

    # 5c. Later batches: MERGE, only taking NEWER events (lesson 07).
    #     The updated_at check also makes a REPLAYED batch harmless:
    #     if the job crashes after the MERGE but before the checkpoint is
    #     saved, Spark reruns the same batch_id, and nothing is newer.
    (
        DeltaTable.forPath(batch_spark, status_table_path).alias("t")
        .merge(latest_df.alias("s"), "t.order_id = s.order_id")   # match on the order
        .whenMatchedUpdateAll(condition="s.updated_at > t.updated_at")   # newer status wins
        .whenNotMatchedInsertAll()                                       # new order
        .execute()
    )
    # Note: query B has NO watermark, so the very late order 6 is still
    # upserted here, while query A dropped it. No watermark is fine here
    # because this query keeps no state between batches.


status_query = (
    order_events_df
    .writeStream
    .foreachBatch(upsert_order_status)                     # our function handles each micro-batch
    .option("checkpointLocation", status_checkpoint)       # its OWN checkpoint (never shared with A)
    .trigger(availableNow=True)                            # drain the backlog, then stop
    .queryName("order_status_upsert")
    .start()                                               # ACTION: no path, the function writes
)
# The two queries read the same folder independently: each tracks its own
# processed files in its own checkpoint.

# ------------------------------------------------------------------
# 6. WAIT and MONITOR
#    awaitTermination() blocks until the query stops (with availableNow:
#    when the backlog is processed; with processingTime: never, unless it fails).
#    If a query fails, awaitTermination() raises its error, so the
#    spark-submit step fails and EMR / your scheduler can alert.
#    recentProgress = list of per-micro-batch reports (rows read, durations,
#    watermark, state size). The Spark UI has a "Structured Streaming" tab
#    with the same numbers as charts.
# ------------------------------------------------------------------
for query in [revenue_query, status_query]:
    query.awaitTermination()                                           # wait for this query to finish
    batches = query.recentProgress                                     # one dict per micro-batch
    rows_read = sum(p["numInputRows"] for p in batches)                # total events processed
    print(f"{query.name:<20} batches run: {len(batches)}  rows read: {rows_read}")

# ------------------------------------------------------------------
# 7. LOOK AT THE RESULTS (normal batch reads of the Delta tables)
# ------------------------------------------------------------------
spark.read.format("delta").load(revenue_table_path).orderBy("window_start").show(truncate=False)
spark.read.format("delta").load(status_table_path).orderBy("order_id").show(truncate=False)

spark.stop()   # release cluster resources
