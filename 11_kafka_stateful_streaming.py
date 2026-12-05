"""
11 - KAFKA PART 2: STATEFUL STREAMING
     streaming dedup, Avro + schema registry, stream-stream join, unpaid alerts
===============================================================================

PROBLEM STATEMENT
-----------------
Lesson 10 publishes clean orders to the topic "orders_enriched". The payment
service publishes payments to the topic "payments", encoded as AVRO through
a Confluent-compatible schema registry.

The finance team wants, in near real time:
  - PAID:            an order with a payment of the same amount,
  - AMOUNT_MISMATCH: an order with a payment of a different amount,
  - UNPAID:          an order with NO payment within 30 minutes (an alert).

Complications:
  1. Lesson 10's Kafka sink is AT-LEAST-ONCE, so the same order can arrive
     twice. Payments can be duplicated by producer retries as well.
     Each order must be reported exactly once.
  2. Orders and payments are TWO STREAMS. A payment can arrive before or
     after its order, and either one can be late.
  3. "No payment within 30 minutes" can only be decided once Spark is sure
     no more payments for that window can arrive: that needs WATERMARKS.
  4. Spark must REMEMBER unmatched orders and payments between
     micro-batches (STATE), without that memory growing forever.

Build a streaming job that:
  1. reads orders (JSON) and payments (Avro) from Kafka,
  2. removes duplicates in each stream within the watermark,
  3. LEFT OUTER joins orders to payments made 0-30 minutes after the order,
  4. labels each order PAID / AMOUNT_MISMATCH / UNPAID,
  5. writes PAID rows to topic "orders_paid" and the rest to
     "payment_alerts", in one query (per-row topic column, lesson 10).

CONCEPTS: stateful operators and the state store (RocksDB),
dropDuplicatesWithinWatermark, Avro + Confluent wire format (5-byte header),
from_avro, watermarks on both join sides, time-range join conditions,
when outer-join null rows are emitted, global watermark (min of the inputs),
state monitoring.

REQUIREMENTS: Spark 3.5+ (EMR 7.x) for dropDuplicatesWithinWatermark and
chaining several stateful operators in one query.

EXAMPLE INPUT 1: topic "orders_enriched" (JSON, from lesson 10)
---------------
key  value
C1   {"order_id":1,"customer_id":"C1","status":"COMPLETED","amount":100.0,"order_ts":"2026-12-05 10:01:00",...}
C1   {"order_id":1,"customer_id":"C1","status":"COMPLETED","amount":100.0,"order_ts":"2026-12-05 10:01:00",...}  <- duplicate (retry)
C3   {"order_id":3,"customer_id":"C3","status":"PENDING","amount":70.0,"order_ts":"2026-12-05 10:03:00",...}
C9   {"order_id":4,"customer_id":"C9","status":"COMPLETED","amount":20.0,"order_ts":"2026-12-05 10:04:00",...}  <- never paid
C2   {"order_id":9,"customer_id":"C2","status":"COMPLETED","amount":40.0,"order_ts":"2026-12-05 10:50:00",...}  <- arrives later

EXAMPLE INPUT 2: topic "payments" (Avro; decoded values shown)
---------------
payment_id order_id amount payment_ts
P1         1        100.0  2026-12-05 10:05:00     <- pays order 1 in full
P2         3        65.0   2026-12-05 10:10:00     <- pays order 3, wrong amount
P9         9        40.0   2026-12-05 10:51:00     <- arrives later, pays order 9

EXAMPLE OUTPUT (all rows, as they appear across micro-batches)
--------------
topic            value
orders_paid      {"order_id":1,"customer_id":"C1","order_amount":100.0,"order_ts":"2026-12-05 10:01:00","payment_id":"P1","paid_amount":100.0,"payment_ts":"2026-12-05 10:05:00","payment_status":"PAID"}
payment_alerts   {"order_id":3,"customer_id":"C3","order_amount":70.0,"order_ts":"2026-12-05 10:03:00","payment_id":"P2","paid_amount":65.0,"payment_ts":"2026-12-05 10:10:00","payment_status":"AMOUNT_MISMATCH"}
orders_paid      {"order_id":9,...,"payment_id":"P9","paid_amount":40.0,...,"payment_status":"PAID"}
payment_alerts   {"order_id":4,"customer_id":"C9","order_amount":20.0,"order_ts":"2026-12-05 10:04:00","payment_id":null,"paid_amount":null,"payment_ts":null,"payment_status":"UNPAID"}

Order 1 appears ONCE (duplicate removed).
WHEN each row appears:
  - Matches (orders 1, 3, 9) are written in the micro-batch where both sides have arrived.
  - The UNPAID row for order 4 is written LATER: only once the watermark
    passes 10:04 + 30 min = 10:34 can Spark be sure no payment is coming.
    With a 10-minute watermark that happens after events past ~10:44 arrive
    on BOTH topics (here: order 9 at 10:50 and payment P9 at 10:51).
    If no new events arrive, the alert waits: watermarks only move with data.

HOW TO RUN (on EMR 7.x)
----------
Kafka and Avro connectors, matching your cluster's Spark version
(see: spark-submit --version):
  spark-submit \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:<spark-version>,org.apache.spark:spark-avro_2.12:<spark-version> \
    11_kafka_stateful_streaming.py
For MSK IAM authentication, add the aws-msk-iam-auth jar (see lesson 10).
"""

# SparkSession = entry point; F = built-in column functions.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
# from_avro decodes Avro bytes into a struct (needs the spark-avro package).
from pyspark.sql.avro.functions import from_avro

# ------------------------------------------------------------------
# 1. Create the SparkSession
#    STATE: dedup and stream-stream joins must remember rows between
#    micro-batches (seen order_ids, orders still waiting for a payment).
#    That memory is the STATE STORE, saved in the checkpoint on every batch.
#    The default store keeps all state in executor JVM memory; RocksDB keeps
#    it on local disk with a small memory cache, so large state does not
#    cause long garbage-collection pauses or out-of-memory errors.
#    shuffle.partitions = number of state partitions. It is FIXED once the
#    query has a checkpoint: changing it later needs a new checkpoint.
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("kafka_stateful_streaming")
    .config(
        "spark.sql.streaming.stateStore.providerClass",
        "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider",
    )
    .config("spark.sql.shuffle.partitions", "8")       # state partitions (fixed per checkpoint)
    .config("spark.sql.session.timeZone", "UTC")       # parse / print timestamps in UTC
    .getOrCreate()
)

# Plain Python settings (not DataFrames).
kafka_bootstrap_servers = "b-1.my-msk.xxxxxx.kafka.us-east-1.amazonaws.com:9098"
kafka_security_options = {                             # MSK IAM auth, same as lesson 10
    "kafka.security.protocol": "SASL_SSL",
    "kafka.sasl.mechanism": "AWS_MSK_IAM",
    "kafka.sasl.jaas.config": "software.amazon.msk.auth.iam.IAMLoginModule required;",
    "kafka.sasl.client.callback.handler.class": "software.amazon.msk.auth.iam.IAMClientCallbackHandler",
}
checkpoint_path = "s3://my-bucket/checkpoints/order_payment_matching/"


def read_kafka_topic(topic):
    """Return a streaming DataFrame of one Kafka topic (columns as in lesson 10)."""
    return (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", kafka_bootstrap_servers)
        .options(**kafka_security_options)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")         # first run only; then the checkpoint decides
        .option("maxOffsetsPerTrigger", 10000)         # steady micro-batch size
        .load()
    )


# ------------------------------------------------------------------
# 2. ORDERS STREAM: JSON (same parsing as lesson 10)
# ------------------------------------------------------------------
order_schema = "order_id INT, customer_id STRING, amount DOUBLE, order_ts TIMESTAMP"
# from_json ignores JSON fields not in the schema (status, customer_name, city):
# we only declare what this job needs.

orders_df = (
    read_kafka_topic("orders_enriched")
    .select(
        F.from_json(
            F.col("value").cast("string"),                         # bytes -> JSON text -> struct
            order_schema,
            {"timestampFormat": "yyyy-MM-dd HH:mm:ss"},
        ).alias("o")
    )
    .select("o.*")                                                 # struct fields -> top-level columns
    .filter(F.col("order_id").isNotNull())                         # lesson 10 already routed bad rows to the DLQ
)

# ------------------------------------------------------------------
# 3. PAYMENTS STREAM: AVRO WITH A SCHEMA REGISTRY
#    Avro = compact binary format; the schema is NOT inside each message.
#    Confluent "wire format" (used by Confluent and compatible registries):
#      byte 0      magic byte (always 0)
#      bytes 1-4   schema ID in the registry
#      bytes 5..   the Avro-encoded record
#    Spark's from_avro expects ONLY the Avro part, so we cut off the first
#    5 bytes. substring on binary is 1-based: start at byte 6.
#
#    The reader schema below is fixed in code. That works as long as the
#    producers' schema changes are backward compatible. Alternatives: fetch
#    the latest schema from the registry when the job starts, e.g.
#      requests.get("http://<registry>:8081/subjects/payments-value/versions/latest").json()["schema"]
#    or use a library such as ABRiS that resolves the schema ID per message.
#    (AWS Glue Schema Registry uses a different header and its own library.)
#
#    payment_ts is an Avro long with logicalType timestamp-millis, which
#    from_avro turns into a Spark TIMESTAMP automatically.
# ------------------------------------------------------------------
payment_avro_schema = """
{
  "type": "record",
  "name": "Payment",
  "fields": [
    {"name": "payment_id", "type": "string"},
    {"name": "order_id",   "type": "int"},
    {"name": "amount",     "type": "double"},
    {"name": "payment_ts", "type": {"type": "long", "logicalType": "timestamp-millis"}}
  ]
}
"""

payments_df = (
    read_kafka_topic("payments")
    .select(
        from_avro(
            F.expr("substring(value, 6, length(value) - 5)"),     # drop the 5-byte registry header
            payment_avro_schema,                                   # reader schema (JSON string)
            {"mode": "PERMISSIVE"},                                # bad record -> null, do not fail the job
        ).alias("p")
    )
    .filter(F.col("p").isNotNull())                                # drop undecodable messages
                                                                   # (in production: route them to a DLQ, lesson 10)
    .select("p.*")                                                 # payment_id, order_id, amount, payment_ts
)

# ------------------------------------------------------------------
# 4. WATERMARKS + STREAMING DEDUP
#    The watermark (lesson 09) tells each stateful operator how long to
#    keep state: "events are at most 10 minutes late".
#
#    dropDuplicatesWithinWatermark(["order_id"]):
#      keeps the FIRST row per order_id and drops later copies, remembering
#      each order_id until the watermark passes its event time (+ delay).
#      Duplicates do not need identical timestamps.
#    The older alternative, dropDuplicates(["order_id", "order_ts"]), needs the
#    event-time column in the key and only catches copies with the SAME order_ts.
#    Plain dropDuplicates(["order_id"]) with NO watermark is a trap: it
#    remembers every order_id forever, and the state grows without limit.
#
#    Example: the second copy of order 1 is dropped.
# ------------------------------------------------------------------
orders_dedup_df = (
    orders_df
    .withWatermark("order_ts", "10 minutes")                       # orders up to 10 min late are accepted
    .dropDuplicatesWithinWatermark(["order_id"])                   # one row per order_id
)

payments_dedup_df = (
    payments_df
    .withWatermark("payment_ts", "10 minutes")                     # payments up to 10 min late are accepted
    .dropDuplicatesWithinWatermark(["payment_id"])                 # one row per payment_id
)

# ------------------------------------------------------------------
# 5. STREAM-STREAM JOIN (LEFT OUTER) WITH A TIME RANGE
#    Unlike the stream-static join of lesson 10, BOTH sides are streams:
#    an order may arrive before its payment or after it, so Spark keeps
#    unmatched rows of BOTH sides in state, waiting for a partner.
#
#    To ever DELETE that state, Spark needs:
#      a) a watermark on both sides (step 4), and
#      b) a TIME-RANGE condition linking the two event times:
#           order_ts <= payment_ts <= order_ts + 30 minutes
#    Together they tell Spark when a row can no longer find a partner.
#
#    LEFT OUTER: orders without a payment are still output, with nulls in
#    the payment columns, but only once the watermark proves no payment can
#    still match (order_ts + 30 min has passed). Matched rows come out right away.
#
#    GLOBAL WATERMARK: with several inputs, Spark uses the MINIMUM of their
#    watermarks by default (spark.sql.streaming.multipleWatermarkPolicy=min),
#    so a quiet topic holds results back. That is the safe choice.
#
#    Aliases o / p avoid ambiguity: both sides have order_id and amount.
# ------------------------------------------------------------------
o = orders_dedup_df.alias("o")
p = payments_dedup_df.alias("p")

joined_df = o.join(
    p,
    on=(
        (F.col("o.order_id") == F.col("p.order_id"))                               # same order
        & (F.col("p.payment_ts") >= F.col("o.order_ts"))                           # paid after ordering
        & (F.col("p.payment_ts") <= F.col("o.order_ts") + F.expr("INTERVAL 30 MINUTES"))   # within 30 minutes
    ),
    how="leftOuter",                                                               # keep unpaid orders
)
# Note: if an order gets TWO different payments in the window, it is
# output twice (once per payment), like any join.

# ------------------------------------------------------------------
# 6. LABEL EACH ORDER
#    No payment          -> UNPAID
#    Amounts differ      -> AMOUNT_MISMATCH (compare with a small tolerance:
#                           doubles like 0.1 + 0.2 are not exactly 0.3)
#    Otherwise           -> PAID
# ------------------------------------------------------------------
payment_status = (
    F.when(F.col("p.payment_id").isNull(), F.lit("UNPAID"))
     .when(F.abs(F.col("o.amount") - F.col("p.amount")) > 0.01, F.lit("AMOUNT_MISMATCH"))
     .otherwise(F.lit("PAID"))
)

matched_df = joined_df.select(
    F.col("o.order_id").alias("order_id"),
    F.col("o.customer_id").alias("customer_id"),
    F.col("o.amount").alias("order_amount"),
    F.col("o.order_ts").alias("order_ts"),
    F.col("p.payment_id").alias("payment_id"),
    F.col("p.amount").alias("paid_amount"),
    F.col("p.payment_ts").alias("payment_ts"),
    payment_status.alias("payment_status"),
)

# ------------------------------------------------------------------
# 7. ROUTE TO KAFKA (same pattern as lesson 10)
#    PAID -> orders_paid; UNPAID / AMOUNT_MISMATCH -> payment_alerts.
#    key = order_id: every message about one order goes to the same partition.
# ------------------------------------------------------------------
kafka_output_df = matched_df.select(
    F.when(F.col("payment_status") == "PAID", F.lit("orders_paid"))
     .otherwise(F.lit("payment_alerts")).alias("topic"),                 # per-row destination
    F.col("order_id").cast("string").alias("key"),                       # message key
    F.to_json(
        F.struct(*matched_df.columns),                                   # every column into the JSON body
        {"timestampFormat": "yyyy-MM-dd HH:mm:ss", "ignoreNullFields": "false"},
    ).alias("value"),
)

# ------------------------------------------------------------------
# 8. START THE QUERY
#    outputMode("append") is the ONLY mode allowed for stream-stream joins:
#    a joined row, once written, is final.
#    ONE checkpoint holds the offsets of BOTH topics plus all the state
#    (dedup keys, unmatched orders and payments). Changing the query's
#    stateful logic (keys, join condition, watermark columns) usually
#    needs a new checkpoint.
# ------------------------------------------------------------------
matching_query = (
    kafka_output_df
    .writeStream
    .format("kafka")
    .option("kafka.bootstrap.servers", kafka_bootstrap_servers)
    .options(**kafka_security_options)
    .option("checkpointLocation", checkpoint_path)
    .outputMode("append")
    .trigger(processingTime="30 seconds")
    .queryName("order_payment_matching")
    .start()                                                             # ACTION: query starts
)

# ------------------------------------------------------------------
# 9. MONITOR STATE, THEN KEEP RUNNING
#    lastProgress["stateOperators"] reports, per stateful operator
#    (2 dedups + 1 join here): numRowsTotal (rows held in state),
#    memoryUsedBytes, numRowsDroppedByWatermark (late rows ignored).
#    numRowsTotal growing forever = a missing watermark or time condition.
#    The Spark UI "Structured Streaming" tab shows the same numbers.
#    awaitTermination(timeout) returns False while the query is still running.
# ------------------------------------------------------------------
while not matching_query.awaitTermination(300):                          # wake up every 5 minutes
    progress = matching_query.lastProgress                               # latest micro-batch report (dict)
    if progress:                                                         # None before the first batch
        for state_op in progress["stateOperators"]:
            print(
                f"{state_op['operatorName']:<32}"
                f" rows in state: {state_op['numRowsTotal']:>8}"
                f"  dropped as too late: {state_op.get('numRowsDroppedByWatermark', 0)}"
            )
