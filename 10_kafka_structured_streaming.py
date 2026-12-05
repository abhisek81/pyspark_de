"""
10 - KAFKA + STRUCTURED STREAMING: parse, validate, enrich, route, archive
==========================================================================

PROBLEM STATEMENT
-----------------
The order service now publishes every order as a JSON message to the Kafka
topic "orders_raw" (on Amazon MSK). Several teams consume order data, and
they want it CLEAN and ENRICHED, also as a Kafka topic, within seconds.

Messages are not always good: a client bug can send "amount":"fifty", or
something that is not JSON at all. One bad message must NOT stop the
pipeline, and must NOT be silently lost.

Build a streaming job that:
  A. ARCHIVES every raw message, untouched, with its Kafka partition and
     offset, to a Delta "bronze" table, so any day can be replayed later.
  B. PARSES the JSON, VALIDATES it, ENRICHES valid orders with the customer
     name and city from the dim_customers table (lesson 08), and writes:
       - valid orders   -> topic "orders_enriched" (key = customer_id)
       - invalid orders -> topic "orders_dlq" (dead-letter queue) with the
                           raw message, the reason, and where it came from.
     Both topics are written by ONE query, using a per-row "topic" column.

CONCEPTS: Kafka source columns (key, value, topic, partition, offset,
timestamp), binary -> string -> from_json, startingOffsets,
maxOffsetsPerTrigger, failOnDataLoss, where Spark keeps Kafka offsets
(checkpoint, not consumer group), dead-letter queue, stream-static join,
Kafka sink (value / key / topic columns), to_json, message keys and
partition ordering, at-least-once delivery, MSK IAM authentication.

EXAMPLE INPUT: messages on topic "orders_raw"
-------------
partition offset key   value
0         100    C1    {"order_id":1,"customer_id":"C1","status":"COMPLETED","amount":100.0,"order_ts":"2026-12-05 10:01:00"}
0         101    C2    {"order_id":2,"customer_id":"C2","status":"COMPLETED","amount":"fifty","order_ts":"2026-12-05 10:02:00"}
1         57     C3    {"order_id":3,"customer_id":"C3","status":"PENDING","amount":70.0,"order_ts":"2026-12-05 10:03:00"}
1         58     null  hello
1         59     C9    {"order_id":4,"customer_id":"C9","status":"COMPLETED","amount":20.0,"order_ts":"2026-12-05 10:04:00"}

EXAMPLE INPUT: dim_customers, current rows (Delta table from lesson 08)
-------------
C1 Asha  Pune
C2 Ravi  Delhi
C3 Meera Chennai          (C9 does not exist)

EXAMPLE OUTPUT A: bronze Delta table (every message, nothing parsed)
----------------
+-----------+---------+------+----+---------------------------------+-------------------+-----------+
|topic      |partition|offset|key |value                            |kafka_ts           |ingest_date|
+-----------+---------+------+----+---------------------------------+-------------------+-----------+
|orders_raw |0        |100   |C1  |{"order_id":1,"customer_id":...  |2026-12-05 10:01:02|2026-12-05 |
|orders_raw |0        |101   |C2  |{"order_id":2,...,"amount":"f... |2026-12-05 10:02:01|2026-12-05 |
|orders_raw |1        |57    |C3  |{"order_id":3,...                |2026-12-05 10:03:01|2026-12-05 |
|orders_raw |1        |58    |null|hello                            |2026-12-05 10:03:30|2026-12-05 |
|orders_raw |1        |59    |C9  |{"order_id":4,...                |2026-12-05 10:04:02|2026-12-05 |
+-----------+---------+------+----+---------------------------------+-------------------+-----------+

EXAMPLE OUTPUT B1: topic "orders_enriched"  (3 messages)
----------------
key  value
C1   {"order_id":1,"customer_id":"C1","status":"COMPLETED","amount":100.0,"order_ts":"2026-12-05 10:01:00","customer_name":"Asha","city":"Pune"}
C3   {"order_id":3,"customer_id":"C3","status":"PENDING","amount":70.0,"order_ts":"2026-12-05 10:03:00","customer_name":"Meera","city":"Chennai"}
C9   {"order_id":4,"customer_id":"C9","status":"COMPLETED","amount":20.0,"order_ts":"2026-12-05 10:04:00","customer_name":null,"city":null}
     (C9 is a valid order with an unknown customer: kept, with null customer fields)

EXAMPLE OUTPUT B2: topic "orders_dlq"  (2 messages)
----------------
key  value
C2   {"raw_value":"{\"order_id\":2,...\"amount\":\"fifty\",...}","error":"invalid fields: amount","source_topic":"orders_raw","source_partition":0,"source_offset":101}
null {"raw_value":"hello","error":"invalid fields: order_id,amount,order_ts","source_topic":"orders_raw","source_partition":1,"source_offset":58}

Check the output topics from a Kafka client machine, e.g.:
  kafka-console-consumer.sh --bootstrap-server <brokers> --topic orders_enriched \
      --from-beginning --property print.key=true

HOW TO RUN (on EMR, with Delta enabled as in lesson 07)
----------
The Kafka connector is not on the default classpath; add it with --packages,
using your cluster's Spark version (see: spark-submit --version), e.g.:
  spark-submit \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:<spark-version> \
    10_kafka_structured_streaming.py
The job runs until it is stopped or fails (processingTime trigger).
For MSK with IAM auth, also add the aws-msk-iam-auth jar and the options in step 2.
"""

# SparkSession = entry point; F = built-in column functions.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ------------------------------------------------------------------
# 1. Create the SparkSession with Delta Lake turned on (same as lesson 07)
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("kafka_structured_streaming")             # name shown in the YARN / Spark UI
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .config("spark.sql.shuffle.partitions", "8")       # small data per micro-batch
    .config("spark.sql.session.timeZone", "UTC")       # timestamps parsed/printed in UTC, no surprises
    .getOrCreate()
)

# Plain Python settings (not DataFrames).
kafka_bootstrap_servers = "b-1.my-msk.xxxxxx.kafka.us-east-1.amazonaws.com:9098"   # your MSK brokers
input_topic = "orders_raw"
enriched_topic = "orders_enriched"
dlq_topic = "orders_dlq"

bronze_table_path = "s3://my-bucket/bronze/orders_raw_kafka/"
bronze_checkpoint = "s3://my-bucket/checkpoints/orders_raw_kafka_bronze/"
routed_checkpoint = "s3://my-bucket/checkpoints/orders_enriched_kafka/"
dim_customers_path = "s3://my-bucket/curated/dim_customers/"        # SCD2 table from lesson 08

# ------------------------------------------------------------------
# 2. KAFKA CONNECTION / SECURITY OPTIONS
#    Every option starting with "kafka." is passed straight to the Kafka
#    client. Amazon MSK with IAM authentication (port 9098) needs these
#    four, plus the aws-msk-iam-auth jar on the classpath.
#    For a local / plaintext Kafka, use an empty dict and port 9092.
# ------------------------------------------------------------------
kafka_security_options = {
    "kafka.security.protocol": "SASL_SSL",                       # encrypted + authenticated
    "kafka.sasl.mechanism": "AWS_MSK_IAM",                       # use the EMR role's IAM identity
    "kafka.sasl.jaas.config": "software.amazon.msk.auth.iam.IAMLoginModule required;",
    "kafka.sasl.client.callback.handler.class": "software.amazon.msk.auth.iam.IAMClientCallbackHandler",
}

# ------------------------------------------------------------------
# 3. EXTRACT: read the Kafka topic as a stream
#    Every Kafka record becomes one row with FIXED columns:
#      key BINARY, value BINARY, topic STRING, partition INT, offset LONG,
#      timestamp TIMESTAMP, timestampType INT
#    Kafka only stores bytes: we decide how to decode them (step 4).
#
#    startingOffsets: where to start the VERY FIRST time the query runs
#      "latest"   -> only new messages (default for streaming)
#      "earliest" -> everything still retained in the topic
#      JSON       -> exact offsets per partition, e.g. {"orders_raw":{"0":100,"1":57}}
#    After the first run it is IGNORED: the checkpoint remembers the
#    offsets and the query resumes from there.
#
#    WHERE ARE OFFSETS KEPT? In the CHECKPOINT, not in a Kafka consumer
#    group. Spark does not commit offsets to Kafka, so "consumer lag"
#    tools will not show this job; use the Spark UI / query progress
#    instead. Deleting the checkpoint = starting again from startingOffsets.
#
#    maxOffsetsPerTrigger: cap on messages per micro-batch, so a backlog
#    (e.g. after downtime) is processed in steady steps, not one huge batch.
#
#    failOnDataLoss: if offsets we still need were already deleted by Kafka
#    retention, "true" stops the query (safe default, you notice the gap);
#    "false" skips the gap and continues.
# ------------------------------------------------------------------
kafka_raw_df = (
    spark.readStream
    .format("kafka")                                           # Kafka source (spark-sql-kafka package)
    .option("kafka.bootstrap.servers", kafka_bootstrap_servers)
    .options(**kafka_security_options)                         # the auth options from step 2
    .option("subscribe", input_topic)                          # one topic; comma list or subscribePattern also work
    .option("startingOffsets", "earliest")                     # first run only, see above
    .option("maxOffsetsPerTrigger", 10000)                     # at most 10k messages per micro-batch
    .option("failOnDataLoss", "true")                          # stop loudly if data was lost
    .load()
)

# ------------------------------------------------------------------
# 4. DECODE BYTES TO STRINGS
#    key/value are BINARY; our producer sends UTF-8 text, so cast to string.
#    (Avro / Protobuf producers would need from_avro / from_protobuf instead.)
#    Kafka metadata is kept: we need partition + offset for the DLQ and archive.
# ------------------------------------------------------------------
kafka_messages_df = kafka_raw_df.select(
    F.col("key").cast("string").alias("key"),          # e.g. "C1" (null if the producer sent no key)
    F.col("value").cast("string").alias("value"),      # the JSON text
    "topic",                                           # orders_raw
    "partition",                                       # Kafka partition number
    "offset",                                          # position inside that partition
    F.col("timestamp").alias("kafka_ts"),              # when Kafka received the message
)

# ------------------------------------------------------------------
# 5. QUERY A: BRONZE ARCHIVE (raw messages to Delta)
#    Store messages exactly as received, BEFORE any parsing, so a bug in
#    the parsing logic can be fixed and the data REPLAYED from this table
#    even after Kafka retention (often 7 days) has deleted it.
#    (topic, partition, offset) uniquely identifies a Kafka message.
# ------------------------------------------------------------------
bronze_query = (
    kafka_messages_df
    .withColumn("ingest_date", F.to_date("kafka_ts"))        # partition column (lesson 06)
    .writeStream
    .format("delta")
    .outputMode("append")                                    # raw rows are only ever added
    .partitionBy("ingest_date")                              # one folder per day
    .option("checkpointLocation", bronze_checkpoint)         # this query's own offsets
    .trigger(processingTime="1 minute")                      # bigger batches = fewer small files
    .queryName("kafka_bronze_archive")
    .start(bronze_table_path)                                # ACTION: query starts
)

# ------------------------------------------------------------------
# 6. QUERY B, STEP 1: PARSE THE JSON
#    from_json(text, schema) turns the JSON string into a STRUCT column.
#    If the text is not valid JSON, or a field has the wrong type
#    ("amount":"fifty"), the affected fields come back NULL; the job
#    does NOT fail. That is why we validate next.
# ------------------------------------------------------------------
order_schema = "order_id INT, customer_id STRING, status STRING, amount DOUBLE, order_ts TIMESTAMP"

parsed_df = kafka_messages_df.withColumn(
    "order",
    F.from_json(
        "value",                                              # the JSON text column
        order_schema,                                         # DDL string schema (lesson 03)
        {"timestampFormat": "yyyy-MM-dd HH:mm:ss"},           # how order_ts is written
    ),
)

# ------------------------------------------------------------------
# 7. QUERY B, STEP 2: VALIDATE
#    Required fields must be present and correctly typed (non-null after parsing).
#    error_fields lists every bad field, e.g. "amount" or "order_id,amount,order_ts".
#    concat_ws skips nulls, so fields that passed (when(...) = null) are left out.
#    A valid row gets an empty string.
# ------------------------------------------------------------------
error_fields = F.concat_ws(
    ",",
    F.when(F.col("order.order_id").isNull(), F.lit("order_id")),   # null -> name of the bad field
    F.when(F.col("order.amount").isNull(), F.lit("amount")),
    F.when(F.col("order.order_ts").isNull(), F.lit("order_ts")),
)

validated_df = parsed_df.withColumn("error_fields", error_fields)
is_valid = F.col("error_fields") == ""                              # reusable boolean condition

# ------------------------------------------------------------------
# 8. QUERY B, STEP 3: ENRICH WITH A STREAM-STATIC JOIN
#    Join each streaming order with the CURRENT customer rows (lesson 08).
#    The customers side is a normal batch read ("static").
#    Because it is a Delta table, each micro-batch uses its latest version,
#    so customer changes show up without restarting the stream.
#    A LEFT join keeps valid orders whose customer is unknown (C9), and
#    keeps invalid rows too (they have no customer_id match anyway).
#    The small dimension is broadcast to avoid shuffling the stream (lesson 04).
# ------------------------------------------------------------------
current_customers_df = (
    spark.read.format("delta").load(dim_customers_path)
    .filter(F.col("is_current"))                              # one row per customer
    .select("customer_id", "customer_name", "city")           # only the columns we add
)

enriched_df = validated_df.join(
    F.broadcast(current_customers_df),
    on=F.col("order.customer_id") == current_customers_df["customer_id"],
    how="left",
)

# ------------------------------------------------------------------
# 9. QUERY B, STEP 4: BUILD KAFKA OUTPUT ROWS (topic, key, value)
#    The Kafka SINK expects these columns:
#      value  (required) STRING or BINARY: the message body
#      key    (optional) STRING or BINARY: decides the target partition
#      topic  (optional) STRING: per-row destination topic
#    With a "topic" COLUMN (and no "topic" option), ONE query can write to
#    several topics: valid rows -> orders_enriched, invalid -> orders_dlq.
#
#    KEY = customer_id: Kafka sends equal keys to the same partition, so
#    all orders of one customer stay IN ORDER for downstream consumers.
#
#    to_json(struct) turns columns back into JSON text.
#      ignoreNullFields=false keeps "city":null instead of dropping the field,
#      so consumers always see the same set of fields.
# ------------------------------------------------------------------
to_json_options = {
    "timestampFormat": "yyyy-MM-dd HH:mm:ss",                 # same format as the input
    "ignoreNullFields": "false",                              # keep null fields in the JSON
}

valid_value = F.to_json(
    F.struct(                                                  # the fields of the output message
        F.col("order.order_id").alias("order_id"),
        F.col("order.customer_id").alias("customer_id"),
        F.col("order.status").alias("status"),
        F.col("order.amount").alias("amount"),
        F.col("order.order_ts").alias("order_ts"),
        F.col("customer_name"),                                # from the dimension (null if unknown)
        F.col("city"),
    ),
    to_json_options,
)

dlq_value = F.to_json(
    F.struct(
        F.col("value").alias("raw_value"),                     # the original message, untouched
        F.concat(F.lit("invalid fields: "), F.col("error_fields")).alias("error"),   # why it failed
        F.col("topic").alias("source_topic"),                  # where to find the original:
        F.col("partition").alias("source_partition"),          # topic + partition + offset
        F.col("offset").alias("source_offset"),
    ),
    to_json_options,
)

kafka_output_df = enriched_df.select(
    F.when(is_valid, F.lit(enriched_topic)).otherwise(F.lit(dlq_topic)).alias("topic"),   # route
    F.when(is_valid, F.col("order.customer_id"))
     .otherwise(F.col("key")).alias("key"),                    # DLQ keeps the original key
    F.when(is_valid, valid_value).otherwise(dlq_value).alias("value"),
)

# ------------------------------------------------------------------
# 10. QUERY B: WRITE TO KAFKA
#     The Kafka sink is AT-LEAST-ONCE: if a micro-batch fails halfway and
#     is retried, some messages can be written twice. Consumers should be
#     idempotent, e.g. dedupe or upsert by order_id (lessons 07 and 09).
#     (Reading from Kafka with a checkpoint is exactly-once; writing is not.)
# ------------------------------------------------------------------
routed_query = (
    kafka_output_df
    .writeStream
    .format("kafka")                                           # Kafka sink
    .option("kafka.bootstrap.servers", kafka_bootstrap_servers)
    .options(**kafka_security_options)                         # same auth as the reader
    .option("checkpointLocation", routed_checkpoint)           # this query's OWN checkpoint
    .outputMode("append")                                      # every row is a new message
    .trigger(processingTime="10 seconds")                      # low latency for downstream teams
    .queryName("kafka_enrich_and_route")
    .start()                                                   # ACTION: no path, topics come from the rows
)

# ------------------------------------------------------------------
# 11. KEEP THE JOB RUNNING
#     Both queries read orders_raw INDEPENDENTLY, each with its own offsets.
#     awaitAnyTermination() blocks until ANY query stops. If one fails, it
#     raises that error, spark-submit fails, and EMR / the scheduler can
#     alert and restart it. On restart both resume from their checkpoints.
#
#     Debug tip: a BATCH read of a Kafka topic (spark.read.format("kafka")
#     with startingOffsets / endingOffsets) shows a fixed range of messages
#     with .show(), without touching any checkpoint.
# ------------------------------------------------------------------
spark.streams.awaitAnyTermination()
