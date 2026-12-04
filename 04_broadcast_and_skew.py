"""
04 - BROADCAST JOINS, AQE, SKEW DETECTION AND SALTING
=====================================================

PROBLEM STATEMENT
-----------------
The join from 03 is now running on production volumes:
  - orders:    hundreds of millions of rows (big)
  - customers: a few thousand rows (small)

Two things make the job slow:
  1. A normal join (SortMergeJoin) SHUFFLES both tables across the network
     so matching keys land on the same executor. Shuffling the huge orders
     table just to match a tiny customers table is wasted work.
  2. One customer (a big marketplace seller, say C1) owns a large share of
     all orders. During the join, ALL of C1's rows go to ONE task. That task
     runs for an hour while the other tasks finish in seconds (DATA SKEW).

Build a Spark job that:
  1. joins orders to customers with a BROADCAST join (no shuffle of orders),
  2. checks the physical plan to prove which join strategy Spark used,
  3. finds skewed keys by counting rows per customer_id,
  4. shows manual SALTING, the fix for skew when the other side is too big
     to broadcast,
  5. writes the enriched orders to s3://my-bucket/curated/orders_enriched/.

CONCEPTS: BroadcastHashJoin vs SortMergeJoin, F.broadcast hint,
autoBroadcastJoinThreshold, Adaptive Query Execution (AQE), explain(),
skew detection, salting with rand() + explode().

EXAMPLE INPUT 1  (s3://my-bucket/raw/orders/), C1 is the hot key
---------------
order_id,customer_id,amount
1,C1,10.0
2,C1,20.0
3,C1,30.0
4,C1,40.0
5,C2,50.0
6,C3,60.0

EXAMPLE INPUT 2  (s3://my-bucket/raw/customers/)
---------------
customer_id,customer_name,city
C1,Asha,Mumbai
C2,Ravi,Delhi
C3,Meera,Pune

EXAMPLE OUTPUT: broadcast_df.explain()  (trimmed)
--------------
== Physical Plan ==
AdaptiveSparkPlan isFinalPlan=false
+- BroadcastHashJoin [customer_id], [customer_id], LeftOuter, BuildRight
   :- FileScan csv [order_id,customer_id,amount] ...
   +- BroadcastExchange HashedRelationBroadcastMode ...      <- customers copied to every executor
      +- FileScan csv [customer_id,customer_name,city] ...
(No "Exchange hashpartitioning" above the orders scan = orders were NOT shuffled.)

EXAMPLE OUTPUT: key_counts_df.show(5)
--------------
+-----------+---------+
|customer_id|row_count|
+-----------+---------+
|C1         |4        |   <- 4 of 6 rows (67%) share one key: skew
|C2         |1        |
|C3         |1        |
+-----------+---------+

EXAMPLE OUTPUT: customers_salted_df (each customer copied once per salt)
--------------
+-----------+-------------+------+----+
|customer_id|customer_name|city  |salt|
+-----------+-------------+------+----+
|C1         |Asha         |Mumbai|0   |
|C1         |Asha         |Mumbai|1   |
|C1         |Asha         |Mumbai|2   |
|C2         |Ravi         |Delhi |0   |
|...        |             |      |    |   <- 9 rows in total (3 customers x 3 salts)
+-----------+-------------+------+----+

EXAMPLE OUTPUT: salted_join_df  (written to S3, row order may differ)
--------------
Same 6 rows a plain inner join would give. Salting changes HOW the work is
split (C1's 4 rows go to up to 3 tasks instead of 1), never the result.
+-----------+--------+------+-------------+------+
|customer_id|order_id|amount|customer_name|city  |
+-----------+--------+------+-------------+------+
|C1         |1       |10.0  |Asha         |Mumbai|
|C1         |2       |20.0  |Asha         |Mumbai|
|C1         |3       |30.0  |Asha         |Mumbai|
|C1         |4       |40.0  |Asha         |Mumbai|
|C2         |5       |50.0  |Ravi         |Delhi |
|C3         |6       |60.0  |Meera        |Pune  |
+-----------+--------+------+-------------+------+

HOW TO RUN (on the EMR master node)
----------
spark-submit 04_broadcast_and_skew.py
"""

# SparkSession = entry point; F = built-in column functions (broadcast, rand, explode, ...).
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ------------------------------------------------------------------
# 1. Create the SparkSession
#    The AQE (Adaptive Query Execution) settings below let Spark
#    re-optimize joins at runtime. They are on by default in recent
#    EMR releases (Spark 3.2+), but we set them explicitly so the
#    behavior is visible and does not depend on the EMR version.
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("broadcast_and_skew")
    .config("spark.sql.adaptive.enabled", "true")                       # turn AQE on
    .config("spark.sql.adaptive.skewJoin.enabled", "true")              # auto-split skewed partitions
    .config("spark.sql.autoBroadcastJoinThreshold", 10 * 1024 * 1024)   # auto-broadcast tables under 10 MB
    .getOrCreate()
)

# ------------------------------------------------------------------
# 2. EXTRACT: big table (orders) and small table (customers)
# ------------------------------------------------------------------
orders_df = (
    spark.read
    .schema("order_id INT, customer_id STRING, amount DOUBLE")   # DDL schema, no inference
    .option("header", True)                                     # skip the header line
    .csv("s3://my-bucket/raw/orders/")
)

customers_df = (
    spark.read
    .schema("customer_id STRING, customer_name STRING, city STRING")
    .option("header", True)
    .csv("s3://my-bucket/raw/customers/")
)

# ------------------------------------------------------------------
# 3. BROADCAST JOIN: copy the small table to every executor, so the
#    big table never has to move across the network (no shuffle of orders).
#    F.broadcast() is a hint that forces this strategy.
#    Each executor then joins its own slice of orders against its local
#    copy of customers, like a Python dict lookup.
#    Only broadcast what fits comfortably in executor memory (MBs, not GBs).
# ------------------------------------------------------------------
broadcast_df = orders_df.join(
    F.broadcast(customers_df),          # small side gets broadcast
    on="customer_id",                   # join key, same name on both sides
    how="left"                          # for a LEFT join, only the RIGHT side can be broadcast
)

# ------------------------------------------------------------------
# 4. VERIFY the strategy: explain() prints the physical plan.
#    Look for BroadcastHashJoin (good) vs SortMergeJoin (shuffle on both sides).
#    explain() does NOT run the job; it only prints the plan.
# ------------------------------------------------------------------
broadcast_df.explain()

# ------------------------------------------------------------------
# 5. DETECT SKEW: count rows per join key and look at the top keys.
#    One key with far more rows than the rest means one task does most of the work.
#    In the Spark UI the same problem shows as one task with a much
#    longer duration / bigger "Shuffle Read Size" than the median.
# ------------------------------------------------------------------
key_counts_df = (
    orders_df
    .groupBy("customer_id")                     # one row per key
    .agg(F.count("*").alias("row_count"))       # rows per key
    .orderBy(F.col("row_count").desc())         # hottest keys first
)
key_counts_df.show(5)                           # ACTION: prints the top 5 keys

# ------------------------------------------------------------------
# 6. MANUAL SALTING: for when the "small" table is too big to broadcast
#    AND one key is hot. Idea: split the hot key into N sub-keys.
#    (Try AQE skew join first: it does a similar split automatically.
#     Salting is the fallback when AQE is not enough.)
# ------------------------------------------------------------------
num_salts = 3     # plain Python variable, not a DataFrame (no _df suffix)

# 6a. Big side: give every order a RANDOM salt from 0 to num_salts-1
#     Example: order 1 -> (C1, 2), order 2 -> (C1, 0), order 3 -> (C1, 1) ...
#     So C1's rows are spread over 3 join keys: (C1,0), (C1,1), (C1,2).
orders_salted_df = orders_df.withColumn(
    "salt", F.floor(F.rand() * num_salts).cast("int")   # rand() is 0..1, so floor(rand*3) is 0, 1 or 2
)

# 6b. Small side: REPLICATE every customer once per salt value.
#     array(0,1,2) + explode() turns 1 row into 3 rows, one per salt.
#     This guarantees every (customer_id, salt) on the big side finds its match.
customers_salted_df = customers_df.withColumn(
    "salt",
    F.explode(F.array(*[F.lit(i) for i in range(num_salts)]))   # [lit(0), lit(1), lit(2)] -> 3 rows
)

# 6c. Join on BOTH the real key and the salt, then drop the helper column
#     Rows with the same (customer_id, salt) meet in the same task, so the
#     hot key C1 is now handled by up to 3 tasks instead of 1.
salted_join_df = (
    orders_salted_df
    .join(customers_salted_df, on=["customer_id", "salt"], how="inner")   # list = join on several columns
    .drop("salt")                                                       # helper column not needed in output
)

# ------------------------------------------------------------------
# 7. LOAD: write the result (this is the ACTION)
# ------------------------------------------------------------------
(
    salted_join_df
    .write
    .mode("overwrite")                                   # replace existing output
    .parquet("s3://my-bucket/curated/orders_enriched/")
)

spark.stop()   # release cluster resources
