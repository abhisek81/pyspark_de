"""
05 - WINDOW FUNCTIONS: row_number, rank, lag/lead, running total, dedup
=======================================================================

PROBLEM STATEMENT
-----------------
groupBy collapses many rows into one per group. Often we need the opposite:
keep EVERY row, but add a value computed from the other rows of the same
group. For each customer's orders the business wants:
  - the order's sequence number (1st order, 2nd order, ...),
  - the order's rank by amount (biggest order = rank 1), with ties handled,
  - the previous and next order amount (to compare spend over time),
  - a running total of spend up to that order,
  - and, the most common data-engineering task, ONLY the latest order per
    customer (deduplication / "latest record per key").

Build a Spark job that computes all of these with window functions and
writes the latest order per customer to
s3://my-bucket/curated/latest_order_per_customer/.

CONCEPTS: Window.partitionBy / orderBy, row_number, rank, dense_rank,
lag, lead, aggregate over a window frame (rowsBetween), dedup with row_number.

EXAMPLE INPUT  (s3://my-bucket/raw/orders/)
-------------
order_id,customer_id,order_date,amount
1,C1,2026-12-01,100.0
2,C1,2026-12-03,300.0
3,C1,2026-12-05,300.0       <- same amount as order 2 (a tie for ranking)
4,C1,2026-12-07,50.0
5,C2,2026-12-02,200.0
6,C2,2026-12-04,80.0

EXAMPLE OUTPUT: every window column side by side (for learning; the script
builds them as separate DataFrames)
--------------
+--------+-----------+----------+------+---------+-----------+-----------------+-----------+-----------+-------------+
|order_id|customer_id|order_date|amount|order_seq|amount_rank|amount_dense_rank|prev_amount|next_amount|running_total|
+--------+-----------+----------+------+---------+-----------+-----------------+-----------+-----------+-------------+
|1       |C1         |2026-12-01|100.0 |1        |3          |2                |null       |300.0      |100.0        |
|2       |C1         |2026-12-03|300.0 |2        |1          |1                |100.0      |300.0      |400.0        |
|3       |C1         |2026-12-05|300.0 |3        |1          |1                |300.0      |50.0       |700.0        |
|4       |C1         |2026-12-07|50.0  |4        |4          |3                |300.0      |null       |750.0        |
|5       |C2         |2026-12-02|200.0 |1        |1          |1                |null       |80.0       |200.0        |
|6       |C2         |2026-12-04|80.0  |2        |2          |2                |200.0      |null       |280.0        |
+--------+-----------+----------+------+---------+-----------+-----------------+-----------+-----------+-------------+
Notice: rank skips 2 after the tie (1,1,3,4); dense_rank does not (1,1,2,3).
Every calculation restarts at C2, because the window is partitioned by customer.

EXAMPLE OUTPUT: latest_order_df  (written to S3)
--------------
+--------+-----------+----------+------+
|order_id|customer_id|order_date|amount|
+--------+-----------+----------+------+
|4       |C1         |2026-12-07|50.0  |
|6       |C2         |2026-12-04|80.0  |
+--------+-----------+----------+------+

HOW TO RUN (on the EMR master node)
----------
spark-submit 05_window_functions.py
"""

# SparkSession = entry point; F = built-in column functions.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
# Window builds the "which rows, in which order" specification for window functions.
from pyspark.sql.window import Window

# ------------------------------------------------------------------
# 1. Create the SparkSession (no .master() on EMR, YARN provides it)
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("window_functions")   # name shown in the YARN / Spark UI
    .getOrCreate()                 # reuse an existing session if one exists
)

# ------------------------------------------------------------------
# 2. EXTRACT: read orders from S3 with an explicit schema
#    order_date is read straight as DATE (CSV value format yyyy-MM-dd).
# ------------------------------------------------------------------
orders_df = (
    spark.read
    .schema("order_id INT, customer_id STRING, order_date DATE, amount DOUBLE")
    .option("header", True)                 # skip the header line
    .csv("s3://my-bucket/raw/orders/")
)

# ------------------------------------------------------------------
# 3. DEFINE WINDOW SPECIFICATIONS
#    A window spec is a plain Python object (not a DataFrame, so no _df suffix).
#    partitionBy = the "group" each calculation is restricted to
#    orderBy     = the row order inside each group
#    Defining a spec runs nothing; it is used later with .over(spec).
#    Spark shuffles rows so each customer's orders sit in one task, then
#    sorts them inside the task.
# ------------------------------------------------------------------

# 3a. Per customer, oldest order first (used for sequence, lag/lead, running total)
w_by_date = Window.partitionBy("customer_id").orderBy(F.col("order_date").asc())

# 3b. Per customer, biggest amount first (used for ranking)
w_by_amount = Window.partitionBy("customer_id").orderBy(F.col("amount").desc())

# 3c. Per customer, newest order first (used for "latest record per key")
#     order_id is a tie-breaker so the result is deterministic across runs
w_latest = (
    Window.partitionBy("customer_id")
    .orderBy(F.col("order_date").desc(), F.col("order_id").desc())
)

# 3d. Running total frame: from the first row of the group up to the CURRENT row.
#     rowsBetween counts physical rows, so ties on order_date cannot distort it.
#     (Without an explicit frame, an ordered window defaults to RANGE between
#      unbounded preceding and current row, which treats rows with the SAME
#      order_date as one step and gives them the same total.)
w_running = (
    Window.partitionBy("customer_id")
    .orderBy(F.col("order_date").asc())
    .rowsBetween(Window.unboundedPreceding, Window.currentRow)   # first row .. this row
)

# ------------------------------------------------------------------
# 4. ROW_NUMBER: 1,2,3... per customer, no ties, always unique
#    Example: C1 orders 1,2,3,4 -> 1,2,3,4; C2 orders 5,6 -> 1,2 (restarts per customer).
# ------------------------------------------------------------------
sequenced_df = orders_df.withColumn("order_seq", F.row_number().over(w_by_date))

# ------------------------------------------------------------------
# 5. RANK vs DENSE_RANK: how ties are handled
#    rank()       -> ties share a number, the next number is SKIPPED (1,2,2,4)
#    dense_rank() -> ties share a number, NO gap                     (1,2,2,3)
#    Example (C1 amounts 300,300,100,50): rank 1,1,3,4 / dense_rank 1,1,2,3.
# ------------------------------------------------------------------
ranked_df = (
    orders_df
    .withColumn("amount_rank", F.rank().over(w_by_amount))
    .withColumn("amount_dense_rank", F.dense_rank().over(w_by_amount))
)

# ------------------------------------------------------------------
# 6. LAG / LEAD: look at the previous / next row inside the group
#    The first row has no previous row, so lag gives null (same for lead on the last row)
#    Example (C1 by date 100,300,300,50): prev = null,100,300,300 / next = 300,300,50,null.
#    Typical use: amount - prev_amount = change since the last order.
# ------------------------------------------------------------------
lag_lead_df = (
    orders_df
    .withColumn("prev_amount", F.lag("amount", 1).over(w_by_date))   # 1 row back
    .withColumn("next_amount", F.lead("amount", 1).over(w_by_date))  # 1 row ahead
)

# ------------------------------------------------------------------
# 7. RUNNING TOTAL: aggregate function + window frame
#    Any aggregate (sum, avg, max, count) can be used with .over().
#    Example (C1 100,300,300,50): 100, 400, 700, 750.
# ------------------------------------------------------------------
running_df = orders_df.withColumn("running_total", F.sum("amount").over(w_running))

# ------------------------------------------------------------------
# 8. DEDUPLICATION / LATEST RECORD PER KEY (the most common DE use)
#    Number rows newest-first, keep only row 1, drop the helper column.
#    Why not dropDuplicates(["customer_id"])? It keeps an ARBITRARY row
#    per key; row_number lets us choose exactly which one survives.
#    Example: C1 -> order 4 (2026-12-07), C2 -> order 6 (2026-12-04).
# ------------------------------------------------------------------
latest_order_df = (
    orders_df
    .withColumn("rn", F.row_number().over(w_latest))   # 1 = newest order of each customer
    .filter(F.col("rn") == 1)                          # keep only the newest
    .drop("rn")                                        # helper column no longer needed
)

# ------------------------------------------------------------------
# 9. LOAD: write one result (this is the ACTION)
#    sequenced_df, ranked_df, lag_lead_df and running_df are only plans;
#    call .show() on them to see their rows while learning.
# ------------------------------------------------------------------
(
    latest_order_df
    .write
    .mode("overwrite")                                             # replace existing output
    .parquet("s3://my-bucket/curated/latest_order_per_customer/")
)

spark.stop()   # release cluster resources
