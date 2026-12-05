"""
08 - SLOWLY CHANGING DIMENSION TYPE 2 (SCD2) WITH DELTA MERGE
=============================================================

PROBLEM STATEMENT
-----------------
In lesson 07 an update simply OVERWROTE the old row. That is fine for
orders, but wrong for customer attributes used in reporting.

Example: customer C1 lived in Mumbai and moved to Pune on 2026-12-04.
  - If we overwrite city = Pune, last month's "revenue by city" report
    suddenly moves all of C1's November orders to Pune. History is rewritten.
  - The business wants: November orders count for Mumbai, December orders
    for Pune.

SCD Type 2 solves this by NEVER overwriting. When an attribute changes:
  1. the current row is CLOSED (effective_to = change time, is_current = false),
  2. a NEW row is added for the new values (effective_from = change time,
     effective_to = null, is_current = true).
Every customer then has one row per version, and each row says when it was valid.

Build a daily Spark job that:
  1. reads a batch of customer changes and keeps the newest per customer,
  2. creates the dimension table on the first run,
  3. on later runs, in ONE atomic MERGE:
       - changed customer   -> close the current row AND insert a new version
       - unchanged customer -> do nothing
       - new customer       -> insert a first version
       - stale (older) data -> do nothing
  4. shows how to query the current customers, and
  5. joins orders to the customer version that was valid WHEN the order
     was placed (a point-in-time join).

CONCEPTS: SCD Type 1 vs Type 2, effective_from / effective_to / is_current,
the "staged updates" MERGE trick (merge_key = null), null-safe comparison
(<=>), whenMatchedUpdate / whenNotMatchedInsert with explicit columns,
unionByName, point-in-time (range) joins.

EXAMPLE STATE BEFORE THE RUN  (dim_customers, Delta table)
----------------------------
+-----------+-------------+------+-------------------+------------+----------+
|customer_id|customer_name|city  |effective_from     |effective_to|is_current|
+-----------+-------------+------+-------------------+------------+----------+
|C1         |Asha         |Mumbai|2026-11-01 00:00:00|null        |true      |
|C2         |Ravi         |Delhi |2026-11-01 00:00:00|null        |true      |
+-----------+-------------+------+-------------------+------------+----------+

EXAMPLE INPUT 1: today's batch  (s3://my-bucket/raw/customer_changes/batch_2026_12_04.csv)
------------------------------
customer_id,customer_name,city,updated_at
C1,Asha,Pune,2026-12-04 10:00:00        <- moved city: CLOSE old row + INSERT new version
C2,Ravi,Delhi,2026-12-04 11:00:00       <- same values: NOTHING happens
C3,Meera,Chennai,2026-12-04 12:00:00    <- new customer: INSERT first version

EXAMPLE OUTPUT 1: dim_customers after the run
----------------
+-----------+-------------+-------+-------------------+-------------------+----------+
|customer_id|customer_name|city   |effective_from     |effective_to       |is_current|
+-----------+-------------+-------+-------------------+-------------------+----------+
|C1         |Asha         |Mumbai |2026-11-01 00:00:00|2026-12-04 10:00:00|false     |  <- closed
|C1         |Asha         |Pune   |2026-12-04 10:00:00|null               |true      |  <- new version
|C2         |Ravi         |Delhi  |2026-11-01 00:00:00|null               |true      |  <- untouched
|C3         |Meera        |Chennai|2026-12-04 12:00:00|null               |true      |  <- inserted
+-----------+-------------+-------+-------------------+-------------------+----------+

EXAMPLE INPUT 2: orders  (s3://my-bucket/raw/orders/)
-------------------
order_id,customer_id,order_ts,amount
101,C1,2026-11-20 09:00:00,250.0        <- placed while C1 lived in Mumbai
102,C1,2026-12-05 14:00:00,80.0         <- placed after C1 moved to Pune
103,C3,2026-12-05 16:00:00,120.0

EXAMPLE OUTPUT 2: point-in-time join (orders_with_city_df)
----------------
+--------+-----------+-------------------+------+-------------+-------+
|order_id|customer_id|order_ts           |amount|customer_name|city   |
+--------+-----------+-------------------+------+-------------+-------+
|101     |C1         |2026-11-20 09:00:00|250.0 |Asha         |Mumbai |  <- old version
|102     |C1         |2026-12-05 14:00:00|80.0  |Asha         |Pune   |  <- new version
|103     |C3         |2026-12-05 16:00:00|120.0 |Meera        |Chennai|
+--------+-----------+-------------------+------+-------------+-------+

Rerunning the same batch changes nothing (every value already matches the current row).

HOW TO RUN (on EMR 6.9+ / 7.x with Delta enabled, as in lesson 07)
----------
spark-submit 08_scd_type2_delta.py
"""

# SparkSession = entry point; F = built-in column functions.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
# Window: keep only the newest change per customer (lesson 05 pattern).
from pyspark.sql.window import Window
# DeltaTable: Python API for MERGE on an existing Delta table (lesson 07).
from delta.tables import DeltaTable

# ------------------------------------------------------------------
# 1. Create the SparkSession with Delta Lake turned on (same as lesson 07)
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("scd_type2_delta")                        # name shown in the YARN / Spark UI
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .getOrCreate()
)

# Location of the dimension table (a Delta folder with a _delta_log/).
dim_customers_path = "s3://my-bucket/curated/dim_customers/"

# The attribute columns we track history for. A change in ANY of these
# creates a new version. customer_id is the business key, not tracked.
tracked_columns = ["customer_name", "city"]    # plain Python list, not a DataFrame

# ------------------------------------------------------------------
# 2. EXTRACT: today's batch of customer changes
#    updated_at = when the source system changed the customer. It becomes
#    the effective_from of the new version.
# ------------------------------------------------------------------
customer_changes_df = (
    spark.read
    .schema("customer_id STRING, customer_name STRING, city STRING, updated_at TIMESTAMP")
    .option("header", True)                            # skip the header line
    .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")  # expected timestamp layout
    .csv("s3://my-bucket/raw/customer_changes/")
)

# ------------------------------------------------------------------
# 3. DEDUPLICATE: one row per customer, the newest one
#    MERGE needs at most one source row per target row (lesson 07).
#    (If a customer changes twice in one batch, this keeps only the last
#     change. Keeping every intermediate version needs extra logic.)
# ------------------------------------------------------------------
w_newest = Window.partitionBy("customer_id").orderBy(F.col("updated_at").desc())

latest_changes_df = (
    customer_changes_df
    .withColumn("rn", F.row_number().over(w_newest))   # 1 = newest change per customer
    .filter(F.col("rn") == 1)                          # keep only that one
    .drop("rn")                                        # helper column no longer needed
)

# ------------------------------------------------------------------
# 4. FIRST RUN: create the dimension, every customer gets version 1
#    effective_from = updated_at, effective_to = null (still valid),
#    is_current = true.
# ------------------------------------------------------------------
if not DeltaTable.isDeltaTable(spark, dim_customers_path):
    (
        latest_changes_df
        .select(
            "customer_id",
            *tracked_columns,                                       # customer_name, city
            F.col("updated_at").alias("effective_from"),            # version starts now
            F.lit(None).cast("timestamp").alias("effective_to"),    # open-ended: no end yet
            F.lit(True).alias("is_current"),                        # the live version
        )
        .write
        .format("delta")              # Delta table, so later runs can MERGE into it
        .mode("overwrite")            # table is new, nothing to lose
        .save(dim_customers_path)
    )

else:
    dim_customers = DeltaTable.forPath(spark, dim_customers_path)   # handle for MERGE

    # ------------------------------------------------------------------
    # 5. FIND CHANGED CUSTOMERS
    #    Compare each incoming row with the CURRENT version of that customer.
    #    "Changed" = any tracked column differs AND the change is newer than
    #    the current version (older/stale data is ignored).
    #
    #    <=> is the NULL-SAFE equality operator (eqNullSafe in Python):
    #      'Pune' == null  -> null   (a normal == would hide the change)
    #      'Pune' <=> null -> false  (correctly reported as different)
    #      null   <=> null -> true
    # ------------------------------------------------------------------
    current_dim_df = (
        spark.read.format("delta").load(dim_customers_path)   # whole dimension
        .filter(F.col("is_current"))                          # only the live version of each customer
    )

    # True when ALL tracked columns are equal; we want rows where this is NOT true.
    all_same = None
    for col_name in tracked_columns:
        same = F.col(f"s.{col_name}").eqNullSafe(F.col(f"t.{col_name}"))   # s.col <=> t.col
        all_same = same if all_same is None else (all_same & same)         # AND them together

    changed_customers_df = (
        latest_changes_df.alias("s")                                       # s = source (batch)
        .join(current_dim_df.alias("t"), on="customer_id", how="inner")    # only existing customers
        .filter(~all_same)                                                 # ~ = NOT: something changed
        .filter(F.col("s.updated_at") > F.col("t.effective_from"))         # and the change is newer
        .select("customer_id", *[f"s.{c}" for c in tracked_columns], "s.updated_at")   # batch values only
    )
    # Example: only C1 (Mumbai -> Pune). C2 has identical values, C3 is new (no current row).

    # ------------------------------------------------------------------
    # 6. STAGE THE UPDATES: the core SCD2 trick
    #    One MERGE row can either UPDATE a matched row or INSERT a new one,
    #    never both. A changed customer needs BOTH (close old + insert new),
    #    so we feed it into the MERGE TWICE:
    #      copy 1: merge_key = customer_id -> MATCHES the current row -> close it
    #      copy 2: merge_key = null        -> never matches           -> insert new version
    #    Every other batch row goes in once with merge_key = customer_id:
    #      unchanged customer -> matches, but values are equal -> nothing
    #      new customer       -> no current row to match       -> insert
    #
    #    Example staged rows:
    #      C1 Pune    merge_key=C1    -> close Mumbai row
    #      C1 Pune    merge_key=null  -> insert Pune row
    #      C2 Delhi   merge_key=C2    -> nothing
    #      C3 Chennai merge_key=C3    -> insert
    # ------------------------------------------------------------------
    staged_updates_df = (
        latest_changes_df
        .withColumn("merge_key", F.col("customer_id"))                     # copy 1 / normal rows
        .unionByName(                                                      # union by column NAME, not position
            changed_customers_df
            .withColumn("merge_key", F.lit(None).cast("string"))           # copy 2: forced insert
        )
    )

    # ------------------------------------------------------------------
    # 7. MERGE: close old versions and insert new ones in ONE transaction
    #    ON condition: match the CURRENT row of the same customer only;
    #    closed historical rows are never touched.
    #
    #    whenMatchedUpdate(set=...) changes only the listed columns
    #    (unlike UpdateAll in lesson 07). Values are SQL expressions.
    #    whenNotMatchedInsert(values=...) lists every target column,
    #    because the staged row has different columns (updated_at, merge_key).
    #
    #    Because it is one MERGE, readers never see a customer with
    #    zero or two current rows: Delta commits it all or nothing.
    # ------------------------------------------------------------------
    changed_condition = " OR ".join(                                       # any tracked column differs
        f"NOT (t.{c} <=> s.{c})" for c in tracked_columns
    )
    # -> "NOT (t.customer_name <=> s.customer_name) OR NOT (t.city <=> s.city)"

    (
        dim_customers.alias("t")
        .merge(
            staged_updates_df.alias("s"),
            "t.customer_id = s.merge_key AND t.is_current = true"          # null merge_key never matches
        )
        .whenMatchedUpdate(                                                # close the current version
            condition=f"({changed_condition}) AND s.updated_at > t.effective_from",
            set={
                "is_current": "false",                                     # no longer the live version
                "effective_to": "s.updated_at",                            # valid until the change time
            },
        )
        .whenNotMatchedInsert(                                             # new customer or new version
            values={
                "customer_id": "s.customer_id",
                "customer_name": "s.customer_name",
                "city": "s.city",
                "effective_from": "s.updated_at",                          # valid from the change time
                "effective_to": "CAST(NULL AS TIMESTAMP)",                 # open-ended
                "is_current": "true",                                      # the live version
            },
        )
        .execute()                                                         # ACTION: one atomic commit
    )
    # Tip: with many tracked columns, compare one hash instead of each column:
    #   F.sha2(F.concat_ws("||", *tracked_columns), 256)
    # stored as a row_hash column. (concat_ws skips nulls, so a null and an
    # empty string give the same hash; coalesce them to a marker if that matters.)

# ------------------------------------------------------------------
# 8. QUERY 1: current customers only (what most reports want)
# ------------------------------------------------------------------
dim_df = spark.read.format("delta").load(dim_customers_path)   # every version
current_customers_df = dim_df.filter(F.col("is_current"))      # one row per customer
current_customers_df.orderBy("customer_id").show(truncate=False)   # ACTION: print

# ------------------------------------------------------------------
# 9. QUERY 2: POINT-IN-TIME JOIN
#    Attach to each order the customer version that was valid WHEN the
#    order was placed:
#        effective_from <= order_ts < effective_to   (effective_to null = still valid)
#    This is a RANGE join (not just equality on the key), so the join
#    condition is a combined boolean expression.
#    Exactly one version matches each order, because versions of a
#    customer never overlap (each one ends where the next one starts).
# ------------------------------------------------------------------
orders_df = (
    spark.read
    .schema("order_id INT, customer_id STRING, order_ts TIMESTAMP, amount DOUBLE")
    .option("header", True)
    .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
    .csv("s3://my-bucket/raw/orders/")
)

o = orders_df.alias("o")   # short aliases make the condition readable
d = dim_df.alias("d")

orders_with_city_df = (
    o.join(
        d,
        on=(
            (F.col("o.customer_id") == F.col("d.customer_id"))                  # same customer
            & (F.col("o.order_ts") >= F.col("d.effective_from"))                # version had started
            & (
                (F.col("o.order_ts") < F.col("d.effective_to"))                 # and had not ended
                | F.col("d.effective_to").isNull()                              # or is still open
            )
        ),
        how="left",                    # keep orders even if no version matches (shows data gaps)
    )
    .select("o.order_id", "o.customer_id", "o.order_ts", "o.amount",
            "d.customer_name", "d.city")                     # avoid duplicate customer_id (lesson 03)
)

orders_with_city_df.orderBy("order_id").show(truncate=False)   # ACTION: print the example output

# ------------------------------------------------------------------
# 10. LOAD: write the enriched orders (this is the ACTION)
# ------------------------------------------------------------------
(
    orders_with_city_df
    .write
    .mode("overwrite")                                           # replace existing output
    .parquet("s3://my-bucket/curated/orders_with_customer_city/")
)

spark.stop()   # release cluster resources
