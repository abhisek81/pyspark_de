"""
03 - JOIN BASICS: combining orders with customers
=================================================

PROBLEM STATEMENT
-----------------
Orders only carry a customer_id. Analysts want to see WHO placed each
order and WHERE they live, so orders must be combined (joined) with the
customers table. Along the way the business also asks:
  - Which orders point to a customer that does not exist? (orphan records,
    a data quality problem)
  - Which customers have never ordered?
  - Which orders belong to a known customer, without pulling in customer columns?

Build a Spark job that shows every common join type on the same two
tables, explains how each one treats unmatched rows, shows how to avoid
the "ambiguous column" error, and writes the enriched orders (inner join)
to s3://my-bucket/curated/orders_enriched/.

CONCEPTS: inner, left, right, full outer, left_semi, left_anti joins;
joining on a column name vs an expression; duplicate column names;
DDL-string schemas.

EXAMPLE INPUT 1  (s3://my-bucket/raw/orders/)
---------------
order_id,customer_id,amount
101,C1,250.0
102,C2,100.0
103,C1,75.0
104,C9,300.0          <- C9 does not exist in customers (orphan)

EXAMPLE INPUT 2  (s3://my-bucket/raw/customers/)
---------------
customer_id,customer_name,city
C1,Asha,Mumbai
C2,Ravi,Delhi
C3,Meera,Pune         <- C3 has no orders

EXAMPLE OUTPUTS  (shown with .show(); row order may differ)
---------------
inner_df  -> only matching keys (3 rows)
+-----------+--------+------+-------------+------+
|customer_id|order_id|amount|customer_name|city  |
+-----------+--------+------+-------------+------+
|C1         |101     |250.0 |Asha         |Mumbai|
|C2         |102     |100.0 |Ravi         |Delhi |
|C1         |103     |75.0  |Asha         |Mumbai|
+-----------+--------+------+-------------+------+

left_df   -> all orders (4 rows): inner rows + this one
|C9         |104     |300.0 |null         |null  |

right_df  -> all customers (4 rows): inner rows + this one
|C3         |null    |null  |Meera        |Pune  |

full_df   -> everything (5 rows): inner rows + the C9 row + the C3 row

semi_df   -> orders that HAVE a customer, orders columns only (3 rows)
+-----------+--------+------+
|customer_id|order_id|amount|
+-----------+--------+------+
|C1         |101     |250.0 |
|C2         |102     |100.0 |
|C1         |103     |75.0  |
+-----------+--------+------+

anti_df   -> orders with NO customer (1 row: the orphan)
+-----------+--------+------+
|customer_id|order_id|amount|
+-----------+--------+------+
|C9         |104     |300.0 |
+-----------+--------+------+

dup_df    -> columns: order_id, customer_id, amount, customer_id, customer_name, city
             (customer_id appears TWICE)
fixed_df  -> columns: order_id, customer_id, amount, customer_name, city

HOW TO RUN (on the EMR master node)
----------
spark-submit 03_join_basics.py
"""

# SparkSession = entry point; F = built-in column functions.
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# ------------------------------------------------------------------
# 1. Create the SparkSession (no .master() on EMR, YARN provides it)
# ------------------------------------------------------------------
spark = (
    SparkSession.builder
    .appName("join_basics")    # name shown in the YARN / Spark UI
    .getOrCreate()             # reuse an existing session if one exists
)

# ------------------------------------------------------------------
# 2. EXTRACT: read two datasets from S3
#    .schema("...") accepts a DDL string, a shorter alternative to
#    building a StructType by hand. Same effect: no inference pass.
# ------------------------------------------------------------------
orders_df = (
    spark.read
    .schema("order_id INT, customer_id STRING, amount DOUBLE")   # column name + type, comma separated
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
# 3. INNER JOIN: only rows whose customer_id exists in BOTH sides
#    Passing the column NAME as a string ("customer_id") works when both
#    DataFrames use the same column name. Spark keeps ONE customer_id
#    and puts it first in the output.
#    Example: order 104 (C9) and customer C3 both disappear -> 3 rows.
# ------------------------------------------------------------------
inner_df = orders_df.join(customers_df, on="customer_id", how="inner")

# ------------------------------------------------------------------
# 4. LEFT JOIN: keep ALL orders, attach customer info where it exists
#    (unmatched orders get nulls in the customer columns)
#    Example: order 104 stays, with customer_name = null, city = null.
# ------------------------------------------------------------------
left_df = orders_df.join(customers_df, on="customer_id", how="left")

# ------------------------------------------------------------------
# 5. RIGHT JOIN: keep ALL customers, attach orders where they exist
#    Example: customer C3 (Meera) stays, with order_id = null, amount = null.
# ------------------------------------------------------------------
right_df = orders_df.join(customers_df, on="customer_id", how="right")

# ------------------------------------------------------------------
# 6. FULL OUTER JOIN: keep everything from both sides
#    Example: 3 matched rows + orphan order 104 + customer C3 = 5 rows.
# ------------------------------------------------------------------
full_df = orders_df.join(customers_df, on="customer_id", how="full")

# ------------------------------------------------------------------
# 7. LEFT SEMI JOIN: a FILTER, not a merge.
#    Keeps orders that HAVE a matching customer, returns ONLY orders columns.
#    Same as SQL: WHERE customer_id IN (SELECT customer_id FROM customers).
#    Unlike an inner join, an order never gets duplicated even if the
#    customers table has the same customer_id twice.
# ------------------------------------------------------------------
semi_df = orders_df.join(customers_df, on="customer_id", how="left_semi")

# ------------------------------------------------------------------
# 8. LEFT ANTI JOIN: the opposite filter.
#    Keeps orders that have NO matching customer (great for data quality
#    checks such as finding orphan records).
#    Same as SQL: WHERE customer_id NOT IN (SELECT customer_id FROM customers).
#    Example: returns only order 104 (C9).
# ------------------------------------------------------------------
anti_df = orders_df.join(customers_df, on="customer_id", how="left_anti")

# ------------------------------------------------------------------
# 9. JOIN WITH AN EXPRESSION: the duplicate column problem
#    When the condition is an expression, BOTH customer_id columns survive.
#    We reference each by its own DataFrame (df["col"]), because
#    F.col("customer_id") would be ambiguous here.
#    Expressions are needed when names differ (e.g. orders.cust_id ==
#    customers.id) or the condition is more than equality.
# ------------------------------------------------------------------
dup_df = orders_df.join(
    customers_df,
    on=orders_df["customer_id"] == customers_df["customer_id"],   # boolean join condition
    how="inner"
)

# Selecting "customer_id" on dup_df would raise an AnalysisException
# (ambiguous reference). Fix: drop the right-side copy explicitly.
# drop(customers_df["customer_id"]) removes exactly that column object,
# leaving the orders-side customer_id in place.
fixed_df = dup_df.drop(customers_df["customer_id"])

# ------------------------------------------------------------------
# 10. LOAD: write one result (the write is the ACTION)
#     Only inner_df is computed; the other join DataFrames above are
#     just plans and never run, because nothing calls an action on them.
#     Call .show() on any of them to see its rows while learning.
# ------------------------------------------------------------------
(
    inner_df
    .write
    .mode("overwrite")                                   # replace existing output
    .parquet("s3://my-bucket/curated/orders_enriched/")
)

spark.stop()   # release cluster resources
