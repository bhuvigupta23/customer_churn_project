
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
DB_PATH = DATA / "care.db"

OUTPUTS.mkdir(exist_ok=True)

# SQLite rounds half away from zero; pandas uses ties-to-even.
# Results may therefore differ by 0.01. The comparison allows 0.01 tolerance.

con = sqlite3.connect(DB_PATH)
con.execute("PRAGMA foreign_keys = ON")

plans = pd.read_sql_query("SELECT * FROM plans", con)
subscribers = pd.read_sql_query("SELECT * FROM subscribers", con)
agents = pd.read_sql_query("SELECT * FROM agents", con)
tickets = pd.read_sql_query("SELECT * FROM tickets", con)
usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

# Load SQL query outputs
sql_results = {
    name: pd.read_csv(OUTPUTS / f"sql_{name}.csv")
    for name in [
        "q02_plan_summary",
        "q03_plan_leftjoin",
        "q05_set_operations",
        "q07_top_per_city",
        "q08_usage_trend",
    ]
}


def pandas_q02():
    merged = subscribers.merge(plans[["plan_id"]], on="plan_id")
    result = merged.groupby("plan_id").agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", lambda x: x.mean() * 100),
    ).reset_index()

    result["avg_charges_inr"] = result["avg_charges_inr"].round(2)
    result["churn_rate_pct"] = result["churn_rate_pct"].round(2)

    return result.sort_values("plan_id").reset_index(drop=True)


def pandas_q03():
    result = plans[["plan_id", "plan_name"]].merge(
        subscribers.groupby("plan_id").size().rename("subscribers"),
        on="plan_id",
        how="left",
    )
    result["subscribers"] = result["subscribers"].fillna(0).astype(int)

    return result.sort_values("plan_id").reset_index(drop=True)


def pandas_q05():
    billing = set(
        tickets.loc[tickets.category == "billing", "subscriber_id"].dropna()
    )
    router = set(
        tickets.loc[tickets.category == "router", "subscriber_id"].dropna()
    )

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07():
    df = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    df["row_num"] = (
        df.sort_values(
            ["monthly_charges_inr", "subscriber_id"],
            ascending=[False, True],
        )
        .groupby("city")
        .cumcount() + 1
    )

    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(
        method="min", ascending=False
    )

    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(
        method="dense", ascending=False
    )

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    )

    return (
        df[df["row_num"] <= 3]
        .sort_values(["city", "row_num"])
        .reset_index(drop=True)
    )


def pandas_q08():
    df = usage.sort_values(["subscriber_id", "month"]).copy()

    grouped = df.groupby("subscriber_id")["data_gb"]

    df["usage_sep_gb"] = grouped.shift(1)

    df["usage_change_pct"] = (
        (df["data_gb"] - df["usage_sep_gb"])
        / df["usage_sep_gb"] * 100
    )

    df["usage_3m_avg_gb"] = grouped.transform(
        lambda x: x.rolling(3, min_periods=1).mean()
    )

    result = df[df["month"] == "2026-10"][
        ["subscriber_id", "data_gb", "usage_sep_gb",
         "usage_change_pct", "usage_3m_avg_gb"]
    ].copy()

    result.columns = [
        "subscriber_id",
        "usage_oct_gb",
        "usage_sep_gb",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]

    numeric = [
        "usage_oct_gb", "usage_sep_gb",
        "usage_change_pct", "usage_3m_avg_gb",
    ]

    result[numeric] = result[numeric].round(2)

    return result.sort_values("subscriber_id").reset_index(drop=True)


# DuckDB implementation of q07
def duckdb_q07():
    query = """
    WITH ranked AS (
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rnk,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rnk,
            ROUND(AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ), 2) AS city_avg_charges_inr
        FROM subscribers
    )
    SELECT *
    FROM ranked
    WHERE row_num <= 3
    ORDER BY city, row_num
    """
    return duckdb.sql(query).df()


# DuckDB implementation of q08
def duckdb_q08():
    query = """
    WITH ranked AS (
        SELECT
            subscriber_id,
            month,
            data_gb,
            LAG(data_gb) OVER (
                PARTITION BY subscriber_id ORDER BY month
            ) AS usage_sep_gb,
            AVG(data_gb) OVER (
                PARTITION BY subscriber_id
                ORDER BY month
                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
            ) AS usage_3m_avg_gb
        FROM usage
    )
    SELECT
        subscriber_id,
        ROUND(data_gb, 2) AS usage_oct_gb,
        ROUND(usage_sep_gb, 2) AS usage_sep_gb,
        ROUND(
            100.0 * (data_gb - usage_sep_gb) / usage_sep_gb, 2
        ) AS usage_change_pct,
        ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
    FROM ranked
    WHERE month = '2026-10'
    ORDER BY subscriber_id
    """
    return duckdb.sql(query).df()


# Compare two result DataFrames
def frames_match(a, b):
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False

    for column in a.columns:
        if pd.api.types.is_numeric_dtype(a[column]):
            av = pd.to_numeric(a[column], errors="coerce").to_numpy()
            bv = pd.to_numeric(b[column], errors="coerce").to_numpy()

            if not np.allclose(
                av, bv, atol=0.01 + 1e-9, rtol=0, equal_nan=True
            ):
                return False
        else:
            if not a[column].fillna("<NULL>").equals(
                b[column].fillna("<NULL>")
            ):
                return False

    return True


# Pandas reconciliation
pandas_functions = {
    "q02_plan_summary": pandas_q02,
    "q03_plan_leftjoin": pandas_q03,
    "q05_set_operations": pandas_q05,
    "q07_top_per_city": pandas_q07,
    "q08_usage_trend": pandas_q08,
}

reconciliation = []

for name, function in pandas_functions.items():
    other = function()
    sql = sql_results[name]

    # Keep the same column order and sort order.
    other = other[sql.columns]

    reconciliation.append({
        "query": name,
        "engine": "pandas",
        "rows_sql": len(sql),
        "rows_other": len(other),
        "match": frames_match(sql, other),
    })

# DuckDB reconciliation for q07
duck_q07 = duckdb_q07()
sql_q07 = sql_results["q07_top_per_city"]
duck_q07 = duck_q07[sql_q07.columns]

reconciliation.append({
    "query": "q07_top_per_city",
    "engine": "DuckDB",
    "rows_sql": len(sql_q07),
    "rows_other": len(duck_q07),
    "match": frames_match(sql_q07, duck_q07),
})

pd.DataFrame(reconciliation).to_csv(
    OUTPUTS / "sql_pandas_reconciliation.csv", index=False
)


# q01 without LIMIT and OFFSET
q01_unpaged = pd.read_sql_query("""
    SELECT subscriber_id, name, city, monthly_charges_inr
    FROM subscribers
    WHERE city IN ('Delhi', 'Pune')
      AND monthly_charges_inr BETWEEN 600 AND 900
      AND name LIKE 'A%'
    ORDER BY monthly_charges_inr DESC, subscriber_id
""", con)

(OUTPUTS / "q01_unpaged_rows.txt").write_text(
    str(len(q01_unpaged)), encoding="utf-8"
)


# Engine timing comparison
timings = []

def record_time(engine, query, function):
    start = time.perf_counter()
    function()
    elapsed = time.perf_counter() - start

    timings.append({
        "engine": engine,
        "query": query,
        "seconds": elapsed,
    })


for query_name in ["q07_top_per_city", "q08_usage_trend"]:
    sql_name = query_name
    sql_text = (ROOT / "queries.sql").read_text(encoding="utf-8")

    # Extract the named SQL query from the file.
    marker = f"-- name: {query_name}"
    section = sql_text.split(marker, 1)[1].split("-- name:", 1)[0]
    section = section.strip().rstrip(";")

    def run_sql(statement=section):
        pd.read_sql_query(statement, con)

    record_time("SQLite", query_name, run_sql)

    if query_name == "q07_top_per_city":
        record_time("pandas", query_name, pandas_q07)
        record_time("DuckDB", query_name, duckdb_q07)
    else:
        record_time("pandas", query_name, pandas_q08)
        record_time("DuckDB", query_name, duckdb_q08)

pd.DataFrame(timings).to_csv(
    OUTPUTS / "engine_comparison.csv", index=False
)

con.close()

print("Reconciliation completed.")
print(pd.DataFrame(reconciliation).to_string(index=False))
print("\nUnpaged q01 rows:", len(q01_unpaged))
print("\nEngine timings:")
print(pd.DataFrame(timings).to_string(index=False))
