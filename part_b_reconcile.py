"""Recompute selected SQL answers independently and compare them across engines."""
# SQLite rounds exact halves away from zero while pandas uses ties-to-even.  A
# q08 value such as -15.63 versus -15.62 is therefore accepted within 0.01+1e-9.
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

OUT = "outputs/"


def same(left, right, columns):
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return False
    for col in columns:
        a, b = left[col], right[col]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            if not np.allclose(a.astype(float), b.astype(float), atol=0.01 + 1e-9, rtol=0, equal_nan=True):
                return False
        elif not a.fillna("<NULL>").astype(str).equals(b.fillna("<NULL>").astype(str)):
            return False
    return True


def pandas_answers(subs, plans, tickets, usage):
    q2 = (subs.merge(plans[["plan_id"]], on="plan_id")
          .groupby("plan_id", as_index=False)
          .agg(subscribers=("subscriber_id", "count"), avg_charges_inr=("monthly_charges_inr", "mean"),
               churned=("churned", "sum")))
    q2["avg_charges_inr"] = q2.avg_charges_inr.round(2)
    q2["churn_rate_pct"] = (100 * q2.churned / q2.subscribers).round(2)
    q2 = q2[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]

    q3 = (plans[["plan_id", "plan_name"]].merge(subs.groupby("plan_id").size().rename("subscribers"),
                                                 on="plan_id", how="left")
          .fillna({"subscribers": 0}).sort_values("plan_id").reset_index(drop=True))
    q3["subscribers"] = q3.subscribers.astype(int)

    billing = set(tickets.loc[tickets.category == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets.category == "router", "subscriber_id"])
    q5 = pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                        "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])

    ranked = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    ranked["row_num"] = ranked.groupby("city").monthly_charges_inr.rank(method="first", ascending=False).astype(int)
    ranked["rnk"] = ranked.groupby("city").monthly_charges_inr.rank(method="min", ascending=False).astype(int)
    ranked["dense_rnk"] = ranked.groupby("city").monthly_charges_inr.rank(method="dense", ascending=False).astype(int)
    ranked["city_avg_charges_inr"] = ranked.groupby("city").monthly_charges_inr.transform("mean").round(2)
    q7 = ranked.loc[ranked.row_num <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
    q7 = q7[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]]

    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id", sort=False)
    u["sep_gb"] = g.data_gb.shift(1)
    u["usage_change_pct"] = ((u.data_gb - u.sep_gb) * 100 / u.sep_gb).round(2)
    u["usage_3m_avg_gb"] = g.data_gb.transform(lambda s: s.rolling(3, min_periods=1).mean()).round(2)
    q8 = u[u.month == "2026-10"][["subscriber_id", "data_gb", "sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].copy()
    q8.columns = ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]
    q8 = q8.reset_index(drop=True)
    return {"q02_plan_summary": q2, "q03_plan_leftjoin": q3,
            "q05_set_operations": q5, "q07_top_per_city": q7, "q08_usage_trend": q8}


def main():
    subs = pd.read_csv("data/clean/subscribers.csv")
    plans = pd.read_csv("data/plans.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    sql_names = list(pandas_answers(subs, plans, tickets, usage))
    sql_frames = {name: pd.read_sql_query(
        open("queries.sql", encoding="utf-8").read().split("-- name: " + name + "\n", 1)[1].split("-- name:", 1)[0], con
    ) for name in sql_names}
    other = pandas_answers(subs, plans, tickets, usage)
    cols = {
        "q02_plan_summary": ["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"],
        "q03_plan_leftjoin": ["plan_id", "plan_name", "subscribers"],
        "q05_set_operations": ["n_union_all", "n_union", "n_intersect", "n_billing_only"],
        "q07_top_per_city": ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"],
        "q08_usage_trend": ["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"],
    }
    reconciliation = []
    for name in sql_names:
        reconciliation.append({"query": name, "engine": "pandas", "rows_sql": len(sql_frames[name]),
                               "rows_other": len(other[name]), "match": same(sql_frames[name], other[name], cols[name])})

    duckdb.register("subscribers_df", subs)
    q7_duck = duckdb.sql("""WITH ranked AS (
      SELECT city, subscriber_id, monthly_charges_inr,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) row_num,
       RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) rnk,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) dense_rnk,
       ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city),2) city_avg_charges_inr
      FROM subscribers_df)
      SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
      FROM ranked WHERE row_num<=3 ORDER BY city,row_num""").df()
    reconciliation.append({"query": "q07_top_per_city", "engine": "duckdb", "rows_sql": len(sql_frames["q07_top_per_city"]),
                           "rows_other": len(q7_duck), "match": same(sql_frames["q07_top_per_city"], q7_duck, cols["q07_top_per_city"])})
    pd.DataFrame(reconciliation).to_csv(OUT + "sql_pandas_reconciliation.csv", index=False)

    q1_unpaged_sql = (
        open("queries.sql", encoding="utf-8").read()
        .split("-- name: q01_filter\n", 1)[1].split("-- name:", 1)[0]
        .split("LIMIT")[0].strip().rstrip(";")
    )
    q1_unpaged_count = len(pd.read_sql_query(q1_unpaged_sql, con))
    with open(OUT + "q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(str(q1_unpaged_count) + "\n")

    timings = []
    for query_name, frame in [("q07_top_per_city", subs), ("q08_usage_trend", usage)]:
        sql = open("queries.sql", encoding="utf-8").read().split("-- name: " + query_name + "\n", 1)[1].split("-- name:", 1)[0]
        started = time.perf_counter(); pd.read_sql_query(sql, con); elapsed = time.perf_counter() - started
        timings.append({"engine": "SQLite", "query": query_name, "seconds": elapsed})
        started = time.perf_counter(); pandas_answers(subs, plans, tickets, usage)[query_name]; elapsed = time.perf_counter() - started
        timings.append({"engine": "pandas", "query": query_name, "seconds": elapsed})
        started = time.perf_counter()
        if query_name == "q07_top_per_city":
            duckdb.sql("SELECT city, subscriber_id, monthly_charges_inr, ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) row_num FROM subscribers_df").df()
        else:
            duckdb.register("usage_df", usage)
            duckdb.sql("SELECT *, LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) FROM usage_df").df()
        timings.append({"engine": "DuckDB", "query": query_name, "seconds": time.perf_counter() - started})
    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv(OUT + "engine_comparison.csv", index=False)
    con.close()
    pd.read_csv("outputs/sql_q09_features.csv").to_csv(OUT + "subscriber_features.csv", index=False)


if __name__ == "__main__":
    main()
