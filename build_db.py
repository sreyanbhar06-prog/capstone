"""Build the constrained SQLite database and record constraint checks."""
import os
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path("data/care.db")
OUTPUT = Path("outputs")


def connect_db():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def subscriber_values(row):
    return (
        row["subscriber_id"], row["name"], row["phone"], row["city"], row["plan_id"],
        row["contract"], int(row["tenure_months"]), float(row["monthly_charges_inr"]),
        int(row["support_calls_30d"]), 1 if row["autopay"] == "Yes" else 0,
        row["signup_date"] or None, row["cancellation_reason"],
        int(row["retention_offer_declined"]), int(row["churned"]),
    )


def record_attempt(connection, test_name, sql, values):
    savepoint = "test_" + test_name
    connection.execute("SAVEPOINT " + savepoint)
    try:
        connection.execute(sql, values)
        result = {"test": test_name, "raised": False, "message": "insert unexpectedly succeeded"}
    except sqlite3.IntegrityError as exc:
        result = {"test": test_name, "raised": True, "message": str(exc)}
    finally:
        connection.execute("ROLLBACK TO " + savepoint)
        connection.execute("RELEASE " + savepoint)
    return result


def run_constraint_checks(connection, subscriber_frame):
    first = subscriber_frame.iloc[0]
    existing_phone = str(first["phone"])
    values_template = {
        "name": "Constraint Test", "phone": "9000000001", "city": "Delhi",
        "contract": "month-to-month", "tenure_months": 12, "monthly_charges_inr": 299,
        "support_calls_30d": 0, "autopay": 0, "signup_date": None,
        "cancellation_reason": "", "retention_offer_declined": 0, "churned": 0,
    }
    subscriber_sql = (
        "INSERT INTO subscribers (subscriber_id,name,phone,city,plan_id,contract,tenure_months,"
        "monthly_charges_inr,support_calls_30d,autopay,signup_date,cancellation_reason,"
        "retention_offer_declined,churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
    )

    checks = []
    cases = [
        ("fk_unknown_plan", {**values_template, "subscriber_id": "SX1001", "plan_id": "P99"}),
        ("pk_duplicate", {**values_template, "subscriber_id": first["subscriber_id"],
                          "plan_id": first["plan_id"]}),
        ("unique_phone", {**values_template, "subscriber_id": "SX1002", "phone": existing_phone,
                          "plan_id": first["plan_id"]}),
        ("not_null_name", {**values_template, "subscriber_id": "SX1003", "name": None,
                           "plan_id": first["plan_id"]}),
    ]
    field_order = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                   "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
                   "cancellation_reason", "retention_offer_declined", "churned"]
    for name, row in cases:
        checks.append(record_attempt(
            connection, name, subscriber_sql, tuple(row.get(field) for field in field_order)
        ))

    ticket_sql = (
        "INSERT INTO tickets (ticket_id,subscriber_id,created_at,category,channel,priority,city,"
        "agent_id,resolution_hours,text) VALUES (?,?,?,?,?,?,?,?,?,?)"
    )
    checks.append(record_attempt(
        connection, "fk_unknown_subscriber", ticket_sql,
        ("TX9999", "S59999", "2026-10-01T12:00:00", "billing", "app", "Low",
         "Delhi", "A01", None, "constraint test"),
    ))

    default_name = "defaults"
    default_savepoint = "test_defaults"
    connection.execute("SAVEPOINT " + default_savepoint)
    try:
        connection.execute(
            "INSERT INTO subscribers (subscriber_id,name,phone,city,plan_id,contract,tenure_months,"
            "monthly_charges_inr,autopay,signup_date,cancellation_reason,retention_offer_declined,churned) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("SX1004", "Default Test", "9000000004", "Delhi", "P01", "month-to-month",
             12, 299, 0, None, "", 0, 0),
        )
        country, calls = connection.execute(
            "SELECT country,support_calls_30d FROM subscribers WHERE subscriber_id='SX1004'"
        ).fetchone()
        checks.append({"test": default_name, "raised": False,
                       "message": "country=%s;support_calls_30d=%s" % (country, calls)})
    finally:
        connection.execute("ROLLBACK TO " + default_savepoint)
        connection.execute("RELEASE " + default_savepoint)

    return checks


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    connection = connect_db()
    with open("schema.sql", encoding="utf-8") as f:
        connection.executescript(f.read())

    plans = pd.read_csv("data/plans.csv", keep_default_na=False)
    subscribers = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False)
    agents = pd.read_csv("data/agents.csv", keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv", keep_default_na=False)

    connection.executemany(
        "INSERT INTO plans (plan_id,plan_name,line,monthly_price_inr,data_cap_gb) VALUES (?,?,?,?,?)",
        [tuple(row) for row in plans[["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"]]
         .itertuples(index=False, name=None)],
    )
    connection.executemany(
        "INSERT INTO subscribers (subscriber_id,name,phone,city,plan_id,contract,tenure_months,"
        "monthly_charges_inr,support_calls_30d,autopay,signup_date,cancellation_reason,"
        "retention_offer_declined,churned) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [subscriber_values(row) for _, row in subscribers.iterrows()],
    )
    connection.executemany(
        "INSERT INTO agents (agent_id,agent_name,city,hours_before,hours_after) VALUES (?,?,?,?,?)",
        [tuple(row) for row in agents.itertuples(index=False, name=None)],
    )
    ticket_rows = []
    for _, row in tickets.iterrows():
        resolution = None if row["resolution_hours"] == "" else float(row["resolution_hours"])
        ticket_rows.append((
            row["ticket_id"], row["subscriber_id"], row["created_at"], row["category"],
            row["channel"], row["priority"], row["city"], row["agent_id"], resolution, row["text"],
        ))
    connection.executemany(
        "INSERT INTO tickets (ticket_id,subscriber_id,created_at,category,channel,priority,city,"
        "agent_id,resolution_hours,text) VALUES (?,?,?,?,?,?,?,?,?,?)",
        ticket_rows,
    )
    connection.executemany(
        "INSERT INTO monthly_usage (subscriber_id,month,data_gb) VALUES (?,?,?)",
        [(row.subscriber_id, row.month, float(row.data_gb)) for row in usage.itertuples(index=False)],
    )
    connection.commit()

    checks = run_constraint_checks(connection, subscribers)
    pd.DataFrame(checks, columns=["test", "raised", "message"]).to_csv(
        OUTPUT / "constraint_tests.csv", index=False
    )
    counts = []
    for table in ("plans", "subscribers", "agents", "tickets", "monthly_usage"):
        count = connection.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
        counts.append({"table": table, "rows": count})
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv(OUTPUT / "db_counts.csv", index=False)
    connection.close()
    print("Built database with %s subscribers and %s tickets" %
          (counts[1]["rows"], counts[3]["rows"]))


if __name__ == "__main__":
    main()
