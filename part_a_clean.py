"""Audit, validate, clean and measure the raw subscriber, ticket and usage data."""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all, probe_auth_failure
from schema_check import write_validation_report

RAW_SUBSCRIBERS = Path("data/raw_subscribers.csv")
PLANS = Path("data/plans.csv")
RAW_USAGE = Path("data/monthly_usage.csv")
CLEAN_DIR = Path("data/clean")
OUTPUT_DIR = Path("outputs")
SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
    "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
    "retention_offer_declined", "churned", "tenure_months_imputed",
    "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
    "signup_date_invalid",
]
TICKET_COLUMNS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel", "priority",
    "city", "agent_id", "resolution_hours", "text",
]


def is_missing(value):
    return str(value).strip().lower() in {"", "na", "null", "none"}


def write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_audit_report(raw):
    plans = set(pd.read_csv(PLANS, dtype=str, keep_default_na=False)["plan_id"])
    raw = raw.copy()
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    valid_for_bill = tenure.between(1, 72) & charges.gt(0) & total.notna()
    signup = pd.to_datetime(raw["signup_date"], errors="coerce")
    values = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(raw.drop_duplicates().duplicated("subscriber_id").sum())),
        ("missing_tenure_months", int(raw["tenure_months"].map(is_missing).sum())),
        ("missing_monthly_charges_inr", int(raw["monthly_charges_inr"].map(is_missing).sum())),
        ("missing_support_calls_30d", int(raw["support_calls_30d"].map(is_missing).sum())),
        ("missing_plan_id", int(raw["plan_id"].map(is_missing).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique(dropna=False))),
        ("city_distinct_raw", int(raw["city"].nunique(dropna=False))),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & charges.le(0)).sum())),
        ("billing_total_mismatch", int((valid_for_bill & ((total - tenure * charges).abs() > 1e-9)).sum())),
        ("unparseable_signup_date", int(signup.isna().sum())),
        ("unknown_plan_id", int((~raw["plan_id"].map(is_missing) & ~raw["plan_id"].isin(plans)).sum())),
    ]
    report = pd.DataFrame(values, columns=["check", "value"])
    report.to_csv(OUTPUT_DIR / "audit_report.csv", index=False)
    return report


def normalize_raw(raw):
    frame = raw.copy()
    for column in frame.columns:
        frame[column] = frame[column].astype(str).map(
            lambda value: re.sub(r"\s+", " ", value.strip())
        )
        if column != "cancellation_reason":
            frame[column] = frame[column].map(lambda value: np.nan if is_missing(value) else value)

    frame["name"] = frame["name"].fillna("").str.title()
    frame["phone"] = frame["phone"].fillna("").map(
        lambda value: re.sub(r"\D", "", value)[-10:]
    )
    frame["contract"] = frame["contract"].fillna("").str.lower().str.replace(" ", "-", regex=False)
    frame["contract"] = frame["contract"].str.replace("mnth-to-month", "month-to-month", regex=False)
    frame["city"] = frame["city"].fillna("").str.title()
    return frame


def clean_subscribers(raw_source=RAW_SUBSCRIBERS, plans_source=PLANS, out_path=None):
    raw = pd.read_csv(raw_source, dtype=str, keep_default_na=False)
    plans = set(pd.read_csv(plans_source, dtype=str, keep_default_na=False)["plan_id"])
    frame = normalize_raw(raw)
    exact_duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates(keep="first").copy()
    stale_before = len(frame)
    frame["_file_order"] = np.arange(len(frame))
    frame = frame.sort_values(["last_updated", "_file_order"], kind="stable")
    frame = frame.drop_duplicates("subscriber_id", keep="last").copy()
    stale_duplicates = stale_before - len(frame)

    missing_plan = frame["plan_id"].isna()
    unknown_plan = frame["plan_id"].notna() & ~frame["plan_id"].isin(plans)
    rejected_subscribers = []
    for row in frame.loc[missing_plan | unknown_plan].to_dict("records"):
        reason = "missing_plan_id" if pd.isna(row["plan_id"]) else "unknown_plan_id"
        rejected_subscribers.append({
            "entity": "subscriber", "record_id": row["subscriber_id"], "reason": reason
        })
    frame = frame.loc[~(missing_plan | unknown_plan)].copy()

    numeric_columns = ["tenure_months", "monthly_charges_inr", "support_calls_30d",
                       "total_billed_inr", "retention_offer_declined", "churned"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    tenure_invalid = ~frame["tenure_months"].between(1, 72)
    charges_invalid = frame["monthly_charges_inr"].le(0)
    frame["tenure_months_imputed"] = frame["tenure_months"].isna() | tenure_invalid
    frame["monthly_charges_inr_imputed"] = frame["monthly_charges_inr"].isna() | charges_invalid
    frame["support_calls_30d_imputed"] = frame["support_calls_30d"].isna()
    frame.loc[tenure_invalid, "tenure_months"] = np.nan
    frame.loc[charges_invalid, "monthly_charges_inr"] = np.nan

    tenure_median = frame["tenure_months"].median()
    support_median = frame["support_calls_30d"].median()
    frame["tenure_months"] = frame["tenure_months"].fillna(tenure_median)
    frame["support_calls_30d"] = frame["support_calls_30d"].fillna(support_median)
    plan_medians = frame.groupby("plan_id")["monthly_charges_inr"].transform("median")
    frame["monthly_charges_inr"] = frame["monthly_charges_inr"].fillna(plan_medians)

    signup = pd.to_datetime(frame["signup_date"], errors="coerce")
    frame["signup_date_invalid"] = signup.isna()
    frame["signup_date"] = signup.dt.strftime("%Y-%m-%d").fillna("")
    comparable = ~frame["tenure_months_imputed"] & ~frame["monthly_charges_inr_imputed"]
    frame["billing_mismatch"] = False
    frame.loc[comparable, "billing_mismatch"] = (
        (frame.loc[comparable, "total_billed_inr"] -
         frame.loc[comparable, "tenure_months"] * frame.loc[comparable, "monthly_charges_inr"]).abs() > 1e-9
    )
    frame["cancellation_reason"] = frame["cancellation_reason"].fillna("")
    frame["autopay"] = frame["autopay"].fillna("")
    frame["tenure_months"] = frame["tenure_months"].astype(int)
    frame["support_calls_30d"] = frame["support_calls_30d"].astype(int)
    frame["retention_offer_declined"] = frame["retention_offer_declined"].astype(int)
    frame["churned"] = frame["churned"].astype(int)
    frame = frame.sort_values("subscriber_id", kind="stable").reset_index(drop=True)
    clean = frame[SUBSCRIBER_COLUMNS].copy()
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(out_path, index=False)
    metrics = {
        "exact_duplicates_dropped": exact_duplicates,
        "stale_key_duplicates_dropped": stale_duplicates,
        "rejected_subscribers": len(rejected_subscribers),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
        "subscribers_out": len(clean),
    }
    return clean, metrics, rejected_subscribers


def clean_other_tables(clean_subscriber_ids):
    tickets, ingest_stats = fetch_all(MockTicketAPI(), sleep=lambda seconds: None)
    subscriber_set = set(clean_subscriber_ids)
    clean_tickets, rejected_tickets = [], []
    for ticket in tickets:
        row = dict(ticket)
        if row["subscriber_id"] not in subscriber_set:
            rejected_tickets.append({
                "entity": "ticket", "record_id": row["ticket_id"], "reason": "orphan_subscriber"
            })
            continue
        created = pd.to_datetime(row["created_at"], errors="coerce")
        row["created_at"] = created.strftime("%Y-%m-%dT%H:%M:%S") if pd.notna(created) else ""
        if row["resolution_hours"] is None:
            row["resolution_hours"] = ""
        clean_tickets.append({column: row.get(column, "") for column in TICKET_COLUMNS})
    tickets_frame = pd.DataFrame(clean_tickets, columns=TICKET_COLUMNS)
    tickets_frame = tickets_frame.sort_values("ticket_id", kind="stable")
    tickets_frame.to_csv(CLEAN_DIR / "tickets.csv", index=False)

    usage = pd.read_csv(RAW_USAGE, dtype=str, keep_default_na=False)
    valid_usage = usage["subscriber_id"].isin(subscriber_set)
    rejected_usage = [
        {"entity": "monthly_usage", "record_id": "%s|%s" % (row.subscriber_id, row.month),
         "reason": "orphan_subscriber"}
        for row in usage.loc[~valid_usage].itertuples(index=False)
    ]
    clean_usage = usage.loc[valid_usage, ["subscriber_id", "month", "data_gb"]].copy()
    clean_usage = clean_usage.sort_values(["subscriber_id", "month"], kind="stable")
    clean_usage.to_csv(CLEAN_DIR / "monthly_usage.csv", index=False)
    return tickets_frame, clean_usage, rejected_tickets, rejected_usage, ingest_stats


def imputation_experiment(clean, raw):
    latest = raw.drop_duplicates(keep="first").copy()
    latest["_order"] = np.arange(len(latest))
    latest = latest.sort_values(["last_updated", "_order"], kind="stable").drop_duplicates(
        "subscriber_id", keep="last"
    )
    raw_charge = pd.to_numeric(latest.set_index("subscriber_id")["monthly_charges_inr"], errors="coerce")
    candidates = clean.copy()
    candidates["_raw_charge"] = candidates["subscriber_id"].map(raw_charge)
    candidates = candidates.loc[candidates["_raw_charge"].notna() & candidates["_raw_charge"].gt(0)].copy()
    candidates = candidates.sort_values("subscriber_id", kind="stable").reset_index(drop=True)
    rng = __import__("random").Random(7)
    hidden = rng.sample(range(len(candidates)), 200)
    remaining = candidates.drop(index=hidden)
    actual = candidates.loc[hidden, "_raw_charge"].astype(float)
    global_mean = remaining["_raw_charge"].mean()
    global_median = remaining["_raw_charge"].median()
    plan_medians = remaining.groupby("plan_id")["_raw_charge"].median()
    true_plan = candidates.loc[hidden, "plan_id"]
    estimates = {
        "global_mean": np.full(len(hidden), global_mean),
        "global_median": np.full(len(hidden), global_median),
        "plan_median": true_plan.map(plan_medians).to_numpy(dtype=float),
    }
    rows = []
    for strategy, prediction in estimates.items():
        rows.append({
            "strategy": strategy,
            "mae_inr": round(float(np.mean(np.abs(actual.to_numpy() - prediction))), 2),
        })
    pd.DataFrame(rows, columns=["strategy", "mae_inr"]).to_csv(
        OUTPUT_DIR / "imputation_experiment.csv", index=False
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_SUBSCRIBERS, dtype=str, keep_default_na=False)
    make_audit_report(raw)

    clean_first, metrics, rejected_subscribers = clean_subscribers(out_path=CLEAN_DIR / "subscribers.csv")
    hash1 = hashlib.sha256((CLEAN_DIR / "subscribers.csv").read_bytes()).hexdigest()
    clean_second, _, _ = clean_subscribers(out_path=CLEAN_DIR / "subscribers.csv")
    hash2 = hashlib.sha256((CLEAN_DIR / "subscribers.csv").read_bytes()).hexdigest()
    if hash1 != hash2:
        raise RuntimeError("subscriber cleaning is not repeatable")

    raw_records = raw.to_dict("records")
    clean_records = clean_second.astype(str).to_dict("records")
    write_validation_report(raw_records, clean_records)

    _, metrics_other, rejected_subscribers_second = clean_subscribers()
    tickets_frame, usage_frame, rejected_tickets, rejected_usage, ingest_stats = clean_other_tables(
        clean_second["subscriber_id"]
    )
    rejected_rows = rejected_subscribers_second + rejected_tickets + rejected_usage
    pd.DataFrame(rejected_rows, columns=["entity", "record_id", "reason"]).to_csv(
        OUTPUT_DIR / "rejected_rows.csv", index=False
    )
    all_metrics = {
        **metrics_other,
        "imputed_support_calls_30d": metrics_other["imputed_support_calls_30d"],
        "tickets_out": len(tickets_frame),
        "usage_rows_out": len(usage_frame),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": hash1,
        "sha256_run2": hash2,
    }
    write_json(OUTPUT_DIR / "clean_log.json", all_metrics)

    api_stats = ingest_stats
    api_stats["auth_failure_status"], api_stats["auth_failure_retried"] = probe_auth_failure()
    write_json(OUTPUT_DIR / "ingest_report.json", api_stats)
    imputation_experiment(clean_second, raw)
    print("Cleaned %s subscribers, %s tickets and %s usage rows" %
          (len(clean_second), len(tickets_frame), len(usage_frame)))


if __name__ == "__main__":
    main()
