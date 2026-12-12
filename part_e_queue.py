"""Build urgency-only and risk-aware ticket queues from measured outputs."""
import json
from pathlib import Path

import pandas as pd

OUT = Path("outputs")


def main():
    extracted = pd.read_csv(OUT / "extraction_results.csv", keep_default_na=False)
    extracted = extracted[extracted.status == "accepted"].copy()
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    scores = pd.read_csv(OUT / "churn_scores.csv")
    features = pd.read_csv(OUT / "subscriber_features.csv", keep_default_na=False)
    combined = (extracted.merge(tickets[["ticket_id", "subscriber_id", "created_at"]], on="ticket_id", how="left")
                .merge(scores, on="subscriber_id", how="left")
                .merge(features[["subscriber_id", "churned"]], on="subscriber_id", how="left"))
    urgency_rank = {"urgent": 0, "normal": 1, "low": 2}
    risk_rank = {"High": 0, "Medium": 1, "Low": 2}
    combined["urgency_rank"] = combined.urgency.map(urgency_rank)
    combined["risk_rank"] = combined.risk_band.map(risk_rank)
    urgency = combined.sort_values(["urgency_rank", "created_at", "ticket_id"], kind="stable").head(25)
    risk = combined.sort_values(["urgency_rank", "risk_rank", "created_at", "ticket_id"], kind="stable").head(25)
    risk[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        OUT / "priority_queue.csv", index=False)

    base_rate = features.churned.astype(int).mean()
    def churn_rate(frame):
        distinct = frame.drop_duplicates("subscriber_id")
        return len(distinct), float(distinct.churned.astype(int).mean())
    urgency_distinct, urgency_rate = churn_rate(urgency)
    risk_distinct, risk_rate = churn_rate(risk)
    result = {"base_churn_rate": float(base_rate),
              "urgency_only_distinct_subscribers": urgency_distinct,
              "urgency_only_churn_rate": urgency_rate,
              "risk_aware_distinct_subscribers": risk_distinct,
              "risk_aware_churn_rate": risk_rate,
              "risk_aware_lift": float(risk_rate / base_rate),
              "urgency_only_low_band_tickets": int((urgency.risk_band == "Low").sum())}
    with open(OUT / "queue_evaluation.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
