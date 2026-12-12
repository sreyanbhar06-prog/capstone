"""Validate 300 synthetic ticket extractions and measure retry trade-offs."""
import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)


def extract(ticket_id, text, max_attempts):
    feedback = ""
    prompts = []
    last_failure = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompts.append(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            last_failure = "parse"
            feedback = "Your previous response was invalid: response was not strict JSON. Return a JSON object only."
            continue
        problems = check(result)
        if not problems:
            return {"ticket_id": ticket_id, "status": "accepted", "attempts": attempt,
                    "failure_reason": "", "issue_type": result["issue_type"],
                    "urgency": result["urgency"], "prompts": prompts, "result": result}
        last_failure = "validation"
        feedback = "Your previous response was invalid: " + "; ".join(problems) + ". Please correct the JSON."
    return {"ticket_id": ticket_id, "status": "rejected", "attempts": max_attempts,
            "failure_reason": last_failure, "issue_type": "", "urgency": "",
            "prompts": prompts, "result": None}


def main():
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False).sort_values("ticket_id").head(300)
    cleaned = [clean_for_prompt(text) for text in tickets.text]
    with open(OUT / "prompt_cleaning.json", "w") as f:
        json.dump({"chars_before": int(tickets.text.str.len().sum()),
                   "chars_after": int(sum(map(len, cleaned))),
                   "reduction_pct": float(100 * (tickets.text.str.len().sum() - sum(map(len, cleaned))) / tickets.text.str.len().sum())}, f, indent=2)

    tradeoff = []
    all_by_attempt = {}
    for max_attempts in [1, 2, 3]:
        records = [extract(row.ticket_id, row.text, max_attempts) for row in tickets.itertuples()]
        all_by_attempt[max_attempts] = records
        calls = sum(record["attempts"] for record in records)
        chars = sum(len(prompt) for record in records for prompt in record["prompts"])
        accepted = sum(record["status"] == "accepted" for record in records)
        tradeoff.append({"max_attempts": max_attempts, "accepted": accepted,
                         "rejected": len(records) - accepted, "mean_attempts": calls / len(records),
                         "prompt_chars": chars})
    pd.DataFrame(tradeoff).to_csv(OUT / "extraction_tradeoff.csv", index=False)
    results = [{k: row[k] for k in ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]}
               for row in all_by_attempt[2]]
    pd.DataFrame(results).to_csv(OUT / "extraction_results.csv", index=False)
    source = tickets.set_index("ticket_id").category
    accepted = [r for r in all_by_attempt[2] if r["status"] == "accepted"]
    mapping = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
               "cancellation": "cancellation", "other": "other"}
    agreement = sum(r["issue_type"] == mapping[source.loc[r["ticket_id"]]] for r in accepted) / len(accepted)
    with open(OUT / "extraction_quality.json", "w") as f:
        json.dump({"accepted": len(accepted), "issue_type_agreement": agreement}, f, indent=2)
    print("Extraction: %s accepted of %s" % (len(accepted), len(tickets)))


if __name__ == "__main__":
    main()
