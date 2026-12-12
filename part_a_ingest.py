"""Fetch the paginated mock ticket service with bounded retry handling."""
import json
import os
import time
from pathlib import Path

import requests

from mock_api import MockTicketAPI

OUTPUT = Path("outputs/ingest_report.json")


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": None,
        "auth_failure_retried": False,
    }
    rows = []
    page = 1
    while True:
        failures = 0
        backoff = 1
        while True:
            stats["api_calls"] += 1
            try:
                response = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError("page %s failed after five consecutive timeouts" % page)
                wait_seconds = backoff
                sleep(wait_seconds)
                stats["simulated_wait_seconds"] += wait_seconds
                backoff *= 2
                continue

            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if failures >= 5:
                    raise RuntimeError("page %s failed after five consecutive HTTP 429 responses" % page)
                retry_after = response.headers.get("Retry-After")
                wait_seconds = float(retry_after) if retry_after is not None else backoff
                sleep(wait_seconds)
                stats["simulated_wait_seconds"] += wait_seconds
                if retry_after is None:
                    backoff *= 2
                continue
            if response.status_code in (400, 401):
                raise RuntimeError("HTTP %s while fetching page %s" % (response.status_code, page))
            if not response.ok:
                raise RuntimeError("HTTP %s while fetching page %s" % (response.status_code, page))

            page_rows = response.json()
            if not page_rows:
                stats["raw_rows_fetched"] = len(rows)
                unique_rows = []
                seen = set()
                for row in rows:
                    if row["ticket_id"] not in seen:
                        seen.add(row["ticket_id"])
                        unique_rows.append(row)
                stats["unique_tickets"] = len(unique_rows)
                stats["duplicates_removed"] = len(rows) - len(unique_rows)
                return unique_rows, stats
            rows.extend(page_rows)
            stats["pages_with_data"] += 1
            break
        page += 1


def probe_auth_failure():
    """Record the no-header response separately without retrying it."""
    response = MockTicketAPI().get(page=1, per_page=50, headers={})
    return response.status_code, False


def main():
    os.makedirs("outputs", exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda seconds: None)
    stats["auth_failure_status"], stats["auth_failure_retried"] = probe_auth_failure()
    OUTPUT.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("Fetched %s unique tickets from %s API calls" % (len(rows), stats["api_calls"]))


if __name__ == "__main__":
    main()
