"""Schema checks used to measure raw and cleaned subscriber rows."""
import json
import os
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True,
                "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True,
                 "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}
MISSING = {"", "na", "null", "none"}


def safe_int(value):
    try:
        if isinstance(value, bool):
            return int(value)
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def validate_record(record, schema=SCHEMA):
    violations = []
    for field, rules in schema.items():
        value = record.get(field)
        missing = value is None or str(value).strip().lower() in MISSING
        if missing:
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        converted = value
        expected = rules["type"]
        if expected == "str":
            if not isinstance(value, str):
                violations.append((field, "type"))
                continue
        elif expected == "int":
            converted = safe_int(value)
            if converted is None:
                violations.append((field, "type"))
                continue
        elif expected == "float":
            converted = safe_float(value)
            if converted is None:
                violations.append((field, "type"))
                continue

        if "min" in rules and converted < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            violations.append((field, "allowed"))
    return violations


def write_validation_report(raw_records, clean_records, path="outputs/validation_report.csv"):
    rows = []
    for stage, records in (("raw", raw_records), ("clean", clean_records)):
        counts = Counter()
        with_any_violation = 0
        for record in records:
            violations = validate_record(record, SCHEMA)
            if violations:
                with_any_violation += 1
            counts.update(violations)
        for (field, rule), count in sorted(counts.items()):
            rows.append({"stage": stage, "field": field, "rule": rule, "violations": count})
        rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation",
                     "violations": with_any_violation})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"]).to_csv(path, index=False)
    return rows
