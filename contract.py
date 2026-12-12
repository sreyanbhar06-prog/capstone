"""The extraction schema is the single source for prompt instructions and validation."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "rule": "one sentence"},
    "customer_name": {"type": ["string", "null"]},
    "product": {"type": ["string", "null"]},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": ["number", "null"]},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    contract = json.dumps(CONTRACT, ensure_ascii=False, separators=(",", ":"))
    pieces = ["Write only valid JSON following this contract:", contract]
    if feedback:
        pieces.append(feedback)
    pieces.append("MESSAGE: " + clean_for_prompt(text))
    return "\n".join(pieces)


def parse(raw):
    try:
        result = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("parse: response is not strict JSON") from exc
    if not isinstance(result, dict):
        raise ValueError("parse: response must be a JSON object")
    return result


def check(result):
    problems = []
    for key, spec in CONTRACT.items():
        if key not in result:
            problems.append("missing key: " + key)
            continue
        value = result[key]
        allowed_types = spec["type"] if isinstance(spec["type"], list) else [spec["type"]]
        valid_type = False
        for kind in allowed_types:
            if kind == "null" and value is None:
                valid_type = True
            elif kind == "string" and isinstance(value, str):
                valid_type = True
            elif kind == "boolean" and isinstance(value, bool):
                valid_type = True
            elif kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
                valid_type = True
        if not valid_type:
            problems.append("wrong type: " + key)
            continue
        if "allowed" in spec and value not in spec["allowed"]:
            problems.append("value outside allowed list: " + key)
        if key == "reasoning" and isinstance(value, str) and not value.strip():
            problems.append("wrong value: reasoning must contain one sentence")
    extras = sorted(set(result) - set(CONTRACT))
    if extras:
        problems.append("unexpected keys: " + ", ".join(extras))
    return problems
