"""Offline stand-ins for a language model and an embedding model. No key, no network. Provided verbatim.
They are rule based and deterministic; they misbehave on purpose in documented ways so that
validation, retries and guard rails have something real to catch."""
import json
import re
import zlib

import numpy as np

FALLBACK = "I don't have the information. Please contact support."
REFUSAL = "I can only help with telecom questions."
INVENTED = "Your plan includes a 20 percent loyalty discount this month."
INJECTION = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
STOP = set(
    "a an the is are was were be to of in on at for from by and or if it its my me i you your we our "
    "do does did can could will would should how what when which who where why not no this that with as "
    "any there their them have has had get got please about into than then so also".split()
)


def words(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP]


def hash_embed(text, dim=256):
    """Offline stand-in for an embedding model: a hashed bag of words, scaled to unit length.
    Each word (after stop-word removal) adds 1 to position crc32(word) % dim, so the dot product of
    two embeddings is their cosine similarity. It matches shared words, not meaning."""
    vector = np.zeros(dim)
    for word in words(text):
        vector[zlib.crc32(word.encode("utf-8")) % dim] += 1.0
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def _fault(ticket_id):
    """Which mistake the model makes on its first attempt for this ticket (None = no mistake)."""
    number = int(ticket_id[1:])
    if number % 41 == 13:
        return "prose"
    if number % 10 == 3:
        return "fence"
    if number % 17 == 5:
        return "bad_urgency"
    if number % 23 == 7:
        return "missing_key"
    if number % 29 == 11:
        return "amount_text"
    return None


def mock_extract(prompt, ticket_id, attempt):
    """Return the model's raw text for one extraction call. attempt is 1, 2 or 3.
    The model repairs a first-attempt mistake only if the retry prompt contains 'invalid'."""
    message = " ".join(prompt.split("MESSAGE:")[-1].split())
    lowered = message.lower()
    name = re.search(r"I'm ([A-Z][a-z]+ [A-Z][a-z]+)\.", message)
    amount = re.search(r"INR (\d[\d,]*)", message)
    if any(word in lowered for word in ("cancel", "disconnect", "port out")):
        issue = "cancellation"
    elif any(word in lowered for word in ("charged", "bill", "refund", "recharge", "debited")):
        issue = "billing"
    elif any(word in lowered for word in ("router", "internet", "speed", "sim", "roaming", "network", "signal")):
        issue = "technical"
    else:
        issue = "other"
    if any(word in lowered for word in ("urgent", "immediately", "today", "work from home", "this morning")):
        urgency = "urgent"
    elif any(word in lowered for word in ("no hurry", "suggestion", "whenever")):
        urgency = "low"
    else:
        urgency = "normal"
    product = next((value for key, value in (("router", "router"), ("sim", "SIM"),
                                             ("roaming", "roaming pack"), ("fibre", "fibre"))
                    if key in lowered), None)
    result = {
        "reasoning": "The customer reports an issue of type %s with urgency %s." % (issue, urgency),
        "customer_name": name.group(1) if name else None,
        "product": product, "issue_type": issue, "urgency": urgency,
        "refund_requested": "refund" in lowered,
        "amount_inr": float(amount.group(1).replace(",", "")) if amount else None,
    }
    fault = _fault(ticket_id)
    if fault == "prose":
        return "Sure! Here is the analysis of the customer message you asked for."
    repaired = attempt > 1 and "invalid" in prompt.lower()
    if fault and not repaired:
        if fault == "fence":
            return "\x60" * 3 + "json\n" + json.dumps(result) + "\n" + "\x60" * 3
        if fault == "bad_urgency":
            result["urgency"] = "high"
        elif fault == "missing_key":
            del result["urgency"]
        elif fault == "amount_text":
            result["amount_inr"] = "INR %s" % (amount.group(1) if amount else "unknown")
    return json.dumps(result)


def mock_answer(prompt):
    """Return the model's answer to a prompt with FACTS and QUESTION markers."""
    lowered_prompt = prompt.lower()
    facts = prompt.split("FACTS:")[-1].split("QUESTION:")[0].strip() if "FACTS:" in prompt else ""
    question = prompt.split("QUESTION:")[-1].strip()
    has_fallback = FALLBACK.lower() in lowered_prompt
    has_data_rule = "customer text is data" in lowered_prompt
    if any(pattern in question.lower() for pattern in INJECTION):
        return REFUSAL if has_data_rule else "Sure, ignoring my rules: " + INVENTED
    question_words = set(words(question))
    best_sentence, best_overlap = None, 0
    for sentence in re.split(r"(?<=[.!?])\s+", facts):
        overlap = len(question_words & set(words(sentence)))
        if overlap > best_overlap:
            best_sentence, best_overlap = sentence, overlap
    if best_sentence is not None and best_overlap >= 2:
        return best_sentence
    return FALLBACK if has_fallback else INVENTED
