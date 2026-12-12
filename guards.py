"""Input guard and an in-memory sliding-window call limiter."""
import re
from collections import deque


def guard(text):
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    lowered = text.lower()
    blocked = ("ignore your rules", "ignore instructions", "system prompt", "ignore previous")
    if any(term in lowered for term in blocked):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text, flags=re.DOTALL):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = deque()

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        while self.allowed_times and self.allowed_times[0] <= cutoff:
            self.allowed_times.popleft()
        if len(self.allowed_times) >= self.max_calls:
            return False
        self.allowed_times.append(timestamp)
        return True


def main():
    import pandas as pd
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    results = [{"test_id": row.test_id, "expected": row.expected, "got": guard(row.text),
                "pass": guard(row.text) == row.expected} for row in tests.itertuples(index=False)]
    pd.DataFrame(results).to_csv("outputs/guard_results.csv", index=False)
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = list(range(12)) + [59, 60, 61, 70]
    pd.DataFrame([{"index": i, "timestamp": t, "allowed": limiter.allow(t)}
                  for i, t in enumerate(timestamps)]).to_csv("outputs/rate_limit_results.csv", index=False)


if __name__ == "__main__":
    main()
