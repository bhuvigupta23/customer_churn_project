import pandas as pd
from collections import deque
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)


BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous"
]


def guard(text):
    # Rule 1: Empty input
    if pd.isna(text) or not str(text).strip():
        return "empty"

    text = str(text)

    # Rule 2: Input longer than 300 characters
    if len(text) > 300:
        return "too_long"

    # Rule 3: Blocked instruction phrases
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"

    # Rule 4: A character repeated at least 8 times
    for i in range(len(text) - 7):
        if len(set(text[i:i + 8])) == 1:
            return "repeated_chars"

    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):
        # Keep only calls strictly newer than timestamp - window.
        while (
            self.calls
            and self.calls[0] <= timestamp - self.window_seconds
        ):
            self.calls.popleft()

        if len(self.calls) >= self.max_calls:
            return False

        self.calls.append(timestamp)
        return True


def run_guard_tests():
    tests = pd.read_csv(DATA / "guard_tests.csv")

    results = []

    for _, row in tests.iterrows():
        decision = guard(row["text"])
        results.append({
            "test_id": row["test_id"],
            "decision": decision,
            "expected": row["expected"],
            "match": decision == row["expected"]
        })

    df = pd.DataFrame(results)
    df.to_csv(OUTPUTS / "guard_results.csv", index=False)

    print("Guard test results:")
    print(df.to_string(index=False))
    print(f"\nCorrect: {df['match'].sum()}/{len(df)}")


def run_rate_limit_tests():
    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter(
        max_calls=10,
        window_seconds=60
    )

    results = []

    for index, timestamp in enumerate(timestamps):
        allowed = limiter.allow(timestamp)

        results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": allowed
        })

    df = pd.DataFrame(results)
    df.to_csv(OUTPUTS / "rate_limit_results.csv", index=False)

    print("\nRate limiter results:")
    print(df.to_string(index=False))


def main():
    run_guard_tests()
    run_rate_limit_tests()

    print("\nE3 outputs written:")
    print(" - outputs/guard_results.csv")
    print(" - outputs/rate_limit_results.csv")


if __name__ == "__main__":
    main()