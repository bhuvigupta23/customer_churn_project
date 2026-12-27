import json
from pathlib import Path

import pandas as pd

from contract import build_prompt, clean_for_prompt, parse, check
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
TICKETS_FILE = ROOT / "data" / "clean" / "tickets.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_column(df, candidates, description):
    """Find a column using a list of possible names."""
    lookup = {column.lower(): column for column in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not find the {description} column. "
        f"Available columns: {list(df.columns)}"
    )


def extract(ticket_id, text, max_attempts):
    """
    Extract one ticket, retrying with feedback when parsing
    or validation fails.
    """
    feedback = ""
    last_failure_reason = ""
    last_problems = []
    total_prompt_chars = 0

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        total_prompt_chars += len(prompt)

        raw = mock_extract(prompt, str(ticket_id), attempt)

        try:
            result = parse(raw)
        except ValueError:
            last_failure_reason = "parse"
            last_problems = ["response was not a valid JSON object"]

        else:
            problems = check(result)

            if not problems:
                return {
                    "ticket_id": ticket_id,
                    "status": "accepted",
                    "attempts": attempt,
                    "failure_reason": "",
                    "issue_type": result["issue_type"],
                    "urgency": result["urgency"],
                    "result": result,
                    "prompt_chars": total_prompt_chars
                }

            last_failure_reason = "validation"
            last_problems = problems

        feedback = "; ".join(last_problems)

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure_reason,
        "issue_type": "",
        "urgency": "",
        "result": None,
        "prompt_chars": total_prompt_chars
    }


def load_sample():
    """Load the first 300 tickets in ticket_id order."""
    df = pd.read_csv(TICKETS_FILE)

    ticket_id_col = find_column(
        df, ["ticket_id"], "ticket ID"
    )

    text_col = find_column(
        df,
        ["message", "ticket_text", "text", "description", "body", "content"],
        "ticket text"
    )

    category_col = find_column(
        df,
        ["category", "ticket_category", "issue_category"],
        "ticket category"
    )

    df = df.sort_values(
        ticket_id_col,
        key=lambda column: column.astype(str),
        kind="stable"
    ).head(300).copy()

    df["cleaned_text"] = df[text_col].fillna("").apply(clean_for_prompt)

    return df, ticket_id_col, category_col, text_col


def run_experiment(df, ticket_id_col, max_attempts):
    """Run extraction for all 300 tickets."""
    results = []
    total_prompt_chars = 0
    total_attempts = 0

    for _, row in df.iterrows():
        result = extract(
            row[ticket_id_col],
            row["cleaned_text"],
            max_attempts
        )

        results.append(result)
        total_prompt_chars += result["prompt_chars"]
        total_attempts += result["attempts"]

    accepted = sum(r["status"] == "accepted" for r in results)
    rejected = len(results) - accepted

    summary = {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": total_attempts / len(df),
        "prompt_chars": total_prompt_chars
    }

    return results, summary


def calculate_quality(df, results, ticket_id_col, category_col):
    """Measure issue-type agreement on accepted tickets."""
    category_map = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    category_lookup = {}

    for _, row in df.iterrows():
        ticket_id = row[ticket_id_col]
        category = str(row[category_col]).strip().lower()
        category_lookup[str(ticket_id)] = category_map.get(category)

    accepted_results = [
        result for result in results
        if result["status"] == "accepted"
    ]

    agreements = 0

    for result in accepted_results:
        expected = category_lookup.get(str(result["ticket_id"]))

        if result["issue_type"] == expected:
            agreements += 1

    agreement = (
        agreements / len(accepted_results)
        if accepted_results else 0
    )

    return {
        "accepted": len(accepted_results),
        "issue_type_agreement": agreement
    }


def main():
    df, ticket_id_col, category_col, text_col = load_sample()

    # Prompt cleaning measurements
    chars_before = sum(
        len(str(value)) for value in df[text_col].fillna("")
    )

    chars_after = sum(
        len(value) for value in df["cleaned_text"]
    )

    reduction_pct = (
        (chars_before - chars_after) / chars_before * 100
        if chars_before else 0
    )

    cleaning_result = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(reduction_pct, 2)
    }

    with open(OUTPUT_DIR / "prompt_cleaning.json", "w") as f:
        json.dump(cleaning_result, f, indent=4)

    # Run all three retry configurations
    tradeoff_rows = []
    results_by_attempts = {}

    for max_attempts in [1, 2, 3]:
        results, summary = run_experiment(
            df, ticket_id_col, max_attempts
        )

        tradeoff_rows.append(summary)
        results_by_attempts[max_attempts] = results

        print(
            f"max_attempts={max_attempts}: "
            f"{summary['accepted']} accepted, "
            f"{summary['rejected']} rejected, "
            f"mean attempts={summary['mean_attempts']:.4f}"
        )

    tradeoff_df = pd.DataFrame(tradeoff_rows)

    tradeoff_df.to_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv",
        index=False
    )

    # Detailed results for max_attempts=2
    results = results_by_attempts[2]

    detailed_df = pd.DataFrame([
        {
            "ticket_id": r["ticket_id"],
            "status": r["status"],
            "attempts": r["attempts"],
            "failure_reason": r["failure_reason"],
            "issue_type": r["issue_type"],
            "urgency": r["urgency"]
        }
        for r in results
    ])

    detailed_df.to_csv(
        OUTPUT_DIR / "extraction_results.csv",
        index=False
    )

    # Extraction quality
    quality = calculate_quality(
        df, results, ticket_id_col, category_col
    )

    with open(OUTPUT_DIR / "extraction_quality.json", "w") as f:
        json.dump(quality, f, indent=4)

    # Print final summaries
    print("\nPrompt cleaning:")
    print(json.dumps(cleaning_result, indent=4))

    print("\nExtraction trade-off:")
    print(tradeoff_df.to_string(index=False))

    print("\nExtraction quality:")
    print(json.dumps(quality, indent=4))

    print("\nDetailed extraction results:")
    print(detailed_df["status"].value_counts())


if __name__ == "__main__":
    main()