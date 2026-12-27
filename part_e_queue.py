import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)


def find_column(df, candidates, description):
    lookup = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]

    raise ValueError(
        f"Could not find {description}. "
        f"Available columns: {df.columns.tolist()}"
    )


def normalise_id(value):
    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def load_inputs():
    extractions = pd.read_csv(OUTPUTS / "extraction_results.csv")
    tickets = pd.read_csv(DATA / "clean" / "tickets.csv")
    subscribers = pd.read_csv(DATA / "clean" / "subscribers.csv")
    churn_scores = pd.read_csv(OUTPUTS / "churn_scores.csv")
    features = pd.read_csv(OUTPUTS / "subscriber_features.csv")

    # Extraction fields
    extraction_id = find_column(extractions, ["ticket_id"], "extraction ticket ID")
    status_col = find_column(extractions, ["status", "extraction_status"], "extraction status")
    urgency_col = find_column(extractions, ["urgency"], "urgency")
    issue_col = find_column(extractions, ["issue_type"], "issue type")

    extractions = extractions[
        extractions[status_col].astype(str).str.lower().eq("accepted")
    ].copy()

    extractions = extractions.rename(columns={
        extraction_id: "ticket_id",
        urgency_col: "urgency",
        issue_col: "issue_type"
    })

    # Ticket metadata
    ticket_id = find_column(tickets, ["ticket_id"], "ticket ID")
    subscriber_id = find_column(tickets, ["subscriber_id"], "subscriber ID")
    created_at = find_column(tickets, ["created_at"], "ticket creation date")

    tickets = tickets.rename(columns={
        ticket_id: "ticket_id",
        subscriber_id: "subscriber_id",
        created_at: "created_at"
    })

    # Subscriber IDs
    sub_id = find_column(subscribers, ["subscriber_id"], "subscriber ID")
    subscribers = subscribers.rename(columns={sub_id: "subscriber_id"})

    # Churn scores already contain both risk_band and churn_probability
    score_id = find_column(churn_scores, ["subscriber_id"], "score subscriber ID")
    churn_scores = churn_scores.rename(columns={score_id: "subscriber_id"})

    # Feature table
    feature_id = find_column(features, ["subscriber_id"], "feature subscriber ID")
    churned_col = find_column(features, ["churned"], "churn outcome")
    features = features.rename(columns={
        feature_id: "subscriber_id",
        churned_col: "churned"
    })

    # Normalise join keys
    for df in [extractions, tickets]:
        df["ticket_id"] = df["ticket_id"].apply(normalise_id)

    for df in [tickets, subscribers, churn_scores, features]:
        df["subscriber_id"] = df["subscriber_id"].apply(normalise_id)

    return extractions, tickets, subscribers, churn_scores, features


def build_queue_data():
    (
        extractions,
        tickets,
        subscribers,
        churn_scores,
        features
    ) = load_inputs()

    # Join accepted extractions to ticket metadata.
    queue_data = extractions.merge(
        tickets,
        on="ticket_id",
        how="inner",
        validate="one_to_one"
    )

    queue_data = queue_data.merge(
        subscribers,
        on="subscriber_id",
        how="left",
        validate="many_to_one"
    )

    queue_data = queue_data.merge(
        churn_scores,
        on="subscriber_id",
        how="left",
        validate="many_to_one"
    )

    if queue_data["risk_band"].isna().any():
        raise ValueError("Some tickets have no matching risk band.")

    if queue_data["churn_probability"].isna().any():
        raise ValueError("Some tickets have no churn probability.")

    # Stable chronological and urgency ordering.
    urgency_order = {
        "urgent": 0,
        "normal": 1,
        "low": 2
    }

    risk_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    queue_data["urgency_rank"] = (
        queue_data["urgency"].str.lower().map(urgency_order)
    )

    queue_data["risk_rank"] = queue_data["risk_band"].map(
        risk_order
    )

    if queue_data["urgency_rank"].isna().any():
        raise ValueError("Unexpected urgency value found.")

    if queue_data["risk_rank"].isna().any():
        raise ValueError("Unexpected risk band found.")

    # Queue 1: urgency only.
    urgency_only = queue_data.sort_values(
        ["urgency_rank", "created_at", "ticket_id"],
        kind="stable"
    ).head(25).copy()

    # Queue 2: urgency, then churn risk.
    risk_aware = queue_data.sort_values(
        ["urgency_rank", "risk_rank", "created_at", "ticket_id"],
        kind="stable"
    ).head(25).copy()

    # Save the risk-aware queue.
    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability"
    ]

    risk_aware[output_columns].to_csv(
        OUTPUTS / "priority_queue.csv",
        index=False
    )

    return urgency_only, risk_aware, features


def calculate_churn_rate(queue, features):
    distinct_subscribers = queue[
        ["subscriber_id"]
    ].drop_duplicates()

    joined = distinct_subscribers.merge(
        features,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    if joined["churned"].isna().any():
        raise ValueError(
            "Some queue subscribers have no churn label."
        )

    return len(joined), float(joined["churned"].mean())


def main():
    urgency_only, risk_aware, features = build_queue_data()

    base_churn_rate = float(features["churned"].mean())

    urgency_count, urgency_rate = calculate_churn_rate(
        urgency_only, features
    )

    risk_count, risk_rate = calculate_churn_rate(
        risk_aware, features
    )

    low_band_count = int(
        (urgency_only["risk_band"] == "Low").sum()
    )

    lift = (
        risk_rate / base_churn_rate
        if base_churn_rate > 0
        else None
    )

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": urgency_count,
        "urgency_only_churn_rate": round(urgency_rate, 4),
        "risk_aware_distinct_subscribers": risk_count,
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(lift, 2) if lift is not None else None,
        "urgency_only_low_band_tickets": low_band_count
    }

    with open(
        OUTPUTS / "queue_evaluation.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(evaluation, f, indent=4)

    print("Queue evaluation:")
    print(json.dumps(evaluation, indent=4))

    print("\nFirst five rows of risk-aware priority queue:")
    print(
        pd.read_csv(
            OUTPUTS / "priority_queue.csv"
        ).head().to_string(index=False)
    )

    print("\nE5 outputs written:")
    print(" - outputs/priority_queue.csv")
    print(" - outputs/queue_evaluation.json")


if __name__ == "__main__":
    main()