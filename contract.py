import json


# This is the ONE source of truth for the extraction contract.
CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence explaining the classification."
    },
    "customer_name": {
        "type": ["string", "null"]
    },
    "product": {
        "type": ["string", "null"]
    },
    "issue_type": {
        "type": "string",
        "allowed_values": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed_values": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": ["number", "null"]
    }
}


def clean_for_prompt(text):
    """Remove exclamation marks and collapse whitespace."""
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the extraction prompt using the shared contract."""
    contract_text = json.dumps(CONTRACT, indent=2)

    parts = [
        "Extract the customer ticket information.",
        "Write only valid JSON following this contract:",
        contract_text
    ]

    if feedback:
        parts.append(
            "Your previous response was invalid: " + feedback
        )

    parts.append("MESSAGE: " + clean_for_prompt(text))

    return "\n".join(parts)


def parse(raw):
    """Parse strict JSON. Do not repair malformed responses."""
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("Response is not valid JSON.") from exc

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object.")

    return result


def check(result):
    """Return a list of validation problems."""
    problems = []

    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        value = result[key]
        allowed_types = rule["type"]

        if not isinstance(allowed_types, list):
            allowed_types = [allowed_types]

        valid_type = False

        for expected_type in allowed_types:
            if expected_type == "string" and isinstance(value, str):
                valid_type = True

            elif expected_type == "boolean" and type(value) is bool:
                valid_type = True

            elif expected_type == "number" and (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                valid_type = True

            elif expected_type == "null" and value is None:
                valid_type = True

        if not valid_type:
            problems.append(f"wrong type for {key}")
            continue

        if "allowed_values" in rule:
            if value not in rule["allowed_values"]:
                problems.append(
                    f"invalid value for {key}: {value}"
                )

    return problems