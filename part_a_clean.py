
def normalise_text(df):
    """Rules 1 to 3: trim, mark placeholders as missing, standardise the text columns."""
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
        if col != "cancellation_reason":                    # an empty reason is legitimate
            df[col] = df[col].mask(df[col].isin(MISSING))
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def drop_duplicates(df, log):
    """Rule 4: exact duplicates first, then keep the latest row of each subscriber."""
    exact = df.drop_duplicates().copy()
    exact["_pos"] = range(len(exact))
    latest = (exact.sort_values(["last_updated", "_pos"]).drop_duplicates("subscriber_id", keep="last")
              .sort_values("_pos").drop(columns="_pos"))
    log["exact_duplicates_dropped"] = len(df) - len(exact)
    log["stale_key_duplicates_dropped"] = len(exact) - len(latest)
    return latest


def reject_plans(df, known_plans):
    """Rule 5: a subscriber without a known plan cannot be joined or priced."""
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(known_plans)
    rejected = [("subscriber", sid, "missing_plan_id") for sid in df.loc[missing, "subscriber_id"]]
    rejected += [("subscriber", sid, "unknown_plan_id") for sid in df.loc[unknown, "subscriber_id"]]
    return df[~missing & ~unknown].copy(), rejected


def fix_numbers(df, log):
    """Rules 6 and 7: impossible values become missing, then missing values are imputed and flagged."""
    df = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
                "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df["tenure_months"] = df["tenure_months"].where(df["tenure_months"].between(1, 72))
    df["monthly_charges_inr"] = df["monthly_charges_inr"].where(df["monthly_charges_inr"] > 0)
    fill = {"tenure_months": df["tenure_months"].median(),
            "monthly_charges_inr": df.groupby("plan_id")["monthly_charges_inr"].transform("median"),
            "support_calls_30d": df["support_calls_30d"].median()}
    for col, value in fill.items():
        df[col + "_imputed"] = df[col].isna()
        df[col] = df[col].fillna(value)
        log["imputed_" + col] = int(df[col + "_imputed"].sum())
    return df
COLUMNS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
           "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
           "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
           "signup_date_invalid"]


def add_flags(df, log):
    """Rules 8 and 9: dates, and totals that do not equal tenure x charges."""
    df = df.copy()
    dates = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = dates.isna()
    df["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")
    trusted = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = trusted & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    log["billing_mismatch_flagged"] = int(df["billing_mismatch"].sum())
    log["signup_date_invalid_flagged"] = int(df["signup_date_invalid"].sum())
    return df


def clean_subscribers(raw, known_plans):
    """All ten rules. Returns (clean table, rejected rows, log)."""
    log = {}
    df = drop_duplicates(normalise_text(raw), log)
    df, rejected = reject_plans(df, known_plans)
    log["rejected_subscribers"] = len(rejected)
    df = add_flags(fix_numbers(df, log), log)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)
    df = df.sort_values("subscriber_id").reset_index(drop=True)[COLUMNS]
    return df, rejected, log


def clean_tickets(tickets, valid_ids):
    df = pd.DataFrame(tickets).sort_values("ticket_id").reset_index(drop=True)
    orphan = ~df["subscriber_id"].isin(valid_ids)
    rejected = [("ticket", tid, "orphan_subscriber") for tid in df.loc[orphan, "ticket_id"]]
    df = df[~orphan].copy()
    df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return df, rejected


def clean_usage(usage, valid_ids):
    orphan = ~usage["subscriber_id"].isin(valid_ids)
    gone = usage[orphan]
    rejected = [("monthly_usage", f"{s}|{m}", "orphan_subscriber") for s, m in zip(gone["subscriber_id"], gone["month"])]
    return usage[~orphan].copy(), rejected
