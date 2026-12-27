import csv
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
DB_PATH = DATA / "care.db"

OUTPUTS.mkdir(exist_ok=True)


def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def clean_value(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        return value if value else None
    return value


def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def load_table(conn, table, columns, rows):
    placeholders = ", ".join(["?"] * len(columns))
    column_names = ", ".join(columns)
    sql = f"INSERT INTO {table} ({column_names}) VALUES ({placeholders})"

    values = [
        tuple(clean_value(row.get(col)) for col in columns)
        for row in rows
    ]
    conn.executemany(sql, values)


def create_and_load_database():
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = connect()

    try:
        schema = (ROOT / "schema.sql").read_text(encoding="utf-8")
        conn.executescript(schema)

        load_table(
            conn, "plans",
            ["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"],
            read_csv(DATA / "plans.csv")
        )

        subscriber_rows = read_csv(DATA / "clean" / "subscribers.csv")

        # Use imputed values only where the original value is missing.
        subscriber_columns = [
            "subscriber_id", "name", "phone", "city", "plan_id",
            "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date",
            "cancellation_reason", "retention_offer_declined", "churned"
        ]

        for row in subscriber_rows:
            for col in [
                "tenure_months",
                "monthly_charges_inr",
                "support_calls_30d"
            ]:
                if not row.get(col):
                    row[col] = row.get(col + "_imputed")
            row["autopay"] = 1 if row["autopay"].strip().lower() == "yes" else 0

        load_table(conn, "subscribers", subscriber_columns, subscriber_rows)

        load_table(
            conn, "agents",
            ["agent_id", "agent_name", "city", "hours_before", "hours_after"],
            read_csv(DATA / "agents.csv")
        )

        load_table(
            conn, "tickets",
            [
                "ticket_id", "subscriber_id", "created_at", "category",
                "channel", "priority", "city", "agent_id",
                "resolution_hours", "text"
            ],
            read_csv(DATA / "clean" / "tickets.csv")
        )

        load_table(
            conn, "monthly_usage",
            ["subscriber_id", "month", "data_gb"],
            read_csv(DATA / "clean" / "monthly_usage.csv")
        )

        conn.commit()
        print("Database created and data loaded.")

    finally:
        conn.close()


def run_constraint_tests():
    conn = connect()
    results = []

    subscriber = conn.execute(
        "SELECT subscriber_id, name, phone, city, plan_id, contract, "
        "tenure_months, monthly_charges_inr, autopay, signup_date, "
        "cancellation_reason, retention_offer_declined, churned "
        "FROM subscribers LIMIT 1"
    ).fetchone()

    existing_phone = conn.execute(
        "SELECT phone FROM subscribers LIMIT 1"
    ).fetchone()[0]

    existing_agent = conn.execute(
        "SELECT agent_id FROM agents LIMIT 1"
    ).fetchone()[0]

    subscriber_columns = [
        "subscriber_id", "name", "phone", "city", "plan_id",
        "contract", "tenure_months", "monthly_charges_inr",
        "support_calls_30d", "autopay", "signup_date",
        "cancellation_reason", "retention_offer_declined", "churned"
    ]

    def test_subscriber(test_name, overrides):
        values = list(subscriber)
        values.insert(8, 0)  # support_calls_30d
        row = dict(zip(subscriber_columns, values))
        row.update(overrides)

        sql = (
            "INSERT INTO subscribers ("
            + ", ".join(subscriber_columns)
            + ") VALUES ("
            + ", ".join(["?"] * len(subscriber_columns))
            + ")"
        )

        try:
            conn.execute(sql, [row[col] for col in subscriber_columns])
            results.append((test_name, False, "No error raised"))
        except sqlite3.IntegrityError as e:
            results.append((test_name, True, str(e)))
        finally:
            conn.rollback()

    test_subscriber("fk_unknown_plan", {
        "subscriber_id": "TEST_FK_PLAN",
        "phone": "9990000001",
        "plan_id": "P99"
    })

    test_subscriber("pk_duplicate", {
        "subscriber_id": "S0001",
        "phone": "9990000002"
    })

    test_subscriber("unique_phone", {
        "subscriber_id": "TEST_UNIQUE_PHONE",
        "phone": existing_phone
    })

    test_subscriber("not_null_name", {
        "subscriber_id": "TEST_NULL_NAME",
        "phone": "9990000003",
        "name": None
    })

    ticket_sql = """
        INSERT INTO tickets (
            ticket_id, subscriber_id, created_at, category,
            channel, priority, city, agent_id, resolution_hours, text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    try:
        conn.execute(ticket_sql, (
            "TEST_TICKET", "S9999", "2026-01-01",
            "Billing", "Phone", "High", "Delhi",
            existing_agent, 2.0, "Constraint test"
        ))
        results.append(("fk_unknown_subscriber", False, "No error raised"))
    except sqlite3.IntegrityError as e:
        results.append(("fk_unknown_subscriber", True, str(e)))
    finally:
        conn.rollback()

    # Test defaults by omitting country and support_calls_30d.
    try:
        conn.execute("""
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, autopay,
                signup_date, cancellation_reason,
                retention_offer_declined, churned
            ) VALUES (
                'TEST_DEFAULTS', 'Test User', '9990000004', 'Delhi',
                'P01', 'Monthly', 12, 500, 0,
                '2026-01-01', NULL, 0, 0
            )
        """)

        defaults = conn.execute("""
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = 'TEST_DEFAULTS'
        """).fetchone()

        message = (
            f"country={defaults[0]};"
            f"support_calls_30d={defaults[1]}"
        )
        results.append(("defaults", False, message))

    except sqlite3.IntegrityError as e:
        results.append(("defaults", True, str(e)))
    finally:
        conn.rollback()

    with open(OUTPUTS / "constraint_tests.csv", "w",
              newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["test", "raised", "message"])
        writer.writerows(results)

    conn.close()
    print("Constraint tests completed.")


def write_db_counts():
    conn = connect()
    tables = [
        "plans", "subscribers", "agents", "tickets", "monthly_usage"
    ]

    with open(OUTPUTS / "db_counts.csv", "w",
              newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["table", "rows"])

        for table in tables:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            writer.writerow([table, count])

    conn.close()
    print("Database counts written.")


if __name__ == "__main__":
    create_and_load_database()
    run_constraint_tests()
    write_db_counts()
