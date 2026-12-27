
"""Part A, Task 2: fetch every ticket from a paginated, rate-limited service."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5


class ApiError(RuntimeError):
    """A request that must not be retried (400 or 401)."""

    def __init__(self, status):
        super().__init__(f"ticket service answered HTTP {status}")
        self.status = status


def auth_headers():
    return {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}


def new_stats():
    return {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0, "waits": []}


def fetch_page(api, page, per_page, headers, sleep, stats):
    """Return the rows of one page, retrying 429s and timeouts."""
    failures = 0
    while True:
        wait = 2 ** failures                       # 1, 2, 4, ... for consecutive failures on this page
        stats["api_calls"] += 1
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
        else:
            if response.ok:
                return response.json()
            if response.status_code != 429:
                raise ApiError(response.status_code)
            stats["rate_limited_429"] += 1
            retry_after = response.headers.get("Retry-After")   # exact key: the stand-in returns a plain dict
            if retry_after is not None:
                wait = int(retry_after)
        failures += 1
        if failures >= MAX_FAILURES:
            raise RuntimeError(f"page {page}: {failures} consecutive failures")
        stats["waits"].append(wait)
        sleep(wait)
def fetch_all(api, per_page=50, sleep=time.sleep):
    """Return (rows, stats): all tickets, first copy of each ticket_id kept."""
    stats, raw, page = new_stats(), [], 1
    while True:
        rows = fetch_page(api, page, per_page, auth_headers(), sleep, stats)
        if not rows:
            break
        stats["pages_with_data"] += 1
        raw.extend(rows)
        page += 1
    unique = {}
    for row in raw:
        unique.setdefault(row["ticket_id"], row)
    stats["raw_rows_fetched"] = len(raw)
    stats["unique_tickets"] = len(unique)
    stats["duplicates_removed"] = len(raw) - len(unique)
    stats["simulated_wait_seconds"] = sum(stats["waits"])
    return list(unique.values()), stats


def probe_auth_failure():
    """Call a fresh service without the header; report the status and whether we retried."""
    api = MockTicketAPI()
    try:
        fetch_page(api, 1, 50, {}, lambda s: None, new_stats())
    except ApiError as err:
        return err.status, api.calls > 1
    raise AssertionError("the service accepted a call without a token")


def main():
    os.makedirs("outputs", exist_ok=True)
    _, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    status, retried = probe_auth_failure()
    keys = ["raw_rows_fetched", "unique_tickets", "duplicates_removed", "api_calls", "pages_with_data",
            "rate_limited_429", "timeouts", "simulated_wait_seconds"]
    report = {k: stats[k] for k in keys}
    report.update(auth_failure_status=status, auth_failure_retried=retried)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
