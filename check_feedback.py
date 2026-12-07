"""Check the feedback that a project's online evaluators wrote. The script reads, and changes nothing.

Run it in this folder, with the name of a tracing project:

    python check_feedback.py workshops-staging
    python check_feedback.py "<your project>" --days 14

For each feedback key it prints how many rows there are, which evaluators wrote them, and what to look at.
The notebook explains each line and how to fix it.
"""
import argparse
import pathlib
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from langsmith import Client

load_dotenv(pathlib.Path(__file__).parent / ".env")

REMOVED = "an evaluator that was removed"
MOST_ROWS = 5000   # The newest rows are enough to see how each key is written.


def feedback_rows(client: Client, project_id: str, since: datetime) -> list[dict]:
    rows, offset = {}, 0
    while offset < MOST_ROWS:
        page = client.request_with_retries("GET", "/api/v1/feedback", params={"session": [project_id], "limit": 100, "offset": offset}).json()
        for row in page:
            if datetime.fromisoformat(row["created_at"]).replace(tzinfo=timezone.utc) >= since:
                rows[row["id"]] = row
        if len(page) < 100 or datetime.fromisoformat(page[-1]["created_at"]).replace(tzinfo=timezone.utc) < since:
            break
        offset += 100
    return list(rows.values())


def evaluator_names(client: Client, project_id: str) -> dict[str, str]:
    """The name of each online evaluator on the project, by the ID that its feedback carries."""
    page = client.request_with_retries("GET", "/api/v2/runs/rules", params={"project_id": project_id, "page_size": 100}).json()
    return {rule["id"]: rule["display_name"] for rule in page["items"]}


def writer(row: dict, names: dict[str, str]) -> str:
    source = row.get("feedback_source") or {}
    rule_id = (source.get("metadata") or {}).get("rule_id")
    if rule_id:
        return names.get(rule_id, REMOVED)
    return {"api": "the API", "app": "a person"}.get(source.get("type"), source.get("type") or "unknown")


def findings(rows: list[dict], names: dict[str, str]) -> list[str]:
    """What to look at for one key. An empty list means the key is in good shape."""
    found = []
    by_writer = defaultdict(list)
    for row in rows:
        by_writer[writer(row, names)].append(row)
    # An evaluator that was removed and made again counts once, under the name it has now.
    evaluators = [name for name in by_writer if name not in ("the API", "a person", REMOVED)]
    if len(evaluators) > 1:
        found.append(f"{len(evaluators)} evaluators write this key: {', '.join(sorted(evaluators))}. Give each evaluator its own key.")
        ranges = {name: max((r["score"] for r in by_writer[name] if r["score"] is not None), default=None) for name in evaluators}
        if any(top is not None and top <= 1 for top in ranges.values()) and any(top is not None and top > 1 for top in ranges.values()):
            found.append("The evaluators use different scales under this key, so its average has no meaning.")
    errors = sum(bool((row.get("extra") or {}).get("error")) for row in rows)
    if errors:
        found.append(f"Evaluator errors: {errors} of {len(rows)} rows. Open one and read its comment.")
    empty = sum(row["score"] is None and row["value"] is None and not (row.get("extra") or {}).get("error") for row in rows)
    if empty:
        found.append(f"No score and no value: {empty} of {len(rows)} rows. Return nothing for a run that the evaluator can't score.")
    inside = sum(row["run_id"] != row["trace_id"] for row in rows)
    if inside:
        found.append(f"On runs inside a trace: {inside} of {len(rows)} rows. Add a filter if the evaluator should score whole traces.")
    scored = [row for row in rows if row["score"] is not None]
    texts = [row["value"] for row in rows if isinstance(row["value"], str)]
    if texts and not scored and sum(map(len, texts)) / len(texts) > 60:
        found.append("The values are sentences. If they explain a score, name the field `comment` so that they show as its reasoning.")
    if scored and not any(row.get("comment") for row in scored):
        found.append("No score has a comment, so nobody can see why a run failed.")
    return found


def report(client: Client, project_name: str, days: int = 7, since: datetime | None = None) -> None:
    """Print the check for the last `days` days, or for the feedback written after `since`."""
    project = client.read_project(project_name=project_name)
    rows = feedback_rows(client, str(project.id), since or datetime.now(timezone.utc) - timedelta(days=days))
    names = evaluator_names(client, str(project.id))
    by_key = defaultdict(list)
    for row in rows:
        by_key[row["key"]].append(row)
    period = f"since {since:%H:%M} UTC" if since else f"in the last {days} days"
    print(f"{project_name}: {len(rows)} feedback rows {period}, under {len(by_key)} keys.\n")
    to_fix = 0
    for key in sorted(by_key):
        key_rows = by_key[key]
        scores = [row["score"] for row in key_rows if row["score"] is not None]
        labels = sorted({row["value"] for row in key_rows if isinstance(row["value"], str) and " " not in row["value"]})
        shape = f"scores {min(scores):g} to {max(scores):g}" if scores else f"labels {', '.join(labels[:6])}" if labels else "text"
        found = findings(key_rows, names)
        to_fix += bool(found)
        print(f"{'ok ' if not found else 'FIX'}  {key}: {len(key_rows)} rows, {shape}")
        for line in found:
            print(f"       {line}")
    print(f"\n{to_fix} of {len(by_key)} keys have something to fix." if to_fix else "\nEvery key is in good shape.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project")
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    report(Client(), args.project, args.days)


if __name__ == "__main__":
    main()
