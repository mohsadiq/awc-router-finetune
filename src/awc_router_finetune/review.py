"""The spreadsheet a person checks every label in, and what happens to their decisions."""

import csv
import io
from collections import Counter
from pathlib import Path

from awc_router_finetune.dataset import ROUTES, SIGNALS, route_with_rules, signals_for

COLUMNS = (
    "decision",
    "route",
    "question",
    "signals",
    "suggestion",
    "route_after_rules",
    "note",
    "group",
    "id",
)
DECISIONS = {
    "k": "kept",
    "keep": "kept",
    "kept": "kept",
    "f": "fixed",
    "fix": "fixed",
    "fixed": "fixed",
    "r": "removed",
    "remove": "removed",
    "removed": "removed",
}


def signal_text(row: dict) -> str:
    return " + ".join(signal for signal in SIGNALS if row[signal])


def write_review(path: Path, rows: list[dict], suggestions: dict[str, str]) -> None:
    """One line per question, with the same routes and groups together so odd ones stand out."""
    ordered = sorted(rows, key=lambda r: (ROUTES.index(r["route"]), r["group"], r["id"]))
    # The BOM makes Excel read the file as UTF-8.
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        for row in ordered:
            after = route_with_rules(row)
            writer.writerow(
                {
                    "decision": "",
                    "route": row["route"],
                    "question": row["question"],
                    "signals": signal_text(row),
                    "suggestion": suggestions.get(row["id"], ""),
                    "route_after_rules": after if after != row["route"] else "",
                    "note": "",
                    "group": row["group"],
                    "id": row["id"],
                }
            )


def read_review(path: Path) -> list[dict]:
    """Excel and Numbers may save with semicolons or tabs instead of commas."""
    text = path.read_text(encoding="utf-8-sig")
    header = text.partition("\n")[0]
    delimiter = max(",;\t", key=header.count)
    return list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter))


def has_decisions(path: Path) -> bool:
    return path.exists() and any((r["decision"] or "").strip() for r in read_review(path))


def apply_decisions(candidates: list[dict], review: list[dict]) -> tuple[list[dict], dict]:
    """The rows to use, and what the review changed. Raises ValueError listing every problem.

    Nothing is assumed about a row without a decision, so an unfinished review can't pass.
    """
    original = {row["id"]: row for row in candidates}
    counts = Counter(entry["id"] for entry in review)
    problems = [f"{id_}: appears {n} times" for id_, n in counts.items() if n > 1]
    problems += [f"{id_}: not one of the candidates" for id_ in counts if id_ not in original]
    problems += [f"{id_}: missing from the review" for id_ in original if id_ not in counts]

    rows, changes = [], []
    undecided = 0
    for entry in review:
        if not (row := original.get(entry["id"])):
            continue
        written = (entry["decision"] or "").strip().lower()
        decision = DECISIONS.get(written)
        if not written:
            undecided += 1
            continue
        if not decision:
            problems.append(f"{row['id']}: decision '{written}' should be k, f or r")
            continue
        question = " ".join(entry["question"].split())
        route = entry["route"].strip().lower()
        changed = [
            name for name, new in (("question", question), ("route", route)) if new != row[name]
        ]
        if route not in ROUTES or not question:
            problems.append(f"{row['id']}: needs a question and one of {', '.join(ROUTES)}")
        elif decision == "kept" and changed:
            problems.append(f"{row['id']}: marked k, but its {' and '.join(changed)} changed")
        elif decision == "fixed" and not changed:
            problems.append(f"{row['id']}: marked f, but its question and route are the same")
        elif decision == "kept":
            rows.append(row)
        else:
            change = {"id": row["id"], "decision": decision, "note": (entry["note"] or "").strip()}
            if decision == "fixed":
                rows.append(row | {"question": question, "route": route, **signals_for(route)})
                change |= {name: {"from": row[name], "to": rows[-1][name]} for name in changed}
            changes.append(change)
    if undecided:
        problems.insert(0, f"{undecided} of {len(review)} rows have no decision yet")
    if problems:
        raise ValueError("\n".join(problems))
    tally = Counter(change["decision"] for change in changes)
    summary = {
        "reviewed": len(review),
        "kept": len(review) - len(changes),
        "fixed": tally["fixed"],
        "fixed_route": sum("route" in change for change in changes),
        "fixed_question": sum("question" in change for change in changes),
        "removed": tally["removed"],
        "changes": changes,
    }
    return rows, summary
