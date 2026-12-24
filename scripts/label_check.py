"""Before step 7: have someone else label 30 test questions, and measure how often they agree.

    uv run python scripts/label_check.py sheet
    # Fill in the `route` column of results/label_check/sheet.csv without seeing the answers, then:
    uv run python scripts/label_check.py compare --labeller "who did it"

The sheet numbers its questions, because test IDs contain the route. Nothing here prints a test
question: `compare` shows only counts and test IDs, and it never changes data/test.jsonl.
"""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from awc_router_finetune.checks import hash_test_set
from awc_router_finetune.dataset import ROUTES, load

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "label_check"
SHEET = FOLDER / "sheet.csv"
RESULT = FOLDER / "agreement.json"
COLUMNS = ("number", "question", "route", "note")
SEED = 20261224
SIZE = 30


def sample() -> list[dict]:
    """The same questions in the same order every time, so the sheet needs no answer key."""
    return random.Random(SEED).sample(load(ROOT / "data" / "test.jsonl"), SIZE)


def kappa(pairs: list[tuple[str, str]]) -> float:
    """Cohen's kappa: agreement beyond what two people guessing at these rates would reach."""
    total = len(pairs)
    agreed = sum(a == b for a, b in pairs) / total
    first, second = (Counter(side) for side in zip(*pairs, strict=True))
    chance = sum(first[route] * second[route] for route in ROUTES) / total**2
    return 1.0 if chance == 1 else (agreed - chance) / (1 - chance)


def run_sheet() -> None:
    if SHEET.exists():
        raise SystemExit(f"{SHEET} already exists. Move it away to start again.")
    FOLDER.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        for number, row in enumerate(sample(), 1):
            writer.writerow(
                {"number": number, "question": row["question"], "route": "", "note": ""}
            )
    print(f"Wrote {SIZE} questions to {SHEET}")


def run_compare(labeller: str) -> None:
    rows = sample()
    with SHEET.open(encoding="utf-8-sig", newline="") as file:
        labels = list(csv.DictReader(file))
    if [entry["question"] for entry in labels] != [row["question"] for row in rows]:
        raise SystemExit("The questions in the sheet were changed, moved or removed.")
    routes = [entry["route"].strip().lower() for entry in labels]
    if bad := [n for n, route in enumerate(routes, 1) if route not in ROUTES]:
        raise SystemExit(f"These numbers need one of {', '.join(ROUTES)}: {bad}")

    pairs = [(row["route"], route) for row, route in zip(rows, routes, strict=True)]
    result = {
        "labeller": labeller,
        "questions": len(pairs),
        "agreed": sum(a == b for a, b in pairs),
        "kappa": round(kappa(pairs), 3),
        "disagreements": [
            {"number": n, "id": row["id"], "test_set": row["route"], "labeller": route}
            for n, (row, route) in enumerate(zip(rows, routes, strict=True), 1)
            if row["route"] != route
        ],
        "test_set_sha256": hash_test_set(),
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parts = parser.add_subparsers(dest="part", required=True)
    parts.add_parser("sheet")
    parts.add_parser("compare").add_argument("--labeller", required=True)
    args = parser.parse_args()
    if args.part == "sheet":
        run_sheet()
    else:
        run_compare(args.labeller)


if __name__ == "__main__":
    main()
