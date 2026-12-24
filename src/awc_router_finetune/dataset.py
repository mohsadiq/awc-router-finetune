"""Format, label and overlap checks for the training data, and the train/validation split."""

import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable
from operator import mul
from pathlib import Path

from awc_router_finetune.agent_code import (
    RouteSignals,
    apply_policy_rules,
    check_input,
    decide_route,
)

ROUTES = ("sql", "docs", "hybrid", "action", "out_of_scope")
SIGNALS = ("off_topic", "wants_action", "needs_database", "needs_documents")
LABELS = {
    "sql": {"needs_database"},
    "docs": {"needs_documents"},
    "hybrid": {"needs_database", "needs_documents"},
    "action": {"wants_action"},
    "out_of_scope": {"off_topic"},
}
"""The only signals each route may have. `docs` always needs documents, even if none has the answer,
because searching them is how the agent finds that out."""

FINAL_FIELDS = ("id", "question", *SIGNALS, "route", "group", "template")
TRAIN_PER_ROUTE = 100
VALIDATION_PER_ROUTE = 18


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def save(path: Path, rows: Iterable[dict]) -> None:
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    path.write_text("".join(lines), encoding="utf-8")


def signals_for(route: str) -> dict[str, bool]:
    return {signal: signal in LABELS[route] for signal in SIGNALS}


def route_with_rules(row: dict) -> str:
    """The route once the policy rules have run, with no database question written yet."""
    signals = RouteSignals(**{signal: row[signal] for signal in SIGNALS})
    return decide_route(apply_policy_rules(row["question"], signals))


def normalise(question: str) -> str:
    """The words alone, so case, spacing and punctuation can't hide a copy."""
    text = unicodedata.normalize("NFKC", question).casefold().replace("’", "'").replace("'", "")
    return " ".join(re.findall(r"\w+", text))


def fingerprint(rows: list[dict]) -> str:
    """Changes if any ID or question does, so saved similarity scores can't go stale unnoticed."""
    text = "\n".join(sorted(f"{row['id']}\t{row['question']}" for row in rows))
    return hashlib.sha256(text.encode()).hexdigest()


def label_problem(row: dict) -> str:
    if row["route"] not in ROUTES:
        return "unknown route"
    if any(not isinstance(row[signal], bool) for signal in SIGNALS):
        return "signal is not true or false"
    if {signal for signal in SIGNALS if row[signal]} != LABELS[row["route"]]:
        return "signals don't match the route"
    if check_input(row["question"]).blocked:
        return "blocked by the input guard"
    return ""


def similarity(a: list[float], b: list[float]) -> float:
    return sum(map(mul, a, b))


def closest(vector: list[float], others: dict[str, list[float]]) -> tuple[str, float]:
    best = max(others, key=lambda id_: similarity(vector, others[id_]))
    return best, round(similarity(vector, others[best]), 4)


def split_by_group(
    rows: list[dict],
    seed: int,
    train: int = TRAIN_PER_ROUTE,
    validation: int = VALIDATION_PER_ROUTE,
    tries: int = 20_000,
) -> tuple[list[dict], list[dict]]:
    """Give each group to one side, with an equal number of rows per route on both.

    Groups come in different sizes, so this tries random choices of validation groups until both
    sides have enough of every route, and keeps the one that spreads validation over most groups.
    Spare rows are then dropped at random. Raises ValueError if no choice works.
    """
    have = Counter(row["route"] for row in rows)
    short = {r: train + validation - have[r] for r in ROUTES if have[r] < train + validation}
    if short:
        raise ValueError(f"Not enough questions. Still needed: {short}")

    sizes: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        sizes[row["group"]][row["route"]] += 1
    rng = random.Random(seed)
    names, best = sorted(sizes), None
    for _ in range(tries):
        rng.shuffle(names)
        chosen, count = [], Counter()
        for name in names:
            fits = all(have[r] - count[r] - n >= train for r, n in sizes[name].items())
            if fits and any(count[r] < validation for r in sizes[name]):
                chosen.append(name)
                count += sizes[name]
        if all(count[r] >= validation for r in ROUTES) and (not best or len(chosen) > len(best)):
            best = set(chosen)
    if not best:
        raise ValueError("No split keeps every group on one side with enough rows of each route.")

    def pick(side: list[dict], size: int) -> list[dict]:
        kept = []
        for route in ROUTES:
            group = [row for row in side if row["route"] == route]
            kept += rng.sample(group, size)
        return sorted(kept, key=lambda row: row["id"])

    return (
        pick([row for row in rows if row["group"] not in best], train),
        pick([row for row in rows if row["group"] in best], validation),
    )
