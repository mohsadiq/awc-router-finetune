"""Step 4: create the training data. Run the parts in this order:

    uv run python scripts/training_data.py generate
    uv run python scripts/training_data.py calibrate
    uv run python scripts/training_data.py check
    # Review every row of data/training/review.csv, then:
    uv run python scripts/training_data.py apply-review

An AI assistant did the review in this repo, not a person. To review, put one letter in the
`decision` column of every row:

    k  keep it as it is
    f  fixed: correct the `route` or `question` in place (the signals follow the route)
    r  remove it

`suggestion` holds doubts from an AI assistant, not decisions. `route_after_rules` shows where the
agent's policy rules would change the route. That is a limit of the rules, so the label can still be
right.

All parts need Ollama. The test set is only opened to compare it with the new questions, and only
its IDs and similarity scores are ever printed or saved.
"""

import argparse
import json
import random
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path

from awc_router_finetune import checks, generate
from awc_router_finetune.agent_code import AGENT_COMMIT
from awc_router_finetune.briefs import build_briefs
from awc_router_finetune.dataset import (
    FINAL_FIELDS,
    ROUTES,
    fingerprint,
    label_problem,
    load,
    route_with_rules,
    save,
    split_by_group,
)
from awc_router_finetune.ollama import model_details, request
from awc_router_finetune.review import apply_decisions, has_decisions, read_review, write_review

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FOLDER = DATA / "training"
REVIEW = FOLDER / "review.csv"
META = FOLDER / "meta.json"
SEED = 20261224
REVIEW_PER_ROUTE = 135
"""118 per route are needed. The rest covers the ones the review removes, without wasted reading."""


def update_meta(part: str, values: dict) -> None:
    meta = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}
    meta[part] = values
    META.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_generate() -> None:
    briefs = build_briefs(SEED)
    rows = []
    for number, brief in enumerate(briefs, 1):
        rows.append(generate.write_question(brief, SEED))
        if number % 50 == 0:
            print(f"{number}/{len(briefs)}", flush=True)
    save(FOLDER / "generated.jsonl", rows)
    update_meta(
        "generate",
        {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "seed": SEED,
            "model": model_details(generate.MODEL),
            "ollama": request("/api/version")["version"],
            "options": generate.OPTIONS | {"think": False},
            "system_prompt": generate.SYSTEM,
            "agent_commit": AGENT_COMMIT,
            "questions": len(rows),
        },
    )


def run_calibrate() -> None:
    """Measure how similar two wordings of one question are, and two different questions.

    It uses only generated questions, so the threshold is chosen without the test set.
    """
    rows = [r for r in load(FOLDER / "generated.jsonl") if not r["problem"]]
    briefs = {b.id: b for b in build_briefs(SEED)}
    rng = random.Random(SEED)
    pairs: dict[str, list[tuple[str, str]]] = {"same question, new wording": []}
    rewordings = []
    for route in ROUTES:
        for row in rng.sample([r for r in rows if r["route"] == route], 30):
            brief = briefs[row["id"]]
            tones = ("plain", "friendly", "texting", "formal")
            tone = rng.choice([t for t in tones if t != brief.tone])
            new = generate.write_question(replace(brief, tone=tone, typo=False), SEED + 1)
            if not new["problem"]:
                rewordings.append({k: new[k] for k in ("id", "question", "tone")})
                pairs["same question, new wording"].append((row["question"], new["question"]))
    save(FOLDER / "rewordings.jsonl", rewordings)

    usable = [(a, b) for a, b in combinations(rows, 2) if a["question"] != b["question"]]
    kinds = {
        "same template, other details": [p for p in usable if p[0]["template"] == p[1]["template"]],
        "near miss, other route": [
            p for p in usable if p[0]["group"] == p[1]["group"] and p[0]["route"] != p[1]["route"]
        ],
        "same route, other group": [
            p for p in usable if p[0]["group"] != p[1]["group"] and p[0]["route"] == p[1]["route"]
        ],
    }
    for kind, group in kinds.items():
        chosen = rng.sample(group, min(len(group), 2000))
        pairs[kind] = [(a["question"], b["question"]) for a, b in chosen]
    ranges = checks.similarity_ranges(pairs)
    print(json.dumps(ranges, indent=2))
    update_meta(
        "calibrate",
        {
            "embedding_model": model_details(checks.EMBEDDING_MODEL),
            "prefix": checks.PREFIX,
            "similarity": ranges,
        },
    )


def saved_suggestions(rows: list[dict]) -> dict[str, str]:
    """Doubts an AI assistant noted while reading the candidates. They never change a label.

    A note only counts while the question is still the one it was written about.
    """
    path = FOLDER / "suggestions.jsonl"
    questions = {row["id"]: row["question"] for row in rows}
    notes = load(path) if path.exists() else []
    return {n["id"]: n["suggestion"] for n in notes if questions.get(n["id"]) == n["question"]}


def run_check() -> None:
    if has_decisions(REVIEW):
        raise SystemExit(f"{REVIEW} already has decisions in it. Move it away to start again.")
    thresholds = checks.load_thresholds()
    rows = load(FOLDER / "generated.jsonl")
    kept, removed = checks.remove_unusable(rows, thresholds)
    kept, spare = checks.hold_back_spares(kept, REVIEW_PER_ROUTE, SEED)
    removed += spare
    save(FOLDER / "candidates.jsonl", kept)
    save(FOLDER / "removed.jsonl", removed)

    suggestions = saved_suggestions(kept)
    write_review(REVIEW, kept, suggestions)
    changed = [row for row in kept if route_with_rules(row) != row["route"]]
    summary = {
        "thresholds": thresholds,
        "test_set_sha256": checks.hash_test_set(),
        "candidates_fingerprint": fingerprint(kept),
        "generated": len(rows),
        "removed": dict(Counter(row["reason"] for row in removed)),
        "candidates": len(kept),
        "candidates_per_route": dict(Counter(row["route"] for row in kept)),
        "suggestions": len(suggestions),
        "changed_by_policy_rules": [row["id"] for row in changed],
    }
    update_meta("check", summary)
    print(json.dumps(summary | {"changed_by_policy_rules": len(changed)}, indent=2))


def run_apply_review() -> None:
    try:
        rows, summary = apply_decisions(load(FOLDER / "candidates.jsonl"), read_review(REVIEW))
    except ValueError as error:
        raise SystemExit(f"The review isn't ready:\n{error}") from None

    # Fixed rows have new words or labels, so everything is checked again.
    rows, dropped = checks.remove_unusable(rows, checks.load_thresholds())
    summary["removed_by_checks_after_review"] = [
        {k: row[k] for k in ("id", "reason", "match", "score")} for row in dropped
    ]
    summary["usable_per_route"] = dict(Counter(row["route"] for row in rows))
    try:
        train, validation = split_by_group(rows, SEED)
    except ValueError as error:
        raise SystemExit(f"The review is complete, but there is no split yet. {error}") from None
    assert not any(label_problem(row) for row in (*train, *validation))

    save(DATA / "train.jsonl", [{k: row[k] for k in FINAL_FIELDS} for row in train])
    save(DATA / "validation.jsonl", [{k: row[k] for k in FINAL_FIELDS} for row in validation])
    summary |= {
        "reviewer": "AI assistant, not a person",
        "seed": SEED,
        "train": len(train),
        "validation": len(validation),
        "spare": len(rows) - len(train) - len(validation),
        "test_set_sha256": checks.hash_test_set(),
        "fingerprint": fingerprint([*train, *validation]),
        "closest_test_score": max(row["closest_test"] for row in (*train, *validation)),
        "closest_agent_score": max(row["closest_agent"] for row in (*train, *validation)),
    }
    update_meta("review", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "changes"}, indent=2))


PARTS = {
    "generate": run_generate,
    "calibrate": run_calibrate,
    "check": run_check,
    "apply-review": run_apply_review,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=PARTS)
    FOLDER.mkdir(parents=True, exist_ok=True)
    PARTS[parser.parse_args().part]()


if __name__ == "__main__":
    main()
