"""Remove training questions that repeat each other, a test question or one of the agent's own.

Test questions are only compared here. What leaves this module is a test ID and a score.
"""

import hashlib
import json
import random
from pathlib import Path

from awc_router_finetune.dataset import (
    ROUTES,
    closest,
    label_problem,
    load,
    normalise,
    similarity,
)
from awc_router_finetune.ollama import embed

ROOT = Path(__file__).resolve().parents[2]
TEST_SET = ROOT / "data" / "test.jsonl"
THRESHOLD_FILE = ROOT / "data" / "training" / "threshold.json"
BASELINE = ROOT / "results" / "baseline"
EMBEDDING_MODEL = "nomic-embed-text"
PREFIX = "search_query: "
"""The model expects a task name first. Of the ones tried, this best separates new wordings of a
question from other questions."""


def embed_questions(questions: list[str]) -> list[list[float]]:
    return embed(EMBEDDING_MODEL, [PREFIX + question for question in questions])


def load_test_questions() -> dict[str, str]:
    return {row["id"]: row["question"] for row in load(TEST_SET)}


def hash_test_set() -> str:
    return hashlib.sha256(TEST_SET.read_bytes()).hexdigest()


def load_agent_questions() -> dict[str, str]:
    """The agent's 135 unique questions, saved by step 1, so this works without the agent."""
    unique: dict[str, str] = {}
    for name in ("routes", "agent"):
        for row in load(BASELINE / f"{name}.jsonl"):
            unique.setdefault(normalise(row["question"]), row["question"])
    return {f"agent-{n}": question for n, question in enumerate(unique.values(), 1)}


def load_thresholds() -> dict[str, float]:
    """`overlap` is for test and agent questions, `duplicate` for the new questions themselves."""
    saved = json.loads(THRESHOLD_FILE.read_text(encoding="utf-8"))
    return {name: saved[name] for name in ("overlap", "duplicate")}


def exact_copies(rows: list[dict], others: dict[str, str]) -> dict[str, str]:
    """Row ID to the ID of the other question with the same words."""
    texts = {normalise(question): id_ for id_, question in others.items()}
    return {
        row["id"]: texts[normalise(row["question"])]
        for row in rows
        if normalise(row["question"]) in texts
    }


def remove_unusable(
    rows: list[dict], thresholds: dict[str, float]
) -> tuple[list[dict], list[dict]]:
    """Split rows into the usable ones, with their closest scores, and the removed ones.

    Rows of different routes may be close to each other, because near misses are there on purpose.
    """
    test, agent = load_test_questions(), load_agent_questions()
    vectors = dict(
        zip([r["id"] for r in rows], embed_questions([r["question"] for r in rows]), strict=True)
    )
    test_vectors, agent_vectors = (
        dict(zip(group, embed_questions(list(group.values())), strict=True))
        for group in (test, agent)
    )
    in_test, in_agent = exact_copies(rows, test), exact_copies(rows, agent)

    kept: list[dict] = []
    removed: list[dict] = []
    texts: dict[str, str] = {}
    for row in rows:
        id_, vector = row["id"], vectors[row["id"]]
        text = normalise(row["question"])

        def remove(reason: str, match: str = "", score: float | None = None, row=row) -> None:
            entry = {"id": row["id"], "route": row["route"], "reason": reason, "match": match}
            # A question this close to a test question would give the test question away.
            shown = {} if reason.startswith("test") else {"question": row["question"]}
            removed.append(entry | {"score": score} | shown)

        if problem := row.get("problem") or label_problem(row):
            remove(problem)
            continue
        if id_ in in_test:
            remove("test: same words", in_test[id_])
            continue
        if id_ in in_agent:
            remove("agent: same words", in_agent[id_])
            continue
        if text in texts:
            remove("duplicate: same words", texts[text])
            continue
        test_id, test_score = closest(vector, test_vectors)
        if test_score >= thresholds["overlap"]:
            remove("test: too similar", test_id, test_score)
            continue
        agent_id, agent_score = closest(vector, agent_vectors)
        if agent_score >= thresholds["overlap"]:
            remove("agent: too similar", agent_id, agent_score)
            continue
        same_route = {r["id"]: vectors[r["id"]] for r in kept if r["route"] == row["route"]}
        if same_route:
            other, score = closest(vector, same_route)
            if score >= thresholds["duplicate"]:
                remove("duplicate: too similar", other, score)
                continue
        texts[text] = id_
        kept.append(row | {"closest_test": test_score, "closest_agent": agent_score})
    return kept, removed


def hold_back_spares(rows: list[dict], per_route: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Leave out good rows that a route doesn't need, so nobody has to review them."""
    rng = random.Random(seed)
    spare = set()
    for route in ROUTES:
        ids = [row["id"] for row in rows if row["route"] == route]
        spare |= set(rng.sample(ids, max(0, len(ids) - per_route)))
    held_back = [
        {"id": r["id"], "route": r["route"], "reason": "spare", "question": r["question"]}
        for r in rows
        if r["id"] in spare
    ]
    return [row for row in rows if row["id"] not in spare], held_back


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(share * len(ordered)))], 4)


def similarity_ranges(pairs: dict[str, list[tuple[str, str]]]) -> dict[str, dict[str, float]]:
    """How similar different kinds of question pairs are, to choose the threshold from."""
    texts = sorted({text for group in pairs.values() for pair in group for text in pair})
    vectors = dict(zip(texts, embed_questions(texts), strict=True))
    result = {}
    for kind, group in pairs.items():
        scores = [similarity(vectors[a], vectors[b]) for a, b in group]
        result[kind] = {"pairs": len(scores)} | {
            f"p{int(share * 100)}": percentile(scores, share)
            for share in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
        }
    return result
