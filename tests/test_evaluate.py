import json
from pathlib import Path

import pytest

from awc_router_finetune import evaluate, routers
from awc_router_finetune.agent_code import RouteSignals
from awc_router_finetune.checks import hash_test_set
from awc_router_finetune.dataset import SIGNALS, fingerprint, load, signals_for
from awc_router_finetune.quote_rule import apply_quote_rule

ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results" / "validation"
NOTHING = dict.fromkeys(SIGNALS, False)


def answers(*correct: bool) -> list[dict]:
    return [
        {"id": str(n), "expected": "sql", "route": "sql" if c else "docs"}
        for n, c in enumerate(correct)
    ]


class FakeRouter:
    models = ()

    def __init__(self, replies: dict):
        self.replies = replies

    def signals(self, question: str) -> RouteSignals:
        reply = self.replies.get(question, NOTHING)
        if isinstance(reply, Exception):
            raise reply
        return RouteSignals(**reply)


def test_predict_saves_the_route_with_and_without_the_policy_rules():
    question = "What is the maximum rider weight?"
    router = FakeRouter({question: signals_for("sql")})
    [result] = evaluate.predict(router, [{"id": "1", "question": question, "route": "docs"}])
    assert (result["route"], result["route_without_rules"]) == ("docs", "sql")


def test_a_failed_question_goes_to_docs_like_in_the_agent():
    router = FakeRouter({"boom": ValueError("bad JSON")})
    [result] = evaluate.predict(router, [{"id": "1", "question": "boom", "route": "sql"}])
    assert (result["route"], result["error"]) == ("docs", "ValueError: bad JSON")


def test_paired_test_only_counts_questions_the_routers_disagree_on():
    ours = answers(True, True, False, False, False, False, False, False)
    theirs = answers(True, False, True, True, True, True, True, False)
    # 1 win and 5 losses: 2 * (1 + 6) / 2**6
    assert evaluate.paired_test(ours, theirs) == (1, 5, pytest.approx(0.21875))
    assert evaluate.paired_test(ours, ours) == (0, 0, 1.0)


def test_paired_test_refuses_different_questions():
    with pytest.raises(ValueError, match="different questions"):
        evaluate.paired_test(answers(True), answers(True, False))


def test_confidence_interval_stays_below_100_percent_for_a_perfect_score():
    low, high = evaluate.confidence_interval(95, 100)
    assert (low, high) == (pytest.approx(0.888, abs=0.001), pytest.approx(0.978, abs=0.001))
    low, high = evaluate.confidence_interval(90, 90)
    assert low == pytest.approx(0.959, abs=0.001)
    assert high == pytest.approx(1.0)


def test_embedding_router_learns_each_signal(monkeypatch):
    """Fake embeddings with one direction per route, so the right answer is known."""
    routes = ("sql", "docs", "hybrid", "action", "out_of_scope")

    def embed(model, texts):
        return [[float(text.split()[1] == route) for route in routes] for text in texts]

    monkeypatch.setattr(routers, "embed", embed)
    train = [
        {"question": f"{route} {n}", "route": route, "group": f"{route}-{n}", **signals_for(route)}
        for route in routes
        for n in range(10)
    ]
    router = routers.EmbeddingRouter(train)
    assert router.settings["accuracy"] == 1.0
    for route in routes:
        signals = router.signals(f"{route} new").model_dump(include=set(SIGNALS))
        assert signals == signals_for(route)


def test_saved_a_plus_results_use_the_current_quote_rule():
    prompt, with_rule = (load(RESULTS / f"{key}.jsonl") for key in ("a", "a_plus"))
    for before, after in zip(prompt, with_rule, strict=True):
        ruled = apply_quote_rule(
            before["question"], RouteSignals(**before["signals_without_rules"])
        )
        assert ruled.model_dump() == after["signals_without_rules"], after["id"]


def test_saved_results_are_for_the_current_validation_set():
    rows = load(ROOT / "data" / "validation.jsonl")
    meta = json.loads((RESULTS / "meta.json").read_text(encoding="utf-8"))
    for key, details in meta["routers"].items():
        assert details["questions_fingerprint"] == fingerprint(rows), key
        saved = {r["id"]: r["expected"] for r in load(RESULTS / f"{key}.jsonl")}
        assert saved == {r["id"]: r["route"] for r in rows}, key


def test_final_results_cover_the_current_test_set():
    """Compares IDs and routes only, so a failure can't print a test question."""
    folder = ROOT / "results" / "test"
    labels = {row["id"]: row["route"] for row in load(ROOT / "data" / "test.jsonl")}
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["test_set_sha256"] == hash_test_set()
    assert len({details["commit"] for details in meta["routers"].values()}) == 1
    for key in meta["routers"]:
        saved = {r["id"]: r["expected"] for r in load(folder / "test" / f"{key}.jsonl")}
        assert saved == labels, key
