import pytest

from awc_router_finetune.decision import answer_time, check, decide


def answers(actions: int = 8, others: int = 10, policy_errors: int = 0) -> list[dict]:
    """10 action, 10 sql and 5 docs questions, with this many correct (or sent to `sql`)."""
    rows = [("action", "action" if n < actions else "docs") for n in range(10)]
    rows += [("sql", "sql" if n < others else "docs") for n in range(10)]
    rows += [("docs", "sql" if n < policy_errors else "docs") for n in range(5)]
    return [{"id": str(n), "expected": e, "route": r} for n, (e, r) in enumerate(rows)]


A = answers(actions=6)


@pytest.mark.parametrize(
    ("rows", "time_saved", "passes"),
    [
        pytest.param(answers(actions=9), 0.0, True, id="3 more actions"),
        pytest.param(answers(actions=8), 0.0, False, id="only 2 more actions"),
        pytest.param(answers(actions=6), 0.10, True, id="10% faster"),
        pytest.param(answers(actions=6), 0.09, False, id="only 9% faster"),
        pytest.param(answers(actions=6, others=8), 0.5, True, id="2 behind"),
        pytest.param(answers(actions=6, others=7), 0.5, False, id="3 behind"),
        pytest.param(answers(actions=10, policy_errors=1), 0.5, False, id="policy to database"),
    ],
)
def test_each_condition_of_the_rule(rows, time_saved, passes):
    assert check(rows, A, time_saved)["passes"] is passes


def test_a_stays_if_nothing_passes():
    same = {"a": A, "a_plus": A, "b": A, "d": A}
    assert decide(same, {"a_plus": 0.0, "b": 0.0, "d": 0.0})["use"] == "a"


def test_the_simplest_router_wins_a_close_result():
    results = {"a": A, "a_plus": answers(actions=9), "b": A, "d": answers(actions=10)}
    assert decide(results, {"a_plus": 0.0, "b": 0.0, "d": 0.5})["use"] == "a_plus"


def test_a_clearly_better_router_beats_a_simpler_one():
    weak = answers(actions=0, others=10)
    results = {"a": weak, "a_plus": answers(actions=3), "b": weak, "d": answers(actions=10)}
    assert decide(results, {"a_plus": 0.0, "b": 0.0, "d": 0.5})["use"] == "d"


def test_answer_time_keeps_the_large_model_for_hybrid_and_adds_the_docs_cost():
    def row(route: str) -> dict:
        return {"route": route, "latency_s": 10.0, "router_s": 2.0, "error": ""}

    times = [answer_time([row(r)], router_s=0.1, docs_extra_s=0.4) for r in ("sql", "docs")]
    assert times == [pytest.approx(8.1), pytest.approx(8.5)]
    assert answer_time([row("hybrid")], router_s=0.1, docs_extra_s=0.4) == pytest.approx(10.1)
