"""Step 7: the decision rule, written and committed before any router saw a test question."""

from collections.abc import Collection
from statistics import median

from awc_router_finetune.baseline import policy_to_database, reached_router, route_accuracy
from awc_router_finetune.evaluate import paired_test

SIMPLEST_FIRST = ("a_plus", "b", "d")
"""The routers that could replace A. C is only there to show what the training adds."""

MAX_BEHIND = 2
MIN_EXTRA_ACTIONS = 3
MIN_TIME_SAVED = 0.10
TOO_CLOSE = 0.05
"""Two routers are too close to separate if the paired test gives a p-value of at least this."""


def answer_time(
    agent: list[dict],
    router_s: float,
    docs_extra_s: float,
    needs_large_model: Collection[str] = ("hybrid",),
) -> float:
    """The agent's median answer time in step 1, if a small router taking `router_s` replaced A.

    `docs` questions are then searched with the original question, which takes `docs_extra_s`
    longer. `hybrid` questions still need the large model to split them. That is assumed to take as
    long as router A does now, on top of the small router.
    """

    def seconds(row: dict) -> float:
        kept = row["router_s"] if row["route"] in needs_large_model else 0.0
        extra = docs_extra_s if row["route"] == "docs" else 0.0
        return row["latency_s"] - row["router_s"] + router_s + kept + extra

    return median(seconds(row) for row in reached_router(agent))


def check(rows: list[dict], a: list[dict], time_saved: float) -> dict:
    """Router `rows` against router A on the test set, one entry per condition."""
    ours, theirs = route_accuracy(rows), route_accuracy(a)
    behind = theirs["all"][0] - ours["all"][0]
    policy, policy_a = len(policy_to_database(rows)), len(policy_to_database(a))
    extra_actions = ours["action"][0] - theirs["action"][0]
    result = {
        "behind_a": behind,
        "policy_to_database": policy,
        "policy_to_database_a": policy_a,
        "extra_actions": extra_actions,
        "time_saved": round(time_saved, 3),
        "accurate_enough": behind <= MAX_BEHIND,
        "policy_safe": policy <= policy_a,
        "worth_it": extra_actions >= MIN_EXTRA_ACTIONS or time_saved >= MIN_TIME_SAVED,
    }
    return result | {
        "passes": result["accurate_enough"] and result["policy_safe"] and result["worth_it"]
    }


def decide(results: dict[str, list[dict]], time_saved: dict[str, float]) -> dict:
    """Which router to use. If none passes, router A stays."""
    checks = {key: check(results[key], results["a"], time_saved[key]) for key in SIMPLEST_FIRST}
    passing = [key for key in SIMPLEST_FIRST if checks[key]["passes"]]
    if not passing:
        return {"use": "a", "checks": checks}
    best = max(passing, key=lambda key: route_accuracy(results[key])["all"][0])
    close = [k for k in passing if paired_test(results[k], results[best])[2] >= TOO_CLOSE]
    return {"use": close[0], "checks": checks}
