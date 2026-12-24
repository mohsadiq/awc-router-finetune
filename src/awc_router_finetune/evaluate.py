"""Run a router on labelled questions, and compare routers on the same ones."""

import time
from collections import Counter
from math import comb, sqrt
from statistics import mean, median

from awc_router_finetune.agent_code import RouteSignals, apply_policy_rules, decide_route
from awc_router_finetune.baseline import (
    percentile_95,
    policy_to_database,
    route_accuracy,
    score,
    table,
)
from awc_router_finetune.dataset import ROUTES
from awc_router_finetune.routers import Router

NAMES = {
    "a": "A. Prompt, 14B",
    "a_plus": "A+. Prompt plus quote rule",
    "b": "B. Embeddings + logistic regression",
    "c": "C. Prompt, 0.6B",
    "d": "D. Fine-tuned 0.6B",
}
WARM_UP = ("How many bikes do you sell?", "How do I store my bike over winter?")


def predict(router: Router, rows: list[dict]) -> list[dict]:
    """One result per question, in the format step 1 saved for router A.

    If a router fails, the agent sends the question to `docs`, so that is what counts here.
    """
    for question in WARM_UP:
        router.signals(question)
    results = []
    for row in rows:
        question, error = row["question"], ""
        start = time.perf_counter()
        try:
            raw = router.signals(question)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            raw = RouteSignals(
                off_topic=False, wants_action=False, needs_database=False, needs_documents=False
            )
        seconds = time.perf_counter() - start
        ruled = apply_policy_rules(question, raw)
        results.append(
            {
                "id": row["id"],
                "question": question,
                "expected": row["route"],
                "route": decide_route(ruled),
                "route_without_rules": decide_route(raw),
                "signals": ruled.model_dump(),
                "signals_without_rules": raw.model_dump(),
                "router_s": seconds,
                "error": error,
            }
        )
    return results


def missed_actions(rows: list[dict], key: str = "route") -> list[dict]:
    return [r for r in rows if r["expected"] == "action" and r[key] != "action"]


def confidence_interval(correct: int, total: int) -> tuple[float, float]:
    """95% Wilson interval, which also works for scores close to 100%."""
    z, p = 1.96, correct / total
    middle = p + z * z / (2 * total)
    spread = z * sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (middle - spread) / scale, (middle + spread) / scale


def paired_test(rows: list[dict], other: list[dict]) -> tuple[int, int, float]:
    """Questions only `rows` got right, only `other` got right, and the exact McNemar p-value.

    Questions both got right or both got wrong say nothing about which router is better.
    """
    ours, theirs = ({r["id"]: r["route"] == r["expected"] for r in side} for side in (rows, other))
    if ours.keys() != theirs.keys():
        raise ValueError("The two routers answered different questions")
    wins = sum(ours[id_] and not theirs[id_] for id_ in ours)
    losses = sum(theirs[id_] and not ours[id_] for id_ in ours)
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return wins, losses, min(1.0, 2 * tail)


def summary_table(results: dict[str, list[dict]], sizes: dict[str, str]) -> list[str]:
    body = []
    for key, rows in results.items():
        correct = route_accuracy(rows)["all"]
        low, high = confidence_interval(*correct)
        seconds = [r["router_s"] for r in rows]
        body.append(
            [
                NAMES[key],
                score(*correct),
                f"{low:.0%} to {high:.0%}",
                score(*route_accuracy(rows, "route_without_rules")["all"]),
                len(missed_actions(rows)),
                len(policy_to_database(rows)),
                f"{median(seconds):.2f}",
                f"{percentile_95(seconds):.2f}",
                sizes[key],
            ]
        )
    header = [
        "Router",
        "Correct",
        "95% range",
        "Without policy rules",
        "Actions missed",
        "Policy sent to database",
        "Median (s)",
        "p95 (s)",
        "Size",
    ]
    return table(header, body)


def comparison_table(results: dict[str, list[dict]]) -> list[str]:
    body = []
    for key, rows in results.items():
        if key != "a":
            wins, losses, p = paired_test(rows, results["a"])
            shown = f"{p:.3f}" if p >= 0.001 else "< 0.001"
            body.append([NAMES[key], wins, losses, shown])
    return table(["Router", "Only it was right", "Only A was right", "p-value"], body)


def per_route_table(results: dict[str, list[dict]]) -> list[str]:
    body = []
    for key, rows in results.items():
        accuracy = route_accuracy(rows)
        body.append([NAMES[key], *(score(*accuracy[route]) for route in ROUTES)])
    return table(["Router", *(f"`{route}`" for route in ROUTES)], body)


def seeds_section(choice: dict) -> list[str]:
    correct = list(choice["correct_per_seed"].values())
    settings = ", ".join(f"{name} {value}" for name, value in choice["settings"].items())
    return [
        "## Router D's three training runs",
        "",
        "The same settings with different random seeds. The middle run stands for router D "
        "everywhere else in this report.",
        "",
        *table(
            [*(f"Seed {seed}" for seed in choice["correct_per_seed"]), "Average", "Range"],
            [[*correct, f"{mean(correct):.1f}", f"{min(correct)} to {max(correct)}"]],
        ),
        f"Settings: {settings}. Cut-off score: {choice['cutoff']}.",
        "",
    ]


def router_section(name: str, rows: list[dict]) -> list[str]:
    counts = Counter((r["expected"], r["route"]) for r in rows)
    confusion = [[f"`{e}`", *(counts[e, got] or "" for got in ROUTES)] for e in ROUTES]
    mistakes = [
        [r["question"].replace("|", "\\|"), f"`{r['expected']}`", f"`{r['route']}`"]
        for r in rows
        if r["route"] != r["expected"]
    ]
    failed = sum(bool(r["error"]) for r in rows)
    return [
        f"## {name}",
        "",
        "Rows are the correct route, columns the route it chose.",
        "",
        *table(["", *(f"`{route}`" for route in ROUTES)], confusion),
        *([f"{failed} questions failed, so they went to `docs`.", ""] if failed else []),
        *(table(["Mistake", "Expected", "Got"], mistakes) if mistakes else ["No mistakes.", ""]),
    ]
