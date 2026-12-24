import json
from collections import Counter
from pathlib import Path

import pytest

from awc_router_finetune import tuning
from awc_router_finetune.dataset import ROUTES, SIGNALS, fingerprint, load, signals_for

ROOT = Path(__file__).parents[1]


def row(id_: str, question: str, route: str) -> dict:
    return {"id": id_, "question": question, "route": route}


def scores(route: str, yes: float = 0.9, no: float = 0.1) -> list[float]:
    return [yes if signals_for(route)[signal] else no for signal in SIGNALS]


def run(rate: float, seed: int, correct: int, loss: float = 0.3, found=None) -> dict:
    settings = {"learning_rate": rate, "seed": seed}
    return {"settings": settings, "correct": correct, "loss": loss, "scores": found}


def test_correct_routes_are_counted_with_the_policy_rules_on():
    rows = [row("1", "What is the maximum rider weight?", "docs"), row("2", "A lock?", "sql")]
    assert tuning.count_correct(rows, {"1": scores("sql"), "2": scores("sql")}) == 2


def test_settings_are_chosen_by_their_average_not_their_best_seed():
    lucky = [run(1e-3, 1, 90), run(1e-3, 2, 60), run(1e-3, 3, 60)]
    steady = [run(1e-4, 1, 75), run(1e-4, 2, 75), run(1e-4, 3, 75)]
    assert tuning.choose_runs(lucky + steady) == steady


def test_the_lower_loss_breaks_a_tie():
    unsure, sure = [run(1e-3, 1, 80, loss=0.5)], [run(1e-4, 1, 80, loss=0.2)]
    assert tuning.choose_runs(unsure + sure) == sure


@pytest.mark.parametrize(
    ("yes", "cutoff"),
    [
        pytest.param(0.9, 0.5, id="any works, so keep 0.5"),
        pytest.param(0.42, 0.4, id="only a lower one finds the signals"),
    ],
)
def test_cutoff(yes, cutoff):
    rows = [row("1", "A lock and its care?", "hybrid"), row("2", "Poem please", "out_of_scope")]
    found = {r["id"]: scores(r["route"], yes=yes) for r in rows}
    assert tuning.choose_cutoff(rows, [run(1e-3, 1, 0, found=found)]) == cutoff


def test_the_middle_seed_stands_for_router_d():
    rows = [row(str(n), "A lock?", "sql") for n in range(3)]

    def with_correct(seed: int, right: int) -> dict:
        found = {str(n): scores("sql" if n < right else "docs") for n in range(3)}
        return run(1e-3, seed, right, found=found)

    runs = [with_correct(seed=1, right=3), with_correct(2, 1), with_correct(3, 2)]
    assert tuning.middle_run(rows, runs, 0.5)["settings"]["seed"] == 3


def test_the_saved_router_d_follows_from_the_saved_runs():
    rows = load(ROOT / "data" / "validation.jsonl")
    runs = load(ROOT / "results" / "finetune" / "runs.jsonl")
    choice = json.loads((ROOT / "results" / "finetune" / "choice.json").read_text("utf-8"))
    chosen = tuning.choose_runs(runs)
    assert choice["cutoff"] == tuning.choose_cutoff(rows, chosen)
    middle = tuning.middle_run(rows, chosen, choice["cutoff"])
    assert choice["router_d"] == middle["name"]
    assert {run["train_fingerprint"] for run in runs} == {
        fingerprint(load(ROOT / "data" / "train.jsonl"))
    }
    # The router runs a merged copy of the model, one question at a time.
    for result in load(ROOT / "results" / "validation" / "d.jsonl"):
        expected = tuning.to_signals(middle["scores"][result["id"]], choice["cutoff"])
        assert result["signals_without_rules"] == expected.model_dump(), result["id"]


def test_a_larger_part_of_the_training_data_contains_the_smaller_one():
    rows = [row(f"{route}-{n}", "?", route) for route in ROUTES for n in range(20)]
    small, large = tuning.balanced_part(rows, 5, seed=1), tuning.balanced_part(rows, 10, seed=1)
    assert Counter(r["route"] for r in small) == dict.fromkeys(ROUTES, 5)
    assert {r["id"] for r in small} < {r["id"] for r in large}
