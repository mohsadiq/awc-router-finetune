"""Choosing router D's settings and cut-off score from its results on the validation set.

Kept apart from finetune.py, so it can be tested without PyTorch.
"""

import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from statistics import mean

from awc_router_finetune.agent_code import RouteSignals, apply_policy_rules, decide_route
from awc_router_finetune.dataset import ROUTES, SIGNALS

SEEDS = (1, 2, 3)
CUTOFFS = tuple(n / 20 for n in range(4, 17))


@dataclass(frozen=True)
class Settings:
    learning_rate: float = 3e-4
    rank: int = 8
    epochs: int = 8
    batch_size: int = 16
    dropout: float = 0.05
    weight_decay: float = 0.01
    warmup: float = 0.1
    seed: int = 1

    @property
    def name(self) -> str:
        return f"lr{self.learning_rate:g}-rank{self.rank}-epochs{self.epochs}-seed{self.seed}"


# Seeds change fastest, so each setting is complete before the next one starts.
GRID = [
    Settings(learning_rate=rate, rank=rank, epochs=epochs, seed=seed)
    for rate, rank, epochs, seed in product((1e-4, 3e-4, 1e-3), (8, 32), (4, 8), SEEDS)
]


def to_signals(scores: list[float], cutoff: float = 0.5) -> RouteSignals:
    return RouteSignals(**{s: p >= cutoff for s, p in zip(SIGNALS, scores, strict=True)})


def count_correct(rows: list[dict], scores: dict[str, list[float]], cutoff: float = 0.5) -> int:
    """Correct routes with the policy rules on, as in the agent."""
    return sum(
        decide_route(apply_policy_rules(r["question"], to_signals(scores[r["id"]], cutoff)))
        == r["route"]
        for r in rows
    )


def group_runs(runs: list[dict]) -> dict[tuple, list[dict]]:
    """The runs that differ only in their seed, together."""
    groups = defaultdict(list)
    for run in runs:
        groups[tuple((k, v) for k, v in run["settings"].items() if k != "seed")].append(run)
    return groups


def choose_runs(runs: list[dict]) -> list[dict]:
    """The runs of the settings with the best average over the seeds; the lower loss breaks ties."""
    return max(
        group_runs(runs).values(),
        key=lambda group: (mean(r["correct"] for r in group), -mean(r["loss"] for r in group)),
    )


def choose_cutoff(rows: list[dict], runs: list[dict]) -> float:
    """One cut-off for all signals and seeds. Ties go to the one closest to 0.5."""
    return max(
        CUTOFFS,
        key=lambda c: (mean(count_correct(rows, r["scores"], c) for r in runs), -abs(c - 0.5)),
    )


def middle_run(rows: list[dict], runs: list[dict], cutoff: float) -> dict:
    """The run with the median score stands for router D, so a lucky seed can't."""
    ranked = sorted(
        runs, key=lambda r: (count_correct(rows, r["scores"], cutoff), r["settings"]["seed"])
    )
    return ranked[len(ranked) // 2]


def balanced_part(rows: list[dict], per_route: int, seed: int) -> list[dict]:
    """A random part with every route equally common. A larger part contains the smaller ones."""
    rng = random.Random(seed)
    part = []
    for route in ROUTES:
        group = [row for row in rows if row["route"] == route]
        part += rng.sample(group, len(group))[:per_route]
    return part
