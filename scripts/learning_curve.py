"""Step 7, part 1: would more training data help? Uses the validation set, not the test set.

    uv run --group train python scripts/learning_curve.py

Trains routers B and D on 125, 250 and 500 questions, three times each. The smaller sets are drawn
from the larger ones, with every route equally common. D gets the same number of training updates
at every size, so only the amount of data changes. Finished runs are skipped.
"""

import json
from dataclasses import replace
from pathlib import Path

from awc_router_finetune import tuning
from awc_router_finetune.agent_code import apply_policy_rules, decide_route
from awc_router_finetune.dataset import ROUTES, load
from awc_router_finetune.routers import EmbeddingRouter

ROOT = Path(__file__).resolve().parents[1]
FINETUNE = ROOT / "results" / "finetune"
OUT = FINETUNE / "learning_curve.jsonl"
SIZES = (125, 250, 500)


def score_b(train: list[dict], rows: list[dict]) -> int:
    router = EmbeddingRouter(train)
    return sum(
        decide_route(apply_policy_rules(r["question"], router.signals(r["question"]))) == r["route"]
        for r in rows
    )


def score_d(train: list[dict], rows: list[dict], seed: int, choice: dict, full: int) -> int:
    from awc_router_finetune import finetune

    settings = tuning.Settings(**choice["settings"], seed=seed)
    settings = replace(settings, epochs=settings.epochs * full // len(train))
    model, tokenizer = finetune.train(train, settings)
    found = finetune.predict_scores(model, tokenizer, [row["question"] for row in rows])
    del model
    finetune.free_memory()
    scores = {row["id"]: s for row, s in zip(rows, found, strict=True)}
    return tuning.count_correct(rows, scores, choice["cutoff"])


def main() -> None:
    train, rows = load(ROOT / "data" / "train.jsonl"), load(ROOT / "data" / "validation.jsonl")
    choice = json.loads((FINETUNE / "choice.json").read_text(encoding="utf-8"))
    saved = load(OUT) if OUT.exists() else []
    done = {(r["router"], r["size"], r["seed"]) for r in saved}
    for size in SIZES:
        for seed in tuning.SEEDS:
            part = tuning.balanced_part(train, size // len(ROUTES), seed)
            for router in ("b", "d"):
                if (router, size, seed) in done:
                    continue
                if router == "b":
                    correct = score_b(part, rows)
                elif size == len(train):
                    correct = choice["correct_per_seed"][str(seed)]
                else:
                    correct = score_d(part, rows, seed, choice, len(train))
                result = {"router": router, "size": size, "seed": seed, "correct": correct}
                with OUT.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(result) + "\n")
                print(result, flush=True)


if __name__ == "__main__":
    main()
