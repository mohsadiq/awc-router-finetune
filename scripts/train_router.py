"""Step 6: fine-tune router D. Needs the training packages: `uv sync --group train`.

    uv run --group train python scripts/train_router.py search
    uv run --group train python scripts/train_router.py choose

`search` trains every setting with three seeds and scores each run on the validation set. Finished
runs are skipped, so it can be stopped and started again. Adapters go to checkpoints/, which Git
ignores. `choose` picks the settings, the cut-off score and the run that stands for router D.
"""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from awc_router_finetune import tuning
from awc_router_finetune.dataset import SIGNALS, fingerprint, load

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results" / "finetune"
RUNS = FOLDER / "runs.jsonl"
CHOICE = FOLDER / "choice.json"
CHECKPOINTS = ROOT / "checkpoints"
VALIDATION = ROOT / "data" / "validation.jsonl"


def log_loss(rows: list[dict], scores: dict[str, list[float]]) -> float:
    losses = [
        -math.log(max(p if row[signal] else 1 - p, 1e-12))
        for row in rows
        for signal, p in zip(SIGNALS, scores[row["id"]], strict=True)
    ]
    return mean(losses)


def run_search() -> None:
    from awc_router_finetune import finetune

    train_rows, rows = load(ROOT / "data" / "train.jsonl"), load(VALIDATION)
    done = {run["name"] for run in load(RUNS)} if RUNS.exists() else set()
    for number, settings in enumerate(tuning.GRID, 1):
        if settings.name in done:
            continue
        start = time.perf_counter()
        epochs = []

        def after_epoch(epoch, loss, model, tokenizer, epochs=epochs):
            found = finetune.predict_scores(model, tokenizer, [row["question"] for row in rows])
            scores = {row["id"]: s for row, s in zip(rows, found, strict=True)}
            epochs.append(
                {
                    "train_loss": loss,
                    "loss": log_loss(rows, scores),
                    "correct": tuning.count_correct(rows, scores),
                    "scores": scores,
                }
            )

        model, _ = finetune.train(train_rows, settings, after_epoch)
        model.save_pretrained(CHECKPOINTS / settings.name)
        last = epochs[-1]
        run = {
            "name": settings.name,
            "settings": asdict(settings),
            "correct": last["correct"],
            "loss": last["loss"],
            "per_epoch": [{k: v for k, v in e.items() if k != "scores"} for e in epochs],
            "seconds": round(time.perf_counter() - start, 1),
            "train_fingerprint": fingerprint(train_rows),
            "validation_fingerprint": fingerprint(rows),
            "environment": finetune.environment(),
            "scores": last["scores"],
        }
        with RUNS.open("a", encoding="utf-8") as file:
            file.write(json.dumps(run) + "\n")
        print(
            f"{number}/{len(tuning.GRID)} {settings.name}: {run['correct']}/{len(rows)}, "
            f"loss {run['loss']:.3f}, {run['seconds']:.0f} s",
            flush=True,
        )
        del model
        finetune.free_memory()


def run_choose() -> None:
    rows, runs = load(VALIDATION), load(RUNS)
    missing = {s.name for s in tuning.GRID} - {run["name"] for run in runs}
    if missing:
        raise SystemExit(f"{len(missing)} runs are missing. Run `search` first.")
    chosen = tuning.choose_runs(runs)
    cutoff = tuning.choose_cutoff(rows, chosen)
    middle = tuning.middle_run(rows, chosen, cutoff)
    choice = {
        "settings": {k: v for k, v in middle["settings"].items() if k != "seed"},
        "cutoff": cutoff,
        "router_d": middle["name"],
        "correct_per_seed": {
            str(run["settings"]["seed"]): tuning.count_correct(rows, run["scores"], cutoff)
            for run in chosen
        },
        "correct_per_seed_at_0.5": {str(r["settings"]["seed"]): r["correct"] for r in chosen},
        "questions": len(rows),
    }
    CHOICE.write_text(json.dumps(choice, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(choice, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=["search", "choose"])
    FOLDER.mkdir(parents=True, exist_ok=True)
    {"search": run_search, "choose": run_choose}[parser.parse_args().part]()


if __name__ == "__main__":
    main()
