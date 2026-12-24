"""Step 7, part 2: run every router on the test set, once, and apply the decision rule.

    uv run --group train python scripts/final_comparison.py rehearse
    uv run --group train python scripts/final_comparison.py run
    uv run python scripts/final_comparison.py report

`rehearse` runs everything on a few validation questions in a temporary folder, to find bugs first.
`run` needs a clean commit, which it records, and never repeats a router that has a result. The
routers also answer the agent's own 124 questions, which are reported separately because router A's
prompt and rules were improved using some of them.
"""

import argparse
import json
import platform
import subprocess
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from evaluate_routers import CHOICE, ROOT, VALIDATION, build, size_of, unload_models

from awc_router_finetune import evaluate, tuning
from awc_router_finetune.baseline import (
    original_question_cost,
    percentile_95,
    policy_to_database,
    reached_router,
    route_accuracy,
    score,
    table,
)
from awc_router_finetune.checks import hash_test_set
from awc_router_finetune.dataset import load, save
from awc_router_finetune.decision import SIMPLEST_FIRST, answer_time, decide

FOLDER = ROOT / "results" / "test"
BASELINE = ROOT / "results" / "baseline"
SETS = ("agent", "test")
OTHER_SEEDS = ("d_other_1", "d_other_2")
"""Router D's other two training runs. They show its range and have no part in the decision."""


def other_seed_adapter(key: str, choice: dict) -> Path:
    chosen = choice["router_d"]
    prefix, seed = chosen.rsplit("seed", 1)
    others = [n for n in tuning.SEEDS if n != int(seed)]
    return ROOT / "checkpoints" / f"{prefix}seed{others[OTHER_SEEDS.index(key)]}"


def build_any(key: str):
    if key not in OTHER_SEEDS:
        return build(key)
    from awc_router_finetune.finetune import FineTunedRouter

    choice = json.loads(CHOICE.read_text(encoding="utf-8"))
    return FineTunedRouter(other_seed_adapter(key, choice), choice["cutoff"])


def agent_questions() -> list[dict]:
    rows = load(BASELINE / "routes.jsonl")
    return [
        {"id": f"agent-{n}", "question": row["question"], "route": row["expected"]}
        for n, row in enumerate(rows, 1)
    ]


def run_all(folder: Path, questions: dict[str, list[dict]], commit: str) -> None:
    meta_file = folder / "meta.json"
    meta = json.loads(meta_file.read_text("utf-8")) if meta_file.exists() else {"routers": {}}
    for key in (*evaluate.NAMES, *OTHER_SEEDS):
        if all((folder / name / f"{key}.jsonl").exists() for name in SETS):
            continue
        unload_models()
        router = build_any(key)
        for name in SETS:
            path = folder / name / f"{key}.jsonl"
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            save(path, evaluate.predict(router, questions[name]))
        meta["routers"][key] = {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "commit": commit,
            "computer": f"{platform.system()} {platform.machine()}",
            "size": size_of(router),
        }
        meta["test_set_sha256"] = hash_test_set()
        meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"{key} done", flush=True)


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def run_rehearse() -> None:
    few = load(VALIDATION)[::15]
    with tempfile.TemporaryDirectory() as folder:
        run_all(Path(folder), {"agent": agent_questions()[:3], "test": few}, "rehearsal")
        text = build_report(Path(folder))
    print(f"The report has {len(text.splitlines())} lines. The rehearsal worked.")


def run_real() -> None:
    if git("status", "--porcelain"):
        raise SystemExit("Commit everything first, so the results belong to one version.")
    questions = {"agent": agent_questions(), "test": load(ROOT / "data" / "test.jsonl")}
    run_all(FOLDER, questions, git("rev-parse", "HEAD"))


def results_table(test: dict, agent: dict, sizes: dict[str, str]) -> list[str]:
    body = []
    for key, name in evaluate.NAMES.items():
        accuracy = route_accuracy(test[key])
        seconds = [row["router_s"] for row in test[key]]
        body.append(
            [
                name,
                score(*accuracy["all"]),
                score(*accuracy["action"]),
                score(*accuracy["hybrid"]),
                len(policy_to_database(test[key])),
                score(*route_accuracy(agent[key])["all"]),
                f"{median(seconds):.2f} s",
                f"{percentile_95(seconds):.2f} s",
                sizes[key],
            ]
        )
    header = ["Router", "Test accuracy", "Action accuracy", "Hybrid accuracy"]
    header += ["Policy sent to database", "Agent's 124 questions", "Median", "p95", "Size"]
    return table(header, body)


def decision_section(decision: dict, answer_times: dict[str, float]) -> list[str]:
    def yes(value: bool) -> str:
        return "yes" if value else "**no**"

    def against_a(behind: int) -> str:
        return f"{behind} behind" if behind > 0 else f"{-behind} ahead" if behind else "level"

    body = []
    for key, c in decision["checks"].items():
        body.append(
            [
                evaluate.NAMES[key],
                f"{yes(c['accurate_enough'])} ({against_a(c['behind_a'])})",
                f"{yes(c['policy_safe'])} ({c['policy_to_database']} against "
                f"{c['policy_to_database_a']})",
                f"{yes(c['worth_it'])} ({c['extra_actions']:+d} actions, "
                f"{c['time_saved']:.0%} faster)",
                yes(c["passes"]),
            ]
        )
    return [
        "## Decision",
        "",
        f"**Use: {evaluate.NAMES[decision['use']]}.** The rule was written before the test run, "
        "in `decision.py`.",
        "",
        *table(
            [
                "Router",
                "1. At most 2 behind A",
                "2. No more policy to database than A",
                "3. 3 more actions, or 10% faster",
                "Passes",
            ],
            body,
        ),
        "Answer times are estimates from step 1's timings, not a run of the whole agent. "
        f"Median now: {answer_times['a']:.1f} s. With B: {answer_times['b']:.1f} s. "
        f"With D: {answer_times['d']:.1f} s. They assume `hybrid` questions still need the large "
        "model, and `docs` questions are searched with the original question.",
        "",
    ]


def seeds_section(test: dict) -> list[str]:
    scores = [route_accuracy(test[key])["all"][0] for key in ("d", *OTHER_SEEDS)]
    policy = [len(policy_to_database(test[key])) for key in ("d", *OTHER_SEEDS)]
    return [
        "## Router D's three training runs",
        "",
        "Only the first one counts in the decision. It was chosen on the validation set.",
        "",
        *table(
            ["", "Router D", "Other run", "Other run", "Average"],
            [
                ["Correct", *scores, f"{sum(scores) / 3:.1f}"],
                ["Policy sent to database", *policy, f"{sum(policy) / 3:.1f}"],
            ],
        ),
    ]


def curve_section() -> list[str]:
    runs = load(ROOT / "results" / "finetune" / "learning_curve.jsonl")
    body = []
    for size in sorted({run["size"] for run in runs}):
        cells = []
        for router in ("b", "d"):
            found = [r["correct"] for r in runs if (r["router"], r["size"]) == (router, size)]
            cells.append(f"{sum(found) / len(found):.1f} ({min(found)} to {max(found)})")
        body.append([size, *cells])
    return [
        "## Would more training data help?",
        "",
        "Correct on the 90 validation questions: the average of three runs, and their range. The "
        "test set wasn't used here.",
        "",
        *table(["Training questions", evaluate.NAMES["b"], evaluate.NAMES["d"]], body),
    ]


def causes_section(folder: Path, test: dict) -> list[str]:
    path = folder / "causes.json"
    if not path.exists():
        return []
    causes = json.loads(path.read_text(encoding="utf-8"))
    counts = {
        key: Counter(causes[r["id"]] for r in test[key] if r["route"] != r["expected"])
        for key in evaluate.NAMES
    }
    order = sorted(set(causes.values()), key=lambda c: -sum(n[c] for n in counts.values()))
    return [
        "## Mistakes by cause",
        "",
        "Grouped by an AI assistant after the run.",
        "",
        *table(
            [
                "What made the question hard",
                *(name.split(".")[0] for name in evaluate.NAMES.values()),
            ],
            [[cause, *(counts[key][cause] or "" for key in evaluate.NAMES)] for cause in order],
        ),
    ]


def build_report(folder: Path) -> str:
    keys = (*evaluate.NAMES, *OTHER_SEEDS)
    agent, test = ({k: load(folder / name / f"{k}.jsonl") for k in keys} for name in SETS)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    sizes = {key: meta["routers"][key]["size"] for key in keys}
    measured = load(BASELINE / "agent.jsonl")
    docs_extra = original_question_cost(load(BASELINE / "docs_timing.jsonl"))
    now = median(row["latency_s"] for row in reached_router(measured))
    # A+ only adds a regular expression to A, so the agent takes as long as it does now.
    times = {"a": now, "a_plus": now}
    for key in ("b", "d"):
        router_s = median(row["router_s"] for row in test[key])
        times[key] = answer_time(measured, router_s, docs_extra)
    decision = decide(
        {key: test[key] for key in ("a", *SIMPLEST_FIRST)},
        {key: 1 - times[key] / now for key in SIMPLEST_FIRST},
    )
    main_test = {key: test[key] for key in evaluate.NAMES}
    lines = [
        "# Step 7: the final comparison",
        "",
        "Generated by `scripts/final_comparison.py report` from the files in this folder.",
        "",
        "Every router answered the 100 test questions once, after all of them were final. An AI "
        "assistant wrote these questions, and a second one agreed with the labels of 30. No person "
        "has checked them.",
        "",
        *results_table(test, agent, sizes),
        "With the policy rules on, even perfect signals score 99 for routers that write no text "
        "(B and D), because the rules send one `hybrid` question to `docs`.",
        "",
        *decision_section(decision, times),
        "## Compared with router A on the test set",
        "",
        "Exact McNemar test on the questions where only one of the two was right.",
        "",
        *evaluate.comparison_table(main_test),
        "## Test set in detail",
        "",
        *evaluate.summary_table(main_test, sizes),
        *evaluate.per_route_table(main_test),
        *seeds_section(test),
        *curve_section(),
        *causes_section(folder, test),
    ]
    for key, rows in main_test.items():
        lines += evaluate.router_section(evaluate.NAMES[key], rows)
    return "\n".join(lines).rstrip() + "\n"


def run_report() -> None:
    report = build_report(FOLDER)
    (FOLDER / "report.md").write_text(report, encoding="utf-8")
    print(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parts = {"rehearse": run_rehearse, "run": run_real, "report": run_report}
    parser.add_argument("part", choices=parts)
    parts[parser.parse_args().part]()


if __name__ == "__main__":
    main()
