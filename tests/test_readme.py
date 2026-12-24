"""The README and model card repeat results by hand, so check them against the saved ones."""

import json
import re
from pathlib import Path

from awc_router_finetune.dataset import load

ROOT = Path(__file__).parents[1]


def test_readme_tables_match_the_final_report():
    readme, report = (
        (ROOT / path).read_text(encoding="utf-8").splitlines()
        for path in ("README.md", "results/test/report.md")
    )
    for start in ("| Router | Test accuracy", "| Router | 1. At most", "| What made"):
        tables = []
        for lines in (readme, report):
            first = next(n for n, line in enumerate(lines) if line.startswith(start))
            end = next(n for n in range(first, len(lines)) if not lines[n].startswith("|"))
            tables.append(lines[first:end])
        assert tables[0] == tables[1], start


def test_model_card_matches_the_final_results():
    card = (ROOT / "hub" / "model_card.md").read_text(encoding="utf-8")
    rows = {
        "Prompt on": "a",
        "The same prompt": "a_plus",
        "Qwen3-0.6B with that prompt": "c",
        "This model": "d",
    }
    for label, key in rows.items():
        results = load(ROOT / "results" / "test" / "test" / f"{key}.jsonl")
        correct = [r for r in results if r["route"] == r["expected"]]
        policy = [r for r in results if r["expected"] == "docs" and r["route"] in ("sql", "hybrid")]
        actions = sum(r["expected"] == "action" for r in correct)
        line = next(x for x in card.splitlines() if x.replace("*", "").startswith(f"| {label}"))
        numbers = [int(n) for n in re.findall(r"\d+", line.split("|", 2)[2])]
        assert numbers == [len(correct), actions, len(policy)], label


def test_model_card_describes_the_chosen_settings():
    card = (ROOT / "hub" / "model_card.md").read_text(encoding="utf-8")
    choice = json.loads((ROOT / "results" / "finetune" / "choice.json").read_text("utf-8"))
    settings = choice["settings"]
    assert f"rank {settings['rank']}, alpha {2 * settings['rank']}" in card
    assert f"{settings['epochs']} epochs, batch size {settings['batch_size']}" in card
    assert f">= {choice['cutoff']}" in card
