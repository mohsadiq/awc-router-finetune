"""The handwritten test set must be well formed and follow docs/labelling-guide.md."""

import json
from collections import Counter
from pathlib import Path

TEST_SET = Path(__file__).parents[1] / "data" / "test.jsonl"
SIGNALS = ("off_topic", "wants_action", "needs_database", "needs_documents")
FIELDS = {"id", "question", *SIGNALS, "route", "tricky"}
ROUTES = ("sql", "docs", "hybrid", "action", "out_of_scope")

ROWS = [json.loads(line) for line in TEST_SET.read_text(encoding="utf-8").splitlines()]


def test_rows_have_the_expected_fields():
    for row in ROWS:
        assert set(row) == FIELDS, row["id"]
        assert all(isinstance(row[signal], bool) for signal in SIGNALS), row["id"]


def test_routes_are_balanced():
    assert Counter(row["route"] for row in ROWS) == dict.fromkeys(ROUTES, 20)


def test_ids_and_questions_are_unique():
    assert len({row["id"] for row in ROWS}) == len(ROWS)
    assert len({row["question"].strip().casefold() for row in ROWS}) == len(ROWS)


def test_off_topic_and_action_rows_set_no_other_signal():
    for row in ROWS:
        if row["off_topic"] or row["wants_action"]:
            assert sum(row[signal] for signal in SIGNALS) == 1, row["id"]
