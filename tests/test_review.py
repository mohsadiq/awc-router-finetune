"""A review only counts when every row has a clear decision."""

import pytest

from awc_router_finetune.dataset import signals_for
from awc_router_finetune.review import apply_decisions, has_decisions, read_review, write_review

ROWS = [
    {"id": id_, "question": question, **signals_for(route), "route": route, "group": "g"}
    for id_, question, route in (
        ("a", "How much is a lock, a “good” one?", "sql"),
        ("b", "Is the Road-150 under warranty and in stock?", "hybrid"),
        ("c", "Start a return", "action"),
    )
]


@pytest.fixture
def review(tmp_path):
    path = tmp_path / "review.csv"
    write_review(path, ROWS, {"c": "maybe docs"})
    return path


def decide(path, **decisions):
    """The rows as read back from the file, with changes by row ID."""
    return [entry | decisions.get(entry["id"], {"decision": "k"}) for entry in read_review(path)]


def test_file_keeps_the_text_and_shows_where_the_rules_change_the_route(review):
    entries = {entry["id"]: entry for entry in read_review(review)}
    assert [entries[r["id"]]["question"] for r in ROWS] == [r["question"] for r in ROWS]
    assert [entries[id_]["route_after_rules"] for id_ in "abc"] == ["", "docs", ""]
    assert entries["c"]["suggestion"] == "maybe docs"
    assert entries["b"]["signals"] == "needs_database + needs_documents"
    assert not has_decisions(review)


def test_file_saved_with_semicolons_is_read_the_same(review, tmp_path):
    import csv

    entries = read_review(review)
    other = tmp_path / "excel.csv"
    with other.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, entries[0], delimiter=";")
        writer.writeheader()
        writer.writerows(entries)
    assert read_review(other) == entries


def test_decisions_are_applied_and_counted(review):
    rows, summary = apply_decisions(
        ROWS, decide(review, b={"decision": "F", "route": "docs"}, c={"decision": "removed"})
    )
    assert [r["id"] for r in rows] == ["a", "b"]
    assert rows[1]["route"] == "docs"
    assert {signal: rows[1][signal] for signal in signals_for("docs")} == signals_for("docs")
    assert {k: v for k, v in summary.items() if k != "changes"} == {
        "reviewed": 3,
        "kept": 1,
        "fixed": 1,
        "fixed_route": 1,
        "fixed_question": 0,
        "removed": 1,
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"decision": ""}, "1 of 3 rows have no decision yet"),
        ({"decision": "ok"}, "should be k, f or r"),
        ({"decision": "k", "route": "docs"}, "marked k, but its route changed"),
        ({"decision": "f"}, "marked f, but its question and route are the same"),
        ({"decision": "f", "route": "database"}, "needs a question and one of"),
        ({"decision": "k", "id": "z"}, "a: missing from the review"),
    ],
)
def test_unclear_decisions_are_refused(review, change, message):
    with pytest.raises(ValueError, match=message):
        apply_decisions(ROWS, decide(review, a=change))
