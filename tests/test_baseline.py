import pytest

from awc_router_finetune.baseline import (
    docs_search_section,
    found_expected_doc,
    median_without_router,
    policy_to_database,
    reached_router,
)


def timed(route: str, latency_s: float, router_s: float | None = 2.0, error: str = "") -> dict:
    return {"route": route, "latency_s": latency_s, "router_s": router_s, "error": error}


def test_blocked_and_failed_questions_are_left_out_of_the_timing():
    ok = timed("sql", 5.0)
    assert reached_router([ok, timed("out_of_scope", 0.0, None), timed("", 3.0, 2.0, "boom")]) == [
        ok
    ]


@pytest.mark.parametrize(
    ("still_needed", "expected"), [(set(), 6.0), ({"hybrid"}, 6.0), ({"hybrid", "docs"}, 8.0)]
)
def test_routes_that_need_the_large_model_save_nothing(still_needed, expected):
    rows = [timed("sql", 5.0), timed("docs", 8.0), timed("hybrid", 15.0)]
    assert median_without_router(rows, still_needed) == expected


def test_searching_with_the_original_question_only_costs_docs_time():
    rows = [timed("sql", 5.0), timed("docs", 8.0), timed("docs", 9.0)]
    assert median_without_router(rows, set(), docs_extra_s=0.5) == 6.5


def test_only_docs_questions_count_as_policy_sent_to_the_database():
    rows = [
        {"expected": "docs", "route": "sql"},
        {"expected": "docs", "route": "hybrid"},
        {"expected": "docs", "route": "out_of_scope"},
        {"expected": "action", "route": "sql"},
    ]
    assert policy_to_database(rows) == rows[:2]


def test_expected_doc_needs_one_from_each_group():
    row = {"cite": ["POL-004", ["POL-001", "FAQ-001"]], "found_docs": ["FAQ-001", "POL-004"]}
    assert found_expected_doc(row)
    assert not found_expected_doc(row | {"found_docs": ["FAQ-001", "POL-001"]})
    assert found_expected_doc(row | {"cite": None}) is None


def test_docs_search_lists_only_questions_whose_result_changed():
    def runs(id_: str, search: str, *passed: bool) -> list[dict]:
        return [
            {
                "id": id_,
                "search": search,
                "repeat": n,
                "passed": p,
                "cite": None,
                "found_docs": [],
                "latency_s": 1.0,
                "question": f"question {id_}",
                "docs_query": "query",
            }
            for n, p in enumerate(passed, 1)
        ]

    rows = [
        *runs("same", "router_query", True, False),
        *runs("same", "question", False, True),
        *runs("worse", "router_query", True, True),
        *runs("worse", "question", False, True),
    ]
    text = "\n".join(docs_search_section(rows))
    assert "`worse` | question worse | query | 2/2 | 1/2" in text
    assert "`same`" not in text
