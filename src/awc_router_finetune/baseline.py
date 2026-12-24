"""Turn the raw step 1 measurements from scripts/collect_baseline.py into a report.

uv run python -m awc_router_finetune.baseline
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROUTES = ("sql", "docs", "hybrid", "action", "out_of_scope")
SEARCHES = {"router_query": "Router's short query", "question": "Original question"}


def percentile_95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, round(0.95 * len(ordered)) - 1)]


def route_accuracy(rows: list[dict], key: str = "route") -> dict[str, tuple[int, int]]:
    """Correct and total per expected route, plus all of them together."""
    result = {}
    for route in ROUTES:
        group = [r for r in rows if r["expected"] == route]
        result[route] = (sum(r[key] == route for r in group), len(group))
    result["all"] = (sum(c for c, _ in result.values()), len(rows))
    return result


def policy_to_database(rows: list[dict], key: str = "route") -> list[dict]:
    """Questions only the documents can answer, but whose route queries the database."""
    return [r for r in rows if r["expected"] == "docs" and r[key] in ("sql", "hybrid")]


def reached_router(rows: list[dict]) -> list[dict]:
    """The input guard answers blocked questions itself, so they say nothing about the router."""
    return [r for r in rows if r["router_s"] is not None and not r["error"]]


def median_without_router(
    rows: list[dict], still_needed_for: set[str], docs_extra_s: float = 0.0
) -> float:
    """Median answer time if the router took no time, except on routes that need its text.

    This is the most a faster router could save, because a real one still takes some time.
    `docs_extra_s` is the cost of searching with the original question instead of a short query.
    """

    def without(row: dict) -> float:
        if row["route"] in still_needed_for:
            return row["latency_s"]
        extra = docs_extra_s if row["route"] == "docs" else 0.0
        return row["latency_s"] - row["router_s"] + extra

    return median(without(r) for r in rows)


def original_question_cost(docs_timing: list[dict]) -> float:
    """Extra seconds, on average, to search with the original question."""
    seconds = {
        search: mean(r["seconds"] for r in docs_timing if r["search"] == search)
        for search in SEARCHES
    }
    return seconds["question"] - seconds["router_query"]


def found_expected_doc(row: dict) -> bool | None:
    """Whether the search returned every document the answer must cite. None if it needs none."""
    if not row["cite"]:
        return None
    options = [[c] if isinstance(c, str) else c for c in row["cite"]]
    return all(set(group) & set(row["found_docs"]) for group in options)


def docs_search_by_question(rows: list[dict]) -> dict[str, dict[str, list[dict]]]:
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["id"]][row["search"]].append(row)
    return grouped


def table(header: list[str], rows: list[list]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(str(cell) for cell in line) + " |" for line in lines] + [""]


def score(correct: int, total: int) -> str:
    return f"{correct}/{total} ({correct / total:.0%})" if total else "-"


def routing_section(rows: list[dict]) -> list[str]:
    ruled, raw = route_accuracy(rows), route_accuracy(rows, "route_without_rules")
    body = [
        [f"`{r}`" if r != "all" else "**All**", score(*ruled[r]), score(*raw[r])] for r in ruled
    ]
    body.append(
        [
            "Policy questions sent to the database",
            len(policy_to_database(rows)),
            len(policy_to_database(rows, "route_without_rules")),
        ]
    )
    mistakes = [
        [r["question"], f"`{r['expected']}`", f"`{r['route']}`", r["set"]]
        for r in rows
        if r["route"] != r["expected"]
    ]
    return [
        f"## Router A on the agent's {len(rows)} questions",
        "",
        *table(["Correct route", "With the policy rules", "Without them"], body),
        "### Mistakes with the rules on",
        "",
        *table(["Question", "Expected", "Got", "Set"], mistakes),
    ]


def timing_section(rows: list[dict], routes: list[dict], docs_extra_s: float) -> list[str]:
    timed = reached_router(rows)
    total, router = [r["latency_s"] for r in timed], [r["router_s"] for r in timed]
    body = []
    for route in (*ROUTES, "all"):
        group = [r for r in timed if route in (r["route"], "all")]
        if group:
            answer, routing = (sum(r[k] for r in group) for k in ("latency_s", "router_s"))
            body.append(
                [
                    f"`{route}`" if route != "all" else "**All**",
                    len(group),
                    f"{median(r['latency_s'] for r in group):.1f}",
                    f"{median(r['router_s'] for r in group):.1f}",
                    f"{routing / answer:.0%}",
                ]
            )
    now = median(total)
    savings = []
    for label, needed in (
        ("Only `hybrid` needs the large model; `docs` searches with the question", {"hybrid"}),
        ("`docs` needs it too", {"hybrid", "docs"}),
    ):
        after = median_without_router(timed, needed, docs_extra_s)
        savings.append([label, f"{after:.1f}", f"{1 - after / now:.0%}"])
    return [
        "## Time spent routing",
        "",
        f"{len(timed)} questions reached the router; the input guard blocked the other "
        f"{len(rows) - len(timed)}. Times are in seconds.",
        "",
        *table(["Route taken", "Questions", "Median answer", "Median router", "Share"], body),
        f"- Answer time: mean {mean(total):.1f}, median {now:.1f}, p95 {percentile_95(total):.1f}.",
        f"- Router time inside the agent: median {median(router):.1f}, "
        f"p95 {percentile_95(router):.1f}.",
        f"- Router time on its own: median {median(r['router_s'] for r in routes):.1f}, "
        f"p95 {percentile_95([r['router_s'] for r in routes]):.1f}.",
        "",
        "### The most a faster router could save",
        "",
        "This assumes the new router takes no time at all, so a real one saves less. It includes "
        f"the {docs_extra_s:.1f} s that searching with the original question adds (see below).",
        "",
        *table(["Case", "Median answer", "Saved"], savings),
    ]


def docs_search_section(rows: list[dict]) -> list[str]:
    body = []
    for search, label in SEARCHES.items():
        group = [r for r in rows if r["search"] == search]
        repeats = sorted({r["repeat"] for r in group})
        first = [found_expected_doc(r) for r in group if r["repeat"] == repeats[0]]
        found = [f for f in first if f is not None]
        body.append(
            [
                label,
                ", ".join(
                    str(sum(r["passed"] for r in group if r["repeat"] == n)) for n in repeats
                ),
                score(sum(r["passed"] for r in group), len(group)),
                score(sum(found), len(found)),
            ]
        )
    changed = []
    for id_, runs in docs_search_by_question(rows).items():
        passed = {s: sum(r["passed"] for r in runs[s]) for s in SEARCHES}
        if passed["router_query"] != passed["question"]:
            sample = runs["router_query"][0]
            cells = [f"{passed[s]}/{len(runs[s])}" for s in SEARCHES]
            changed.append([f"`{id_}`", sample["question"], sample["docs_query"], *cells])
    count = len({r["id"] for r in rows})
    return [
        "## Which text to search the documents with",
        "",
        f"The agent's {count} `docs` questions, answered end to end with each search text. "
        "Only the search text changes: grading and answering always use the full question.",
        "",
        *table(
            ["Search text", "Passed per run", "All runs", "Expected document found"],
            body,
        ),
        "### Questions with a different result",
        "",
        *(
            table(
                ["ID", "Question", "Router's query", "Passed: short", "Passed: original"], changed
            )
            if changed
            else ["None.", ""]
        ),
    ]


def docs_timing_section(rows: list[dict]) -> list[str]:
    body = []
    for search, label in SEARCHES.items():
        group = [r for r in rows if r["search"] == search]
        passes = sorted({r["pass"] for r in group})
        body.append(
            [
                label,
                ", ".join(
                    f"{median(r['seconds'] for r in group if r['pass'] == n):.1f}" for n in passes
                ),
                f"{mean(r['seconds'] for r in group):.1f}",
                f"{mean(r['relevant_chunks'] for r in group):.1f}",
                f"{mean(r['input_tokens'] for r in group):.0f}",
            ]
        )
    return [
        "### Time to search and answer",
        "",
        "Without the router. The runs above repeat questions, so Ollama can reuse earlier work and "
        "their times aren't comparable. Here the model is reloaded before each pass, and the order "
        "is original, short, short, original.",
        "",
        *table(
            [
                "Search text",
                "Median per pass (s)",
                "Mean (s)",
                "Relevant chunks",
                "Input tokens",
            ],
            body,
        ),
    ]


def sql_question_section(agent: list[dict], original: list[dict]) -> list[str]:
    ids = {r["id"] for r in original}
    rewrite = {r["id"]: r for r in agent if r["id"] in ids}
    body = [
        [label, score(sum(r["passed"] for r in rows), len(rows))]
        for label, rows in (
            ("Router's rewrite", list(rewrite.values())),
            ("Original question", original),
        )
    ]
    changed = [
        [f"`{r['id']}`", r["question"], "original" if r["passed"] else "rewrite"]
        for r in original
        if r["passed"] != rewrite[r["id"]]["passed"]
    ]
    return [
        "## Which text to query the database with",
        "",
        f"The router also rewrites most `sql` questions. These are the agent's {len(original)} "
        "`sql` questions, answered once with each text.",
        "",
        *table(["Database question", "Passed"], body),
        *(table(["ID", "Question", "Passed only with"], changed) if changed else []),
    ]


def build_report(
    meta: dict,
    routes: list[dict],
    agent: list[dict],
    docs: list[dict],
    docs_timing: list[dict],
    sql_question: list[dict],
) -> str:
    lines = [
        "# Step 1: the starting point",
        "",
        "Generated by `awc_router_finetune.baseline` from the `.jsonl` files in this folder.",
        "",
        f"- Agent commit: `{meta['agent_commit'][:7]}`",
        f"- Model: `{meta['model']}`",
        f"- Computer: {meta['computer']}",
        f"- Date: {meta['date'][:10]}",
        "",
        *routing_section(routes),
        *timing_section(agent, routes, original_question_cost(docs_timing)),
        *docs_search_section(docs),
        *docs_timing_section(docs_timing),
        *sql_question_section(agent, sql_question),
    ]
    return "\n".join(lines).rstrip() + "\n"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=Path("results/baseline"))
    folder = parser.parse_args().dir
    report = build_report(
        json.loads((folder / "meta.json").read_text(encoding="utf-8")),
        *(
            load(folder / f"{name}.jsonl")
            for name in ("routes", "agent", "docs_search", "docs_timing", "sql_question")
        ),
    )
    (folder / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
