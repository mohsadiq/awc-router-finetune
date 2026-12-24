"""Step 1: run the agent as it is today and save the raw measurements.

This uses the agent's own code and index, so run it in the agent's environment:

    ../awc-langgraph-agent/.venv/bin/python scripts/collect_baseline.py \\
        routes agent docs-search docs-timing sql-question

It needs Ollama and the sqlguard-mcp database. It never changes the agent: tracing is off, its
logs go to a temporary folder, and proposed actions are rejected.
Then `uv run python -m awc_router_finetune.baseline` turns the results into a report.
"""

import argparse
import asyncio
import json
import os
import platform
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SETS = ("routing", "golden", "holdout", "holdout-2")
AGENT_SETS = SETS[1:]
WARM_UP = ["How many bikes do you sell?", "How do I store my bike over winter?"]


def git(agent_dir: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(agent_dir), *args], text=True).strip()


def enter_agent(agent_dir: Path) -> None:
    """The agent reads .env and .chroma from the working directory, and its settings once."""
    logs = Path(tempfile.mkdtemp(prefix="awc-baseline-"))
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["GUARD_LOG"] = str(logs / "guard.jsonl")
    os.environ["ACTIONS_LOG"] = str(logs / "actions.jsonl")
    os.environ["SQLGUARD_AUDIT_LOG"] = str(logs / "audit.jsonl")
    os.chdir(agent_dir)


def load_rows(name: str) -> list[dict]:
    lines = Path(f"evals/{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) | {"set": name} for line in lines if line.strip()]


def unique_questions() -> list[dict]:
    """The agent's questions that reach the router, each once."""
    from awc_agent.guardrails.input_guard import check_input

    rows: dict[str, dict] = {}
    for name in SETS:
        for row in load_rows(name):
            rows.setdefault(" ".join(row["question"].lower().split()), row)
    return [r for r in rows.values() if not check_input(r["question"]).blocked]


class Writer:
    """Write each row as it is measured, so a crash doesn't lose a long run."""

    def __init__(self, path: Path):
        self.file = path.open("w", encoding="utf-8")

    def __call__(self, row: dict) -> None:
        self.file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.file.flush()


def collect_routes(out: Path) -> None:
    from awc_agent.models import get_chat_model
    from awc_agent.nodes.router import (
        FALLBACK,
        apply_policy_rules,
        build_classifier,
        decide_route,
    )

    classifier = build_classifier(get_chat_model())
    for question in WARM_UP:
        classifier.invoke({"question": question})

    write = Writer(out / "routes.jsonl")
    for row in unique_questions():
        question, error, raw, ruled = row["question"], "", None, None
        start = time.perf_counter()
        try:
            raw = classifier.invoke({"question": question})
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        seconds = time.perf_counter() - start
        if raw:
            ruled = apply_policy_rules(question, raw)
        write(
            {
                "set": row["set"],
                "id": row.get("id", ""),
                "question": question,
                "expected": row["route"],
                "route": decide_route(ruled) if ruled else FALLBACK.route,
                "route_without_rules": decide_route(raw) if raw else FALLBACK.route,
                "signals": ruled and ruled.model_dump(),
                "signals_without_rules": raw and raw.model_dump(),
                "router_s": seconds,
                "error": error,
            }
        )


class TimedRouter:
    """Replaces `route_question` in the agent's graph, to time it and drop the text it writes."""

    def __init__(self, route_question):
        self.route_question = route_question
        self.drop_text_for = ""
        self.seconds: float | None = None
        self.docs_query = ""

    def reset(self) -> None:
        self.seconds, self.docs_query = None, ""

    def __call__(self, question, classifier):
        start = time.perf_counter()
        decision = self.route_question(question, classifier)
        self.seconds = time.perf_counter() - start
        if decision.route == self.drop_text_for and decision.signals:
            # The graph uses the customer's question when the router wrote nothing.
            signals = decision.signals.model_copy(update={"docs_query": "", "sql_question": ""})
            decision = decision.model_copy(update={"signals": signals})
        self.docs_query = (decision.signals and decision.signals.docs_query) or question
        return decision


async def check_database(session) -> None:
    """The agent turns database errors into a polite reply, so an outage would look like bad SQL."""
    from awc_agent.tools.mcp_client import tool_text
    from langchain_mcp_adapters.tools import load_mcp_tools

    tools = {t.name: t for t in await load_mcp_tools(session)}
    sql = "SELECT TOP 1 Name FROM SalesLT.Product"
    result = tool_text(await tools["run_select"].ainvoke({"sql": sql}))
    if result.startswith(("ERROR", "REJECTED")):
        raise SystemExit(f"The database isn't answering, so stop here: {result[:200]}")


async def with_agent(run) -> None:
    from awc_agent import graph
    from awc_agent.config import get_settings
    from awc_agent.tools.mcp_client import get_mcp_client
    from langgraph.checkpoint.memory import InMemorySaver

    router = graph.route_question = TimedRouter(graph.route_question)
    settings = get_settings()
    async with get_mcp_client(settings).session("sqlguard") as session:
        await check_database(session)
        agent = await graph.create_agent(session, settings, checkpointer=InMemorySaver())
        for i, question in enumerate(WARM_UP):
            config = {"configurable": {"thread_id": f"warm-up-{i}"}}
            await agent.ainvoke({"question": question}, config)
        await run(agent, router, session)


async def measure(agent, router: TimedRouter, session, case: dict, run_id: str) -> dict:
    from awc_agent.evaluation import run_case
    from awc_agent.nodes.synthesizer import SQL_FAILED

    router.reset()
    result = asdict(await run_case(agent, case, run_id))
    if result["answer"] == SQL_FAILED:
        await check_database(session)
    print(
        f"{run_id} {case['id']:<10} {result['latency_s']:5.1f}s passed={result['passed']}",
        flush=True,
    )
    return {
        "set": case["set"],
        "expected": case["route"],
        "router_s": router.seconds,
        "docs_query": router.docs_query,
        **result,
    }


async def collect_agent(out: Path) -> None:
    async def run(agent, router, session):
        write = Writer(out / "agent.jsonl")
        for name in AGENT_SETS:
            for case in load_rows(name):
                write(await measure(agent, router, session, case, "agent"))

    await with_agent(run)


async def collect_docs_search(out: Path, repeats: int) -> None:
    """Answer the docs questions with each search text, and check what each search finds."""
    from awc_agent.rag.index import get_vector_store
    from awc_agent.rag.retriever import HybridRetriever

    async def run(agent, router, session):
        retriever = HybridRetriever(get_vector_store())
        write = Writer(out / "docs_search.jsonl")
        cases = [c for name in AGENT_SETS for c in load_rows(name) if c["bucket"] == "docs"]
        # Alternate the two, so a slow spell on the computer doesn't affect only one of them.
        for repeat in range(1, repeats + 1):
            for search in ("router_query", "question"):
                router.drop_text_for = "docs" if search == "question" else ""
                for case in cases:
                    row = await measure(agent, router, session, case, f"{search}-{repeat}")
                    found = [d.metadata["doc_id"] for d in retriever.invoke(router.docs_query)]
                    write(
                        {
                            "search": search,
                            "repeat": repeat,
                            "cite": case.get("cite"),
                            "found_docs": found,
                            **row,
                        }
                    )

    await with_agent(run)


async def collect_sql_question(out: Path) -> None:
    """Answer the sql questions from the original question, not the router's rewrite of it.

    The `agent` part already has the same questions with the rewrite.
    """

    async def run(agent, router, session):
        router.drop_text_for = "sql"
        write = Writer(out / "sql_question.jsonl")
        for name in AGENT_SETS:
            for case in load_rows(name):
                if case["bucket"] == "sql":
                    write(await measure(agent, router, session, case, "sql-question"))

    await with_agent(run)


def reload_model(settings) -> None:
    """Unload the chat model, which empties its prompt cache, then load it again."""
    from awc_agent.models import get_chat_model

    body = json.dumps({"model": settings.llm_model, "keep_alive": 0}).encode()
    urllib.request.urlopen(f"{settings.ollama_base_url}/api/generate", body).read()
    time.sleep(5)
    get_chat_model(settings).invoke("Hello")


def collect_docs_timing(out: Path) -> None:
    """Time the document search and answer with each search text, with nothing cached.

    `docs-search` repeats questions, so later runs can reuse cached prompts. Here each pass starts
    with an empty cache, and the order is reversed halfway to cancel out any drift.
    Uses the router's queries saved by `docs-search`.
    """
    from awc_agent.config import get_settings
    from awc_agent.models import get_chat_model
    from awc_agent.rag.index import get_vector_store
    from awc_agent.rag.retriever import HybridRetriever
    from awc_agent.subgraphs.rag_agent import build_rag_graph
    from langchain_core.callbacks import UsageMetadataCallbackHandler

    settings = get_settings()
    graph = build_rag_graph(HybridRetriever(get_vector_store()), get_chat_model(settings))
    saved = (out / "docs_search.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in saved]
    rows = [
        r
        for r in rows
        if r["search"] == "router_query" and r["repeat"] == 1 and r["route"] == "docs"
    ]

    write = Writer(out / "docs_timing.jsonl")
    for number, search in enumerate(("question", "router_query", "router_query", "question"), 1):
        reload_model(settings)
        for row in rows:
            query = row["docs_query"] if search == "router_query" else row["question"]
            usage = UsageMetadataCallbackHandler()
            start = time.perf_counter()
            state = graph.invoke(
                {"question": row["question"], "query": query}, {"callbacks": [usage]}
            )
            seconds = time.perf_counter() - start
            tokens = usage.usage_metadata.get(settings.llm_model, {})
            write(
                {
                    "pass": number,
                    "search": search,
                    "id": row["id"],
                    "seconds": seconds,
                    "relevant_chunks": len(state["docs"]),
                    "rewrites": state.get("rewrites", 0),
                    "input_tokens": tokens.get("input_tokens"),
                    "output_tokens": tokens.get("output_tokens"),
                }
            )
        print(f"pass {number} ({search}) done", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "parts",
        nargs="+",
        choices=["routes", "agent", "docs-search", "docs-timing", "sql-question"],
    )
    parser.add_argument("--agent-dir", type=Path, default=REPO.parent / "awc-langgraph-agent")
    parser.add_argument("--out", type=Path, default=REPO / "results" / "baseline")
    parser.add_argument("--repeats", type=int, default=3, help="Runs per docs search text")
    args = parser.parse_args()

    agent_dir, out = args.agent_dir.resolve(), args.out.resolve()
    if git(agent_dir, "status", "--porcelain"):
        raise SystemExit(f"{agent_dir} has uncommitted changes; the results need a clean commit.")
    out.mkdir(parents=True, exist_ok=True)
    enter_agent(agent_dir)

    from awc_agent.config import get_settings

    meta = {
        "agent_commit": git(agent_dir, "rev-parse", "HEAD"),
        "model": get_settings().llm_model,
        "computer": f"{platform.system()} {platform.machine()}",
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if "routes" in args.parts:
        collect_routes(out)
    if "agent" in args.parts:
        asyncio.run(collect_agent(out))
    if "docs-search" in args.parts:
        asyncio.run(collect_docs_search(out, args.repeats))
    if "docs-timing" in args.parts:
        collect_docs_timing(out)
    if "sql-question" in args.parts:
        asyncio.run(collect_sql_question(out))


if __name__ == "__main__":
    main()
