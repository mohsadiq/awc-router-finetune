"""The routing code copied from the agent must stay identical to the pinned commit.

CI has no copy of the agent, so tests/agent_snapshot holds the original files. Their Git blob
hashes prove they are the ones in that commit.
"""

import ast
import hashlib
import subprocess
from pathlib import Path

import pytest

from awc_router_finetune import agent_code
from awc_router_finetune.agent_code import AGENT_COMMIT, RouteSignals, apply_policy_rules

ROOT = Path(__file__).parents[1]
AGENT = ROOT.parent / "awc-langgraph-agent"
SNAPSHOT = ROOT / "tests" / "agent_snapshot"
FILES = {
    "router.py.txt": (
        "src/awc_agent/nodes/router.py",
        "df33423a5973bdc68a8fd93d287718c57a5fe1f1",
        {
            "RouteName",
            "RouteSignals",
            "POLICY_RE",
            "PRICE_RE",
            "NEXT_QUESTION_RE",
            "_is_policy",
            "apply_policy_rules",
            "decide_route",
        },
    ),
    "input_guard.py.txt": (
        "src/awc_agent/guardrails/input_guard.py",
        "d4a7799d7d4777a50b00f9e5d1280bcb94b1ecf9",
        {"RULES", "GuardResult", "check_input"},
    ),
}


def definitions(source: str) -> dict[str, str]:
    """Each top-level definition by name, ignoring layout and comments."""
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            found[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign):
            found[node.targets[0].id] = ast.dump(node)
        elif isinstance(node, ast.AnnAssign):
            found[node.target.id] = ast.dump(node)
    return found


@pytest.mark.parametrize("name", FILES)
def test_snapshot_is_the_file_from_the_pinned_commit(name):
    content = (SNAPSHOT / name).read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest() == FILES[name][1]


@pytest.mark.parametrize("name", FILES)
def test_copied_code_matches_the_snapshot(name):
    copied = definitions(Path(agent_code.__file__).read_text(encoding="utf-8"))
    original = definitions((SNAPSHOT / name).read_text(encoding="utf-8"))
    for definition in FILES[name][2]:
        assert copied[definition] == original[definition], definition


def test_router_prompt_matches_the_snapshot():
    source = ast.parse((SNAPSHOT / "router.py.txt").read_text(encoding="utf-8"))
    prompt = next(
        node.value
        for node in source.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "ROUTER_PROMPT"
    )
    assert ast.literal_eval(prompt.args[0]) == [
        ("system", agent_code.ROUTER_SYSTEM_PROMPT),
        ("human", "{question}"),
    ]


@pytest.mark.skipif(not (AGENT / ".git").exists(), reason="The agent isn't checked out here")
@pytest.mark.parametrize("name", FILES)
def test_recorded_hash_is_in_the_pinned_commit(name):
    path, blob, _ = FILES[name]
    command = ["git", "-C", str(AGENT), "rev-parse", f"{AGENT_COMMIT}:{path}"]
    assert subprocess.check_output(command, text=True).strip() == blob


def test_rules_move_an_unsplit_policy_question_to_the_documents():
    signals = RouteSignals(
        off_topic=False, wants_action=False, needs_database=True, needs_documents=True
    )
    ruled = apply_policy_rules("Is the Road-150 still inside the warranty?", signals)
    assert agent_code.decide_route(signals) == "hybrid"
    assert agent_code.decide_route(ruled) == "docs"
