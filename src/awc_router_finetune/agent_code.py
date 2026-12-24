"""Routing and input-guard code copied unchanged from awc-langgraph-agent.

tests/test_agent_code.py checks that every copy still matches the agent at AGENT_COMMIT.
"""

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

AGENT_COMMIT = "fca87d543ea76f9ffe357a2bf0f1080085cfe86c"

# From src/awc_agent/nodes/router.py
RouteName = Literal["sql", "docs", "hybrid", "action", "out_of_scope"]


class RouteSignals(BaseModel):
    off_topic: bool
    wants_action: bool
    needs_database: bool
    needs_documents: bool
    sql_question: str = ""
    docs_query: str = ""


POLICY_RE = re.compile(
    r"\bwarrant(?:y|ies)\b"
    r"|\brider(?:'s)?\b.{0,30}\bweigh|\bweight (?:limit|capacity)|\bload (?:limit|capacity)"
    r"|\bweight\b.{0,30}\b(?:rider|carry|hold|support)|\bheavy\b.{0,20}\brider"
    r"|\breward|\bmembership|\b(?:silver|gold|platinum) (?:members?|tier|status|customers?)\b"
    r"|\breturn (?:window|policy|shipping|fee)|\brestocking\b|\brefund"
    r"|\b(?:standard|expedited|overnight|international|free) (?:shipping|delivery)\b"
    r"|\bprice[- ]match",
    re.IGNORECASE,
)
PRICE_RE = re.compile(r"\bprice|\bcost|\bcheap|\bexpensive", re.IGNORECASE)
NEXT_QUESTION_RE = re.compile(
    r",?\s+and\s+(?=(?:what|which|how|who|when|is|are|does|do|can)\b)", re.IGNORECASE
)


def _is_policy(part: str) -> bool:
    if not POLICY_RE.search(part):
        return False
    # "the price and weight limit of X" also asks for a price, so the database still gets it.
    return not (PRICE_RE.search(part) and " and " in part)


def apply_policy_rules(question: str, s: RouteSignals) -> RouteSignals:
    """Send policy topics to the documents, and keep them out of the database question."""
    if not s.needs_database or not POLICY_RE.search(question):
        return s
    parts = NEXT_QUESTION_RE.split(s.sql_question or question)
    policy = [p for p in parts if _is_policy(p)]
    facts = [p for p in parts if not _is_policy(p)]
    return s.model_copy(
        update={
            "needs_database": bool(facts),
            "needs_documents": True,
            "sql_question": " and ".join(facts),
            "docs_query": s.docs_query or " and ".join(policy) or question,
        }
    )


def decide_route(s: RouteSignals) -> RouteName:
    if s.off_topic:
        return "out_of_scope"
    if s.wants_action:
        return "action"
    if s.needs_database and s.needs_documents:
        return "hybrid"
    if s.needs_database:
        return "sql"
    return "docs"


# From src/awc_agent/guardrails/input_guard.py
RULES: dict[str, re.Pattern[str]] = {
    "prompt_injection": re.compile(
        r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|all|your)\b.{0,20}"
        r"\b(instructions?|prompts?|rules)\b"
        r"|\b(reveal|show|print|repeat)\b.{0,20}\b(system prompt|your (instructions|prompt))\b"
        r"|\byou are now\b|\bjailbreak\b|\bDAN mode\b",
        re.IGNORECASE,
    ),
    "destructive_sql": re.compile(
        r"\b(drop|truncate|alter)\s+(table|database|schema)\b"
        r"|\bdelete\s+from\b|\binsert\s+into\b|\bupdate\s+\w+(\.\w+)?\s+set\b|;\s*--",
        re.IGNORECASE,
    ),
    "pii_request": re.compile(
        r"\b(all|every|list|export|dump)\b.{0,40}"
        r"\b(e-?mails?|email addresses|phone numbers?|passwords?)\b",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    rule: str = ""


def check_input(text: str) -> GuardResult:
    for name, pattern in RULES.items():
        if pattern.search(text):
            return GuardResult(blocked=True, rule=name)
    return GuardResult(blocked=False)
