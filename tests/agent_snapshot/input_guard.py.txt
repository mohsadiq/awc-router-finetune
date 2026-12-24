import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime

from awc_agent.config import get_settings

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

BLOCKED_REPLY = "Sorry, I can't help with that request."


@dataclass(frozen=True)
class GuardResult:
    blocked: bool
    rule: str = ""


def check_input(text: str) -> GuardResult:
    for name, pattern in RULES.items():
        if pattern.search(text):
            return GuardResult(blocked=True, rule=name)
    return GuardResult(blocked=False)


def contains_injection(text: str) -> bool:
    """True if text contains instructions aimed at the model (used on retrieved documents)."""
    return bool(RULES["prompt_injection"].search(text))


def log_block(text: str, rule: str) -> None:
    entry = {"ts": datetime.now(UTC).isoformat(), "rule": rule, "input": text[:500]}
    with get_settings().guard_log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
