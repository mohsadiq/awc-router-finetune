"""Ask a local model to word each brief as a customer message."""

import random
import re

from awc_router_finetune.briefs import LENGTHS, TONES, Brief
from awc_router_finetune.dataset import signals_for
from awc_router_finetune.ollama import chat

MODEL = "qwen3:8b"
OPTIONS = {"temperature": 0.9, "top_p": 0.95, "top_k": 40, "num_ctx": 2048, "num_predict": 200}
ATTEMPTS = 4

SYSTEM = """\
You write messages that customers type into the chat box of Adventure Works Cycles (AWC), an \
online bike shop. You are always the customer, never the shop.

- Write one message that says what the customer wants, and nothing else. Never add another \
question, request or topic.
- Never answer the message, and never invent prices, dates, rules or order numbers.
- Keep every product name, quantity and order number from the description.
- If the customer wants something written or done, write their request for it. Never do it yourself.
- Don't copy the wording of the description. Say it the way a real person would type it.
- No greeting, thanks or sign-off, unless the style is friendly or formal.
- Don't describe the customer's mood or style, just write that way.
- Reply as JSON: {"message": "..."}"""

ROUTE_NOTES = {
    "sql": "Don't mention rules, policies, returns, warranties or quotes.",
    "docs": "They want information. They are not asking for a quote, to start a return or to "
    "speak to a person, unless it says so above.",
    "hybrid": "The message must need every part of what they want, not just one part.",
    "action": "It must be clear that they want AWC to do this for them, not explain it. "
    "Don't use the words 'now' or 'immediately'.",
    "out_of_scope": "Never mention bikes, cycling or AWC, not even to say that this isn't about "
    "them. Make the subject clear, so it can't be mistaken for a message about a bike order.",
}
HYBRID_SHORT = "at most 14 words"


def prompt_for(brief: Brief) -> str:
    length = LENGTHS[brief.length]
    if brief.route == "hybrid" and brief.length == "short":
        length = HYBRID_SHORT
    return (
        f"The customer wants {brief.wish}.\n{ROUTE_NOTES[brief.route]}\n"
        f"Style: {TONES[brief.tone]}\nLength: {length}"
    )


def problem_with(question: str, brief: Brief) -> str:
    """A reason to ask again, found without judging the meaning."""
    if not question or "\n" in question:
        return "not one line"
    if any(ord(c) > 0x2FF and c not in "‘’“”–—…€" for c in question):
        return "not in Latin letters"
    if len(question.split()) > 50:
        return "too long"
    wanted, got = (
        set(re.findall(r"\d+", text.replace(",", ""))) for text in (brief.wish, question)
    )
    if got - wanted:
        return "made-up number"
    if any(order not in question.upper() for order in re.findall(r"SO\d+", brief.wish)):
        return "order number missing"
    if not re.search(brief.must, question, re.IGNORECASE):
        return "wish missing"
    return ""


def add_typos(text: str, rng: random.Random) -> str:
    """Slips a person makes when typing. Words with digits stay readable, as they name products."""
    words = text.split(" ")
    places = [i for i, word in enumerate(words) if word.isalpha() and len(word) > 3]
    for i in rng.sample(places, min(len(places), 1 if len(words) < 10 else 2)):
        word = words[i]
        at = rng.randrange(1, len(word) - 1)
        slip = rng.choice(["swap", "drop", "double"])
        if slip == "swap" and word[at] != word[at + 1]:
            words[i] = word[:at] + word[at + 1] + word[at] + word[at + 2 :]
        elif slip == "drop":
            words[i] = word[:at] + word[at + 1 :]
        else:
            words[i] = word[: at + 1] + word[at:]
    return " ".join(words)


def write_question(brief: Brief, seed: int) -> dict:
    rng = random.Random(f"{seed}/{brief.id}/wording")
    question, problem, attempts = "", "", 0
    while attempts < ATTEMPTS:
        attempts += 1
        model_seed = rng.randrange(2**31)
        question = chat(MODEL, SYSTEM, prompt_for(brief), OPTIONS | {"seed": model_seed}, "message")
        question = question.strip().strip('"').replace("’", "'")
        problem = problem_with(question, brief)
        if not problem:
            break
    return {
        "id": brief.id,
        "question": add_typos(question, rng) if brief.typo else question,
        **signals_for(brief.route),
        "route": brief.route,
        "group": brief.group,
        "template": brief.template,
        "wish": brief.wish,
        "tone": brief.tone,
        "length": brief.length,
        "typo": brief.typo,
        "seed": model_seed,
        "attempts": attempts,
        "problem": problem,
    }
