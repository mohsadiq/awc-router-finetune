"""One rule in code for router A+: a request for a quote is always an action."""

import re

from awc_router_finetune.agent_code import RouteSignals

# "send me a quote", "quote for 12 helmets", "please quote 12 helmets"
QUOTE_RE = re.compile(
    r"\b(?:get|have|send|give|provide|prepare|put together|make|do|need|want|like|request"
    r"|looking for)\b(?: \w+){0,3} (?:quotes?|quotation)\b"
    r"|\b(?:quotes?|quotation) (?:me|us|for|on|please)\b|\b(?:please|you) quote\b",
    re.IGNORECASE,
)
# "how do I get a quote", "do I need a quote", "my quote for 12 helmets", "I don't need a quote"
NOT_QUOTE_RE = re.compile(
    r"\b(?:how (?:do|can|to|long)|what do|do (?:i|we|you))\b[^.?!,]* quot"
    r"|\b(?:my|the|this|that|your|got|had|received)(?: an?)? quot|\bquot\w+ from\b"
    r"|(?:n['’]t|\bdont|\bnot|\bwithout)(?: \w+){0,3} quot",
    re.IGNORECASE,
)


def apply_quote_rule(question: str, s: RouteSignals) -> RouteSignals:
    """Turn a request for a quote into an action, and leave everything else unchanged."""
    # The rule can't tell a bike quote from a car insurance quote, so off_topic wins.
    if s.off_topic or not QUOTE_RE.search(question) or NOT_QUOTE_RE.search(question):
        return s
    return RouteSignals(
        off_topic=False, wants_action=True, needs_database=False, needs_documents=False
    )
