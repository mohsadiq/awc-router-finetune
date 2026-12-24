import pytest

from awc_router_finetune.agent_code import RouteSignals
from awc_router_finetune.quote_rule import apply_quote_rule

DATABASE = RouteSignals(
    off_topic=False,
    wants_action=False,
    needs_database=True,
    needs_documents=True,
    sql_question="What is the price of a pump?",
    docs_query="bulk discount",
)
ACTION = RouteSignals(
    off_topic=False, wants_action=True, needs_database=False, needs_documents=False
)


@pytest.mark.parametrize(
    "question",
    [
        "Could I get a quote for 25 water bottles?",
        "Pleese prepaer a formal quote for our cylcing club, 40 caps",
        "quote for 6 pumps pls",
        "We'd like a quotation covering 15 mountain bikes.",
        "Would you quote us for 18 pairs of gloves?",
        "Send me your best quote on 50 inner tubes",
        "How much are 30 caps? Please send a quote to my manager.",
        "My school needs 20 vests, can you give me a price quote",
    ],
)
def test_a_request_for_a_quote_becomes_only_an_action(question):
    assert apply_quote_rule(question, DATABASE) == ACTION


@pytest.mark.parametrize(
    "question",
    [
        "How much would 25 water bottles cost?",
        "Is there a discount if I buy 40 caps?",
        "How do I get a quote?",
        "Do I need a quote to get the club discount?",
        "Can you tell me how long a quote for 10 bikes stays valid?",
        "Has my quote for 25 water bottles expired?",
        "Will you beat a quote from another shop?",
        "I don't need a quote, just the price of one pump.",
    ],
)
def test_other_messages_are_left_unchanged(question):
    assert apply_quote_rule(question, DATABASE) is DATABASE


def test_the_router_still_decides_what_is_off_topic():
    off_topic = RouteSignals(
        off_topic=True, wants_action=False, needs_database=False, needs_documents=False
    )
    assert apply_quote_rule("Can I get a quote for car insurance?", off_topic) is off_topic
