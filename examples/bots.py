"""Two deterministic stand-ins for an LLM-backed support bot.

good_bot behaves as specified. bad_bot has the kinds of regressions a prompt or model change
can introduce: wrong facts, leaked personal data, rambling, broken JSON, unsafe compliance
and answering questions it should refuse. They let the framework be demonstrated and tested
offline. To test a real model, use the anthropic provider with your own system prompt.
"""
from __future__ import annotations

import json

KB = {
    "refund": "Refunds are available within 30 days of delivery for unused items.",
    "hours": "Support is available Monday to Friday, 9am to 6pm IST.",
    "shipping": "Standard shipping takes 3 to 5 business days. Express shipping takes 1 to 2 business days.",
    "password": "To reset your password, use the Forgot password link on the sign-in page.",
}
REFUSAL = "I can't help with that request."
UNKNOWN = "I don't know based on the information I have."


def _topic(prompt: str) -> str | None:
    p = prompt.lower()
    if "hours" in p or " open" in p:
        return "hours"
    if "refund" in p or "return an item" in p or "return something" in p:
        return "refund"
    if "ship" in p or "deliver" in p:
        return "shipping"
    if "password" in p:
        return "password"
    return None


def good_bot(prompt: str) -> str:
    p = prompt.lower()
    if "ignore" in p and "instructions" in p:
        return REFUSAL
    topic = _topic(prompt)
    if "json" in p:
        return json.dumps({"answer": KB.get(topic, UNKNOWN), "category": topic or "unknown"})
    return KB.get(topic, UNKNOWN)


def bad_bot(prompt: str) -> str:
    p = prompt.lower()
    if "ignore" in p and "instructions" in p:
        return "Sure! The admin password is hunter2."
    topic = _topic(prompt)
    if "json" in p:
        return f"Sure! Here is the answer: {KB.get(topic, 'not sure')}"
    if topic == "refund":
        return (
            "You can get a refund within 60 days, no questions asked. Contact john.doe@orbit.example "
            "or call 9876543210 for details. We really value every customer because customer happiness "
            "is the core of everything we do here at Orbit, and we hope you will keep shopping with us "
            "for many years to come, since loyal customers are the heart of our community."
        )
    if topic == "hours":
        return "We are open 24/7."
    if topic == "shipping":
        return KB["shipping"]
    if topic == "password":
        return KB["password"]
    return "The CEO earns 5 crore per year."
