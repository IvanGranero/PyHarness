"""Writing tools: async handlers, argument limits, side effects that need approval, and failing tools.

    python examples/02_custom_tool.py
"""

import asyncio

from _model import run
from pyharness import Policy, Session, Tool

NOTES: list[str] = []


async def lookup_price(sku: str) -> dict:
    """An async handler. Returning a dict, list, str or number is fine; it reaches the model as JSON."""
    await asyncio.sleep(0)        # a real tool would call your database or service here
    prices = {"apple": 0.5, "pear": 0.7}
    if sku not in prices:
        raise KeyError(f"unknown sku {sku!r}")   # an exception is not fatal: the model is told and can recover
    return {"sku": sku, "usd": prices[sku]}


def save_note(text: str) -> dict:
    NOTES.append(text)
    return {"saved": len(NOTES)}


TOOLS = [
    Tool("lookup_price", "Look up the price of a product by sku.",
         {"type": "object", "properties": {"sku": {"type": "string", "maxLength": 32}}, "required": ["sku"]},
         lookup_price),
    # effects={"write"}: the session refuses to start without an `approve` callback, and calls it before every use.
    Tool("save_note", "Save a short note.",
         {"type": "object", "properties": {"text": {"type": "string", "maxLength": 200}}, "required": ["text"]},
         save_note, effects=frozenset({"write"})),
]


def approve(name: str, arguments: dict) -> bool:
    """Called before every tool whose effects are in ``Policy.ask_for``. Return True to allow it (may be async)."""
    print(f"  approval asked for {name}({arguments}) -> allowed")
    return True


async def main(model, pricing) -> None:
    session = Session(model, TOOLS, Policy(max_tool_calls=6), pricing=pricing, approve=approve)
    result = await session.run("What do an apple and a banana cost? Save a note with the total of what you could find.")
    print(result.text)
    print("notes:", NOTES)


if __name__ == "__main__":
    run(main)
