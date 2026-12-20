"""Bounding a run: tool rounds, time, tokens and money. Watch the events to see what it spent.

    python examples/03_budgets_and_limits.py
"""

from _model import run
from pyharness import Policy, Session, Tool

COUNT = Tool("count_words", "Count the words in a text.",
             {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
             lambda text: {"words": len(text.split())})


async def main(model, pricing) -> None:
    policy = Policy(
        max_tool_calls=3,         # at most three replies with tool calls
        deadline_s=60,            # wall-clock seconds for this run
        max_total_tokens=20_000,  # input + output tokens of all requests
        max_usd=0.05,             # needs the session's pricing (from models.json)
    )
    session = Session(model, [COUNT], policy, pricing=pricing)
    spent = 0
    async with session.run("Count the words of each of these, one call each: 'a b', 'a b c', 'a', 'a b c d', 'a b c d e'.") as events:
        async for event in events:
            if event.kind == "usage":
                spent += event.data.get("input_tokens", 0) + event.data.get("output_tokens", 0)
            elif event.kind in ("tool_start", "tool_end"):
                print(f"  {event.kind}: {event.data.get('name')}")
        result = await events
    # When a limit is reached no further tool runs and the model is asked for its final answer from what it has.
    print(result.text)
    print(f"tool calls made: {len(result.tool_calls)} (limit {policy.max_tool_calls} rounds); tokens used: {spent}")


if __name__ == "__main__":
    run(main)
