"""A complete offline tool round with no ambient permissions."""

import asyncio

from pyharness import Session, Tool
from pyharness.providers.scripted import ScriptedCall, ScriptedModel, ScriptedReply


async def main() -> None:
    tool = Tool(
        name="count_words",
        description="Count words in the supplied text.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        handler=lambda text: {"words": len(text.split())},
    )
    model = ScriptedModel([
        ScriptedReply(calls=[ScriptedCall("1", "count_words", {"text": "a small example"})]),
        "The text has three words.",
    ])
    result = await Session(model, [tool]).run("Count the words.")
    assert '"words": 3' in result.tool_calls[0]["output"]
    print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
