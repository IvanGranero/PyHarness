"""The smallest useful agent: one model, one tool, one question.

    export PYHARNESS_API_KEY=...   (and copy models.example.json to models.json)
    python examples/01_basic_agent.py
"""

from _model import run
from pyharness import Session, Tool


async def main(model, pricing) -> None:
    count_words = Tool(
        name="count_words",
        description="Count the words in a text.",
        parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        handler=lambda text: {"words": len(text.split())},   # the return value is shown to the model as JSON
    )
    session = Session(model, [count_words], pricing=pricing)
    result = await session.run("How many words are in 'a small example'? Use the tool.")
    print(result.text)
    print(f"tool calls: {[(call['name'], call['arguments']) for call in result.tool_calls]}")


if __name__ == "__main__":
    run(main)
