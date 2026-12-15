"""OFFLINE: no model, no key, no network. Unit-test your tools, policy and hooks with a scripted model.

``ScriptedModel`` replays the replies you write through the same tool loop a real model uses, so limits, approvals,
deadlines and answer validation behave as in production.

    python examples/offline_testing_with_scripted_model.py
"""

import asyncio

from pyharness import LoopHooks, Policy, Session, Tool
from pyharness.testing import ScriptedCall, ScriptedModel, ScriptedReply


async def main() -> None:
    count_words = Tool("count_words", "Count the words in a text.",
                       {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                       lambda text: {"words": len(text.split())})
    model = ScriptedModel([
        ScriptedReply(calls=[ScriptedCall("1", "count_words", {"text": "a small example"})]),   # the model calls a tool
        "Three words.",                                                                          # then answers
    ])
    result = await Session(model, [count_words], Policy(max_tool_calls=2)).run("Count the words.")
    assert '"words": 3' in result.tool_calls[0]["output"]
    print(result.text)

    # A hook that rejects the first answer: the scripted model is sent back and answers again.
    # (Answers are validated only in sessions that have tools.)
    model = ScriptedModel(["Done.", "Done, and the tests pass."])
    hooks = LoopHooks(validate_answer=lambda text, actions: None if "pass" in text else "Say whether the tests pass.")
    result = await Session(model, [count_words], hooks=hooks).run("Finish up.")
    assert result.text == "Done, and the tests pass."
    print(result.text)


if __name__ == "__main__":
    asyncio.run(main())
