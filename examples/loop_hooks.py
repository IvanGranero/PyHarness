"""Offline: a coding assistant may only say it is done after the tests have passed."""

import asyncio
import json

from pyharness import LoopHooks, ProviderCall, ProviderReply, Session, Tool
from pyharness.providers.scripted import ScriptedProvider


def tests_have_passed(text, tool_actions):
    """``None`` accepts the answer; a message sends the model back, in the same conversation."""
    runs = [json.loads(a["output"]) for a in tool_actions if a["name"] == "run_tests" and a["executed"]]
    if runs and runs[-1].get("passed"):
        return None
    return "The tests have not passed yet. Run them and fix any failure before you answer."


async def main() -> None:
    run_tests = Tool(
        name="run_tests",
        description="Run the project's test suite.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=lambda: {"passed": True},
    )
    provider = ScriptedProvider([
        "Done, I fixed the bug.",
        ProviderReply(calls=[ProviderCall("1", "run_tests", {})]),
        "Done, and the tests pass.",
    ])
    hooks = LoopHooks(
        validate_answer=tests_have_passed,
        finish_notice="No more tool calls. Say what you changed and what is still unverified.",
    )
    async with Session(provider, [run_tests], hooks=hooks).send("Fix the failing test.") as run:
        async for event in run:
            if event.kind == "answer_rejected":
                print("sent back:", event.data["message"])
        print((await run).text)


if __name__ == "__main__":
    asyncio.run(main())
