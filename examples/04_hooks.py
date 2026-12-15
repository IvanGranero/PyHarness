"""Hooks: check the model's answer before accepting it, and say what to do when the tool budget ends.

    python examples/04_hooks.py
"""

import json

from _model import run
from pyharness import LoopHooks, Session, Tool


def must_have_run_the_tests(answer, tool_actions):
    """Return None to accept the answer, or a message that is sent back to the model in the same conversation."""
    runs = [json.loads(a["output"]) for a in tool_actions if a["name"] == "run_tests" and a["executed"]]
    if runs and runs[-1].get("passed"):
        return None
    return "The tests have not passed yet. Run them and fix any failure before you answer."


async def main(model, pricing) -> None:
    run_tests = Tool("run_tests", "Run the project's test suite.",
                     {"type": "object", "properties": {}, "required": []},
                     lambda: {"passed": True})
    hooks = LoopHooks(
        validate_answer=must_have_run_the_tests,
        max_answer_repairs=2,   # after two corrections the next answer is returned as it is
        finish_notice="No more tool calls. Say what you changed and what is still unverified.",
    )
    session = Session(model, [run_tests], hooks=hooks, pricing=pricing)
    async with session.run("I fixed the bug in parser.py. Tell me when it is done.") as events:
        async for event in events:
            if event.kind == "answer_rejected":
                print("sent back to the model:", event.data["message"])
        print((await events).text)


if __name__ == "__main__":
    run(main)
