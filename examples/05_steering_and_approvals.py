"""Workspace tools with per-action approval, and steering a turn while it runs.

The agent works in a temporary directory. Reading it is allowed; changing a file asks you first.

    python examples/05_steering_and_approvals.py
"""

import tempfile
from pathlib import Path

from _model import run
from pyharness import Policy, Session
from pyharness.access import Access
from pyharness.tools.workspace import workspace_tools


def ask_on_the_terminal(request) -> bool:
    """``request.describe()`` is one line for the user, for example "Change: /tmp/x/notes.txt"."""
    return input(f"  {request.describe()}  allow? [y/N] ").strip().lower() == "y"


async def main(model, pricing, ask=ask_on_the_terminal) -> None:
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "todo.txt").write_text("buy milk\ncall the bank\n")
        # One Access per run: it remembers answers. The sandbox (when bubblewrap is installed) gives `bash` no network.
        tools = workspace_tools(directory, write=True, access=Access(ask=ask))
        # Access already asks, so the session need not ask a second time.
        session = Session(model, tools, Policy(ask_for=frozenset()), pricing=pricing)

        turn = session.send("Read todo.txt and write a tidy version to done.txt.")
        message = turn.steer("Keep the original order of the lines.")      # reaches the model before its next request
        result = await turn
        print(result.text)
        print(f"steering: {message.status} {message.reason}".rstrip())
        print("done.txt:", (Path(directory) / "done.txt").read_text() if (Path(directory) / "done.txt").exists() else "(not written)")


if __name__ == "__main__":
    run(main)
