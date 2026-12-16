"""Your own tool on the sandboxed command runner: ``python``, which takes code and needs no shell quoting.

``command_tool`` gives it what ``bash`` has: the sandbox where the system offers one (no network, read-only workspace),
a time limit and an output limit, and approval of every call where there is no sandbox (Windows, macOS). The code runs
with the interpreter of this process, so it can import what your application can.

    python examples/07_python_tool.py
"""

import tempfile
from pathlib import Path

from _model import run
from pyharness import Policy, Session, Tool
from pyharness.sandbox import Sandbox
from pyharness.tools.workspace import Command, command_tool


def python_tool(root: str) -> Tool:
    sandbox = Sandbox.detect(read_roots=[root])

    def build(code: str) -> Command:
        # ``-`` reads the program from stdin. The target is what an approval shows, so it holds the whole program.
        return Command([sandbox.python_path, "-"], target=f"python: {code}", stdin=code.encode())

    parameters = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}
    return command_tool("python", "Run Python code in the workspace directory and get what it prints.", parameters,
                        build, root, sandbox=sandbox)


def approve_on_the_terminal(name: str, arguments: dict) -> bool:
    """Asked only where there is no sandbox."""
    return input(f"  {name}:\n{arguments.get('code', arguments)}\n  allow? [y/N] ").strip().lower() == "y"


async def main(model, pricing, approve=approve_on_the_terminal) -> None:
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "sales.csv").write_text("item,amount\napple,3\npear,4\n")
        session = Session(model, [python_tool(directory)], Policy(max_tool_calls=6), pricing=pricing, approve=approve)
        result = await session.run("What is the total amount in sales.csv? Use Python.")
        print(result.text)


if __name__ == "__main__":
    run(main)
