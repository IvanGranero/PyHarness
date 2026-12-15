"""A conversation that continues across turns, is saved to a file, and is shrunk when it grows.

A transcript holds the full conversation: treat the file like any other sensitive application data.

    python examples/06_sessions_and_transcripts.py
"""

import tempfile
from pathlib import Path

from _model import run
from pyharness import Compaction, Session


async def main(model, pricing) -> None:
    with tempfile.TemporaryDirectory() as directory:
        transcript = Path(directory) / "chat.jsonl"
        compaction = Compaction(max_tokens=6_000, keep_turns=2)   # when history passes ~6k tokens, older turns shrink

        first = Session(model, [], system="You are brief.", pricing=pricing, transcript=transcript, compaction=compaction)
        print((await first.send("My name is Ada. Remember it.")).text)
        print((await first.send("What is 2 + 2?")).text)

        # Later, maybe in another process: the same file gives the same conversation back.
        second = Session(model, [], system="You are brief.", pricing=pricing, transcript=transcript, compaction=compaction)
        print(f"reloaded {len(second.history)} messages")
        print((await second.send("What is my name?")).text)


if __name__ == "__main__":
    run(main)
