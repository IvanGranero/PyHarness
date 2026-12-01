"""A conversation saved as JSON lines, so a session can be closed and resumed.

Each line is ``{"type": "message", "message": {...}}`` or ``{"type": "compaction", "messages": [...]}`` (the history that
replaced everything before it). Lines are only appended; the earlier turns stay in the file as a record.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class Transcript:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[dict[str, Any]]:
        """The history to continue from. A line cut off by a crash ends the history there; any other damage raises."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").split("\n")
        history: list[dict[str, Any]] = []
        for number, line in enumerate(lines, start=1):
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if number == len(lines):  # no newline after it: the last write did not finish
                    with self.path.open("r+b") as stream:
                        stream.truncate(len("\n".join(lines[:-1]).encode("utf-8")) + (1 if number > 1 else 0))
                    break
                raise ValueError(f"{self.path} line {number} is not a transcript record") from None
            if record.get("type") == "message":
                history.append(record["message"])
            elif record.get("type") == "compaction":
                history = list(record["messages"])
            else:
                raise ValueError(f"{self.path} line {number} has an unknown record type")
        return history

    def _write(self, records: Sequence[Mapping[str, Any]]) -> None:
        if not records:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write("".join(json.dumps(record, ensure_ascii=False, default=str) + "\n" for record in records))
            stream.flush()
            os.fsync(stream.fileno())

    def append(self, messages: Sequence[Mapping[str, Any]]) -> None:
        self._write([{"type": "message", "message": message} for message in messages])

    def compacted(self, messages: Sequence[Mapping[str, Any]]) -> None:
        self._write([{"type": "compaction", "messages": list(messages)}])
