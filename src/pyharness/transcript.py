"""A conversation saved as JSON lines, so a session can be closed and resumed.

Each line is ``{"type": "message", "message": {...}}`` or ``{"type": "compaction", "messages": [...]}`` (the history that
replaced everything before it). Lines are only appended; the earlier turns stay in the file as a record.

A turn that calls tools also records its progress, so a crash does not lose it: ``turn_start`` (the prompt) and ``calls``
before the first tool call is dispatched, ``calls`` before each later one, ``results`` as each finishes, and ``turn_end``
after the turn's messages. A turn without tool calls writes its messages only. Loading a turn that has no
``turn_end`` restores its finished tool rounds, answers each call that was still running as ``interrupted`` and writes
that as one ``turn_restored`` record. Nothing is run again.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

INTERRUPTED_OUTPUT = json.dumps({
    "status": "interrupted", "executed": "unknown",
    "error": "The session stopped while this call ran; it may or may not have taken effect. Check before repeating it.",
})


def _restore(turn: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The messages of an unfinished turn, and the calls in it that have no recorded result."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": turn["message"]}]
    interrupted: list[dict[str, Any]] = []
    for number, calls in turn["rounds"].items():
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": str(call["id"]), "name": call["name"], "arguments": call["arguments"]} for call in calls]})
        for call in calls:
            output = turn["results"].get((number, str(call["id"])))
            if output is None:
                output = INTERRUPTED_OUTPUT
                interrupted.append({"id": str(call["id"]), "name": call["name"], "arguments": call["arguments"]})
            messages.append({"role": "tool", "tool_call_id": str(call["id"]), "name": call["name"], "content": output})
    return messages, interrupted


class Transcript:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.interrupted: list[dict[str, Any]] = []  # calls the last ``load`` found running when the process stopped
        self._unstarted: dict[str, str] = {}  # turn -> prompt, until its first tool call makes it worth recording
        self._started: set[str] = set()

    def load(self) -> list[dict[str, Any]]:
        """The history to continue from. A line cut off by a crash ends the history there; any other damage raises."""
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").split("\n")
        history: list[dict[str, Any]] = []
        turn: dict[str, Any] | None = None  # a turn without its ``turn_end`` yet
        self.interrupted = []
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
            kind = record.get("type")
            if kind == "message":
                (turn["messages"] if turn else history).append(record["message"])
            elif kind == "compaction":
                history, turn = list(record["messages"]), None
            elif kind == "turn_start":
                if turn:
                    history.extend(_restore(turn)[0])
                turn = {"id": record["turn"], "message": record["message"], "rounds": {}, "results": {}, "messages": []}
            elif kind in ("calls", "results", "turn_end", "turn_restored"):
                if turn is None or record["turn"] != turn["id"]:
                    continue
                if kind == "calls":
                    turn["rounds"].setdefault(record["round"], []).extend(record["calls"])
                elif kind == "results":
                    for result in record["results"]:
                        turn["results"][record["round"], str(result["id"])] = result["output"]
                else:
                    history.extend(turn["messages"] if kind == "turn_end" else record["messages"])
                    turn = None
            else:
                raise ValueError(f"{self.path} line {number} has an unknown record type")
        if turn:
            messages, self.interrupted = _restore(turn)
            history.extend(messages)
            self._write([{"type": "turn_restored", "turn": turn["id"], "messages": messages}])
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

    def begin(self, turn: str, message: str) -> None:
        self._unstarted[turn] = message

    def progress(self, turn: str, event: Mapping[str, Any]) -> None:
        """One ``LoopHooks.round_listener`` event of the turn."""
        records: list[Mapping[str, Any]] = [{**event, "turn": turn}]
        if turn not in self._started:
            records.insert(0, {"type": "turn_start", "turn": turn, "message": self._unstarted[turn]})
        self._write(records)
        self._started.add(turn)

    def end(self, turn: str, messages: Sequence[Mapping[str, Any]]) -> None:
        closing = [{"type": "turn_end", "turn": turn}] if turn in self._started else []
        self._write([*({"type": "message", "message": message} for message in messages), *closing])
        self._unstarted.pop(turn, None)
        self._started.discard(turn)

    def compacted(self, messages: Sequence[Mapping[str, Any]]) -> None:
        self._write([{"type": "compaction", "messages": list(messages)}])
