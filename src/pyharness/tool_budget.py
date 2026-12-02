"""Adaptive tool-call budget for LLM agent loops (audit follow-up, 2026-10-12).

Problem this solves: a fixed `max_tool_calls` ceiling
is necessary for cost control, but it also means any finding that genuinely
needs one more cross-file hop than the budget allows is silently missed. Simply removing the ceiling trades that for the opposite
failure: nothing stops an agent from looping on near-identical tool calls forever.

This budget keeps a *soft* starting ceiling (cost stays bounded in the common case) but
allows it to grow, up to a *hard* ceiling, only while the agent's calls keep surfacing
information it has not already seen (same tool+arguments producing the same output is
not new information). The moment a round produces zero new information, it finalizes
immediately -- even if calls remain in the budget -- instead of waiting to exhaust it.
This is the loop-safety property: the agent cannot both extend the budget indefinitely
and make no progress, because extension requires novelty and stagnation force-ends the
loop regardless of remaining budget.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

Decision = Literal["continue", "finalize"]


def _signature(tool_name: str, arguments: Any) -> str:
    try:
        canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError):
        canonical = str(arguments)
    return f"{tool_name}::{canonical}"


def _output_hash(output: Any) -> str:
    text = output if isinstance(output, str) else json.dumps(output, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


@dataclass
class AdaptiveToolBudget:
    """Tracks whether an agent's tool calls keep producing new evidence.

    `max_calls` starts at `base_max_calls` and may grow (by `extension_increment`,
    capped at `hard_max_calls`) each time a full round at the current ceiling produced
    at least one call whose (tool, arguments, output) triple was not seen before in
    this run. A round that produces zero new information finalizes the loop
    immediately via `decide`, regardless of how much budget remains.
    """

    base_max_calls: int
    hard_max_calls: int | None = None
    extension_increment: int = 2
    max_calls: int = field(init=False)
    _seen: set[str] = field(default_factory=set, init=False)
    _last_round_had_calls: bool = field(default=False, init=False)
    _last_round_was_stagnant: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.base_max_calls = max(1, int(self.base_max_calls))
        self.hard_max_calls = (
            max(self.base_max_calls, int(self.hard_max_calls))
            if self.hard_max_calls is not None
            else self.base_max_calls * 2
        )
        self.extension_increment = max(1, int(self.extension_increment))
        self.max_calls = self.base_max_calls

    def record_round(self, executed_calls: list[tuple[str, Any, Any]]) -> dict[str, int]:
        """Record one round's executed (tool_name, arguments, output) triples.

        Returns {"novel": n, "duplicate": n}. A call is "novel" the first time its
        exact (tool, arguments) -> output combination is observed; identical repeats
        (the agent re-running the same query and getting the same answer) count as
        "duplicate" and contribute no new information.
        """
        novel = 0
        duplicate = 0
        for tool_name, arguments, output in executed_calls:
            key = f"{_signature(tool_name, arguments)}::{_output_hash(output)}"
            if key in self._seen:
                duplicate += 1
            else:
                novel += 1
                self._seen.add(key)
        self._last_round_had_calls = bool(executed_calls)
        self._last_round_was_stagnant = bool(executed_calls) and novel == 0
        return {"novel": novel, "duplicate": duplicate}

    def decide(self, calls_used: int) -> Decision:
        """Decide whether the loop may continue after the just-recorded round.

        Call this once per round, after `record_round`, regardless of whether the
        budget is exhausted -- stagnation can force an early finalize even with
        remaining budget.
        """
        if self._last_round_was_stagnant:
            return "finalize"
        if calls_used < self.max_calls:
            return "continue"
        if self.max_calls >= self.hard_max_calls:
            return "finalize"
        # Budget reached but the last round was productive: grow the ceiling.
        self.max_calls = min(self.hard_max_calls, self.max_calls + self.extension_increment)
        return "continue"

    def remaining(self, calls_used: int) -> int:
        return max(0, self.max_calls - calls_used)

    @property
    def last_round_was_stagnant(self) -> bool:
        """True when the most recently recorded round had calls but produced zero new
        (tool, arguments, output) information. Exposed so a caller that needs to
        distinguish *why* `decide` returned "finalize" (stagnation vs. hard-ceiling
        reached while still productive) can build an accurate message instead of a
        generic one -- e.g. the exploit loop (packages/validation/src/codeanalyzer_validation/orchestrator.py)
        reports a distinct "repeated identical payload/response" rationale only when
        this is True."""
        return self._last_round_was_stagnant
