"""Keep a multi-turn conversation inside the model's context window.

Before a turn, when the size of the history passes ``max_tokens``, the turns older than the last ``keep_turns`` are made
smaller in two tiers. Tier 1 is free and deterministic: old tool outputs become a short digest (the first characters and
the original length). If that is enough, no model is asked. Tier 2 replaces the old turns with one structured summary the
model writes. The kept turns stay verbatim, as do the system prompt and the task's tools (they are not history). The
session records the replacement in its transcript and reports a ``compaction`` event with its tier. When the summary
cannot be written, tier 1 stands: a history is never left to grow past the limit unchanged.

The size is the larger of a character estimate and the last request's measured tokens plus an estimate for what was added
since (the measurement also counts the tool schemas and the system prompt).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pyharness.capabilities import CHARS_PER_TOKEN

SUMMARY_PROMPT = (
    "Summarize the conversation above for your own later reference, in these sections: Goal; Facts established (keep "
    "file paths, identifiers, line numbers and values exactly as written); Decisions; Unfinished work and open "
    "questions. Return only the summary."
)
DIGEST_CHARS = 200  # a tool output at or below twice this size is kept whole
SUMMARY_PREFIX = "Summary of the earlier conversation:\n"


@dataclass(frozen=True)
class Compaction:
    """``summarizer`` is the ``Model`` that writes the tier 2 summary (a host passes a catalog task so the summary has its
    own tier, audit record and usage); ``None`` uses the session's own model. ``prompt`` is the request sent to it."""

    max_tokens: int
    keep_turns: int = 2
    summarizer: Any = None
    prompt: str = SUMMARY_PROMPT

    def __post_init__(self) -> None:
        if self.max_tokens <= 0 or self.keep_turns < 0:
            raise ValueError("max_tokens must be positive and keep_turns non-negative")

    @classmethod
    def for_window(cls, context_window: int, fraction: float = 0.7, keep_turns: int = 2) -> "Compaction":
        """Compact when the history passes ``fraction`` of the model's context window (tokens)."""
        if not 0 < fraction < 1:
            raise ValueError("fraction must be between 0 and 1")
        return cls(max(1, int(context_window * fraction)), keep_turns)


def estimate_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """A rough size from the serialized characters; providers report exact usage only after a request."""
    return sum(len(json.dumps(message, ensure_ascii=False, default=str)) for message in messages) // CHARS_PER_TOKEN


def split_for_compaction(history: Sequence[dict[str, Any]], keep_turns: int) -> int:
    """Index where the kept turns start. A turn starts at a user message, so a tool call is never split from its result.
    A correction requested by the host (``correction``) and a message the user sent while a turn ran (``steering``)
    belong to that turn."""
    starts = [index for index, message in enumerate(history)
              if message.get("role") == "user" and not (message.get("correction") or message.get("steering"))]
    if keep_turns == 0:
        return len(history)
    return starts[-keep_turns] if len(starts) > keep_turns else 0


def digest_tool_outputs(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Tier 1: the same messages with each long tool output replaced by a digest, so the model still sees which call was
    made and how large its answer was. The digest is marked, so it is never mistaken for the output."""
    digested = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "tool" and isinstance(content, str) and len(content) > 2 * DIGEST_CHARS:
            message = {**message, "content": json.dumps({
                "digest": content[:DIGEST_CHARS], "original_chars": len(content), "omitted": True})}
        digested.append(dict(message))
    return digested
