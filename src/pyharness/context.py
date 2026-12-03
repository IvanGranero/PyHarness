"""Keep a multi-turn conversation inside the model's context window.

Before a turn, when the estimated size of the history passes ``max_tokens``, the turns older than the last
``keep_turns`` are replaced by one summary the provider writes. The kept turns stay verbatim. The session records the
replacement in its transcript and reports a ``compaction`` event. A history that cannot be summarized is left as it is.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pyharness.capabilities import CHARS_PER_TOKEN

SUMMARY_PROMPT = (
    "Summarize the conversation above for your own later reference: the goal, decisions, facts established (with file "
    "paths and values), unfinished work and open questions. Return only the summary."
)
SUMMARY_PREFIX = "Summary of the earlier conversation:\n"


@dataclass(frozen=True)
class Compaction:
    max_tokens: int
    keep_turns: int = 2

    def __post_init__(self) -> None:
        if self.max_tokens <= 0 or self.keep_turns < 0:
            raise ValueError("max_tokens must be positive and keep_turns non-negative")


def estimate_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """A rough size from the serialized characters; providers report exact usage only after a request."""
    return sum(len(json.dumps(message, ensure_ascii=False, default=str)) for message in messages) // CHARS_PER_TOKEN


def split_for_compaction(history: Sequence[dict[str, Any]], keep_turns: int) -> int:
    """Index where the kept turns start. A turn starts at a user message, so a tool call is never split from its result.
    A correction requested by the host (``correction``) belongs to the turn it corrects."""
    starts = [index for index, message in enumerate(history)
              if message.get("role") == "user" and not message.get("correction")]
    if keep_turns == 0:
        return len(history)
    return starts[-keep_turns] if len(starts) > keep_turns else 0
