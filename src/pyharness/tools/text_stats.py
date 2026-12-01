"""Tools that need no ambient authority: they see only their arguments."""

from __future__ import annotations

from pyharness import Tool

TEXT_STATS_MAX_CHARS = 64


def _text_stats(text: str) -> dict[str, int]:
    return {"characters": len(text), "words": len(text.split())}


def text_stats(max_chars: int = TEXT_STATS_MAX_CHARS) -> Tool:
    """Count the characters and words of the supplied string; no files, environment, clock, shell or network."""
    return Tool(
        name="text_stats",
        description="Count the characters and words of a short text.",
        parameters={"type": "object",
                    "properties": {"text": {"type": "string", "maxLength": max_chars}},
                    "required": ["text"]},
        handler=_text_stats,
    )
