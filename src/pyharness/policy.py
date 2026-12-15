"""What one run may do and spend: the single guardrail input of a ``Session``.

``Policy`` bounds tool calls, tool output, wall-clock time, tokens and money, and says which tool effects need a person's
approval or are refused. Budgets are soft in one precise sense: they are checked before every model request and every tool
call, so the request that crosses a budget completes; after it the model is asked for its final answer from the results so
far (no further tool call), and the run records a ``budget_finalize`` degradation. Nothing is dropped silently.
"""

from __future__ import annotations

from dataclasses import dataclass

from pyharness.tool_registry import TRUNCATED_OUTPUT

# What a tool may do outside the conversation. ``read`` changes nothing.
EFFECTS = frozenset({"read", "write", "exec", "network", "destructive"})
APPROVAL_EFFECTS = frozenset({"write", "exec", "network", "destructive"})


__all__ = ["APPROVAL_EFFECTS", "EFFECTS", "Policy"]


@dataclass(frozen=True)
class Policy:
    """Character limits count result text as delivered, including JSON escaping and truncation markers.

    ``deadline_s`` is wall-clock seconds for one ``run`` or ``send``. ``max_total_tokens`` counts input plus output of
    every request of that run; ``max_usd`` needs the session's ``pricing``. ``ask_for`` lists the effects whose tools
    the session asks its ``approve`` callback about before every call; ``deny`` lists effects whose tools may not be
    registered at all (the session refuses to build). ``None`` sets no limit."""

    max_tool_calls: int = 8
    tool_output_chars: int = 24000
    conversation_tool_chars: int = 160000
    deadline_s: float | None = None
    max_total_tokens: int | None = None
    max_usd: float | None = None
    ask_for: frozenset[str] = APPROVAL_EFFECTS
    deny: frozenset[str] = frozenset()
    context_window: int | None = None
    context_fraction: float = 0.85

    def __post_init__(self) -> None:
        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be non-negative")
        if not 0 < self.context_fraction < 1:
            raise ValueError("context_fraction must be between 0 and 1")
        for name in ("deadline_s", "max_total_tokens", "max_usd", "context_window"):
            value = getattr(self, name)
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be a positive number")
        for name in ("tool_output_chars", "conversation_tool_chars"):
            if getattr(self, name) < len(TRUNCATED_OUTPUT):
                raise ValueError(f"{name} must fit the {len(TRUNCATED_OUTPUT)}-character truncation marker")
        for name in ("ask_for", "deny"):
            unknown = set(getattr(self, name)) - EFFECTS
            if unknown:
                raise ValueError(f"{name} names unknown effects: {', '.join(sorted(unknown))}")
