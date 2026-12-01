"""A provider that answers from a script, so a host can test its tools and workflows without a model."""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from pyharness.harness import ProviderReply

Step = "str | ProviderReply | BaseException | Callable[[Sequence, Sequence], object]"


class ScriptedProvider:
    """Each request takes the next step: a text, a ``ProviderReply``, an exception to raise, or a callable
    ``(messages, tools)`` (sync or async) returning one of the first two. ``requests`` records what was asked."""

    def __init__(self, steps: Iterable[Any]) -> None:
        self.steps = list(steps)
        self.requests: list[dict[str, Any]] = []

    async def reply(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> ProviderReply:
        self.requests.append({"messages": copy.deepcopy(list(messages)), "tools": [dict(tool)["name"] for tool in tools]})
        if len(self.requests) > len(self.steps):
            raise AssertionError(f"The script has {len(self.steps)} steps; request {len(self.requests)} has none")
        step = self.steps[len(self.requests) - 1]
        if callable(step):
            step = step(messages, tools)
            if inspect.isawaitable(step):
                step = await step
        if isinstance(step, BaseException):
            raise step
        return ProviderReply(step) if isinstance(step, str) else step
