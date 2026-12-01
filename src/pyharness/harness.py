"""Run one scripted or live conversation through the agent runtime, tool loop and tool registry.

A host supplies a ``Provider`` (the model side: it only answers a message list), the ``Tool`` objects it authorizes and
immutable ``Limits``. ``Session.run`` owns the rest: the existing ``AgentRuntime``, ``run_tool_loop`` and a private
``ToolRegistry`` (allow-list, argument guards, per-session cache, output caps with a ``truncated`` marker). It reads no
configuration file, starts no event loop and owns no provider connection: the caller's loop and provider are borrowed.
"""

from __future__ import annotations

import copy
import inspect
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pyharness.runtime import AgentRuntime
from pyharness.tool_registry import TRUNCATED_OUTPUT, ToolRegistry
from pyharness.tool_loop import Reply, ToolCall, budget_notice, run_tool_loop


@dataclass(frozen=True)
class Limits:
    """Character limits count result text as delivered, including JSON escaping and truncation markers."""

    max_tool_calls: int = 8
    tool_output_chars: int = 24000
    conversation_tool_chars: int = 160000

    def __post_init__(self) -> None:
        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be non-negative")
        for name in ("tool_output_chars", "conversation_tool_chars"):
            if getattr(self, name) < len(TRUNCATED_OUTPUT):
                raise ValueError(f"{name} must fit the {len(TRUNCATED_OUTPUT)}-character truncation marker")


@dataclass(frozen=True)
class Tool:
    """One authorized tool. ``parameters`` is a JSON schema; string properties may declare ``maxLength``."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: Callable[..., Any]
    cacheable: bool = False


@dataclass(frozen=True)
class ProviderCall:
    id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class ProviderReply:
    text: str = ""
    calls: Sequence[ProviderCall] = ()


class Provider(Protocol):
    async def reply(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> ProviderReply:
        """Answer the conversation. ``tools`` is empty when the session asks for the final answer."""


@dataclass
class RunResult:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    context_id: str = ""


class _Adapter:
    """The tool-loop adapter of a ``Provider``: keeps the message list and the wire-neutral round format."""

    def __init__(self, provider: Provider, messages: list[dict[str, Any]], tools: Sequence[Mapping[str, Any]]) -> None:
        self.provider, self.messages, self.tools = provider, messages, tools

    async def send(self, kwargs: Mapping[str, Any], remaining: int | None, ready: bool) -> ProviderReply:
        messages = list(self.messages)
        if remaining is not None:
            messages.append({"role": "user", "content": budget_notice(remaining, ready)})
        return await self.provider.reply(messages, self.tools)

    def interpret(self, response: ProviderReply) -> Reply:
        calls = [ToolCall(call.id, call.name, dict(call.arguments), raw=call) for call in response.calls]
        return Reply(text=response.text or "", calls=calls, raw=response)

    def reject_reply(self) -> None:
        return None

    def append_round(self, reply: Reply, outputs: Sequence[str]) -> None:
        self.messages.append({"role": "assistant", "content": reply.text,
                              "tool_calls": [{"id": c.id, "name": c.name, "arguments": dict(c.arguments)} for c in reply.calls]})
        for call, output in zip(reply.calls, outputs):
            self.messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": output})

    async def finalize(self, notice: str) -> tuple[str, ProviderReply]:
        response = await self.provider.reply([*self.messages, {"role": "user", "content": notice}], ())
        return response.text or "", response


class _HarnessLLM:
    """The ``llm`` object ``AgentRuntime`` calls: it runs the shared tool loop against the session's provider."""

    tracker = None

    def __init__(self, provider: Provider, prompt: str, limits: Limits, can_dispatch: Callable[[], bool]) -> None:
        self.provider, self.prompt, self.limits, self.can_dispatch = provider, prompt, limits, can_dispatch

    async def execute_task(self, *, context_id: str, tools: Sequence[Mapping[str, Any]], tool_handler: Callable[..., Any],
                           tool_trace: list[dict[str, Any]] | None = None, **_: Any) -> str:
        adapter = _Adapter(self.provider, [{"role": "user", "content": self.prompt}], tools)
        actions: list[dict[str, Any]] = []

        async def invoke(name: str, arguments: Mapping[str, Any]) -> str:
            result = tool_handler(name, dict(arguments))
            return await result if inspect.isawaitable(result) else result

        try:
            text, _, _ = await run_tool_loop(
                adapter, invoke=invoke, request_kwargs={}, round_kwargs=lambda effort: {},
                round_effort_rejected=lambda exc, effort, answered: False,
                max_tool_calls=self.limits.max_tool_calls, adaptive_budget=None, tool_actions=actions,
                can_dispatch=self.can_dispatch,
            )
        finally:
            if tool_trace is not None:
                tool_trace.extend(actions)
        return text


def _string_length_guard(name: str, arguments: Mapping[str, Any], *, schemas: Mapping[str, Mapping[str, Any]]) -> None:
    properties = schemas.get(name, {}).get("properties", {})
    for key, value in arguments.items():
        maximum = properties.get(key, {}).get("maxLength")
        if maximum is not None and isinstance(value, str) and len(value) > maximum:
            raise ValueError(f"argument '{key}' is {len(value)} characters; the limit is {maximum}")


class Session:
    """One authorized tool set, one set of limits. Each ``run`` is an isolated conversation with its own cache and budget."""

    def __init__(self, provider: Provider, tools: Sequence[Tool], limits: Limits = Limits()) -> None:
        self.provider = provider
        self.limits = copy.copy(limits)
        self._definitions = [{"name": t.name, "description": t.description, "parameters": copy.deepcopy(dict(t.parameters))}
                       for t in tools]
        self._handlers = {t.name: t.handler for t in tools}
        if len(self._handlers) != len(self._definitions):
            raise ValueError("Tool names must be unique within a session")
        self._cacheable = frozenset(t.name for t in tools if t.cacheable)

    async def run(self, prompt: str, *, label: str = "session") -> RunResult:
        """Run one conversation. Cancellation propagates and always releases the conversation scope."""
        schemas = {d["name"]: d["parameters"] for d in self._definitions}
        registry = ToolRegistry(
            self._definitions, self._handlers,
            guards=[lambda name, arguments: _string_length_guard(name, arguments, schemas=schemas)],
            output_limits={"tool_output_chars": self.limits.tool_output_chars,
                           "conversation_tool_chars": self.limits.conversation_tool_chars},
        )
        registry.cacheable_tools = self._cacheable
        context_id = f"{label}-{uuid.uuid4().hex[:8]}"
        runtime = AgentRuntime(_HarnessLLM(self.provider, prompt, self.limits, registry.can_dispatch), registry)
        trace: list[dict[str, Any]] = []
        with registry.evidence_session():
            text = await runtime.execute("harness", {}, context_id, tool_trace=trace)
        return RunResult(text=text, tool_calls=trace, context_id=context_id)
