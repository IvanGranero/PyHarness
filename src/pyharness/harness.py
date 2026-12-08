"""Run conversations with a caller-supplied provider and tools on the caller's event loop.

A host supplies a ``Provider`` (the model side: it only answers a message list), the ``Tool`` objects it authorizes and
immutable ``Limits``. The session owns the rest: the ``AgentRuntime``, ``run_tool_loop`` and a private ``ToolRegistry``
(allow-list, argument guards, per-turn cache, output caps with a ``truncated`` marker), plus approval of mutating tools,
events, an optional transcript, optional compaction and optional ``LoopHooks``. It reads no configuration file, starts no event loop and owns no
provider connection: the caller's loop and provider are borrowed.

``run(prompt)`` is one isolated conversation. ``send(message)`` continues the session's own conversation. Both return an
``AgentRun``: await it for the ``RunResult``, iterate it for events, or use it as an async context manager.
"""

from __future__ import annotations

import copy
import inspect
import json
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pyharness import outcomes
from pyharness.context import SUMMARY_PREFIX, SUMMARY_PROMPT, Compaction, estimate_tokens, split_for_compaction
from pyharness.events import AgentRun, emit
from pyharness.runtime import AgentRuntime
from pyharness.tool_loop import LoopHooks, Reply, ToolCall, budget_notice, run_tool_loop
from pyharness.tool_registry import TRUNCATED_OUTPUT, ToolRegistry
from pyharness.transcript import Transcript


@dataclass(frozen=True)
class Limits:
    """Character limits count result text as delivered, including JSON escaping and truncation markers."""

    max_tool_calls: int = 8
    tool_output_chars: int = 24000
    conversation_tool_chars: int = 160000
    # Wall-clock seconds for one ``run`` or one ``send``. Checked before each request and each tool call: when it has
    # passed, the model is asked for its final answer from the results so far. ``None`` sets no limit.
    deadline_s: float | None = None

    def __post_init__(self) -> None:
        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be non-negative")
        if self.deadline_s is not None and self.deadline_s <= 0:
            raise ValueError("deadline_s must be a positive number of seconds")
        for name in ("tool_output_chars", "conversation_tool_chars"):
            if getattr(self, name) < len(TRUNCATED_OUTPUT):
                raise ValueError(f"{name} must fit the {len(TRUNCATED_OUTPUT)}-character truncation marker")


@dataclass(frozen=True)
class Tool:
    """One authorized tool. ``parameters`` is a JSON schema; string properties may declare ``maxLength``.

    ``mutating`` marks a tool that changes something outside the conversation: the session asks its ``approve`` callback
    before every call."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: Callable[..., Any]
    cacheable: bool = False
    mutating: bool = False


@dataclass(frozen=True)
class ProviderCall:
    id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class ProviderReply:
    text: str = ""
    calls: Sequence[ProviderCall] = ()
    usage: Mapping[str, Any] | None = None
    # Wire-format content a provider needs to see again verbatim (for example thinking blocks). JSON-compatible.
    content: Any = None


class Provider(Protocol):
    async def reply(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> ProviderReply:
        """Answer the conversation. ``tools`` is empty when the session asks for the final answer.

        A provider that streams reports each piece with ``pyharness.events.emit("text", text=...)`` and returns the whole
        text in the reply; otherwise the session reports the reply text itself."""


Approver = Callable[[str, Mapping[str, Any]], "bool | Awaitable[bool]"]


@dataclass
class RunResult:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    context_id: str = ""


class _Adapter:
    """The tool-loop adapter of a ``Provider``: keeps the message list and the wire-neutral round format."""

    def __init__(self, provider: Provider, messages: list[dict[str, Any]], tools: Sequence[Mapping[str, Any]]) -> None:
        self.provider, self.messages, self.tools = provider, messages, tools
        self.content: Any = None  # the last reply's provider content

    async def _ask(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> ProviderReply:
        emit("turn_start", messages=len(messages))
        response = await self.provider.reply(messages, tools)
        if response.text and not getattr(self.provider, "streams", False):
            emit("text", text=response.text)
        if response.usage:
            emit("usage", **dict(response.usage))
        self.content = response.content
        return response

    async def send(self, kwargs: Mapping[str, Any], remaining: int | None, ready: bool) -> ProviderReply:
        messages = list(self.messages)
        if remaining is not None:
            messages.append({"role": "user", "content": budget_notice(remaining, ready)})
        return await self._ask(messages, self.tools)

    def interpret(self, response: ProviderReply) -> Reply:
        calls = [ToolCall(call.id, call.name, dict(call.arguments), raw=call) for call in response.calls]
        return Reply(text=response.text or "", calls=calls, raw=response)

    def reject_reply(self) -> None:
        return None

    def assistant(self, text: str) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if self.content is not None:
            message["provider_content"] = self.content
        return message

    def append_round(self, reply: Reply, outputs: Sequence[str]) -> None:
        message = self.assistant(reply.text)
        message["tool_calls"] = [{"id": c.id, "name": c.name, "arguments": dict(c.arguments)} for c in reply.calls]
        if len(outputs) < len(reply.raw.calls if reply.raw is not None else reply.calls):
            message.pop("provider_content", None)  # it names calls that were not executed
        self.messages.append(message)
        for call, output in zip(reply.calls, outputs):
            self.messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": output})

    def append_feedback(self, reply: Reply, message: str) -> None:
        # ``correction`` marks a user message the user did not write: compaction does not count it as a new turn.
        self.messages.extend([self.assistant(reply.text), {"role": "user", "content": message, "correction": True}])

    async def finalize(self, notice: str) -> tuple[str, ProviderReply]:
        response = await self._ask([*self.messages, {"role": "user", "content": notice}], ())
        return response.text or "", response


class _HarnessLLM:
    """The ``llm`` object ``AgentRuntime`` calls: it runs the shared tool loop over one message list."""

    tracker = None

    def __init__(self, session: "Session", messages: list[dict[str, Any]], can_dispatch: Callable[[], bool]) -> None:
        self.session, self.messages, self.can_dispatch = session, messages, can_dispatch

    async def execute_task(self, *, context_id: str, tools: Sequence[Mapping[str, Any]], tool_handler: Callable[..., Any],
                           tool_trace: list[dict[str, Any]] | None = None, **_: Any) -> str:
        adapter = _Adapter(self.session.provider, self.messages, tools)
        actions: list[dict[str, Any]] = []

        async def invoke(name: str, arguments: Mapping[str, Any]) -> str:
            refusal = await self.session._refusal(name, arguments)
            emit("tool_start", name=name, arguments=dict(arguments))
            if refusal is None:
                result = tool_handler(name, dict(arguments))
                output = await result if inspect.isawaitable(result) else result
            else:
                output = json.dumps({"error": refusal, "executed": False})
            emit("tool_end", name=name, output=output)
            return output

        try:
            text, _, _ = await run_tool_loop(
                adapter, invoke=invoke, request_kwargs={}, round_kwargs=lambda effort: {},
                round_effort_rejected=lambda exc, effort, answered: False,
                max_tool_calls=self.session.limits.max_tool_calls, adaptive_budget=None, tool_actions=actions,
                can_dispatch=self.can_dispatch, hooks=self.session.hooks,
            )
        finally:
            if tool_trace is not None:
                tool_trace.extend(actions)
        self.messages.append(adapter.assistant(text))
        return text


def _string_length_guard(name: str, arguments: Mapping[str, Any], *, schemas: Mapping[str, Mapping[str, Any]]) -> None:
    properties = schemas.get(name, {}).get("properties", {})
    for key, value in arguments.items():
        maximum = properties.get(key, {}).get("maxLength")
        if maximum is not None and isinstance(value, str) and len(value) > maximum:
            raise ValueError(f"argument '{key}' is {len(value)} characters; the limit is {maximum}")


class Session:
    """One authorized tool set, one set of limits, one optional conversation."""

    def __init__(
        self,
        provider: Provider,
        tools: Sequence[Tool],
        limits: Limits = Limits(),
        *,
        system: str = "",
        approve: Approver | None = None,
        transcript: str | Path | None = None,
        compaction: Compaction | None = None,
        hooks: LoopHooks | None = None,
    ) -> None:
        self.provider = provider
        self.limits = copy.copy(limits)
        self.system = system
        self.approve = approve
        self.compaction = compaction
        self.hooks = hooks
        self._definitions = [{"name": t.name, "description": t.description, "parameters": copy.deepcopy(dict(t.parameters))}
                             for t in tools]
        self._handlers = {t.name: t.handler for t in tools}
        if len(self._handlers) != len(self._definitions):
            raise ValueError("Tool names must be unique within a session")
        self._cacheable = frozenset(t.name for t in tools if t.cacheable)
        self._mutating = frozenset(t.name for t in tools if t.mutating)
        if self._mutating and approve is None:
            raise ValueError(
                "These tools change things outside the conversation and need an approve callback: "
                + ", ".join(sorted(self._mutating))
            )
        self._transcript = Transcript(transcript) if transcript is not None else None
        self._history: list[dict[str, Any]] = self._transcript.load() if self._transcript else []
        self._sending = False

    @property
    def history(self) -> list[dict[str, Any]]:
        """A copy of the conversation ``send`` continues (without the system message)."""
        return copy.deepcopy(self._history)

    async def _refusal(self, name: str, arguments: Mapping[str, Any]) -> str | None:
        if name not in self._mutating:
            return None
        emit("approval_request", name=name, arguments=dict(arguments))
        decision = self.approve(name, copy.deepcopy(dict(arguments)))
        approved = await decision if inspect.isawaitable(decision) else decision
        emit("approval", name=name, approved=approved is True)
        return None if approved is True else f"The user did not approve this '{name}' call."

    async def _converse(self, messages: list[dict[str, Any]], label: str) -> RunResult:
        schemas = {d["name"]: d["parameters"] for d in self._definitions}
        registry = ToolRegistry(
            self._definitions, self._handlers,
            guards=[lambda name, arguments: _string_length_guard(name, arguments, schemas=schemas)],
            output_limits={"tool_output_chars": self.limits.tool_output_chars,
                           "conversation_tool_chars": self.limits.conversation_tool_chars},
        )
        registry.cacheable_tools = self._cacheable
        context_id = f"{label}-{uuid.uuid4().hex[:8]}"
        runtime = AgentRuntime(_HarnessLLM(self, messages, registry.can_dispatch), registry)
        trace: list[dict[str, Any]] = []
        with registry.evidence_session(), outcomes.deadline_scope(self.limits.deadline_s):
            text = await runtime.execute("harness", {}, context_id, tool_trace=trace)
        return RunResult(text=text, tool_calls=trace, context_id=context_id)

    def _system_messages(self) -> list[dict[str, Any]]:
        return [{"role": "system", "content": self.system}] if self.system else []

    def run(self, prompt: str, *, label: str = "session") -> AgentRun:
        """One isolated conversation. Cancellation propagates and always releases the conversation scope."""
        messages = [*self._system_messages(), {"role": "user", "content": prompt}]
        return AgentRun(lambda: self._converse(messages, label))

    async def _compact(self) -> None:
        if self.compaction is None or estimate_tokens(self._history) <= self.compaction.max_tokens:
            return
        keep = split_for_compaction(self._history, self.compaction.keep_turns)
        if keep == 0:
            return
        before = estimate_tokens(self._history)
        reply = await self.provider.reply(
            [*self._system_messages(), *self._history[:keep], {"role": "user", "content": SUMMARY_PROMPT}], ()
        )
        if not reply.text.strip():
            emit("compaction", compacted=False, reason="the provider returned no summary", tokens=before)
            return
        kept = self._history[keep:]
        summary = {"role": "user", "content": SUMMARY_PREFIX + reply.text}
        # Two user messages in a row are refused by some providers: acknowledge the summary.
        self._history = [summary, {"role": "assistant", "content": "Understood."}, *kept]
        if self._transcript:
            self._transcript.compacted(self._history)
        emit("compaction", compacted=True, removed=keep, tokens=before, tokens_after=estimate_tokens(self._history))

    def send(self, message: str, *, label: str = "session") -> AgentRun:
        """Continue this session's conversation. One message at a time.

        Whatever a failed or cancelled turn completed (the message and finished tool rounds) stays in the history."""
        if self._sending:
            raise RuntimeError("This session is still answering the previous message")
        self._sending = True

        async def turn() -> RunResult:
            await self._compact()
            system = self._system_messages()
            messages = [*system, *self._history, {"role": "user", "content": message}]
            start = len(system) + len(self._history)
            try:
                return await self._converse(messages, label)
            finally:
                added = messages[start:]
                self._history.extend(added)
                if self._transcript:
                    self._transcript.append(added)

        run = AgentRun(turn)
        run._task.add_done_callback(lambda _: setattr(self, "_sending", False))
        return run
