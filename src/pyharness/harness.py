"""Run conversations with a caller-supplied provider and tools on the caller's event loop.

A host supplies a ``Model`` (``LLMClient`` for a real provider, ``ScriptedModel`` for tests; both run the one tool loop
of ``pyharness.tool_loop``), the ``Tool`` objects it authorizes and immutable ``Limits``. The session owns the rest: a private
``ToolRegistry`` (allow-list, argument guards, per-turn cache, output caps with a ``truncated`` marker), approval of
mutating tools, events, an optional transcript, optional compaction and optional ``LoopHooks``. It reads no configuration
file, starts no event loop and owns no model connection: the caller's loop and model are borrowed.

``run(prompt)`` is one isolated conversation. ``send(message)`` continues the session's own conversation. Both return an
``AgentRun``: await it for the ``RunResult``, iterate it for events, or use it as an async context manager.
"""

from __future__ import annotations

import copy
import inspect
import json
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from pyharness import outcomes
from pyharness.tool_dispatch import ToolHandler, invoke_tool_handler
from pyharness.context import SUMMARY_PREFIX, SUMMARY_PROMPT, Compaction, estimate_tokens, split_for_compaction
from pyharness.events import AgentRun, emit
from pyharness.tool_history import HistoryRecord
from pyharness.tool_loop import LoopHooks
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


class Model(Protocol):
    """The model side of a session. ``LLMClient`` and ``ScriptedModel`` implement it.

    One call is one turn: the model sees ``preloaded_history`` (neutral records), ``user_prompt`` and the tools, runs
    the tool loop (calling ``tool_handler``; ``can_dispatch`` is asked before every call) and returns the final text and
    usage. ``model_settings`` carries ``max_tool_calls`` and ``deadline_s`` plus whatever the model understands. Executed
    calls are appended to ``tool_trace`` also when the turn fails or is cancelled."""

    async def generate_chat(
        self, system_prompt: str, user_prompt: str, model_settings: Mapping[str, Any] | None = None,
        context_id: str | None = None, tools: Sequence[Mapping[str, Any]] | None = None,
        tool_handler: ToolHandler | None = None, audit_metadata: Mapping[str, Any] | None = None,
        preloaded_history: Sequence[HistoryRecord] | None = None, request_usage_callback: Callable[..., Any] | None = None,
        tool_trace: list[dict[str, Any]] | None = None, hooks: LoopHooks | None = None,
        can_dispatch: Callable[[], bool] | None = None,
    ) -> tuple[str, Mapping[str, Any]]: ...


Approver = Callable[[str, Mapping[str, Any]], bool | Awaitable[bool]]


@dataclass
class RunResult:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    context_id: str = ""


def _records(messages: Sequence[Mapping[str, Any]]) -> list[HistoryRecord]:
    """Session messages as the neutral history records a model serializes into its own wire format."""
    records: list[HistoryRecord] = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            records.append({"kind": "tool_result", "id": str(message["tool_call_id"]), "content": message["content"]})
            continue
        if message.get("content"):
            records.append({"kind": "message", "role": role, "content": message["content"]})
        records.extend({"kind": "tool_call", "id": str(call["id"]), "name": call["name"], "arguments": dict(call["arguments"])}
                       for call in message.get("tool_calls") or ())
    return records


def _turn_messages(prompt: str, trace: Sequence[Mapping[str, Any]], text: str | None,
                   corrections: Sequence[tuple[str, str]] = ()) -> list[dict[str, Any]]:
    """What a turn adds to the conversation: the prompt, each executed tool round, the answers the host's validator sent
    back with its correction, and the answer (when there is one). A call that was skipped (budget or deadline) was never
    part of the conversation and is left out. ``correction`` marks a user message the user did not write: compaction does
    not count it as a new turn."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    rounds: dict[Any, list[Mapping[str, Any]]] = {}
    for action in trace:
        if action.get("executed", True) and action.get("output") is not None:
            rounds.setdefault(action.get("turn", 0), []).append(action)
    for actions in rounds.values():
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": str(a["id"]), "name": a["name"], "arguments": dict(a["arguments"])} for a in actions]})
        messages.extend({"role": "tool", "tool_call_id": str(a["id"]), "name": a["name"], "content": a["output"]}
                        for a in actions)
    for answer, problem in corrections:
        messages.extend([{"role": "assistant", "content": answer}, {"role": "user", "content": problem, "correction": True}])
    if text is not None:
        messages.append({"role": "assistant", "content": text})
    return messages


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
        model: Model,
        tools: Sequence[Tool],
        limits: Limits = Limits(),
        *,
        system: str = "",
        settings: Mapping[str, Any] | None = None,
        approve: Approver | None = None,
        transcript: str | Path | None = None,
        compaction: Compaction | None = None,
        hooks: LoopHooks | None = None,
    ) -> None:
        self.model = model
        self.limits = copy.copy(limits)
        self.system = system
        self.settings = dict(settings or {})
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

    async def _converse(self, prior: Sequence[Mapping[str, Any]], prompt: str, label: str) -> tuple[RunResult, list[dict[str, Any]]]:
        """One turn over ``prior``. Returns the result and what the turn adds to the conversation, which is kept also
        when the turn fails (it then rides on the raised exception as ``added``)."""
        schemas = {d["name"]: d["parameters"] for d in self._definitions}
        registry = ToolRegistry(
            self._definitions, self._handlers,
            guards=[lambda name, arguments: _string_length_guard(name, arguments, schemas=schemas)],
            output_limits={"tool_output_chars": self.limits.tool_output_chars,
                           "conversation_tool_chars": self.limits.conversation_tool_chars},
        )
        registry.cacheable_tools = self._cacheable
        context_id = f"{label}-{uuid.uuid4().hex[:8]}"
        trace: list[dict[str, Any]] = []

        async def handler(name: str, arguments: Mapping[str, Any]) -> str:
            refusal = await self._refusal(name, arguments)
            emit("tool_start", name=name, arguments=dict(arguments))
            if refusal is None:
                output = await invoke_tool_handler(registry.call, name, dict(arguments))
            else:
                output = json.dumps({"error": refusal, "executed": False})
            emit("tool_end", name=name, output=output)
            return output

        corrections: list[tuple[str, str]] = []
        hooks = self.hooks
        if hooks is not None and hooks.validate_answer is not None:
            validate = hooks.validate_answer

            async def recording(answer: str, actions: Sequence[Mapping[str, Any]]) -> str | None:
                problem = validate(answer, actions)
                problem = await problem if inspect.isawaitable(problem) else problem
                if isinstance(problem, str) and problem:
                    corrections.append((answer, problem))
                return problem

            hooks = replace(hooks, validate_answer=recording)
        settings = {**self.settings, "max_tool_calls": self.limits.max_tool_calls}
        if self.limits.deadline_s is not None:
            settings["deadline_s"] = self.limits.deadline_s
        emit("turn_start", messages=len(prior) + 1)
        text: str | None = None
        try:
            with registry.evidence_session(), outcomes.track_context(context_id):
                text, usage = await self.model.generate_chat(
                    self.system, prompt, settings, context_id, tools=self._definitions, tool_handler=handler,
                    preloaded_history=_records(prior), tool_trace=trace, hooks=hooks, can_dispatch=registry.can_dispatch,
                )
        except BaseException as exc:
            exc.added = _turn_messages(prompt, trace, None, corrections)  # type: ignore[attr-defined]
            raise
        if usage:
            emit("usage", **dict(usage))
        emit("text", text=text)
        return RunResult(text=text, tool_calls=trace, context_id=context_id), _turn_messages(prompt, trace, text, corrections)

    def run(self, prompt: str, *, label: str = "session") -> AgentRun:
        """One isolated conversation. Cancellation propagates and always releases the conversation scope."""
        async def turn() -> RunResult:
            return (await self._converse([], prompt, label))[0]
        return AgentRun(turn)

    async def _compact(self) -> None:
        if self.compaction is None or estimate_tokens(self._history) <= self.compaction.max_tokens:
            return
        keep = split_for_compaction(self._history, self.compaction.keep_turns)
        if keep == 0:
            return
        before = estimate_tokens(self._history)
        summary_text, _ = await self.model.generate_chat(
            self.system, SUMMARY_PROMPT, {"max_tool_calls": 0}, None, preloaded_history=_records(self._history[:keep]))
        if not summary_text.strip():
            emit("compaction", compacted=False, reason="the model returned no summary", tokens=before)
            return
        kept = self._history[keep:]
        summary = {"role": "user", "content": SUMMARY_PREFIX + summary_text}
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
            try:
                result, added = await self._converse(self._history, message, label)
            except BaseException as exc:
                added = getattr(exc, "added", [{"role": "user", "content": message}])
                raise
            finally:
                if "added" in locals():
                    self._history.extend(added)
                    if self._transcript:
                        self._transcript.append(added)
            return result

        run = AgentRun(turn)
        run._task.add_done_callback(lambda _: setattr(self, "_sending", False))
        return run
