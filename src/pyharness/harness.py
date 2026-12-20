"""Run conversations with a caller-supplied provider and tools on the caller's event loop.

A host supplies a ``Model`` (``LLMClient`` for a real provider, ``ScriptedModel`` for tests; both run the one tool loop
of ``pyharness.tool_loop``), the ``Tool`` objects it authorizes and an immutable ``Policy``. The session owns the rest: a private
``ToolRegistry`` (allow-list, argument guards, per-turn cache, output caps with a ``truncated`` marker), approval of
tools whose effects need it, events, an optional transcript, optional compaction and optional ``LoopHooks``. It reads no configuration
file, starts no event loop and owns no model connection: the caller's loop and model are borrowed.

``run(prompt)`` is one isolated conversation. ``send(message)`` continues the session's own conversation. Both return an
``AgentRun``: await it for the ``RunResult``, iterate it for events, or use it as an async context manager.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import threading
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from pyharness import outcomes
from pyharness.tool_dispatch import ToolHandler, invoke_tool_handler
from pyharness.context import (
    SUMMARY_PREFIX, Compaction, digest_tool_outputs, estimate_tokens, split_for_compaction,
)
from pyharness.events import AgentRun, emit
from pyharness.policy import EFFECTS, Policy
from pyharness.tool_history import HistoryRecord
from pyharness.tool_loop import LoopHooks, Steering, SteeringMessage
from pyharness.tool_registry import ToolRegistry
from pyharness.transcript import Transcript
from pyharness.usage import TokenPricing, TokenTracker, optional_argument


__all__ = ["Approver", "Model", "RunResult", "Session", "Tool", "charge"]


@dataclass(frozen=True)
class Tool:
    """One authorized tool. ``parameters`` is a JSON schema; string properties may declare ``maxLength``.

    ``effects`` says what the tool may do outside the conversation (``pyharness.policy.EFFECTS``). A tool whose effects meet
    the policy's ``ask_for`` needs the session's ``approve`` callback before every call; one that meets ``deny`` is refused
    when the session is built.

    ``deadline_s`` gives the handler a wall-clock budget of its own, in place of the turn's: use it for a tool that does
    long work, such as running a whole conversation of its own. The work inside sees that budget as its deadline; the
    turn that called the tool waits for it and then ends by its own deadline as usual."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: Callable[..., Any]
    cacheable: bool = False
    effects: frozenset[str] = frozenset({"read"})
    deadline_s: float | None = None

    def __post_init__(self) -> None:
        if self.deadline_s is not None and not self.deadline_s > 0:
            raise ValueError(f"Tool {self.name!r}: deadline_s must be a positive number of seconds")
        unknown = set(self.effects) - EFFECTS
        if unknown:
            raise ValueError(f"Tool {self.name!r} has unknown effects: {', '.join(sorted(unknown))}")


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
    # Why the turn stopped using tools: "answer" (the model answered on its own), "tool_calls" (the call limit),
    # "stagnation" (calls stopped returning anything new), "output", "context", "budget", "deadline" or "finish".
    ended_by: str = "answer"
    not_run: list[dict[str, Any]] = field(default_factory=list)  # calls asked for and skipped: name, arguments, reason
    answer_recovered: str = ""  # how an answer cut off by the output limit was completed; "" when it was not cut off


# Where a turn counts what it spends, as ``(tokens, usd)``: a nested turn passes what it spends on to the turn around it.
_meter: ContextVar[Callable[[int, float], None] | None] = ContextVar("pyharness_spend_meter", default=None)


def charge(*, usd: float = 0.0, tokens: int = 0) -> None:
    """Count spending a tool made outside the session's own requests (a paid API, a provider call of its own) toward the
    ``max_usd`` and ``max_total_tokens`` of the running turn, and of every turn around it. Does nothing outside a run.
    A ``Session`` run inside a tool is counted automatically. The limits are checked before the next request or call."""
    if usd < 0 or tokens < 0:
        raise ValueError("charge amounts cannot be negative")
    meter = _meter.get()
    if meter is not None:
        meter(tokens, usd)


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
                   asides: Sequence[tuple[int, list[dict[str, Any]]]] = ()) -> list[dict[str, Any]]:
    """What a turn adds to the conversation: the prompt, each executed tool round, and the answer (when there is one).
    ``asides`` are the messages added inside the loop, in order, each with the number of tool rounds before it: an answer
    the host's validator sent back with its ``correction`` (a user message the user did not write), and what the user said
    while the turn ran (``steering``). Compaction counts neither as a new turn. A call that was skipped (budget or
    deadline) was never part of the conversation and is left out."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    rounds: dict[Any, list[Mapping[str, Any]]] = {}
    for action in trace:
        if action.get("executed", True) and action.get("output") is not None:
            rounds.setdefault(action.get("turn", 0), []).append(action)
    waiting = list(asides)
    for turn, actions in rounds.items():
        while waiting and waiting[0][0] < turn:
            messages.extend(waiting.pop(0)[1])
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": str(a["id"]), "name": a["name"], "arguments": dict(a["arguments"])} for a in actions]})
        messages.extend({"role": "tool", "tool_call_id": str(a["id"]), "name": a["name"], "content": a["output"]}
                        for a in actions)
    for _, added in waiting:
        messages.extend(added)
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
    """One authorized tool set, one ``Policy``, one optional conversation."""

    def __init__(
        self,
        model: Model,
        tools: Sequence[Tool],
        policy: Policy = Policy(),
        *,
        system: str = "",
        pricing: TokenPricing | None = None,
        settings: Mapping[str, Any] | None = None,
        approve: Approver | None = None,
        transcript: str | Path | None = None,
        compaction: Compaction | None = None,
        hooks: LoopHooks | None = None,
        unavailable: Callable[[], Mapping[str, str]] | None = None,
    ) -> None:
        """``unavailable`` names the tools that cannot be used right now, each with a reason for the caller. It is asked
        once when a turn starts and once per ``call_tool``: the model is offered the other tools, in their registered
        order, and a call to a named tool is refused with its reason. Naming an unregistered tool is an error."""
        self.model = model
        self.policy = policy
        if policy.max_usd is not None and pricing is None:
            raise ValueError("Policy.max_usd needs the session's pricing")
        self._pricer = TokenTracker()
        self._pricer.register_model("session", pricing or TokenPricing())
        self.system = system
        self.settings = dict(settings or {})
        self.approve = approve
        self.compaction = compaction
        if hooks is not None and hooks.steering is not None:
            raise ValueError("A session steers each run itself: use AgentRun.steer, not LoopHooks.steering")
        self.hooks = hooks
        self.unavailable = unavailable
        self._definitions = [{"name": t.name, "description": t.description, "parameters": copy.deepcopy(dict(t.parameters))}
                             for t in tools]
        self._handlers = {t.name: t.handler for t in tools}
        if len(self._handlers) != len(self._definitions):
            raise ValueError("Tool names must be unique within a session")
        self._cacheable = frozenset(t.name for t in tools if t.cacheable)
        # Calls of these run alone, in the order asked: they may change something, or run a conversation of their own.
        self._exclusive = frozenset(t.name for t in tools if not t.effects <= {"read"} or t.deadline_s is not None)
        self._deadlines = {t.name: t.deadline_s for t in tools if t.deadline_s is not None}
        denied = sorted(t.name for t in tools if t.effects & policy.deny)
        if denied:
            raise ValueError("The policy denies the effects of these tools: " + ", ".join(denied))
        self._approval = frozenset(t.name for t in tools if t.effects & policy.ask_for)
        if self._approval and approve is None:
            raise ValueError(
                "These tools change things outside the conversation and need an approve callback: "
                + ", ".join(sorted(self._approval))
            )
        self._transcript = Transcript(transcript) if transcript is not None else None
        self._history: list[dict[str, Any]] = self._transcript.load() if self._transcript else []
        # Calls that were running when the last turn was cut off (also one of a previous process, found in the
        # transcript): they may or may not have taken effect, and are not run again. ``send`` clears it.
        self.interrupted_calls = list(self._transcript.interrupted) if self._transcript else []
        self._sending = False
        self._measured: tuple[int, int] | None = None  # (tokens of the last request, history length after that turn)
        self._last_request_tokens = 0
        # Requests of this session that may have been billed and returned no usage; budgets cannot count them.
        self.unknown_usage_requests = 0

    @property
    def history(self) -> list[dict[str, Any]]:
        """A copy of the conversation ``send`` continues (without the system message)."""
        return copy.deepcopy(self._history)

    def _unavailable(self) -> dict[str, str]:
        """The host's answer for now: ``{tool name: reason}``. A callback that raises fails the turn or call; the session
        does not guess whether a tool may run."""
        if self.unavailable is None:
            return {}
        reasons = dict(self.unavailable())
        unknown = sorted(set(reasons) - set(self._handlers))
        if unknown:
            raise ValueError("unavailable() named tools this session does not have: " + ", ".join(unknown))
        return {name: str(reason or f"'{name}' is not available now.") for name, reason in reasons.items()}

    async def _refusal(self, name: str, arguments: Mapping[str, Any], unavailable: Mapping[str, str]) -> str | None:
        if name in unavailable:
            emit("tool_unavailable", name=name, reason=unavailable[name])
            return unavailable[name]
        if name not in self._approval:
            return None
        emit("approval_request", name=name, arguments=dict(arguments))
        decision = self.approve(name, copy.deepcopy(dict(arguments)))
        approved = await decision if inspect.isawaitable(decision) else decision
        emit("approval", name=name, approved=approved is True)
        return None if approved is True else f"The user did not approve this '{name}' call."

    def _runtime(self, unavailable: Mapping[str, str]) -> tuple[ToolRegistry, Callable[[str, Mapping[str, Any]], Awaitable[str]]]:
        """The registry and the dispatching handler a turn, or a direct call, runs its tools through: availability,
        guards, output limits, cache, approval and events are the same for both."""
        schemas = {d["name"]: d["parameters"] for d in self._definitions}
        registry = ToolRegistry(
            self._definitions, self._handlers,
            guards=[lambda name, arguments: _string_length_guard(name, arguments, schemas=schemas)],
            output_limits={"tool_output_chars": self.policy.tool_output_chars,
                           "conversation_tool_chars": self.policy.conversation_tool_chars},
        )
        registry.cacheable_tools = self._cacheable

        async def handler(name: str, arguments: Mapping[str, Any]) -> str:
            refusal = await self._refusal(name, arguments, unavailable)
            emit("tool_start", name=name, arguments=dict(arguments))
            if refusal is None:
                with outcomes.deadline_scope(self._deadlines.get(name), detached=True):
                    output = await invoke_tool_handler(registry.call, name, dict(arguments))
            else:
                output = json.dumps({"error": refusal, "executed": False})
            emit("tool_end", name=name, output=output)
            return output

        return registry, handler

    async def call_tool(self, name: str, arguments: Mapping[str, Any], *, prompt: str | None = None) -> str:
        """Run one tool without a model, through the same availability, registry, guards, approval, output caps and events
        as a turn, and return its output (an unknown, refused or failing call is the same JSON error a model would be shown).

        With ``prompt``, the call is recorded in the conversation as that user message and the output as the answer, so
        later turns see it. Without it, nothing is recorded. One call or turn at a time."""
        if self._sending:
            raise RuntimeError("This session is still answering the previous message")
        registry, handler = self._runtime(self._unavailable())
        with registry.evidence_session():
            output = await handler(name, dict(arguments))
        if prompt is not None:
            self.add_exchange(prompt, output)
        return output

    def add_exchange(self, user: str, assistant: str) -> None:
        """Record a request and its answer that did not come from this session's model (for example a result the host
        produced itself), so the next turn sees it. Written to the transcript like any turn."""
        if self._sending:
            raise RuntimeError("This session is still answering the previous message")
        added = [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
        self._history.extend(added)
        if self._transcript:
            self._transcript.append(added)

    async def _converse(self, prior: Sequence[Mapping[str, Any]], prompt: str, label: str,
                        steering: Steering, progress: Callable[[Mapping[str, Any]], None] | None = None,
                        ) -> tuple[RunResult, list[dict[str, Any]]]:
        """One turn over ``prior``. Returns the result and what the turn adds to the conversation, which is kept also
        when the turn fails (it then rides on the raised exception as ``added``)."""
        unavailable: dict[str, str] = {}  # filled when the turn starts: what is offered and what may run agree
        registry, handler = self._runtime(unavailable)
        context_id = f"{label}-{uuid.uuid4().hex[:8]}"
        trace: list[dict[str, Any]] = []

        asides: list[tuple[int, list[dict[str, Any]]]] = []

        def keep_steering(message: SteeringMessage) -> None:
            if message.status != "delivered":
                return
            answered = [] if message.answer is None else [{"role": "assistant", "content": message.answer}]
            asides.append((message.turn, [*answered, {"role": "user", "content": message.text, "steering": True}]))

        steering.listener = keep_steering
        hooks = replace(self.hooks or LoopHooks(), steering=steering)
        host_concurrent = hooks.runs_concurrently

        def runs_concurrently(name: str) -> bool:
            # A call that waits for approval runs alone, so the user is asked about one thing at a time.
            if name in self._exclusive or name in self._approval:
                return False
            return host_concurrent is None or host_concurrent(name)

        hooks = replace(hooks, runs_concurrently=runs_concurrently)
        stopped = {"why": ""}  # which of this session's own limits made ``may_dispatch`` refuse
        steering.limit_reason = lambda: stopped["why"]
        if progress is not None:
            host_listener = hooks.round_listener

            def record_round(event: dict[str, Any]) -> None:
                progress(event)
                if host_listener is not None:
                    host_listener(event)

            hooks = replace(hooks, round_listener=record_round)
        if callable(hooks.finish_notice):
            notice_for = hooks.finish_notice
            hooks = replace(hooks, finish_notice=lambda reason: notice_for(
                stopped["why"] if reason == "output" and stopped["why"] else reason))
        if hooks.validate_answer is not None:
            validate = hooks.validate_answer

            async def recording(answer: str, actions: Sequence[Mapping[str, Any]]) -> str | None:
                problem = validate(answer, actions)
                problem = await problem if inspect.isawaitable(problem) else problem
                if isinstance(problem, str) and problem:
                    asides.append((max((action.get("turn", 0) for action in actions), default=0),
                                   [{"role": "assistant", "content": answer},
                                    {"role": "user", "content": problem, "correction": True}]))
                return problem

            hooks = replace(hooks, validate_answer=recording)
        spent = {"tokens": 0, "usd": 0.0, "input": 0}
        self._last_request_tokens = 0

        outer_meter = _meter.get()
        lock = threading.Lock()  # a sync tool may charge from a worker thread

        def count(tokens: int, usd: float) -> None:
            with lock:
                spent["tokens"] += tokens
                spent["usd"] += usd
            if outer_meter is not None:
                outer_meter(tokens, usd)

        async def on_usage(usage: Mapping[str, Any]) -> None:
            count(int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0),
                  self._pricer.estimate_usage_cost(usage, model_name="session"))
            self._last_request_tokens = int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)
            spent["input"] = int(usage.get("input_tokens") or 0)
            emit("usage", **dict(usage))

        def on_unknown_usage(info: Mapping[str, Any]) -> None:
            self.unknown_usage_requests += 1
            emit("usage_unknown", **dict(info))

        def may_dispatch() -> bool:
            """The tool-output budget, the context window, and the token and USD budgets. Checked before every request and tool call."""
            if not registry.can_dispatch():
                stopped["why"] = "output"
                return False
            policy = self.policy
            if policy.context_window is not None and spent["input"] >= policy.context_window * policy.context_fraction:
                outcomes.note_degradation("context_finalize")
                stopped["why"] = "context"
                return False
            if ((policy.max_total_tokens is not None and spent["tokens"] >= policy.max_total_tokens)
                    or (policy.max_usd is not None and spent["usd"] >= policy.max_usd)):
                outcomes.note_degradation("budget_finalize")
                stopped["why"] = "budget"
                return False
            return True

        settings = {**self.settings, "max_tool_calls": self.policy.max_tool_calls}
        if self.policy.deadline_s is not None:
            settings["deadline_s"] = self.policy.deadline_s
        emit("turn_start", messages=len(prior) + 1)
        text: str | None = None
        ended = "the turn ended"
        meter_token = None
        try:
            unavailable.update(self._unavailable())
            offered = [d for d in self._definitions if d["name"] not in unavailable]
            meter_token = _meter.set(count)
            with registry.evidence_session(), outcomes.track_context(context_id):
                text, _ = await self.model.generate_chat(
                    self.system, prompt, settings, context_id, tools=offered, tool_handler=handler,
                    preloaded_history=_records(prior), tool_trace=trace, hooks=hooks, can_dispatch=may_dispatch,
                    request_usage_callback=on_usage,
                    **optional_argument(self.model.generate_chat, "request_unknown_usage_callback", on_unknown_usage),
                )
        except BaseException as exc:
            ended = "cancelled" if isinstance(exc, asyncio.CancelledError) else "the turn failed"
            exc.added = _turn_messages(prompt, trace, None, asides)  # type: ignore[attr-defined]
            exc.interrupted = [{key: action.get(key) for key in ("id", "name", "arguments")}  # type: ignore[attr-defined]
                               for action in trace if action.get("interrupted")]
            raise
        finally:
            if meter_token is not None:
                _meter.reset(meter_token)
            steering.close(ended)  # before the run's terminal event, so a listener hears what was not delivered
        emit("text", text=text)
        not_run = [{key: action.get(key) for key in ("id", "name", "arguments", "reason")}
                   for action in trace if not action.get("executed", True)]
        result = RunResult(text=text, tool_calls=trace, context_id=context_id, ended_by=steering.ended_by,
                           not_run=not_run, answer_recovered=steering.answer_recovered)
        return result, _turn_messages(prompt, trace, text, asides)

    def run(self, prompt: str, *, label: str = "session") -> AgentRun:
        """One isolated conversation. Cancellation propagates and always releases the conversation scope."""
        steering = Steering()

        async def turn() -> RunResult:
            return (await self._converse([], prompt, label, steering))[0]
        return AgentRun(turn, steering)

    def _history_tokens(self) -> int:
        """The larger of the character estimate and the last request's measured size plus an estimate of what was added
        since. The measurement counts what an estimate cannot see (tool schemas, the system prompt); the estimate guards a
        provider that reports no usage or a low figure."""
        estimate = estimate_tokens(self._history)
        if self._measured is None or self._measured[1] > len(self._history):
            return estimate
        tokens, length = self._measured
        return max(estimate, tokens + estimate_tokens(self._history[length:]))

    async def _compact(self) -> None:
        if self.compaction is None:
            return
        before = self._history_tokens()
        if before <= self.compaction.max_tokens:
            return
        keep = split_for_compaction(self._history, self.compaction.keep_turns)
        if keep == 0:
            return
        older, kept = self._history[:keep], self._history[keep:]
        # Tier 1: free. Old tool outputs shrink to a digest; if that is enough, no model is asked.
        digested = digest_tool_outputs(older)
        saved = estimate_tokens(older) - estimate_tokens(digested)
        if before - saved <= self.compaction.max_tokens:
            self._replace_history([*digested, *kept], before, tier=1, removed=0)
            return
        # Tier 2: a structured summary. If it cannot be written, tier 1 stands.
        reason = ""
        try:
            summary_text, _ = await (self.compaction.summarizer or self.model).generate_chat(
                self.system, self.compaction.prompt, {"max_tool_calls": 0}, None, preloaded_history=_records(digested))
        except Exception as exc:  # noqa: BLE001 - cancellation is not an Exception and propagates
            summary_text, reason = "", f"{type(exc).__name__}: {exc}"
        if not summary_text.strip():
            emit("compaction", compacted=False, reason=reason or "the model returned no summary", tokens=before)
            outcomes.note_degradation("compaction_summary_failed")
            self._replace_history([*digested, *kept], before, tier=1, removed=0)
            return
        summary = {"role": "user", "content": SUMMARY_PREFIX + summary_text}
        # Two user messages in a row are refused by some providers: acknowledge the summary.
        self._replace_history([summary, {"role": "assistant", "content": "Understood."}, *kept], before, tier=2, removed=keep)

    def _replace_history(self, history: list[dict[str, Any]], before: int, *, tier: int, removed: int) -> None:
        self._history = history
        self._measured = None  # the measured size no longer describes this history
        if self._transcript:
            self._transcript.compacted(self._history)
        emit("compaction", compacted=True, tier=tier, removed=removed, tokens=before, tokens_after=estimate_tokens(self._history))

    def send(self, message: str, *, label: str = "session") -> AgentRun:
        """Continue this session's conversation. One message at a time; to reach the one being answered, use
        ``AgentRun.steer``.

        Whatever a failed or cancelled turn completed (the message and finished tool rounds) stays in the history."""
        if self._sending:
            raise RuntimeError("This session is still answering the previous message")
        self._sending = True
        steering = Steering()

        async def turn() -> RunResult:
            self.interrupted_calls = []
            await self._compact()
            turn_id, progress = uuid.uuid4().hex, None
            if self._transcript:
                self._transcript.begin(turn_id, message)
                progress = partial(self._transcript.progress, turn_id)
            try:
                result, added = await self._converse(self._history, message, label, steering, progress)
            except BaseException as exc:
                added = getattr(exc, "added", [{"role": "user", "content": message}])
                self.interrupted_calls = getattr(exc, "interrupted", [])
                raise
            finally:
                if "added" in locals():
                    self._history.extend(added)
                    if self._transcript:
                        self._transcript.end(turn_id, added)
                    self._measured = (self._last_request_tokens, len(self._history)) if self._last_request_tokens else None
            return result

        run = AgentRun(turn, steering)
        run._task.add_done_callback(lambda _: setattr(self, "_sending", False))
        return run
