"""A model that answers from a script, so a host can test its tools, limits and workflows without a model.

``ScriptedModel`` has the same ``generate_chat`` entry as ``LLMClient`` and runs the same ``run_tool_loop`` over a
conversation of its own, so budgets, deadlines, answer validation, cancellation and tool dispatch behave exactly as with a
real provider. It sends nothing anywhere.
"""

from __future__ import annotations

import copy
import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pyharness import outcomes
from pyharness.providers import wire
from pyharness.tool_dispatch import invoke_tool_handler
from pyharness.tool_history import HistoryRecord, normalize_history
from pyharness.tool_loop import LoopHooks, Reply, ToolCall, budget_notice, run_single_call, run_tool_loop


__all__ = ["ScriptedCall", "ScriptedModel", "ScriptedReply"]


@dataclass(frozen=True)
class ScriptedCall:
    id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True)
class ScriptedReply:
    text: str = ""
    calls: Sequence[ScriptedCall] = ()
    usage: Mapping[str, Any] | None = None
    unknown_requests: int = 0  # requests before this reply that may have been billed and returned no usage


Step = "str | ScriptedReply | BaseException | Callable[[Sequence, Sequence], object]"


class _ScriptedConversation:
    """The tool-loop adapter of a script: it keeps the neutral chat-shaped message list."""

    def __init__(self, model: "ScriptedModel", messages: list[dict[str, Any]], tools: Sequence[Mapping[str, Any]],
                 on_usage: Callable[..., Any] | None = None, on_unknown: Callable[..., Any] | None = None) -> None:
        self.model, self.messages, self.tools, self.on_usage = model, messages, tools, on_usage
        self.on_unknown = on_unknown

    async def _ask(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> ScriptedReply:
        response = await self.model._next(messages, tools)
        for attempt in range(1, response.unknown_requests + 1):
            if self.on_unknown is not None:
                observed = self.on_unknown({"reason": "timeout", "error_type": "ProviderTimeoutError",
                                            "attempt": attempt})
                if inspect.isawaitable(observed):
                    await observed
        if response.usage and self.on_usage is not None:
            observed = self.on_usage(dict(response.usage))
            if inspect.isawaitable(observed):
                await observed
        return response

    async def send(self, kwargs: Mapping[str, Any], remaining: int | None, ready: bool) -> ScriptedReply:
        messages = list(self.messages)
        if remaining is not None:
            messages.append({"role": "user", "content": budget_notice(remaining, ready)})
        return await self._ask(messages, self.tools)

    def interpret(self, response: ScriptedReply) -> Reply:
        return Reply(text=response.text or "", calls=[ToolCall(c.id, c.name, dict(c.arguments), raw=c) for c in response.calls],
                     raw=response)

    def reject_reply(self) -> None:
        return None

    def append_round(self, reply: Reply, outputs: Sequence[str]) -> None:
        self.messages.append({
            "role": "assistant", "content": reply.text,
            "tool_calls": [{"id": c.id, "name": c.name, "arguments": dict(c.arguments)} for c in reply.calls],
        })
        for call, output in zip(reply.calls, outputs):
            self.messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": output})

    def append_feedback(self, reply: Reply, message: str) -> None:
        self.messages.extend([{"role": "assistant", "content": reply.text}, {"role": "user", "content": message}])

    def append_user(self, message: str) -> None:
        self.messages.append({"role": "user", "content": message})

    async def finalize(self, notice: str) -> tuple[str, ScriptedReply]:
        response = await self._ask([*self.messages, {"role": "user", "content": notice}], ())
        return response.text or "", response


class ScriptedModel:
    """Each request takes the next step: a text, a ``ScriptedReply``, an exception to raise, or a callable
    ``(messages, tools)`` (sync or async) returning one of the first two. ``requests`` records what was asked."""

    def __init__(self, steps: Iterable[Any]) -> None:
        self.steps = list(steps)
        self.requests: list[dict[str, Any]] = []

    async def _next(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> ScriptedReply:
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
        return ScriptedReply(step) if isinstance(step, str) else step

    async def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        model_settings: Mapping[str, Any] | None = None,
        context_id: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_handler: Callable[..., Any] | None = None,
        audit_metadata: Mapping[str, Any] | None = None,
        preloaded_history: Sequence[HistoryRecord] | None = None,
        request_usage_callback: Callable[..., Any] | None = None,
        tool_trace: list[dict[str, Any]] | None = None,
        hooks: LoopHooks | None = None,
        can_dispatch: Callable[[], bool] | None = None,
        request_unknown_usage_callback: Callable[..., Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        settings = model_settings or {}
        preloaded = normalize_history(preloaded_history or [])
        records = [*(r for r in preloaded if not r.get("after_prompt")),
                   {"kind": "message", "role": "user", "content": user_prompt},
                   *(r for r in preloaded if r.get("after_prompt"))]
        messages = [*([{"role": "system", "content": system_prompt}] if system_prompt else []),
                    *wire.serialize_history(records, "chat_completions")]
        specs = [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("parameters", {})}
                 for t in (tools or [])] if tool_handler else []
        conversation = _ScriptedConversation(self, messages, specs, request_usage_callback,
                                             request_unknown_usage_callback)
        actions: list[dict[str, Any]] = []

        async def invoke(name: str, arguments: Mapping[str, Any]) -> str:
            return await invoke_tool_handler(tool_handler, name, arguments)

        deadline = settings.get("deadline_s")
        token = outcomes.set_deadline(float(deadline) if deadline is not None else None)
        try:
            if specs and settings.get("single_tool_call"):
                text, _, _ = await run_single_call(conversation, invoke=invoke, request_kwargs={}, tool_actions=actions,
                                                   round_listener=hooks.round_listener if hooks is not None else None)
            elif specs:
                text, _, _ = await run_tool_loop(
                    conversation, invoke=invoke, request_kwargs={}, round_kwargs=lambda effort: {},
                    round_effort_rejected=lambda exc, effort, answered: False,
                    max_tool_calls=int(settings.get("max_tool_calls", 6)), adaptive_budget=None, tool_actions=actions,
                    can_dispatch=can_dispatch, hooks=hooks)
            else:
                response = await conversation.send({}, None, False)
                text = response.text or ""
        finally:
            outcomes.reset_deadline(token)
            if tool_trace is not None:
                tool_trace.extend(actions)
        return text, {}
