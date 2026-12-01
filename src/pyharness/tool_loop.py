"""Provider-neutral evidence-round loop.

One control flow serves every wire format (Chat Completions, Anthropic Messages, Responses). The loop owns the budget,
the reasoning level of evidence rounds, the ``READY`` hand-over, concurrent execution of a batch of calls, the
``tool_actions`` records and the tool-free finalize request. A provider supplies an adapter (``ToolLoopAdapter``) that
only knows its wire format. Layer ``llm``: no import of ``llm.client``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from pyharness import outcomes
from pyharness.tool_budget import AdaptiveToolBudget

# Appended to the per-turn budget message of an evidence round (reasoning at round level). A reply with no tool call is
# asked again at the task's effort anyway, so a full answer written here would be discarded: ask for a one-word signal.
ROUND_READY_NOTICE = " If you need no further tool call, reply with exactly READY; the final answer is requested next."
ROUND_READY_SIGNAL = "READY"

TOOL_LIMIT_NOTICE = (
    "The bounded evidence budget of {limit} tool calls is exhausted. "
    "Do not call tools. Return the complete final JSON decision now using the evidence already supplied."
)
OUTPUT_LIMIT_NOTICE = "The tool-output budget is exhausted. Return the final answer using only the results supplied."


def is_round_ready(content: Any) -> bool:
    return isinstance(content, str) and content.strip().strip(".").upper() == ROUND_READY_SIGNAL


def budget_notice(remaining: int, ready: bool) -> str:
    """The per-turn message of an evidence round: calls left and, at round effort, the READY clause."""
    return f"Remaining evidence tool calls: {remaining}. Batch only calls that fit this budget." + (
        ROUND_READY_NOTICE if ready else ""
    )


@dataclass
class ToolCall:
    id: Any
    name: str
    arguments: Mapping[str, Any]
    raw: Any = None  # the provider's own call object, for the adapter's ``append_round``


@dataclass
class Reply:
    """One interpreted provider reply. ``retry`` asks the loop to send another request without counting a round."""

    text: str
    calls: Sequence[ToolCall] = ()
    retry: bool = False
    raw: Any = field(default=None, repr=False)


class ToolLoopAdapter(Protocol):
    async def send(self, kwargs: Mapping[str, Any], remaining: int | None, ready: bool) -> Any:
        """One round request (with the per-turn budget message) at the given request settings.

        ``remaining=None`` sends the conversation as it is, without a budget message (a single-call request)."""

    def interpret(self, response: Any) -> Reply: ...

    def reject_reply(self) -> None:
        """The reply was discarded (the answer is asked again at the task's effort): restore any continuation state."""

    def append_round(self, reply: Reply, outputs: Sequence[str]) -> None:
        """Add the model's calls and their outputs to the conversation."""

    async def finalize(self, notice: str) -> tuple[str, Any]:
        """A tool-free request with ``notice``; returns (text, response)."""


async def run_single_call(
    adapter: ToolLoopAdapter,
    *,
    invoke: Callable[[str, Mapping[str, Any]], Awaitable[str]],
    request_kwargs: Mapping[str, Any],
    tool_actions: list[dict[str, Any]],
) -> tuple[str, Any, list[dict[str, Any]]]:
    """One request whose tool calls are executed and recorded, with no further round (a router that only needs the call)."""
    while True:
        response = await adapter.send(request_kwargs, None, False)
        reply = adapter.interpret(response)
        if not reply.retry:
            break
    for call in reply.calls:
        output = await invoke(call.name, call.arguments)
        tool_actions.append({"name": call.name, "arguments": call.arguments, "output": output, "id": call.id})
    return reply.text, response, tool_actions


async def run_tool_loop(
    adapter: ToolLoopAdapter,
    *,
    invoke: Callable[[str, Mapping[str, Any]], Awaitable[str]],
    request_kwargs: Mapping[str, Any],
    round_kwargs: Callable[[str | None], Mapping[str, Any]],
    round_effort_rejected: Callable[[Exception, str | None, bool], bool],
    max_tool_calls: int,
    adaptive_budget: Mapping[str, Any] | None,
    tool_actions: list[dict[str, Any]],
    round_effort: str | None = None,
    can_dispatch: Callable[[], bool] | None = None,
) -> tuple[str, Any, list[dict[str, Any]]]:
    """Run rounds until the model answers or the budget ends. ``tool_actions`` is filled in place, so it holds every
    executed call even when a provider error ends the loop. A hard output budget checks before each dispatch, so
    calls run in order and skipped calls are recorded but do not enter the provider transcript."""
    calls_used = 0
    turn = 0
    # ``round_effort`` (e.g. "none") applies to evidence rounds only. A reply without tool calls is the answer; one
    # written at round effort is asked for again at the task's effort (``answer_effort``), once.
    effort_kwargs = round_kwargs(round_effort)
    answer_effort = False
    # A mapping (see AdaptiveToolBudget) lets the budget grow past max_tool_calls while new evidence keeps appearing,
    # and forces an early finalize the moment a round repeats prior evidence verbatim.
    budget = AdaptiveToolBudget(max_tool_calls, **adaptive_budget) if adaptive_budget is not None else None

    while True:
        limit = budget.max_calls if budget is not None else max_tool_calls
        remaining = max(0, limit - calls_used)
        if can_dispatch is not None and (not remaining or not can_dispatch()):
            notice = OUTPUT_LIMIT_NOTICE if remaining else TOOL_LIMIT_NOTICE.format(limit=limit)
            text, final_response = await adapter.finalize(notice)
            return text, final_response, tool_actions
        try:
            response = await adapter.send(
                request_kwargs if answer_effort else effort_kwargs, remaining, bool(round_effort and not answer_effort)
            )
        except Exception as exc:
            if not round_effort_rejected(exc, round_effort, answer_effort):
                raise
            round_effort, effort_kwargs = None, request_kwargs
            continue
        reply = adapter.interpret(response)
        if reply.retry:
            continue
        if not reply.calls:
            if round_effort and not answer_effort:
                answer_effort = True
                adapter.reject_reply()
                outcomes.note_degradation(
                    "round_ready_signal" if is_round_ready(reply.text) else "answer_regenerated_with_reasoning"
                )
                continue
            return reply.text, response, tool_actions
        answer_effort = False
        turn += 1

        calls = list(reply.calls)
        if can_dispatch is None:
            outputs = list(await asyncio.gather(*(invoke(call.name, call.arguments) for call in calls[:remaining])))
        else:
            outputs = []
            for call in calls[:remaining]:
                if not can_dispatch():
                    break
                outputs.append(await invoke(call.name, call.arguments))
        dispatched = len(outputs)
        if can_dispatch is None:
            outputs.extend(json.dumps({"status": "budget_exhausted", "executed": False}) for _ in calls[dispatched:])
        for index, call in enumerate(calls):
            tool_actions.append({
                "name": call.name,
                "arguments": call.arguments,
                "output": outputs[index] if index < len(outputs) else None,
                "id": call.id,
                # Same `turn` means the model issued the calls together.
                "turn": turn,
                "batch_size": len(calls),
                "executed": index < dispatched,
            })
        calls_used += dispatched
        if can_dispatch is None:
            adapter.append_round(reply, outputs)
        elif dispatched:
            adapter.append_round(replace(reply, calls=calls[:dispatched]), outputs)

        if budget is not None:
            budget.record_round([(call.name, call.arguments, output) for call, output in zip(calls[:remaining], outputs)])
            if budget.decide(calls_used) != "finalize":
                continue
            limit = budget.max_calls
        elif calls_used < max_tool_calls:
            continue
        text, final_response = await adapter.finalize(TOOL_LIMIT_NOTICE.format(limit=limit))
        return text, final_response, tool_actions
