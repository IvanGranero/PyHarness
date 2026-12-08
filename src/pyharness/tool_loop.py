"""Provider-neutral evidence-round loop.

One control flow serves every wire format (Chat Completions, Anthropic Messages, Responses). The loop owns the budget,
the reasoning level of evidence rounds, the ``READY`` hand-over, concurrent execution of a batch of calls, the
``tool_actions`` records and the tool-free finalize request. A provider supplies an adapter (``ToolLoopAdapter``) that
only knows its wire format. It does not import the provider client.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from pyharness import outcomes
from pyharness.events import emit
from pyharness.tool_budget import AdaptiveToolBudget

logger = logging.getLogger(__name__)

# How many times ``LoopHooks.validate_answer`` may send the model back to correct an answer, unless the host says otherwise.
MAX_ANSWER_REPAIRS = 2

# Appended to the per-turn budget message of an evidence round (reasoning at round level). A reply with no tool call is
# asked again at the task's effort anyway, so a full answer written here would be discarded: ask for a one-word signal.
ROUND_READY_NOTICE = " If you need no further tool call, reply with exactly READY; the final answer is requested next."
ROUND_READY_SIGNAL = "READY"

TOOL_LIMIT_NOTICE = (
    "The budget of {limit} tool calls is exhausted. "
    "Do not call tools. Return your final answer now, using the results already supplied."
)
OUTPUT_LIMIT_NOTICE = "The tool-output budget is exhausted. Return the final answer using only the results supplied."
DEADLINE_NOTICE = "The time limit for this task is reached. Do not call tools. Return your final answer now, using the results already supplied."

# How many replies an adapter may ask to have sent again (``Reply.retry``) in one loop. Adapters bound their own
# corrective turns (the chat adapter allows two); this is the loop's own ceiling, so a new adapter cannot spin forever.
MAX_RETRY_REPLIES = 4


class RetryRepliesExceeded(RuntimeError):
    """An adapter kept asking for the same request to be sent again. Classified as ``retry_replies``."""

    def __init__(self) -> None:
        super().__init__(f"retry_replies_exceeded: the adapter asked for more than {MAX_RETRY_REPLIES} resends in one loop")

AnswerValidator = Callable[[str, Sequence[Mapping[str, Any]]], "str | None | Awaitable[str | None]"]


@dataclass(frozen=True)
class LoopHooks:
    """A host's policy for one tool loop. Every field is optional; hooks are passed unchanged down to ``run_tool_loop``.

    ``validate_answer(text, tool_actions)`` checks an answer (a reply without tool calls). ``tool_actions`` is a copy of
    the executed and skipped tool calls so far. It may be a coroutine function. ``None`` or ``""`` accepts the answer;
    any other string is sent back as one user turn in the same conversation (no tool call is consumed) and the model
    answers again. It is asked at most ``max_answer_repairs`` times; the answer after the last correction is returned
    without being validated. If it raises or returns another type, the answer is accepted and the failure is logged and
    reported. Cancellation propagates. The answer of the tool-free request made when a budget ends is not validated.

    ``finish_notice`` replaces the built-in instruction sent when the tool-call budget, the tool-output budget or the
    wall-clock deadline (``outcomes.set_deadline``) ends. It is sent exactly as written."""

    validate_answer: AnswerValidator | None = None
    max_answer_repairs: int = MAX_ANSWER_REPAIRS
    finish_notice: str | None = None

    def __post_init__(self) -> None:
        if self.max_answer_repairs < 0:
            raise ValueError("max_answer_repairs must be non-negative")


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

    # Optional. Required only when the hooks have a ``validate_answer``:
    # def append_feedback(self, reply: Reply, message: str) -> None:
    #     """Add the model's answer and a user message asking for a correction to the conversation (append-only)."""


async def run_single_call(
    adapter: ToolLoopAdapter,
    *,
    invoke: Callable[[str, Mapping[str, Any]], Awaitable[str]],
    request_kwargs: Mapping[str, Any],
    tool_actions: list[dict[str, Any]],
) -> tuple[str, Any, list[dict[str, Any]]]:
    """One request whose tool calls are executed and recorded, with no further round (a router that only needs the call)."""
    resends = 0
    while True:
        response = await adapter.send(request_kwargs, None, False)
        reply = adapter.interpret(response)
        if not reply.retry:
            break
        resends += 1
        if resends > MAX_RETRY_REPLIES:
            raise RetryRepliesExceeded()
    for call in reply.calls:
        output = await invoke(call.name, call.arguments)
        tool_actions.append({"name": call.name, "arguments": call.arguments, "output": output, "id": call.id})
    return reply.text, response, tool_actions


async def _answer_problem(validate: AnswerValidator, text: str, tool_actions: Sequence[Mapping[str, Any]]) -> str | None:
    """The correction the host asks for, or None to accept. A faulty validator must not lose the answer."""
    try:
        problem = validate(text, tuple(copy.deepcopy(action) for action in tool_actions))
        if inspect.isawaitable(problem):
            problem = await problem
        if problem is not None and not isinstance(problem, str):
            raise TypeError(f"validate_answer returned {type(problem).__name__}, expected str or None")
    except Exception as exc:  # noqa: BLE001 - CancelledError is not an Exception and propagates
        logger.exception("validate_answer failed; the answer is accepted")
        outcomes.note_degradation("answer_validator_failed")
        emit("answer_validator_error", error=f"{type(exc).__name__}: {exc}")
        return None
    return problem or None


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
    hooks: LoopHooks | None = None,
) -> tuple[str, Any, list[dict[str, Any]]]:
    """Run rounds until the model answers or the budget ends. ``tool_actions`` is filled in place, so it holds every
    executed call even when a provider error ends the loop. A hard output budget checks before each dispatch, so
    calls run in order and skipped calls are recorded but do not enter the provider transcript.

    ``hooks`` is the host's policy (see ``LoopHooks``); a ``validate_answer`` needs an adapter with
    ``append_feedback``."""
    hooks = hooks or LoopHooks()
    if hooks.validate_answer is not None and not hasattr(adapter, "append_feedback"):
        raise TypeError("validate_answer needs an adapter with append_feedback")
    calls_used = 0
    repairs = 0
    resends = 0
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
        if outcomes.deadline_passed():
            outcomes.note_degradation("deadline_finalize")
            text, final_response = await adapter.finalize(hooks.finish_notice or DEADLINE_NOTICE)
            return text, final_response, tool_actions
        if can_dispatch is not None and (not remaining or not can_dispatch()):
            notice = hooks.finish_notice or (
                OUTPUT_LIMIT_NOTICE if remaining else TOOL_LIMIT_NOTICE.format(limit=limit))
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
            resends += 1
            if resends > MAX_RETRY_REPLIES:
                raise RetryRepliesExceeded()
            continue
        if not reply.calls:
            if round_effort and not answer_effort:
                answer_effort = True
                adapter.reject_reply()
                outcomes.note_degradation(
                    "round_ready_signal" if is_round_ready(reply.text) else "answer_regenerated_with_reasoning"
                )
                continue
            if hooks.validate_answer is not None and repairs < hooks.max_answer_repairs:
                problem = await _answer_problem(hooks.validate_answer, reply.text, tool_actions)
                if problem:
                    repairs += 1
                    adapter.append_feedback(reply, problem)
                    outcomes.note_degradation("answer_repair_turn")
                    emit("answer_rejected", repair=repairs, limit=hooks.max_answer_repairs, message=problem)
                    answer_effort = True  # the corrected answer is written at the task's effort
                    continue
            return reply.text, response, tool_actions
        answer_effort = False
        turn += 1

        calls = list(reply.calls)
        if can_dispatch is None:
            runnable = [] if outcomes.deadline_passed() else calls[:remaining]  # skipped calls are answered below
            outputs = list(await asyncio.gather(*(invoke(call.name, call.arguments) for call in runnable)))
        else:
            outputs = []
            for call in calls[:remaining]:
                if not can_dispatch() or outcomes.deadline_passed():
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
        text, final_response = await adapter.finalize(hooks.finish_notice or TOOL_LIMIT_NOTICE.format(limit=limit))
        return text, final_response, tool_actions
