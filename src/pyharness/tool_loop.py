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
import uuid
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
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
    "The budget of {limit} tool rounds is exhausted. "
    "Do not call tools. Return your final answer now, using the results already supplied."
)
OUTPUT_LIMIT_NOTICE = "The tool-output budget is exhausted. Return the final answer using only the results supplied."
FINISH_NOTICE = (
    "The user asked you to stop now. Do not call tools. Return your final answer now, using the results already supplied."
)
STAGNATION_NOTICE = (
    "The last tool calls returned nothing new. Do not call tools. Return your final answer now, using the results "
    "already supplied."
)
# The answer of a call that was running when its turn stopped (cancelled, failed, or the process died).
INTERRUPTED_OUTPUT = json.dumps({
    "status": "interrupted", "executed": "unknown",
    "error": "The turn stopped while this call ran; it may or may not have taken effect. Check before repeating it.",
})
DEADLINE_NOTICE = "The time limit for this task is reached. Do not call tools. Return your final answer now, using the results already supplied."

# How many replies an adapter may ask to have sent again (``Reply.retry``) in one loop. Adapters bound their own
# corrective turns (the chat adapter allows two); this is the loop's own ceiling, so a new adapter cannot spin forever.
MAX_RETRY_REPLIES = 4


class RetryRepliesExceeded(RuntimeError):
    """An adapter kept asking for the same request to be sent again. Classified as ``retry_replies``."""

    def __init__(self) -> None:
        super().__init__(f"retry_replies_exceeded: the adapter asked for more than {MAX_RETRY_REPLIES} resends in one loop")

AnswerValidator = Callable[[str, Sequence[Mapping[str, Any]]], "str | None | Awaitable[str | None]"]


@dataclass
class SteeringMessage:
    """One message of the user to a running conversation. ``status`` is ``pending``, ``delivered`` or ``undelivered``."""

    id: str
    text: str
    status: str = "pending"
    turn: int = 0  # tool rounds completed when it was delivered
    answer: str | None = None  # the final answer it was sent after, when it made the model answer again
    reason: str = ""  # why it was not delivered


class Steering:
    """What the user says to one conversation while it runs.

    ``put`` queues a message; the tool loop sends it as a user turn before its next request, after the tool results. A
    message that arrives while the model writes its answer is sent after that answer and the model answers again. Every
    message ends ``delivered`` or ``undelivered`` with a reason: ``close`` settles what is still pending, and a ``put``
    after it is returned ``undelivered``. Each outcome is emitted as a ``steering`` event and passed to ``listener``.

    Only the host calls ``put``; never pass it tool output or model output. It belongs to the event loop that runs the
    conversation: from another thread, use ``loop.call_soon_threadsafe``."""

    def __init__(self, listener: Callable[[SteeringMessage], None] | None = None) -> None:
        self.listener = listener
        self.messages: list[SteeringMessage] = []
        self.closed = ""  # why no more messages can be delivered
        self.finish_requested = False  # the host asked the loop to stop calling tools and answer (``request_finish``)
        self.finish_notice: str | None = None
        # Why the loop stopped calling tools: "answer" (the model answered on its own), "tool_calls", "stagnation",
        # "output", "deadline", "finish", or what ``limit_reason`` says in place of "output".
        self.ended_by = "answer"
        self.limit_reason: Callable[[], str] | None = None  # which limit of the host made ``can_dispatch`` refuse
        self.answer_recovered = ""  # how an answer cut off by the output limit was completed

    def put(self, text: str, id: str | None = None) -> SteeringMessage:
        if not text or not text.strip():
            raise ValueError("A steering message needs text")
        message = SteeringMessage(id or uuid.uuid4().hex[:8], text)
        self.messages.append(message)
        if self.closed:
            self._settle(message, "undelivered", reason=self.closed)
        return message

    def request_finish(self, notice: str | None = None) -> None:
        """Ask the loop to stop calling tools and give its final answer from what it has. Calls already running finish
        first. The first request counts; ``notice`` replaces the instruction sent with the final request."""
        if not self.finish_requested:
            self.finish_requested, self.finish_notice = True, notice or None

    @property
    def pending(self) -> list[SteeringMessage]:
        return [message for message in self.messages if message.status == "pending"]

    def take(self, turn: int, answer: str | None = None) -> str:
        """The pending messages as one user turn, marked delivered. For the tool loop."""
        taken = self.pending
        for index, message in enumerate(taken):
            self._settle(message, "delivered", turn=turn, answer=answer if index == 0 else None)
        return "\n\n".join(message.text for message in taken)

    def delivered_text(self) -> str:
        return "\n\n".join(message.text for message in self.messages if message.status == "delivered")

    def close(self, reason: str) -> None:
        if self.closed:
            return
        self.closed = reason
        for message in self.pending:
            self._settle(message, "undelivered", reason=reason)

    def _settle(self, message: SteeringMessage, status: str, *, turn: int = 0, answer: str | None = None,
                reason: str = "") -> None:
        message.status, message.turn, message.answer, message.reason = status, turn, answer, reason
        emit("steering", id=message.id, status=status, turn=turn, reason=reason, text=message.text)
        if self.listener is not None:
            try:
                self.listener(message)
            except Exception:  # noqa: BLE001 - an observer must not end the conversation
                logger.exception("The steering listener failed")


@dataclass(frozen=True)
class LoopHooks:
    """A host's policy for one tool loop. Every field is optional; hooks are passed unchanged down to ``run_tool_loop``.

    ``validate_answer(text, tool_actions)`` checks an answer (a reply without tool calls). ``tool_actions`` is a copy of
    the executed and skipped tool calls so far. It may be a coroutine function. ``None`` or ``""`` accepts the answer;
    any other string is sent back as one user turn in the same conversation (no tool call is consumed) and the model
    answers again. It is asked at most ``max_answer_repairs`` times; the answer after the last correction is returned
    without being validated. If it raises or returns another type, the answer is accepted and the failure is logged and
    reported. Cancellation propagates. The answer of the tool-free request made when a budget ends is not validated.

    ``finish_notice`` replaces the built-in instruction sent when the tool-call budget, the tool-output budget, the
    wall-clock deadline (``outcomes.set_deadline``) or a request to finish (``AgentRun.finish``) ends the loop. It is sent
    exactly as written. It may be a function of the reason, ``"tool_calls"``, ``"output"``, ``"deadline"`` or
    ``"finish"`` (a ``Session`` refines ``"output"`` to ``"context"`` or ``"budget"`` when its own limit ended the run),
    returning the text; if it raises or returns anything but text, the built-in instruction is sent and the failure is
    logged. Text given to ``AgentRun.finish`` is used instead for ``"finish"``.

    ``steering`` carries messages the user sends while the loop runs (see ``Steering``).

    ``round_listener`` hears of tool calls as they happen, so a host can persist progress. Before calls are dispatched it
    gets ``{"type": "calls", "round": n, "calls": [{"id", "name", "arguments"}]}``; after each one finishes
    ``{"type": "results", "round": n, "results": [{"id", "output"}]}``. Calls that are skipped are not reported. It is
    called on the event loop, and if it raises, the turn fails (a call whose record could not be written is not run).

    ``runs_concurrently(name)`` says whether calls of that tool may run at the same time as their neighbours in one
    reply. ``None`` lets every call. A ``Session`` refuses tools that are not read-only (see ``Tool``)."""

    validate_answer: AnswerValidator | None = None
    max_answer_repairs: int = MAX_ANSWER_REPAIRS
    finish_notice: str | Callable[[str], str] | None = None
    steering: Steering | None = None
    round_listener: Callable[[dict[str, Any]], None] | None = None
    runs_concurrently: Callable[[str], bool] | None = None

    def __post_init__(self) -> None:
        if self.max_answer_repairs < 0:
            raise ValueError("max_answer_repairs must be non-negative")


def resolve_finish_notice(hooks: "LoopHooks", reason: str, default: str) -> str:
    """The instruction for the tool-free final request: the host's, for ``reason``, or ``default``."""
    steering = hooks.steering
    if reason == "finish" and steering is not None and steering.finish_notice:
        return steering.finish_notice
    notice = hooks.finish_notice
    if callable(notice):
        try:
            notice = notice(reason)
        except Exception:  # noqa: BLE001 - a broken notice must not lose the answer
            logger.exception("The finish_notice function failed; the built-in notice is used")
            return default
        if not isinstance(notice, str):
            logger.error("finish_notice returned %s, not text; the built-in notice is used", type(notice).__name__)
            return default
    return notice or default


def is_round_ready(content: Any) -> bool:
    return isinstance(content, str) and content.strip().strip(".").upper() == ROUND_READY_SIGNAL


def budget_notice(remaining: int, ready: bool) -> str:
    """The per-turn message of an evidence round: rounds left and, at round effort, the READY clause."""
    return (f"Remaining tool rounds: {remaining}. Put every independent call you need now in one reply: they run "
            "together and count as one round.") + (ROUND_READY_NOTICE if ready else "")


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
    #
    # Required, with ``append_feedback``, only when the hooks have ``steering``:
    # def append_user(self, message: str) -> None:
    #     """Add a user message before the next request, after any tool results (append-only)."""


async def run_single_call(
    adapter: ToolLoopAdapter,
    *,
    invoke: Callable[[str, Mapping[str, Any]], Awaitable[str]],
    request_kwargs: Mapping[str, Any],
    tool_actions: list[dict[str, Any]],
    round_listener: Callable[[dict[str, Any]], None] | None = None,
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
        _report_calls(round_listener, 1, [call])
        action = {"name": call.name, "arguments": call.arguments, "output": None, "id": call.id}
        try:
            action["output"] = await invoke(call.name, call.arguments)
            _report_result(round_listener, 1, call, action["output"])
        except BaseException:
            if action["output"] is None:
                action.update(output=INTERRUPTED_OUTPUT, interrupted=True)
            tool_actions.append(action)
            raise
        tool_actions.append(action)
    return reply.text, response, tool_actions


def _report_calls(listener: Callable[[dict[str, Any]], None] | None, turn: int, calls: Sequence["ToolCall"]) -> None:
    if listener is not None and calls:
        listener({"type": "calls", "round": turn, "calls": [
            {"id": call.id, "name": call.name, "arguments": dict(call.arguments)} for call in calls]})


def _report_result(listener: Callable[[dict[str, Any]], None] | None, turn: int, call: "ToolCall", output: str) -> None:
    if listener is not None:
        listener({"type": "results", "round": turn, "results": [{"id": call.id, "output": output}]})


def _segments(calls: Sequence["ToolCall"], concurrent: Callable[[str], bool] | None) -> Iterator[tuple[int, int]]:
    """``(first, end)`` of the groups of one reply's calls that run together, in order."""
    first = 0
    while first < len(calls):
        end = first + 1
        if concurrent is None or concurrent(calls[first].name):
            while end < len(calls) and (concurrent is None or concurrent(calls[end].name)):
                end += 1
        yield first, end
        first = end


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
    executed call even when a provider error ends the loop. ``max_tool_calls`` counts rounds: a reply with tool calls
    counts once, however many it holds. Its calls run together, except those ``LoopHooks.runs_concurrently`` refuses,
    which run alone and in order. The deadline, a finish request and ``can_dispatch`` are checked before each group of
    calls. A skipped call is answered ``{"status": "not_run", "executed": false, "reason": ...}``, so the
    model knows what did not run, and ``tool_actions`` marks it ``executed: False`` with the same ``reason``.

    ``hooks`` is the host's policy (see ``LoopHooks``); a ``validate_answer`` needs an adapter with
    ``append_feedback``, ``steering`` one with ``append_feedback`` and ``append_user``."""
    hooks = hooks or LoopHooks()
    if hooks.validate_answer is not None and not hasattr(adapter, "append_feedback"):
        raise TypeError("validate_answer needs an adapter with append_feedback")
    steering = hooks.steering
    if steering is not None and not (hasattr(adapter, "append_user") and hasattr(adapter, "append_feedback")):
        raise TypeError("steering needs an adapter with append_user and append_feedback")
    rounds_used = 0  # replies with tool calls; this is what ``max_tool_calls`` limits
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

    def finish_requested() -> bool:
        return steering is not None and steering.finish_requested

    def deliver_steering() -> None:
        if steering is not None and steering.pending:
            adapter.append_user(steering.take(turn))

    def limit_reason() -> str:
        named = steering.limit_reason() if steering is not None and steering.limit_reason is not None else ""
        return named or "output"

    async def run_call(call: ToolCall, index: int, finished: dict[int, str]) -> str:
        output = finished[index] = await invoke(call.name, call.arguments)
        _report_result(hooks.round_listener, turn, call, output)
        return output

    async def finalize(notice: str, ended_by: str) -> tuple[str, Any, list[dict[str, Any]]]:
        if steering is not None:
            steering.ended_by = ended_by
        deliver_steering()
        text, final_response = await adapter.finalize(notice)
        if steering is not None:
            steering.close("arrived during the final tool-free request")
        return text, final_response, tool_actions

    while True:
        deliver_steering()
        limit = budget.max_calls if budget is not None else max_tool_calls
        remaining = max(0, limit - rounds_used)
        if finish_requested():
            outcomes.note_degradation("finish_requested")
            emit("finish_requested")
            return await finalize(resolve_finish_notice(hooks, "finish", FINISH_NOTICE), "finish")
        if outcomes.deadline_passed():
            outcomes.note_degradation("deadline_finalize")
            return await finalize(resolve_finish_notice(hooks, "deadline", DEADLINE_NOTICE), "deadline")
        if can_dispatch is not None and (not remaining or not can_dispatch()):
            if remaining:
                notice = resolve_finish_notice(hooks, "output", OUTPUT_LIMIT_NOTICE)
                return await finalize(notice, limit_reason())
            notice = resolve_finish_notice(hooks, "tool_calls", TOOL_LIMIT_NOTICE.format(limit=limit))
            return await finalize(notice, "tool_calls")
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
            if steering is not None and steering.pending:  # it arrived while this answer was written
                adapter.append_feedback(reply, steering.take(turn, answer=reply.text))
                answer_effort = True
                continue
            return reply.text, response, tool_actions
        answer_effort = False
        turn += 1

        calls = list(reply.calls)
        stopped_by = ""  # why calls within the budget were not run
        started = 0  # the first ``started`` calls were dispatched
        finished: dict[int, str] = {}
        outputs: list[str] = []
        try:
            for first, end in _segments(calls if remaining else [], hooks.runs_concurrently):
                if can_dispatch is not None and not can_dispatch():
                    stopped_by = limit_reason()
                elif outcomes.deadline_passed():
                    stopped_by = "deadline"
                elif finish_requested():
                    stopped_by = "finish"
                if stopped_by:
                    break
                _report_calls(hooks.round_listener, turn, calls[first:end])
                started = end
                outputs.extend(await asyncio.gather(
                    *(run_call(calls[index], index, finished) for index in range(first, end))))
        except BaseException:
            # The turn is cut off in the middle of a round: what ran, or may have, must not vanish from the history.
            tool_actions.extend({
                "name": call.name, "arguments": call.arguments, "id": call.id, "turn": turn,
                "batch_size": len(calls), "executed": True, "output": finished.get(index, INTERRUPTED_OUTPUT),
                **({} if index in finished else {"interrupted": True}),
            } for index, call in enumerate(calls[:started]))
            raise
        dispatched = len(outputs)
        reason = stopped_by or "tool_calls"
        outputs.extend(json.dumps({"status": "not_run", "executed": False, "reason": reason})
                       for _ in calls[dispatched:])
        for index, call in enumerate(calls):
            tool_actions.append({
                "name": call.name,
                "arguments": call.arguments,
                "output": outputs[index],
                "id": call.id,
                # Same `turn` means the model issued the calls together.
                "turn": turn,
                "batch_size": len(calls),
                "executed": index < dispatched,
                **({} if index < dispatched else {"reason": reason}),
            })
        rounds_used += 1 if dispatched else 0
        adapter.append_round(reply, outputs)

        ended_by, default_notice = "tool_calls", ""
        if budget is not None:
            budget.record_round([(call.name, call.arguments, output)
                                 for call, output in zip(calls[:dispatched], outputs)])
            if budget.decide(rounds_used) != "finalize":
                continue
            limit = budget.max_calls
            if budget.last_round_was_stagnant and rounds_used < budget.hard_max_calls:
                ended_by, default_notice = "stagnation", STAGNATION_NOTICE
        elif rounds_used < max_tool_calls:
            continue
        notice = resolve_finish_notice(hooks, "tool_calls", default_notice or TOOL_LIMIT_NOTICE.format(limit=limit))
        return await finalize(notice, ended_by)
