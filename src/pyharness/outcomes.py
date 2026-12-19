"""Per-stage outcome records: what each agent stage cost, how it failed, and what degraded it.

A workflow stage opens ``collect_stage``. The provider layer and the
agent loop report into whichever stage is active in the current context, so no signature between the
router, runtime and agents has to carry the record. Reports made outside a stage are ignored.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any

from pyharness.errors import is_retryable

_LENGTH = frozenset({"length", "max_tokens", "max_output_tokens", "incomplete"})
_COMPLETE = frozenset({"stop", "tool_calls", "end_turn", "tool_use", "completed", "stop_sequence"})


def normalize_finish_reason(reason: Any) -> str:
    """Map a provider finish/stop reason onto complete | length | tool_error | content_filter | unknown."""
    text = str(reason or "").strip().lower()
    if text in _LENGTH:
        return "length"
    if text in _COMPLETE:
        return "complete"
    if text == "malformed_function_call":
        return "tool_error"
    if text == "content_filter":
        return "content_filter"
    return "unknown"


def finish_reason_of(response: Any) -> str | None:
    """Read the raw finish reason from a Chat Completions, Responses or Anthropic Messages reply."""
    if not isinstance(response, Mapping):
        return None
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        return choices[0].get("finish_reason")
    if response.get("stop_reason"):
        return response["stop_reason"]
    if response.get("status") == "incomplete":
        details = response.get("incomplete_details")
        return (details.get("reason") if isinstance(details, Mapping) else None) or "incomplete"
    if response.get("status"):
        return response["status"]
    return None


def classify_failure(error: str, *, truncated: bool = False, provider: bool = False) -> str:
    """schema | empty | unparseable | truncated | tool_error | provider | deadline | retry_replies | other."""
    text = str(error)
    if text.startswith("deadline_exceeded"):
        return "deadline"
    if text.startswith("retry_replies_exceeded"):
        return "retry_replies"
    if text.startswith("empty_response"):
        return "empty"
    if provider:
        return "provider"
    if "malformed_function_call" in text:
        return "tool_error"
    schema = text.startswith("response_contract_invalid")
    unparseable = "No '{' found" in text or "Could not find a valid JSON" in text or "must be a JSON object" in text
    if truncated and (schema or unparseable):
        return "truncated"  # a length-limited response is the likelier cause than the model's formatting
    if schema:
        return "schema"
    return "unparseable" if unparseable else "other"


def failure_fields(exc: BaseException) -> dict[str, Any]:
    """The record of a crashed unit of work: ``failure_class`` and, for an HTTP failure, ``provider_status``."""
    status = getattr(exc, "status_code", None)
    fields: dict[str, Any] = {
        "failure_class": classify_failure(str(exc), provider=status is not None or is_retryable(exc)),
    }
    if status is not None:
        fields["provider_status"] = status
    return fields


class StageCollector:
    def __init__(self, stage: str, context_id: str) -> None:
        self.stage = stage
        self.context_id = context_id
        self.evidence_ids: list[str] = []
        self._calls = 0
        self._latency = 0.0
        self._models: list[str] = []
        self._tokens = {"in": 0, "out": 0, "cached": 0, "reasoning": 0}
        self._cost: float | None = 0.0
        self._unknown_requests = 0
        self._failures: list[str] = []
        self._degradations: list[str] = []
        self._finish: list[str] = []
        self._failed = False
        self._audit_calls: list[str] = []

    def mark_failed(self) -> None:
        self._failed = True

    def summary(self, **extra: Any) -> dict[str, Any]:
        reasons = [normalize_finish_reason(item) for item in self._finish]
        if "length" in reasons:
            completion = "length"
        elif "tool_error" in reasons:
            completion = "tool_error"
        elif reasons and all(item == "complete" for item in reasons):
            completion = "complete"
        else:
            completion = "unknown" if not reasons else next(item for item in reasons if item != "complete")
        return {
            "stage": self.stage,
            "context_id": self.context_id,
            "status": "failed" if self._failed else "recovered" if self._failures else "ok",
            "attempts": self._calls,
            "failure_class": self._failures[-1] if self._failures else None,
            "failures": list(self._failures),
            "completion_status": completion,
            "tokens_in": self._tokens["in"],
            "tokens_out": self._tokens["out"],
            "tokens_cached": self._tokens["cached"],
            "tokens_reasoning": self._tokens["reasoning"],
            "cost": self._cost,
            "requests_usage_unknown": self._unknown_requests,  # not in the token counts or cost
            "latency_s": round(self._latency, 3),
            "models": list(self._models),
            "degradations": list(self._degradations),
            "evidence_ids_in_context": list(self.evidence_ids),
            # ``<manifest stem>#<invocation id>`` of every audit record this stage wrote (benchmark provenance).
            "audit_calls": list(self._audit_calls),
            **extra,
        }


_current: ContextVar[StageCollector | None] = ContextVar("stage_outcome_collector", default=None)


def current() -> StageCollector | None:
    return _current.get()


@contextmanager
def collect_stage(stage: str, context_id: str) -> Iterator[StageCollector]:
    collector = StageCollector(stage, context_id)
    token = _current.set(collector)
    try:
        yield collector
    finally:
        _current.reset(token)


# The context ID from AgentRuntime.execute scopes tool caches to a single conversation.
_current_context_id: ContextVar[str | None] = ContextVar("llm_conversation_context_id", default=None)


def current_context_id() -> str | None:
    return _current_context_id.get()


@contextmanager
def track_context(context_id: str) -> Iterator[None]:
    token = _current_context_id.set(context_id)
    try:
        yield
    finally:
        _current_context_id.reset(token)


# A wall-clock budget for the work running in this context, as a ``time.monotonic()`` instant.
_deadline: ContextVar[float | None] = ContextVar("pyharness_deadline", default=None)


def set_deadline(seconds: float | None, *, detached: bool = False) -> Token | None:
    """Give the work in this context ``seconds`` from now; ``None`` sets nothing. Pass the result to ``reset_deadline``.

    A nested budget never extends an enclosing one, unless it is ``detached``: work that has a budget of its own (a tool
    running a whole conversation) then ends by that budget and not by the enclosing one. The tool loop checks it before each request and each tool call, and
    the provider layer before each retry of a request; a request already in flight runs to its own timeout."""
    if seconds is None:
        return None
    if seconds <= 0:
        raise ValueError("a deadline must be a positive number of seconds")
    limit = time.monotonic() + seconds
    outer = _deadline.get()
    return _deadline.set(limit if outer is None or detached else min(outer, limit))


def reset_deadline(token: Token | None) -> None:
    if token is not None:
        _deadline.reset(token)


@contextmanager
def deadline_scope(seconds: float | None, *, detached: bool = False) -> Iterator[None]:
    token = set_deadline(seconds, detached=detached)
    try:
        yield
    finally:
        reset_deadline(token)


def deadline_passed() -> bool:
    limit = _deadline.get()
    return limit is not None and time.monotonic() >= limit


def note_call(task: str, model: str, seconds: float) -> None:
    """One LLM invocation (an agent attempt, including its tool rounds and HTTP retries)."""
    collector = current()
    if collector is None:
        return
    collector._calls += 1
    collector._latency += max(0.0, seconds)
    if model and model not in collector._models:
        collector._models.append(model)


def note_usage(usage: Mapping[str, Any], cost: float | None) -> None:
    """One successful provider request; ``cost`` is None when the model has no declared pricing."""
    collector = current()
    if collector is None:
        return
    tokens = collector._tokens
    tokens["in"] += int(usage.get("input_tokens") or 0)
    tokens["out"] += int(usage.get("output_tokens") or 0)
    tokens["cached"] += int((usage.get("input_token_details") or {}).get("cache_read") or 0)
    tokens["reasoning"] += int((usage.get("output_token_details") or {}).get("reasoning") or 0)
    collector._cost = None if cost is None or collector._cost is None else collector._cost + cost


def note_unknown_usage() -> None:
    """One provider request that may have been billed and returned no usage."""
    collector = current()
    if collector is not None:
        collector._unknown_requests += 1


def note_audit_call(reference: str) -> None:
    """Remember the audit record written for one LLM invocation of the active stage."""
    collector = current()
    if collector is not None and reference not in collector._audit_calls:
        collector._audit_calls.append(reference)


def note_failure(failure_class: str) -> None:
    collector = current()
    if collector is not None:
        collector._failures.append(failure_class)


def mark_failed() -> None:
    collector = current()
    if collector is not None:
        collector.mark_failed()


def note_degradation(name: str) -> None:
    collector = current()
    if collector is not None and name not in collector._degradations:
        collector._degradations.append(name)


def note_finish_reason(reason: Any) -> None:
    collector = current()
    if collector is not None and reason:
        collector._finish.append(str(reason))


def truncated() -> bool:
    """True when any response in the active stage was cut off by the output limit."""
    collector = current()
    return collector is not None and any(normalize_finish_reason(item) == "length" for item in collector._finish)
