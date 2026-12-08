from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pyharness.errors import DeadlineExceeded, is_retryable
from pyharness import outcomes
from pyharness.budgets import BudgetExceededError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Streamed event envelope
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepEvent:
    """One granular unit of the agent stream.

    kind is one of:
      "thought"     -- a step log / status line (was: logger.debug / _progress calls)
      "tool_call"    -- a tool the agent invoked, with its arguments
      "tool_result"  -- the output of a tool call
      "retry"        -- a contract-validation or transient-provider retry
      "final"        -- the loop's terminal result (success OR the bounded
                        fallback error object -- both are "final", exactly
                        like the original functions always returned
                        *something* rather than raising after exhausting
                        retries)
    """

    kind: str
    context_id: str
    data: Any = None
    attempt: int | None = None


# ---------------------------------------------------------------------------
# Unified bounded-retry agent step
# ---------------------------------------------------------------------------

RetryDirectiveBuilder = Callable[[str, int, str], str]
FallbackBuilder = Callable[[str], Mapping[str, Any]]


async def agent_loop(
    *,
    context_id: str,
    max_attempts: int,
    step: Callable[[int, str], Awaitable[Mapping[str, Any]]],
    initial_directive: str = "",
    retryable_contract_errors: tuple[type[BaseException], ...] = (
        ValueError,
        json.JSONDecodeError,
        RuntimeError,
    ),
    build_retry_directive: RetryDirectiveBuilder | None = None,
    build_fallback: FallbackBuilder | None = None,
    on_attempt_start: str | None = "attempt {attempt}/{max_attempts}",
) -> AsyncIterator[StepEvent]:
    """Run ``step`` up to ``max_attempts`` times, streaming progress.

    ``step(attempt, directive)`` performs exactly one unit of agent work
    (one LLM call + parse + validate, or one full craft/send/analyze turn)
    and either returns the successful result dict or raises. This
    preserves the *exact* three-tier exception handling every original
    call site used:

      * ``retryable_contract_errors`` (default: ValueError, JSONDecodeError,
        RuntimeError) -> the model's response failed contract validation.
        Logged as a warning, ``build_retry_directive`` (if given) rebuilds
        the directive/context text for the next attempt.
      * any other ``Exception`` -> checked against ``is_retryable``. Not
        retryable -> re-raised immediately (unchanged from every original
        call site). Retryable -> logged and retried unchanged.
      * attempts exhausted -> ``build_fallback(last_error)`` produces the
        same kind of degraded-but-well-formed result object the originals
        returned (e.g. ``{"decision": "error", ...}``).

    Nothing here decides *what* a step does -- that keeps this generic
    enough to host any single-answer task or multi-step turn
    without losing any of their distinct side effects (tracing, JSON
    parsing, contract models), which stay in the caller-supplied ``step``.
    """
    last_error = "unknown agent failure"
    last_class = "other"
    directive = initial_directive
    attempt = 0

    while attempt < max_attempts:
        attempt += 1
        if on_attempt_start:
            yield StepEvent(
                "thought", context_id,
                on_attempt_start.format(attempt=attempt, max_attempts=max_attempts),
                attempt=attempt,
            )
        try:
            result = await step(attempt, directive)
        except BudgetExceededError as exc:
            last_error = str(exc)
            last_class = "budget"
            outcomes.note_failure(last_class)
            break
        except DeadlineExceeded as exc:
            last_error = str(exc)
            last_class = "deadline"
            outcomes.note_failure(last_class)
            break
        except retryable_contract_errors as exc:
            last_error = str(exc)
            last_class = outcomes.classify_failure(last_error, truncated=outcomes.truncated())
            outcomes.note_failure(last_class)
            logger.warning(
                "Agent attempt %d/%d failed contract validation for '%s': %s",
                attempt, max_attempts, context_id, exc,
            )
            yield StepEvent("retry", context_id, {"reason": "contract_validation", "error": last_error}, attempt=attempt)
            if build_retry_directive is not None:
                directive = build_retry_directive(directive, attempt, last_error)
            continue
        except Exception as exc:  # noqa: BLE001 - deliberate: mirrors original catch-all
            if not is_retryable(exc):
                raise
            last_error = str(exc)
            last_class = outcomes.classify_failure(last_error, provider=True)
            outcomes.note_failure(last_class)
            logger.warning(
                "Agent attempt %d/%d failed for '%s' (transient provider error): %s",
                attempt, max_attempts, context_id, exc,
            )
            yield StepEvent("retry", context_id, {"reason": "transient_provider_error", "error": last_error}, attempt=attempt)
            continue
        else:
            yield StepEvent("final", context_id, result, attempt=attempt)
            return

    outcomes.mark_failed()
    fallback = build_fallback(last_error) if build_fallback is not None else {
        "decision": "error",
        "error": last_error,
    }
    if isinstance(fallback, Mapping):
        fallback = {**fallback, "failure_class": fallback.get("failure_class", last_class)}
    yield StepEvent("final", context_id, fallback, attempt=max_attempts)
