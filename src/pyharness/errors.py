"""Friendly, stable error classification for long-running CLI/REPL sessions.

The purpose of this module is to keep interactive sessions (REPL, scripts) alive
when the underlying infrastructure fails transiently -- for example when the user
loses network connectivity and the LLM/graph providers raise opaque connection
errors. Instead of letting an opaque ``Connection error.`` bubble up, we map the
exception to a concise, actionable message and indicate whether a retry is likely
to help.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

class DeadlineExceeded(Exception):
    """The task's wall-clock budget ran out where the work cannot continue (see ``outcomes.set_deadline``).

    Not retryable and not a ``RuntimeError``: repeating the attempt would only spend the time again."""

    def __init__(self, message: str) -> None:
        super().__init__(f"deadline_exceeded: {message}")


_RETRY_AFTER_RE = re.compile(r"try again in\s+([\d.]+)\s*s", re.IGNORECASE)
# Server-side "try later" statuses: bad gateway, unavailable, gateway timeout and the 529 "overloaded" some providers send.
OVERLOADED_STATUS_CODES = frozenset({502, 503, 504, 529})

# Exception types that indicate the network/proxy/DNS layer failed. Imported
# lazily so importing this module never depends on optional provider packages.
_CONNECTION_EXCEPTIONS: tuple[type[BaseException], ...] | None = None


def _connection_exception_types() -> tuple[type[BaseException], ...]:
    """Return the network/transport exception classes we recognize.

    The list is resolved once, lazily. Wrappers change across provider SDK
    versions, so we match on both the concrete classes we know and a name
    suffix heuristic for anything we have not seen yet.
    """
    global _CONNECTION_EXCEPTIONS
    if _CONNECTION_EXCEPTIONS is not None:
        return _CONNECTION_EXCEPTIONS

    types: list[type[BaseException]] = []

    # Neither httpx nor httpx2/httpcore2 is a hard dependency of this module, so an
    # absent one must not take the whole function down: a bare `import httpx` here once
    # turned a normal, retryable connection error into a hard crash of the one job this
    # module has, keeping a long-running session alive through transient failures.
    for httpx_module_name in ("httpx", "httpx2"):
        try:
            httpx_module = __import__(httpx_module_name)  # noqa: PLC0415 (lazy optional dependency)
        except ImportError:  # pragma: no cover - optional
            continue
        for attr in (
            "ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout",
            "PoolTimeout", "ProxyError", "NetworkError", "RemoteProtocolError",
            "TransportError",
        ):
            candidate = getattr(httpx_module, attr, None)
            if isinstance(candidate, type):
                types.append(candidate)

    for httpcore_module_name in ("httpcore", "httpcore2"):
        try:
            httpcore_module = __import__(httpcore_module_name)  # noqa: PLC0415 (lazy optional dependency)
            types.append(httpcore_module.ConnectError)
        except Exception:  # pragma: no cover - optional
            pass

    _CONNECTION_EXCEPTIONS = tuple(types)
    return _CONNECTION_EXCEPTIONS


def _is_connection_error(exc: Exception) -> bool:
    """Return True when ``exc`` (or its cause chain) is a transport/network error."""
    if isinstance(exc, _connection_exception_types()):
        return True

    # Match by class name suffix to catch provider wrappers (e.g.
    # APIConnectionError, ConnectError, TransportError) that we could not import.
    for cls in type(exc).__mro__:
        name = cls.__name__
        if name in {"APIConnectionError", "ConnectError", "ConnectTimeout", "ProxyError", "TransportError", "NetworkError"}:
            return True
    # Walk the __cause__/__context__ chain for wrapped connect failures.
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        return _is_connection_error(cause)
    context = getattr(exc, "__context__", None)
    if context is not None and context is not exc:
        return _is_connection_error(context)
    return False


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True for a 429 rate-limit response.

    This is as transient as a connection error -- the provider is explicitly
    saying "retry shortly", usually with the exact wait time in the message
    (see retry_delay_hint) -- yet it was never classified as retryable here,
    so a 429 aborted the whole session instead of backing off and continuing.
    """
    name = type(exc).__name__
    if name == "RateLimitError":
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    message = str(exc)
    return "rate_limit_exceeded" in message or "Rate limit reached" in message


def retry_delay_hint(exc: Exception) -> float | None:
    """Parse the provider's own suggested wait time out of a rate-limit
    error message (e.g. "...Please try again in 4.172s.") when present, so a
    retry can wait exactly that long instead of guessing with generic
    exponential backoff. A ``Retry-After`` header in seconds counts as the provider's own hint too."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    header = headers.get("retry-after") if headers is not None else None
    if header:
        try:
            return max(0.0, float(header))
        except (TypeError, ValueError):
            pass  # an HTTP-date form is not honoured; the message hint or the backoff applies
    match = _RETRY_AFTER_RE.search(str(exc))
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def _is_empty_response(exc: Exception) -> bool:
    """Return True when the provider returned no usable assistant content."""
    name = type(exc).__name__
    if name == "EmptyLLMResponseError":
        return True
    message = str(exc).lower()
    return "empty_response" in message or "no assistant content" in message


def friendly_error_message(exc: Exception) -> str:
    """Return a concise, stable, user-facing message for ``exc``.

    Network/connectivity failures get an actionable offline message; everything
    else is reported with its class name so it stays debuggable without dumping
    a full traceback to the terminal.
    """
    if _is_connection_error(exc):
        return (
            "Connection unavailable (offline or provider unreachable). "
            "Check your network and try again in a moment."
        )
    if _is_empty_response(exc):
        return "The model returned no response text. This is usually transient; please retry."
    message = str(exc).strip()
    if message:
        return message
    return type(exc).__name__


def log_error_quietly(exc: Exception, context: str = "operation") -> str:
    """Log the full detail but return a short friendly message for the user.

    An interactive session should not print a giant traceback for every
    transient provider failure, yet the detail must not be lost -- it is logged
    at DEBUG level for the logs file.
    """
    logger.debug("REPL %s failed: %s (%s)", context, exc, type(exc).__name__, exc_info=True)
    return friendly_error_message(exc)


def retry_hint(exc: Exception) -> str:
    """Return a short retry guidance suffix for ``exc``."""
    if is_overloaded_error(exc):
        return " The provider reported it is overloaded; run the same command again in a few minutes."
    if is_retryable(exc):
        return " You can simply run the same command again once connectivity returns."
    return ""


def is_retryable(exc: Exception) -> bool:
    """Return True when retrying the operation is likely to help.

    Network/connectivity failures and empty model responses are inherently
    transient; everything else (contract errors, validation failures) is not
    helped by an immediate silent retry.
    """
    return (
        _is_connection_error(exc) or _is_empty_response(exc) or _is_rate_limit_error(exc) or is_overloaded_error(exc)
    )


def is_overloaded_error(exc: Exception) -> bool:
    """True when the provider says it is overloaded or temporarily unavailable (502/503/504/529).

    Unlike a dropped connection, a retry right away usually meets the same overload, so callers wait
    much longer between attempts than for other transient errors."""
    if getattr(exc, "status_code", None) in OVERLOADED_STATUS_CODES:
        return True
    message = str(exc).lower()
    return "overloaded_error" in message or "platform overloaded" in message


def format_repl_error(exc: Exception, context: str = "operation") -> str:
    """Combine classification, logging, and retry hint into one printed line."""
    return friendly_error_message(exc) + retry_hint(exc)


__all__ = [
    "friendly_error_message",
    "log_error_quietly",
    "retry_hint",
    "is_retryable",
    "is_overloaded_error",
    "retry_delay_hint",
    "format_repl_error",
]
