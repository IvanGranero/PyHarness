from __future__ import annotations

import asyncio
import copy
from contextvars import ContextVar
import hashlib
import inspect
import json
import logging
import os
import random
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from datetime import datetime
from typing import Any

import httpx

from pyharness.errors import DeadlineExceeded, _is_connection_error, is_overloaded_error, is_retryable, retry_delay_hint
from pyharness import events, outcomes
from pyharness import structured
from pyharness.capabilities import DEFAULT_CAPABILITIES, REASONING_LEVELS, ModelCapabilities
from pyharness.audit import AuditStore
from pyharness.tool_loop import LoopHooks, run_single_call, run_tool_loop
from pyharness.providers import wire
from pyharness.tool_dispatch import ToolHandler, invoke_tool_handler
from pyharness.providers.wire import (
    ChatMessage, ToolDefinition,
    EmptyLLMResponseError, RequestOptions, _AnthropicLoop, _ChatLoop, _ResponsesLoop,
    _is_anthropic_messages_style,
)
from pyharness.tool_history import HistoryRecord, normalize_history

logger = logging.getLogger(__name__)

__all__ = ["LLMClient", "ProviderConnectionError", "ProviderHTTPError", "ProviderTimeoutError", "RequestOptions"]

UsageCallback = Callable[[Mapping[str, Any], float], None | Awaitable[None]]

REASONING_DISABLED_WITH_TOOLS = "reasoning_disabled_with_tools"

_CONTINUE_NOTICE = (
    "Your previous message was cut off by the output limit. Continue exactly from the last character, "
    "without repeating anything and without any introduction."
)
_RETRY_FINAL_NOTICE = (
    "Your previous attempt used the whole output limit before producing an answer. Do not call tools. "
    "Return only the complete final answer now."
)
# A reasoning model that spends the whole output limit thinking leaves no answer. The retry gets the end of that
# thinking back, so it concludes instead of thinking the problem through a second time.
_RETRY_AFTER_THINKING_NOTICE = (
    "Your previous attempt used the whole output limit while thinking, before producing an answer. The end of that "
    "thinking is below: it is your own analysis, so keep its conclusions and do not redo it. Do not call tools. "
    "Return only the complete final answer now."
)
_THINKING_CHARS = 8000
_EVIDENCE_CHARS = 12000
_EVIDENCE_PER_CALL = 3000


def pool_rebuilds_remaining(max_rebuilds: int, already_rebuilt: bool) -> bool:
    """Return True when a pool rebuild is still allowed."""
    if already_rebuilt:
        return False
    return max_rebuilds > 0


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "__dict__"):
        return {str(key): _jsonable(item) for key, item in vars(value).items() if not key.startswith("_")}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)


class ProviderHTTPError(Exception):
    """Non-2xx provider response.

    Carries the attributes the SDK status errors used to expose (``status_code``, ``body``,
    ``response``) and the same ``Error code: <status> - <payload>`` message text, so the helpers
    in ``pyharness.errors`` can keep classifying failures by duck typing.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        body: Any = None,
        response: httpx.Response | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.body = body
        self.response = response


class ProviderConnectionError(Exception):
    """Transport-level failure: connect/read/write/protocol errors or an undecodable body.

    ``may_have_been_billed`` is False only when the request certainly never reached the provider."""

    def __init__(self, message: str, *, may_have_been_billed: bool = True) -> None:
        super().__init__(message)
        self.message = message
        self.may_have_been_billed = may_have_been_billed


class ProviderTimeoutError(ProviderConnectionError):
    """The request exceeded the configured httpx timeout."""


# An overloaded provider (502/503/504/529) is retried after a long wait, not at once: delay = base * 2**n
# (capped, or the provider's own Retry-After). Each attempt waits on the request gate and the pause waiter first,
# so the user can pause the app during the wait and no request is sent until it is resumed.
OVERLOAD_ATTEMPTS = 5
# A request that ran out of time is long by nature: repeating it costs as long again, so it is repeated once only
# (on a fresh connection pool, in case the connection was dead).
TIMEOUT_RETRIES = 1
OVERLOAD_BASE_DELAY_S = 20.0
OVERLOAD_MAX_DELAY_S = 120.0

# The request was never sent, so the provider cannot have billed it.
_NOT_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, httpx.ProxyError,
                    httpx.LocalProtocolError, httpx.UnsupportedProtocol)


def _is_retryable_error(exc: BaseException) -> bool:
    return isinstance(exc, ProviderConnectionError) or is_retryable(exc)


def _is_stale_connection_error(exc: BaseException) -> bool:
    return isinstance(exc, ProviderConnectionError) or _is_connection_error(exc)


_VERTEX_ANTHROPIC_VERSION = "vertex-2023-10-16"
_ANTHROPIC_HEADER_VERSION = "2023-06-01"


class _Pool:
    """One httpx connection pool plus the bookkeeping needed to retire it gracefully."""

    __slots__ = ("http", "inflight", "retired", "created")

    def __init__(self, http: httpx.AsyncClient) -> None:
        self.http = http
        self.inflight = 0
        self.retired = False
        self.created = time.monotonic()


class _ProviderClient:
    """Minimal JSON-over-HTTP client for one API key (non-streaming).
    """

    def __init__(
        self,
        *,
        api_style: str,
        api_key: str,
        base_url: str,
        query: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 300.0,
        max_connections: int = 50,
        vertex_project_id: str = "",
        vertex_region: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._transport = transport
        self._api_style = api_style
        self._base_url = base_url.rstrip("/")
        self._query = dict(query) if query else None
        self._timeout = timeout
        self._max_connections = max_connections
        self._vertex_project_id = vertex_project_id
        self._vertex_region = vertex_region
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if _is_anthropic_messages_style(api_style):
            self._headers["anthropic-version"] = _ANTHROPIC_HEADER_VERSION
        self._headers.update(headers or {})
        self._pool = self._new_pool()

    def _new_pool(self) -> _Pool:
        return _Pool(httpx.AsyncClient(
            headers=self._headers,
            timeout=httpx.Timeout(self._timeout, connect=10.0),
            limits=httpx.Limits(
                max_connections=self._max_connections,
                max_keepalive_connections=self._max_connections,
            ),
            follow_redirects=True,
            transport=self._transport,
        ))

    @staticmethod
    async def _close(pool: _Pool) -> None:
        try:
            await pool.http.aclose()
        except Exception:
            logger.debug("Error closing provider HTTP pool", exc_info=True)

    async def reset_pool(self, min_age: float = 2.0) -> bool:
        """Swap in a fresh connection pool; the old one closes once its in-flight requests finish.

        Concurrent requests that hit the same stale connection all ask for a reset; a pool younger
        than ``min_age`` seconds is left alone so they do not churn through pools. Returns True
        when the pool was actually replaced.
        """
        old = self._pool
        if time.monotonic() - old.created < min_age:
            return False
        self._pool = self._new_pool()
        old.retired = True
        if old.inflight == 0:
            await self._close(old)
        return True

    async def aclose(self) -> None:
        pool = self._pool
        pool.retired = True
        await self._close(pool)

    def _decode(self, response: httpx.Response) -> dict[str, Any]:
        try:
            data: Any = response.json()
        except ValueError:
            data = None
        if not response.is_success:
            detail = data if data is not None else response.text[:2000]
            body = data
            if isinstance(data, Mapping) and not _is_anthropic_messages_style(self._api_style):
                body = data.get("error", data)  # OpenAI SDK exposed the inner error object
            raise ProviderHTTPError(
                f"Error code: {response.status_code} - {detail}",
                status_code=response.status_code,
                body=body,
                response=response,
            )
        if not isinstance(data, dict):
            raise ProviderConnectionError(
                f"Provider returned a non-JSON-object body (HTTP {response.status_code}): "
                f"{response.text[:200]!r}"
            )
        return data

    async def _post(self, path: str, body: Mapping[str, Any],
                    options: RequestOptions | None = None) -> dict[str, Any]:
        pool = self._pool
        pool.inflight += 1
        timeout: Any = httpx.USE_CLIENT_DEFAULT
        if options is not None and options.timeout is not None:
            timeout = httpx.Timeout(options.timeout, connect=10.0)
        try:
            try:
                response = await pool.http.post(self._base_url + path, params=self._query, json=body, timeout=timeout)
            except httpx.TimeoutException as exc:
                raise ProviderTimeoutError(f"Request timed out ({type(exc).__name__}: {exc})",
                                           may_have_been_billed=not isinstance(exc, _NOT_SENT_ERRORS)) from exc
            except httpx.TransportError as exc:
                raise ProviderConnectionError(f"Connection error ({type(exc).__name__}: {exc})",
                                              may_have_been_billed=not isinstance(exc, _NOT_SENT_ERRORS)) from exc
            return self._decode(response)
        finally:
            pool.inflight -= 1
            if pool.retired and pool.inflight == 0:
                await self._close(pool)

    # ``options`` is positional-only, so a body field of any name still reaches the provider.
    async def chat_completions(self, options: RequestOptions | None = None, /, **body: Any) -> dict[str, Any]:
        return await self._post("/chat/completions", body, options)

    async def responses(self, options: RequestOptions | None = None, /, **body: Any) -> dict[str, Any]:
        return await self._post("/responses", body, options)

    async def messages(self, options: RequestOptions | None = None, /, **body: Any) -> dict[str, Any]:
        """Call the standard Messages endpoint or Anthropic's Vertex rawPredict endpoint."""
        if self._api_style != "anthropic_vertex":
            return await self._post("/messages", body, options)
        model = body.pop("model")
        body.setdefault("anthropic_version", _VERTEX_ANTHROPIC_VERSION)
        path = (
            f"/projects/{self._vertex_project_id}/locations/{self._vertex_region}"
            f"/publishers/anthropic/models/{model}:rawPredict"
        )
        return await self._post(path, body, options)


ProviderClient = _ProviderClient


class LLMClient:
    """Raw-HTTP (httpx) LLM client retaining the application's stable contract."""

    capabilities: ModelCapabilities = DEFAULT_CAPABILITIES

    def __init__(
        self,
        api_key: str,
        model_name: str,
        deployment: str,
        base_url: str,
        api_version: str = "",
        api_style: str = "chat_completions",
        audit_log_dir: str | None = None,
        vertex_project_id: str = "",
        vertex_region: str = "",
        max_connections: int = 50,
        request_timeout: float = 300.0,
        capabilities: ModelCapabilities | None = None,
        sticky_session_instance: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.transport = transport
        self.request_timeout = request_timeout
        self.capabilities = capabilities or DEFAULT_CAPABILITIES
        self.api_keys = [key.strip() for key in api_key.split(",") if key.strip()]
        if not self.api_keys:
            raise ValueError("At least one non-empty LLM API key is required")
        self.model_name = model_name
        self.deployment = deployment
        self.base_url = base_url.rstrip("/")
        self.api_version = api_version
        self.api_style = api_style
        self.vertex_project_id = vertex_project_id
        self.vertex_region = vertex_region
        self.sticky_session_instance = sticky_session_instance
        # Per-key connection pool size; keep it above the number of concurrent generate_chat calls.
        self.max_connections = max(1, int(max_connections))
        if api_style == "anthropic_vertex" and not (vertex_project_id and vertex_region):
            raise ValueError(
                "Anthropic Vertex requires vertex_project_id and vertex_region."
            )
        self.pause_waiter: Callable[[], Awaitable[None]] | None = None
        self.request_gate: Callable[[], Awaitable[None]] | None = None
        # None disables auditing. Not created here: AuditStore creates it on the first write.
        self.audit_log_dir = os.path.abspath(audit_log_dir) if audit_log_dir else None
        self._active_audit_attempts: ContextVar[list[dict[str, Any]] | None] = ContextVar(
            f"llm_audit_attempts_{id(self)}", default=None
        )
        self._usage_observer: ContextVar[Any] = ContextVar(
            f"llm_usage_observer_{id(self)}", default=None
        )
        self._unknown_usage_observer: ContextVar[Any] = ContextVar(
            f"llm_unknown_usage_observer_{id(self)}", default=None
        )
        if self.audit_log_dir:
            logger.info("LLM audit logs will be written to %s", self.audit_log_dir)
        self._current_index = 0


        self._request_model_name = model_name

        # base_url is the shared API root.
        # deployment is the provider-specific path segment that completes the
        # URL prefix every request is sent to; _ProviderClient appends the endpoint
        # ("/chat/completions", "/responses" or the Vertex rawPredict path).
        if deployment:
            self._request_base_url = f"{self.base_url}/{deployment}".rstrip("/")
        else:
            self._request_base_url = self.base_url
        self._default_query = {"api-version": api_version} if api_version else None

        # Built once and reused across calls so the provider's HTTP pool is not
        # reconstructed for every request.
        # When a stale keep-alive connection is detected (connection error after
        # a long idle period), _rebuild_client resets the pool so retries get a
        # new connection pool instead of reusing the dead one.
        self._clients: dict[str, ProviderClient] = {
            key: self._build_client(key) for key in self.api_keys
        }
        logger.info(
            "Initialized %s LLM client (api_style=%s, %d key(s)) -> %s",
            model_name,
            api_style,
            len(self.api_keys),
            self._request_base_url,
        )

    def _build_client(self, api_key: str) -> ProviderClient:
        """Construct the configured provider client with shared pool settings."""
        is_vertex = self.api_style == "anthropic_vertex"
        # Bosch Model Farm sticky session routing (x-bmf-sticky-session-instance: 01|02) makes prompt
        # caching effective for Anthropic models by pinning requests to one backend instance. Applied
        # to both Anthropic styles; the instance comes from the catalog provider settings.
        sticky = (
            {"x-bmf-sticky-session-instance": self.sticky_session_instance}
            if _is_anthropic_messages_style(self.api_style) and self.sticky_session_instance
            else None
        )
        return _ProviderClient(
            api_style=self.api_style,
            api_key=api_key,
            base_url=self._request_base_url,
            query=None if is_vertex or self.api_style == "messages" else self._default_query,
            headers=sticky,
            timeout=getattr(self, "request_timeout", 300.0),
            max_connections=self.max_connections,
            vertex_project_id=self.vertex_project_id,
            vertex_region=self.vertex_region,
            transport=getattr(self, "transport", None),
        )

    async def _rebuild_client(self, api_key: str) -> ProviderClient:
        """Give a provider client a fresh connection pool after a connection error.

        The client object stays the same, so retries that already hold a reference to it
        transparently use the new pool. Requests still in flight on the old pool are allowed to
        finish; it closes itself once idle. Returns the client.
        """
        client = self._clients.get(api_key)
        if client is None:
            client = self._clients[api_key] = self._build_client(api_key)
            return client
        if await client.reset_pool():
            logger.info(
                "Rebuilt provider connection pool for key index %d after connection error.",
                self.api_keys.index(api_key),
            )
        return client

    async def aclose(self) -> None:
        """Release every key's HTTP pool before the owning event loop closes."""
        clients, self._clients = self._clients, {}
        async with AsyncExitStack() as stack:
            for client in clients.values():
                stack.push_async_callback(client.aclose)

    def _next_client(self) -> tuple[ProviderClient, str]:
        """Return (client, api_key) for the next key in round-robin order.

        The api_key is returned so _with_retries can rebuild that specific
        client's connection pool when a stale-keep-alive error is detected.
        """
        api_key = self.api_keys[self._current_index]
        self._current_index = (self._current_index + 1) % len(self.api_keys)
        # A graph-only reconnect retains this model service but replaces its loop.
        if api_key not in self._clients:
            self._clients[api_key] = self._build_client(api_key)
        return self._clients[api_key], api_key

    def _capabilities(self) -> dict[tuple[str, str], dict[str, bool]]:
        """Capabilities learned from provider rejections, keyed by (model, endpoint)."""
        return self.__dict__.setdefault("_capability_observations", {})

    async def _final_request(self, send: Callable[[dict[str, Any]], Awaitable[Any]],
                             tool_fields: dict[str, Any]) -> Any:
        """The answer-only request that ends a tool loop. It keeps the tool definitions with tool choice ``none`` so the
        request prefix, and with it the prompt cache, stays the same; a provider that rejects that gets it without them."""
        try:
            return await send(tool_fields)
        except ProviderHTTPError as exc:
            if getattr(exc, "status_code", None) != 400:
                raise
            outcomes.note_degradation("final_tool_choice_rejected")
            logger.warning("Provider rejected the final request with tool definitions; sending it without them")
            return await send({})

    def _tool_reasoning_unsupported(self, endpoint: str) -> bool:
        return self._capabilities().get((self.model_name, endpoint), {}).get("tool_reasoning") is False

    def _build_request_kwargs(
        self,
        settings: Mapping[str, Any],
        *,
        has_tools: bool = False,
        parallel_tool_calls: bool = False,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"model": self._request_model_name}
        is_anthropic = _is_anthropic_messages_style(self.api_style)

        if parallel_tool_calls and not is_anthropic:
            kwargs["parallel_tool_calls"] = True

        max_tokens = settings.get("max_output_tokens", settings.get("max_completion_tokens"))
        if is_anthropic:
            kwargs["max_tokens"] = max_tokens if max_tokens is not None else 4096
        elif max_tokens is not None:
            key = "max_output_tokens" if self.api_style == "responses" else "max_completion_tokens"
            kwargs[key] = max_tokens

        reasoning_effort = settings.get("reasoning_effort")
        if reasoning_effort is not None:
            if is_anthropic or self.api_style == "responses":
                self._apply_effort(kwargs, reasoning_effort)
            else:
                if has_tools and (
                    settings.get("tool_reasoning_supported") is False
                    or self._tool_reasoning_unsupported("/chat/completions")
                ):
                    if reasoning_effort != "none":
                        outcomes.note_degradation(REASONING_DISABLED_WITH_TOOLS)
                    reasoning_effort = "none"
                self._apply_effort(kwargs, reasoning_effort)

        verbosity = settings.get("verbosity")
        if verbosity is not None and settings.get("verbosity_supported", False):
            if self.api_style == "responses":
                kwargs["text"] = {"verbosity": verbosity}
            else:
                kwargs["verbosity"] = verbosity

        schema = settings.get("response_schema")
        schema = schema if isinstance(schema, Mapping) and schema.get("schema") else None
        if schema is not None and is_anthropic and has_tools:
            schema = None  # a forced output tool cannot coexist with the evidence-tool loop
        if schema is not None:
            name = re.sub(r"[^A-Za-z0-9_-]", "_", str(schema.get("name") or "answer"))[:64]
            if is_anthropic:
                kwargs["tools"] = [{
                    "name": structured.TOOL_NAME,
                    "description": "Return the final structured answer.",
                    "input_schema": schema["schema"],
                }]
                kwargs["tool_choice"] = {"type": "tool", "name": structured.TOOL_NAME}
                # Anthropic rejects extended thinking together with a forced tool.
                if kwargs.pop("thinking", None) is not None:
                    kwargs.pop("output_config", None)
                    outcomes.note_degradation("reasoning_disabled_for_structured_output")
            elif self.api_style == "responses":
                kwargs.setdefault("text", {})["format"] = {
                    "type": "json_schema", "name": name, "strict": True, "schema": schema["schema"],
                }
            else:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": name, "strict": True, "schema": schema["schema"]},
                }
        elif settings.get("response_format") == "json_object":
            if is_anthropic:
                pass
                # kwargs.setdefault("output_config", {})["format"] = {
                #     "type": "json_schema",
                #     "schema": {"type": "object"},
                # }
            elif self.api_style == "responses":
                kwargs.setdefault("text", {})["format"] = {"type": "json_object"}
            else:
                kwargs["response_format"] = {"type": "json_object"}

        temperature = settings.get("temperature")
        # Anthropic rejects a custom temperature while extended thinking is enabled.
        if temperature is not None and not (is_anthropic and "thinking" in kwargs):
            kwargs["temperature"] = temperature

        return kwargs


    async def _await_request_gates(self) -> None:
        """Wait for the host's rate-limit gate and pause switch before every provider request."""
        for name in ("request_gate", "pause_waiter"):
            gate = getattr(self, name, None)
            if gate is not None:
                await gate()

    def _audit_attempt(
        self,
        attempt: int,
        status: str,
        started_at: datetime,
        started_clock: float,
        request_details: Mapping[str, Any] | None,
        *,
        response: Any = None,
        exc: BaseException | None = None,
    ) -> None:
        """Append one provider-request attempt to the active audit record (no-op outside an audited call)."""
        context = getattr(self, "_active_audit_attempts", None)
        attempts = context.get() if context is not None else None
        if attempts is None:
            return
        row: dict[str, Any] = {
            "attempt": attempt,
            "status": status,
            "started_at": started_at.isoformat(),
            "duration_seconds": asyncio.get_running_loop().time() - started_clock,
            "request": _jsonable(request_details) if request_details else None,
        }
        if exc is None:
            row["response"] = _jsonable(response)
        else:
            row["error_type"] = type(exc).__name__
            row["error"] = str(exc)
        attempts.append(row)

    async def _observe_success(self, response: Any) -> None:
        """Record the finish reason and report usage to the active observer once per successful request."""
        outcomes.note_finish_reason(outcomes.finish_reason_of(response))
        observer_context = getattr(self, "_usage_observer", None)
        observer = observer_context.get() if observer_context is not None else None
        usage = self._normalize_usage(wire.response_usage(response))
        if observer is not None and usage:
            try:
                observed = observer(usage)
                if inspect.isawaitable(observed):
                    await observed
            except Exception:
                logger.exception("Usage observer failed after a successful provider request")

    async def _observe_unknown(self, attempt: int, exc: BaseException) -> None:
        """Report an attempt that the provider may have billed although no usage came back."""
        if isinstance(exc, asyncio.CancelledError):
            reason = "cancelled"
        elif isinstance(exc, ProviderConnectionError) and exc.may_have_been_billed:
            reason = "timeout" if isinstance(exc, ProviderTimeoutError) else "connection"
        else:  # an error status from the provider, or a request that was never sent
            return
        observer_context = getattr(self, "_unknown_usage_observer", None)
        observer = observer_context.get() if observer_context is not None else None
        if observer is None:
            return
        try:
            observed = observer({"reason": reason, "error_type": type(exc).__name__, "attempt": attempt})
            if inspect.isawaitable(observed):
                await observed
        except Exception:
            logger.exception("Unknown-usage observer failed")

    async def _with_retries(
        self,
        coro_factory: Callable[[], Awaitable[Any]],
        *,
        attempts: int = 3,
        base_delay: float = 1.0,
        request_details: Mapping[str, Any] | None = None,
        client_key: str | None = None,
    ) -> Any:
        delay = base_delay
        # When a stale keep-alive connection is detected (connection error),
        # the client gets a fresh httpx connection pool, once. A
        # bounded sub-retry then re-attempts on the new pool so a transient
        # issue on the fresh connection does not waste a full retry cycle.
        pool_rebuilt = False
        max_pool_rebuilds = 1
        pool_sub_retries = 1
        overload_failures = 0
        timeouts = 0
        for attempt in range(1, max(attempts, OVERLOAD_ATTEMPTS) + 1):
            await self._await_request_gates()
            started_at = datetime.now().astimezone()
            started_clock = asyncio.get_running_loop().time()
            answered = False
            try:
                response = await coro_factory()
                answered = True
                self._audit_attempt(attempt, "success", started_at, started_clock, request_details, response=response)
                await self._observe_success(response)
                return response
            except asyncio.CancelledError as exc:
                self._audit_attempt(attempt, "cancelled", started_at, started_clock, request_details, exc=exc)
                if not answered:
                    await self._observe_unknown(attempt, exc)
                raise
            except Exception as exc:
                if not answered:
                    await self._observe_unknown(attempt, exc)
                retryable = _is_retryable_error(exc)
                overloaded = is_overloaded_error(exc)
                limit = max(attempts, OVERLOAD_ATTEMPTS) if overloaded else attempts
                body = getattr(exc, "body", None)
                provider_error = body.get("error", body) if isinstance(body, dict) else {}
                if not isinstance(provider_error, dict):
                    provider_error = {}
                message = str(provider_error.get("message", ""))
                request_settings = (request_details or {}).get("settings")
                capability_fallback = (
                    getattr(exc, "status_code", None) == 400
                    and isinstance(provider_error, dict)
                    and provider_error.get("param") == "reasoning_effort"
                    and "Function tools with reasoning_effort are not supported" in message
                    and (request_details or {}).get("endpoint") == "/chat/completions"
                    and bool((request_details or {}).get("tools"))
                    and isinstance(request_settings, dict)
                    and request_settings.get("reasoning_effort") not in {None, "none"}
                )
                if isinstance(exc, ProviderTimeoutError):
                    timeouts += 1
                    retryable = retryable and timeouts <= TIMEOUT_RETRIES
                self._audit_attempt(
                    attempt, "retrying" if attempt < limit and (retryable or capability_fallback) else "failed",
                    started_at, started_clock, request_details, exc=exc,
                )
                if capability_fallback and attempt < limit:
                    endpoint = request_details["endpoint"]
                    first_observation = not self._tool_reasoning_unsupported(endpoint)
                    self._capabilities().setdefault((self.model_name, endpoint), {})["tool_reasoning"] = False
                    request_settings["reasoning_effort"] = "none"
                    outcomes.note_degradation(REASONING_DISABLED_WITH_TOOLS)
                    (logger.warning if first_observation else logger.debug)(
                        "%s rejects reasoning with tools on %s; reasoning_effort=none for every later tool request "
                        "to this model and endpoint",
                        self.model_name, endpoint,
                    )
                    continue
                if attempt >= limit or not retryable:
                    raise
                if outcomes.deadline_passed():
                    raise DeadlineExceeded("the task's time limit passed before this request could be retried") from exc
                # A stale keep-alive connection (connection error after a long
                # idle period) is not fixed by retrying on the same dead pool.
                # Reset the provider client's pool once to get a fresh httpx
                # connection pool, then do a bounded sub-retry on the new pool so
                # a transient issue on the fresh connection does not waste a full
                # retry cycle. If the fresh pool also fails, the normal retry
                # loop continues with backoff.
                if (
                    _is_stale_connection_error(exc)
                    and client_key is not None
                    and not pool_rebuilt
                    and pool_rebuilds_remaining(max_pool_rebuilds, pool_rebuilt)
                ):
                    logger.warning(
                        "Connection error detected on attempt %d/%d; resetting the provider "
                        "client's connection pool before retrying.",
                        attempt,
                        attempts,
                    )
                    await self._rebuild_client(client_key)
                    pool_rebuilt = True
                    for sub_attempt in range(1, pool_sub_retries + 1):
                        await self._await_request_gates()
                        sub_started_at = datetime.now().astimezone()
                        sub_started_clock = asyncio.get_running_loop().time()
                        answered = False
                        try:
                            response = await coro_factory()
                            answered = True
                            self._audit_attempt(
                                attempt, "success_after_pool_rebuild", sub_started_at, sub_started_clock,
                                request_details, response=response,
                            )
                            await self._observe_success(response)
                            return response
                        except asyncio.CancelledError as sub_exc:
                            if not answered:
                                await self._observe_unknown(attempt, sub_exc)
                            raise
                        except Exception as sub_exc:
                            if not answered:
                                await self._observe_unknown(attempt, sub_exc)
                            sub_retryable = _is_retryable_error(sub_exc)
                            if isinstance(sub_exc, ProviderTimeoutError):
                                timeouts += 1
                                sub_retryable = sub_retryable and timeouts <= TIMEOUT_RETRIES
                            self._audit_attempt(
                                attempt, "retrying" if sub_retryable else "failed", sub_started_at, sub_started_clock,
                                request_details, exc=sub_exc,
                            )
                            if not sub_retryable:
                                raise
                            logger.warning(
                                "Fresh connection pool sub-retry %d/%d failed: %s",
                                sub_attempt,
                                pool_sub_retries,
                                sub_exc,
                            )
                    # Fresh pool did not help either; fall through to normal
                    # backoff retry on the next loop iteration.
                # A 429 tells us exactly how long its TPM window needs to
                # drain ("...Please try again in 4.172s."); honor that
                # instead of guessing with generic exponential backoff, which
                # might retry too soon (wasted attempt) or needlessly late.
                hinted_delay = retry_delay_hint(exc)
                if overloaded:
                    wait = hinted_delay if hinted_delay is not None else OVERLOAD_BASE_DELAY_S * 2 ** overload_failures
                    jittered = min(wait, OVERLOAD_MAX_DELAY_S) * (1 + 0.25 * random.random())
                    overload_failures += 1
                else:
                    jittered = (hinted_delay + random.random()) if hinted_delay is not None else delay * (1 + random.random())
                    delay *= 2
                logger.warning(
                    "%s on attempt %d/%d (%s); retrying in %.1fs%s: %s",
                    "Provider overloaded" if overloaded else "Transient provider error",
                    attempt,
                    limit,
                    type(exc).__name__,
                    jittered,
                    " (pause the app to hold the retry)" if overloaded else "",
                    exc,
                )
                events.emit("retry", attempt=attempt, error=f"{type(exc).__name__}: {exc}", delay_s=round(jittered, 1))
                await asyncio.sleep(jittered)

    def _round_kwargs(self, request_kwargs: Mapping[str, Any], round_effort: str | None) -> Mapping[str, Any]:
        """``request_kwargs`` with the reasoning of an evidence round: ``round_effort`` instead of the task's effort."""
        if not round_effort:
            return request_kwargs
        kwargs = dict(request_kwargs)
        self._apply_effort(kwargs, round_effort)
        return kwargs

    def _apply_effort(self, kwargs: dict[str, Any], effort: str) -> None:
        """Set the reasoning level of a request in this client's wire format (the one place that knows all three).

        Anthropic: adaptive thinking plus ``output_config.effort``, both absent at ``none``. Responses:
        ``reasoning.effort``. Chat Completions: ``_set_chat_effort``."""
        if _is_anthropic_messages_style(self.api_style):
            kwargs.pop("thinking", None)
            kwargs.pop("output_config", None)
            if effort != "none":
                kwargs["thinking"] = {"type": "adaptive"}
                kwargs["output_config"] = {"effort": effort}
        elif self.api_style == "responses":
            kwargs["reasoning"] = {"effort": effort}
        else:
            self._set_chat_effort(kwargs, effort)

    def _set_chat_effort(self, kwargs: dict[str, Any], effort: str) -> None:
        """Chat Completions reasoning level. A model with ``reasoning.off_request`` switches thinking off with those
        request fields (not ``reasoning_effort``) at level ``none``; any other level removes them."""
        off_request = self.capabilities.reasoning.off_request
        for key in off_request:
            kwargs.pop(key, None)
        if effort == "none" and off_request:
            kwargs.pop("reasoning_effort", None)
            kwargs.update(copy.deepcopy(off_request))
        else:
            kwargs["reasoning_effort"] = effort

    @staticmethod
    def _round_effort_rejected(exc: ProviderHTTPError, round_effort: str | None, answer_effort: bool) -> bool:
        """A 400 about reasoning on a round request: the provider does not accept that level, so rounds use the task's."""
        if not round_effort or answer_effort or getattr(exc, "status_code", None) != 400 or "reasoning" not in str(exc).lower():
            return False
        outcomes.note_degradation("round_reasoning_rejected")
        logger.warning("Provider rejected reasoning level %r for evidence rounds; using the task's level", round_effort)
        return True

    # ---- Usage normalization -------------------------------------------------

    @staticmethod
    def _normalize_usage(usage: Any) -> dict[str, Any]:
        """Map a Chat Completions or Responses API usage object onto the same
        shape LangChain's UsageMetadata used, so TokenTracker keeps working
        unmodified. Verify this against pyharness.usage expects."""
        if usage is None:
            return {}
        data = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)

        input_tokens = data.get("input_tokens", data.get("prompt_tokens", 0)) or 0
        output_tokens = data.get("output_tokens", data.get("completion_tokens", 0)) or 0
        total_tokens = data.get("total_tokens", input_tokens + output_tokens) or 0

        input_details = data.get("input_tokens_details") or data.get("prompt_tokens_details") or {}
        output_details = data.get("output_tokens_details") or data.get("completion_tokens_details") or {}
        anthropic_cache_read = data.get("cache_read_input_tokens", 0) or 0
        anthropic_cache_creation = data.get("cache_creation_input_tokens", 0) or 0
        if anthropic_cache_read or anthropic_cache_creation:
            input_tokens += anthropic_cache_read + anthropic_cache_creation
        cached = input_details.get("cached_tokens", anthropic_cache_read) or 0
        reasoning = output_details.get("reasoning_tokens", 0) or 0
        total_tokens = data.get("total_tokens", input_tokens + output_tokens) or 0

        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "input_tokens_details": {"cached_tokens": cached},
            "output_tokens_details": {"reasoning_tokens": reasoning},
            "input_token_details": {"cache_read": cached},
            "output_token_details": {"reasoning": reasoning},
            # False when the provider sent no cache detail at all: ``cached_tokens`` 0 is then unknown, not measured.
            "cache_reported": bool(input_details) or "cache_read_input_tokens" in data,
        }

    def set_pause_waiter(
        self, waiter: Callable[[], Awaitable[None]] | None
    ) -> None:
        """Pause before each provider request, including tool-loop continuations."""
        self.pause_waiter = waiter

    def set_request_gate(
        self, gate: Callable[[], Awaitable[None]] | None
    ) -> None:
        """Check usage budgets before each provider request; the gate may block or raise."""
        self.request_gate = gate

    # ---- Truncation recovery ---------------------------------------------------

    def _response_text(self, response: Mapping[str, Any]) -> str:
        if _is_anthropic_messages_style(self.api_style):
            return wire.anthropic_text(response)
        if self.api_style == "responses":
            return wire.responses_text(response)
        return wire.chat_message(response).get("content") or ""

    def _response_thinking(self, response: Mapping[str, Any]) -> str:
        """The visible reasoning text of a Chat Completions reply (``reasoning_content`` or ``reasoning``), else ``""``."""
        if _is_anthropic_messages_style(self.api_style) or self.api_style == "responses":
            return ""
        try:
            message = wire.chat_message(response)
        except EmptyLLMResponseError:
            return ""
        thinking = message.get("reasoning_content") or message.get("reasoning") or ""
        return thinking if isinstance(thinking, str) else ""

    @staticmethod
    def _evidence_message(tool_actions: Sequence[Mapping[str, Any]]) -> str:
        """Tool results gathered so far, as plain text a tool-less follow-up request can read."""
        parts: list[str] = []
        used = 0
        for action in tool_actions:
            if action.get("executed") is False:
                continue
            arguments = json.dumps(action.get("arguments"), ensure_ascii=False, default=str)[:300]
            entry = f"[{action.get('name')}({arguments})]\n{str(action.get('output') or '')[:_EVIDENCE_PER_CALL]}"
            if used + len(entry) > _EVIDENCE_CHARS:
                break
            parts.append(entry)
            used += len(entry)
        if not parts:
            return ""
        return "Tool evidence already gathered for this task (do not call tools again):\n\n" + "\n\n".join(parts)

    def _widen_after_truncation(self, kwargs: Mapping[str, Any]) -> tuple[dict[str, Any], str] | None:
        """One step that gives an answer-less truncated call room: more output, else less reasoning.

        With a declared output ceiling the budget grows first; without one, lowering reasoning comes first
        because a doubled budget may exceed what the provider accepts."""
        capabilities = self.capabilities
        token_key = next((key for key in ("max_completion_tokens", "max_output_tokens", "max_tokens") if key in kwargs), None)
        ceiling = capabilities.max_output

        def widen() -> tuple[dict[str, Any], str] | None:
            if token_key is None:
                return None
            current = kwargs[token_key]
            wider = min(current * 2, ceiling) if ceiling else current * 2
            return ({**kwargs, token_key: wider}, "output_budget_widened") if wider > current else None

        def lower() -> tuple[dict[str, Any], str] | None:
            if _is_anthropic_messages_style(self.api_style):
                effort = (kwargs.get("output_config") or {}).get("effort")
            elif self.api_style == "responses":
                effort = (kwargs.get("reasoning") or {}).get("effort")
            else:
                effort = kwargs.get("reasoning_effort")
            if effort not in REASONING_LEVELS or effort == "none":
                return None
            rank = REASONING_LEVELS.index(effort)
            lower_levels = [level for level in capabilities.reasoning.levels if REASONING_LEVELS.index(level) < rank]
            if not lower_levels:
                return None
            level = max(lower_levels, key=REASONING_LEVELS.index)
            adjusted = dict(kwargs)
            self._apply_effort(adjusted, level)
            return adjusted, "reasoning_lowered_after_truncation"

        order = (widen, lower) if ceiling else (lower, widen)
        for step in order:
            result = step()
            if result is not None:
                return result
        return None

    async def _recover_truncation(
        self,
        *,
        client: ProviderClient,
        client_key: str | None,
        system_prompt: str,
        messages: Sequence[ChatMessage],
        tool_actions: Sequence[Mapping[str, Any]],
        text: str,
        response: Any,
        request_kwargs: Mapping[str, Any],
    ) -> tuple[str, Any, str]:
        """Answer a length-limited response: continue partial text, or retry an empty one with more room.

        One extra request at most; any failure leaves the original outcome untouched. The last item says how the answer
        was recovered, "" when it was not."""
        kwargs = {key: value for key, value in request_kwargs.items() if key != "parallel_tool_calls"}
        followup = list(messages)
        evidence = self._evidence_message(tool_actions)
        if evidence:
            followup.append({"role": "user", "content": evidence})
        partial = bool(text.strip())
        if partial:
            # The remainder of a cut-off answer is plain text; a schema would ask for a second complete object.
            kwargs = {key: value for key, value in kwargs.items() if key not in ("response_format", "tools", "tool_choice")}
            if "text" in kwargs:
                kwargs["text"] = {key: value for key, value in kwargs["text"].items() if key != "format"}
                if not kwargs["text"]:
                    del kwargs["text"]
            followup += [{"role": "assistant", "content": text}, {"role": "user", "content": _CONTINUE_NOTICE}]
            label = "output_continued"
        else:
            widened = self._widen_after_truncation(kwargs)
            if widened is None:
                return text, response, ""
            kwargs, label = widened
            thinking = self._response_thinking(response).strip()
            if thinking:
                tail = thinking[-_THINKING_CHARS:]
                notice = f"{_RETRY_AFTER_THINKING_NOTICE}\n\n<previous_thinking>\n{'...' if len(thinking) > len(tail) else ''}{tail}\n</previous_thinking>"
                outcomes.note_degradation("thinking_carried_over")
            else:
                notice = _RETRY_FINAL_NOTICE
            followup.append({"role": "user", "content": notice})
        if _is_anthropic_messages_style(self.api_style):
            endpoint = "/messages"
            send = lambda: client.messages(system=system_prompt, messages=followup, **kwargs)  # noqa: E731
            details = {"endpoint": endpoint, "system": system_prompt, "messages": followup, "settings": kwargs}
        elif self.api_style == "responses":
            send = lambda: client.responses(input=followup, **kwargs)  # noqa: E731
            details = {"endpoint": "/responses", "input": followup, "settings": kwargs}
        else:
            send = lambda: client.chat_completions(messages=followup, **kwargs)  # noqa: E731
            details = {"endpoint": "/chat/completions", "messages": followup, "settings": kwargs}
        try:
            follow = await self._with_retries(send, request_details=details, client_key=client_key)
            addition = self._response_text(follow)
        except Exception as exc:  # noqa: BLE001 - recovery must never turn a usable partial result into a failure
            logger.warning("Truncation recovery (%s) failed; keeping the truncated response: %s", label, exc)
            return text, response, ""
        if partial:
            try:
                replacement = json.loads(addition)
            except (TypeError, ValueError):
                replacement = None
            if isinstance(replacement, dict):
                outcomes.note_degradation("output_replaced_after_truncation")
                return addition, follow, "output_replaced_after_truncation"
        outcomes.note_degradation(label)
        return (text + addition if partial else addition), follow, label

    # ---- Public entrypoint ----------------------------------------------------

    async def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        model_settings: Mapping[str, Any] | None = None,
        context_id: str | None = None,
        tools: Sequence[ToolDefinition] | None = None,
        tool_handler: ToolHandler | None = None,
        audit_metadata: Mapping[str, Any] | None = None,
        preloaded_history: Sequence[HistoryRecord] | None = None,
        request_usage_callback: Callable[[Mapping[str, Any]], Any] | None = None,
        tool_trace: list[dict[str, Any]] | None = None,
        hooks: LoopHooks | None = None,
        can_dispatch: Callable[[], bool] | None = None,
        request_unknown_usage_callback: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Run one chat task. ``tool_trace``, when given, receives every executed tool call
        (name, arguments, output) -- also when the run is cancelled or fails part-way. ``hooks`` apply to the tool loop;
        a task without tools, or with ``single_tool_call``, has no loop and ignores them. ``can_dispatch``, when given,
        is asked before every tool call: a host whose tools share a hard output budget stops the loop through it."""
        settings = model_settings or {}
        client, client_key = self._next_client()
        single_tool_call = bool(settings.get("single_tool_call"))
        request_kwargs = self._build_request_kwargs(
            settings,
            has_tools=bool(tools and tool_handler),
            parallel_tool_calls=bool(
                tools and tool_handler and not single_tool_call and settings.get("parallel_tools", True)
            ),
        )
        max_tool_calls = int(settings.get("max_tool_calls", 6))
        round_timeout = settings.get("tool_round_timeout")
        if round_timeout is not None:
            round_timeout = float(round_timeout)
            if round_timeout <= 0:
                raise ValueError("tool_round_timeout must be a positive number of seconds")
        adaptive_budget = settings.get("adaptive_tool_budget")
        if adaptive_budget is not None and not isinstance(adaptive_budget, Mapping):
            adaptive_budget = None

        preloaded = normalize_history(preloaded_history or [])
        history = [
            *(record for record in preloaded if not record.get("after_prompt")),
            {"kind": "message", "role": "user", "content": user_prompt},
            # Carried tool evidence follows the prompt (see pyharness/tool_history.py), so the prompt prefix is shared.
            *(record for record in preloaded if record.get("after_prompt")),
        ]
        messages, plain_messages = wire.apply_cache_breakpoint(
            wire.serialize_history(history, self.api_style), self.api_style
        )
        if _is_anthropic_messages_style(self.api_style):
            request_system = wire.anthropic_system_blocks(system_prompt)
            audit_messages: list[ChatMessage] = [
                {"role": "system", "content": system_prompt},
                *plain_messages,
            ]
        else:
            request_system = ""
            messages = [{"role": "system", "content": system_prompt}, *messages]
            audit_messages = messages

        tool_actions: list[dict[str, Any]] = []
        response_obj: Any = None
        audit_attempts: list[dict[str, Any]] = []
        recovery = ""  # how an answer cut off by the output limit was completed
        audit_token = self._active_audit_attempts.set(audit_attempts)
        usage_token = self._usage_observer.set(request_usage_callback)
        unknown_token = self._unknown_usage_observer.set(request_unknown_usage_callback)
        deadline_token = outcomes.set_deadline(float(settings["deadline_s"]) if settings.get("deadline_s") is not None else None)

        def with_steering(base: Sequence[ChatMessage]) -> list[ChatMessage]:
            """``base`` plus what the user said during the loop, which only the loop's own conversation holds."""
            said = hooks.steering.delivered_text() if hooks is not None and hooks.steering is not None else ""
            return [*base, {"role": "user", "content": said}] if said else list(base)

        try:
            if tools and tool_handler:
                single = single_tool_call
                tool_specs = wire.tool_specs(tools, self.api_style, strict=not single)
                if _is_anthropic_messages_style(self.api_style):
                    adapter = _AnthropicLoop(self, client, request_system, messages, tool_specs, request_kwargs,
                                             client_key, round_timeout)
                elif self.api_style == "responses":
                    adapter = _ResponsesLoop(self, client, messages, tool_specs, request_kwargs, client_key, round_timeout)
                else:
                    adapter = _ChatLoop(self, client, messages, tool_specs, request_kwargs, client_key, round_timeout)
                def invoke(name: str, arguments: Mapping[str, Any]) -> Awaitable[str]:
                    return invoke_tool_handler(tool_handler, name, arguments)

                if single:
                    text, response_obj, tool_actions = await run_single_call(
                        adapter, invoke=invoke, request_kwargs=request_kwargs, tool_actions=tool_actions,
                        round_listener=hooks.round_listener if hooks is not None else None,
                    )
                else:
                    text, response_obj, tool_actions = await run_tool_loop(
                        adapter,
                        invoke=invoke,
                        request_kwargs=request_kwargs,
                        round_kwargs=lambda effort: self._round_kwargs(request_kwargs, effort),
                        round_effort_rejected=self._round_effort_rejected,
                        max_tool_calls=max_tool_calls,
                        adaptive_budget=adaptive_budget,
                        tool_actions=tool_actions,
                        round_effort=settings.get("tool_round_effort"),
                        can_dispatch=can_dispatch,
                        hooks=hooks,
                    )
            else:
                if _is_anthropic_messages_style(self.api_style):
                    response_obj = await self._with_retries(
                        lambda: client.messages(
                            system=request_system,
                            messages=messages,
                            **request_kwargs,
                        ),
                        request_details={
                            "endpoint": "/messages",
                            "system": request_system,
                            "messages": messages,
                            "settings": request_kwargs,
                        },
                        client_key=client_key,
                    )
                    text = wire.anthropic_text(response_obj)
                elif self.api_style == "responses":
                    response_obj = await self._with_retries(
                        lambda: client.responses(input=messages, **request_kwargs),
                        request_details={
                            "endpoint": "/responses",
                            "input": messages,
                            "settings": request_kwargs,
                        },
                        client_key=client_key,
                    )
                    text = wire.responses_text(response_obj)
                else:
                    response_obj = await self._with_retries(
                        lambda: client.chat_completions(messages=messages, **request_kwargs),
                        request_details={
                            "endpoint": "/chat/completions",
                            "messages": messages,
                            "settings": request_kwargs,
                        },
                        client_key=client_key,
                    )
                    text = wire.chat_message(response_obj).get("content") or ""
            if outcomes.normalize_finish_reason(outcomes.finish_reason_of(response_obj)) == "length":
                text, response_obj, recovery = await self._recover_truncation(
                    client=client, client_key=client_key, system_prompt=request_system, messages=with_steering(messages),
                    tool_actions=tool_actions, text=text if isinstance(text, str) else "",
                    response=response_obj, request_kwargs=request_kwargs,
                )
        except BaseException as exc:
            self._active_audit_attempts.reset(audit_token)
            self._usage_observer.reset(usage_token)
            self._unknown_usage_observer.reset(unknown_token)
            outcomes.reset_deadline(deadline_token)
            if tool_trace is not None:
                tool_trace.extend(tool_actions)
            self._audit_log(
                with_steering(audit_messages),
                "",
                context_id,
                tool_actions,
                audit_metadata,
                request_kwargs=request_kwargs,
                attempt_records=audit_attempts,
                error=exc,
            )
            raise
        else:
            self._active_audit_attempts.reset(audit_token)
            self._usage_observer.reset(usage_token)
            self._unknown_usage_observer.reset(unknown_token)
            outcomes.reset_deadline(deadline_token)
        audit_messages = with_steering(audit_messages)

        completion_status = outcomes.normalize_finish_reason(outcomes.finish_reason_of(response_obj))
        if (not isinstance(text, str) or not text.strip()) and tool_actions and completion_status != "length":
            # Some models finish after a function call with no prose turn.
            # The tool result is the useful output.
            text = "{}"
        if not isinstance(text, str) or not text.strip():
            self._audit_log(
                audit_messages, "", context_id, tool_actions, audit_metadata,
                response_obj=response_obj, request_kwargs=request_kwargs,
                attempt_records=audit_attempts,
            )
            raise EmptyLLMResponseError(f"empty_response: {self.model_name} returned no assistant content")

        usage = self._normalize_usage(wire.response_usage(response_obj))
        usage["completion_status"] = completion_status
        if recovery:  # completion_status then describes the follow-up response, not the one that was cut off
            usage["truncation_recovery"] = recovery
            if hooks is not None and hooks.steering is not None:
                hooks.steering.answer_recovered = recovery
        self._audit_log(
            audit_messages, text, context_id, tool_actions,
            {**(audit_metadata or {}), "completion_status": completion_status},
            response_obj=response_obj, request_kwargs=request_kwargs,
            attempt_records=audit_attempts,
        )
        if tool_trace is not None:
            tool_trace.extend(tool_actions)
        return text, usage

    def _audit_log(
        self,
        messages: Sequence[ChatMessage],
        response_text: str,
        context_id: str | None,
        tool_actions: Sequence[Any],
        audit_metadata: Mapping[str, Any] | None,
        response_obj: Any = None,
        request_kwargs: Mapping[str, Any] | None = None,
        attempt_records: Sequence[Mapping[str, Any]] | None = None,
        error: BaseException | None = None,
    ) -> None:
        if self.audit_log_dir is None:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        context = context_id or "unknown_target"
        safe_name = "".join(char if char.isalnum() or char in "._-" else "_" for char in context)
        digest = hashlib.sha256(context.encode("utf-8")).hexdigest()[:12]
        filename = os.path.join(self.audit_log_dir, f"{safe_name}-{digest}.txt")
        endpoint = {
            "responses": "/responses",
            "anthropic_vertex": "/messages",
            "messages": "/messages",
        }.get(self.api_style, "/chat/completions")
        try:
            metadata = dict(audit_metadata or {})
            hoisted = {key: metadata.pop(key) for key in (
                "pipeline_stage", "cost_usd", "usage", "run_id", "arm_id", "case_id") if key in metadata}
            manifest, invocation_id = AuditStore(self.audit_log_dir).append_event(f"{safe_name}-{digest}", {
                "timestamp": datetime.now().astimezone().isoformat(),
                "model": self.model_name, "request_model": self._request_model_name,
                "endpoint": endpoint, "base_url": self._request_base_url,
                **hoisted,
                "metadata": metadata,
                "messages": _jsonable(list(messages)), "response_text": response_text,
                "response": _jsonable(response_obj), "settings": _jsonable(dict(request_kwargs or {})),
                "attempts": _jsonable(list(attempt_records or [])),
                "tool_actions": _jsonable(list(tool_actions)),
                "error": {"type": type(error).__name__, "message": str(error)} if error else None,
            })
            outcomes.note_audit_call(f"{manifest.stem}#{invocation_id}")
            with open(filename, "a", encoding="utf-8") as file:
                file.write(
                    f"TIMESTAMP: {timestamp}\nMODEL: {self.model_name}\n"
                    f"MANIFEST: {manifest.name}\nMETADATA: {json.dumps(dict(audit_metadata or {}))}\n"
                    f"PROVIDER REQUESTS: {len(attempt_records or [])}\n"
                    f"ERROR: {type(error).__name__ + ': ' + str(error) if error else 'none'}\n"
                    f"=== FINAL OUTPUT ===\n{response_text}\n\n"
                )
        except OSError as exc:
            logger.error("Failed to write LLM audit log '%s': %s", filename, exc)