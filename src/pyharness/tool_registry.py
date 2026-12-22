"""Budgeted, scoped, audited dispatch of host-authorized tools to LLM agents.

A ``ToolRegistry`` owns a catalog of tool definitions and the handlers behind them and adds what every agent
domain needs:

* allow-lists (``allowed_tools``) and tools hidden until enabled (``disabled_tools``);
* a cap per tool result and a cumulative cap per conversation, always with an explicit ``truncated`` marker
  (never a silent cut);
* a per-session cache of repeatable lookups and a ledger of every retrieval;
* argument ``guards`` that refuse out-of-scope requests, audit and activity hooks;
* a ``retrieve_evidence`` dispatcher that lets a model call any allowed tool through one entry point.

The host supplies the catalog, handlers, guards and tool policy. The registry does not sandbox handlers.
"""

import asyncio
import inspect
import json
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from typing import Any, Callable, Iterable, Mapping, Sequence

from pyharness import outcomes
from pyharness.runtime import CallBinder

ToolDefinition = dict[str, Any]
Guard = Callable[[str, Mapping[str, Any]], None]  # raises ValueError to refuse a call
TRUNCATED_OUTPUT = '{"truncated":true}'
# What a call gets when the conversation's tool-output budget has no room left for its result (the rest of a round that
# crossed the budget). A fixed marker, not an error: the call ran, its result was not shown. One marker per such call is the
# most the budget is ever exceeded by.
BUDGET_USED_OUTPUT = ('{"truncated":true,"hint":"the conversation tool-output budget is used up: '
                      'answer with the evidence you have"}')
# A call that found the budget used up before it started was not run: the same answer the tool loop gives a skipped call.
NOT_RUN_OUTPUT = ('{"status":"not_run","executed":false,"reason":"output","hint":"the conversation tool-output budget '
                  'is used up: answer with the evidence you have"}')
CUT_HINT = "cut to fit the output limit: narrow the request (a smaller path, glob, range or name)"


class RetrievalLedger:
    """Counts every evidence retrieval made through a registry (and its scoped copies) so repeated retrieval is measurable.

    A *repeat* is the same tool with identical arguments requested again in the same ledger, whether or not the
    conversation cache answered it. It records counts only: no tool output is kept.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}
        self._by_tool: dict[str, int] = {}
        self._cached = 0

    def record(self, name: str, arguments: dict, *, cached: bool = False) -> None:
        key = json.dumps([name, arguments], sort_keys=True, default=str)
        with self._lock:
            self._counts[key] = self._counts.get(key, 0) + 1
            self._by_tool[name] = self._by_tool.get(name, 0) + 1
            self._cached += bool(cached)

    def summary(self) -> dict:
        with self._lock:
            total = sum(self._counts.values())
            return {"calls": total, "distinct": len(self._counts), "repeated": total - len(self._counts), "answered_from_cache": self._cached,
                    "by_tool": dict(sorted(self._by_tool.items()))}


class ToolRegistry:
    # Tools whose result may be answered from the per-session cache when asked again with the same arguments.
    cacheable_tools: frozenset[str] = frozenset()
    # Tools whose output is bounded by the tool itself, so the registry does not cap it again.
    uncapped_tools: frozenset[str] = frozenset()
    min_budget_exhausted_chars = 1500
    truncation_hint = ("Narrow the request (scope, limit or max_results) or read a specific span. "
                       "A truncated result is partial evidence, not proof of absence.")

    def __init__(
        self,
        definitions: Sequence[ToolDefinition],
        handlers: Mapping[str, Callable],
        *,
        allowed_tools: Iterable[str] | None = None,
        disabled_tools: Iterable[str] = (),
        audit_callback: Callable[[str, dict, str], None] | None = None,
        guards: Iterable[Guard] = (),
        output_limits: Mapping[str, int] | None = None,
    ) -> None:
        self._catalog = list(definitions)
        self.handlers = dict(handlers)
        self.guards = list(guards)
        self.activity_callback = None
        self._activity_loop = None
        self.audit_callback = audit_callback
        # Host-supplied hard caps count serialized result characters, including the marker, without reading prompts.json.
        self.output_limits = dict(output_limits) if output_limits is not None else None
        self.budget: Mapping[str, Any] = {}
        self.allowed_tools = frozenset(allowed_tools) if allowed_tools is not None else None
        # Tools hidden until enable_tool() is called, so default agent tool lists stay unchanged.
        self.disabled_tools = set(disabled_tools)
        # Tool-output characters already returned per conversation (shared with scoped registries).
        self._conversation_chars: dict[str, int] = {}
        self._conversation_lock = threading.Lock()
        self.retrieval_ledger = RetrievalLedger()
        self._evidence_cache = ContextVar(f"evidence_cache_{id(self)}", default=None)
        # Conversation keys first charged inside the current evidence session, so ending one
        # target's session releases only its own budgets (targets run concurrently).
        self._session_keys = ContextVar(f"session_keys_{id(self)}", default=None)

    # -- catalog -----------------------------------------------------------------

    def enable_tool(self, name: str) -> None:
        self.disabled_tools.discard(name)

    def definitions(self):
        """Allowed, enabled tool definitions, each with ``additionalProperties: false``."""
        visible = [
            definition for definition in self._catalog
            if definition["name"] not in self.disabled_tools
            and (self.allowed_tools is None or definition["name"] in self.allowed_tools)
        ]
        strict = []
        for definition in visible:
            item = deepcopy(definition)
            item["parameters"] = {**item.get("parameters", {}), "additionalProperties": False}
            strict.append(item)
        return strict

    # -- scoping -----------------------------------------------------------------

    def _spawn(self, allowed_tools, audit_callback=None, **scope) -> "ToolRegistry":
        """A new registry of the same kind with its own scope; subclasses rebuild their handlers here."""
        raise NotImplementedError(f"{type(self).__name__} does not support scoped()")

    def scoped(self, allowed_tools, audit_callback=None, **scope):
        """A copy limited to ``allowed_tools`` (and any domain ``scope``) that shares this registry's
        budgets, cache, ledger and activity hook."""
        scoped_registry = self._spawn(allowed_tools, audit_callback, **scope)
        scoped_registry.disabled_tools = set(self.disabled_tools)
        scoped_registry.share_state_with(self)
        return scoped_registry

    def share_state_with(self, other: "ToolRegistry") -> None:
        """Use ``other``'s activity hook, session cache, conversation budgets and ledger."""
        self.activity_callback = other.activity_callback
        self._activity_loop = other._activity_loop
        self._evidence_cache = other._evidence_cache
        self._session_keys = other._session_keys
        self._conversation_chars = other._conversation_chars
        self._conversation_lock = other._conversation_lock
        self.retrieval_ledger = other.retrieval_ledger
        self.output_limits = other.output_limits

    def _dispatcher_definition(self, primary=()):
        definitions = self.definitions()
        return {
            "type": "function", "name": "retrieve_evidence",
            "description": "Execute one read-only evidence tool; counts as one tool call. "
                "Pass its normal arguments as JSON in arguments_json, or 'null' to retrieve its schema. Available tools: "
                + "; ".join(
                    f"{item['name']}({','.join(item['parameters'].get('properties', {}))}): {item['description']}"
                    for item in definitions if item["name"] not in primary
                ),
            "parameters": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "tool_name": {"type": "string", "enum": [item["name"] for item in definitions]},
                    "arguments_json": {"type": "string"},
                },
                "required": ["tool_name", "arguments_json"],
            },
        }

    # -- budgets and sessions ----------------------------------------------------

    @contextmanager
    def evidence_session(self):
        token = self._evidence_cache.set({})
        keys = set()
        keys_token = self._session_keys.set(keys)
        try:
            yield
        finally:
            self._evidence_cache.reset(token)
            self._session_keys.reset(keys_token)
            with self._conversation_lock:
                for key in keys:
                    self._conversation_chars.pop(key, None)

    def _strict_remaining(self, key: str | None) -> int:
        assert self.output_limits is not None
        return min(self.output_limits["tool_output_chars"],
                   self.output_limits["conversation_tool_chars"] - self._conversation_chars.get(key or "", 0))

    def can_dispatch(self) -> bool:
        """Whether the hard budget can still fit at least a truncation marker."""
        if self.output_limits is None:
            return True
        with self._conversation_lock:
            return self._strict_remaining(outcomes.current_context_id()) >= len(TRUNCATED_OUTPUT)

    def _bound_strict(self, output: str) -> str:
        key = outcomes.current_context_id()
        with self._conversation_lock:
            limit = self._strict_remaining(key)
            if limit < len(TRUNCATED_OUTPUT):
                bounded = BUDGET_USED_OUTPUT  # never an error: an error here made the error output raise as well
            else:
                bounded = output if len(output) <= limit else self._hard_bounded(output, limit)
            if key is not None:
                session_keys = self._session_keys.get()
                if session_keys is not None:
                    session_keys.add(key)
                self._conversation_chars[key] = self._conversation_chars.get(key, 0) + len(bounded)
            return bounded

    def _bound_output(self, name: str, output: str) -> str:
        """Cap one tool result and a conversation's cumulative tool output, with an explicit marker.

        A truncated result is still one JSON object (``truncated``, totals, a prefix and how to get the
        rest), never a silent cut. The conversation budget stops a long tool loop from growing the
        prompt without bound; evidence already returned stays in the conversation."""
        if self.output_limits is not None:
            return self._bound_strict(output)
        if name in self.uncapped_tools:
            return output
        per_tool = int(self.budget.get("tool_output_chars", 24000))
        per_conversation = int(self.budget.get("conversation_tool_chars", 160000))
        limit = per_tool
        reason = "per-tool output cap"
        key = outcomes.current_context_id()
        if key is not None:
            session_keys = self._session_keys.get()
            if session_keys is not None:
                session_keys.add(key)
            with self._conversation_lock:
                used = self._conversation_chars.get(key, 0)
                remaining = max(self.min_budget_exhausted_chars, per_conversation - used)
                if remaining < limit:
                    limit, reason = remaining, "conversation tool-output budget"
                self._conversation_chars[key] = used + min(len(output), limit)
        if len(output) <= limit:
            return output
        return json.dumps({
            "truncated": True,
            "reason": reason,
            "total_chars": len(output),
            "returned_chars": limit,
            "output_prefix": output[:limit],
            "hint": self.truncation_hint,
        }, ensure_ascii=False)

    @staticmethod
    def _hard_bounded(output: str, limit: int) -> str:
        """A truncation envelope whose serialized length is at most ``limit`` (the prefix shrinks to make room). It carries a
        hint to narrow the request when there is room for it."""
        def envelope(prefix: str, hint: bool) -> str:
            return json.dumps({"truncated": True, "total_chars": len(output), "returned_chars": len(prefix),
                               **({"hint": CUT_HINT} if hint else {}), "output_prefix": prefix}, ensure_ascii=False)
        hint = len(envelope("", True)) <= limit
        low, high = 0, min(len(output), limit)
        while low < high:
            middle = (low + high + 1) // 2
            if len(envelope(output[:middle], hint)) <= limit:
                low = middle
            else:
                high = middle - 1
        bounded = envelope(output[:low], hint)
        return bounded if len(bounded) <= limit else TRUNCATED_OUTPUT

    # -- dispatch ----------------------------------------------------------------

    def set_activity_callback(self, callback) -> None:
        self.activity_callback = callback
        try:
            self._activity_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._activity_loop = None

    def present(self, name: str, data: Any) -> Any:
        """How a structured tool result is shown to the agent (default: unchanged).

        A domain registry overrides this to change what the model reads (units, naming) without changing what the
        handler returns. It runs before the output is bounded, cached and audited, so all three see the shown form."""
        return data

    def _finish(self, name, arguments, result, cache, cache_key) -> str:
        """Serialize, bound, cache and audit one tool result (shared by sync and awaited handlers)."""
        if isinstance(result, str):
            # Text is delivered as the handler wrote it. Only JSON is re-serialized (for ``present``); the text is never
            # evaluated as a Python literal, which rewrote evidence and parsed very large outputs for nothing.
            try:
                data = json.loads(result)
            except (TypeError, ValueError, RecursionError):  # not JSON, or nested too deeply to parse
                data = None
            output = result if data is None else json.dumps(self.present(name, data), ensure_ascii=False)
        else:
            output = json.dumps(self.present(name, result), ensure_ascii=False)
        output = self._bound_output(name, output)
        if cache is not None and name in self.cacheable_tools and len(cache) < 256:
            try:
                structured = json.loads(output)
            except (TypeError, json.JSONDecodeError):
                structured = {}
            if not isinstance(structured, dict) or not structured.get("error"):
                cache[cache_key] = output
        if self.audit_callback is not None:
            self.audit_callback(name, arguments, output)
        return output

    async def _settle(self, name, arguments, pending, cache, cache_key) -> str:
        """Finish an async tool on the event loop, with the same failure record as a sync tool."""
        try:
            return self._finish(name, arguments, await pending, cache, cache_key)
        except Exception as exc:
            return self._tool_error(name, arguments, exc)

    def _error_output(self, message: str) -> str:
        output = json.dumps({"error": message})
        return self._bound_strict(output) if self.output_limits is not None else output

    def _tool_error(self, name: str, arguments: dict, exc: Exception) -> str:
        output = self._error_output(f"Tool '{name}' failed: {exc}")
        if self.audit_callback is not None:
            self.audit_callback(name, arguments, output)
        return output

    def _notify_activity(self, name: str) -> None:
        if self.activity_callback is None:
            return
        callback = getattr(self.activity_callback, "tool", None)
        if callback is None:
            return
        result = callback(name)
        if asyncio.iscoroutine(result):
            try:
                current_loop = asyncio.get_running_loop()
            except RuntimeError:
                current_loop = None
            if current_loop is self._activity_loop:
                current_loop.create_task(result)
            elif self._activity_loop is not None:
                asyncio.run_coroutine_threadsafe(result, self._activity_loop)
            else:
                result.close()

    def call(self, name: str, arguments: dict) -> str:
        if not self.can_dispatch():
            return NOT_RUN_OUTPUT  # not an error: calls of one round start one after another and may find the budget used up
        if name == "retrieve_evidence" and self.output_limits is None:
            try:
                if isinstance(arguments, dict) and "arguments_json" in arguments and not isinstance(arguments["arguments_json"], str):
                    # Models often pass the arguments as an object (or null for the schema) instead of a JSON string.
                    arguments = {**arguments, "arguments_json": json.dumps(arguments["arguments_json"], ensure_ascii=False)}
                bound = CallBinder([self._dispatcher_definition()]).bind("dispatch", name, arguments)
                try:
                    nested = json.loads(bound.arguments["arguments_json"])
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"arguments_json must be exactly one JSON object ({exc.msg} at char {exc.pos}); "
                        "send one retrieve_evidence call per tool"
                    ) from exc
                if nested is None:
                    return json.dumps(next(item for item in self.definitions()
                        if item["name"] == bound.arguments["tool_name"]))
                if not isinstance(nested, dict):
                    raise ValueError("arguments_json must encode an object")
                # A nested argument that is declared as a JSON string (``params_json``) is often sent as an object.
                nested = {
                    key: json.dumps(value, ensure_ascii=False)
                    if key.endswith("_json") and isinstance(value, (dict, list)) else value
                    for key, value in nested.items()
                }
                return self.call(bound.arguments["tool_name"], nested)
            except (ValueError, TypeError) as exc:
                return json.dumps({"error": f"Evidence dispatch failed: {exc}"})
        if (self.allowed_tools is not None and name not in self.allowed_tools) or name in self.disabled_tools:
            return self._error_output(f"Tool '{name}' is not allowed for this agent.")
        self._notify_activity(name)
        handler: Callable | None = self.handlers.get(name)
        if handler is None:
            return self._error_output(f"Tool '{name}' is not allow-listed.")
        try:
            definitions = self.definitions()
            bound = CallBinder(definitions).bind("direct-call", name, arguments)
            required = next(
                definition.get("function", definition).get("parameters", {}).get("required", [])
                for definition in definitions
                if definition.get("function", definition).get("name") == name
            )
            arguments = {
                key: value for key, value in bound.arguments.items()
                if value is not None or key in required
            }
            for guard in self.guards:
                guard(name, bound.arguments)
            cache = self._evidence_cache.get()
            cache_key = json.dumps([name, arguments], sort_keys=True)
            cached_hit = cache is not None and name in self.cacheable_tools and cache_key in cache
            self.retrieval_ledger.record(name, arguments, cached=cached_hit)
            if cached_hit:
                output = cache[cache_key]
                if self.output_limits is not None:
                    output = self._bound_strict(output)
                if self.audit_callback is not None:
                    self.audit_callback(name, arguments, output)
                return output
            result = handler(**arguments)
            if inspect.isawaitable(result):
                return self._settle(name, arguments, result, cache, cache_key)
            return self._finish(name, arguments, result, cache, cache_key)
        except Exception as exc:
            return self._tool_error(name, arguments, exc)
