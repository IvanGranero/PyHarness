"""Task-oriented LLM execution and usage tracking."""

import inspect
import hashlib
import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any, Awaitable, Callable

from pyharness import outcomes
from pyharness.capabilities import DEFAULT_CAPABILITIES, ModelCapabilities, effective_settings
from pyharness.prompts import CACHE_BREAKPOINT, PromptCatalog
from pyharness.harness import Model
from pyharness.providers.client import ToolDefinition, ToolHandler, UsageCallback
from pyharness.structured import SchemaRegistry
from pyharness.task_model import TaskModel
from pyharness.tool_loop import LoopHooks
from pyharness.tool_history import HistoryRecord
from pyharness.usage import TokenPricing, TokenTracker, optional_argument

logger = logging.getLogger(__name__)


class LLMService:
    """Execute named prompt tasks and track their token usage and cost."""

    capabilities: ModelCapabilities = DEFAULT_CAPABILITIES

    def __init__(
        self,
        model: Model,
        model_name: str,
        pricing: TokenPricing,
        prompts: PromptCatalog,
        schemas: SchemaRegistry | None = None,
        audit_tags: Mapping[str, str] | None = None,
        usage_listener: UsageCallback | None = None,
        tracker: TokenTracker | None = None,
        tier: str = "",
        capabilities: ModelCapabilities | None = None,
    ) -> None:
        """``model`` is the one core entry (``generate_chat``): an ``LLMClient`` for a real provider or a
        ``ScriptedModel``. The service owns it from here on: ``aclose`` closes it, and the pause waiter and request gate
        are forwarded to it when it has them (``LLMClient`` does). ``model_name`` is what usage and cost are filed under."""
        self.capabilities = capabilities or DEFAULT_CAPABILITIES
        self.model = model
        self.schemas = schemas or SchemaRegistry()
        self.audit_tags = dict(audit_tags or {})
        self.prompts = self._load_prompts(prompts)
        self.tracker = tracker or TokenTracker()
        self.tracker.register_model(model_name, pricing)
        self.model_name = model_name
        self.tier = tier
        self.usage_listener = usage_listener
        self.audit_context_id: str | None = None

    async def aclose(self) -> None:
        close = getattr(self.model, "aclose", None)
        if close is not None:
            await close()

    def _load_prompts(self, prompts: PromptCatalog) -> dict[str, dict[str, Any]]:
        """Load task templates and model defaults; fail at construction, never later as "task not found"."""
        try:
            return prompts.load()
        except Exception as exc:
            raise RuntimeError(f"Failed to load prompts.json: {exc}") from exc

    async def execute_task(
        self,
        task_name: str,
        kwargs: Mapping[str, Any],
        context_id: str | None = None,
        settings_override: Mapping[str, Any] | None = None,
        usage_callback: UsageCallback | None = None,
        tools: Sequence[ToolDefinition] | None = None,
        tool_handler: ToolHandler | None = None,
        preloaded_history: Sequence[HistoryRecord] | None = None,
        tool_trace: list[dict[str, Any]] | None = None,
        hooks: LoopHooks | None = None,
        can_dispatch: Callable[[], bool] | None = None,
        unknown_usage_callback: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> str:
        """Render and execute one configured prompt task. ``tool_trace`` receives the executed
        tool calls with their outputs. ``hooks`` is the host's tool-loop policy (``LoopHooks``). ``can_dispatch`` is asked
        before every tool call (a host's hard budget stops the loop through it)."""
        if task_name not in self.prompts:
            raise ValueError(f"Task '{task_name}' not found in prompts.json")

        task_config = self.prompts[task_name]
        system_prompt = (
            "\n".join(task_config["system"])
            if isinstance(task_config["system"], list)
            else task_config["system"]
        )
        template = (
            "\n".join(task_config["template"])
            if isinstance(task_config["template"], list)
            else task_config["template"]
        )
        user_prompt = template.format(**kwargs)
        settings = task_config.get("model_settings", {})
        if settings_override:
            settings = {**settings, **settings_override}
        settings = effective_settings(settings, self.capabilities, has_tools=bool(tools and tool_handler))
        schema_name = settings.get("response_schema")
        if isinstance(schema_name, str):
            schema = self.schemas.schema_for(schema_name)
            if schema is None:
                logger.warning("No structured-output schema registered as %r; using JSON mode.", schema_name)
                settings = {key: value for key, value in settings.items() if key != "response_schema"}
            else:
                settings = {**settings, "response_schema": {"name": schema_name, "schema": schema}}

        start_time = time.time()
        logger.debug(
            "LLM Service (%s): Executing async task '%s'",
            self.model_name,
            task_name,
        )
        # Filled in while requests complete; the audit record is written after the last one, so it carries the totals.
        audit_meta: dict[str, Any] = {
            "task_name": task_name, "task_context_id": context_id,
            "prompt_version": task_config.get("version", "unversioned"),
            "system_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
            "user_sha256": hashlib.sha256(user_prompt.encode("utf-8")).hexdigest(),
            # What a prefix cache can reuse across requests: the system prompt plus the user text before the breakpoint.
            "prefix_sha256": hashlib.sha256(
                (system_prompt + "\n" + user_prompt.partition(CACHE_BREAKPOINT)[0]).encode("utf-8")).hexdigest(),
            "usage": {"tokens_in_uncached": 0, "tokens_in_cached": 0, "tokens_out": 0, "tokens_reasoning": 0, "requests": 0},
            "cost_usd": 0.0,
            **self.audit_tags,
        }
        collector = outcomes.current()
        if collector is not None:
            audit_meta["pipeline_stage"] = collector.stage

        async def record_request_usage(usage_dict: Mapping[str, Any]) -> None:
            self.tracker.add_usage(
                usage_dict,
                task_name=task_name,
                model_name=self.model_name,
                tier=getattr(self, "tier", ""),
            )
            cost = self.tracker.estimate_usage_cost(usage_dict, model_name=self.model_name)
            outcomes.note_usage(usage_dict, cost)
            total = audit_meta["usage"]
            tokens_in = int(usage_dict.get("input_tokens") or 0)
            cached = min(int((usage_dict.get("input_token_details") or {}).get("cache_read") or 0), tokens_in)
            total["tokens_in_uncached"] += tokens_in - cached     # input_tokens is inclusive of cached (client normalisation)
            total["tokens_in_cached"] += cached
            total["tokens_out"] += int(usage_dict.get("output_tokens") or 0)
            total["tokens_reasoning"] += int((usage_dict.get("output_token_details") or {}).get("reasoning") or 0)
            total["requests"] += 1
            audit_meta["cost_usd"] = None if cost is None or audit_meta["cost_usd"] is None else audit_meta["cost_usd"] + cost
            for callback in (usage_callback, self.usage_listener):
                if callback is not None:
                    callback_result = callback(usage_dict, cost)
                    if inspect.isawaitable(callback_result):
                        await callback_result

        async def record_unknown_usage(info: Mapping[str, Any]) -> None:
            self.tracker.add_unknown_usage(task_name, self.model_name, getattr(self, "tier", ""))
            outcomes.note_unknown_usage()
            audit_meta["usage"]["requests_unknown"] = audit_meta["usage"].get("requests_unknown", 0) + 1
            if unknown_usage_callback is not None:
                callback_result = unknown_usage_callback(info)
                if inspect.isawaitable(callback_result):
                    await callback_result

        try:
            result_text, usage_dict = await self.model.generate_chat(
                system_prompt,
                user_prompt,
                settings,
                self.audit_context_id or context_id,
                tools=tools,
                tool_handler=tool_handler,
                audit_metadata=audit_meta,
                preloaded_history=preloaded_history,
                request_usage_callback=record_request_usage,
                tool_trace=tool_trace,
                hooks=hooks,
                can_dispatch=can_dispatch,
                **optional_argument(self.model.generate_chat, "request_unknown_usage_callback", record_unknown_usage),
            )
        finally:
            outcomes.note_call(task_name, self.model_name, time.time() - start_time)

        elapsed = time.time() - start_time
        logger.debug(
            "LLM Service (%s): Task '%s' completed in %.2fs",
            self.model_name,
            task_name,
            elapsed,
        )
        preview = (
            result_text[:75].replace("\n", " ") + "..."
            if len(result_text) > 75
            else result_text
        )
        logger.debug("[LLM Response Preview] %s", preview)
        return result_text

    def task_model(self, task_name: str, **options: Any) -> TaskModel:
        """The task as a ``Model`` for a ``Session`` (see ``pyharness.task_model``)."""
        return TaskModel(self, task_name, **options)

    def set_audit_context(self, context_id: str | None) -> None:
        """Override per-task audit filenames for one application run."""
        self.audit_context_id = context_id

    def set_usage_listener(self, listener: UsageCallback | None) -> None:
        """Set a process-local observer for completed LLM usage records."""
        self.usage_listener = listener

    def set_pause_waiter(
        self, waiter: Callable[[], Awaitable[None]] | None
    ) -> None:
        """Forward the application pause gate to provider-request boundaries."""
        set_waiter = getattr(self.model, "set_pause_waiter", None)
        if set_waiter is not None:
            set_waiter(waiter)

    def set_request_gate(
        self, gate: Callable[[], Awaitable[None]] | None
    ) -> None:
        """Forward the usage-budget gate to provider-request boundaries."""
        set_gate = getattr(self.model, "set_request_gate", None)
        if set_gate is not None:
            set_gate(gate)
