"""Task-aware routing between a host's named model tiers: each prompt task names the tier that serves it."""
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pyharness.prompts import PromptCatalog
from pyharness.providers.client import ToolDefinition, ToolHandler, UsageCallback
from pyharness.task_model import TaskModel
from pyharness.tool_history import HistoryRecord
from pyharness.tool_loop import LoopHooks


class TaskRoutingProfile(BaseModel):
    """Opt-in task routing; the threshold measures text characters."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    tier: str | None = None
    settings_override: dict[str, Any] = Field(default_factory=dict)
    high_complexity_tier: str | None = None
    context_chars_threshold: int = Field(default=24000, gt=0, strict=True)

    @field_validator("settings_override")
    @classmethod
    def settings_must_not_select_model(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = {"tier", "model", "model_name", "model_id", "deployment", "provider", "base_url"}
        if reserved.intersection(value):
            raise ValueError("routing and model selection belong to configured service slots")
        return value


class TieredLLMService:
    """Route prompt tasks to the service of the tier their ``prompts.json`` entry names."""

    def __init__(
        self,
        services: Mapping[str, Any],
        prompts: PromptCatalog,
        tiers: Sequence[str],
        task_profiles: Mapping[str, TaskRoutingProfile | Mapping[str, Any]] | None = None,
    ):
        self.tiers = tuple(tiers)
        if set(services) != set(self.tiers):
            raise ValueError(f"A service is required for exactly these tiers: {', '.join(self.tiers)}")
        self.services = dict(services)
        self.prompts = prompts
        self.task_profiles = {
            task_name: TaskRoutingProfile.model_validate(profile)
            for task_name, profile in (task_profiles or {}).items()
        }
        for task_name, profile in self.task_profiles.items():
            for tier in (profile.tier, profile.high_complexity_tier):
                if tier is not None:
                    self._checked(tier)

    def _checked(self, tier: str) -> str:
        if tier not in self.tiers:
            raise ValueError(f"Unknown model tier {tier!r}; this host has: {', '.join(self.tiers)}")
        return tier

    @staticmethod
    def _context_chars(value: Any) -> int:
        if isinstance(value, str):
            return len(value)
        if isinstance(value, Mapping):
            return sum(TieredLLMService._context_chars(item) for item in value.values())
        if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
            return sum(TieredLLMService._context_chars(item) for item in value)
        return 0

    def _tier_for(
        self,
        task_name: str,
        kwargs: Mapping[str, Any],
        settings_override: Mapping[str, Any] | None = None,
    ) -> str:
        """Choose a model tier according to the task's reasoning requirements."""
        if (
            settings_override is not None
            and "tier" in settings_override
        ):
            return self._checked(settings_override["tier"])
        tier = self._default_tier(task_name)
        profile = self.task_profiles.get(task_name)
        if profile is None:
            return tier
        if profile.tier is not None:
            tier = profile.tier
        if (profile.high_complexity_tier is not None
                and self._context_chars(kwargs) >= profile.context_chars_threshold):
            tier = profile.high_complexity_tier
        return tier

    def _default_tier(self, task_name: str) -> str:
        task = self.prompts.load().get(task_name)
        if task is None:
            raise ValueError(f"Task '{task_name}' not found in prompts.json")
        tier = task.get("tier")
        if tier not in self.tiers:
            raise ValueError(f"Task '{task_name}' needs a \"tier\" in prompts.json, one of: {', '.join(self.tiers)}")
        return tier

    def tier_for(
        self,
        task_name: str,
        kwargs: Mapping[str, Any],
        settings_override: Mapping[str, Any] | None = None,
    ) -> str:
        """Expose deterministic task-to-tier routing for model selection."""
        return self._tier_for(task_name, kwargs, settings_override)

    def model_for(self, tier: str, task_name: str | None = None) -> str:
        """Name of the model serving a tier."""
        service = self.services.get(self._checked(tier))
        if service is None and task_name is not None:
            service = self.services[self._tier_for(task_name, {})]
        return str(getattr(service, "model_name", "") or "")

    def _configured_services(self) -> list[Any]:
        """Every distinct service once (one service may serve several tiers; it is closed and wired once)."""
        services = list(self.services.values())
        return list({id(service): service for service in services}.values())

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
        tier = self._tier_for(task_name, kwargs, settings_override)
        profile = self.task_profiles.get(task_name)
        effective_settings = dict(profile.settings_override) if profile else {}
        if settings_override is not None:
            effective_settings.update({
                key: value for key, value in settings_override.items() if key != "tier"
            })
        optional = {key: value for key, value in (
            ("tool_trace", tool_trace), ("hooks", hooks), ("can_dispatch", can_dispatch),
            ("unknown_usage_callback", unknown_usage_callback)) if value is not None}
        service = self.services[tier]
        return await service.execute_task(
            task_name, kwargs, context_id, effective_settings or None, usage_callback, tools, tool_handler,
            preloaded_history, **optional,
        )

    def task_model(self, task_name: str, **options: Any) -> TaskModel:
        """The task as a ``Model`` for a ``Session``; each request is routed to the task's tier."""
        return TaskModel(self, task_name, **options)

    @property
    def tracker(self):
        return next(iter(self.services.values())).tracker  # one tracker is shared by every service

    async def aclose(self) -> None:
        async with AsyncExitStack() as stack:
            for service in self._configured_services():
                stack.push_async_callback(service.aclose)

    def log_summary(self) -> None:
        if hasattr(self.tracker, "log_summary"):
            self.tracker.log_summary()

    def set_usage_listener(self, listener: UsageCallback | None) -> None:
        """Forward usage events from every model tier to one observer."""
        for service in self._configured_services():
            if hasattr(service, "set_usage_listener"):
                service.set_usage_listener(listener)

    def set_audit_context(self, context_id: str | None) -> None:
        """Route one application-run audit context to every model service."""
        for service in self._configured_services():
            if hasattr(service, "set_audit_context"):
                service.set_audit_context(context_id)

    def set_pause_waiter(
        self, waiter: Callable[[], Awaitable[None]] | None
    ) -> None:
        """Forward the application pause gate to each tier's LLM service."""
        for service in self._configured_services():
            set_pause_waiter = getattr(service, "set_pause_waiter", None)
            if callable(set_pause_waiter):
                set_pause_waiter(waiter)

    def set_request_gate(
        self, gate: Callable[[], Awaitable[None]] | None
    ) -> None:
        """Forward the usage-budget gate to each tier's LLM service."""
        for service in self._configured_services():
            set_request_gate = getattr(service, "set_request_gate", None)
            if callable(set_request_gate):
                set_request_gate(gate)
