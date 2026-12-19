"""A catalog task as a ``Model``: lets a ``Session`` run on a named prompt task.

``Session`` talks to a ``Model`` (``generate_chat``). A host that keeps its prompts, tiers and schemas in a prompt
catalog wants the session's model calls to go through that same path as every other task call: the task's system prompt
and settings, its tier, the usage ledger, budgets, retries and the audit record. ``TaskModel`` is that adapter. It owns
no logic of its own: every call is one ``execute_task`` on the service that built it, so a session turn and a plain task
call cannot differ.

The session's own system prompt and audit metadata are not used: the task supplies the system prompt and the service
builds the audit record. The session's message is passed to the task's template as ``message_variable``; the conversation
history stays the raw messages, not the rendered template.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from pyharness.tool_history import HistoryRecord
from pyharness.tool_loop import LoopHooks
from pyharness.usage import optional_argument


class TaskExecutor(Protocol):
    """``LLMService`` and ``TieredLLMService``."""

    async def execute_task(self, task_name: str, kwargs: Mapping[str, Any], context_id: str | None = None, **options: Any) -> str: ...


class TaskModel:
    def __init__(
        self,
        executor: TaskExecutor,
        task_name: str,
        *,
        variables: Callable[[], Mapping[str, Any]] | None = None,
        message_variable: str = "user_input",
    ) -> None:
        """``variables`` is called for every request and supplies the template's other placeholders (host state)."""
        self.executor = executor
        self.task_name = task_name
        self.variables = variables
        self.message_variable = message_variable

    async def generate_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        model_settings: Mapping[str, Any] | None = None,
        context_id: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tool_handler: Callable[..., Any] | None = None,
        audit_metadata: Mapping[str, Any] | None = None,
        preloaded_history: Sequence[HistoryRecord] | None = None,
        request_usage_callback: Callable[..., Any] | None = None,
        tool_trace: list[dict[str, Any]] | None = None,
        hooks: LoopHooks | None = None,
        can_dispatch: Callable[[], bool] | None = None,
        request_unknown_usage_callback: Callable[..., Any] | None = None,
    ) -> tuple[str, Mapping[str, Any]]:
        kwargs = {**(self.variables() if self.variables is not None else {}), self.message_variable: user_prompt}
        totals = {"input_tokens": 0, "output_tokens": 0, "requests": 0}

        async def on_usage(usage: Mapping[str, Any], cost: float | None = None) -> None:
            totals["input_tokens"] += int(usage.get("input_tokens") or 0)
            totals["output_tokens"] += int(usage.get("output_tokens") or 0)
            totals["requests"] += 1
            if request_usage_callback is not None:
                result = request_usage_callback(usage)
                if inspect.isawaitable(result):
                    await result

        options: dict[str, Any] = {
            "settings_override": dict(model_settings) if model_settings else None,
            "usage_callback": on_usage, "tools": tools, "tool_handler": tool_handler,
            "preloaded_history": preloaded_history, "tool_trace": tool_trace,
        }
        # Optional arguments are passed only when set, so an executor that does not know them keeps working.
        for key, value in (("hooks", hooks), ("can_dispatch", can_dispatch)):
            if value is not None:
                options[key] = value
        options.update(optional_argument(self.executor.execute_task, "unknown_usage_callback",
                                         request_unknown_usage_callback))
        text = await self.executor.execute_task(self.task_name, kwargs, context_id, **options)
        return text, totals
