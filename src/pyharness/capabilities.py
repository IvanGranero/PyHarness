"""Declared model capabilities and the single place that fits a task's intent to them.

``models.json`` says what a model can do; ``prompts.json`` says what a task wants (answer size, reasoning
level, tool budget). ``effective_settings`` is the only function that reconciles the two, so request
construction carries no per-model conditionals. Undeclared capabilities keep the behaviour the client had
before capabilities existed, except ``verbosity``, which was never sent and stays off until declared.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

REASONING_LEVELS = ("none", "minimal", "low", "medium", "high")
# Rough floor for graph/source payload in a prompt, added to the system prompt when checking context size.
MIN_DATA_TOKENS = 2000
CHARS_PER_TOKEN = 3


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ReasoningCapability(_Section):
    supported: bool = True
    levels: tuple[str, ...] = REASONING_LEVELS
    # Reasoning tokens are billed and limited as output: the answer budget needs headroom per level.
    counts_against_output: bool = False
    output_reserve: dict[str, int] = Field(default_factory=dict)
    # Request body fields that switch thinking off for a model with no ``reasoning_effort: none`` (a vLLM chat template
    # takes ``{"chat_template_kwargs": {"enable_thinking": false}}``). Sent instead of ``reasoning_effort`` whenever the
    # effective level is ``none``; the model must then list ``none`` in ``levels``.
    off_request: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check(self):
        if not self.levels or any(level not in REASONING_LEVELS for level in self.levels):
            raise ValueError(f"reasoning.levels must be a non-empty subset of {REASONING_LEVELS}")
        if self.off_request and "none" not in self.levels:
            raise ValueError("reasoning.off_request needs 'none' in reasoning.levels")
        if any(level not in REASONING_LEVELS or tokens < 0 for level, tokens in self.output_reserve.items()):
            raise ValueError("reasoning.output_reserve maps known levels to non-negative token counts")
        return self


class StructuredOutputCapability(_Section):
    json_object: bool = True
    json_schema: bool = False


class ToolCapability(_Section):
    supported: bool = True
    parallel: bool = True
    with_reasoning: bool = True
    with_structured_output: bool = True


class ModelCapabilities(_Section):
    context_window: int | None = Field(default=None, gt=0)
    max_output: int | None = Field(default=None, gt=0)
    reasoning: ReasoningCapability = ReasoningCapability()
    structured_output: StructuredOutputCapability = StructuredOutputCapability()
    tools: ToolCapability = ToolCapability()
    verbosity: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    timeout_s: float = Field(default=300.0, gt=0)

    @model_validator(mode="after")
    def check(self):
        if self.context_window and self.max_output and self.max_output > self.context_window:
            raise ValueError("max_output cannot exceed context_window")
        if self.max_output and self.reasoning.counts_against_output:
            if any(tokens > self.max_output for tokens in self.reasoning.output_reserve.values()):
                raise ValueError("a reasoning output_reserve cannot exceed max_output")
        return self


DEFAULT_CAPABILITIES = ModelCapabilities()


def _step_down(effort: str, levels: tuple[str, ...]) -> str:
    if effort in levels or effort not in REASONING_LEVELS:
        return effort
    rank = REASONING_LEVELS.index(effort)
    lower = [level for level in levels if REASONING_LEVELS.index(level) < rank]
    return max(lower, key=REASONING_LEVELS.index) if lower else min(levels, key=REASONING_LEVELS.index)


def _round_effort(effort: str | None, reasoning: ReasoningCapability) -> str | None:
    """The reasoning level for an evidence round: the model's lowest, or None when that is the task's own level."""
    if effort is None or effort == "none" or not reasoning.supported:
        return None
    lowest = min(reasoning.levels, key=REASONING_LEVELS.index)
    return lowest if REASONING_LEVELS.index(lowest) < REASONING_LEVELS.index(effort) else None


def effective_settings(
    task_settings: Mapping[str, Any], capabilities: ModelCapabilities, *, has_tools: bool = False,
) -> dict[str, Any]:
    """Fit a task's requested settings to what the model can do; the input is never mutated."""
    settings = dict(task_settings)
    reasoning = capabilities.reasoning

    effort = settings.get("reasoning_effort")
    if effort is not None:
        if not reasoning.supported:
            del settings["reasoning_effort"]
        else:
            settings["reasoning_effort"] = _step_down(effort, reasoning.levels)

    token_key = next((key for key in ("max_output_tokens", "max_completion_tokens") if key in settings), None)
    if token_key is not None:
        budget = settings[token_key]
        effort = settings.get("reasoning_effort")
        if reasoning.supported and reasoning.counts_against_output and effort and effort != "none":
            budget += reasoning.output_reserve.get(effort, 0)
        if capabilities.max_output is not None:
            budget = min(budget, capabilities.max_output)
        settings[token_key] = budget

    if not capabilities.structured_output.json_object and settings.get("response_format") == "json_object":
        del settings["response_format"]
    if "response_schema" in settings and not capabilities.structured_output.json_schema:
        del settings["response_schema"]
    if has_tools and not capabilities.tools.with_structured_output:
        settings.pop("response_format", None)
        settings.pop("response_schema", None)
    settings["verbosity_supported"] = capabilities.verbosity
    if has_tools:
        settings["tool_reasoning_supported"] = capabilities.tools.with_reasoning
        settings["parallel_tools"] = capabilities.tools.parallel
        round_effort = _round_effort(settings.get("reasoning_effort"), reasoning)
        if round_effort:
            settings["tool_round_effort"] = round_effort
    if capabilities.temperature is not None:
        settings.setdefault("temperature", capabilities.temperature)
    return settings


def _prompt_tokens(config: Mapping[str, Any]) -> int:
    system = config.get("system") or ""
    return len("\n".join(system) if isinstance(system, list) else str(system)) // CHARS_PER_TOKEN


def _answer_tokens(model_settings: Mapping[str, Any]) -> int:
    values = [model_settings.get("max_output_tokens"), model_settings.get("max_completion_tokens")]
    return max((value for value in values if isinstance(value, int)), default=0)


def _uses_tools(model_settings: Mapping[str, Any]) -> bool:
    calls = model_settings.get("max_tool_calls")
    return isinstance(calls, int) and calls > 0


def validate_tier_fit(
    prompts: Mapping[str, Mapping[str, Any]],
    tier_for: Callable[[str], str],
    capabilities_by_tier: Mapping[str, ModelCapabilities],
) -> list[str]:
    """Report every task whose requirements the model serving its tier cannot meet."""
    errors = []
    for task, config in prompts.items():
        model_settings = config.get("model_settings")
        if not isinstance(model_settings, Mapping):
            continue
        tier = tier_for(task)
        capabilities = capabilities_by_tier.get(tier)
        if capabilities is None:
            continue
        answer = _answer_tokens(model_settings)
        if capabilities.max_output is not None and answer > capabilities.max_output:
            errors.append(
                f"{task} (tier {tier}) needs up to {answer} output tokens but its model allows {capabilities.max_output}"
            )
        if _uses_tools(model_settings) and not capabilities.tools.supported:
            errors.append(f"{task} (tier {tier}) uses tools but its model does not support them")
        if capabilities.context_window is not None:
            floor = _prompt_tokens(config) + MIN_DATA_TOKENS + answer
            if floor > capabilities.context_window:
                errors.append(
                    f"{task} (tier {tier}) needs about {floor} tokens of context but its model has "
                    f"{capabilities.context_window}"
                )
    return errors
