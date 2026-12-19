"""In-memory token and cost accounting. The host supplies pricing and how task names group into phases."""

import inspect
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)


class TokenPricing(BaseModel):
    """Per-million-token pricing used by the LLM usage tracker."""
    model_config = ConfigDict(frozen=True)
    input: float = 0.0
    output: float = 0.0
    cached: float = 0.0


@dataclass
class UsageSnapshot:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    cost: float = 0.0
    cache_unreported_calls: int = 0  # calls whose provider sent no cache detail: cached_tokens=0 is then unknown
    phases: dict[str, "UsageSnapshot"] = field(default_factory=dict)
    # Requests the provider may have billed that returned no usage (timeout, dropped connection, cancellation). They are
    # not in ``calls`` and add no tokens or cost, so the totals above are a lower bound when this is not zero.
    unknown_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class UsageRecord:
    """Normalized usage and cost of one completed provider request."""

    task_name: str | None
    phase: str | None
    tier: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    cost: float
    at: datetime
    usage_known: bool = True  # False: the request returned no usage, so the zero counts and cost mean "unknown"

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


UsageSink = Callable[[UsageRecord], None]


def optional_argument(function: Callable[..., Any], name: str, value: Any) -> dict[str, Any]:
    """``{name: value}`` when ``function`` takes that keyword, so a model or executor written before it keeps working."""
    if value is None:
        return {}
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return {}
    accepted = name in parameters or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    return {name: value} if accepted else {}


class TokenTracker:
    """Token and cost totals shared by the services of one host."""

    def __init__(
        self,
        model_name: str = "",
        pricing: TokenPricing = TokenPricing(),
        phase_for_task: Callable[[str | None], str | None] | None = None,
    ):
        self.phase_for_task = phase_for_task or (lambda task_name: None)
        self.lock = threading.Lock()
        self.model_name = model_name
        self.pricing = pricing
        self._pricing_by_model: dict[str, TokenPricing] = {}
        if model_name:
            self._pricing_by_model[model_name] = pricing
        self._total = UsageSnapshot()
        self._by_phase: dict[str, UsageSnapshot] = {}
        self._sink: UsageSink | None = None

    def register_model(self, model_name: str, pricing: TokenPricing) -> None:
        with self.lock:
            self._pricing_by_model[model_name] = pricing

    def set_sink(self, sink: UsageSink | None) -> None:
        """Forward every recorded request to a durable ledger."""
        self._sink = sink

    @staticmethod
    def _token_counts(usage: Mapping[str, Any]) -> tuple[int, int, int, int]:
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
        output_details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
        input_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
        reasoning_tokens = (
            output_details.get("reasoning_tokens", 0) or 0
            if isinstance(output_details, dict)
            else 0
        )
        cached_tokens = (
            input_details.get("cached_tokens", 0) or 0
            if isinstance(input_details, dict)
            else 0
        )
        return int(input_tokens), int(output_tokens), int(cached_tokens), int(reasoning_tokens)

    def _cost(
        self, input_tokens: int, output_tokens: int, cached_tokens: int, model_name: str | None
    ) -> float:
        pricing = self._pricing_by_model.get(model_name or "", self.pricing)
        return (
            max(input_tokens - cached_tokens, 0) / 1_000_000 * pricing.input
            + cached_tokens / 1_000_000 * pricing.cached
            + output_tokens / 1_000_000 * pricing.output
        )

    def add_usage(
        self,
        usage: Mapping[str, Any] | None,
        task_name: str | None = None,
        model_name: str | None = None,
        tier: str | None = None,
    ) -> None:
        """Record one provider response, optionally attributed to a workflow phase."""
        if not usage:
            return

        input_tokens, output_tokens, cached_tokens, reasoning_tokens = self._token_counts(usage)
        cost = self._cost(input_tokens, output_tokens, cached_tokens, model_name)
        phase = self.phase_for_task(task_name)
        cache_unreported = usage.get("cache_reported") is False

        with self.lock:
            self._add_to_snapshot(
                self._total,
                input_tokens,
                output_tokens,
                cached_tokens,
                reasoning_tokens,
                cost,
                cache_unreported,
            )
            if phase:
                phase_snapshot = self._by_phase.setdefault(phase, UsageSnapshot())
                self._add_to_snapshot(
                    phase_snapshot,
                    input_tokens,
                    output_tokens,
                    cached_tokens,
                    reasoning_tokens,
                    cost,
                    cache_unreported,
                )

        self._send(UsageRecord(
            task_name=task_name,
            phase=phase,
            tier=tier or "",
            model=model_name or self.model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            cost=cost,
            at=datetime.now(timezone.utc),
        ))

    def add_unknown_usage(
        self, task_name: str | None = None, model_name: str | None = None, tier: str | None = None,
    ) -> None:
        """Count one request that may have been billed and returned no usage. No tokens or cost are estimated."""
        phase = self.phase_for_task(task_name)
        with self.lock:
            self._total.unknown_calls += 1
            if phase:
                self._by_phase.setdefault(phase, UsageSnapshot()).unknown_calls += 1
        self._send(UsageRecord(
            task_name=task_name, phase=phase, tier=tier or "", model=model_name or self.model_name, input_tokens=0,
            output_tokens=0, cached_tokens=0, reasoning_tokens=0, cost=0.0, at=datetime.now(timezone.utc),
            usage_known=False,
        ))

    def _send(self, record: UsageRecord) -> None:
        sink = self._sink
        if sink is not None:
            try:
                sink(record)
            except Exception:
                logger.exception("LLM usage sink failed; session totals are unaffected")

    @staticmethod
    def _add_to_snapshot(
        snapshot: UsageSnapshot,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
        reasoning_tokens: int,
        cost: float,
        cache_unreported: bool = False,
    ) -> None:
        snapshot.calls += 1
        snapshot.cache_unreported_calls += int(cache_unreported)
        snapshot.input_tokens += input_tokens
        snapshot.output_tokens += output_tokens
        snapshot.cached_tokens += cached_tokens
        snapshot.reasoning_tokens += reasoning_tokens
        snapshot.cost += cost

    def snapshot(self) -> UsageSnapshot:
        with self.lock:
            return UsageSnapshot(
                calls=self._total.calls,
                input_tokens=self._total.input_tokens,
                output_tokens=self._total.output_tokens,
                cached_tokens=self._total.cached_tokens,
                reasoning_tokens=self._total.reasoning_tokens,
                cost=self._total.cost,
                cache_unreported_calls=self._total.cache_unreported_calls,
                unknown_calls=self._total.unknown_calls,
                phases={phase: self._copy_snapshot(snapshot) for phase, snapshot in self._by_phase.items()},
            )

    def phase_snapshot(self, phase: str) -> UsageSnapshot:
        return self.snapshot().phases.get(phase, UsageSnapshot())

    @staticmethod
    def _copy_snapshot(snapshot: UsageSnapshot) -> UsageSnapshot:
        return UsageSnapshot(
            calls=snapshot.calls,
            input_tokens=snapshot.input_tokens,
            output_tokens=snapshot.output_tokens,
            cached_tokens=snapshot.cached_tokens,
            reasoning_tokens=snapshot.reasoning_tokens,
            cost=snapshot.cost,
            cache_unreported_calls=snapshot.cache_unreported_calls,
            unknown_calls=snapshot.unknown_calls,
        )

    def estimate_usage_cost(
        self,
        usage: Mapping[str, Any],
        model_name: str | None = None,
    ) -> float:
        input_tokens, output_tokens, cached_tokens, _ = self._token_counts(usage)
        return self._cost(input_tokens, output_tokens, cached_tokens, model_name)

    def log_summary(self) -> None:
        snapshot = self.snapshot()
        report = (
            f"\n{'=' * 60}\n"
            " LLM TOKEN USAGE & COST SUMMARY\n"
            f"{'=' * 60}\n"
            f"  Total API Calls   : {snapshot.calls}\n"
            + (f"  Unknown Usage     : {snapshot.unknown_calls} request(s); the totals below do not include them\n"
               if snapshot.unknown_calls else "")
            +
            f"  Input Tokens      : {snapshot.input_tokens:,}\n"
            f"  Cached Input      : {snapshot.cached_tokens:,}"
            + (f" (provider reported no cache detail for {snapshot.cache_unreported_calls} of {snapshot.calls} calls)"
               if snapshot.cache_unreported_calls else "")
            + "\n"
            f"  Output Tokens     : {snapshot.output_tokens:,}\n"
            f"  Reasoning Tokens  : {snapshot.reasoning_tokens:,}\n"
            f"  Total Tokens      : {snapshot.total_tokens:,}\n"
            f"  Estimated Cost    : ${snapshot.cost:.4f} USD\n"
        )
        for phase, phase_snapshot in snapshot.phases.items():
            report += (
                f"  {phase.title():<17}: {phase_snapshot.total_tokens:,} tokens, "
                f"${phase_snapshot.cost:.4f}\n"
            )
        report += f"{'=' * 60}\n"
        logger.info(report)
