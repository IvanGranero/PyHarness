"""Durable per-project LLM usage totals and budget enforcement.

The in-memory :class:`~pyharness.usage.TokenTracker` describes the current process
session. This ledger turns the same per-request records into aggregated totals
keyed by run, phase, task, tier, model and calendar day, and writes them to the
host's ``UsageStore`` from a background thread so provider requests never wait on disk.
Only sums are persisted; individual request prompts and payloads stay in the
optional audit log.

Run attribution is carried by a ``ContextVar`` (:func:`usage_scope`) so concurrent
asyncio tasks of one workflow run share a key without threading it through every
call. Requests outside a scope (REPL commands, ad-hoc tools) use ``ADHOC_RUN_KEY``.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Awaitable, Callable, Iterable, Iterator, Literal, Mapping, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyharness.usage import UsageRecord, UsageSnapshot

logger = logging.getLogger(__name__)

ADHOC_RUN_KEY = "adhoc"
UNATTRIBUTED_PHASE = "unattributed"
UNKNOWN_VALUE = "unknown"

_METRICS = ("usd", "tokens")


Period = Literal["run", "day", "week", "month", "all"]
_CALENDAR_PERIODS = ("day", "week", "month")


class BudgetWindow(BaseModel):
    """One named spend window with soft and hard limits; ``None`` disables a limit.

    ``period`` says what the window counts: ``run`` is one workflow run (a resume keeps accumulating on the
    same run, whatever the day); ``day``, ``week`` (ISO, Monday first) and ``month`` are calendar buckets of
    the ledger's ``day_of`` function; ``all`` is everything the usage store holds. The host picks the names,
    the labels shown in messages and which windows exist; the harness only counts and enforces.
    Soft limits warn, hard limits pause.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1)
    period: Period
    label: str = ""
    soft_usd: float | None = Field(default=None, gt=0)
    hard_usd: float | None = Field(default=None, gt=0)
    soft_tokens: int | None = Field(default=None, gt=0)
    hard_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def soft_limits_must_not_exceed_hard_limits(self) -> "BudgetWindow":
        for metric in _METRICS:
            soft, hard = self.limit("soft", metric), self.limit("hard", metric)
            if soft is not None and hard is not None and soft > hard:
                raise ValueError(f"{self.name} soft {metric} limit must not exceed the hard limit")
        return self

    def limit(self, level: str, metric: str) -> float | None:
        return getattr(self, f"{level}_{metric}")

    @property
    def title(self) -> str:
        return self.label or self.name


class LLMBudgets(BaseModel):
    """The budget windows a host enforces; no windows means no limits."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    windows: tuple[BudgetWindow, ...] = ()

    @model_validator(mode="after")
    def window_names_must_be_unique(self) -> "LLMBudgets":
        names = [window.name for window in self.windows]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"budget window names must be unique: {', '.join(duplicates)}")
        return self

    def window(self, name: str) -> BudgetWindow | None:
        return next((window for window in self.windows if window.name == name), None)

    def limit(self, window: str, level: str, metric: str) -> float | None:
        found = self.window(window)
        return None if found is None else found.limit(level, metric)

    @property
    def configured(self) -> bool:
        return any(
            window.limit(level, metric) is not None
            for window in self.windows
            for level in ("soft", "hard")
            for metric in _METRICS
        )


class UsageStore(Protocol):
    def add_llm_usage(self, rows: list[dict[str, Any]]) -> None: ...

    def load_llm_usage(
        self, *, run_key: str | None = None, from_date: str | None = None
    ) -> list[dict[str, Any]]: ...


@dataclass(frozen=True)
class UsageTotals:
    calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost: float = 0.0
    unknown_calls: int = 0  # requests that returned no usage: not in ``calls``, tokens or cost

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "UsageTotals") -> "UsageTotals":
        return UsageTotals(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cost=self.cost + other.cost,
            unknown_calls=self.unknown_calls + other.unknown_calls,
        )

    @classmethod
    def from_record(cls, record: UsageRecord) -> "UsageTotals":
        return cls(
            calls=int(record.usage_known),
            unknown_calls=int(not record.usage_known),
            input_tokens=record.input_tokens,
            cached_tokens=record.cached_tokens,
            output_tokens=record.output_tokens,
            reasoning_tokens=record.reasoning_tokens,
            cost=record.cost,
        )

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "UsageTotals":
        return cls(
            calls=int(row.get("calls", 0) or 0),
            input_tokens=int(row.get("input_tokens", 0) or 0),
            cached_tokens=int(row.get("cached_tokens", 0) or 0),
            output_tokens=int(row.get("output_tokens", 0) or 0),
            reasoning_tokens=int(row.get("reasoning_tokens", 0) or 0),
            cost=float(row.get("cost_usd", 0.0) or 0.0),
            unknown_calls=int(row.get("unknown_calls", 0) or 0),
        )


@dataclass(frozen=True)
class BudgetBreach:
    level: str  # "soft" | "hard"
    window: str  # the budget window's name
    metric: str  # "usd" | "tokens"
    limit: float
    used: float
    label: str = ""  # how the window reads in a message; the name when empty
    unknown_calls: int = 0  # requests in the window that returned no usage, so ``used`` may be low

    @property
    def message(self) -> str:
        window = self.label or self.window
        if self.metric == "usd":
            amount = f"${self.used:,.4f} of ${self.limit:,.4f}"
        else:
            amount = f"{int(self.used):,} of {int(self.limit):,} tokens"
        if self.unknown_calls:
            amount += f", plus {self.unknown_calls} request(s) of unknown usage"
        if self.level == "hard":
            return f"LLM hard budget reached for {window}: {amount}"
        return f"LLM soft budget reached for {window}: {amount}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "window": self.window,
            "label": self.label,
            "metric": self.metric,
            "limit": self.limit,
            "used": self.used,
            "unknown_calls": self.unknown_calls,
            "message": self.message,
        }


class BudgetExceededError(RuntimeError):
    """Raised before a provider request when a hard budget is exhausted and the
    caller has no way to pause (REPL and other ad-hoc requests)."""

    def __init__(self, breach: BudgetBreach) -> None:
        super().__init__(f"{breach.message}. Raise the window's limit to continue.")
        self.breach = breach


HardLimitHandler = Callable[[BudgetBreach], Awaitable[None]]
BudgetNotifier = Callable[[BudgetBreach, str], None]


@dataclass
class UsageScope:
    """Mutable attribution for the current workflow run.

    ``on_hard_limit`` is awaited when a hard budget blocks the next request; it
    should pause and return once the run is resumed, after which the budget is
    re-checked. Without a handler the request raises ``BudgetExceededError``.
    """

    run_key: str = ADHOC_RUN_KEY
    on_hard_limit: HardLimitHandler | None = None


_ADHOC_SCOPE = UsageScope()
_current_scope: ContextVar[UsageScope | None] = ContextVar("llm_usage_scope", default=None)


def current_usage_scope() -> UsageScope:
    """The usage scope of the running task, or the ad-hoc scope outside any ``usage_scope``."""
    return _current_scope.get() or _ADHOC_SCOPE


@contextmanager
def usage_scope(scope: UsageScope) -> Iterator[UsageScope]:
    """Attribute provider requests made in this context (and tasks it spawns) to ``scope``."""
    token = _current_scope.set(scope)
    try:
        yield scope
    finally:
        _current_scope.reset(token)


@dataclass(frozen=True)
class UsageReport:
    """Persisted usage summary for display; all project figures come from storage."""

    session: UsageSnapshot | None
    run_key: str | None
    run: UsageTotals
    run_by_phase: dict[str, UsageTotals]
    project: UsageTotals
    project_by_phase: dict[str, UsageTotals]
    project_by_model: dict[str, UsageTotals]
    project_by_task: dict[str, UsageTotals]
    project_runs: int
    first_date: str | None
    last_date: str | None
    day: str  # the calendar day the ledger is on
    windows: dict[str, UsageTotals]  # totals of each budget window, by window name
    budgets: LLMBudgets
    breaches: tuple[BudgetBreach, ...] = field(default_factory=tuple)


_Key = tuple[str, str, str, str, str, str]


@dataclass
class _PendingRow:
    totals: UsageTotals
    first_at: str
    last_at: str


def utc_day(at: datetime) -> date:
    """Default ``day_of``: the UTC calendar day of an instant."""
    return at.astimezone(timezone.utc).date()


def _bucket(period: str, day: date) -> str:
    """Sortable id of the calendar ``period`` bucket that holds ``day``."""
    if period == "day":
        return day.isoformat()
    if period == "week":
        year, week, _ = day.isocalendar()
        return f"{year}-W{week:02d}"
    return f"{day.year}-{day.month:02d}"


def _row_day(row: Mapping[str, Any]) -> date:
    return date.fromisoformat(str(row["usage_date"]))


def _sum_rows(rows: Iterable[Mapping[str, Any]]) -> UsageTotals:
    total = UsageTotals()
    for row in rows:
        total = total + UsageTotals.from_row(row)
    return total


def _group(rows: Iterable[Mapping[str, Any]], label: Callable[[Mapping[str, Any]], str]) -> dict[str, UsageTotals]:
    grouped: dict[str, UsageTotals] = {}
    for row in rows:
        name = label(row)
        grouped[name] = grouped.get(name, UsageTotals()) + UsageTotals.from_row(row)
    return dict(sorted(grouped.items(), key=lambda item: (-item[1].cost, -item[1].total_tokens, item[0])))


class UsageLedger:
    """Aggregate per-request usage into durable project totals and enforce budgets."""

    def __init__(
        self,
        store: UsageStore,
        budgets: LLMBudgets | None = None,
        notifier: BudgetNotifier | None = None,
        *,
        flush_interval: float = 1.0,
        flush_batch: int = 50,
        clock: Callable[[], datetime] | None = None,
        day_of: Callable[[datetime], date] | None = None,
    ) -> None:
        """``day_of`` maps an instant to the calendar day usage is dated by (and day, week and month windows
        reset on); the default is the UTC day, a host with a local-day policy passes its own."""
        self._store = store
        self._budgets = budgets or LLMBudgets()
        self._notifier = notifier
        self._flush_interval = flush_interval
        self._flush_batch = max(1, flush_batch)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._pending: dict[_Key, _PendingRow] = {}
        self._pending_records = 0
        self._run_totals: dict[str, UsageTotals] = {}
        self._day_of = day_of or utc_day
        stored = store.load_llm_usage()
        self._today = self._day_of(self._clock())
        self._buckets = {period: _bucket(period, self._today) for period in _CALENDAR_PERIODS}
        self._calendar = {
            period: _sum_rows(row for row in stored if _bucket(period, _row_day(row)) == self._buckets[period])
            for period in _CALENDAR_PERIODS
        }
        self._all_totals = _sum_rows(stored)
        self._notified: set[tuple[Any, ...]] = set()
        self._closed = False
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._writer = threading.Thread(
            target=self._write_loop, name="llm-usage-ledger", daemon=True
        )
        self._writer.start()

    # ---- configuration -------------------------------------------------------

    @property
    def budgets(self) -> LLMBudgets:
        return self._budgets

    def set_budgets(self, budgets: LLMBudgets) -> None:
        with self._lock:
            self._budgets = budgets
            self._notified.clear()

    # ---- recording -----------------------------------------------------------

    def record(self, record: UsageRecord) -> None:
        """Tracker sink: add one request to pending totals; never touches disk inline
        except for the first request of a run, which loads that run's stored totals."""
        run_key = current_usage_scope().run_key or ADHOC_RUN_KEY
        if run_key != ADHOC_RUN_KEY:
            self._ensure_run_loaded(run_key)
        at = record.at.astimezone(timezone.utc)
        day = self._day_of(at)
        stamp = at.isoformat()
        key: _Key = (
            run_key,
            record.phase or UNATTRIBUTED_PHASE,
            record.task_name or UNKNOWN_VALUE,
            record.tier or UNKNOWN_VALUE,
            record.model or UNKNOWN_VALUE,
            day.isoformat(),
        )
        delta = UsageTotals.from_record(record)
        with self._lock:
            pending = self._pending.get(key)
            if pending is None:
                self._pending[key] = _PendingRow(delta, stamp, stamp)
            else:
                pending.totals = pending.totals + delta
                pending.first_at = min(pending.first_at, stamp)
                pending.last_at = max(pending.last_at, stamp)
            self._pending_records += 1
            if run_key in self._run_totals:
                self._run_totals[run_key] = self._run_totals[run_key] + delta
            self._roll_locked(day)
            for period in _CALENDAR_PERIODS:
                if _bucket(period, day) == self._buckets[period]:
                    self._calendar[period] = self._calendar[period] + delta
            self._all_totals = self._all_totals + delta
            flush_now = self._pending_records >= self._flush_batch or self._closed
        if flush_now:
            if self._closed:
                self.flush()
            else:
                self._wake.set()

    def _ensure_run_loaded(self, run_key: str) -> None:
        with self._lock:
            if run_key in self._run_totals:
                return
        try:
            stored = _sum_rows(self._store.load_llm_usage(run_key=run_key))
        except Exception:
            logger.exception("Could not load stored LLM usage for run %s", run_key)
            stored = UsageTotals()
        with self._lock:
            self._run_totals.setdefault(run_key, stored)

    def _roll_locked(self, day: date) -> None:
        """Start a new bucket of each calendar period once ``day`` is past the current one."""
        if day > self._today:
            self._today = day
        for period in _CALENDAR_PERIODS:
            bucket = _bucket(period, day)
            if bucket > self._buckets[period]:
                self._buckets[period] = bucket
                self._calendar[period] = UsageTotals()

    # ---- persistence ---------------------------------------------------------

    def _take_pending(self) -> dict[_Key, _PendingRow]:
        with self._lock:
            batch = self._pending
            self._pending = {}
            self._pending_records = 0
        return batch

    def _restore_pending(self, batch: dict[_Key, _PendingRow]) -> None:
        with self._lock:
            for key, row in batch.items():
                current = self._pending.get(key)
                if current is None:
                    self._pending[key] = row
                    self._pending_records += 1
                else:
                    current.totals = current.totals + row.totals
                    current.first_at = min(current.first_at, row.first_at)
                    current.last_at = max(current.last_at, row.last_at)

    @staticmethod
    def _rows(batch: Mapping[_Key, _PendingRow]) -> list[dict[str, Any]]:
        rows = []
        for (run_key, phase, task_name, tier, model, day), pending in batch.items():
            totals = pending.totals
            rows.append({
                "run_key": run_key,
                "phase": phase,
                "task_name": task_name,
                "tier": tier,
                "model": model,
                "usage_date": day,
                "calls": totals.calls,
                "input_tokens": totals.input_tokens,
                "cached_tokens": totals.cached_tokens,
                "output_tokens": totals.output_tokens,
                "reasoning_tokens": totals.reasoning_tokens,
                "cost_usd": totals.cost,
                "unknown_calls": totals.unknown_calls,
                "first_at": pending.first_at,
                "last_at": pending.last_at,
            })
        return rows

    def flush(self) -> bool:
        """Write pending totals; on failure keep them pending and return False."""
        with self._flush_lock:
            return self._flush_locked()

    def _flush_locked(self) -> bool:
        batch = self._take_pending()
        if not batch:
            return True
        try:
            self._store.add_llm_usage(self._rows(batch))
        except Exception:
            logger.exception(
                "Could not persist LLM usage totals; %d aggregate row(s) kept pending",
                len(batch),
            )
            self._restore_pending(batch)
            return False
        return True

    def _write_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self._flush_interval)
            self._wake.clear()
            if self._stop.is_set():
                break
            self.flush()

    def close(self) -> None:
        """Stop the writer and persist everything recorded so far."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._wake.set()
        self._writer.join(timeout=5)
        if not self.flush():
            with self._lock:
                lost = _sum_rows(self._rows(self._pending))
            logger.error(
                "LLM usage could not be persisted at shutdown: %d call(s), %d of unknown usage, %d tokens, $%.4f",
                lost.calls,
                lost.unknown_calls,
                lost.total_tokens,
                lost.cost,
            )

    # ---- budgets -------------------------------------------------------------

    def breaches(self, run_key: str | None = None) -> list[BudgetBreach]:
        with self._lock:
            self._roll_locked(self._day_of(self._clock()))
            budgets = self._budgets
            used_by_window = {
                window.name: self._window_totals_locked(window, run_key) for window in budgets.windows
            }
        found = []
        for window in budgets.windows:
            totals = used_by_window[window.name]
            if totals is None:
                continue
            for metric in _METRICS:
                used = totals.cost if metric == "usd" else totals.total_tokens
                hard, soft = window.limit("hard", metric), window.limit("soft", metric)
                if hard is not None and used >= hard:
                    found.append(BudgetBreach("hard", window.name, metric, hard, used, window.title, totals.unknown_calls))
                elif soft is not None and used >= soft:
                    found.append(BudgetBreach("soft", window.name, metric, soft, used, window.title, totals.unknown_calls))
        return found

    def _window_totals_locked(self, window: BudgetWindow, run_key: str | None) -> UsageTotals | None:
        """Totals the window counts now; ``None`` for a run window without a loaded run."""
        if window.period == "run":
            if run_key and run_key != ADHOC_RUN_KEY:
                return self._run_totals.get(run_key)
            return None
        if window.period == "all":
            return self._all_totals
        return self._calendar[window.period]

    def _notify_new_soft(self, run_key: str, breaches: Iterable[BudgetBreach]) -> None:
        notifier = self._notifier
        for breach in breaches:
            if breach.level != "soft":
                continue
            with self._lock:
                window = self._budgets.window(breach.window)
                period = window.period if window is not None else "all"
                scope_key = run_key if period == "run" else self._buckets.get(period, "all")
                dedupe = (scope_key, breach.window, breach.metric, breach.limit)
                if dedupe in self._notified:
                    continue
                self._notified.add(dedupe)
            logger.warning("%s", breach.message)
            if notifier is not None:
                try:
                    notifier(breach, run_key)
                except Exception:
                    logger.exception("LLM budget notifier failed")

    async def before_request(self) -> None:
        """Request gate: warn on soft limits; block or raise on hard limits."""
        scope = current_usage_scope()
        run_key = scope.run_key or ADHOC_RUN_KEY
        if run_key != ADHOC_RUN_KEY:
            self._ensure_run_loaded(run_key)
        while True:
            breaches = self.breaches(run_key)
            self._notify_new_soft(run_key, breaches)
            hard = next((breach for breach in breaches if breach.level == "hard"), None)
            if hard is None:
                return
            if scope.on_hard_limit is None:
                raise BudgetExceededError(hard)
            await scope.on_hard_limit(hard)

    # ---- reporting -----------------------------------------------------------

    def report(
        self, session: UsageSnapshot | None = None, run_key: str | None = None
    ) -> UsageReport:
        """Flush and summarize stored totals; unflushed usage is included if a write failed."""
        if run_key and run_key != ADHOC_RUN_KEY:
            self._ensure_run_loaded(run_key)
        with self._flush_lock:
            self._flush_locked()
            rows = self._store.load_llm_usage()
            with self._lock:
                rows.extend(self._rows(self._pending))
                budgets = self._budgets
        today = self._day_of(self._clock())
        run_rows = [row for row in rows if run_key and row["run_key"] == run_key]
        dates = sorted(str(row["usage_date"]) for row in rows)
        windows: dict[str, UsageTotals] = {}
        for window in budgets.windows:
            if window.period == "run":
                windows[window.name] = _sum_rows(run_rows)
            elif window.period == "all":
                windows[window.name] = _sum_rows(rows)
            else:
                bucket = _bucket(window.period, today)
                windows[window.name] = _sum_rows(
                    row for row in rows if _bucket(window.period, _row_day(row)) == bucket
                )
        return UsageReport(
            session=session,
            run_key=run_key,
            run=_sum_rows(run_rows),
            run_by_phase=_group(run_rows, lambda row: str(row["phase"])),
            project=_sum_rows(rows),
            project_by_phase=_group(rows, lambda row: str(row["phase"])),
            project_by_model=_group(
                rows, lambda row: f"{row['tier']} · {row['model']}"
            ),
            project_by_task=_group(rows, lambda row: str(row["task_name"])),
            project_runs=len({row["run_key"] for row in rows} - {ADHOC_RUN_KEY}),
            first_date=dates[0] if dates else None,
            last_date=dates[-1] if dates else None,
            day=today.isoformat(),
            windows=windows,
            budgets=budgets,
            breaches=tuple(self.breaches(run_key)),
        )
