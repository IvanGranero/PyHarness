import unittest
from datetime import datetime, timedelta, timezone

from pyharness.budgets import (
    BudgetExceededError, BudgetWindow, LLMBudgets, UsageLedger, UsageScope, usage_scope,
)
import httpx

from pyharness import LLMClient, TokenPricing
from pyharness.prompts import PromptCatalog
from pyharness.service import LLMService
from pyharness.usage import TokenTracker, UsageRecord

DAY1 = datetime(2026, 3, 2, 12, 0, tzinfo=timezone.utc)  # a Monday


class MemoryStore:
    def __init__(self):
        self.rows = []

    def add_llm_usage(self, rows):
        self.rows.extend(dict(row) for row in rows)

    def load_llm_usage(self, *, run_key=None, from_date=None):
        return [dict(row) for row in self.rows if run_key is None or row["run_key"] == run_key]


def record(tokens=100, cost=0.01, at=DAY1):
    return UsageRecord(task_name="t", phase="p", tier="fast", model="m", input_tokens=tokens, output_tokens=0,
                       cached_tokens=0, reasoning_tokens=0, cost=cost, at=at)


class Clock:
    def __init__(self):
        self.now = DAY1

    def __call__(self):
        return self.now


class WindowTests(unittest.TestCase):
    def test_limits_are_validated(self):
        with self.assertRaisesRegex(ValueError, "soft usd limit must not exceed"):
            BudgetWindow(name="d", period="day", soft_usd=2, hard_usd=1)
        with self.assertRaises(ValueError):
            BudgetWindow(name="d", period="day", hard_usd=0)
        with self.assertRaises(ValueError):
            BudgetWindow(name="d", period="fortnight")
        with self.assertRaisesRegex(ValueError, "must be unique"):
            LLMBudgets(windows=(BudgetWindow(name="d", period="day"), BudgetWindow(name="d", period="week")))

    def test_configured_means_at_least_one_limit(self):
        self.assertFalse(LLMBudgets().configured)
        self.assertFalse(LLMBudgets(windows=(BudgetWindow(name="d", period="day"),)).configured)
        self.assertTrue(LLMBudgets(windows=(BudgetWindow(name="d", period="day", hard_usd=1),)).configured)


class LedgerTests(unittest.IsolatedAsyncioTestCase):
    def ledger(self, *windows, store=None, notifier=None, clock=None):
        ledger = UsageLedger(store or MemoryStore(), LLMBudgets(windows=windows), notifier,
                             flush_interval=3600, clock=clock or Clock())
        self.addCleanup(ledger.close)
        return ledger

    async def test_hard_limit_raises_before_the_next_request(self):
        ledger = self.ledger(BudgetWindow(name="day", period="day", label="today", hard_usd=0.05))
        ledger.record(record(cost=0.04))
        await ledger.before_request()
        ledger.record(record(cost=0.02))
        with self.assertRaises(BudgetExceededError) as raised:
            await ledger.before_request()
        self.assertEqual(raised.exception.breach.window, "day")
        self.assertIn("today", str(raised.exception))
        self.assertNotIn("Settings", str(raised.exception))

    async def test_soft_limit_warns_once_per_window(self):
        seen = []
        ledger = self.ledger(BudgetWindow(name="day", period="day", soft_tokens=150),
                             notifier=lambda breach, run_key: seen.append((breach.level, run_key)))
        ledger.record(record(tokens=200))
        with self.assertLogs("pyharness.budgets", "WARNING"):
            await ledger.before_request()
        await ledger.before_request()
        self.assertEqual(seen, [("soft", "adhoc")])

    async def test_a_day_window_resets_when_the_day_changes(self):
        clock = Clock()
        ledger = self.ledger(BudgetWindow(name="day", period="day", hard_usd=0.05), clock=clock)
        ledger.record(record(cost=0.06))
        self.assertEqual([b.level for b in ledger.breaches()], ["hard"])
        clock.now = DAY1 + timedelta(days=1)
        self.assertEqual(ledger.breaches(), [])

    async def test_a_week_window_spans_days_and_an_all_window_never_resets(self):
        clock = Clock()
        ledger = self.ledger(BudgetWindow(name="week", period="week", hard_usd=0.05),
                             BudgetWindow(name="all", period="all", hard_usd=0.05), clock=clock)
        ledger.record(record(cost=0.03))
        clock.now = DAY1 + timedelta(days=2)
        ledger.record(record(cost=0.03, at=clock.now))
        self.assertEqual(sorted(b.window for b in ledger.breaches()), ["all", "week"])
        clock.now = DAY1 + timedelta(days=7)  # the next ISO week
        self.assertEqual([b.window for b in ledger.breaches()], ["all"])

    async def test_a_run_window_counts_only_that_run(self):
        ledger = self.ledger(BudgetWindow(name="run", period="run", hard_tokens=150))
        with usage_scope(UsageScope(run_key="a")):
            ledger.record(record(tokens=200))
            self.assertEqual(len(ledger.breaches("a")), 1)
        with usage_scope(UsageScope(run_key="b")):
            await ledger.before_request()  # run b has used nothing
            self.assertEqual(ledger.breaches("b"), [])

    async def test_a_hard_limit_handler_can_wait_and_the_request_then_goes_on(self):
        ledger = self.ledger(BudgetWindow(name="day", period="day", hard_usd=0.05))
        ledger.record(record(cost=0.06))
        handled = []

        async def pause(breach):
            handled.append(breach.window)
            ledger.set_budgets(LLMBudgets())  # the host raised the limit

        with usage_scope(UsageScope(run_key="r", on_hard_limit=pause)):
            await ledger.before_request()
        self.assertEqual(handled, ["day"])

    async def test_usage_is_persisted_and_reloaded(self):
        store = MemoryStore()
        first = self.ledger(store=store)
        with usage_scope(UsageScope(run_key="r1")):
            first.record(record(tokens=70, cost=0.02))
        first.close()
        self.assertEqual(sum(row["calls"] for row in store.rows), 1)
        second = self.ledger(BudgetWindow(name="all", period="all", hard_usd=0.015), store=store)
        self.assertEqual([b.window for b in second.breaches()], ["all"])
        report = second.report(run_key="r1")
        self.assertEqual(report.run.total_tokens, 70)
        self.assertEqual(report.project_runs, 1)


class LedgerThroughServiceTests(unittest.IsolatedAsyncioTestCase):
    """The wiring the README shows: tracker sink + request gate on an LLMService."""

    async def test_a_hard_budget_stops_the_second_request_and_totals_are_stored(self):
        def server(request):
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"},
                                                          "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 10, "completion_tokens": 0}})

        store = MemoryStore()
        client = LLMClient(api_key="k", model_name="m", deployment="", base_url="http://example.invalid",
                           transport=httpx.MockTransport(server))
        windows = (BudgetWindow(name="day", period="day", label="today", hard_usd=0.5),)
        ledger = UsageLedger(store, LLMBudgets(windows=windows), flush_interval=3600)
        self.addCleanup(ledger.close)
        tracker = TokenTracker()
        tracker.set_sink(ledger.record)
        prompts = PromptCatalog({"ask": {"system": "Be brief.", "template": "{question}"}})
        service = LLMService(client, "m", TokenPricing(input=100_000, output=0, cached=0), prompts, tracker=tracker)
        service.set_request_gate(ledger.before_request)
        try:
            self.assertEqual(await service.execute_task("ask", {"question": "hi"}), "ok")   # $1 spent
            with self.assertRaises(BudgetExceededError) as raised:
                await service.execute_task("ask", {"question": "again"})
        finally:
            await service.aclose()
        self.assertIn("today", str(raised.exception))
        ledger.close()
        self.assertEqual(sum(row["calls"] for row in store.rows), 1)


if __name__ == "__main__":
    unittest.main()
