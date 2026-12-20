"""Work a tool does inside a turn: its own deadline, spending that counts toward the turn, events from handlers."""

import asyncio
import json
import time
import unittest

from pyharness import Policy, Session, TokenPricing, Tool, charge, emit, outcomes
from pyharness.testing import ScriptedCall, ScriptedModel, ScriptedReply

SCHEMA = {"type": "object", "properties": {}, "required": []}
PRICING = TokenPricing(input=1_000_000.0, output=1_000_000.0)  # one token costs $1


def call(n, name="look"):
    return ScriptedReply(calls=[ScriptedCall(f"c{n}", name, {})])


def spend(tokens):
    return ScriptedReply(usage={"input_tokens": tokens, "output_tokens": 0}, calls=[ScriptedCall("s", "look", {})])


class Deadline(unittest.IsolatedAsyncioTestCase):
    def test_detached_replaces_the_enclosing_deadline_and_default_narrows_it(self):
        with outcomes.deadline_scope(0.05):
            with outcomes.deadline_scope(60):
                self.assertFalse(outcomes.deadline_passed())  # still bounded by 0.05, not yet passed
                time.sleep(0.06)
                self.assertTrue(outcomes.deadline_passed())
            with outcomes.deadline_scope(60, detached=True):
                self.assertFalse(outcomes.deadline_passed())
            self.assertTrue(outcomes.deadline_passed())  # restored on exit

    def test_a_tool_deadline_must_be_positive(self):
        with self.assertRaises(ValueError):
            Tool("t", "T.", SCHEMA, lambda: "", deadline_s=0)

    async def inner_rounds(self, tool_deadline):
        inner_model = ScriptedModel([call(1), call(2), "inner done"])
        inner = Session(inner_model, [Tool("look", "L.", SCHEMA, lambda: "ok")], Policy(max_tool_calls=5))

        async def investigate():
            await asyncio.sleep(0.15)  # past the outer turn's deadline
            return (await inner.run("dig")).text

        outer_model = ScriptedModel([call(1, "investigate"), "outer done"])
        outer = Session(outer_model, [Tool("investigate", "I.", SCHEMA, investigate, deadline_s=tool_deadline)],
                        Policy(deadline_s=0.05))
        result = await outer.run("go")
        return result, inner_model, outer_model

    async def test_a_tool_with_its_own_deadline_outlives_the_turns(self):
        result, inner_model, outer_model = await self.inner_rounds(30)
        self.assertEqual(result.tool_calls[0]["output"], "inner done")
        self.assertEqual(len(inner_model.requests), 3)
        self.assertEqual(result.text, "outer done")
        self.assertEqual(outer_model.requests[1]["tools"], [])  # the turn still ended by its own deadline

    async def test_without_one_the_work_inside_ends_with_the_turn(self):
        result, inner_model, _ = await self.inner_rounds(None)
        self.assertEqual(len(inner_model.requests), 1)  # the deadline had passed: only the final request, without tools
        self.assertEqual(inner_model.requests[0]["tools"], [])


class Spending(unittest.IsolatedAsyncioTestCase):
    async def outer(self, tool, steps, **policy):
        model = ScriptedModel(steps)
        session = Session(model, [Tool("work", "W.", SCHEMA, tool)], Policy(max_tool_calls=5, **policy), pricing=PRICING)
        return await session.run("go"), model

    async def test_a_nested_session_counts_toward_the_turns_usd_limit(self):
        async def work():
            inner = Session(ScriptedModel([ScriptedReply(text="x", usage={"input_tokens": 5, "output_tokens": 0})]), [],
                            pricing=PRICING)
            return (await inner.run("q")).text

        result, model = await self.outer(work, [call(1, "work"), call(2, "work"), "final"], max_usd=3)
        self.assertEqual([a["executed"] for a in result.tool_calls], [True])  # $5 spent: the next call is not run
        self.assertEqual(model.requests[1]["tools"], [])

    async def test_charge_from_sync_and_async_handlers(self):
        for handler in (lambda: charge(usd=4) or "ok", None):
            async def acharge():
                charge(tokens=100)
                return "ok"
            usd = {"max_usd": 3} if handler else {"max_total_tokens": 50}
            result, _ = await self.outer(handler or acharge, [call(1, "work"), call(2, "work"), "final"], **usd)
            self.assertEqual([a["executed"] for a in result.tool_calls], [True])

    def test_charge_outside_a_run_does_nothing_and_rejects_negatives(self):
        charge(usd=1, tokens=1)
        with self.assertRaises(ValueError):
            charge(usd=-1)


class Events(unittest.IsolatedAsyncioTestCase):
    async def test_handlers_emit_in_order_from_async_and_sync_code(self):
        async def a():
            emit("progress", step="async")
            return "ok"

        def s():
            emit("progress", step="sync")
            return "ok"

        session = Session(ScriptedModel([ScriptedReply(calls=[ScriptedCall("1", "a", {}), ScriptedCall("2", "s", {})]), "done"]),
                          [Tool("a", "A.", SCHEMA, a), Tool("s", "S.", SCHEMA, s)], Policy(max_tool_calls=5))
        async with session.run("go") as run:
            kinds = [(e.kind, e.data.get("step") or e.data.get("name")) async for e in run]
        progress = [k for k in kinds if k[0] == "progress"]
        self.assertEqual(sorted(progress), [("progress", "async"), ("progress", "sync")])  # they run together
        self.assertLess(kinds.index(("progress", "sync")), kinds.index(("tool_end", "s")))


if __name__ == "__main__":
    unittest.main()
