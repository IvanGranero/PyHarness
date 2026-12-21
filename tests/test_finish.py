"""``AgentRun.finish``: the host ends the tool use and gets the final answer from what was found, and a ``finish_notice``
function is told why the loop ended."""

import asyncio
import json
import time
import unittest

from pyharness import LoopHooks, Policy, Session, Tool
from pyharness.testing import ScriptedCall, ScriptedModel, ScriptedReply
from pyharness.tool_loop import (
    FINISH_NOTICE, STAGNATION_NOTICE, TOOL_LIMIT_NOTICE, Reply, Steering, ToolCall, run_tool_loop,
)
from pyharness.usage import TokenPricing

SCHEMA = {"type": "object", "properties": {}, "required": []}


def call(*numbers):
    return ScriptedReply(calls=[ScriptedCall(f"c{n}", "look", {}) for n in numbers])


def last_user(model, index):
    return model.requests[index]["messages"][-1]["content"]


class Finish(unittest.IsolatedAsyncioTestCase):
    async def start(self, steps, *, policy=Policy(max_tool_calls=10), hooks=None, pricing=None, on_look=None,
                    effects=frozenset({"read"})):
        """A session whose ``look`` tool runs ``on_look(run)`` while the turn is running."""
        seen, holder = [], {}

        def look():
            seen.append(1)
            if on_look:
                on_look(holder["run"])
            return json.dumps({"ok": True})

        model = ScriptedModel(steps)
        session = Session(model, [Tool("look", "Look.", SCHEMA, look, effects=effects)], policy, hooks=hooks,
                          pricing=pricing, approve=lambda name, arguments: True)
        holder["run"] = session.run("go")
        return holder["run"], model, seen

    async def test_finish_during_a_tool_asks_for_the_answer_without_tools(self):
        run, model, seen = await self.start([call(1), call(2), "should not be asked"],
                                            on_look=lambda run: run.finish())
        # The second reply is a tool call the loop never asks for: after the first round it makes the final request.
        model.steps[1] = "Found so far: one look."
        result = await run
        self.assertEqual(result.text, "Found so far: one look.")
        self.assertEqual(len(seen), 1)
        self.assertEqual(model.requests[1]["tools"], [])
        self.assertEqual(last_user(model, 1), FINISH_NOTICE)

    async def test_the_notice_given_to_finish_is_sent_as_written(self):
        run, model, _ = await self.start([call(1), "report"], on_look=lambda run: run.finish("Write the report: {x}"))
        self.assertEqual((await run).text, "report")
        self.assertEqual(last_user(model, 1), "Write the report: {x}")

    async def test_calls_after_the_first_of_a_batch_are_skipped(self):
        # Calls that run alone (here: writes). Read-only calls of one reply are all running already.
        run, model, seen = await self.start([call(1, 2, 3), "report"], on_look=lambda run: run.finish(),
                                            effects=frozenset({"write"}))
        result = await run
        self.assertEqual((result.text, len(seen)), ("report", 1))
        self.assertEqual([a["executed"] for a in result.tool_calls], [True, False, False])

    async def test_finish_before_any_request_answers_without_tools(self):
        run, model, seen = await self.start(["nothing was looked at"])
        run.finish()
        self.assertEqual((await run).text, "nothing was looked at")
        self.assertEqual((seen, model.requests[0]["tools"]), ([], []))

    async def test_finish_after_the_turn_ended_is_refused(self):
        run, _, _ = await self.start(["done"])
        await run
        self.assertFalse(run.finish())

    async def test_first_request_counts_and_the_event_is_reported(self):
        run, model, _ = await self.start([call(1), "report"],
                                         on_look=lambda run: (run.finish("first"), run.finish("second")))
        kinds = [event.kind async for event in run]
        self.assertEqual(last_user(model, 1), "first")
        self.assertEqual(kinds.count("finish_requested"), 1)
        self.assertEqual(kinds[-1], "done")

    async def test_cancel_still_cancels(self):
        run, _, _ = await self.start([call(1), "unused"], on_look=lambda run: run.cancel())
        with self.assertRaises(asyncio.CancelledError):
            await run

    async def test_cancel_from_another_thread_wakes_the_loop(self):
        import threading
        started, release = threading.Event(), threading.Event()

        def look():
            started.set()
            release.wait(5)
            return json.dumps({"ok": True})

        model = ScriptedModel([call(1), "unused"])
        session = Session(model, [Tool("look", "Look.", SCHEMA, look, effects=frozenset({"read"}))],
                          Policy(max_tool_calls=10), approve=lambda name, arguments: True)
        run = session.run("go")
        await asyncio.to_thread(started.wait, 5)
        thread = threading.Thread(target=run.cancel)
        thread.start()
        thread.join()
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(run, 5)

    async def test_a_run_without_steering_cannot_be_finished(self):
        from pyharness.events import AgentRun

        async def nothing():
            return 1

        run = AgentRun(nothing)
        with self.assertRaises(RuntimeError):
            run.finish()
        await run


class Reasons(unittest.IsolatedAsyncioTestCase):
    """A ``finish_notice`` function is called with why the loop ended."""

    async def ended_by(self, steps, policy, *, on_look=None, pricing=None):
        reasons = []
        hooks = LoopHooks(finish_notice=lambda reason: reasons.append(reason) or f"reason={reason}")
        holder = {}

        def look():
            if on_look:
                on_look(holder["run"])
            return "x" * 300

        model = ScriptedModel(steps)
        session = Session(model, [Tool("look", "Look.", SCHEMA, look)], policy, hooks=hooks, pricing=pricing)
        holder["run"] = session.run("go")
        await holder["run"]
        return reasons, model

    async def test_tool_calls(self):
        reasons, model = await self.ended_by([call(1), "report"], Policy(max_tool_calls=1))
        self.assertEqual((reasons, last_user(model, 1)), (["tool_calls"], "reason=tool_calls"))

    async def test_finish(self):
        reasons, _ = await self.ended_by([call(1), "report"], Policy(max_tool_calls=5), on_look=lambda r: r.finish())
        self.assertEqual(reasons, ["finish"])

    async def test_output_budget(self):
        reasons, _ = await self.ended_by([call(1), call(2), "report"],
                                         Policy(max_tool_calls=5, tool_output_chars=100, conversation_tool_chars=120))
        self.assertEqual(reasons, ["output"])

    async def test_money_budget(self):
        usage = {"input_tokens": 1_000_000, "output_tokens": 0}
        steps = [ScriptedReply(calls=[ScriptedCall("c1", "look", {})], usage=usage), "report"]
        reasons, _ = await self.ended_by(steps, Policy(max_tool_calls=5, max_usd=0.5), pricing=TokenPricing(input=1.0))
        self.assertEqual(reasons, ["budget"])

    async def test_context_window(self):
        usage = {"input_tokens": 900, "output_tokens": 0}
        steps = [ScriptedReply(calls=[ScriptedCall("c1", "look", {})], usage=usage), "report"]
        reasons, _ = await self.ended_by(steps, Policy(max_tool_calls=5, context_window=1000))
        self.assertEqual(reasons, ["context"])

    async def test_a_string_notice_is_unchanged(self):
        model = ScriptedModel([call(1), "report"])
        session = Session(model, [Tool("look", "Look.", SCHEMA, lambda: "x")], Policy(max_tool_calls=1),
                          hooks=LoopHooks(finish_notice="Report now."))
        await session.run("go")
        self.assertEqual(last_user(model, 1), "Report now.")

    async def test_a_notice_function_that_fails_falls_back_to_the_built_in_one(self):
        def broken(reason):
            raise RuntimeError("no")

        for bad in (broken, lambda reason: 5):
            model = ScriptedModel([call(1), "report"])
            session = Session(model, [Tool("look", "Look.", SCHEMA, lambda: "x")], Policy(max_tool_calls=1),
                              hooks=LoopHooks(finish_notice=bad))
            with self.assertLogs("pyharness.tool_loop", level="ERROR"):
                self.assertEqual((await session.run("go")).text, "report")
            self.assertIn("budget of 1 tool rounds", last_user(model, 1))

    async def test_the_loop_alone_passes_finish_to_the_function(self):
        steering = Steering()
        steering.request_finish()
        seen = []

        class Adapter:
            def append_user(self, message):
                pass

            append_feedback = append_user

            async def finalize(self, notice):
                seen.append(notice)
                return "final", None

        await run_tool_loop(
            Adapter(), invoke=lambda n, a: None, request_kwargs={}, round_kwargs=lambda e: {},
            round_effort_rejected=lambda *_: False, max_tool_calls=3, adaptive_budget=None, tool_actions=[],
            hooks=LoopHooks(steering=steering, finish_notice=lambda reason: reason))
        self.assertEqual(seen, ["finish"])


class EndedBy(unittest.IsolatedAsyncioTestCase):
    """The host learns why tool use ended and which calls did not run; the model is told the latter too."""

    async def turn(self, steps, policy, *, on_look=None, pricing=None):
        holder = {}

        def look():
            if on_look:
                on_look(holder["run"])
            return "x" * 300

        model = ScriptedModel(steps)
        holder["run"] = Session(model, [Tool("look", "Look.", SCHEMA, look)], policy, pricing=pricing).run("go")
        return await holder["run"], model

    async def test_an_answer_of_its_own_is_not_an_ended_turn(self):
        result, _ = await self.turn([call(1), "done"], Policy(max_tool_calls=5))
        self.assertEqual((result.ended_by, result.not_run, result.answer_recovered), ("answer", [], ""))

    async def test_skipped_calls_are_named_to_the_model_and_the_host(self):
        holder = {}

        def look():
            holder["run"].finish()
            return "x"

        model = ScriptedModel([call(1, 2, 3), "report"])
        tool = Tool("look", "Look.", SCHEMA, look, effects=frozenset({"write"}))
        holder["run"] = Session(model, [tool], approve=lambda name, arguments: True).run("go")
        result = await holder["run"]
        self.assertEqual(result.ended_by, "finish")
        self.assertEqual([(item["id"], item["reason"]) for item in result.not_run],
                         [("c2", "finish"), ("c3", "finish")])
        answers = [m for m in model.requests[1]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in answers], ["c1", "c2", "c3"])
        self.assertEqual(json.loads(answers[2]["content"]),
                         {"status": "not_run", "executed": False, "reason": "finish"})

    async def test_each_reason_reaches_the_host(self):
        big = {"input_tokens": 1_000_000, "output_tokens": 0}
        look = [ScriptedReply(calls=[ScriptedCall("c1", "look", {})], usage=big), "report"]
        cases = (
            ("finish", [call(1, 2), "report"], Policy(max_tool_calls=5), {"on_look": lambda run: run.finish()}),
            ("output", [call(1), call(2, 3), "report"],
             Policy(max_tool_calls=5, tool_output_chars=100, conversation_tool_chars=120), {}),
            ("budget", look, Policy(max_tool_calls=5, max_usd=0.5), {"pricing": TokenPricing(input=1.0)}),
            ("context", look, Policy(max_tool_calls=5, context_window=1000), {}),
        )
        for reason, steps, policy, options in cases:
            result, _ = await self.turn(steps, policy, **options)
            self.assertEqual(result.ended_by, reason)
            self.assertEqual({item["reason"] for item in result.not_run} - {reason}, set(), reason)

    async def test_a_deadline(self):
        result, _ = await self.turn([call(1), "report"], Policy(max_tool_calls=5, deadline_s=0.05),
                                    on_look=lambda run: time.sleep(0.1))
        self.assertEqual(result.ended_by, "deadline")

    async def test_stagnation_is_not_reported_as_an_exhausted_budget(self):
        for adaptive, expected, ended_by in (({"hard_max_calls": 10}, STAGNATION_NOTICE, "stagnation"),
                                             (None, TOOL_LIMIT_NOTICE.format(limit=2), "tool_calls")):
            replies = [Reply("", [ToolCall(str(n), "look", {})]) for n in range(2)]
            sent, reasons = [], []

            class Adapter:
                def append_user(self, message):
                    pass

                append_feedback = append_user

                async def send(self, kwargs, remaining, ready):
                    return replies.pop(0)

                def interpret(self, response):
                    return response

                def append_round(self, reply, outputs):
                    pass

                async def finalize(self, notice):
                    sent.append(notice)
                    return "final", None

            async def same(name, arguments):
                return "same"

            steering = Steering()
            await run_tool_loop(
                Adapter(), invoke=same, request_kwargs={}, round_kwargs=lambda effort: {},
                round_effort_rejected=lambda *_: False, max_tool_calls=2 if adaptive is None else 5,
                adaptive_budget=adaptive, tool_actions=[], hooks=LoopHooks(steering=steering))
            self.assertEqual((sent, steering.ended_by), ([expected], ended_by))
            # A host's notice function hears "tool_calls" either way, as before.
            replies.extend(Reply("", [ToolCall(str(n), "look", {})]) for n in range(2))
            await run_tool_loop(
                Adapter(), invoke=same, request_kwargs={}, round_kwargs=lambda effort: {},
                round_effort_rejected=lambda *_: False, max_tool_calls=2 if adaptive is None else 5,
                adaptive_budget=adaptive, tool_actions=[],
                hooks=LoopHooks(finish_notice=lambda reason: reasons.append(reason) or reason))
            self.assertEqual(reasons, ["tool_calls"])


if __name__ == "__main__":
    unittest.main()
