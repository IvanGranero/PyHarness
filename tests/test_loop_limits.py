"""The loop's own limits: resends of a reply, the task deadline, and tool text that reaches the model unchanged."""

import asyncio
import json
import time
import unittest

import httpx

from pyharness import Policy, Session, Tool
from pyharness.testing import ScriptedCall, ScriptedReply, outcomes
from pyharness.errors import DeadlineExceeded
from pyharness.tool_registry import BUDGET_USED_OUTPUT, NOT_RUN_OUTPUT, ToolRegistry
from pyharness.providers.client import LLMClient
from pyharness.testing import ScriptedModel
from pyharness.tool_loop import (
    DEADLINE_NOTICE, MAX_RETRY_REPLIES, Reply, RetryRepliesExceeded, ToolCall, run_single_call, run_tool_loop,
)


def call(call_id="call-1", name="inspect"):
    return ScriptedReply(calls=[ScriptedCall(call_id, name, {})])


def tool(handler):
    return Tool("inspect", "Inspect a value.", {"type": "object", "properties": {}, "required": []}, handler)


class FakeAdapter:
    """The smallest ``ToolLoopAdapter``: each ``send`` takes the next reply from the script."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = 0
        self.rounds = []
        self.finalized = None

    async def send(self, kwargs, remaining, ready):
        self.sent += 1
        return self.replies.pop(0) if self.replies else Reply("")

    def interpret(self, response):
        return response

    def reject_reply(self):
        return None

    def append_round(self, reply, outputs):
        self.rounds.append(list(outputs))

    async def finalize(self, notice):
        self.finalized = notice
        return "final", None


async def run_loop(adapter, invoke, **extra):
    return await run_tool_loop(
        adapter, invoke=invoke, request_kwargs={}, round_kwargs=lambda effort: {},
        round_effort_rejected=lambda *_: False, max_tool_calls=5, adaptive_budget=None, tool_actions=[], **extra,
    )


class RetryReplyTests(unittest.IsolatedAsyncioTestCase):
    async def test_loop_stops_an_adapter_that_keeps_asking_to_resend(self):
        adapter = FakeAdapter([Reply("", retry=True)] * 50)
        with self.assertRaises(RetryRepliesExceeded) as raised:
            await run_loop(adapter, invoke=lambda name, arguments: None)
        self.assertEqual(adapter.sent, MAX_RETRY_REPLIES + 1)
        self.assertEqual(outcomes.classify_failure(str(raised.exception)), "retry_replies")

    async def test_single_call_stops_an_adapter_that_keeps_asking_to_resend(self):
        adapter = FakeAdapter([Reply("", retry=True)] * 50)
        with self.assertRaises(RetryRepliesExceeded):
            await run_single_call(adapter, invoke=lambda name, arguments: None, request_kwargs={}, tool_actions=[])
        self.assertEqual(adapter.sent, MAX_RETRY_REPLIES + 1)

    async def test_resends_within_the_ceiling_still_answer(self):
        adapter = FakeAdapter([Reply("", retry=True)] * MAX_RETRY_REPLIES + [Reply("done")])
        text, _, _ = await run_loop(adapter, invoke=lambda name, arguments: None)
        self.assertEqual(text, "done")


class DeadlineTests(unittest.IsolatedAsyncioTestCase):
    def test_limits_reject_a_non_positive_deadline(self):
        with self.assertRaises(ValueError):
            Policy(deadline_s=0)

    def test_a_nested_deadline_never_extends_the_outer_one(self):
        with outcomes.deadline_scope(0.001):
            time.sleep(0.01)
            with outcomes.deadline_scope(100):
                self.assertTrue(outcomes.deadline_passed())
        self.assertFalse(outcomes.deadline_passed())

    async def test_session_asks_for_the_final_answer_once_the_deadline_passed(self):
        async def slow():
            await asyncio.sleep(0.1)
            return {"value": 1}

        provider = ScriptedModel([call("call-1"), "final from results"])  # the 2nd request is the final one
        session = Session(provider, [tool(slow)], Policy(deadline_s=0.05))
        result = await session.run("go")
        self.assertEqual(result.text, "final from results")
        self.assertEqual(len(result.tool_calls), 1)  # the second call was never made
        self.assertEqual(provider.requests[1]["tools"], [])  # the second request is the tool-free final one
        self.assertEqual(provider.requests[1]["messages"][-1]["content"], DEADLINE_NOTICE)

    async def test_session_does_not_run_a_tool_after_the_deadline(self):
        ran = []

        async def slow_reply(messages, tools):
            await asyncio.sleep(0.1)
            return call()

        provider = ScriptedModel([slow_reply, "final"])
        session = Session(provider, [tool(lambda: ran.append(True))], Policy(deadline_s=0.05))
        result = await session.run("go")
        self.assertEqual(ran, [])
        self.assertEqual(result.text, "final")
        self.assertFalse(result.tool_calls[0]["executed"])

    async def test_parallel_batch_is_skipped_but_answered_after_the_deadline(self):
        ran = []

        async def invoke(name, arguments):
            ran.append(name)
            return "{}"

        adapter = FakeAdapter([Reply("", [ToolCall("1", "a", {}), ToolCall("2", "b", {})])])
        with outcomes.deadline_scope(0.001):
            time.sleep(0.01)
            # Passed before the first request: nothing is sent, nothing runs.
            text, _, actions = await run_loop(adapter, invoke)
        self.assertEqual((text, ran, adapter.sent, adapter.finalized), ("final", [], 0, DEADLINE_NOTICE))

        adapter = FakeAdapter([Reply("", [ToolCall("1", "a", {}), ToolCall("2", "b", {})])])

        async def invoke_then_expire(name, arguments):
            ran.append(name)
            return "{}"

        async def send_then_expire(kwargs, remaining, ready):
            reply = adapter.replies.pop(0)
            time.sleep(0.01)  # the deadline passes while the model is answering
            return reply

        adapter.send = send_then_expire
        with outcomes.deadline_scope(0.005):
            text, _, actions = await run_loop(adapter, invoke_then_expire)
        self.assertEqual(ran, [])  # neither call ran
        self.assertEqual([action["executed"] for action in actions], [False, False])
        self.assertEqual(len(adapter.rounds[0]), 2)  # but each call still has an answer in the conversation

    async def test_retry_of_a_failed_request_is_refused_after_the_deadline(self):
        bodies = []

        def handle(request):
            bodies.append(json.loads(request.content))
            time.sleep(0.01)
            return httpx.Response(503, json={"error": {"message": "overloaded"}})

        client = LLMClient(api_key="k", model_name="m", deployment="m", base_url="http://example.invalid",
                           transport=httpx.MockTransport(handle))
        try:
            started = time.monotonic()
            with self.assertRaises(DeadlineExceeded) as raised:
                await client.generate_chat("s", "u", {"deadline_s": 0.001})
            self.assertLess(time.monotonic() - started, 5)  # not the 20 s overload backoff
        finally:
            await client.aclose()
        self.assertEqual(len(bodies), 1)
        self.assertNotIn("deadline_s", bodies[0])  # a harness setting, not a model parameter
        self.assertEqual(outcomes.classify_failure(str(raised.exception)), "deadline")
        self.assertFalse(outcomes.deadline_passed())  # the scope ended with the call


class CutOffRoundTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_cancelled_parallel_round_keeps_finished_calls_and_marks_running_ones(self):
        waiting = asyncio.Event()

        async def invoke(name, arguments):
            if name == "slow":
                waiting.set()
                await asyncio.Event().wait()
            return "done"

        actions = []
        adapter = FakeAdapter([Reply("", [ToolCall("1", "fast", {}), ToolCall("2", "slow", {})])])
        task = asyncio.create_task(run_tool_loop(
            adapter, invoke=invoke, request_kwargs={}, round_kwargs=lambda effort: {},
            round_effort_rejected=lambda *_: False, max_tool_calls=5, adaptive_budget=None, tool_actions=actions))
        await waiting.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual([(a["id"], a.get("interrupted", False)) for a in actions], [("1", False), ("2", True)])
        self.assertEqual(actions[0]["output"], "done")


class ToolTextTests(unittest.IsolatedAsyncioTestCase):
    async def run_tool(self, returned, limits=Policy()):
        provider = ScriptedModel([call(), "done"])
        result = await Session(provider, [tool(lambda: returned)], limits).run("go")
        return result.tool_calls[0]["output"]

    async def test_python_literal_text_is_delivered_as_written(self):
        self.assertEqual(await self.run_tool("{'a': 1, 'b': None}"), "{'a': 1, 'b': None}")

    async def test_plain_text_and_json_text(self):
        self.assertEqual(await self.run_tool("line one\nline two"), "line one\nline two")
        self.assertEqual(json.loads(await self.run_tool('{"a": [1, 2]}')), {"a": [1, 2]})

    async def test_structured_results_are_still_serialized(self):
        self.assertEqual(json.loads(await self.run_tool({"a": (1, 2)})), {"a": [1, 2]})

    async def test_text_nested_too_deeply_for_json_is_bounded_not_an_error(self):
        output = json.loads(await self.run_tool("[" * 200000 + "]" * 200000, Policy(tool_output_chars=2000)))
        self.assertTrue(output["truncated"])
        self.assertNotIn("error", output)


class ConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    """The calls of one reply run together in a Session, except those that may change something."""

    SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": []}

    async def test_read_only_calls_overlap_and_keep_their_order_and_ids(self):
        started, release = [], asyncio.Event()

        async def look(n):
            started.append(n)
            if len(started) == 3:
                release.set()
            await asyncio.wait_for(release.wait(), timeout=5)  # returns only if all three are running
            return f"result {n}"

        batch = ScriptedReply(calls=[ScriptedCall(f"c{n}", "look", {"n": n}) for n in (1, 2, 3)])
        result = await Session(ScriptedModel([batch, "done"]), [Tool("look", "Look.", self.SCHEMA, look)]).run("go")
        self.assertEqual([(a["id"], a["output"]) for a in result.tool_calls],
                         [("c1", "result 1"), ("c2", "result 2"), ("c3", "result 3")])

    async def test_a_write_runs_alone_between_the_reads(self):
        log = []

        async def look(n):
            log.append(("start", n))
            await asyncio.sleep(0.02)
            log.append(("end", n))
            return "ok"

        tools = [Tool("look", "Look.", self.SCHEMA, look),
                 Tool("change", "Change.", self.SCHEMA, look, effects=frozenset({"write"}))]
        batch = ScriptedReply(calls=[ScriptedCall(str(n), name, {"n": n}) for n, name in
                                     enumerate(("look", "look", "change", "look"))])
        await Session(ScriptedModel([batch, "done"]), tools, approve=lambda name, arguments: True).run("go")
        self.assertEqual([kind for kind, _ in log[:4]], ["start", "start", "end", "end"])
        self.assertEqual(log[4:], [("start", 2), ("end", 2), ("start", 3), ("end", 3)])

    async def test_concurrent_output_stays_within_the_conversation_budget(self):
        def look(n):
            return "x" * 300

        batch = ScriptedReply(calls=[ScriptedCall(str(n), "look", {"n": n}) for n in range(6)])
        policy = Policy(tool_output_chars=400, conversation_tool_chars=700)
        with self.assertNoLogs(level="ERROR"):  # the error output of a failed call used to hit the same budget and raise
            result = await Session(ScriptedModel([batch, "done"]), [Tool("look", "Look.", self.SCHEMA, look)],
                                   policy).run("go")
        outputs = [action["output"] for action in result.tool_calls]
        delivered = sum(len(output) for output in outputs if output not in (BUDGET_USED_OUTPUT, NOT_RUN_OUTPUT))
        self.assertLessEqual(delivered, 700)
        # Calls that find the budget used up are answered, not failed: the model is told to go on with what it has.
        self.assertTrue(any(output == NOT_RUN_OUTPUT for output in outputs))
        self.assertFalse(any(output.startswith("{") and "error" in json.loads(output) for output in outputs))
        self.assertEqual(result.text, "done")

    def test_a_call_that_finishes_after_the_budget_was_used_gets_a_marker(self):
        import threading
        gate = threading.Barrier(2)

        def look(n=0):
            gate.wait(timeout=5)  # both calls start while the budget has room
            return "x" * 100

        registry = ToolRegistry([{"name": "look", "description": "Look.", "parameters": self.SCHEMA}], {"look": look},
                                output_limits={"tool_output_chars": 100, "conversation_tool_chars": 105})
        results = []

        def run():
            with outcomes.track_context("conversation"):  # the budget is counted per conversation
                results.append(registry.call("look", {}))

        threads = [threading.Thread(target=run) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(results), 2)
        self.assertIn(BUDGET_USED_OUTPUT, results)
        marker = json.loads(BUDGET_USED_OUTPUT)
        self.assertTrue(marker["truncated"] and "hint" in marker)
        with outcomes.track_context("conversation"):
            self.assertEqual(registry.call("look", {}), NOT_RUN_OUTPUT)  # not started: no room for any result

    def test_a_cut_result_says_how_to_narrow_the_request(self):
        registry = ToolRegistry([{"name": "look", "description": "Look.", "parameters": self.SCHEMA}],
                                {"look": lambda: "y" * 5000},
                                output_limits={"tool_output_chars": 1000, "conversation_tool_chars": 5000})
        output = json.loads(registry.call("look", {}))
        self.assertTrue(output["truncated"])
        self.assertIn("narrow", output["hint"])


if __name__ == "__main__":
    unittest.main()
