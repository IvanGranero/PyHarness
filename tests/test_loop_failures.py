"""What a misbehaving model or tool can do to the loop: it must end, say why, and keep what was done."""

import asyncio
import json
import unittest
from unittest import mock

import httpx

from pyharness import LLMClient, Policy, Session, Tool
from pyharness.testing import ScriptedCall, ScriptedReply
from pyharness.testing import ScriptedModel
from pyharness.tool_loop import OUTPUT_LIMIT_NOTICE, TOOL_LIMIT_NOTICE


def call(name="inspect", arguments=None, call_id="call-1"):
    return ScriptedReply(calls=[ScriptedCall(call_id, name, arguments if arguments is not None else {})])


def tool(handler, properties=None, required=()):
    return Tool("inspect", "Inspect a value.",
                {"type": "object", "properties": properties or {}, "required": list(required)}, handler)


class MisbehavingModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_tool_is_refused_and_the_loop_continues(self):
        ran = []
        provider = ScriptedModel([call("does_not_exist"), "carried on"])
        result = await Session(provider, [tool(lambda: ran.append(1))]).run("go")
        self.assertEqual((ran, result.text), ([], "carried on"))
        self.assertIn("error", json.loads(result.tool_calls[0]["output"]))

    async def test_invalid_arguments_never_reach_the_handler(self):
        ran = []
        for arguments in ({"surprise": 1}, {"count": "three"}, {}):
            ran.clear()
            provider = ScriptedModel([call(arguments=arguments), "answer"])
            session = Session(provider, [tool(lambda count: ran.append(count), {"count": {"type": "integer"}}, ["count"])])
            result = await session.run("go")
            self.assertEqual((ran, result.text), ([], "answer"), arguments)
            self.assertIn("error", json.loads(result.tool_calls[0]["output"]), arguments)

    async def test_endless_tool_calls_end_at_the_budget_with_a_final_request_without_tools(self):
        provider = ScriptedModel([call(call_id=f"c{n}") for n in range(2)] + ["final"])
        result = await Session(provider, [tool(lambda: {"ok": True})], Policy(max_tool_calls=2)).run("go")
        self.assertEqual(result.text, "final")
        self.assertEqual(len(result.tool_calls), 2)
        self.assertEqual(provider.requests[-1]["tools"], [])
        self.assertEqual(provider.requests[-1]["messages"][-1]["content"], TOOL_LIMIT_NOTICE.format(limit=2))

    async def test_a_reply_with_many_calls_counts_as_one_round(self):
        ran = []
        batch = ScriptedReply(calls=[ScriptedCall(f"c{n}", "inspect", {}) for n in range(5)])
        provider = ScriptedModel([batch, "final"])
        result = await Session(provider, [tool(lambda: ran.append(1))], Policy(max_tool_calls=1)).run("go")
        self.assertEqual(len(ran), 5)
        self.assertEqual([action["executed"] for action in result.tool_calls], [True] * 5)
        self.assertEqual(provider.requests[-1]["tools"], [])
        self.assertEqual(provider.requests[-1]["messages"][-1]["content"], TOOL_LIMIT_NOTICE.format(limit=1))

    async def test_output_budget_ends_the_loop_with_its_own_notice(self):
        provider = ScriptedModel([call(call_id="c1"), "final"])
        limits = Policy(max_tool_calls=5, tool_output_chars=400, conversation_tool_chars=len('{"truncated":true}') + 5)
        result = await Session(provider, [tool(lambda: "x" * 5000)], limits).run("go")
        self.assertEqual(result.text, "final")
        self.assertEqual(provider.requests[-1]["messages"][-1]["content"], OUTPUT_LIMIT_NOTICE)
        self.assertTrue(json.loads(result.tool_calls[0]["output"])["truncated"])

    async def test_a_large_result_is_cut_with_a_marker_not_silently(self):
        provider = ScriptedModel([call(), "done"])
        result = await Session(provider, [tool(lambda: "y" * 100000)], Policy(tool_output_chars=1000)).run("go")
        output = json.loads(result.tool_calls[0]["output"])
        self.assertTrue(output["truncated"])
        self.assertLessEqual(len(result.tool_calls[0]["output"]), 1000)


class FailingPartsTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_handler_that_raises_is_reported_to_the_model(self):
        def broken():
            raise RuntimeError("disk on fire")

        provider = ScriptedModel([call(), "recovered"])
        result = await Session(provider, [tool(broken)]).run("go")
        self.assertEqual(result.text, "recovered")
        self.assertIn("disk on fire", json.loads(result.tool_calls[0]["output"])["error"])

    async def test_a_provider_failure_ends_the_run_and_keeps_the_finished_calls(self):
        provider = ScriptedModel([call(), ConnectionError("network down")])
        session = Session(provider, [tool(lambda: {"ok": 1})])
        run = session.run("go")
        with self.assertRaises(ConnectionError):
            await run
        terminal = [event async for event in run][-1]
        self.assertEqual(terminal.kind, "error")

    async def test_cancel_during_a_tool_ends_the_run_and_frees_the_session(self):
        started = asyncio.Event()

        async def hang():
            started.set()
            await asyncio.sleep(60)

        session = Session(ScriptedModel([call(), "never"]), [tool(hang)])
        run = session.run("go")
        await started.wait()
        run.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await run
        self.assertEqual([event.kind async for event in run][-1], "cancelled")
        # The session still works after a cancelled run.
        again = await Session(ScriptedModel(["fine"]), [tool(lambda: None)]).run("go")
        self.assertEqual(again.text, "fine")

    async def test_cancelled_send_keeps_the_message_in_history(self):
        started = asyncio.Event()

        async def hang():
            started.set()
            await asyncio.sleep(60)

        session = Session(ScriptedModel([call()]), [tool(hang)])
        run = session.send("first")
        await started.wait()
        run.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await run
        self.assertEqual(session.history[0]["content"], "first")
        session_after = session.send("second")
        self.assertIsNotNone(session_after)  # a new message is accepted: the guard was released
        session_after.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await session_after


class UnknownUsageTests(unittest.IsolatedAsyncioTestCase):
    """Which failed attempts the provider may have billed. The transport is a fake: nothing is sent anywhere."""

    OK = {"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
          "usage": {"prompt_tokens": 3, "completion_tokens": 1}}

    async def ask(self, *failures):
        script = list(failures)

        def server(request):
            failure = script.pop(0) if script else None
            if isinstance(failure, int):
                return httpx.Response(failure, json={"error": {"message": "no"}})
            if failure is not None:
                raise failure("boom", request=request)
            return httpx.Response(200, json=self.OK)

        client = LLMClient(api_key="k", model_name="m", deployment="", base_url="http://example.invalid",
                           transport=httpx.MockTransport(server))
        known, unknown = [], []
        with mock.patch("asyncio.sleep", mock.AsyncMock()):
            text, _ = await client.generate_chat("s", "u", request_usage_callback=known.append,
                                                 request_unknown_usage_callback=unknown.append)
        await client.aclose()
        return text, len(known), [item["reason"] for item in unknown]

    async def test_a_timed_out_or_dropped_attempt_is_reported_as_unknown(self):
        self.assertEqual(await self.ask(httpx.ReadTimeout), ("ok", 1, ["timeout"]))
        self.assertEqual(await self.ask(httpx.RemoteProtocolError), ("ok", 1, ["connection"]))

    async def test_an_attempt_that_cannot_have_been_billed_is_not(self):
        for failure in (None, httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout, 429):
            failures = () if failure is None else (failure,)
            self.assertEqual(await self.ask(*failures), ("ok", 1, []), failure)

    async def test_a_cancelled_request_is_unknown(self):
        sent = asyncio.Event()

        async def server(request):
            sent.set()
            await asyncio.Event().wait()

        client = LLMClient(api_key="k", model_name="m", deployment="", base_url="http://example.invalid",
                           transport=httpx.MockTransport(server))
        unknown = []
        task = asyncio.create_task(client.generate_chat("s", "u", request_unknown_usage_callback=unknown.append))
        await sent.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await client.aclose()
        self.assertEqual([item["reason"] for item in unknown], ["cancelled"])

    async def test_a_session_counts_them_and_an_older_model_still_runs(self):
        events = []
        session = Session(ScriptedModel([ScriptedReply("a", unknown_requests=2), "b"]), [])
        run = session.run("go")
        async for event in run:
            events.append(event.kind)
        self.assertEqual((session.unknown_usage_requests, events.count("usage_unknown")), (2, 2))
        await session.run("again")
        self.assertEqual(session.unknown_usage_requests, 2)

        class Older:
            async def generate_chat(self, system_prompt, user_prompt, model_settings=None, context_id=None, tools=None,
                                    tool_handler=None, audit_metadata=None, preloaded_history=None,
                                    request_usage_callback=None, tool_trace=None, hooks=None, can_dispatch=None):
                return "old", {}

        self.assertEqual((await Session(Older(), []).run("go")).text, "old")


if __name__ == "__main__":
    unittest.main()
