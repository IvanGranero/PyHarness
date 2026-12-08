import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from pyharness import Policy, Session, Tool
from pyharness.providers.scripted import ScriptedCall, ScriptedReply
from pyharness.providers.scripted import ScriptedModel


def call(name="inspect", arguments=None, call_id="call-1"):
    return ScriptedReply(calls=[ScriptedCall(call_id, name, arguments or {})])


def tool(handler, *, effects=frozenset({"read"}), cacheable=False):
    return Tool(
        name="inspect",
        description="Inspect a value.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=handler,
        effects=effects,
        cacheable=cacheable,
    )


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_dispatch_and_result(self):
        session = Session(ScriptedModel([call(), "finished"]), [tool(lambda: {"value": 7})])
        result = await session.run("inspect")
        self.assertEqual(result.text, "finished")
        self.assertEqual(json.loads(result.tool_calls[0]["output"])["value"], 7)

    async def test_denial_never_calls_handler(self):
        called = []
        session = Session(
            ScriptedModel([call(), "denied"]),
            [tool(lambda: called.append(True), effects=frozenset({"write"}))],
            approve=lambda name, arguments: False,
        )
        result = await session.run("inspect")
        self.assertEqual(called, [])
        self.assertFalse(json.loads(result.tool_calls[0]["output"])["executed"])

    async def test_mutating_tool_requires_approval_callback(self):
        with self.assertRaisesRegex(ValueError, "approve callback"):
            Session(ScriptedModel([]), [tool(lambda: None, effects=frozenset({"write"}))])

    async def test_unregistered_tool_and_invalid_arguments_do_not_execute(self):
        called = []
        provider = ScriptedModel([
            call(name="unknown"),
            call(arguments={"unexpected": "value"}, call_id="call-2"),
            "finished",
        ])
        result = await Session(provider, [tool(lambda: called.append(True))]).run("inspect")
        self.assertEqual(called, [])
        self.assertIn("error", json.loads(result.tool_calls[0]["output"]))
        self.assertIn("error", json.loads(result.tool_calls[1]["output"]))

    async def test_output_is_bounded_and_marked(self):
        limits = Policy(tool_output_chars=100)
        provider = ScriptedModel([call(), "finished"])
        result = await Session(provider, [tool(lambda: "x" * 1000)], limits).run("inspect")
        output = result.tool_calls[0]["output"]
        self.assertLessEqual(len(output), limits.tool_output_chars)
        self.assertTrue(json.loads(output)["truncated"])

    async def test_tool_call_budget_requests_final_without_tools(self):
        called = []
        provider = ScriptedModel([call(), "finished"])
        result = await Session(
            provider,
            [tool(lambda: called.append(True))],
            Policy(max_tool_calls=1),
        ).run("inspect")
        self.assertEqual(len(called), 1)
        self.assertEqual(result.text, "finished")
        self.assertEqual(provider.requests[-1]["tools"], [])

    async def test_cancellation_releases_session(self):
        started = asyncio.Event()
        cleaned = asyncio.Event()

        async def waiting(messages, tools):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()

        provider = ScriptedModel([waiting, "recovered"])
        session = Session(provider, [])
        run = session.send("wait")
        await asyncio.wait_for(started.wait(), timeout=5)
        run.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await run
        await asyncio.sleep(0)
        self.assertTrue(cleaned.is_set())
        self.assertEqual((await session.send("again")).text, "recovered")

    async def test_session_caches_are_isolated(self):
        called = []
        both_started = asyncio.Event()

        def make_handler(value):
            async def handler():
                called.append(value)
                if len(called) == 2:
                    both_started.set()
                await both_started.wait()
                return {"value": value}
            return handler

        first = Session(ScriptedModel([call(), call(call_id="call-2"), "first"]),
                        [tool(make_handler("first"), cacheable=True)])
        second = Session(ScriptedModel([call(), call(call_id="call-2"), "second"]),
                         [tool(make_handler("second"), cacheable=True)])
        first_result, second_result = await asyncio.wait_for(
            asyncio.gather(first.run("inspect", label="shared"), second.run("inspect", label="shared")),
            timeout=5,
        )
        self.assertCountEqual(called, ["first", "second"])
        for result, expected in ((first_result, "first"), (second_result, "second")):
            self.assertEqual([json.loads(item["output"])["value"] for item in result.tool_calls],
                             [expected, expected])

    async def test_transcript_reload_continues_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.jsonl"
            first = Session(ScriptedModel(["first response"]), [], transcript=path)
            await first.send("first question")
            provider = ScriptedModel(["second response"])
            second = Session(provider, [], transcript=path)
            await second.send("second question")
            contents = [message.get("content") for message in provider.requests[0]["messages"]]
            self.assertIn("first question", contents)
            self.assertIn("first response", contents)
            self.assertIn("second question", contents)

    async def test_provider_error_is_not_a_success(self):
        session = Session(ScriptedModel([RuntimeError("provider failed")]), [])
        run = session.run("test")
        with self.assertRaisesRegex(RuntimeError, "provider failed"):
            await run
        events = [event async for event in run]
        self.assertEqual(events[-1].kind, "error")

    async def test_call_tool_runs_without_a_model_and_records_the_exchange_when_asked(self):
        model = ScriptedModel(["after"])
        session = Session(model, [tool(lambda: {"value": 7})])
        self.assertEqual(json.loads(await session.call_tool("inspect", {})), {"value": 7})
        self.assertEqual(session.history, [])                                  # no prompt: nothing recorded
        await session.call_tool("inspect", {}, prompt="inspect it")
        self.assertEqual([m["role"] for m in session.history], ["user", "assistant"])
        self.assertEqual(model.requests, [])                                   # no model request was made
        await session.send("next")
        self.assertEqual(model.requests[0]["messages"][0], {"role": "user", "content": "inspect it"})

    async def test_call_tool_uses_the_sessions_approval_caps_and_error_shape(self):
        called = []
        write = Tool(name="inspect", description="d", parameters={"type": "object", "properties": {}, "required": []},
                     handler=lambda: called.append(True) or "x" * 500, effects=frozenset({"write"}))
        denied = Session(ScriptedModel([]), [write], approve=lambda name, arguments: False)
        self.assertFalse(json.loads(await denied.call_tool("inspect", {}))["executed"])
        self.assertEqual(called, [])
        capped = Session(ScriptedModel([]), [write], Policy(tool_output_chars=100), approve=lambda name, arguments: True)
        output = await capped.call_tool("inspect", {})
        self.assertEqual(called, [True])
        self.assertLessEqual(len(output), 100)
        self.assertIn("truncated", output)
        self.assertIn("error", json.loads(await capped.call_tool("missing", {})))     # unknown tool: the model's error shape
        self.assertIn("error", json.loads(await capped.call_tool("inspect", {"extra": 1})))  # invalid arguments

    async def test_call_tool_and_add_exchange_wait_for_a_running_turn_and_reach_the_transcript(self):
        gate = asyncio.Event()

        async def hang(messages, tools):
            await gate.wait()
            return "done"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.jsonl"
            session = Session(ScriptedModel([hang]), [tool(lambda: 1)], transcript=path)
            run = session.send("busy")
            await asyncio.sleep(0.01)
            with self.assertRaisesRegex(RuntimeError, "still answering"):
                await session.call_tool("inspect", {})
            with self.assertRaisesRegex(RuntimeError, "still answering"):
                session.add_exchange("u", "a")
            gate.set()
            await run
            session.add_exchange("from the gui", "analysis")
            self.assertEqual(Session(ScriptedModel([]), [], transcript=path).history, session.history)


if __name__ == "__main__":
    unittest.main()
