import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from pyharness import LoopHooks, Policy, Session, Tool
from pyharness.testing import ScriptedCall, ScriptedReply
from pyharness.testing import ScriptedModel


ONE_AT_A_TIME = LoopHooks(runs_concurrently=lambda name: False)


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


def named(*names):
    return [Tool(name=name, description=name, parameters={"type": "object", "properties": {}, "required": []},
                 handler=lambda: "ok") for name in names]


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

    async def test_unavailable_tools_are_not_offered_and_the_order_is_kept(self):
        hidden = {"b": "b needs a running job.", "d": "d needs a table."}
        asked = []

        def unavailable():
            asked.append(True)
            return hidden

        model = ScriptedModel([call(name="a"), "done", "again"])
        session = Session(model, named("a", "b", "c", "d"), unavailable=unavailable)
        await session.send("one")
        self.assertEqual(model.requests[0]["tools"], ["a", "c"])
        self.assertEqual(model.requests[1]["tools"], ["a", "c"])      # one answer holds for the whole turn
        self.assertEqual(len(asked), 1)
        hidden.clear()
        await session.send("two")
        self.assertEqual(model.requests[2]["tools"], ["a", "b", "c", "d"])
        self.assertEqual(len(asked), 2)

    async def test_a_call_to_an_unavailable_tool_is_refused_with_the_reason(self):
        called, asked_to_approve = [], []
        write = Tool(name="inspect", description="d", parameters={"type": "object", "properties": {}, "required": []},
                     handler=lambda: called.append(True), effects=frozenset({"write"}))
        session = Session(ScriptedModel([call(), "done"]), [write, *named("other")],
                          unavailable=lambda: {"inspect": "No job is running."},
                          approve=lambda name, arguments: asked_to_approve.append(name) or True)
        events = []
        async with session.send("go") as run:
            async for event in run:
                events.append(event)
            result = await run
        self.assertEqual(json.loads(result.tool_calls[0]["output"]), {"error": "No job is running.", "executed": False})
        refused = [e.data for e in events if e.kind == "tool_unavailable"]
        self.assertEqual(refused, [{"name": "inspect", "reason": "No job is running."}])
        self.assertIn("tool_end", [e.kind for e in events])
        direct = json.loads(await session.call_tool("inspect", {}, prompt="inspect it"))
        self.assertEqual(direct, {"error": "No job is running.", "executed": False})
        self.assertIn("No job is running.", session.history[-1]["content"])
        self.assertEqual((called, asked_to_approve), ([], []))

    async def test_availability_names_must_be_registered_and_failures_are_not_guessed(self):
        model = ScriptedModel([])
        session = Session(model, named("a"), unavailable=lambda: {"typo": "x"})
        with self.assertRaisesRegex(ValueError, "typo"):
            await session.send("go")
        with self.assertRaisesRegex(ValueError, "typo"):
            await session.call_tool("a", {})
        self.assertEqual(model.requests, [])                          # nothing was offered on a guess
        with self.assertRaisesRegex(ValueError, "typo"):
            await session.send("the session is usable again")
        default = Session(ScriptedModel([]), named("a"), unavailable=lambda: {"a": ""})
        self.assertIn("'a' is not available now.", await default.call_tool("a", {}))

    async def test_availability_is_per_session(self):
        first_model, second_model = ScriptedModel(["x"]), ScriptedModel(["y"])
        tools = named("a", "b")
        first = Session(first_model, tools, unavailable=lambda: {"a": "no"})
        second = Session(second_model, tools)
        await first.send("go")
        await second.send("go")
        self.assertEqual((first_model.requests[0]["tools"], second_model.requests[0]["tools"]), (["b"], ["a", "b"]))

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


class CrashTests(unittest.IsolatedAsyncioTestCase):
    """What a transcript holds if the process stops mid-turn. The crash is a copy of the file taken at that moment."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "session.jsonl"
        self.crashed = Path(directory.name) / "crashed.jsonl"

    async def run_turn(self):
        """Two calls in one reply; the file is copied while the second is running."""
        ran = []

        def look():
            ran.append(1)
            if len(ran) == 2:
                self.crashed.write_bytes(self.path.read_bytes())
            return f"result {len(ran)}"

        batch = ScriptedReply(calls=[ScriptedCall("c1", "inspect", {}), ScriptedCall("c2", "inspect", {})])
        session = Session(ScriptedModel([batch, "done"]), [tool(look)], transcript=self.path, hooks=ONE_AT_A_TIME)
        await session.send("go")
        return session, ran

    async def test_a_call_in_flight_is_restored_as_interrupted_and_not_run_again(self):
        _, ran = await self.run_turn()
        restored = Session(ScriptedModel(["next"]), [tool(lambda: ran.append(1))], transcript=self.crashed)
        self.assertEqual([call["id"] for call in restored.interrupted_calls], ["c2"])
        self.assertEqual([message["role"] for message in restored.history], ["user", "assistant", "tool", "tool"])
        self.assertEqual(restored.history[2]["content"], "result 1")
        self.assertEqual(json.loads(restored.history[3]["content"])["executed"], "unknown")
        await restored.send("and now?")
        self.assertEqual(len(ran), 2)
        again = Session(ScriptedModel([]), [], transcript=self.crashed)  # the turn is closed: nothing is added twice
        self.assertEqual((again.history, again.interrupted_calls), (restored.history, []))

    async def test_a_half_written_end_of_turn_is_replaced_by_the_restored_turn(self):
        await self.run_turn()
        half = json.dumps({"type": "message", "message": {"role": "user", "content": "go"}})
        with self.crashed.open("a", encoding="utf-8") as stream:
            stream.write(half + "\n")
        history = Session(ScriptedModel([]), [], transcript=self.crashed).history
        self.assertEqual([message["role"] for message in history], ["user", "assistant", "tool", "tool"])
        self.assertEqual(Session(ScriptedModel([]), [], transcript=self.crashed).history, history)

    async def test_a_completed_turn_loads_once_and_without_interruptions(self):
        session, _ = await self.run_turn()
        loaded = Session(ScriptedModel([]), [], transcript=self.path)
        self.assertEqual((loaded.history, loaded.interrupted_calls), (session.history, []))

    async def test_a_cancelled_round_keeps_what_ran_and_marks_what_was_running(self):
        running = asyncio.Event()
        ran = []

        async def look():
            ran.append(1)
            if len(ran) == 2:
                running.set()
                await asyncio.Event().wait()
            return f"result {len(ran)}"

        batch = ScriptedReply(calls=[ScriptedCall(f"c{n}", "inspect", {}) for n in (1, 2, 3)])
        session = Session(ScriptedModel([batch, "next"]), [tool(look)], transcript=self.path, hooks=ONE_AT_A_TIME)
        run = session.send("go")
        await running.wait()
        run.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await run
        self.assertEqual([call["id"] for call in session.interrupted_calls], ["c2"])
        self.assertEqual([m["role"] for m in session.history], ["user", "assistant", "tool", "tool"])  # not c3
        self.assertEqual(session.history[2]["content"], "result 1")
        self.assertEqual(json.loads(session.history[3]["content"])["status"], "interrupted")
        self.assertEqual(Session(ScriptedModel([]), [], transcript=self.path).history, session.history)
        await session.send("again")
        self.assertEqual(session.interrupted_calls, [])

    async def test_a_cancelled_concurrent_round_keeps_the_finished_calls(self):
        finished, both = [], asyncio.Event()

        async def look(n):  # the calls start in no fixed order: the argument says which one stays running
            if n == 2:
                await asyncio.Event().wait()
            return f"result {n}"

        def listen(event):  # "results" means the call is recorded
            if event["type"] == "results":
                finished.append(event)
                if len(finished) == 2:
                    both.set()

        schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        batch = ScriptedReply(calls=[ScriptedCall(f"c{n}", "look", {"n": n}) for n in (1, 2, 3)])
        session = Session(ScriptedModel([batch]), [Tool("look", "Look.", schema, look)], transcript=self.path,
                          hooks=LoopHooks(round_listener=listen))
        run = session.send("go")
        await asyncio.wait_for(both.wait(), timeout=5)
        run.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await run
        self.assertEqual([call["id"] for call in session.interrupted_calls], ["c2"])
        contents = [m["content"] for m in session.history if m["role"] == "tool"]
        self.assertEqual([contents[0], contents[2]], ["result 1", "result 3"])
        self.assertEqual(Session(ScriptedModel([]), [], transcript=self.path).history, session.history)

    async def test_a_call_whose_record_could_not_be_written_is_not_reported_as_run(self):
        ran = []

        def refuse(event):
            raise OSError("disk full")

        session = Session(ScriptedModel([call()]), [tool(lambda: ran.append(1))],
                          hooks=LoopHooks(round_listener=refuse))
        with self.assertRaises(OSError):
            await session.send("go")
        self.assertEqual((ran, session.interrupted_calls, [m["role"] for m in session.history]), ([], [], ["user"]))

    async def test_older_transcripts_and_turns_without_tool_calls_keep_the_old_records(self):
        await Session(ScriptedModel(["a"]), [], transcript=self.path).send("go")
        kinds = [json.loads(line)["type"] for line in self.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(kinds, ["message", "message"])
        self.assertEqual(len(Session(ScriptedModel([]), [], transcript=self.path).history), 2)

    async def test_a_host_round_listener_still_hears_the_calls(self):
        events = []
        session = Session(ScriptedModel([call(), "done"]), [tool(lambda: "x")], transcript=self.path,
                          hooks=LoopHooks(round_listener=events.append))
        await session.send("go")
        self.assertEqual([event["type"] for event in events], ["calls", "results"])


if __name__ == "__main__":
    unittest.main()
