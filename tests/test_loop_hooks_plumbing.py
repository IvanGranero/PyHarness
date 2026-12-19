"""``hooks=`` reaches the tool loop through every entry point, and Session records what it did."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from pyharness import LoopHooks, Session, Tool
from pyharness.context import split_for_compaction
from pyharness.prompts import PromptCatalog
from pyharness.providers.client import LLMClient
from pyharness.testing import ScriptedCall, ScriptedModel, ScriptedReply
from pyharness.router import TieredLLMService
from pyharness.runtime import AgentRuntime
from pyharness.service import LLMService
from pyharness.usage import TokenPricing

TOOL = {"name": "run_tests", "description": "Run the tests.",
        "parameters": {"type": "object", "properties": {}, "required": []}}
PROMPTS = PromptCatalog({"fix": {"system": "s", "template": "{request}", "tier": "main", "model_settings": {}}})


class Wire:
    """A chat-completions endpoint that answers "bad", then "good"."""

    def __init__(self):
        self.bodies = []
        self.transport = httpx.MockTransport(self.handle)

    def handle(self, request):
        self.bodies.append(json.loads(request.content))
        text = "bad" if len(self.bodies) == 1 else "good"
        return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})


def service(wire):
    client = LLMClient(api_key="k", model_name="m", deployment="m", base_url="http://example.invalid",
                       transport=wire.transport)
    return LLMService(client, "m", pricing=TokenPricing(), prompts=PROMPTS)


class Registry:
    def definitions(self):
        return [TOOL]

    def call(self, name, arguments):
        return "{}"


async def through_client(wire, hooks):
    client = LLMClient(api_key="k", model_name="m", deployment="m", base_url="http://example.invalid",
                       transport=wire.transport)
    try:
        text, _ = await client.generate_chat("s", "u", tools=[TOOL], tool_handler=Registry().call, hooks=hooks)
        return text
    finally:
        await client.aclose()


async def through_service(wire, hooks):
    target = service(wire)
    try:
        return await target.execute_task("fix", {"request": "u"}, tools=[TOOL], tool_handler=Registry().call,
                                         hooks=hooks)
    finally:
        await target.aclose()


async def through_router(wire, hooks):
    router = TieredLLMService({"main": service(wire)}, PROMPTS, ["main"])
    try:
        return await router.execute_task("fix", {"request": "u"}, tools=[TOOL], tool_handler=Registry().call,
                                         hooks=hooks)
    finally:
        await router.aclose()


async def through_runtime(wire, hooks):
    router = TieredLLMService({"main": service(wire)}, PROMPTS, ["main"])
    try:
        return await AgentRuntime(router, Registry()).execute("fix", {"request": "u"}, "ctx", hooks=hooks)
    finally:
        await router.aclose()


class EntryPoints(unittest.TestCase):
    def test_every_entry_point_reaches_the_validator(self):
        for entry in (through_client, through_service, through_router, through_runtime):
            with self.subTest(entry.__name__):
                wire, seen = Wire(), []

                def validate(text, actions):
                    seen.append(text)
                    return None if text == "good" else "fix it"

                self.assertEqual(asyncio.run(entry(wire, LoopHooks(validate_answer=validate))), "good")
                self.assertEqual(seen, ["bad", "good"])
                self.assertIn({"role": "assistant", "content": "bad"}, wire.bodies[1]["messages"])
                self.assertIn({"role": "user", "content": "fix it"}, wire.bodies[1]["messages"])


def tool():
    return Tool(name=TOOL["name"], description=TOOL["description"], parameters=TOOL["parameters"],
                handler=lambda: {"passed": True})


def only_good(text, actions):
    return None if text == "good" else "fix it"


class SessionHooks(unittest.IsolatedAsyncioTestCase):
    async def test_the_correction_is_in_the_events_history_and_transcript(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.jsonl"
            session = Session(ScriptedModel(["bad", "good"]), [tool()], transcript=path,
                              hooks=LoopHooks(validate_answer=only_good))
            async with session.send("go") as run:
                events = [event async for event in run]
            self.assertEqual(events[-1].data["result"].text, "good")
            rejected = [event.data for event in events if event.kind == "answer_rejected"]
            self.assertEqual(rejected, [{"repair": 1, "limit": 2, "message": "fix it"}])
            contents = [message["content"] for message in session.history]
            self.assertEqual(contents, ["go", "bad", "fix it", "good"])
            reloaded = Session(ScriptedModel([]), [tool()], transcript=path)
            self.assertEqual(reloaded.history, session.history)
            # compaction does not count the correction as a user turn
            self.assertEqual(split_for_compaction(session.history + [{"role": "user", "content": "next"}], 1), 4)
            self.assertEqual(split_for_compaction(session.history, 1), 0)

    async def test_cancel_during_validation_leaves_no_correction(self):
        started = asyncio.Event()

        async def hang(text, actions):
            started.set()
            await asyncio.Event().wait()

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "t.jsonl"
            session = Session(ScriptedModel(["bad"]), [tool()], transcript=path,
                              hooks=LoopHooks(validate_answer=hang))
            run = session.send("go")
            await started.wait()
            run.cancel()
            kinds = [event.kind async for event in run]
            self.assertEqual(kinds[-1], "cancelled")
            self.assertEqual(session.history, [{"role": "user", "content": "go"}])
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)

    async def test_two_sessions_do_not_share_hooks_or_state(self):
        seen = {"a": [], "b": []}

        def validator(name):
            def validate(text, actions):
                seen[name].append(text)
                return None if text.endswith("good") else f"fix {name}"
            return validate

        sessions = {name: Session(ScriptedModel([f"{name} bad", f"{name} good"]), [tool()],
                                  hooks=LoopHooks(validate_answer=validator(name))) for name in seen}
        await asyncio.gather(*(session.send("go") for session in sessions.values()))
        for name, session in sessions.items():
            self.assertEqual(seen[name], [f"{name} bad", f"{name} good"])
            self.assertEqual([m["content"] for m in session.history],
                             ["go", f"{name} bad", f"fix {name}", f"{name} good"])


class ArgumentAndRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_string_arguments_reach_the_handler_as_text(self):
        seen = []
        sent = ["{'a': 1}", "None", "[1, 2]", '{"b": 2}']
        calls = [ScriptedCall(str(n), "echo", {"value": value}) for n, value in enumerate(sent)]
        schema = {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}
        session = Session(ScriptedModel([ScriptedReply(calls=calls), "done"]),
                          [Tool("echo", "Echo.", schema, lambda value: seen.append(value) or "ok")])
        await session.run("go")
        self.assertEqual(sorted(seen), sorted(sent))

    async def recovered(self, first_reason):
        replies = [("Half an ", first_reason), ("answer.", "stop")]

        def handle(request):
            text, reason = replies.pop(0)
            return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": reason}]})

        client = LLMClient(api_key="k", model_name="m", deployment="", base_url="http://example.invalid",
                           transport=httpx.MockTransport(handle))
        try:
            return await Session(client, []).run("go")
        finally:
            await client.aclose()

    async def test_an_answer_completed_after_truncation_is_marked_for_the_host(self):
        result = await self.recovered("length")
        self.assertEqual((result.text, result.answer_recovered), ("Half an answer.", "output_continued"))
        result = await self.recovered("stop")
        self.assertEqual((result.text, result.answer_recovered), ("Half an ", ""))


if __name__ == "__main__":
    unittest.main()
