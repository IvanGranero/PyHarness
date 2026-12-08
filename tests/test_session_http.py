"""A Session over the real ``LLMClient`` (mock transport): one core serves conversations and task calls."""

import asyncio
import json
import threading
import unittest

import httpx

from pyharness import Policy, Session, Tool
from pyharness.providers.client import LLMClient


def chat(content=None, calls=(), usage=None):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                                 for i, (n, a) in enumerate(calls)]
    return {"choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}


class Server:
    def __init__(self, *replies):
        self.replies, self.bodies = list(replies), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json=self.replies.pop(0))


def client(server):
    return LLMClient(api_key="k", model_name="m", deployment="", base_url="http://example.invalid",
                     transport=httpx.MockTransport(server))


def tool(handler, name="inspect"):
    return Tool(name=name, description="Inspect.", parameters={"type": "object", "properties": {}, "required": []},
                handler=handler)


class SessionOverHttp(unittest.IsolatedAsyncioTestCase):
    async def test_tool_round_trip_and_history_continue_over_the_wire(self):
        server = Server(chat(calls=[("inspect", {})]), chat("first answer"), chat("second answer"))
        llm = client(server)
        try:
            session = Session(llm, [tool(lambda: {"value": 7})], system="You inspect.")
            first = await session.send("look")
            second = await session.send("again")
        finally:
            await llm.aclose()
        self.assertEqual((first.text, second.text), ("first answer", "second answer"))
        self.assertEqual(json.loads(first.tool_calls[0]["output"])["value"], 7)
        roles = [m["role"] for m in server.bodies[2]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "user", "user"])  # last: the budget notice
        self.assertEqual(server.bodies[2]["messages"][0]["content"], "You inspect.")
        contents = [m.get("content") for m in server.bodies[2]["messages"]]
        self.assertIn("again", contents)
        self.assertIn("first answer", contents)

    async def test_usage_is_reported_as_an_event(self):
        server = Server(chat("done", usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}))
        llm = client(server)
        try:
            async with Session(llm, []).run("hi") as run:
                kinds = [event.kind async for event in run]
        finally:
            await llm.aclose()
        self.assertIn("usage", kinds)
        self.assertEqual(kinds[-1], "done")

    async def test_hard_output_budget_stops_dispatch_over_http(self):
        called = []
        server = Server(chat(calls=[("inspect", {})]), chat("final"))
        llm = client(server)
        try:
            session = Session(llm, [tool(lambda: called.append(1) or "x" * 500)],
                              Policy(max_tool_calls=5, tool_output_chars=100, conversation_tool_chars=100))
            result = await session.run("go")
        finally:
            await llm.aclose()
        self.assertEqual(result.text, "final")
        self.assertEqual(len(called), 1)
        self.assertEqual(server.bodies[-1].get("tool_choice"), "none")  # the budget is spent: the answer is asked for

    async def test_sync_handler_does_not_block_the_event_loop(self):
        ticks = []
        release = threading.Event()

        def slow():
            release.wait(5)
            return "ok"

        async def ticker():
            while not release.is_set():
                ticks.append(1)
                await asyncio.sleep(0.01)
                if len(ticks) >= 3:
                    release.set()

        server = Server(chat(calls=[("inspect", {})]), chat("done"))
        llm = client(server)
        try:
            result, _ = await asyncio.gather(Session(llm, [tool(slow)]).run("go"), ticker())
        finally:
            await llm.aclose()
        self.assertEqual(result.text, "done")
        self.assertGreaterEqual(len(ticks), 3)

    async def test_deadline_reaches_the_http_loop(self):
        server = Server(chat(calls=[("inspect", {})]), chat("late answer"))
        llm = client(server)
        try:
            result = await Session(llm, [tool(lambda: (__import__("time").sleep(0.2), "ok")[1])],
                                   Policy(deadline_s=0.05)).run("go")
        finally:
            await llm.aclose()
        self.assertEqual(result.text, "late answer")
        self.assertEqual(server.bodies[-1].get("tool_choice"), "none")


if __name__ == "__main__":
    unittest.main()
