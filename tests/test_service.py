"""``LLMService`` renders a named task and runs it on a ``Model``; usage, cost and ownership stay with the service."""

import asyncio
import json
import unittest

import httpx

from pyharness import Policy, Session, Tool
from pyharness.prompts import PromptCatalog
from pyharness.providers.client import LLMClient
from pyharness.providers.scripted import ScriptedCall, ScriptedModel, ScriptedReply
from pyharness.router import TieredLLMService
from pyharness.service import LLMService
from pyharness.usage import TokenPricing, TokenTracker

TASKS = {"echo": {"system": "You echo.", "template": "Say {word}.", "tier": "fast", "version": "1",
                  "model_settings": {"max_output_tokens": 50}}}


ROUTE = {"route": {"system": "You route.", "template": "ctx={ctx}\nuser={user_input}", "tier": "fast", "version": "7",
                   "model_settings": {"single_tool_call": True}},
         "chat": {"system": "You chat.", "template": "{user_input}", "tier": "slow", "version": "1"}}


def pick(name="pick", call_id="c1", arguments=None):
    return ScriptedReply(calls=[ScriptedCall(call_id, name, arguments or {})], usage={"input_tokens": 10, "output_tokens": 2})


def pick_tool(ran):
    return Tool(name="pick", description="d", parameters={"type": "object", "properties": {}, "required": []},
                handler=lambda: ran.append(True) or "picked")


def service(model, **kw):
    return LLMService(model, "m", TokenPricing(input=1.0, output=2.0), PromptCatalog(TASKS), **kw)


class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def test_task_runs_over_http_with_usage_and_cost(self):
        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}})

        client = LLMClient(api_key="k", model_name="m", deployment="", base_url="http://example.invalid",
                           transport=httpx.MockTransport(handler))
        tracker, seen = TokenTracker(), []
        svc = service(client, tracker=tracker, usage_listener=lambda usage, cost: seen.append(cost))
        try:
            self.assertEqual(await svc.execute_task("echo", {"word": "hello"}), "hello")
        finally:
            await svc.aclose()
        self.assertEqual(bodies[0]["messages"][0], {"role": "system", "content": "You echo."})
        self.assertEqual(bodies[0]["messages"][1]["content"], "Say hello.")
        self.assertEqual(bodies[0]["max_completion_tokens"], 50)
        self.assertAlmostEqual(seen[0], 1000 / 1e6 * 1.0 + 500 / 1e6 * 2.0)

    async def test_service_runs_on_a_scripted_model(self):
        model = ScriptedModel(["scripted"])
        self.assertEqual(await service(model).execute_task("echo", {"word": "x"}), "scripted")
        self.assertEqual(model.requests[0]["messages"][-1]["content"], "Say x.")

    async def test_unknown_task_is_refused_and_close_and_gates_are_optional_on_a_model(self):
        svc = service(ScriptedModel([]))
        with self.assertRaisesRegex(ValueError, "not found"):
            await svc.execute_task("missing", {})
        svc.set_request_gate(None)  # a model without a gate: nothing to forward to
        svc.set_pause_waiter(None)
        await svc.aclose()

    async def test_gates_reach_a_model_that_has_them(self):
        client = LLMClient(api_key="k", model_name="m", deployment="", base_url="http://example.invalid")
        svc = service(client)
        gate = object()
        svc.set_request_gate(gate)
        self.assertIs(client.request_gate, gate)
        await svc.aclose()

class TaskModelTests(unittest.IsolatedAsyncioTestCase):
    def svc(self, model, **kw):
        return LLMService(model, "m", TokenPricing(input=1.0, output=2.0), PromptCatalog({**TASKS, **ROUTE}), **kw)

    async def test_session_on_a_task_model_runs_the_catalog_task(self):
        model, ran, usage = ScriptedModel([pick(), pick(call_id="c2")]), [], []
        svc = self.svc(model, usage_listener=lambda u, cost: usage.append(u["input_tokens"]))
        state = {"ctx": "one"}
        session = Session(svc.task_model("route", variables=lambda: state), [pick_tool(ran)])
        first = await session.send("hello")
        self.assertEqual([c["name"] for c in first.tool_calls], ["pick"])
        self.assertEqual(ran, [True])
        request = model.requests[0]["messages"]
        self.assertEqual(request[0], {"role": "system", "content": "You route."})   # the task's system prompt
        self.assertEqual(request[-1]["content"], "ctx=one\nuser=hello")              # the template, rendered per request
        self.assertEqual(len(model.requests), 1)                                   # single_tool_call: one request
        state["ctx"] = "two"
        await session.send("again")
        second = model.requests[1]["messages"]
        self.assertIn({"role": "user", "content": "hello"}, second)                 # history keeps the raw message
        self.assertEqual(second[-1]["content"], "ctx=two\nuser=again")
        self.assertEqual(usage, [10, 10])                                          # usage reached the service's listener
        self.assertEqual(svc.tracker.snapshot().calls, 2)

    async def test_task_model_returns_totals_and_forwards_each_request_usage(self):
        seen = []
        model = ScriptedModel([ScriptedReply("ok", usage={"input_tokens": 30, "output_tokens": 4})])
        text, totals = await self.svc(model).task_model("chat").generate_chat(
            "ignored", "hi", None, request_usage_callback=lambda u: seen.append(u["input_tokens"]))
        self.assertEqual((text, totals["input_tokens"], totals["output_tokens"], totals["requests"]), ("ok", 30, 4, 1))
        self.assertEqual(seen, [30])
        self.assertEqual(model.requests[0]["messages"][0]["content"], "You chat.")  # the session's system prompt is not used

    async def test_tiered_task_model_routes_each_request_to_the_tasks_tier(self):
        fast, slow = ScriptedModel([pick()]), ScriptedModel(["slow answer"])
        tiered = TieredLLMService({"fast": self.svc(fast), "slow": self.svc(slow)}, PromptCatalog({**TASKS, **ROUTE}),
                                  ["fast", "slow"])
        ran = []
        await Session(tiered.task_model("route", variables=lambda: {"ctx": ""}), [pick_tool(ran)]).send("x")
        text, _ = await tiered.task_model("chat").generate_chat("", "y", None)
        self.assertEqual((len(fast.requests), len(slow.requests), text), (1, 1, "slow answer"))
        self.assertEqual(ran, [True])

    async def test_can_dispatch_stops_the_tool_loop_of_a_task(self):
        ran, asked = [], []
        task = {"loop": {"system": "s", "template": "{user_input}", "version": "1"}}
        svc = LLMService(ScriptedModel([pick(), "final"]), "m", TokenPricing(), PromptCatalog(task))
        text, _ = await svc.task_model("loop").generate_chat(
            "", "go", None, tools=[{"name": "pick", "description": "d", "parameters": {"type": "object", "properties": {}}}],
            tool_handler=lambda name, args: ran.append(name) or "x", can_dispatch=lambda: asked.append(1) or len(asked) == 1)
        self.assertEqual((ran, text), ([], "final"))

    async def test_an_unknown_task_and_a_model_error_reach_the_caller(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            await self.svc(ScriptedModel([])).task_model("missing").generate_chat("", "x", None)
        with self.assertRaisesRegex(RuntimeError, "down"):
            await self.svc(ScriptedModel([RuntimeError("down")])).task_model("chat").generate_chat("", "x", None)

    async def test_cancelling_a_turn_propagates_and_the_session_stays_usable(self):
        gate = asyncio.Event()

        async def hang(messages, tools):
            await gate.wait()

        model = ScriptedModel([hang, pick()])
        session = Session(self.svc(model).task_model("route", variables=lambda: {"ctx": ""}), [pick_tool([])])
        run = session.send("first")
        await asyncio.sleep(0.01)
        run._task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await run
        self.assertEqual(session.history, [{"role": "user", "content": "first"}])
        await session.send("second")


if __name__ == "__main__":
    unittest.main()
