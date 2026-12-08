"""``LLMService`` renders a named task and runs it on a ``Model``; usage, cost and ownership stay with the service."""

import json
import unittest

import httpx

from pyharness.prompts import PromptCatalog
from pyharness.providers.client import LLMClient
from pyharness.providers.scripted import ScriptedModel
from pyharness.service import LLMService
from pyharness.usage import TokenPricing, TokenTracker

TASKS = {"echo": {"system": "You echo.", "template": "Say {word}.", "tier": "fast", "version": "1",
                  "model_settings": {"max_output_tokens": 50}}}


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


if __name__ == "__main__":
    unittest.main()
