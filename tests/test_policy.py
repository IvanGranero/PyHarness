import json
import unittest

from pyharness import Policy, Session, Tool
from pyharness.providers.scripted import ScriptedCall, ScriptedModel, ScriptedReply
from pyharness.usage import TokenPricing


def tool(name="inspect", effects=frozenset({"read"}), handler=lambda: "ok"):
    return Tool(name=name, description="d", parameters={"type": "object", "properties": {}, "required": []},
                handler=handler, effects=effects)


def call(n=1):
    return ScriptedReply(calls=[ScriptedCall(f"c{n}", "inspect", {})], usage={"input_tokens": 600, "output_tokens": 400})


class PolicyTests(unittest.IsolatedAsyncioTestCase):
    def test_policy_validates_itself(self):
        for bad in ({"max_total_tokens": 0}, {"max_usd": -1.0}, {"deadline_s": 0}, {"max_tool_calls": -1},
                    {"tool_output_chars": 3}, {"deny": frozenset({"fly"})}, {"ask_for": frozenset({"fly"})}):
            with self.assertRaises(ValueError, msg=str(bad)):
                Policy(**bad)
        with self.assertRaises(ValueError):
            tool(effects=frozenset({"teleport"}))

    async def test_token_budget_ends_tool_use_and_asks_for_the_answer(self):
        called = []
        model = ScriptedModel([call(1), call(2), "answer from the evidence"])
        result = await Session(model, [tool(handler=lambda: called.append(1) or "ok")],
                               Policy(max_tool_calls=9, max_total_tokens=1500)).run("go")
        self.assertEqual(result.text, "answer from the evidence")
        self.assertEqual(len(called), 1)  # the second request crossed the budget: its call is not run, the next request asks for the answer
        self.assertEqual(model.requests[-1]["tools"], [])

    async def test_usd_budget_uses_the_pricing(self):
        pricing = TokenPricing(input=1000.0, output=1000.0)  # 1,000 tokens cost $1.00
        model = ScriptedModel([call(1), "final"])
        result = await Session(model, [tool()], Policy(max_usd=0.5), pricing=pricing).run("go")
        self.assertEqual(result.text, "final")
        self.assertEqual(model.requests[-1]["tools"], [])

    async def test_context_guard_stops_tool_use_before_the_window_overflows(self):
        called = []
        big = ScriptedReply(calls=[ScriptedCall("c1", "inspect", {})], usage={"input_tokens": 8600, "output_tokens": 10})
        model = ScriptedModel([big, "final from the evidence"])
        result = await Session(model, [tool(handler=lambda: called.append(1) or "ok")],
                               Policy(context_window=10000)).run("go")  # 8,600 >= 85% of 10,000
        self.assertEqual((result.text, called), ("final from the evidence", []))
        self.assertEqual(model.requests[-1]["tools"], [])
        with self.assertRaises(ValueError):
            Policy(context_fraction=1.0)

    def test_usd_budget_needs_pricing(self):
        with self.assertRaisesRegex(ValueError, "pricing"):
            Session(ScriptedModel([]), [tool()], Policy(max_usd=1.0))

    async def test_usage_is_an_event_per_request(self):
        model = ScriptedModel([call(1), ScriptedReply("done", usage={"input_tokens": 5, "output_tokens": 1})])
        async with Session(model, [tool()]).run("go") as run:
            kinds = [event.kind async for event in run]
        self.assertEqual(kinds.count("usage"), 2)

    def test_denied_effects_cannot_be_registered(self):
        with self.assertRaisesRegex(ValueError, "denies"):
            Session(ScriptedModel([]), [tool("rm", frozenset({"destructive"}))], Policy(deny=frozenset({"destructive"})),
                    approve=lambda n, a: True)

    async def test_ask_for_decides_which_effects_need_approval(self):
        asked = []
        model = ScriptedModel([ScriptedReply(calls=[ScriptedCall("1", "fetch", {})]), "done"])
        policy = Policy(ask_for=frozenset({"network"}))
        session = Session(model, [tool("fetch", frozenset({"network"}), lambda: "page"),
                                  tool("write_it", frozenset({"write"}), lambda: "x")], policy,
                          approve=lambda n, a: asked.append(n) or False)
        result = await session.run("go")
        self.assertEqual(asked, ["fetch"])  # write is not in ask_for here: it needs no approval
        self.assertFalse(json.loads(result.tool_calls[0]["output"])["executed"])


if __name__ == "__main__":
    unittest.main()
