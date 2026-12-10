"""Messages the user sends while a turn runs: when they are delivered, where they go on the wire, and how one that
cannot be delivered is reported."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import httpx

from pyharness import LoopHooks, Session, Steering, Tool
from pyharness.context import split_for_compaction
from pyharness.providers.client import LLMClient
from pyharness.providers.scripted import ScriptedCall, ScriptedModel, ScriptedReply
from pyharness.tool_loop import Reply, run_tool_loop

LOOK = {"name": "look", "description": "Look.", "parameters": {"type": "object", "properties": {}, "required": []}}


def call(number):
    return ScriptedReply(calls=[ScriptedCall(f"c{number}", "look", {})])


async def scripted(steps, steering, hooks=None, max_tool_calls=6):
    model = ScriptedModel(steps)
    text, _ = await model.generate_chat(
        "s", "u", {"max_tool_calls": max_tool_calls}, tools=[LOOK], tool_handler=lambda name, arguments: "seen",
        hooks=hooks or LoopHooks(steering=steering))
    return text, model


def roles(messages):
    return [message["role"] for message in messages]


class Loop(unittest.TestCase):
    def test_delivered_after_the_tool_result_and_before_the_next_request(self):
        steering = Steering()

        def first(messages, tools):
            steering.put("check the length")
            return call(1)

        text, model = asyncio.run(scripted([first, "done"], steering))
        self.assertEqual(text, "done")
        second = model.requests[1]["messages"]
        # system, prompt, call, result, the user's message, then the per-request budget notice
        self.assertEqual(roles(second), ["system", "user", "assistant", "tool", "user", "user"])
        self.assertEqual(second[4]["content"], "check the length")
        self.assertIn("Remaining evidence tool calls", second[5]["content"])
        self.assertNotIn("check the length", json.dumps(model.requests[0]["messages"]))
        self.assertEqual([(m.status, m.turn) for m in steering.messages], [("delivered", 1)])

    def test_queued_before_the_start_goes_into_the_first_request(self):
        steering = Steering()
        steering.put("first")
        steering.put("second")
        _, model = asyncio.run(scripted(["done"], steering))
        self.assertEqual(model.requests[0]["messages"][2]["content"], "first\n\nsecond")

    def test_during_the_final_answer_the_model_answers_again_and_is_validated(self):
        steering = Steering()
        seen = []

        def answer(messages, tools):
            steering.put("also say why")
            return "short"

        hooks = LoopHooks(steering=steering, validate_answer=lambda text, actions: seen.append(text))
        text, model = asyncio.run(scripted([answer, "long"], steering, hooks))
        self.assertEqual(text, "long")
        self.assertEqual(seen, ["short", "long"])
        self.assertEqual([m["content"] for m in model.requests[1]["messages"][2:4]], ["short", "also say why"])

    def test_during_a_correction_both_reach_the_next_request(self):
        steering = Steering()

        def validate(text, actions):
            if text == "bad":
                steering.put("note")
                return "fix it"
            return None

        text, model = asyncio.run(scripted(["bad", "good"], steering, LoopHooks(steering=steering, validate_answer=validate)))
        self.assertEqual(text, "good")
        self.assertEqual([m["content"] for m in model.requests[1]["messages"][2:5]], ["bad", "fix it", "note"])

    def test_waiting_when_the_budget_ends_is_part_of_the_final_request(self):
        steering = Steering()

        def first(messages, tools):
            steering.put("last word")
            return call(1)

        _, model = asyncio.run(scripted([first, "done"], steering, max_tool_calls=1))
        self.assertIn("last word", json.dumps(model.requests[1]["messages"]))
        self.assertEqual(model.requests[1]["tools"], [])
        self.assertEqual(steering.messages[0].status, "delivered")

    def test_arriving_during_the_final_request_is_reported_undelivered(self):
        steering = Steering()

        def final(messages, tools):
            steering.put("too late")
            return "done"

        text, model = asyncio.run(scripted([call(1), final], steering, max_tool_calls=1))
        self.assertEqual(text, "done")
        self.assertEqual(len(model.requests), 2)
        message = steering.messages[0]
        self.assertEqual((message.status, message.reason), ("undelivered", "arrived during the final tool-free request"))

    def test_put_after_close_is_returned_undelivered(self):
        steering = Steering()
        steering.close("the conversation ended")
        message = steering.put("hello")
        self.assertEqual((message.status, message.reason), ("undelivered", "the conversation ended"))
        with self.assertRaises(ValueError):
            steering.put("  ")

    def test_an_adapter_that_cannot_take_it_is_refused(self):
        class Bare:
            def append_feedback(self, reply: Reply, message: str) -> None:
                pass

        with self.assertRaises(TypeError):
            asyncio.run(run_tool_loop(
                Bare(), invoke=None, request_kwargs={}, round_kwargs=lambda effort: {},
                round_effort_rejected=lambda *a: False, max_tool_calls=1, adaptive_budget=None, tool_actions=[],
                hooks=LoopHooks(steering=Steering())))


def sent(api_style, replies):
    """Run one tool round against a mock provider, steering after the first request; the request bodies."""
    steering = Steering()
    bodies = []

    def handle(request):
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            steering.put("STEER")
        return httpx.Response(200, json=replies[len(bodies) - 1])

    async def main():
        client = LLMClient(api_key="k", model_name="m", deployment="m", base_url="http://example.invalid",
                           api_style=api_style, transport=httpx.MockTransport(handle))
        try:
            text, _ = await client.generate_chat(
                "s", "u", tools=[LOOK], tool_handler=lambda name, arguments: "seen", hooks=LoopHooks(steering=steering))
            return text
        finally:
            await client.aclose()

    return asyncio.run(main()), bodies


class Wire(unittest.TestCase):
    def test_chat_completions(self):
        tool_call = {"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{}"}}
        text, (first, second) = sent("chat_completions", [
            {"choices": [{"message": {"content": None, "tool_calls": [tool_call]}, "finish_reason": "tool_calls"}]},
            {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]},
        ])
        self.assertEqual(text, "done")
        messages = second["messages"]
        self.assertEqual(roles(messages), ["system", "user", "assistant", "tool", "user", "user"])
        self.assertEqual(messages[4]["content"], "STEER")
        self.assertEqual(messages[:2], first["messages"][:2])  # the cached prefix is unchanged

    def test_anthropic_puts_it_after_the_tool_result_in_the_same_user_turn(self):
        text, (first, second) = sent("messages", [
            {"content": [{"type": "tool_use", "id": "c1", "name": "look", "input": {}}], "stop_reason": "tool_use"},
            {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"},
        ])
        self.assertEqual(text, "done")
        messages = second["messages"]
        self.assertEqual(roles(messages), ["user", "assistant", "user"])
        blocks = messages[2]["content"]
        self.assertEqual([b["type"] for b in blocks], ["tool_result", "text", "text"])
        self.assertEqual(blocks[1]["text"], "STEER")
        self.assertIn("cache_control", blocks[1])  # the moving breakpoint covers it
        self.assertNotIn("cache_control", blocks[2])  # not the per-request notice
        self.assertLessEqual(json.dumps(second).count("cache_control"), 4)
        self.assertEqual(second["system"], first["system"])

    def test_responses_sends_it_with_the_function_output(self):
        text, (_, second) = sent("responses", [
            {"id": "r1", "output": [{"type": "function_call", "call_id": "c1", "name": "look", "arguments": "{}"}]},
            {"id": "r2", "output": [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}]},
        ])
        self.assertEqual(text, "done")
        self.assertEqual(second["previous_response_id"], "r1")
        items = second["input"]
        self.assertEqual([i.get("type") or i.get("role") for i in items], ["function_call_output", "user", "user"])
        self.assertEqual(items[1]["content"], "STEER")


class Sessions(unittest.TestCase):
    def test_steer_a_run_and_keep_it_in_history_and_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.jsonl"
            run_holder = {}

            def first(messages, tools):
                run_holder["run"].steer("mid")
                return call(1)

            def answer(messages, tools):
                run_holder["run"].steer("after answer")
                return "draft"

            model = ScriptedModel([first, answer, "final"])
            session = Session(model, [Tool("look", "Look.", LOOK["parameters"], lambda: "seen")], transcript=path)

            async def main():
                run = session.send("go")
                run_holder["run"] = run
                events = [event async for event in run]
                return events, await run

            events, result = asyncio.run(main())
            self.assertEqual(result.text, "final")
            history = session.history
            self.assertEqual(
                [(m["role"], m.get("content"), bool(m.get("steering"))) for m in history if m["role"] != "tool"],
                [("user", "go", False), ("assistant", "", False), ("user", "mid", True), ("assistant", "draft", False),
                 ("user", "after answer", True), ("assistant", "final", False)])
            self.assertEqual(split_for_compaction(history * 2, 1), len(history))  # steering starts no turn
            self.assertEqual(Session(model, [], transcript=path).history, history)
            delivered = [e.data["text"] for e in events if e.kind == "steering" and e.data["status"] == "delivered"]
            self.assertEqual(delivered, ["mid", "after answer"])

    def test_after_the_turn_it_is_undelivered(self):
        async def main():
            run = Session(ScriptedModel(["done"]), []).run("go")
            await run
            return run.steer("late")

        message = asyncio.run(main())
        self.assertEqual((message.status, message.reason), ("undelivered", "the turn ended"))

    def test_cancel_reports_what_was_not_delivered(self):
        async def main():
            started = asyncio.Event()

            async def hang(messages, tools):
                started.set()
                await asyncio.sleep(60)

            run = Session(ScriptedModel([hang]), [Tool("look", "Look.", LOOK["parameters"], lambda: "x")]).run("go")
            await started.wait()
            message = run.steer("never")
            run.cancel()
            events = [event async for event in run]
            return message, events

        message, events = asyncio.run(main())
        self.assertEqual((message.status, message.reason), ("undelivered", "cancelled"))
        self.assertEqual([e.kind for e in events][-2:], ["steering", "cancelled"])

    def test_cancel_before_the_run_starts(self):
        async def main():
            run = Session(ScriptedModel(["x"]), []).run("go")
            message = run.steer("never")
            run.cancel()
            await asyncio.wait({run._task})
            await asyncio.sleep(0)
            return message

        self.assertEqual(asyncio.run(main()).status, "undelivered")

    def test_a_session_owns_its_queue(self):
        with self.assertRaises(ValueError):
            Session(ScriptedModel([]), [], hooks=LoopHooks(steering=Steering()))


if __name__ == "__main__":
    unittest.main()
