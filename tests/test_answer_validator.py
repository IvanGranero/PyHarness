import asyncio
import dataclasses
import types
import unittest

from pyharness import LoopHooks, outcomes
from pyharness.providers.client import _AnthropicLoop, _ChatLoop, _ResponsesLoop
from pyharness.tool_loop import OUTPUT_LIMIT_NOTICE, TOOL_LIMIT_NOTICE, Reply, ToolCall, run_tool_loop


class ScriptedAdapter:
    """Replies from a list; records what the loop does to the conversation."""

    def __init__(self, replies, feedback=True):
        self.replies, self.sent, self.feedback, self.notices = list(replies), [], [], []
        if feedback:
            self.append_feedback = lambda reply, message: self.feedback.append((reply.text, message))

    async def send(self, kwargs, remaining, ready):
        self.sent.append((dict(kwargs), remaining, ready))
        return self.replies.pop(0)

    def interpret(self, response):
        return response

    def reject_reply(self):
        pass

    def append_round(self, reply, outputs):
        pass

    async def finalize(self, notice):
        self.notices.append(notice)
        return "finalized", None


async def loop(adapter, *, max_tool_calls=3, tool_actions=None, **kwargs):
    async def invoke(name, arguments):
        return "{}"

    return await run_tool_loop(
        adapter, invoke=invoke, request_kwargs={"effort": "task"}, round_kwargs=lambda effort: {"effort": effort},
        round_effort_rejected=lambda exc, effort, answered: False, max_tool_calls=max_tool_calls, adaptive_budget=None,
        tool_actions=[] if tool_actions is None else tool_actions, **kwargs)


def run(adapter, validate=None, *, repairs=2, finish_notice=None, **kwargs):
    hooks = LoopHooks(validate_answer=validate, max_answer_repairs=repairs, finish_notice=finish_notice)
    return asyncio.run(loop(adapter, hooks=hooks, **kwargs))


def only_good(text, actions):
    return None if text == "good" else "fix it"


class AnswerValidatorLoop(unittest.TestCase):
    def test_without_hooks_the_first_answer_is_returned(self):
        adapter = ScriptedAdapter([Reply("a")])
        self.assertEqual(asyncio.run(loop(adapter))[0], "a")
        self.assertEqual(len(adapter.sent), 1)

    def test_rejected_answer_is_corrected_in_the_same_conversation(self):
        adapter = ScriptedAdapter([Reply("bad"), Reply("good")])
        text, _, actions = run(adapter, only_good)
        self.assertEqual(text, "good")
        self.assertEqual(adapter.feedback, [("bad", "fix it")])
        self.assertEqual(len(adapter.sent), 2)
        self.assertEqual(actions, [])  # no tool call was consumed

    def test_an_empty_string_accepts(self):
        adapter = ScriptedAdapter([Reply("a")])
        self.assertEqual(run(adapter, lambda text, actions: "")[0], "a")
        self.assertEqual(adapter.feedback, [])

    def test_the_validator_gets_a_copy_of_the_tool_actions(self):
        seen = []

        def tamper(text, actions):
            seen.append([a["name"] for a in actions])
            actions[0]["arguments"]["x"] = "changed"
            actions[0]["name"] = "changed"

        adapter = ScriptedAdapter([Reply("", [ToolCall("1", "t", {"x": 1})]), Reply("a")])
        _, _, actions = run(adapter, tamper)
        self.assertEqual(seen, [["t"]])
        self.assertEqual((actions[0]["name"], actions[0]["arguments"]), ("t", {"x": 1}))

    def test_repairs_are_bounded_and_the_last_answer_is_returned(self):
        calls = []
        adapter = ScriptedAdapter([Reply("x1"), Reply("x2"), Reply("x3"), Reply("never")])
        text, _, _ = run(adapter, lambda t, a: calls.append(t) or "still wrong")
        self.assertEqual(text, "x3")
        self.assertEqual((len(adapter.feedback), calls), (2, ["x1", "x2"]))

    def test_zero_repairs_never_asks_the_validator(self):
        adapter = ScriptedAdapter([Reply("a")])
        self.assertEqual(run(adapter, lambda t, a: self.fail("called"), repairs=0)[0], "a")

    def test_an_async_validator_is_awaited(self):
        async def check(text, actions):
            await asyncio.sleep(0)
            return only_good(text, actions)

        self.assertEqual(run(ScriptedAdapter([Reply("bad"), Reply("good")]), check)[0], "good")

    def test_a_failing_validator_accepts_the_answer_and_is_recorded(self):
        def broken(text, actions):
            raise RuntimeError("bug")

        for validate in (broken, lambda text, actions: False):
            adapter = ScriptedAdapter([Reply("a")])
            with self.subTest(validate=validate), outcomes.collect_stage("s", "c") as stage:
                with self.assertLogs("pyharness.tool_loop", level="ERROR"):
                    self.assertEqual(run(adapter, validate)[0], "a")
                self.assertEqual(stage.summary()["degradations"], ["answer_validator_failed"])
                self.assertEqual(adapter.feedback, [])

    def test_cancellation_in_a_validator_propagates_and_appends_nothing(self):
        adapter = ScriptedAdapter([Reply("a")])

        async def main():
            started = asyncio.Event()

            async def hang(text, actions):
                started.set()
                await asyncio.Event().wait()

            task = asyncio.create_task(loop(adapter, hooks=LoopHooks(validate_answer=hang)))
            await started.wait()
            task.cancel()
            await task

        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(main())
        self.assertEqual(adapter.feedback, [])

    def test_the_correction_is_asked_at_the_task_effort(self):
        adapter = ScriptedAdapter([Reply("bad"), Reply("bad"), Reply("good")])
        run(adapter, only_good, round_effort="none")
        self.assertEqual([kwargs["effort"] for kwargs, _, _ in adapter.sent], ["none", "task", "task"])

    def test_an_adapter_without_append_feedback_is_refused(self):
        with self.assertRaises(TypeError):
            run(ScriptedAdapter([Reply("a")], feedback=False), only_good)

    def test_a_tool_round_then_a_rejected_answer(self):
        adapter = ScriptedAdapter([Reply("", [ToolCall("1", "t", {})]), Reply("bad"), Reply("good")])
        text, _, actions = run(adapter, only_good)
        self.assertEqual((text, len(actions)), ("good", 1))

    def test_finish_notice_replaces_both_budget_notices(self):
        call = Reply("", [ToolCall("1", "t", {})])
        cases = (
            ("calls used up", [call], {"max_tool_calls": 1}),
            ("output used up", [], {"can_dispatch": lambda: False}),
        )
        for name, replies, options in cases:
            with self.subTest(name):
                adapter = ScriptedAdapter(list(replies))
                run(adapter, finish_notice='Stop. Keep {braces}.', **options)
                self.assertEqual(adapter.notices, ['Stop. Keep {braces}.'])

    def test_default_notices_do_not_assume_a_format(self):
        adapter = ScriptedAdapter([Reply("", [ToolCall("1", "t", {})])])
        run(adapter, max_tool_calls=1)
        self.assertEqual(adapter.notices, [TOOL_LIMIT_NOTICE.format(limit=1)])
        self.assertNotIn("JSON", TOOL_LIMIT_NOTICE + OUTPUT_LIMIT_NOTICE)

    def test_hooks_are_frozen_and_bounded(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            LoopHooks().max_answer_repairs = 5
        with self.assertRaises(ValueError):
            LoopHooks(max_answer_repairs=-1)


class AdapterWireFormat(unittest.TestCase):
    def test_chat_appends_assistant_then_user(self):
        adapter = _ChatLoop(None, None, [{"role": "user", "content": "q"}], [], {}, None)
        adapter.append_feedback(Reply("answer"), "fix")
        self.assertEqual(adapter.conversation[-2:],
                         [{"role": "assistant", "content": "answer"}, {"role": "user", "content": "fix"}])

    def test_anthropic_returns_the_raw_blocks_then_the_correction(self):
        adapter = _AnthropicLoop(types.SimpleNamespace(), None, "sys", [{"role": "user", "content": "q"}], [], {}, None)
        blocks = [{"type": "thinking", "thinking": "t", "signature": "s"}, {"type": "text", "text": "answer"}]
        adapter._content = blocks
        adapter.append_feedback(Reply("answer"), "fix")
        self.assertEqual(adapter.conversation[-2:],
                         [{"role": "assistant", "content": blocks}, {"role": "user", "content": "fix"}])

    def test_responses_sends_only_the_correction_next(self):
        adapter = _ResponsesLoop(None, None, [{"role": "user", "content": "q"}], [], {}, None)
        adapter.previous_id = "resp-1"
        adapter.append_feedback(Reply("answer"), "fix")
        self.assertEqual(adapter.pending, [{"role": "user", "content": "fix"}])
        self.assertEqual(adapter.previous_id, "resp-1")


if __name__ == "__main__":
    unittest.main()
