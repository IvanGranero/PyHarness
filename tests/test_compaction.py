import json
import tempfile
import unittest
from pathlib import Path

from pyharness import Session, Tool
from pyharness.context import Compaction, digest_tool_outputs
from pyharness.providers.scripted import ScriptedCall, ScriptedModel, ScriptedReply

BIG = "x" * 4000


def reading_tool():
    return Tool(name="read", description="d", parameters={"type": "object", "properties": {}, "required": []},
                handler=lambda: BIG)


def responder(summary="Goal: g\nFacts: f", fail_summary=False):
    """Answers by looking at the messages, so the order in which compaction happens does not matter."""
    state = {"summaries": 0}

    def step(messages, tools):
        last = messages[-1]["content"] if isinstance(messages[-1].get("content"), str) else ""
        if "Summarize the conversation" in last:
            state["summaries"] += 1
            if fail_summary:
                raise RuntimeError("model down")
            return summary
        asked = [i for i, m in enumerate(messages) if m["role"] == "user" and str(m.get("content", "")).startswith("question")]
        has_result = any(m["role"] == "tool" for m in messages[asked[-1]:]) if asked else False
        usage = {"input_tokens": 100, "output_tokens": 10}
        if tools and not has_result:
            return ScriptedReply(calls=[ScriptedCall(f"c{len(messages)}", "read", {})], usage=usage)
        return ScriptedReply(f"answer after {len(asked)} questions", usage=usage)

    step.state = state
    return step


def make(step, compaction, transcript=None):
    model = ScriptedModel([step] * 200)
    return model, Session(model, [reading_tool()], system="s", compaction=compaction, transcript=transcript)


class CompactionTests(unittest.IsolatedAsyncioTestCase):
    def test_digest_marks_what_it_omits_and_keeps_short_outputs(self):
        out = digest_tool_outputs([{"role": "tool", "tool_call_id": "1", "content": BIG},
                                   {"role": "tool", "tool_call_id": "2", "content": "short"},
                                   {"role": "user", "content": BIG}])
        self.assertTrue(json.loads(out[0]["content"])["omitted"])
        self.assertEqual(json.loads(out[0]["content"])["original_chars"], 4000)
        self.assertEqual(out[1]["content"], "short")
        self.assertEqual(out[2]["content"], BIG)  # only tool outputs are digested

    def test_for_window(self):
        self.assertEqual(Compaction.for_window(10000, 0.7).max_tokens, 7000)
        with self.assertRaises(ValueError):
            Compaction.for_window(10000, 1.5)

    async def test_tier_one_is_enough_and_asks_no_model(self):
        step = responder()
        model, session = make(step, Compaction(max_tokens=2500, keep_turns=1))
        events = []
        for index in range(5):
            async with session.send(f"question {index}") as run:
                events += [e async for e in run]
        tiers = [e.data["tier"] for e in events if e.kind == "compaction" and e.data["compacted"]]
        self.assertTrue(tiers and set(tiers) == {1})
        self.assertEqual(step.state["summaries"], 0)
        self.assertTrue(any(json.loads(m["content"]).get("omitted") for m in session.history if m["role"] == "tool"))

    async def test_tier_two_writes_a_structured_summary_and_keeps_recent_turns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.jsonl"
            step = responder()
            model, session = make(step, Compaction(max_tokens=200, keep_turns=1), transcript=path)
            for index in range(4):
                await session.send(f"question {index}")
            self.assertGreaterEqual(step.state["summaries"], 1)
            summary_request = next(r for r in model.requests if "Summarize the conversation" in r["messages"][-1]["content"])
            self.assertIn("Facts established", summary_request["messages"][-1]["content"])
            history = session.history
            self.assertTrue(history[0]["content"].startswith("Summary of the earlier conversation"))
            self.assertEqual(history[1], {"role": "assistant", "content": "Understood."})
            self.assertIn("question 3", json.dumps(history))        # the last turn stays verbatim
            self.assertNotIn("question 0", json.dumps(history))
            reloaded = Session(ScriptedModel([]), [], transcript=path)
            self.assertEqual(reloaded.history, history)

    async def test_failed_summary_leaves_the_digest_not_an_unchanged_history(self):
        step = responder(fail_summary=True)
        model, session = make(step, Compaction(max_tokens=200, keep_turns=1))
        events = []
        for index in range(3):
            async with session.send(f"question {index}") as run:
                events += [e async for e in run]
        compactions = [e.data for e in events if e.kind == "compaction"]
        failed = [c for c in compactions if not c["compacted"]]
        self.assertTrue(failed and "model down" in failed[0]["reason"])
        self.assertTrue(any(c["compacted"] and c["tier"] == 1 for c in compactions))
        self.assertTrue(any(json.loads(m["content"]).get("omitted") for m in session.history if m["role"] == "tool"))

    async def test_measured_usage_triggers_compaction_the_estimate_misses(self):
        # tiny messages (the estimate is far under the limit) but the provider reports a 9,000-token request
        def step(messages, tools):
            if "Summarize the conversation" in str(messages[-1].get("content")):
                return "summary"
            return ScriptedReply("a", usage={"input_tokens": 9000, "output_tokens": 10})

        session = Session(ScriptedModel([step] * 10), [], compaction=Compaction(max_tokens=5000, keep_turns=0))
        await session.send("one")
        async with session.send("two") as run:
            kinds = [e.kind async for e in run]
        self.assertIn("compaction", kinds)
        # without the measurement the same history is far below the limit
        quiet = Session(ScriptedModel([lambda m, t: "a"] * 10), [], compaction=Compaction(max_tokens=5000, keep_turns=0))
        await quiet.send("one")
        async with quiet.send("two") as run:
            self.assertNotIn("compaction", [e.kind async for e in run])

    async def test_summary_is_written_by_the_hosts_summarizer_with_its_prompt(self):
        step = responder()
        summarizer = ScriptedModel(["Goal: from the summarizer"])
        model, session = make(step, Compaction(max_tokens=200, keep_turns=1, summarizer=summarizer, prompt="Write the digest."))
        for index in range(3):
            await session.send(f"question {index}")
        self.assertEqual(step.state["summaries"], 0)                       # the session's own model wrote none
        self.assertEqual(summarizer.requests[0]["messages"][-1]["content"], "Write the digest.")
        self.assertIn("from the summarizer", session.history[0]["content"])

    async def test_a_failing_summarizer_leaves_the_digest(self):
        model, session = make(responder(), Compaction(max_tokens=200, keep_turns=1, summarizer=ScriptedModel([RuntimeError("tier down")])))
        events = []
        for index in range(3):
            async with session.send(f"question {index}") as run:
                events += [e async for e in run]
        failed = [e.data for e in events if e.kind == "compaction" and not e.data["compacted"]]
        self.assertTrue(failed and "tier down" in failed[0]["reason"])
        self.assertTrue(any(json.loads(m["content"]).get("omitted") for m in session.history if m["role"] == "tool"))


if __name__ == "__main__":
    unittest.main()
