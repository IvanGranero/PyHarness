"""Every example must keep running against the current API. A scripted model stands in for the real one."""

import importlib.util
import io
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pyharness import TokenPricing
from pyharness.testing import ScriptedCall, ScriptedModel, ScriptedReply

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PRICING = TokenPricing(input=1.0, output=1.0, cached=0.1)


def calls(*items):
    return ScriptedReply(calls=[ScriptedCall(str(i), name, arguments) for i, (name, arguments) in enumerate(items)])


def example(name):
    sys.path.insert(0, str(EXAMPLES))
    try:
        spec = importlib.util.spec_from_file_location("example_" + name.replace(".py", "").lstrip("0123456789_"), EXAMPLES / name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(EXAMPLES))


@unittest.skipUnless(EXAMPLES.is_dir(), "the examples are not next to the tests")
class ExampleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        patcher = mock.patch("sys.stdout", io.StringIO())  # the examples print; the tests need not show it
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_01_basic_agent(self):
        model = ScriptedModel([calls(("count_words", {"text": "a small example"})), "Three words."])
        await example("01_basic_agent.py").main(model, PRICING)

    async def test_02_custom_tool(self):
        module = example("02_custom_tool.py")
        module.NOTES.clear()
        model = ScriptedModel([
            calls(("lookup_price", {"sku": "apple"}), ("lookup_price", {"sku": "banana"})),
            calls(("save_note", {"text": "apple 0.5"})),
            "An apple costs 0.5; I found no banana.",
        ])
        await module.main(model, PRICING)
        self.assertEqual(module.NOTES, ["apple 0.5"])

    async def test_03_budgets_and_limits(self):
        model = ScriptedModel([calls(("count_words", {"text": "a b"})), calls(("count_words", {"text": "a"})),
                               calls(("count_words", {"text": "a b c"})), "Counted what I could."])
        await example("03_budgets_and_limits.py").main(model, PRICING)

    async def test_04_hooks(self):
        model = ScriptedModel(["Done.", calls(("run_tests", {})), "Done, and the tests pass."])
        await example("04_hooks.py").main(model, PRICING)

    async def test_05_steering_and_approvals(self):
        model = ScriptedModel([
            calls(("read", {"path": "todo.txt"})),
            calls(("write", {"path": "done.txt", "content": "buy milk\ncall the bank\n"})),
            "Written.",
        ])
        await example("05_steering_and_approvals.py").main(model, PRICING, ask=lambda request: True)

    async def test_06_sessions_and_transcripts(self):
        model = ScriptedModel(["Hello Ada.", "4", "Your name is Ada."])
        await example("06_sessions_and_transcripts.py").main(model, PRICING)

    async def test_07_python_tool(self):
        code = "import csv; print(sum(int(r['amount']) for r in csv.DictReader(open('sales.csv'))))"
        model = ScriptedModel([calls(("python", {"code": code})), "7."])
        await example("07_python_tool.py").main(model, PRICING, approve=lambda name, arguments: True)

    async def test_offline_example_needs_no_model(self):
        await example("offline_testing_with_scripted_model.py").main()


@unittest.skipUnless(EXAMPLES.is_dir(), "the examples are not next to the tests")
class ExampleSetupTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.models = Path(self._directory.name) / "models.json"
        self.helper = example("_model.py")

    def environment(self, **values):
        base = {key: value for key, value in os.environ.items() if not key.startswith("PYHARNESS_")}
        return mock.patch.dict(os.environ, {**base, **values}, clear=True)

    def test_a_missing_key_or_file_is_one_clear_line(self):
        with self.environment(), self.assertRaisesRegex(SystemExit, "PYHARNESS_API_KEY"):
            self.helper.load_model()
        with self.environment(PYHARNESS_API_KEY="k", PYHARNESS_MODELS=str(self.models)):
            with self.assertRaisesRegex(SystemExit, "(?s)Cannot load model catalog.*models.example.json"):
                self.helper.load_model()

    def test_the_example_catalog_builds_a_client_for_every_model(self):
        shutil.copy(EXAMPLES.parent / "models.example.json", self.models)
        with self.environment(PYHARNESS_API_KEY="k", PYHARNESS_MODELS=str(self.models)):
            client, pricing = self.helper.load_model()
            self.assertIn("/openai/deployments/gpt-5-nano-2025-08-07", client._request_base_url)
            self.assertEqual(pricing.input, 0.05)
            with self.assertRaisesRegex(SystemExit, "is not in"):
                with mock.patch.dict(os.environ, {"PYHARNESS_MODEL": "Nope/none"}):
                    self.helper.load_model()


if __name__ == "__main__":
    unittest.main()
