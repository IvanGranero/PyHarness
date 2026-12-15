import json
import tempfile
import unittest
from pathlib import Path

from pyharness import load_catalog

EXAMPLE = Path(__file__).resolve().parents[1] / "models.example.json"
ENTRY = {"model_name": "m", "input": 1, "output": 2, "cached": 0.5}


def load(raw) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "models.json"
        path.write_text(raw if isinstance(raw, str) else json.dumps(raw), encoding="utf-8")
        return load_catalog(path)


class CatalogTests(unittest.TestCase):
    @unittest.skipUnless(EXAMPLE.exists(), "models.example.json is not next to the tests")
    def test_the_shipped_example_is_valid(self):
        catalog = load_catalog(EXAMPLE)
        self.assertIn("BMF Azure OpenAI/gpt-5-nano", catalog)
        self.assertIn("BMF Anthropic Vertex/claude-sonnet-5", catalog)
        for model in catalog.values():
            self.assertIn("YOUR-BMF-HOST", model.base_url)

    def test_endpoint_is_base_url_plus_deployment_path(self):
        catalog = load({"P": {"base_url": "https://host/api/", "deployment_endpoint": "openai/deployments/",
                              "api_style": "chat_completions", "api_version": "v1",
                              "gpt": {**ENTRY, "deployment_name": "gpt-x"}}})
        model = catalog["P/gpt"]
        self.assertEqual(model.endpoint, "https://host/api/openai/deployments/gpt-x")
        self.assertEqual((model.api_style, model.api_version, model.model_name), ("chat_completions", "v1", "m"))
        self.assertEqual((model.pricing.input, model.pricing.output, model.pricing.cached), (1, 2, 0.5))

    def test_without_a_deployment_endpoint_the_model_needs_no_deployment_name(self):
        catalog = load({"P": {"base_url": "https://host/v1", "api_style": "responses", "m": ENTRY}})
        self.assertEqual(catalog["P/m"].endpoint, "https://host/v1")

    def test_a_missing_file_says_which_file(self):
        with self.assertRaisesRegex(ValueError, "Cannot load model catalog at .*nope.json"):
            load_catalog("nope.json")

    def test_invalid_json_is_a_value_error(self):
        with self.assertRaisesRegex(ValueError, "Cannot load model catalog"):
            load("{not json")

    def test_every_mistake_is_a_value_error_naming_the_provider(self):
        good = {"base_url": "https://host", "api_style": "chat_completions", "m": ENTRY}
        mistakes = {
            "api_style": {**good, "api_style": "chat"},
            "base_url": {**good, "base_url": "ftp://host"},
            "credentials": {**good, "base_url": "https://user:pw@host"},
            "deployment": {**good, "deployment_endpoint": "a/b", "m": ENTRY},
            "traversal": {**good, "m": {**ENTRY, "deployment_name": "../x"}},
            "vertex": {**good, "api_style": "anthropic_vertex"},
            "sticky": {**good, "sticky_session_instance": "01"},
            "price": {**good, "m": {**ENTRY, "input": -1}},
        }
        for label, provider in mistakes.items():
            with self.subTest(label), self.assertRaisesRegex(ValueError, "Invalid catalog provider.? ?P"):
                load({"P": provider})

    def test_an_api_key_in_the_file_is_refused_with_advice(self):
        with self.assertRaisesRegex(ValueError, "pass them to LLMClient"):
            load({"P": {"base_url": "https://host", "api_style": "chat_completions", "api_key": "sk-1", "m": ENTRY}})

    def test_duplicate_keys_empty_catalogs_and_top_level_base_url_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load('{"P": {}, "P": {}}')
        with self.assertRaisesRegex(ValueError, "no models"):
            load({})
        with self.assertRaisesRegex(ValueError, "top-level base_url"):
            load({"base_url": "https://host"})


if __name__ == "__main__":
    unittest.main()
