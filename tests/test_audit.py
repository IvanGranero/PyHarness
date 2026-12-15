import json
import tempfile
import unittest
from pathlib import Path

import httpx

from pyharness import Session
from pyharness.audit import AuditStore
from pyharness.providers.client import LLMClient

SECRET = "sk-test-secret-0123456789"


class AuditStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = AuditStore(self._tmp.name)

    def test_blobs_are_content_addressed(self):
        first, second = self.store.put({"a": 1}), self.store.put({"a": 1})
        self.assertEqual(first, second)
        self.assertEqual(self.store.get(first), {"a": 1})

    def test_a_changed_blob_is_detected(self):
        digest = self.store.put({"a": 1})
        (self.store.blobs / f"{digest}.json").write_text('{"a":2}')
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.store.get(digest)

    def test_bad_digests_and_manifest_names_are_refused(self):
        with self.assertRaises(ValueError):
            self.store.get("../../etc/passwd")
        for name in ("", "..", "a/b", "a\\b"):
            with self.assertRaises(ValueError, msg=name):
                self.store.append(name, {})

    def test_an_event_replays_and_tampering_is_detected(self):
        invocation = {"messages": [{"role": "user", "content": "hi"}], "response_text": "hello",
                      "attempts": [{"request": {"messages": [{"role": "user", "content": "hi"}]}, "response": {"x": 1}}]}
        manifest, invocation_id = self.store.append_event("run", invocation)
        event = json.loads(manifest.read_text().splitlines()[0])
        replayed = self.store.replay(event)
        self.assertEqual(replayed["invocation_id"], invocation_id)
        self.assertEqual(replayed["response_text"], "hello")
        self.assertEqual(replayed["attempts"][0]["response"], {"x": 1})
        event["response_text"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.store.replay(event)


class AuditThroughTheClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_log_holds_the_conversation_and_never_the_api_key(self):
        def server(request):
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "hello there"},
                                                          "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 3, "completion_tokens": 2}})

        with tempfile.TemporaryDirectory() as directory:
            client = LLMClient(api_key=SECRET, model_name="m", deployment="", base_url="http://example.invalid",
                               audit_log_dir=directory, transport=httpx.MockTransport(server))
            try:
                result = await Session(client, []).run("say hello")
            finally:
                await client.aclose()
            self.assertEqual(result.text, "hello there")
            files = [path for path in Path(directory).rglob("*") if path.is_file()]
            self.assertTrue(any(path.suffix == ".jsonl" for path in files))
            text = "\n".join(path.read_text(encoding="utf-8") for path in files)
            self.assertNotIn(SECRET, text)
            self.assertIn("hello there", text)  # the audit log is a record of the conversation: treat it as sensitive


if __name__ == "__main__":
    unittest.main()
