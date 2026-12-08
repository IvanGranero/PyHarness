import asyncio
import unittest

import httpx

from pyharness.providers.client import LLMClient, _ProviderClient
from pyharness.providers.wire import RequestOptions, _ChatLoop


class RecordingHTTP:
    def __init__(self):
        self.calls = []

    async def post(self, url, params=None, json=None, timeout=None):
        self.calls.append({"json": json, "timeout": timeout})
        return httpx.Response(200, json={"id": "x", "choices": []})


def provider():
    client = _ProviderClient(api_style="chat_completions", api_key="k", base_url="http://example.invalid")
    client._pool.http = RecordingHTTP()
    return client


class OptionsRecorder:
    """Stands in for the provider client and the owning ``LLMClient`` of a loop adapter."""

    def __init__(self):
        self.options = []

    async def chat_completions(self, *options, **body):
        self.options.append(options)
        return {}

    async def _with_retries(self, factory, **_):
        return await factory()


class RequestOptionsTests(unittest.TestCase):
    def test_timeout_applies_to_the_request_and_is_not_part_of_the_body(self):
        client = provider()
        asyncio.run(client.chat_completions(RequestOptions(timeout=45), model="m", messages=[]))
        call = client._pool.http.calls[0]
        self.assertEqual(call["json"], {"model": "m", "messages": []})
        self.assertEqual((call["timeout"].read, call["timeout"].connect), (45.0, 10.0))

    def test_without_options_the_client_timeout_applies(self):
        client = provider()
        asyncio.run(client.responses(model="m"))
        self.assertIs(client._pool.http.calls[0]["timeout"], httpx.USE_CLIENT_DEFAULT)

    def test_body_fields_of_any_name_reach_the_provider(self):
        client = provider()
        asyncio.run(client.messages(options={"a": 1}, request_timeout=3))
        call = client._pool.http.calls[0]
        self.assertEqual(call["json"], {"options": {"a": 1}, "request_timeout": 3})
        self.assertIs(call["timeout"], httpx.USE_CLIENT_DEFAULT)

    def test_only_a_round_effort_request_gets_the_round_timeout(self):
        recorder = OptionsRecorder()
        loop = _ChatLoop(recorder, recorder, [], [], {}, None, 60.0)
        asyncio.run(loop.send({}, 3, True))
        asyncio.run(loop.send({}, 3, False))
        self.assertEqual(recorder.options, [(RequestOptions(timeout=60.0),), ()])

    def test_a_non_positive_round_timeout_is_refused(self):
        client = LLMClient.__new__(LLMClient)
        client._next_client = lambda: (None, None)
        client._build_request_kwargs = lambda *args, **kwargs: {}
        with self.assertRaisesRegex(ValueError, "tool_round_timeout"):
            asyncio.run(client.generate_chat("s", "u", {"tool_round_timeout": 0}))


if __name__ == "__main__":
    unittest.main()
