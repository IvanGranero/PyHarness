"""Use a real model in a ``Session``: one request per reply, over the shared HTTP client.

The client supplies keys, endpoints, connection pools, retries and the request gate. Replies are not streamed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from pyharness.harness import ProviderCall, ProviderReply
from pyharness.providers import wire as fmt
from pyharness.providers.client import LLMClient
from pyharness.providers.wire import _is_anthropic_messages_style


class HTTPProvider:
    """``settings`` are the model settings ``LLMClient`` understands (``max_output_tokens``, ``reasoning_effort``...).

    Close the provider (or its client) when done; a session borrows it."""

    def __init__(self, client: LLMClient, settings: Mapping[str, Any] | None = None) -> None:
        self.client = client
        self.settings = dict(settings or {})

    async def aclose(self) -> None:
        await self.client.aclose()

    @staticmethod
    def _chat(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        wire = []
        for message in messages:
            if message["role"] == "tool":
                wire.append({"role": "tool", "tool_call_id": message["tool_call_id"], "content": message["content"]})
            elif message.get("tool_calls"):
                wire.append({"role": "assistant", "content": message.get("content") or None, "tool_calls": [
                    {"id": call["id"], "type": "function",
                     "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}
                    for call in message["tool_calls"]]})
            else:
                wire.append({"role": message["role"], "content": message["content"]})
        return wire

    @staticmethod
    def _responses(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        wire = []
        for message in messages:
            if message["role"] == "tool":
                wire.append({"type": "function_call_output", "call_id": message["tool_call_id"],
                             "output": message["content"]})
                continue
            if message.get("content"):
                wire.append({"role": message["role"], "content": message["content"]})
            wire.extend({"type": "function_call", "call_id": call["id"], "name": call["name"],
                         "arguments": json.dumps(call["arguments"])} for call in message.get("tool_calls") or ())
        return wire

    @staticmethod
    def _anthropic(messages: Sequence[Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
        system, wire = [], []
        for message in messages:
            role = message["role"]
            if role == "system":
                system.append(message["content"])
                continue
            if role == "tool":
                role = "user"
                blocks = [{"type": "tool_result", "tool_use_id": message["tool_call_id"], "content": message["content"]}]
            elif message.get("provider_content"):
                blocks = list(message["provider_content"])
            else:
                blocks = [{"type": "text", "text": message["content"]}] if message.get("content") else []
                blocks += [{"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["arguments"]}
                           for call in message.get("tool_calls") or ()]
            if not blocks:
                continue
            if wire and wire[-1]["role"] == role:
                wire[-1]["content"].extend(blocks)
            else:
                wire.append({"role": role, "content": blocks})
        return "\n\n".join(system), wire

    async def reply(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> ProviderReply:
        client = self.client
        raw, key = client._next_client()
        settings = client._build_request_kwargs(self.settings, has_tools=bool(tools))
        extra = {"tools": fmt.tool_specs(tools, client.api_style, strict=False)} if tools else {}
        content = None
        if _is_anthropic_messages_style(client.api_style):
            system, wire = self._anthropic(messages)
            if system:
                extra["system"] = system
            if not tools and any(block.get("type") in ("tool_use", "tool_result") for m in wire for block in m["content"]):
                # A tool-free request must still declare the tools the history used.
                used = {block["name"] for m in wire for block in m["content"] if block.get("type") == "tool_use"}
                extra["tools"] = [{"name": name, "description": name, "input_schema": {"type": "object"}} for name in sorted(used)]
                extra["tool_choice"] = {"type": "none"}
            response = await client._with_retries(
                lambda: raw.messages(messages=wire, **extra, **settings), client_key=key)
            content = response.get("content")
            text = fmt.anthropic_text(response)
            calls = [ProviderCall(block["id"], block["name"], block.get("input") or {})
                     for block in content or [] if block.get("type") == "tool_use"]
        elif client.api_style == "responses":
            response = await client._with_retries(
                lambda: raw.responses(input=self._responses(messages), **extra, **settings), client_key=key)
            text = fmt.responses_text(response)
            calls = [ProviderCall(item["call_id"], item["name"], fmt.safe_json_loads(item.get("arguments")))
                     for item in response.get("output") or [] if item.get("type") == "function_call"]
        else:
            response = await client._with_retries(
                lambda: raw.chat_completions(messages=self._chat(messages), **extra, **settings), client_key=key)
            answer = fmt.chat_message(response)
            text = answer.get("content") or ""
            calls = [ProviderCall(call.get("id"), fmt.chat_call_name(call),
                                  fmt.safe_json_loads(fmt.chat_call_arguments(call)))
                     for call in answer.get("tool_calls") or []]
        usage = client._normalize_usage(fmt.response_usage(response))
        return ProviderReply(text=text, calls=calls, usage=usage or None, content=content)
