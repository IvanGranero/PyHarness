"""Wire formats: what the three provider APIs look like, and nothing about how a request is sent.

Chat Completions, Anthropic Messages and the Responses API each have a tool-loop adapter here (``_ChatLoop``,
``_AnthropicLoop``, ``_ResponsesLoop``) that keeps the conversation in that API's shape and implements the
``ToolLoopAdapter`` protocol of ``pyharness.tool_loop``. The functions turn neutral history and tool definitions
into a wire payload and read a response back (text, calls, usage). Sending is the transport's job
(``pyharness.providers.client``): the adapters call back into it for the retried request and the tool-free final request.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pyharness import outcomes, structured
from pyharness.prompts import CACHE_BREAKPOINT
from pyharness.tool_dispatch import InvalidToolArguments
from pyharness.tool_history import HistoryRecord, normalize_history
from pyharness.tool_loop import Reply, ToolCall, budget_notice

if TYPE_CHECKING:  # the adapters call the transport; the transport imports this module
    from pyharness.providers.client import LLMClient, ProviderClient

logger = logging.getLogger(__name__)

ToolDefinition = Mapping[str, Any]
ChatMessage = Mapping[str, Any]

_TEXT_TOOL_ECHO_CHARS = 1000


_TEXT_TOOL_REPAIR_TURNS = 2


_TEXT_TOOL_REPAIR_NOTICE = (
    "Your previous reply wrote a tool call as text, so nothing was executed. Call tools only through the native "
    "function-calling interface, with the declared arguments; or, if the evidence already supplied is enough, "
    "return your final answer now."
)


_TEXT_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


_TEXT_TOOL_ARG_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


_TEXT_TOOL_BLOCK_RE = re.compile(
    r"<tool_call>\s*(?P<name>[A-Za-z_]\w*)(?P<args>(?:\s*<arg_key>.*?</arg_key>\s*<arg_value>.*?</arg_value>)*)\s*</tool_call>",
    re.DOTALL,
)


_TEXT_TOOL_OUTSIDE_CHARS = 4000


_TEXT_PYTHON_CALL_RE = re.compile(r"\s*<tool_call>\s*(?P<call>[A-Za-z_]\w*\(.*\))\s*(?:</tool_call>)?\s*", re.DOTALL)


_ANTHROPIC_MESSAGES_STYLES = frozenset({"anthropic_vertex", "messages"})


_MAX_CACHE_BREAKPOINTS = 4  # Anthropic's limit per request



def tool_schema(definition: ToolDefinition) -> tuple[str, str, Mapping[str, Any]]:
    function = definition.get("function", definition)
    return (
        str(function["name"]),
        str(function.get("description", "")),
        function.get("parameters", {}) or {},
    )


def make_strict(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Best-effort adaptation of a JSON schema to OpenAI strict function-calling
    rules: every property must be listed as required, and optional fields are
    made nullable so omission is still expressible (mirrors the old
    Optional[..., default=None] pydantic behavior)."""
    schema = dict(schema)
    properties = dict(schema.get("properties", {}) or {})
    required = set(schema.get("required", []) or [])
    for key, prop_schema in list(properties.items()):
        prop_schema = dict(prop_schema)
        if key not in required:
            existing_type = prop_schema.get("type")
            if isinstance(existing_type, str) and existing_type != "null":
                prop_schema["type"] = [existing_type, "null"]
            elif isinstance(existing_type, list) and "null" not in existing_type:
                prop_schema["type"] = [*existing_type, "null"]
        properties[key] = prop_schema
    schema["type"] = schema.get("type", "object")
    schema["properties"] = properties
    schema["required"] = list(properties.keys())
    schema["additionalProperties"] = False
    return schema


def tool_specs(definitions: Sequence[ToolDefinition], api_style: str, *, strict: bool) -> list[dict[str, Any]]:
    specs = []
    for definition in definitions:
        name, description, schema = tool_schema(definition)
        schema = dict(schema or {"type": "object", "properties": {}})
        if strict and not _is_anthropic_messages_style(api_style):
            schema = make_strict(schema)
        if _is_anthropic_messages_style(api_style):
            spec: dict[str, Any] = {
                "name": name,
                "description": description or name,
                "input_schema": schema,
            }
        elif api_style == "responses":
            spec: dict[str, Any] = {
                "type": "function",
                "name": name,
                "description": description or name,
                "parameters": schema,
            }
            if strict:
                spec["strict"] = True
        else:
            spec = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description or name,
                    "parameters": schema,
                },
            }
            if strict:
                spec["function"]["strict"] = True
        specs.append(spec)
    return specs


def serialize_history(
    history: Sequence[HistoryRecord],
    api_style: str,
) -> list[dict[str, Any]]:
    """Convert neutral history records into the selected provider's message format."""
    serialized: list[dict[str, Any]] = []
    for record in normalize_history(history):
        kind = record["kind"]
        if kind == "message":
            serialized.append({
                "role": record["role"],
                "content": record["content"],
            })
            continue

        call_id = record["id"]
        if kind == "tool_call":
            name = record["name"]
            arguments = record["arguments"]
            if api_style == "responses":
                serialized.append({
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                })
            elif _is_anthropic_messages_style(api_style):
                serialized.append({
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": call_id,
                        "name": name,
                        "input": arguments,
                    }],
                })
            else:
                serialized.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(arguments, ensure_ascii=False),
                        },
                    }],
                })
        elif api_style == "responses":
            serialized.append({
                "type": "function_call_output",
                "call_id": call_id,
                "output": record["content"],
            })
        elif _is_anthropic_messages_style(api_style):
            serialized.append({
                "role": "user",
                "content": [{
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": record["content"],
                }],
            })
        else:
            serialized.append({
                "role": "tool",
                "tool_call_id": call_id,
                "content": record["content"],
            })
    return serialized


def anthropic_system_blocks(system_prompt: str) -> str | list[dict[str, Any]]:
    """Mark the system prompt as an Anthropic prompt-cache breakpoint (AUD-08).

    The system prompt is identical across every call of a given task and prompt_version
    (only the data in ``messages`` varies), so caching it is a pure win
    for repeated calls: a logged run cached 0 of 3.68M Claude input tokens because
    ``system`` was always sent as a plain string, which Anthropic never caches. Anthropic
    accepts ``system`` as a string or a list of content blocks; only the list form can carry
    ``cache_control``. An empty prompt is left as-is (nothing to cache)."""
    if not system_prompt:
        return system_prompt
    return [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]


def apply_cache_breakpoint(
    messages: list[dict[str, Any]], api_style: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(request messages, plain copy for audit) with the prompt's ``CACHE_BREAKPOINT`` resolved.

    The marker ends the prefix that is identical across a series of related calls. Anthropic receives
    the first user message as two blocks with ``cache_control`` on the prefix (the system prompt
    keeps its own breakpoint); every other provider receives the same text with the marker
    removed, so its automatic prefix cache sees identical leading bytes. Messages without the
    marker are returned untouched."""
    request: list[dict[str, Any]] = []
    plain: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and CACHE_BREAKPOINT in content:
            prefix, _, suffix = content.partition(CACHE_BREAKPOINT)
            prefix, suffix = prefix.rstrip("\n"), suffix.lstrip("\n")
            joined = "\n\n".join(part for part in (prefix, suffix) if part)
            plain.append({**message, "content": joined})
            if _is_anthropic_messages_style(api_style) and message.get("role") == "user" and prefix and suffix:
                request.append({**message, "content": [
                    {"type": "text", "text": prefix, "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": suffix},
                ]})
            else:
                request.append({**message, "content": joined})
        else:
            request.append(message)
            plain.append(message)
    return request, plain


def anthropic_text(response: Mapping[str, Any]) -> str:
    blocks = [block for block in response.get("content") or [] if isinstance(block, Mapping)]
    text = "".join(
        block["text"] for block in blocks if block.get("type") == "text" and isinstance(block.get("text"), str)
    )
    if text:
        return text
    # A forced structured-output tool carries the answer as its input.
    for block in blocks:
        if block.get("type") == "tool_use" and block.get("name") == structured.TOOL_NAME:
            return json.dumps(block.get("input", {}), ensure_ascii=False)
    return ""


def chat_message(response: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return choices[0].message of a Chat Completions response."""
    choices = response.get("choices") or []
    if not choices or not isinstance(choices[0], Mapping):
        raise EmptyLLMResponseError("empty_response: provider returned no choices")
    return choices[0].get("message") or {}


def responses_text(response: Mapping[str, Any]) -> str:
    """Concatenate the output_text parts of a Responses API reply (the SDK's ``output_text``)."""
    parts: list[str] = []
    for item in response.get("output") or []:
        if not isinstance(item, Mapping) or item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if isinstance(part, Mapping) and part.get("type") == "output_text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
    return "".join(parts)


def response_usage(response: Any) -> Any:
    if isinstance(response, Mapping):
        return response.get("usage")
    return getattr(response, "usage", None)


def chat_call_name(call: Mapping[str, Any]) -> str:
    return str((call.get("function") or {}).get("name", ""))


def chat_call_arguments(call: Mapping[str, Any]) -> str | None:
    return (call.get("function") or {}).get("arguments")


def safe_json_loads(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    logger.warning("Tool call arguments were not a valid JSON object (%d chars): %.200r", len(raw), raw)
    return InvalidToolArguments(str(raw))


def _spec_parameters(tool_specs: Sequence[Mapping[str, Any]]) -> dict[str, set[str] | None]:
    """Tool name -> declared parameter names (None when the spec declares no parameter schema)."""
    known: dict[str, set[str] | None] = {}
    for spec in tool_specs:
        if not isinstance(spec, Mapping):
            continue
        function = spec.get("function") or spec
        properties = (function.get("parameters") or {}).get("properties") if isinstance(function.get("parameters"), Mapping) else None
        known[str(function.get("name", ""))] = set(properties) if isinstance(properties, Mapping) else None
    return known


def _text_call_arguments(body: str) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    for key, raw in _TEXT_TOOL_ARG_RE.findall(body):
        raw = raw.strip()
        try:
            arguments[key.strip()] = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            arguments[key.strip()] = raw
    return arguments


def _python_style_call(content: str, allowed: set[str] | None = None) -> tuple[str, dict[str, Any]] | None:
    """(name, keyword arguments) of a reply that is only ``<tool_call>name(k='v', ...)``, else None.

    Parsed with ``ast`` and ``literal_eval``: positional arguments, ``**kwargs`` and any non-literal value are refused.
    When ``ast`` cannot parse it and the tool's declared argument names are given, values written without quotes
    (``path=file:///a.c, byte_span=1-9``) are split at the declared names only; each value is then read as JSON when it is
    JSON and as a plain string otherwise. The caller still checks the name and every key against the tool's spec."""
    match = _TEXT_PYTHON_CALL_RE.fullmatch(content)
    if match is None:
        return None
    call = match.group("call")
    try:
        node = ast.parse(call, mode="eval").body
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
            return None
        if any(keyword.arg is None for keyword in node.keywords):
            return None
        return node.func.id, {keyword.arg: ast.literal_eval(keyword.value) for keyword in node.keywords}
    except SyntaxError:
        pass  # not Python at all: try the unquoted form below
    except (ValueError, TypeError, RecursionError, MemoryError):
        return None  # valid Python with a non-literal value: refused, never read as text
    if not allowed:
        return None
    name, _, inner = call[:-1].partition("(")
    keys = "|".join(re.escape(key) for key in sorted(allowed, key=len, reverse=True))
    marks = list(re.finditer(rf"(?:^|,\s*)({keys})\s*=", inner))
    if not marks or marks[0].start() != 0:
        return None
    arguments: dict[str, Any] = {}
    for index, mark in enumerate(marks):
        end = marks[index + 1].start() if index + 1 < len(marks) else len(inner)
        raw = inner[mark.end():end].strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
            raw = raw[1:-1]
        # A name outside the spec inside a value (``a, evil=b``) means an undeclared argument: reject, do not absorb it.
        if not raw or mark.group(1) in arguments or re.search(r",\s*[A-Za-z_]\w*\s*=", raw):
            return None
        try:
            arguments[mark.group(1)] = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            arguments[mark.group(1)] = raw
    return name, arguments


def recover_textual_tool_calls(content: Any, tool_specs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Turn a reply that carries its tool calls as text (emitted by some chat models instead of native tool calls) into
    native tool-call records.

    Strict pass: a reply that is *only* ``<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`` blocks.
    Tolerant passes (only when the strict pass finds nothing): every well-formed block anywhere in the reply, junk or prose
    around the blocks being ignored; or a reply that is only a Python-style ``<tool_call>name(k='v')``. A tolerant call is
    accepted only when its tool name is a known tool and every argument key is one of that tool's declared parameters, so
    it is exactly as constrained as a native call. One invalid call, an unparseable reply, or more than
    ``_TEXT_TOOL_OUTSIDE_CHARS`` of text around the blocks recovers nothing: the reply still reaches the caller's contract
    validation instead of running a guessed call."""
    if not isinstance(content, str) or "<tool_call>" not in content:
        return []
    known = _spec_parameters(tool_specs)
    if not _TEXT_TOOL_CALL_RE.sub("", content).strip():
        bodies = _TEXT_TOOL_CALL_RE.findall(content)
        names = [body.split("<arg_key>", 1)[0].strip() for body in bodies]
        if all(name in known for name in names):
            return [{"id": f"text-call-{index}", "type": "function",
                     "function": {"name": name, "arguments": json.dumps(_text_call_arguments(body))}}
                    for index, (name, body) in enumerate(zip(names, bodies))]

    def accepted(name: str, arguments: Mapping[str, Any]) -> bool:
        allowed = known.get(name)
        return name in known and (allowed is None or set(arguments) <= allowed)

    blocks = list(_TEXT_TOOL_BLOCK_RE.finditer(content))
    if blocks:
        if len(_TEXT_TOOL_BLOCK_RE.sub("", content).strip()) > _TEXT_TOOL_OUTSIDE_CHARS:
            return []
        parsed = [(match.group("name"), _text_call_arguments(match.group("args"))) for match in blocks]
        if not all(accepted(name, arguments) for name, arguments in parsed):
            return []
        return [{"id": f"text-call-garbled-{index}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(arguments)}}
                for index, (name, arguments) in enumerate(parsed)]
    head = re.match(r"\s*<tool_call>\s*([A-Za-z_]\w*)\(", content)
    python_call = _python_style_call(content, known.get(head.group(1)) if head else None)
    if python_call is not None and accepted(*python_call):
        name, arguments = python_call
        return [{"id": "text-call-python-0", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(arguments)}}]
    return []


class EmptyLLMResponseError(RuntimeError):
    """The provider returned no assistant content after a successful request."""

    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


def _is_anthropic_messages_style(api_style: str) -> bool:
    return api_style in _ANTHROPIC_MESSAGES_STYLES


@dataclass(frozen=True)
class RequestOptions:
    """How the client sends one request. These are never part of the request body.

    ``timeout`` replaces the client's timeout for this request, in seconds. It is httpx's read timeout (the longest wait
    between bytes); replies are not streamed, so it bounds the wait for the reply."""

    timeout: float | None = None


def _round_options(round_timeout: float | None, ready: bool) -> tuple[RequestOptions, ...]:
    """The positional ``options`` argument of one round request; empty when the client's defaults apply."""
    return (RequestOptions(timeout=round_timeout),) if ready and round_timeout else ()


class _ChatLoop:
    """Chat Completions: ``tool_calls`` on the assistant message, ``role: tool`` results, textual-call recovery."""

    def __init__(self, llm: LLMClient, client: ProviderClient, messages: Sequence[ChatMessage],
                 tool_specs: list[dict[str, Any]], request_kwargs: Mapping[str, Any], client_key: str | None,
                 round_timeout: float | None = None) -> None:
        self.llm, self.client, self.tool_specs = llm, client, tool_specs
        self.request_kwargs, self.client_key = request_kwargs, client_key
        self.round_timeout = round_timeout
        self.conversation: list[ChatMessage] = list(messages)
        self.repair_turns = 0
        self._message: Mapping[str, Any] = {}

    async def send(self, kwargs: Mapping[str, Any], remaining: int | None, ready: bool) -> Any:
        request_messages = list(self.conversation)
        if remaining is not None:
            request_messages.append({"role": "user", "content": budget_notice(remaining, ready)})
        return await self.llm._with_retries(
            lambda: self.client.chat_completions(
                *_round_options(self.round_timeout, ready),
                messages=request_messages, tools=self.tool_specs, **kwargs),
            request_details={
                "endpoint": "/chat/completions",
                "messages": request_messages,
                "tools": self.tool_specs,
                "settings": kwargs,
            },
            client_key=self.client_key,
        )

    def interpret(self, response: Any) -> Reply:
        message = chat_message(response)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            tool_calls = recover_textual_tool_calls(message.get("content"), self.tool_specs)
            if tool_calls:
                garbled = str(tool_calls[0].get("id", "")).startswith("text-call-garbled")
                outcomes.note_degradation("garbled_textual_tool_call_recovered" if garbled else "textual_tool_call_recovered")
                message = {**message, "content": None}
        if not tool_calls:
            content = message.get("content")
            if self.repair_turns < _TEXT_TOOL_REPAIR_TURNS and isinstance(content, str) and "<tool_call>" in content:
                # A textual call that could not be recovered safely. A corrective turn inside this conversation
                # (append-only, so the cached prefix is reused) costs far less than discarding the invocation.
                self.repair_turns += 1
                outcomes.note_degradation("textual_tool_call_repair_turn")
                self.conversation.append({"role": "assistant", "content": content[:_TEXT_TOOL_ECHO_CHARS]})
                self.conversation.append({"role": "user", "content": _TEXT_TOOL_REPAIR_NOTICE})
                return Reply("", retry=True)
            return Reply(content or "")
        self._message = message
        return Reply(message.get("content") or "", [
            ToolCall(call.get("id"), chat_call_name(call),
                     safe_json_loads(chat_call_arguments(call)), call)
            for call in tool_calls
        ])

    def reject_reply(self) -> None:
        pass

    def append_round(self, reply: Reply, outputs: Sequence[str]) -> None:
        self.conversation.append({
            "role": "assistant",
            "content": self._message.get("content"),
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": chat_call_arguments(call.raw)},
                }
                for call in reply.calls
            ],
        })
        for call, output in zip(reply.calls, outputs):
            self.conversation.append({"role": "tool", "tool_call_id": call.id, "content": output})

    def append_feedback(self, reply: Reply, message: str) -> None:
        self.conversation.append({"role": "assistant", "content": reply.text})
        self.conversation.append({"role": "user", "content": message})

    def append_user(self, message: str) -> None:
        self.conversation.append({"role": "user", "content": message})

    async def finalize(self, notice: str) -> tuple[str, Any]:
        final_messages = [*self.conversation, {"role": "user", "content": notice}]
        finalize_kwargs = {key: value for key, value in self.request_kwargs.items() if key != "parallel_tool_calls"}
        response = await self.llm._final_request(
            lambda tool_fields: self.llm._with_retries(
                lambda: self.client.chat_completions(messages=final_messages, **tool_fields, **finalize_kwargs),
                request_details={"endpoint": "/chat/completions", "messages": final_messages, **tool_fields,
                                 "settings": finalize_kwargs},
                client_key=self.client_key,
            ),
            {"tools": self.tool_specs, "tool_choice": "none"},
        )
        return chat_message(response).get("content") or "", response


class _AnthropicLoop:
    """Anthropic Messages: content blocks (thinking blocks go back verbatim), separate system prompt.

    Each request is built from a copy of the conversation: a ``cache_control`` breakpoint on its last block (it moves
    every round; with the system prompt's and the first prompt's that is 3 of the 4 allowed) and, in an evidence round,
    the per-turn budget message as a text block of the last user message. Neither is stored in the conversation."""

    def __init__(self, llm: LLMClient, client: ProviderClient, system_prompt: Any, messages: Sequence[Mapping[str, Any]],
                 tool_specs: list[dict[str, Any]], request_kwargs: Mapping[str, Any], client_key: str | None,
                 round_timeout: float | None = None) -> None:
        self.llm, self.client, self.system_prompt, self.tool_specs = llm, client, system_prompt, tool_specs
        self.request_kwargs, self.client_key = request_kwargs, client_key
        self.round_timeout = round_timeout
        self.conversation: list[dict[str, Any]] = list(messages)
        self._content: Any = None

    def _request_messages(self, notice: str | None) -> list[dict[str, Any]]:
        messages = list(self.conversation)
        if not messages:
            return messages
        last = messages[-1]
        content = last.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) and content else list(content or [])
        blocks = [dict(block) if isinstance(block, Mapping) else block for block in blocks]
        existing = sum(
            1 for block in (*(self.system_prompt if isinstance(self.system_prompt, list) else ()),
                            *(b for m in messages[:-1] if isinstance(m.get("content"), list) for b in m["content"]),
                            *blocks)
            if isinstance(block, Mapping) and "cache_control" in block
        )
        tail = blocks[-1] if blocks else None
        if (isinstance(tail, dict) and tail.get("type") not in ("thinking", "redacted_thinking")
                and existing < _MAX_CACHE_BREAKPOINTS):
            tail.setdefault("cache_control", {"type": "ephemeral"})
        if notice is None:
            if blocks:
                messages[-1] = {**last, "content": blocks}
        elif last.get("role") == "user":
            messages[-1] = {**last, "content": [*blocks, {"type": "text", "text": notice}]}
        else:
            messages.append({"role": "user", "content": [{"type": "text", "text": notice}]})
        return messages

    async def send(self, kwargs: Mapping[str, Any], remaining: int | None, ready: bool) -> Any:
        messages = (
            list(self.conversation) if remaining is None else self._request_messages(budget_notice(remaining, ready))
        )
        return await self.llm._with_retries(
            lambda: self.client.messages(
                *_round_options(self.round_timeout, ready),
                system=self.system_prompt, messages=messages, tools=self.tool_specs, **kwargs,
            ),
            request_details={
                "endpoint": "/messages",
                "system": self.system_prompt,
                "messages": messages,
                "tools": self.tool_specs,
                "settings": kwargs,
            },
            client_key=self.client_key,
        )

    def interpret(self, response: Any) -> Reply:
        self._content = response.get("content")
        calls = []
        for block in self._content or []:
            if not isinstance(block, Mapping) or block.get("type") != "tool_use":
                continue
            arguments = block.get("input", {})
            if isinstance(arguments, Mapping):
                parsed = dict(arguments)
            else:
                parsed = safe_json_loads(arguments if isinstance(arguments, str) else json.dumps(arguments))
            calls.append(ToolCall(block.get("id"), str(block.get("name", "")), parsed, block))
        return Reply(anthropic_text(response), calls)

    def reject_reply(self) -> None:
        pass

    def append_round(self, reply: Reply, outputs: Sequence[str]) -> None:
        # Raw content blocks (including thinking signatures) go back verbatim.
        self.conversation.append({"role": "assistant", "content": self._content})
        self.conversation.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": output}
            for call, output in zip(reply.calls, outputs)
        ]})

    def append_feedback(self, reply: Reply, message: str) -> None:
        # The raw content blocks (thinking signatures included) go back verbatim, then the correction.
        self.conversation.append({"role": "assistant", "content": self._content})
        self.conversation.append({"role": "user", "content": message})

    def append_user(self, message: str) -> None:
        # Into the last user message (after its tool results), so roles keep alternating and no cached block changes.
        last = self.conversation[-1] if self.conversation else None
        if last is None or last.get("role") != "user":
            self.conversation.append({"role": "user", "content": message})
            return
        content = last.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) and content else list(content or [])
        self.conversation[-1] = {**last, "content": [*blocks, {"type": "text", "text": message}]}

    async def finalize(self, notice: str) -> tuple[str, Any]:
        final_messages = [*self._request_messages(None), {"role": "user", "content": notice}]
        finalize_kwargs = dict(self.request_kwargs)
        response = await self.llm._final_request(
            lambda tool_fields: self.llm._with_retries(
                lambda: self.client.messages(
                    system=self.system_prompt, messages=final_messages, **tool_fields, **finalize_kwargs,
                ),
                request_details={
                    "endpoint": "/messages",
                    "system": self.system_prompt,
                    "messages": final_messages,
                    **tool_fields,
                    "settings": finalize_kwargs,
                },
                client_key=self.client_key,
            ),
            {"tools": self.tool_specs, "tool_choice": {"type": "none"}},
        )
        return anthropic_text(response), response


class _ResponsesLoop:
    """Responses API: continuation by ``previous_response_id``; only the pending ``function_call_output`` items are sent."""

    def __init__(self, llm: LLMClient, client: ProviderClient, messages: Sequence[ChatMessage],
                 tool_specs: list[dict[str, Any]], request_kwargs: Mapping[str, Any], client_key: str | None,
                 round_timeout: float | None = None) -> None:
        self.llm, self.client, self.tool_specs = llm, client, tool_specs
        self.request_kwargs, self.client_key = request_kwargs, client_key
        self.round_timeout = round_timeout
        self.pending: list[Any] = list(messages)
        self.previous_id: str | None = None
        self._request_previous_id: str | None = None

    async def send(self, kwargs: Mapping[str, Any], remaining: int | None, ready: bool) -> Any:
        call_kwargs = dict(kwargs)
        if self.previous_id:
            call_kwargs["previous_response_id"] = self.previous_id
        request_input = list(self.pending)
        if remaining is not None:
            request_input.append({"role": "user", "content": budget_notice(remaining, ready)})
        self._request_previous_id = self.previous_id
        response = await self.llm._with_retries(
            lambda: self.client.responses(
                *_round_options(self.round_timeout, ready),
                input=request_input, tools=self.tool_specs, **call_kwargs),
            request_details={
                "endpoint": "/responses",
                "input": request_input,
                "tools": self.tool_specs,
                "settings": call_kwargs,
            },
            client_key=self.client_key,
        )
        self.previous_id = response.get("id")
        return response

    def interpret(self, response: Any) -> Reply:
        items = [
            item for item in response.get("output") or []
            if isinstance(item, Mapping) and item.get("type") == "function_call"
        ]
        if not items:
            return Reply(responses_text(response))
        return Reply(responses_text(response), [
            ToolCall(item.get("call_id"), str(item.get("name", "")), safe_json_loads(item.get("arguments")), item)
            for item in items
        ])

    def reject_reply(self) -> None:
        # Ask again from the same point (the same pending input).
        self.previous_id = self._request_previous_id

    def append_round(self, reply: Reply, outputs: Sequence[str]) -> None:
        self.pending = [
            {"type": "function_call_output", "call_id": call.id, "output": output}
            for call, output in zip(reply.calls, outputs)
        ]

    def append_feedback(self, reply: Reply, message: str) -> None:
        # The answer is already in the server-side conversation (``previous_id``): only the correction is sent next.
        self.pending = [{"role": "user", "content": message}]

    def append_user(self, message: str) -> None:
        # Sent with whatever is pending: the function call outputs of the last response, or the first prompt.
        self.pending = [*self.pending, {"role": "user", "content": message}]

    async def finalize(self, notice: str) -> tuple[str, Any]:
        # The pending outputs MUST be included: continuing via previous_response_id while the last response has
        # function_calls without matching outputs is rejected by the API.
        final_input = [*self.pending, {"role": "user", "content": notice}]
        finalize_kwargs = {key: value for key, value in self.request_kwargs.items() if key != "parallel_tool_calls"}
        response = await self.llm._final_request(
            lambda tool_fields: self.llm._with_retries(
                lambda: self.client.responses(
                    input=final_input, previous_response_id=self.previous_id, **tool_fields, **finalize_kwargs,
                ),
                request_details={
                    "endpoint": "/responses",
                    "input": final_input,
                    "previous_response_id": self.previous_id,
                    **tool_fields,
                    "settings": finalize_kwargs,
                },
                client_key=self.client_key,
            ),
            {"tools": self.tool_specs, "tool_choice": "none"},
        )
        return responses_text(response), response
