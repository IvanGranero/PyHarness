"""Build provider-neutral conversation history for follow-up model requests.

A tool round that a previous run already executed can be carried into a follow-up run, so the
model reads the evidence instead of re-collecting it. Provider-specific message shapes belong
at the LLM client boundary, not in agents or history producers.

Position is part of the record: a tool record with ``after_prompt`` set (every record built here) is
placed after the follow-up run's user prompt, exactly where it would sit had the earlier run continued.
The prompt's leading bytes (the task's data) then stay identical to the earlier run's, so the provider's
prefix cache still applies. Records without it (earlier conversation turns) stay before the prompt.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

ToolCallRecord = tuple[str, dict[str, Any], dict[str, Any]]
HistoryRecord = dict[str, Any]


def build_tool_history(
    calls: Sequence[ToolCallRecord],
    *,
    id_prefix: str,
    flag: str = "carried_from_previous_round",
    extra_result_fields: Mapping[str, Any] | None = None,
) -> list[HistoryRecord]:
    """Build completed tool-call/result records without choosing a provider format."""
    history: list[HistoryRecord] = []
    for index, (name, arguments, result) in enumerate(calls, 1):
        call_id = f"{id_prefix}-{index}-{name}"
        payload = {**result, flag: True}
        if extra_result_fields:
            payload.update(extra_result_fields)
        history.extend((
            {
                "kind": "tool_call",
                "id": call_id,
                "name": name,
                "arguments": dict(arguments),
                "after_prompt": True,
            },
            {
                "kind": "tool_result",
                "id": call_id,
                "content": json.dumps(payload, ensure_ascii=False),
                "after_prompt": True,
            },
        ))
    return history


def normalize_history(history: Sequence[Mapping[str, Any]]) -> list[HistoryRecord]:
    """Normalize REPL and tool-handoff records to the internal history contract."""
    normalized: list[HistoryRecord] = []
    for entry in history:
        kind = entry.get("kind")
        if kind in {"user", "assistant"}:
            content = entry.get("text", "")
            normalized.append({"kind": "message", "role": kind, "content": content})
        elif kind == "message":
            role = entry.get("role")
            if role not in {"user", "assistant"}:
                raise ValueError(f"Unsupported history message role: {role!r}")
            normalized.append({"kind": "message", "role": role, "content": entry.get("content", "")})
        elif kind == "tool_call":
            call_id = entry.get("id", entry.get("call_id"))
            name = entry.get("name")
            arguments = entry.get("arguments")
            if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
                raise ValueError("Tool-call history requires a non-empty ID and name.")
            if not isinstance(arguments, Mapping):
                raise ValueError(f"Tool-call history arguments for {name!r} must be an object.")
            normalized.append({
                "kind": "tool_call",
                "id": call_id,
                "name": name,
                "arguments": dict(arguments),
                **({"after_prompt": True} if entry.get("after_prompt") else {}),
            })
        elif kind == "tool_result":
            call_id = entry.get("id", entry.get("call_id"))
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("Tool-result history requires a non-empty call ID.")
            content = entry.get("content", "")
            normalized.append({
                "kind": "tool_result",
                "id": call_id,
                "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                **({"after_prompt": True} if entry.get("after_prompt") else {}),
            })
        else:
            raise ValueError(f"Unknown history record kind: {kind!r}")
    return normalized
