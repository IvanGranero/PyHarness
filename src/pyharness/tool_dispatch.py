"""Run one host tool handler for one model-requested call, whatever wire format the call came in on."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

ToolHandler = Callable[[str, Mapping[str, Any]], "str | Awaitable[str]"]


class InvalidToolArguments(dict):
    """Marks tool-call arguments that were not a JSON object; the raw text is kept for the audit trail."""

    def __init__(self, raw: str):
        super().__init__({"invalid_json_arguments": raw[:2000]})


async def invoke_tool_handler(handler: ToolHandler, name: str, arguments: Mapping[str, Any]) -> str:
    if isinstance(arguments, InvalidToolArguments):
        # Running the handler with {} turns a malformed call into a misleading "missing arguments"
        # result and burns a budget slot; report the parse failure to the model instead.
        return json.dumps({
            "error": f"Tool '{name}' was not executed: its arguments were not a valid JSON object. "
                     "Re-issue the call with a complete JSON object.",
            "executed": False,
        })
    try:
        # Sync handlers do file and graph I/O: run them in worker threads so the calls the
        # model batches in one turn (asyncio.gather below) really overlap.
        output = await asyncio.to_thread(handler, name, arguments)
        if inspect.isawaitable(output):
            output = await output
        return output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
    except Exception as exc:
        logger.exception("Tool '%s' failed", name)
        return json.dumps({"error": f"Tool '{name}' failed: {exc}"})
