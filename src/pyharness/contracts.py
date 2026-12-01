"""Contract-checked model output (domain-neutral).

An agent asks a model for a JSON object that must match a Pydantic contract. ``parse_object`` validates it at the
boundary; ``ContractAgent`` adds the standard recovery: one tool-free repair call (``repair_task``) for a response that
has recoverable content, and ``retry_notice`` for a precise instruction on a full retry. Domains subclass
``ContractAgent`` and bring their own contracts and prompts.
"""

import json
import logging
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import BaseModel, ValidationError

from pyharness.runtime import AgentRuntime
from pyharness import outcomes
from pyharness.tool_history import build_tool_history

logger = logging.getLogger(__name__)

REPAIR_INPUT_CHARS = 24000


def error_fields(error: ValidationError) -> str:
    return ", ".join(dict.fromkeys(".".join(str(part) for part in item.get("loc", ())) or "item" for item in error.errors()))


def parse_object(value: Any, model: type[BaseModel]) -> BaseModel:
    """Validate a decoded LLM object and reject arrays/scalars at the boundary."""
    if not isinstance(value, dict):
        raise ValueError(f"response_contract_invalid: expected JSON object, got {type(value).__name__}")
    try:
        return model.model_validate(value)
    except ValidationError as exc:
        fields = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error.get("loc", ())) or "response"
            if location not in fields:
                fields.append(location)
        field_text = ", ".join(fields[:6])
        if len(fields) > 6:
            field_text += ", ..."
        raise ValueError(f"response_contract_invalid: missing or invalid fields: {field_text}") from None


def retry_notice(next_attempt: int, tools_enabled: bool, error: str, contract: str, extra: str = "") -> str:
    """Retry instruction that names the actual failure and matches whether tools are available."""
    tools = (
        "Evidence from earlier attempts is already in the conversation; call a read-only tool only for a fact "
        "that is still missing."
        if tools_enabled else "Do not call tools; answer from the evidence already supplied."
    )
    return (
        f"RETRY {next_attempt}: Your previous response failed contract validation: {error}. "
        f"Return one complete JSON object matching every required {contract} field and correct exactly those "
        f"problems. {tools} {extra}"
    ).strip()


class ContractAgent:
    _CARRIED_CALLS = 24
    _CARRIED_OUTPUT_CHARS = 4000
    # prompts.json task that reformats an invalid response (schema + errors + previous output in, JSON out).
    repair_task = "contract_repair"

    def __init__(
        self,
        runtime: AgentRuntime,
        extract_json: Callable[[str], Mapping[str, Any]],
    ) -> None:
        self._runtime = runtime
        self._extract_json = extract_json

    def _carried_tool_history(self, trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Executed tool calls of earlier attempts, as history the next attempt does not have to repeat."""
        calls = []
        for record in trace[-self._CARRIED_CALLS:]:
            if not record.get("executed", True):
                continue
            raw = str(record.get("output", ""))
            try:
                parsed = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                parsed = None
            result = parsed if isinstance(parsed, dict) else {"output": raw}
            if len(json.dumps(result, ensure_ascii=False)) > self._CARRIED_OUTPUT_CHARS:
                result = {"output": raw[: self._CARRIED_OUTPUT_CHARS], "truncated": True}
            calls.append((str(record.get("name", "")), dict(record.get("arguments") or {}), result))
        if not calls:
            return []
        return build_tool_history(
            calls,
            id_prefix="carried",
        )

    @staticmethod
    def _is_repairable(error: str, response_text: str) -> bool:
        """True when the response holds a JSON object worth reformatting: one that failed contract validation, or one the
        parser could not read.

        False when there is no object at all (prose, a pseudo-tool-call, nothing): the repair call sees only that text,
        so it would invent an answer without the evidence; the caller's full retry keeps the tool history instead.
        False also for the parser's truncation diagnosis, which has its own recovery at the LLM-client layer."""
        if error.startswith("empty_response") or "truncated" in error or "{" not in (response_text or ""):
            return False
        return error.startswith("response_contract_invalid") or any(
            marker in error for marker in ("No '{' found", "Could not find a valid JSON", "must be a JSON object")
        )

    async def _repair(
        self, response_text: str, model: type, context_id: str, error: str,
        finalize: Callable[[Any], Any], original: ValueError,
    ) -> Any:
        try:
            repaired = await self._runtime.execute(
                task_name=self.repair_task,
                context_id=f"{context_id}-repair",
                kwargs={
                    "schema": json.dumps(model.model_json_schema(), separators=(",", ":")),
                    "errors": error,
                    "previous_output": response_text[:REPAIR_INPUT_CHARS],
                },
                enable_tools=False,
            )
            result = parse_object(finalize(self._extract_json(repaired)), model)
        except Exception as failure:  # noqa: BLE001 - the original error is what the retry loop must see
            logger.warning("Contract repair for '%s' failed (%s); falling back to a full retry.", context_id, failure)
            raise original from None
        outcomes.note_degradation("contract_repaired")
        return result

    async def _parse_or_repair(
        self,
        response_text: str,
        model: type,
        context_id: str,
        finalize: Callable[[Any], Any] | None = None,
    ) -> Any:
        """Validate a response; one that holds an unusable JSON object gets one tool-free repair call.

        A response without any object, an empty one and a truncated one are not repaired (see ``_is_repairable``); a
        failed repair surfaces the original error so the caller's full retry proceeds as before."""
        finalize = finalize or (lambda value: value)
        try:
            value = self._extract_json(response_text)
            return parse_object(finalize(value), model)
        except ValueError as original:
            error = str(original)
            if not self._is_repairable(error, response_text) or outcomes.truncated():
                raise
            return await self._repair(response_text, model, context_id, error, finalize, original)
