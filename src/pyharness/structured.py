"""Provider structured-output schemas generated from the agents' Pydantic contracts.

One source of truth: the contract model that validates a response is also the schema offered to the provider.
Strict schemas list every property as required and forbid extras, so keywords the providers do not support
(defaults, length and range limits) are removed; the host still enforces them when it validates the answer.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

TOOL_NAME = "structured_output"
_UNSUPPORTED = frozenset({
    "default", "title", "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "pattern", "format",
})

def _strictify(node: Any) -> Any:
    if isinstance(node, list):
        return [_strictify(item) for item in node]
    if not isinstance(node, dict):
        return node
    result: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED:
            continue
        if key in ("properties", "$defs"):
            result[key] = {name: _strictify(sub) for name, sub in value.items()}
        else:
            result[key] = _strictify(value)
    if result.get("type") == "object" or "properties" in result:
        properties = result.get("properties")
        if not properties:
            raise ValueError("free-form objects cannot be expressed as a strict schema")
        result["required"] = list(properties)
        result["additionalProperties"] = False
    return result


def strict_schema(
    model: type[BaseModel], exclude: tuple[str, ...] = (), hide_enum_values: tuple[tuple[str, str], ...] = (),
) -> dict[str, Any]:
    schema = model.model_json_schema()
    for field in exclude:
        definition, _, name = field.rpartition(".")
        owner = schema.get("$defs", {}).get(definition, {}) if definition else schema
        owner.get("properties", {}).pop(name, None)
    for definition, value in hide_enum_values:
        values = schema.get("$defs", {}).get(definition, {}).get("enum")
        if isinstance(values, list) and value in values:
            values.remove(value)
    return _strictify(schema)


class SchemaRegistry:
    """The named response schemas of one host. Each instance has its own entries and cache."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[type[BaseModel], tuple[str, ...], tuple[tuple[str, str], ...]]] = {}
        self._cache: dict[str, dict[str, Any]] = {}

    def register(
        self,
        name: str,
        model: type[BaseModel],
        exclude: tuple[str, ...] = (),
        hide_enum_values: tuple[tuple[str, str], ...] = (),
    ) -> None:
        """Make ``model`` available under ``name``.

        ``exclude`` lists host-owned fields to hide from the model (``"Definition.field"`` hides a field of a nested
        definition); ``hide_enum_values`` lists
        ``(enum definition, value)`` pairs the host accepts but the model must not be offered."""
        self._entries[name] = (model, tuple(exclude), tuple(hide_enum_values))
        self._cache.pop(name, None)

    def names(self) -> list[str]:
        return sorted(self._entries)

    def schema_for(self, name: str) -> dict[str, Any] | None:
        """A copy of the strict schema registered under ``name``, or None when unknown."""
        if name not in self._cache:
            if name not in self._entries:
                return None
            self._cache[name] = strict_schema(*self._entries[name])
        return copy.deepcopy(self._cache[name])
