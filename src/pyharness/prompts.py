"""Task templates from one host-supplied JSON file or mapping, so budgets live in configuration, not agent code."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Marks the end of the prompt prefix that is identical across calls of one conversation (every retry and
# tool round). Anthropic gets an explicit cache breakpoint there; other
# providers see the same bytes without the marker, which keeps their automatic prefix cache intact.
CACHE_BREAKPOINT = "<<CACHE_BREAKPOINT>>"


class PromptCatalog:
    """One host's tasks: ``{name: {system, template, tier, version, model_settings}}``. Read once per instance."""

    def __init__(self, source: str | Path | Mapping[str, Any]) -> None:
        self._source = source
        self._tasks: dict[str, dict[str, Any]] | None = None

    def _read(self) -> dict[str, dict[str, Any]]:
        if self._tasks is None:
            if isinstance(self._source, Mapping):
                self._tasks = copy.deepcopy(dict(self._source))
            else:
                self._tasks = json.loads(Path(self._source).read_text(encoding="utf-8"))
        return self._tasks

    def load(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(self._read())

    def task_settings(self, task_name: str) -> dict[str, Any]:
        """The task's ``model_settings`` (a copy)."""
        return copy.deepcopy(self._read()[task_name].get("model_settings", {}))

    def context_budget(self, task_name: str) -> dict[str, Any]:
        """The task's ``model_settings.context_budget`` (list caps and tool-output limits), or ``{}``."""
        budget = (self._read().get(task_name) or {}).get("model_settings", {}).get("context_budget")
        return dict(budget) if isinstance(budget, dict) else {}
