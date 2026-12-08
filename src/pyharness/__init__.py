"""A small agent harness: run caller-supplied providers and tools on the caller's event loop.

Start with ``Session``. ``pyharness.providers`` has the HTTP client (``LLMClient``, wire formats) and ``ScriptedModel``, ``pyharness.tools`` the optional
tools, ``pyharness.router`` / ``pyharness.service`` named prompt tasks over model tiers.
"""

from .events import AgentEvent, AgentRun
from .harness import Limits, Model, RunResult, Session, Tool
from .tool_loop import LoopHooks

__all__ = ["AgentEvent", "AgentRun", "Limits", "LoopHooks", "Model", "RunResult", "Session", "Tool"]
