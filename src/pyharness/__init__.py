"""A small agent harness: run caller-supplied providers and tools on the caller's event loop.

Start with ``Session``. ``pyharness.providers`` has the HTTP client (``LLMClient``, wire formats) and ``ScriptedModel``, ``pyharness.tools`` the optional
tools, ``pyharness.router`` / ``pyharness.service`` named prompt tasks over model tiers.
"""

from .events import AgentEvent, AgentRun
from .harness import Model, RunResult, Session, Tool
from .policy import Policy
from .tool_loop import LoopHooks, Steering, SteeringMessage

__all__ = ["AgentEvent", "AgentRun", "LoopHooks", "Model", "Policy", "RunResult", "Session", "Steering", "SteeringMessage",
           "Tool"]
