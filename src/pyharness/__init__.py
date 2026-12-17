"""Embed tool-using LLM agents in your Python application.

Start with ``Session``: give it a model (``LLMClient`` for a real provider), the ``Tool`` objects the agent may use and a
``Policy``. ``load_catalog`` reads a ``models.json`` of providers, models and prices. ``pyharness.testing`` has a scripted
model for offline tests, ``pyharness.access`` and ``pyharness.tools.workspace`` the file and command tools, and
``pyharness.service`` / ``pyharness.router`` named prompt tasks over model tiers. Modules not named here are internal.
"""

__version__ = "0.1.0"

from .catalog import CatalogModel, load_catalog
from .context import Compaction
from .events import AgentEvent, AgentRun, emit
from .harness import Model, RunResult, Session, Tool, charge
from .policy import Policy
from .providers.client import LLMClient
from .tool_loop import LoopHooks, Steering, SteeringMessage
from .usage import TokenPricing

__all__ = ["AgentEvent", "AgentRun", "CatalogModel", "Compaction", "LLMClient", "LoopHooks", "Model", "Policy",
           "RunResult", "Session", "Steering", "SteeringMessage", "TokenPricing", "Tool", "__version__", "charge", "emit",
           "load_catalog"]
