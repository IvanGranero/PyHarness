"""Structured application events shared by headless and interactive frontends.

This is the single event schema every producer (scan progress, exploit
progress, discovery tool calls, the agent-loop retry stream) emits directly.
Earlier revisions had each domain define its own event type
(``ProgressEvent``, ``ExploitProgress``'s payloads, ``AgentEvent``) with an
adapter converting it to ``AppEvent`` at the boundary; those conversions are
gone -- producers build ``AppEvent`` themselves, so a TUI, GUI, or audit-log
sink gets one shape to render regardless of which phase emitted it.
"""

from dataclasses import dataclass, field
from enum import Enum
import logging
import time
from typing import Any, Mapping, NamedTuple, Protocol

logger = logging.getLogger(__name__)


class EventKind(str, Enum):
    """Lifecycle categories emitted by application phases."""

    MESSAGE = "message"
    LOG = "log"
    PHASE_STARTED = "phase_started"
    PHASE_UPDATED = "phase_updated"
    TARGET_STARTED = "target_started"
    TARGET_FINISHED = "target_finished"
    TOOL_CALL = "tool_call"
    RESULT = "result"
    RETRY = "retry"
    FINDING = "finding"
    ERROR = "error"
    COMPLETE = "complete"
    CANCELLED = "cancelled"


class Level(str, Enum):
    """Severity for renderers that want to color or filter by it."""

    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class Progress(NamedTuple):
    """Structured (current, total) pair, for anything that wants a progress bar
    instead of re-parsing ``"12/50"`` out of a message string."""

    completed: int
    total: int

    @property
    def percent(self) -> float:
        return (self.completed / self.total * 100) if self.total else 0.0


@dataclass(frozen=True)
class AppEvent:
    """Immutable state change suitable for logs, state stores, or UI widgets."""

    phase: str
    target: str = ""
    message: str = ""
    kind: EventKind = EventKind.MESSAGE
    status: str | None = None
    completed: int | None = None
    total: int | None = None
    payload: Mapping[str, Any] = field(default_factory=dict)
    level: Level = Level.INFO
    run_id: str = ""
    ts: float = field(default_factory=time.monotonic)

    @property
    def progress(self) -> Progress | None:
        """Structured projection of completed/total, for a progress-bar renderer."""
        if self.completed is None and self.total is None:
            return None
        return Progress(self.completed or 0, self.total or 0)

    @property
    def data(self) -> Mapping[str, Any]:
        """Alias for ``payload`` -- the structured payload a richer renderer
        (TUI table row, GUI panel, JSON audit log) can project beyond ``message``."""
        return self.payload


class EventSink(Protocol):
    """Synchronous event consumer contract used by application phases."""

    def emit(self, event: AppEvent) -> None:
        ...


