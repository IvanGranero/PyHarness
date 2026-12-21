"""What a run reports while it works, and the handle a host uses to follow or await it.

An ``AgentRun`` is an async context manager, an async iterator of ``AgentEvent`` and an awaitable result. The run is its
own task on the caller's loop and never waits for the consumer: events are buffered from the start, consecutive text
deltas are merged, and the stream ends with exactly one terminal event (``done``, ``error`` or ``cancelled``). Leaving
the ``async with`` block cancels an unfinished run and waits for its cleanup; ``break`` only stops listening.

Code that runs inside a run (a provider retrying a request, a tool) reports through ``emit``, which does nothing when no
run is active. It may be called from an async handler or from a sync one (which runs in a worker thread). A nested
``Session`` reports to its own ``AgentRun``; a tool that wants those events in the enclosing run re-emits them.
"""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

# turn_start, text, tool_start, tool_end, tool_unavailable, approval_request, approval, usage, usage_unknown, retry, compaction, answer_rejected,
# answer_validator_error, steering, finish_requested, then one terminal kind.
TERMINAL_EVENTS = frozenset({"done", "error", "cancelled"})


@dataclass(frozen=True)
class AgentEvent:
    kind: str
    data: Mapping[str, Any] = field(default_factory=dict)


_sink: ContextVar[Callable[[AgentEvent], None] | None] = ContextVar("pyharness_event_sink", default=None)


def emit(kind: str, **data: Any) -> None:
    """Report one event to the active run, if any."""
    sink = _sink.get()
    if sink is not None:
        sink(AgentEvent(kind, data))


class AgentRun:
    """One running conversation turn. Create it inside a running event loop."""

    def __init__(self, operation: Callable[[], Awaitable[Any]], steering: Any = None) -> None:
        self._steering = steering  # a ``tool_loop.Steering``, when the run can be steered
        self._loop = asyncio.get_running_loop()
        self._thread = threading.get_ident()
        self._events: deque[AgentEvent] = deque()
        self._changed = asyncio.Event()
        self._closed = False
        self._task = self._loop.create_task(self._execute(operation))
        self._task.add_done_callback(self._finished)

    def _push(self, event: AgentEvent) -> None:
        if self._closed:
            return
        if event.kind == "text" and self._events and self._events[-1].kind == "text":
            previous = self._events.pop()
            event = AgentEvent("text", {"text": previous.data["text"] + event.data["text"]})
        self._events.append(event)
        self._changed.set()

    def _close(self, event: AgentEvent) -> None:
        if not self._closed:
            self._push(event)
            self._closed = True

    def _receive(self, event: AgentEvent) -> None:
        """The sink: events from a worker thread are handed to the run's loop, which owns the buffer."""
        if threading.get_ident() == self._thread:
            self._push(event)
        else:
            with suppress(RuntimeError):  # the loop is closed: nobody is listening
                self._loop.call_soon_threadsafe(self._push, event)

    async def _execute(self, operation: Callable[[], Awaitable[Any]]) -> Any:
        token = _sink.set(self._receive)
        try:
            result = await operation()
        except asyncio.CancelledError:
            self._close(AgentEvent("cancelled"))
            raise
        except BaseException as exc:
            self._close(AgentEvent("error", {"error": f"{type(exc).__name__}: {exc}", "exception": exc}))
            raise
        else:
            self._close(AgentEvent("done", {"result": result}))
            return result
        finally:
            _sink.reset(token)

    def steer(self, text: str) -> Any:
        """Send the running turn a message from the user; it is added before the next model request. Returns the
        ``SteeringMessage``, whose ``status`` says whether it was delivered. Call it on the run's event loop."""
        if self._steering is None:
            raise RuntimeError("This run cannot be steered")
        return self._steering.put(text)

    def finish(self, notice: str | None = None) -> bool:
        """Ask the running turn to stop calling tools and give its final answer from the results so far (the tool-free
        request a limit ends with). Calls already running finish first; ``cancel`` is the way to end without an answer.
        ``notice`` replaces the instruction sent with that request. Returns whether the request was taken (``False``
        once the turn has ended). Call it on the run's event loop."""
        if self._steering is None:
            raise RuntimeError("This run cannot be finished early")
        if self._task.done() or self._closed:
            return False
        self._steering.request_finish(notice)
        return True

    def _finished(self, task: asyncio.Task) -> None:
        if self._steering is not None:
            self._steering.close("cancelled" if task.cancelled() else "the turn ended")
        if task.cancelled():
            self._close(AgentEvent("cancelled"))  # cancelled before it started
        elif task.exception() is not None:
            pass  # already reported as the terminal event; a host that only listens must not get a "never retrieved" log
        self._changed.set()

    def cancel(self) -> None:
        """End the turn without an answer. Safe from any thread: off the run's loop thread the request is handed to the
        loop, which a bare ``Task.cancel`` would not wake."""
        if threading.get_ident() == self._thread:
            self._task.cancel()
        else:
            with suppress(RuntimeError):  # the loop is closed: the turn is over
                self._loop.call_soon_threadsafe(self._task.cancel)

    def done(self) -> bool:
        return self._task.done()

    def __await__(self):
        return self._task.__await__()

    def __aiter__(self) -> "AgentRun":
        return self

    async def __anext__(self) -> AgentEvent:
        while not self._events:
            if self._closed:
                raise StopAsyncIteration
            self._changed.clear()
            await self._changed.wait()
        return self._events.popleft()

    async def __aenter__(self) -> "AgentRun":
        return self

    async def __aexit__(self, *_: Any) -> None:
        if not self._task.done():
            self._task.cancel()
        # wait() does not raise the task's outcome, and still raises if this block itself is being cancelled.
        await asyncio.wait({self._task})
        with suppress(asyncio.CancelledError):
            self._task.exception()
