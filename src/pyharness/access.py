"""Who decides what a workspace tool may do: the host, through rules and, when the rules say so, the user.

A tool describes what it is about to do as a ``Request``. The host's rules answer ``ALLOW``, ``ASK`` or ``DENY``. ``ASK``
goes to the host's ``ask`` callback; with no callback, or no answer in time, it is a refusal. An answer holds for the
life of the ``Access`` object (give each run its own): an approved or refused file, directory or exact command is not
asked about again.

    access = Access(ask=my_prompt)                     # default rules; my_prompt(request) returns True or False
    tools = workspace_tools(repository, access=access)

A host with its own rules passes a function: ``Access(lambda request: DENY if secret(request.target) else ASK)``.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

ALLOW, ASK, DENY = "allow", "ask", "deny"


__all__ = ["ALLOW", "ASK", "DENY", "Access", "AccessDenied", "Request", "default_rules"]


@dataclass(frozen=True)
class Request:
    """``action`` is ``read``, ``write`` or ``run``. ``target`` is a resolved absolute path, or the command line.
    ``contained`` means: for read and write, the path is inside the workspace; for run, the command runs in a sandbox that
    can change nothing and has no network. ``writes`` and ``network`` say that a command runs in a sandbox which lets it
    change files, or use the network."""

    action: str
    target: str
    contained: bool
    network: bool = False
    writes: bool = False

    def describe(self) -> str:
        """One line to show the user. Show ``target`` as it is: it is what will be read, changed or run."""
        what = {"read": "Read", "write": "Change", "run": "Run"}.get(self.action, self.action)
        if self.network:
            what += " with network access"
        if self.writes:
            what += " in a sandbox that can change files"
        if not (self.contained or self.network or self.writes):
            what += " without a sandbox" if self.action == "run" else " outside the workspace"
        return f"{what}: {self.target}"


Rules = Callable[[Request], str]
Ask = Callable[[Request], "bool | Awaitable[bool]"]


def default_rules(request: Request) -> str:
    """Reading the workspace and running sandboxed commands is allowed; everything else needs the user."""
    return ALLOW if request.contained and request.action != "write" else ASK


class AccessDenied(PermissionError):
    pass


class Access:
    """The host's rules and ``ask`` callback for workspace tools; give each run its own, since answers are remembered."""

    def __init__(self, rules: Rules = default_rules, ask: Ask | None = None, *, timeout_s: float = 300.0) -> None:
        self._rules, self._ask, self.timeout_s = rules, ask, timeout_s
        self._answers: dict[tuple[str, str], bool] = {}
        self._locks: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()  # one question at a time, per event loop
        self.refused: list[tuple[Request, str]] = []  # what was refused in this run, and why

    @property
    def can_ask(self) -> bool:
        return self._ask is not None

    def permitted(self, request: Request) -> bool:
        """Whether ``request`` may go ahead without asking anyone: the rules allow it or the user already has."""
        decision = self._rules(request)
        return decision == ALLOW or (decision == ASK and self._answer(request) is True)

    async def check(self, request: Request) -> None:
        """Return when ``request`` may go ahead, asking the user if the rules say so; else raise ``AccessDenied``."""
        decision = self._rules(request)
        if decision == ALLOW:
            return
        if decision != ASK:
            self._refuse(request, "the rules forbid it")
        if self._answer(request) is None:
            if self._ask is None:
                self._refuse(request, "it needs the user's approval and there is nobody to ask")
            lock = self._locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())
            async with lock:
                if self._answer(request) is None:  # a concurrent call may have asked the same thing
                    self._answers[(request.action, request.target)] = await self._put(request)
        if not self._answer(request):
            self._refuse(request, "the user did not approve it")

    def _answer(self, request: Request) -> bool | None:
        """What the user said about this target; an answer about a directory also covers reading what is in it."""
        targets = [request.target]
        if request.action == "read":
            targets += [str(parent) for parent in Path(request.target).parents]
        return next((self._answers[request.action, target] for target in targets
                     if (request.action, target) in self._answers), None)

    async def _put(self, request: Request) -> bool:
        async def answer() -> object:
            if inspect.iscoroutinefunction(self._ask):
                return await self._ask(request)
            result = await asyncio.to_thread(self._ask, request)  # a blocking prompt must not stop the event loop
            return await result if inspect.isawaitable(result) else result

        try:
            return await asyncio.wait_for(answer(), self.timeout_s) is True
        except asyncio.TimeoutError:
            logger.warning("No answer in %.0f s, refused: %s", self.timeout_s, request.describe())
        except Exception:  # noqa: BLE001 - a broken prompt must refuse, not approve or crash the run
            logger.exception("The approval prompt failed, refused: %s", request.describe())
        return False

    def _refuse(self, request: Request, reason: str) -> None:
        self.refused.append((request, reason))
        logger.warning("Refused (%s): %s", reason, request.describe())
        raise AccessDenied(f"Not authorized, {reason}: {request.describe()}")
