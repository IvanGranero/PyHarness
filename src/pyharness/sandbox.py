"""An operating-system sandbox for commands, built on bubblewrap (``bwrap``) on Linux.

A sandboxed command sees an allow-list of the file system: the system programs (read-only), the read roots (read-only),
the write roots (read-write) and a private ``/tmp``. The user's home, other projects and credentials are not mounted, so
they cannot be read, changed or deleted. There is no network and the environment is rebuilt, so variables of the host
process (API keys among them) do not reach the command.

``Sandbox.detect`` probes once whether this system can build that view. When it cannot (no ``bwrap``, user namespaces
disabled, not Linux) the sandbox says so in ``reason`` and ``available`` is false. Nothing here falls back to running a
command unprotected: the caller decides, and ``tools.workspace`` then declares effects that make a session ask the user
before every command.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

TMP_BYTES = 256 * 1024 * 1024
MAX_FILE_BYTES = 64 * 1024 * 1024  # no sandboxed command writes a file (its output included) larger than this
MAX_MEMORY_BYTES = 2 * 1024 * 1024 * 1024
_SYSTEM_DIRECTORIES = ("/bin", "/sbin", "/lib", "/lib32", "/lib64")
# What dynamic linking and the alternatives links under /usr/bin need; nothing else of /etc is visible.
_SYSTEM_FILES = ("/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d")
_ENVIRONMENT = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8"}


__all__ = ["Sandbox"]


def _base_arguments(bwrap: str) -> list[str]:
    arguments = [bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr"]
    for directory in _SYSTEM_DIRECTORIES:
        if os.path.islink(directory):
            arguments += ["--symlink", os.readlink(directory), directory]
        elif os.path.isdir(directory):
            arguments += ["--ro-bind", directory, directory]
    for path in _SYSTEM_FILES:
        arguments += ["--ro-bind-try", path, path]
    return arguments + ["--proc", "/proc", "--dev", "/dev", "--size", str(TMP_BYTES), "--tmpfs", "/tmp"]


@lru_cache(maxsize=None)
def _probe(bwrap: str) -> str:
    """Why ``bwrap`` cannot build the sandbox here; empty when it can."""
    try:
        done = subprocess.run([*_base_arguments(bwrap), "--", "/usr/bin/true"], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        return f"bwrap could not be run: {type(error).__name__}"
    if done.returncode:
        return "bwrap cannot create a sandbox here: " + done.stderr.decode("utf-8", errors="replace").strip()[:200]
    return ""


def _limit_resources() -> None:
    import resource

    for limit, value in ((resource.RLIMIT_FSIZE, MAX_FILE_BYTES), (resource.RLIMIT_AS, MAX_MEMORY_BYTES),
                         (resource.RLIMIT_CORE, 0)):
        _, hard = resource.getrlimit(limit)
        capped = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(limit, (capped, capped))


def _roots(paths: Iterable[str | Path]) -> tuple[Path, ...]:
    home = Path.home().resolve()
    roots = []
    for path in paths:
        root = Path(path).resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        if root == home or root in home.parents:
            raise ValueError(f"{root} holds the user's home directory and its credentials; share a narrower directory")
        roots.append(root)
    return tuple(roots)


@dataclass(frozen=True)
class Sandbox:
    """Where commands may read and write. Build it with ``detect``, or ``none`` for a system without isolation."""

    read_roots: tuple[Path, ...] = ()
    write_roots: tuple[Path, ...] = ()
    bwrap: str | None = None
    reason: str = "no sandbox was requested"

    @classmethod
    def detect(cls, read_roots: Iterable[str | Path] = (), write_roots: Iterable[str | Path] = ()) -> Sandbox:
        """The sandbox for these directories, if this system offers one. A root that is or contains the home directory
        is refused."""
        read, write = _roots(read_roots), _roots(write_roots)
        bwrap = shutil.which("bwrap") if os.name == "posix" else None
        if bwrap is None:
            return cls(read, write, None, "bwrap (bubblewrap) is not installed")
        reason = _probe(bwrap)
        return cls(read, write, None if reason else bwrap, reason)

    @classmethod
    def none(cls, reason: str = "no sandbox was requested") -> Sandbox:
        return cls(reason=reason)

    @property
    def available(self) -> bool:
        return self.bwrap is not None

    def command(self, argv: Sequence[str], cwd: str | Path) -> list[str]:
        """``argv`` wrapped so that it runs inside the sandbox, starting in ``cwd``."""
        if self.bwrap is None:
            raise RuntimeError(f"There is no sandbox on this system: {self.reason}")
        arguments = _base_arguments(self.bwrap)
        # Mounted after /tmp so that a root under /tmp stays visible; writable roots last so they win where they nest.
        for root in self.read_roots:
            arguments += ["--ro-bind", str(root), str(root)]
        for root in self.write_roots:
            arguments += ["--bind", str(root), str(root)]
        return [*arguments, "--chdir", str(Path(cwd).resolve()), "--", *argv]

    def process_options(self) -> dict:
        """Keyword arguments for starting a sandboxed command: a rebuilt environment and resource limits."""
        return {"env": dict(_ENVIRONMENT), "preexec_fn": _limit_resources}
