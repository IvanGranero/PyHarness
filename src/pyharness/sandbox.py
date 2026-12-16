"""An operating-system sandbox for commands, built on bubblewrap (``bwrap``) on Linux.

A sandboxed command sees an allow-list of the file system: the system programs (read-only), the read roots (read-only),
the write roots (read-write), a private ``/tmp``, and (read-only) the Python installation and virtual environment of the
interpreter that runs the host, so ``python`` in a command is that interpreter with its packages. The rest of the user's
home, other projects and credentials are not mounted, so they cannot be read, changed or deleted. The environment is
rebuilt, so variables of the host process (API keys among them) do not reach the command. There is no network unless
``detect`` is called with ``network=True``.

``Sandbox.detect`` probes once whether this system can build that view. When it cannot (no ``bwrap``, user namespaces
disabled, not Linux) the sandbox says so in ``reason`` and ``available`` is false. Nothing here falls back to running a
command unprotected: the caller decides, and ``tools.workspace`` then declares effects that make a session ask the user
before every command.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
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
_PATH = "/usr/local/bin:/usr/bin:/bin"
# Python must not try to write byte code next to read-only sources.
_ENVIRONMENT = {"PATH": _PATH, "HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUTF8": "1"}
_PYTHON_BIN = "/run/pyharness/bin"  # holds ``python`` where the interpreter's own directory only has ``python3``
# Name resolution and certificate authorities, for a sandbox with network. Private keys under /etc/ssl stay out.
_NETWORK_FILES = ("/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf", "/etc/ssl/certs", "/etc/ssl/openssl.cnf",
                  "/etc/ca-certificates", "/etc/pki/tls/certs", "/etc/pki/ca-trust")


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


def _exposes_home(path: Path) -> bool:
    home = Path.home().resolve()
    return any(candidate == home or candidate in home.parents for candidate in (path, path.resolve()))


def _is_installation(prefix: Path) -> bool:
    """Whether ``prefix`` is a Python installation or virtual environment, not just a directory with an interpreter in it
    (``~/.local`` has a ``bin/python`` link but also holds keyrings and application data)."""
    return (prefix / "pyvenv.cfg").is_file() or any(prefix.glob("lib*/python*/os.py"))


@dataclass(frozen=True)
class _Python:
    path: str | None = None  # the interpreter, at the same path inside and outside the sandbox
    mounts: tuple[Path, ...] = ()  # read-only
    links: tuple[tuple[str, Path], ...] = ()  # (target, link): links of the chain that no mount brings along
    venv: str | None = None


def _python(interpreter: str | Path) -> _Python:
    """What the sandbox needs so that ``interpreter`` runs in it. Nothing when that would expose the home directory or
    the installation cannot be recognised; commands then get the system's ``python3``."""
    path = Path(os.path.abspath(interpreter))  # not resolved: a virtual environment is found through its own path
    system = [Path(directory) for directory in ("/usr", *_SYSTEM_DIRECTORIES)]
    mounts: list[Path] = []
    links: list[tuple[str, Path]] = []

    def covered(candidate: Path) -> bool:
        return any(candidate == mount or mount in candidate.parents for mount in (*system, *mounts))

    venv = next((directory for directory in (path.parent, path.parent.parent)
                 if (directory / "pyvenv.cfg").is_file()), None)
    if venv is not None and not covered(venv):
        if _exposes_home(venv):
            return _Python()
        mounts.append(venv)

    hop, seen = path, set()
    while hop not in seen:
        seen.add(hop)
        prefix = hop.parent.parent if hop.parent.name == "bin" else hop.parent
        if not covered(hop):
            if _is_installation(prefix) and not _exposes_home(prefix):
                mounts.append(prefix)
            elif hop.is_symlink():
                links.append((os.readlink(hop), hop))
            else:
                return _Python()
        if not hop.is_symlink():
            break
        hop = Path(os.path.normpath(hop.parent / os.readlink(hop)))

    real = path.resolve()  # differs from the last hop when a directory on the way is itself a link
    prefix = real.parent.parent if real.parent.name == "bin" else real.parent
    if not covered(real):
        if not _is_installation(prefix) or _exposes_home(prefix):
            return _Python()
        mounts.append(prefix)
    return _Python(str(path), tuple(mounts), tuple(links), str(venv) if venv else None)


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
    network: bool = False
    python: str | None = None  # the interpreter commands get as ``python``
    python_mounts: tuple[Path, ...] = ()
    python_links: tuple[tuple[str, Path], ...] = ()
    venv: str | None = None

    @classmethod
    def detect(cls, read_roots: Iterable[str | Path] = (), write_roots: Iterable[str | Path] = (), *,
               python: str | Path | bool | None = None, network: bool = False) -> Sandbox:
        """The sandbox for these directories, if this system offers one. A root that is or contains the home directory
        is refused.

        ``python`` is the interpreter commands get, with its installation and virtual environment mounted read-only: by
        default the one running this process; ``False`` for none. ``network=True`` shares the host's network, the local
        services on it included."""
        read, write = _roots(read_roots), _roots(write_roots)
        interpreter: str | None = None
        if python is None or python is True:
            if Path(sys.executable or "").name.lower().startswith(("python", "pypy")):  # not an embedding application
                interpreter = sys.executable
        elif python is not False:
            if not Path(python).is_file():
                raise FileNotFoundError(python)
            interpreter = os.path.abspath(python)
        bwrap = shutil.which("bwrap") if os.name == "posix" else None
        reason = "bwrap (bubblewrap) is not installed" if bwrap is None else _probe(bwrap)
        if reason:
            return cls(read, write, None, reason, python=interpreter)
        found = _python(interpreter) if interpreter else _Python()
        return cls(read, write, bwrap, "", network, found.path, found.mounts, found.links, found.venv)

    @classmethod
    def none(cls, reason: str = "no sandbox was requested") -> Sandbox:
        return cls(reason=reason, python=sys.executable or None)

    @property
    def available(self) -> bool:
        return self.bwrap is not None

    @property
    def python_path(self) -> str:
        """What a tool puts in ``argv[0]`` to run Python, with or without a sandbox."""
        return self.python or ("python" if os.name == "nt" else "python3")

    def command(self, argv: Sequence[str], cwd: str | Path) -> list[str]:
        """``argv`` wrapped so that it runs inside the sandbox, starting in ``cwd``."""
        if self.bwrap is None:
            raise RuntimeError(f"There is no sandbox on this system: {self.reason}")
        arguments = _base_arguments(self.bwrap)
        if self.network:
            arguments.append("--share-net")
            for path in _NETWORK_FILES:
                arguments += ["--ro-bind-try", path, path]
        # Mounted after /tmp so that a root under /tmp stays visible; writable roots last so they win where they nest.
        for mount in self.python_mounts:
            arguments += ["--ro-bind", str(mount), str(mount)]
        for root in self.read_roots:
            arguments += ["--ro-bind", str(root), str(root)]
        for root in self.write_roots:
            arguments += ["--bind", str(root), str(root)]
        for target, link in self.python_links:
            if not any(root in link.parents for root in (*self.read_roots, *self.write_roots)):
                arguments += ["--symlink", target, str(link)]
        if self.python:
            arguments += ["--symlink", self.python, f"{_PYTHON_BIN}/python",
                          "--symlink", self.python, f"{_PYTHON_BIN}/python3"]
        return [*arguments, "--chdir", str(Path(cwd).resolve()), "--", *argv]

    def process_options(self) -> dict:
        """Keyword arguments for starting a sandboxed command: a rebuilt environment and resource limits."""
        environment = dict(_ENVIRONMENT)
        if self.python:
            directory = str(Path(self.python).parent)
            first = [] if directory in _PATH.split(":") else [directory]
            environment["PATH"] = ":".join([*first, _PYTHON_BIN, _PATH])
        if self.venv:
            environment["VIRTUAL_ENV"] = self.venv
        return {"env": environment, "preexec_fn": _limit_resources}
