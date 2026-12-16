"""File and command tools rooted in one directory, for Linux and Windows.

``workspace_tools(root)`` returns ``read`` and ``bash``, plus ``write`` and ``edit`` with ``write=True``: enough for an
agent to look around, compute and change files. ``workspace_read_tools(root)`` returns ``read`` and ``grep`` for an agent
that must search without running commands (no sandbox on the system, or output that has to be file content).
``bash_tool(root)`` is the command tool alone, and ``command_tool`` builds a host's own tool that runs a program the same
way (``examples/07_python_tool.py``). Nothing registers these tools by itself.

Every path argument is resolved (symlinks and ``..`` included). Without an ``access`` argument a path outside ``root``
is refused. With one (``pyharness.access.Access``) the host's rules decide every read, write and command, and may ask the
user; a session that uses it sets ``Policy(ask_for=frozenset())`` so the user is not asked twice. ``bash`` runs inside a
``pyharness.sandbox.Sandbox`` when this system offers one: the command can then do no more than the file tools, so its
effect is ``read`` (``write`` when the sandbox has write roots, plus ``network`` when it has the network). Without a
sandbox (Windows, macOS) a command can reach anything the operating-system user can, and its effects (``exec``,
``write``, ``network``) make a session ask before every call.

``python`` in a command is the interpreter running the host. On Windows the shell is Git Bash when Git is installed, else
PowerShell; the ``PYHARNESS_SHELL`` environment variable or the ``shell`` argument overrides it.

Files that are not UTF-8 are read as Latin-1, which keeps every byte. Every result is size-capped and says
``truncated``; a ``grep`` that stops early also says where to continue (``next_after``).
"""

from __future__ import annotations

import asyncio
import fnmatch
import ntpath
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

from pyharness.access import Access, Request
from pyharness.harness import Tool
from pyharness.sandbox import Sandbox

__all__ = ["Command", "Workspace", "bash_tool", "command_tool", "workspace_read_tools", "workspace_tools",
           "workspace_write_tools"]

MAX_READ_LINES = 2000
MAX_LINE_CHARS = 2000
MAX_RESULT_CHARS = 16000  # leaves room for JSON escaping under the default per-result limit
MAX_MATCHES = 200
MAX_EDIT_BYTES = 10 * 1024 * 1024
READ_CHUNK_BYTES = 1024 * 1024
GREP_TIME_S = 30
MAX_COMMAND_OUTPUT_BYTES = 16000
MAX_COMMAND_TIMEOUT_S = 600
SKIPPED_DIRECTORIES = frozenset({
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache",
})


class Workspace:
    """Path resolution for one root directory."""

    def __init__(self, root: str | Path, access: Access | None = None) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)
        self.access = access

    def locate(self, path: str) -> Path:
        """``path`` as a resolved absolute path, inside the workspace or not."""
        if "\x00" in path:
            raise ValueError("The path contains a null character")
        return (self.root / (path or ".")).resolve()

    def contains(self, target: Path) -> bool:
        return target == self.root or self.root in target.parents

    async def authorize(self, path: str, action: str) -> Path:
        """The resolved target, once this ``read`` or ``write`` is allowed."""
        target = self.locate(path)
        if self.access is not None:
            await self.access.check(Request(action, str(target), self.contains(target)))
        elif not self.contains(target):
            raise ValueError(f"{path!r} is outside the workspace")
        return target

    def relative(self, path: Path) -> str:
        """``path`` relative to the workspace; absolute when it is outside."""
        return path.relative_to(self.root).as_posix() if self.contains(path) else path.as_posix()

    def files(self, start: Path) -> Iterator[tuple[Path, Path]]:
        """``(path, resolved path)`` of the regular files under ``start`` in sorted order. A symlink that leaves the
        workspace (or ``start``, for a search outside it) is not followed."""
        if start.is_file():
            yield start, start
            return
        base = self.root if self.contains(start) else start
        for directory, names, filenames in os.walk(start, followlinks=False):
            names[:] = sorted(name for name in names if name not in SKIPPED_DIRECTORIES)
            for filename in sorted(filenames):
                path = Path(directory) / filename
                try:
                    resolved = path.resolve()
                except OSError:
                    continue
                if (resolved == base or base in resolved.parents) and resolved.is_file():
                    yield path, resolved


def _decode(raw: bytes) -> tuple[str, str]:
    """(text without BOM, encoding to write it back with). Bytes that are not UTF-8 are read as Latin-1."""
    encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        return raw.decode(encoding), encoding
    except UnicodeDecodeError:
        return raw.decode("latin-1"), "latin-1"


def _line_blocks(path: Path) -> Iterator[list[str]]:
    """The lines of a text file of any size, a block at a time. Binary files are refused."""
    with path.open("rb") as stream:
        first = True
        while block := stream.read(READ_CHUNK_BYTES):
            if not block.endswith(b"\n"):
                block += stream.readline()
            if first and b"\x00" in block[:8192]:
                raise ValueError("The file is binary")
            first = False
            yield _lines(_decode(block)[0])


def _lines(text: str) -> list[str]:
    """Lines as an editor numbers them: only newlines separate them."""
    lines = text.split("\n")
    if lines and not lines[-1]:
        lines.pop()
    return [line.removesuffix("\r") for line in lines]


def _write_atomically(path: Path, data: bytes) -> None:
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else None
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is None:
            umask = os.umask(0)
            os.umask(umask)
            mode = 0o666 & ~umask
        os.chmod(temporary, mode)
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:  # Windows: another process still has the target open
                if attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temporary)


def _string(description: str) -> dict[str, str]:
    return {"type": "string", "description": description}


def _integer(description: str) -> dict[str, str]:
    return {"type": "integer", "description": description}


def _schema(required: list[str], **properties: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


def _walk_key(name: str) -> list[tuple[int, str]]:
    """Sorts relative paths in the order ``Workspace.files`` yields them: a directory's files before its subdirectories."""
    *directories, filename = name.split("/")
    return [(1, directory) for directory in directories] + [(0, filename)]


def _search(workspace: Workspace, expression: re.Pattern[str], start: Path, glob: str, after: str,
            stop: threading.Event) -> dict[str, Any]:
    resume_file, resume_line = "", 0
    if after:
        resume_file, separator, number = after.rpartition(":")
        if not separator or not number.isdigit():
            raise ValueError("after must be a next_after value returned by grep")
        resume_line = int(number)
    deadline = time.monotonic() + GREP_TIME_S
    matches: list[str] = []
    used = skipped = refused = 0
    searched = False  # something new was searched, so stopping now still makes progress

    def result(**more: Any) -> dict[str, Any]:
        counts = {"skipped_files": skipped, **({"refused_files": refused} if refused else {})}
        return {"matches": matches, **counts, **more}

    def partial(name: str, done: int) -> dict[str, Any]:
        return result(truncated=True, next_after=f"{name}:{done}")

    for file, resolved in workspace.files(start):
        name = workspace.relative(file)
        if resume_file and _walk_key(name) < _walk_key(resume_file):
            continue
        if glob and not (fnmatch.fnmatch(name, glob) or fnmatch.fnmatch(file.name, glob)):
            continue
        # Searching a directory reads many files: each one the rules keep from the agent is left out and counted.
        # ``start`` itself was authorized by the caller.
        if workspace.access is not None and resolved != start and not workspace.access.permitted(
                Request("read", str(resolved), workspace.contains(resolved))):
            refused += 1
            continue
        done = resume_line if name == resume_file else 0
        number = 0
        try:
            for block in _line_blocks(file):
                if searched and (stop.is_set() or time.monotonic() > deadline):
                    return partial(name, max(number, done))
                for line in block:
                    number += 1
                    if number <= done or not expression.search(line):
                        continue
                    match = f"{name}:{number}:{line[:300]}"
                    if len(matches) >= MAX_MATCHES or used + len(match) > MAX_RESULT_CHARS:
                        return partial(name, number - 1)
                    matches.append(match)
                    used += len(match) + 1
                searched = searched or number > done
        except (OSError, ValueError):
            skipped += 1
    return result(truncated=False)


def workspace_read_tools(root: str | Path, *, access: Access | None = None) -> list[Tool]:
    """``read`` and ``grep`` for an agent that must search files without running commands."""
    workspace = Workspace(root, access)

    def read_lines(target: Path, path: str, offset: int, limit: int) -> dict[str, Any]:
        start = max(1, offset)
        last_wanted = start - 1 + max(1, min(limit, MAX_READ_LINES))
        shown: list[str] = []
        used = total = 0
        cut_line = full = False
        for block in _line_blocks(target):
            for line in block:
                total += 1
                if full or not start <= total <= last_wanted:
                    continue
                text = f"{total}\t{line[:MAX_LINE_CHARS]}"
                if used + len(text) > MAX_RESULT_CHARS and shown:
                    full = True
                    continue
                cut_line = cut_line or len(line) > MAX_LINE_CHARS
                shown.append(text)
                used += len(text) + 1
        end = start - 1 + len(shown)
        return {"path": path, "content": "\n".join(shown), "first_line": start, "last_line": end,
                "total_lines": total, "truncated": cut_line or end < total or start > 1}

    async def read(path: str, offset: int = 1, limit: int = MAX_READ_LINES) -> dict[str, Any]:
        target = await workspace.authorize(path, "read")
        return await asyncio.to_thread(read_lines, target, path, offset, limit)

    async def grep(pattern: str, path: str = ".", glob: str = "", ignore_case: bool = False,
                   after: str = "") -> dict[str, Any]:
        expression = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        start = await workspace.authorize(path, "read")
        if not start.exists():
            raise FileNotFoundError(path)
        stop = threading.Event()
        try:
            return await asyncio.to_thread(_search, workspace, expression, start, glob, after, stop)
        finally:
            stop.set()  # a cancelled call must not leave the thread searching

    return [
        Tool("read", "Read a text file in the workspace as numbered lines.",
             _schema(["path"], path=_string("File path relative to the workspace"),
                     offset=_integer("First line to read, starting at 1"),
                     limit=_integer(f"Number of lines, at most {MAX_READ_LINES}")), read),
        Tool("grep", "Search file contents with a Python regular expression. A truncated result with next_after has not "
                     "searched everything: call again with after set to it.",
             _schema(["pattern"], pattern=_string("Regular expression"), path=_string("File or directory"),
                     glob=_string("Only files whose name or path matches, such as *.py"),
                     ignore_case={"type": "boolean"}, after=_string("next_after of the previous call")), grep),
    ]


def _shell_prefix(program: str) -> list[str]:
    name = ntpath.basename(program).lower().removesuffix(".exe")
    if name in ("pwsh", "powershell"):
        return [program, "-NoProfile", "-NonInteractive", "-Command"]
    return [program, "/d", "/s", "/c"] if name == "cmd" else [program, "-c"]


def _git_bash(environ: Mapping[str, str], which: Callable[[str], str | None],
              exists: Callable[[str], bool]) -> str | None:
    """The ``bash.exe`` of Git for Windows, or another one that is not WSL's: WSL sees a different file system."""
    candidates = [ntpath.join(environ[name], "Git", "bin", "bash.exe")
                  for name in ("ProgramFiles", "ProgramFiles(x86)") if environ.get(name)]
    if git := which("git"):  # <Git>\cmd\git.exe or <Git>\mingw64\bin\git.exe
        candidates += [str(parent / "bin" / "bash.exe") for parent in list(PureWindowsPath(git).parents)[:3]]
    for directory in environ.get("PATH", "").split(";"):
        # System32 and WindowsApps hold the launchers of WSL.
        if directory and not {"system32", "sysnative", "windowsapps"} & set(directory.lower().split("\\")):
            candidates.append(ntpath.join(directory, "bash.exe"))
    return next((candidate for candidate in candidates if exists(candidate)), None)


def resolve_shell(windows: bool, environ: Mapping[str, str], which: Callable[[str], str | None],
                  exists: Callable[[str], bool]) -> list[str]:
    """``default_shell`` for a system described by the arguments."""
    if program := environ.get("PYHARNESS_SHELL"):
        return _shell_prefix(program)
    if not windows:
        return [which("bash") or "/bin/sh", "-c"]
    return _shell_prefix(_git_bash(environ, which, exists) or which("pwsh") or which("powershell") or "powershell.exe")


def default_shell() -> list[str]:
    """The command prefix ``shell`` runs a command with on this system."""
    return resolve_shell(os.name == "nt", os.environ, shutil.which, os.path.isfile)


def _shell_command(prefix: Sequence[str], command: str, windows: bool) -> tuple[list[str], dict[str, str]]:
    """``(argv, variables)`` that run ``command``. Git Bash cuts long quoted arguments (after about 8 KB), so on Windows
    it reads the command from a variable."""
    if windows and ntpath.basename(prefix[0]).lower() in ("bash", "bash.exe") and prefix[-1] == "-c":
        script = 'c=$PYHARNESS_COMMAND; unset PYHARNESS_COMMAND; eval "$c"'
        return [*prefix, script], {"PYHARNESS_COMMAND": command}
    return [*prefix, command], {}


def _host_environment(python: str | None, variables: Mapping[str, str]) -> dict[str, str]:
    """The environment of a command that runs without a sandbox: the host's, with the directory of ``python`` first on
    PATH (on Windows this also keeps the Store's ``python`` alias from answering)."""
    environment = dict(os.environ)
    if python:
        environment["PATH"] = os.pathsep.join(filter(None, [str(Path(python).parent), environment.get("PATH")]))
    if os.name == "nt":
        environment.setdefault("PYTHONUTF8", "1")  # output is decoded as UTF-8
    environment.update(variables)
    return environment


async def _kill_tree(process: asyncio.subprocess.Process) -> None:
    if os.name == "nt":
        killer = await asyncio.create_subprocess_exec(
            "taskkill", "/T", "/F", "/PID", str(process.pid),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        await killer.wait()
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)  # the process leads its own group
    with suppress(ProcessLookupError):
        process.kill()
    await process.wait()


def _output(stream, limit: int) -> tuple[str, bool]:
    """A command's output, at most ``limit`` bytes: the beginning (first matches) and the end (usually the error)."""
    size = stream.seek(0, os.SEEK_END)
    stream.seek(0)
    if size <= limit:
        return stream.read().decode("utf-8", errors="replace"), False
    head = stream.read(limit // 2)
    stream.seek(size - (limit - len(head)))
    tail = stream.read()
    omitted = f"\n... [{size - len(head) - len(tail)} bytes omitted] ...\n"
    return head.decode("utf-8", errors="replace") + omitted + tail.decode("utf-8", errors="replace"), True


@dataclass(frozen=True)
class Command:
    """What one call of a ``command_tool`` runs. ``target`` is what ``Access`` shows the user and remembers the answer
    for, so it must hold everything that decides what runs (``argv``, ``stdin`` and ``env``)."""

    argv: Sequence[str]
    target: str
    stdin: bytes | None = None
    env: Mapping[str, str] = field(default_factory=dict)


def command_tool(name: str, description: str, parameters: Mapping[str, Any], build: Callable[..., Command],
                 root: str | Path, *, sandbox: Sandbox | None = None, access: Access | None = None,
                 env: Mapping[str, str] | None = None, max_output_bytes: int = MAX_COMMAND_OUTPUT_BYTES,
                 max_timeout_s: int = MAX_COMMAND_TIMEOUT_S) -> Tool:
    """A tool that runs a program in ``root`` with the sandbox, approval, time limit and output limit of ``bash``.

    ``build`` takes the arguments ``parameters`` describes and returns the ``Command`` to run; ``timeout_s`` is added
    here. ``sandbox.python_path`` names the interpreter for a Python command. Without a ``sandbox`` argument the one this
    system offers is detected, with ``root`` read-only. ``env`` holds variables set on top of the command's environment.
    The description gets a sentence about the sandbox."""
    workspace = Workspace(root)
    if sandbox is None:
        sandbox = Sandbox.detect(read_roots=[workspace.root])
    if "timeout_s" in parameters.get("properties", {}):
        raise ValueError("timeout_s is added by command_tool")
    if sandbox.available:
        if not any(root == workspace.root or root in workspace.root.parents
                   for root in (*sandbox.read_roots, *sandbox.write_roots)):
            raise ValueError(f"The sandbox does not include the workspace {workspace.root}")
        effects = {"write"} if sandbox.write_roots else {"read"}
        if sandbox.network:
            effects.add("network")
        network = "network access" if sandbox.network else "no network"
        changes = "can change files" if sandbox.write_roots else "cannot change files"
        limits = f" It runs in a sandbox: {network}, {changes}, only /tmp is private scratch space."
    else:
        effects = {"exec", "write", "network"}
        limits = ""

    contained = sandbox.available and not sandbox.write_roots and not sandbox.network

    async def run(*args: Any, timeout_s: int = 120, **arguments: Any) -> dict[str, Any]:
        command = build(*args, **arguments)
        if access is not None:
            await access.check(Request("run", command.target, contained, network=sandbox.available and sandbox.network,
                                       writes=sandbox.available and bool(sandbox.write_roots)))
        timeout = max(1, min(timeout_s, max_timeout_s))
        argv = list(command.argv)
        variables = {**(env or {}), **command.env}
        options: dict[str, Any] = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        )
        if sandbox.available:
            argv = sandbox.command(argv, workspace.root)
            options.update(sandbox.process_options())
            options["env"].update(variables)
        else:
            options["env"] = _host_environment(sandbox.python, variables)
        # Input and output are files, so neither a full pipe nor a background child that keeps one open can block.
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as given:
            if command.stdin is not None:
                given.write(command.stdin)
                given.seek(0)
            process = await asyncio.create_subprocess_exec(
                *argv, cwd=workspace.root, stdin=asyncio.subprocess.DEVNULL if command.stdin is None else given,
                stdout=output, stderr=asyncio.subprocess.STDOUT, **options,
            )
            timed_out = False
            try:
                await asyncio.wait_for(process.wait(), timeout)
            except asyncio.TimeoutError:
                timed_out = True
                await _kill_tree(process)
            except asyncio.CancelledError:
                await _kill_tree(process)
                raise
            text, truncated = _output(output, max_output_bytes)
        result: dict[str, Any] = {"exit_code": process.returncode, "output": text, "truncated": truncated,
                                  "sandboxed": sandbox.available}
        if timed_out:
            result["error"] = f"The command was stopped after {timeout} seconds"
        return result

    schema = {**parameters, "properties": {**parameters.get("properties", {}),
                                           "timeout_s": _integer(f"Seconds before it is stopped, at most {max_timeout_s}")}}
    return Tool(name, description + limits, schema, run, effects=frozenset(effects))


def bash_tool(root: str | Path, *, sandbox: Sandbox | None = None, shell: list[str] | None = None,
              access: Access | None = None, env: Mapping[str, str] | None = None,
              max_output_bytes: int = MAX_COMMAND_OUTPUT_BYTES, max_timeout_s: int = MAX_COMMAND_TIMEOUT_S) -> Tool:
    """Run commands in ``root``. Without a ``sandbox`` argument the one this system offers is detected, with ``root``
    read-only. ``shell`` overrides the command prefix, for example ``["/bin/zsh", "-c"]``; ``env`` holds variables set on
    top of the command's environment."""
    prefix = list(shell or default_shell())

    def build(command: str) -> Command:
        argv, variables = _shell_command(prefix, command, os.name == "nt")
        return Command(argv, command, env=variables)

    return command_tool("bash", f"Run a command with {Path(prefix[0]).name} in the workspace directory.",
                        _schema(["command"], command=_string("Command line")), build, root, sandbox=sandbox,
                        access=access, env=env, max_output_bytes=max_output_bytes, max_timeout_s=max_timeout_s)


def _file_write_tools(workspace: Workspace) -> list[Tool]:
    async def write(path: str, content: str) -> dict[str, Any]:
        target = await workspace.authorize(path, "write")
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        _write_atomically(target, data)
        return {"path": path, "bytes": len(data), "truncated": False}

    async def edit(path: str, old: str, new: str, replace_all: bool = False) -> dict[str, Any]:
        target = await workspace.authorize(path, "write")
        if target.stat().st_size > MAX_EDIT_BYTES:
            raise ValueError(f"The file is larger than {MAX_EDIT_BYTES} bytes")
        raw = target.read_bytes()
        if b"\x00" in raw[:8192]:
            raise ValueError("The file is binary")
        text, encoding = _decode(raw)
        if not old:
            raise ValueError("old must not be empty")
        if "\r\n" in text:  # the model writes \n; the file keeps its own line endings
            old, new = (value.replace("\r\n", "\n").replace("\n", "\r\n") for value in (old, new))
        count = text.count(old)
        if count == 0:
            raise ValueError("old was not found in the file; read it again and copy the text exactly")
        if count > 1 and not replace_all:
            raise ValueError(f"old matches {count} places; add surrounding lines or set replace_all")
        _write_atomically(target, text.replace(old, new).encode(encoding))
        return {"path": path, "replacements": count, "truncated": False}

    writes = frozenset({"write"})
    return [
        Tool("write", "Create or replace a UTF-8 text file in the workspace.",
             _schema(["path", "content"], path=_string("File path"), content=_string("Complete new content")),
             write, effects=writes),
        Tool("edit", "Replace exact text in a file. The text must occur once unless replace_all is true.",
             _schema(["path", "old", "new"], path=_string("File path"), old=_string("Exact text to replace"),
                     new=_string("Replacement"), replace_all={"type": "boolean"}), edit, effects=writes),
    ]


def workspace_write_tools(root: str | Path, *, shell: list[str] | None = None, sandbox: Sandbox | None = None,
                          access: Access | None = None) -> list[Tool]:
    """``write``, ``edit`` and ``bash``. Without a ``sandbox`` the command runs unprotected and every call needs
    approval."""
    return [*_file_write_tools(Workspace(root, access)),
            bash_tool(root, sandbox=sandbox or Sandbox.none(), shell=shell, access=access)]


def workspace_tools(root: str | Path, *, write: bool = False, sandbox: Sandbox | None = None,
                    shell: list[str] | None = None, access: Access | None = None) -> list[Tool]:
    """``read`` and ``bash``, plus ``write`` and ``edit`` with ``write=True``. Without a ``sandbox`` argument the one
    this system offers is detected, with ``root`` read-only (writable with ``write=True``)."""
    workspace = Workspace(root, access)
    if sandbox is None:
        sandbox = Sandbox.detect(read_roots=[] if write else [workspace.root],
                                 write_roots=[workspace.root] if write else [])
    tools = [tool for tool in workspace_read_tools(workspace.root, access=access) if tool.name == "read"]
    tools.append(bash_tool(workspace.root, sandbox=sandbox, shell=shell, access=access))
    if write:
        tools.extend(_file_write_tools(workspace))
    return tools
