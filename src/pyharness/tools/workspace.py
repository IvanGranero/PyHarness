"""File and shell tools rooted in one directory, for Linux and Windows.

``workspace_tools(root)`` returns ``read``, ``grep``, ``find``, ``ls`` and ``shell`` (plus ``write`` and ``edit`` with
``write=True``); ``workspace_read_tools`` and ``workspace_write_tools`` return the two halves. Nothing registers these
tools by itself.

Every path argument is resolved (symlinks and ``..`` included) and refused outside ``root``. ``shell`` runs inside a
``pyharness.sandbox.Sandbox`` when this system offers one: the command can then do no more than the file tools, so its
effect is ``read`` (``write`` when the sandbox has write roots). Without a sandbox a command can reach anything the
operating-system user can, and its effects (``exec``, ``write``, ``network``) make a session ask before every call.

Files that are not UTF-8 are read as Latin-1, which keeps every byte. Every result is size-capped and says
``truncated``; a ``grep`` that stops early also says where to continue (``next_after``).
"""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any

from pyharness.harness import Tool
from pyharness.sandbox import Sandbox

MAX_READ_LINES = 2000
MAX_LINE_CHARS = 2000
MAX_RESULT_CHARS = 16000  # leaves room for JSON escaping under the default per-result limit
MAX_MATCHES = 200
MAX_ENTRIES = 500
MAX_EDIT_BYTES = 10 * 1024 * 1024
READ_CHUNK_BYTES = 1024 * 1024
GREP_TIME_S = 30
MAX_SHELL_OUTPUT_BYTES = 16000
MAX_SHELL_TIMEOUT_S = 600
SKIPPED_DIRECTORIES = frozenset({
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache",
})


class Workspace:
    """Path resolution for one root directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)

    def resolve(self, path: str) -> Path:
        if "\x00" in path:
            raise ValueError("The path contains a null character")
        target = (self.root / (path or ".")).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"{path!r} is outside the workspace")
        return target

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def files(self, start: Path) -> Iterator[Path]:
        """Regular files under ``start`` in sorted order. Symlinks that leave the workspace are not followed."""
        if start.is_file():
            yield start
            return
        for directory, names, filenames in os.walk(start, followlinks=False):
            names[:] = sorted(name for name in names if name not in SKIPPED_DIRECTORIES)
            for filename in sorted(filenames):
                path = Path(directory) / filename
                try:
                    inside = self.resolve(str(path))
                except (ValueError, OSError):
                    continue
                if inside.is_file():
                    yield path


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
    used = skipped = 0
    searched = False  # something new was searched, so stopping now still makes progress

    def partial(name: str, done: int) -> dict[str, Any]:
        return {"matches": matches, "skipped_files": skipped, "truncated": True, "next_after": f"{name}:{done}"}

    for file in workspace.files(start):
        name = workspace.relative(file)
        if resume_file and _walk_key(name) < _walk_key(resume_file):
            continue
        if glob and not (fnmatch.fnmatch(name, glob) or fnmatch.fnmatch(file.name, glob)):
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
    return {"matches": matches, "skipped_files": skipped, "truncated": False}


def workspace_read_tools(root: str | Path) -> list[Tool]:
    workspace = Workspace(root)

    def read(path: str, offset: int = 1, limit: int = MAX_READ_LINES) -> dict[str, Any]:
        start = max(1, offset)
        last_wanted = start - 1 + max(1, min(limit, MAX_READ_LINES))
        shown: list[str] = []
        used = total = 0
        cut_line = full = False
        for block in _line_blocks(workspace.resolve(path)):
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

    async def grep(pattern: str, path: str = ".", glob: str = "", ignore_case: bool = False,
                   after: str = "") -> dict[str, Any]:
        expression = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        start = workspace.resolve(path)
        if not start.exists():
            raise FileNotFoundError(path)
        stop = threading.Event()
        try:
            return await asyncio.to_thread(_search, workspace, expression, start, glob, after, stop)
        finally:
            stop.set()  # a cancelled call must not leave the thread searching

    def find(pattern: str, path: str = ".") -> dict[str, Any]:
        start = workspace.resolve(path)
        if not start.exists():
            raise FileNotFoundError(path)
        found: list[str] = []
        used = 0
        for file in workspace.files(start):
            name = workspace.relative(file)
            if not (fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(file.name, pattern)):
                continue
            if len(found) >= MAX_ENTRIES or used + len(name) > MAX_RESULT_CHARS:
                return {"files": found, "truncated": True}
            found.append(name)
            used += len(name) + 1
        return {"files": found, "truncated": False}

    def ls(path: str = ".") -> dict[str, Any]:
        directory = workspace.resolve(path)
        entries: list[str] = []
        used = 0
        for entry in sorted(directory.iterdir(), key=lambda item: item.name):
            name = entry.name + ("/" if entry.is_dir() else "")
            if len(entries) >= MAX_ENTRIES or used + len(name) > MAX_RESULT_CHARS:
                return {"path": path, "entries": entries, "truncated": True}
            entries.append(name)
            used += len(name) + 1
        return {"path": path, "entries": entries, "truncated": False}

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
        Tool("find", "List files whose name or relative path matches a glob pattern.",
             _schema(["pattern"], pattern=_string("Glob such as *.py or src/*"), path=_string("Directory")), find),
        Tool("ls", "List one directory; directory names end with /.",
             _schema([], path=_string("Directory relative to the workspace")), ls),
    ]


def default_shell() -> list[str]:
    """The command prefix ``shell`` runs a command with on this system."""
    if os.name == "nt":
        program = shutil.which("pwsh") or shutil.which("powershell") or "powershell.exe"
        return [program, "-NoProfile", "-NonInteractive", "-Command"]
    return [shutil.which("bash") or "/bin/sh", "-c"]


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


def _shell_tool(workspace: Workspace, prefix: list[str], sandbox: Sandbox) -> Tool:
    if sandbox.available:
        if not any(root == workspace.root or root in workspace.root.parents
                   for root in (*sandbox.read_roots, *sandbox.write_roots)):
            raise ValueError(f"The sandbox does not include the workspace {workspace.root}")
        effects = frozenset({"write"} if sandbox.write_roots else {"read"})
        access = "can change files" if sandbox.write_roots else "cannot change files"
        limits = f" It runs in a sandbox: no network, {access}, only /tmp is private scratch space."
    else:
        effects = frozenset({"exec", "write", "network"})
        limits = ""

    async def run_shell(command: str, timeout_s: int = 120) -> dict[str, Any]:
        timeout = max(1, min(timeout_s, MAX_SHELL_TIMEOUT_S))
        argv = [*prefix, command]
        options: dict[str, Any] = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        )
        if sandbox.available:
            argv = sandbox.command(argv, workspace.root)
            options.update(sandbox.process_options())
        # Output goes to a file, so a background child that keeps it open cannot block the result.
        with tempfile.TemporaryFile() as output:
            process = await asyncio.create_subprocess_exec(
                *argv, cwd=workspace.root, stdin=asyncio.subprocess.DEVNULL, stdout=output,
                stderr=asyncio.subprocess.STDOUT, **options,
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
            size = output.seek(0, os.SEEK_END)
            # The end of a long output usually holds the error.
            output.seek(max(0, size - MAX_SHELL_OUTPUT_BYTES))
            text = output.read(MAX_SHELL_OUTPUT_BYTES).decode("utf-8", errors="replace")
        result: dict[str, Any] = {"exit_code": process.returncode, "output": text,
                                  "truncated": size > MAX_SHELL_OUTPUT_BYTES, "sandboxed": sandbox.available}
        if timed_out:
            result["error"] = f"The command was stopped after {timeout} seconds"
        return result

    return Tool("shell", f"Run a command with {Path(prefix[0]).name} in the workspace directory.{limits}",
                _schema(["command"], command=_string("Command line"),
                        timeout_s=_integer(f"Seconds before it is stopped, at most {MAX_SHELL_TIMEOUT_S}")),
                run_shell, effects=effects)


def _file_write_tools(workspace: Workspace) -> list[Tool]:
    def write(path: str, content: str) -> dict[str, Any]:
        target = workspace.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        _write_atomically(target, data)
        return {"path": path, "bytes": len(data), "truncated": False}

    def edit(path: str, old: str, new: str, replace_all: bool = False) -> dict[str, Any]:
        target = workspace.resolve(path)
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


def workspace_write_tools(root: str | Path, *, shell: list[str] | None = None,
                          sandbox: Sandbox | None = None) -> list[Tool]:
    """``write``, ``edit`` and ``shell``. ``shell`` overrides the command prefix, for example ``["/bin/zsh", "-c"]``.
    Without a ``sandbox`` the command runs unprotected and every call needs approval."""
    workspace = Workspace(root)
    return [*_file_write_tools(workspace),
            _shell_tool(workspace, list(shell or default_shell()), sandbox or Sandbox.none())]


def workspace_tools(root: str | Path, *, write: bool = False, sandbox: Sandbox | None = None,
                    shell: list[str] | None = None) -> list[Tool]:
    """Every tool an agent needs in one directory: ``read``, ``grep``, ``find``, ``ls`` and ``shell``, plus ``write``
    and ``edit`` with ``write=True``. Without a ``sandbox`` argument the one this system offers is detected, with
    ``root`` read-only (writable with ``write=True``)."""
    workspace = Workspace(root)
    if sandbox is None:
        sandbox = Sandbox.detect(read_roots=[] if write else [workspace.root],
                                 write_roots=[workspace.root] if write else [])
    tools = workspace_read_tools(workspace.root)
    tools.append(_shell_tool(workspace, list(shell or default_shell()), sandbox))
    if write:
        tools.extend(_file_write_tools(workspace))
    return tools
