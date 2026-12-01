"""File and shell tools rooted in one directory, for Linux and Windows.

``workspace_read_tools(root)`` returns ``read``, ``grep``, ``find`` and ``ls``. ``workspace_write_tools(root)`` returns
``write``, ``edit`` and ``shell``; they are marked ``mutating``, so a session only accepts them with an ``approve``
callback. Nothing registers these tools by itself.

Every path argument is resolved (symlinks and ``..`` included) and refused outside ``root``. That is a guard against
mistakes, not a sandbox: a command run by ``shell`` can reach anything the operating-system user can.
Every result is size-capped and says ``truncated``.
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
import time
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any

from pyharness.harness import Tool

MAX_READ_LINES = 2000
MAX_LINE_CHARS = 2000
MAX_RESULT_CHARS = 16000  # leaves room for JSON escaping under the default per-result limit
MAX_MATCHES = 200
MAX_ENTRIES = 500
MAX_FILE_BYTES = 10 * 1024 * 1024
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


def _decode(path: Path) -> tuple[str, str]:
    """(text without BOM, encoding to write it back with). Binary and non-UTF-8 files are refused."""
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"The file is larger than {MAX_FILE_BYTES} bytes")
    raw = path.read_bytes()
    if b"\x00" in raw[:8192]:
        raise ValueError("The file is binary")
    encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        return raw.decode(encoding), encoding
    except UnicodeDecodeError:
        raise ValueError("The file is not UTF-8 text") from None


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


def workspace_read_tools(root: str | Path) -> list[Tool]:
    workspace = Workspace(root)

    def read(path: str, offset: int = 1, limit: int = MAX_READ_LINES) -> dict[str, Any]:
        lines = _lines(_decode(workspace.resolve(path))[0])
        start = max(1, offset)
        wanted = lines[start - 1:start - 1 + max(1, min(limit, MAX_READ_LINES))]
        shown: list[str] = []
        used = 0
        cut_line = False
        for number, line in enumerate(wanted, start=start):
            text = f"{number}\t{line[:MAX_LINE_CHARS]}"
            if used + len(text) > MAX_RESULT_CHARS and shown:
                break
            cut_line = cut_line or len(line) > MAX_LINE_CHARS
            shown.append(text)
            used += len(text) + 1
        end = start - 1 + len(shown)
        return {"path": path, "content": "\n".join(shown), "first_line": start, "last_line": end,
                "total_lines": len(lines), "truncated": cut_line or end < len(lines) or start > 1}

    def grep(pattern: str, path: str = ".", glob: str = "", ignore_case: bool = False) -> dict[str, Any]:
        expression = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        start = workspace.resolve(path)
        if not start.exists():
            raise FileNotFoundError(path)
        matches: list[str] = []
        used = skipped = 0
        for file in workspace.files(start):
            name = workspace.relative(file)
            if glob and not (fnmatch.fnmatch(name, glob) or fnmatch.fnmatch(file.name, glob)):
                continue
            try:
                text = _decode(file)[0]
            except (OSError, ValueError):
                skipped += 1
                continue
            for number, line in enumerate(_lines(text), start=1):
                if not expression.search(line):
                    continue
                match = f"{name}:{number}:{line[:300]}"
                if len(matches) >= MAX_MATCHES or used + len(match) > MAX_RESULT_CHARS:
                    return {"matches": matches, "skipped_files": skipped, "truncated": True}
                matches.append(match)
                used += len(match) + 1
        return {"matches": matches, "skipped_files": skipped, "truncated": False}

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
        Tool("read", "Read a UTF-8 text file in the workspace as numbered lines.",
             _schema(["path"], path=_string("File path relative to the workspace"),
                     offset=_integer("First line to read, starting at 1"),
                     limit=_integer(f"Number of lines, at most {MAX_READ_LINES}")), read),
        Tool("grep", "Search file contents with a Python regular expression.",
             _schema(["pattern"], pattern=_string("Regular expression"), path=_string("File or directory"),
                     glob=_string("Only files whose name or path matches, such as *.py"),
                     ignore_case={"type": "boolean"}), grep),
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


def workspace_write_tools(root: str | Path, *, shell: list[str] | None = None) -> list[Tool]:
    """``shell`` overrides the command prefix, for example ``["/bin/zsh", "-c"]``."""
    workspace = Workspace(root)
    prefix = list(shell or default_shell())

    def write(path: str, content: str) -> dict[str, Any]:
        target = workspace.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = content.encode("utf-8")
        _write_atomically(target, data)
        return {"path": path, "bytes": len(data), "truncated": False}

    def edit(path: str, old: str, new: str, replace_all: bool = False) -> dict[str, Any]:
        target = workspace.resolve(path)
        text, encoding = _decode(target)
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

    async def run_shell(command: str, timeout_s: int = 120) -> dict[str, Any]:
        timeout = max(1, min(timeout_s, MAX_SHELL_TIMEOUT_S))
        options: dict[str, Any] = (
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        )
        # Output goes to a file, so a background child that keeps it open cannot block the result.
        with tempfile.TemporaryFile() as output:
            process = await asyncio.create_subprocess_exec(
                *prefix, command, cwd=workspace.root, stdin=asyncio.subprocess.DEVNULL, stdout=output,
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
                                  "truncated": size > MAX_SHELL_OUTPUT_BYTES}
        if timed_out:
            result["error"] = f"The command was stopped after {timeout} seconds"
        return result

    return [
        Tool("write", "Create or replace a UTF-8 text file in the workspace.",
             _schema(["path", "content"], path=_string("File path"), content=_string("Complete new content")),
             write, mutating=True),
        Tool("edit", "Replace exact text in a file. The text must occur once unless replace_all is true.",
             _schema(["path", "old", "new"], path=_string("File path"), old=_string("Exact text to replace"),
                     new=_string("Replacement"), replace_all={"type": "boolean"}), edit, mutating=True),
        Tool("shell", f"Run a command with {Path(prefix[0]).name} in the workspace directory.",
             _schema(["command"], command=_string("Command line"),
                     timeout_s=_integer(f"Seconds before it is stopped, at most {MAX_SHELL_TIMEOUT_S}")),
             run_shell, mutating=True),
    ]
