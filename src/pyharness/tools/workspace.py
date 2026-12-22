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
``truncated`` when a limit cost output, with the limit in ``truncated_by``; ``next_offset`` (``read``) and ``next_after``
(``grep``) say where to continue. ``read`` takes several line ``ranges`` and ``grep`` several ``patterns`` in one call.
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

__all__ = ["Command", "Workspace", "bash_tool", "command_tool", "range_adjustments", "read_request", "workspace_read_tools",
           "workspace_tools", "workspace_write_tools"]

MAX_READ_LINES = 2000
MAX_LINE_CHARS = 2000
MAX_RESULT_CHARS = 16000  # leaves room for JSON escaping under the default per-result limit
MAX_MATCHES = 200
MAX_MATCH_CHARS = 300  # of a matched line
MAX_PATTERNS = 20
MAX_RANGES = 20
MAX_EDIT_BYTES = 10 * 1024 * 1024
READ_CHUNK_BYTES = 1024 * 1024
GREP_TIME_S = 30
MAX_COMMAND_OUTPUT_BYTES = 16000
MAX_COMMAND_TIMEOUT_S = 600
DEFAULT_COMMAND_TIMEOUT_S = 120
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


def _first_then_rest(files: Iterator[tuple[Path, Path]], suffixes: tuple[str, ...]) -> Iterator[tuple[Path, Path]]:
    """The files whose name ends with one of ``suffixes``, then the others, each group in the given order."""
    others = []
    for item in files:
        if item[0].name.lower().endswith(suffixes):
            yield item
        else:
            others.append(item)
    yield from others


def _search(workspace: Workspace, expressions: Sequence[re.Pattern[str]], start: Path, glob: str, after: str,
            stop: threading.Event, labelled: bool, search_first: tuple[str, ...] = ()) -> dict[str, Any]:
    """The matching lines. With ``labelled`` each hit says which of ``expressions`` matched it and the result counts
    the hits of every one. Files ending in ``search_first`` come before all others; a result that stopped early then says
    in ``search_first_done`` whether all of those were searched."""
    def order(name: str) -> tuple[bool, list[tuple[int, str]]]:
        return bool(search_first) and not name.lower().endswith(search_first), _walk_key(name)

    resume_file, resume_line = "", 0
    if after:
        resume_file, separator, number = after.rpartition(":")
        if not separator or not number.isdigit():
            raise ValueError("after must be a next_after value returned by grep")
        resume_line = int(number)
    deadline = time.monotonic() + GREP_TIME_S
    matches: list[str] = []
    hits = [0] * len(expressions)
    used = skipped = refused = cut = 0
    searched = False  # something new was searched, so stopping now still makes progress

    def result(**more: Any) -> dict[str, Any]:
        counts = {"skipped_files": skipped, **({"refused_files": refused} if refused else {}),
                  **({"lines_cut": cut} if cut else {})}
        if labelled:
            counts["pattern_hits"] = [{"pattern": expression.pattern[:MAX_MATCH_CHARS], "hits_this_page": count}
                                      for expression, count in zip(expressions, hits)]
            if more["truncated"]:
                counts["pattern_hits_note"] = ("Counts cover this page only; zero does not mean the pattern has no "
                                               "matches.")
        return {"matches": matches, **counts, **more}

    def partial(name: str, done: int, reason: str) -> dict[str, Any]:
        first_done = {"search_first_done": order(name)[0]} if search_first and start.is_dir() else {}
        return result(truncated=True, truncated_by=[reason], next_after=f"{name}:{done}", **first_done)

    files = workspace.files(start)
    for file, resolved in _first_then_rest(files, search_first) if search_first else files:
        name = workspace.relative(file)
        if resume_file and order(name) < order(resume_file):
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
                    return partial(name, max(number, done), "time")
                for line in block:
                    number += 1
                    if number <= done:
                        continue
                    found = [index for index, expression in enumerate(expressions) if expression.search(line)]
                    if not found:
                        continue
                    label = f"[{','.join(map(str, found))}] " if labelled else ""
                    match = f"{name}:{number}:{label}{line[:MAX_MATCH_CHARS]}"
                    if len(matches) >= MAX_MATCHES or used + len(match) > MAX_RESULT_CHARS:
                        return partial(name, number - 1, "matches" if len(matches) >= MAX_MATCHES else "chars")
                    matches.append(match)
                    used += len(match) + 1
                    cut += len(line) > MAX_MATCH_CHARS
                    for index in found:
                        hits[index] += 1
                searched = searched or number > done
        except (OSError, ValueError):
            skipped += 1
    return result(truncated=False)


def _read_windows(target: Path, windows: Sequence[tuple[int, int]]) -> tuple[int, list[list[tuple[str, bool]]]]:
    """``(lines in the file, per window its numbered lines up to the result cap, each with whether it was cut)``."""
    found: list[list[tuple[str, bool]]] = [[] for _ in windows]
    sizes = [0] * len(windows)
    total = 0
    for block in _line_blocks(target):
        for line in block:
            total += 1
            for index, (first, last) in enumerate(windows):
                if first <= total <= last and sizes[index] <= MAX_RESULT_CHARS:
                    text = f"{total}\t{line[:MAX_LINE_CHARS]}"
                    found[index].append((text, len(line) > MAX_LINE_CHARS))
                    sizes[index] += len(text) + 1
    return total, found


def _window_result(first: int, last: int, lines: Sequence[tuple[str, bool]], total: int, clamped: bool,
                   used: int) -> tuple[dict[str, Any], int]:
    """One window of a file within what is left of the result cap, ``used`` characters being taken already.
    ``truncated`` means a limit cost part of the window; a window that simply ends before the file does only has
    ``next_offset``."""
    shown: list[str] = []
    cut = False
    for text, was_cut in lines:
        if used and used + len(text) > MAX_RESULT_CHARS:
            break
        shown.append(text)
        cut = cut or was_cut
        used += len(text) + 1
    end = first - 1 + len(shown)
    reasons = [reason for reason, lost in (("result_chars", end < min(last, total)), ("line_chars", cut),
                                           ("limit", clamped and total > last)) if lost]
    window: dict[str, Any] = {"content": "\n".join(shown), "first_line": first, "last_line": end,
                              "truncated": bool(reasons)}
    if reasons:
        window["truncated_by"] = reasons
    if end < total:
        window["next_offset"] = end + 1
    return window, used


def _no_pair(pair: Any) -> bool:
    """An empty entry of ``ranges``, which models send as a filler."""
    return pair is None or (isinstance(pair, (list, tuple)) and (not pair or list(pair) == [0, 0]))


def _check_ranges(ranges: Any) -> list[tuple[int, int]]:
    """The spans asked for: empty entries are left out and a reversed pair is read as the span it names."""
    if not isinstance(ranges, (list, tuple)) or not 1 <= len(ranges) <= MAX_RANGES:
        raise ValueError(f"ranges must be a list of 1 to {MAX_RANGES} [first, last] line pairs")
    pairs = [pair for pair in ranges if not _no_pair(pair)]
    for pair in pairs:
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(type(number) is int for number in pair)
                and min(pair) >= 1):
            raise ValueError(f"ranges: {pair!r} is not a [first, last] pair of line numbers from 1")
    return [(min(pair), max(pair)) for pair in pairs]


def range_adjustments(ranges: Any) -> list[str]:
    """What ``read_request`` changed in non-empty ``ranges``, as ``read`` reports it in ``adjusted``."""
    empty = sum(map(_no_pair, ranges))
    return [*([f"{empty} empty pair(s) left out"] if empty else []),
            *(f"[{pair[0]}, {pair[1]}] read as [{pair[1]}, {pair[0]}]" for pair in ranges
              if not _no_pair(pair) and pair[0] > pair[1])]


def read_request(offset: int | None = None, limit: int | None = None,
                 ranges: list[list[int]] | None = None) -> tuple[int, int | None, list[tuple[int, int]] | None]:
    """``(offset, limit, ranges)`` of a ``read`` call as the tool understands it. Models fill optional arguments with
    empty values, so an empty one is the same as none: ``None``, ``0`` or ``[]``. Non-empty ``ranges`` win: ``offset``
    and ``limit`` next to them are ignored (the result names them), so the values returned are ``1`` and ``None``. Empty
    pairs in ``ranges`` are left out and reversed ones turned round (the result says so in ``adjusted``).
    A host that wraps ``read`` (to limit what it may see) has to decide on these values, not on the raw arguments."""
    offset = offset or 1
    limit = limit or None
    if ranges is None or (isinstance(ranges, (list, tuple)) and not ranges):
        return offset, limit, None
    windows = _check_ranges(ranges)
    return (1, None, windows) if windows else (offset, limit, None)


def _ignored(offset: int | None, limit: int | None) -> list[str]:
    """The arguments of a ``read`` with ranges that would have changed a plain read: not the schema default or an empty one."""
    return [name for name, value, unused in (("offset", offset, (None, 0, 1)), ("limit", limit, (None, 0)))
            if value not in unused]


def workspace_read_tools(root: str | Path, *, access: Access | None = None,
                         search_first: Sequence[str] = ()) -> list[Tool]:
    """``read`` and ``grep`` for an agent that must search files without running commands. ``search_first``: file name
    endings (``.c``) that ``grep`` searches before every other file, so that a search the time limit stops in a large
    tree with logs and generated data has seen the files that matter."""
    workspace = Workspace(root, access)
    first_suffixes = tuple(suffix.lower() for suffix in search_first)

    def read_lines(target: Path, path: str, offset: int, limit: int | None) -> dict[str, Any]:
        first = max(1, offset)
        count = MAX_READ_LINES if limit is None else max(1, min(limit, MAX_READ_LINES))
        clamped = limit is None or limit > MAX_READ_LINES  # more was asked for than one call gives
        total, (lines,) = _read_windows(target, [(first, first + count - 1)])
        window, _ = _window_result(first, first + count - 1, lines, total, clamped, 0)
        return {"path": path, "total_lines": total, **window}

    def read_ranges(target: Path, path: str, ranges: list[tuple[int, int]]) -> dict[str, Any]:
        windows = [(first, min(last, first + MAX_READ_LINES - 1)) for first, last in ranges]
        total, found = _read_windows(target, windows)
        results: list[dict[str, Any]] = []
        used = 0
        for (first, last), (_, asked), lines in zip(windows, ranges, found):
            window, used = _window_result(first, last, lines, total, asked > last, used)
            requested = [first, asked]
            if lines and not window["content"]:
                window = {"status": "not_read", "truncated": True, "truncated_by": ["result_chars"],
                          "next_offset": first}
            results.append({"requested": requested, **window})
        return {"path": path, "total_lines": total, "ranges": results,
                "truncated": any(result["truncated"] for result in results)}

    async def read(path: str, offset: int | None = 1, limit: int | None = None,
                   ranges: list[list[int]] | None = None) -> dict[str, Any]:
        asked_offset, asked_limit = offset, limit
        offset, limit, windows = read_request(offset, limit, ranges)
        target = await workspace.authorize(path, "read")
        if windows is not None:
            result = await asyncio.to_thread(read_ranges, target, path, windows)
            ignored, adjusted = _ignored(asked_offset, asked_limit), range_adjustments(ranges)
            return {**result, **({"ignored": ignored} if ignored else {}), **({"adjusted": adjusted} if adjusted else {})}
        return await asyncio.to_thread(read_lines, target, path, offset, limit)

    async def grep(pattern: str | None = None, path: str | None = ".", glob: str | None = "",
                   ignore_case: bool | None = False, after: str | None = "",
                   patterns: list[str] | None = None) -> dict[str, Any]:
        listed = patterns if patterns is not None else []
        if not isinstance(listed, (list, tuple)) or not all(isinstance(item, str) and item for item in listed):
            raise ValueError("patterns must be a list of non-empty expressions")
        labelled = bool(listed)
        single = None if pattern in (None, "") else pattern
        # Both given: all are searched. ``patterns`` stays first, so the labels in the hits are the caller's positions.
        wanted = [*listed, *([single] if single is not None else [])]
        if labelled:
            wanted = list(dict.fromkeys(wanted))
        if not wanted:
            raise ValueError("Give pattern or patterns")
        if len(wanted) > MAX_PATTERNS:
            raise ValueError(f"Give at most {MAX_PATTERNS} expressions in pattern and patterns together")
        flags = re.IGNORECASE if ignore_case else 0
        expressions = [re.compile(item, flags) for item in wanted]
        path = path or "."
        start = await workspace.authorize(path, "read")
        if not start.exists():
            raise FileNotFoundError(path)
        stop = threading.Event()
        try:
            found = await asyncio.to_thread(_search, workspace, expressions, start, glob or "", after or "", stop,
                                            labelled, first_suffixes)
        finally:
            stop.set()  # a cancelled call must not leave the thread searching
        if labelled and single is not None:
            found["pattern_merged"] = ("pattern was searched together with patterns; pattern_hits lists every "
                                       "expression searched")
        return found

    order_note = (f"Files ending in {', '.join(first_suffixes)} are searched before all others; when a search stops early, "
                  "search_first_done says whether all of those were searched. " if first_suffixes else "")
    pair = {"type": "array", "items": {"type": "integer"}}
    return [
        Tool("read", f"Read a text file in the workspace as numbered lines (line number, tab, text). One span: offset "
                     "and limit. Several spans in one call: ranges alone; "
                     "offset and limit next to it are ignored and named in ignored. total_lines is the length of the file. "
                     "truncated means a limit cost output: truncated_by says which (limit, result_chars, or line_chars "
                     f"for a line cut at {MAX_LINE_CHARS} characters), and a window with status not_read did not fit in "
                     f"the {MAX_RESULT_CHARS}-character result at all. next_offset is where the rest of the file starts. "
                     "Independent read and grep calls can be sent together in one turn.",
             _schema(["path"], path=_string("File path relative to the workspace"),
                     offset=_integer("First line to read, starting at 1; omit when unused"),
                     limit=_integer(f"Number of lines, at most {MAX_READ_LINES}, which is also what you get without it; omit when unused"),
                     ranges={"type": "array", "items": pair,
                             "description": f"Up to {MAX_RANGES} [first, last] line pairs, instead of offset and "
                                            "limit (they are ignored when ranges is given); omit when unused"}),
             read),
        Tool("grep", "Search file contents with a Python regular expression (pattern), or several in one call "
                     "(patterns); both given are all searched. Hits read file:line:text, or file:line:[i] text with "
                     "patterns, i being the positions in the searched expressions that matched (patterns, then pattern if "
                     f"both are given). A line is shown up to {MAX_MATCH_CHARS} characters. A page holds at most "
                     f"{MAX_MATCHES} matches and {MAX_RESULT_CHARS} characters, and a search stops after about "
                     f"{GREP_TIME_S:g} seconds: a truncated result with next_after has not searched everything, so call "
                     f"again with after set to it. {order_note}Independent read and grep calls can be sent together in one turn.",
             _schema([], pattern=_string("Regular expression; omit when unused"),
                     path={**_string("File or directory; omit for the whole workspace"), "default": "."},
                     glob=_string("Only files whose name or path matches, such as *.py; omit when unused"),
                     ignore_case={"type": "boolean", "default": False},
                     after=_string("next_after of the previous call; omit when unused"),
                     patterns={"type": "array", "items": {"type": "string"},
                               "description": f"Up to {MAX_PATTERNS} expressions, instead of or together with pattern; "
                                              "omit when unused"}), grep),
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

    async def run(*args: Any, timeout_s: int | None = DEFAULT_COMMAND_TIMEOUT_S, **arguments: Any) -> dict[str, Any]:
        timeout_s = timeout_s or DEFAULT_COMMAND_TIMEOUT_S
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
        Tool("write", "Create or replace a UTF-8 text file in the workspace; missing directories are created.",
             _schema(["path", "content"], path=_string("File path"), content=_string("Complete new content")),
             write, effects=writes),
        Tool("edit", "Replace exact text in a file; the file keeps its line endings. The text must occur once unless replace_all is true; "
                    "replacements is how many were made.",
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
