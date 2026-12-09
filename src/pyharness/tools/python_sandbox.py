"""Ad-hoc evidence tools for gaps the fixed tool set does not cover.

``run_python``: a small Python snippet run in a resource-limited subprocess; only the coding agent in ``codeact.py``
calls it. A host may hand it one read-only ``support_dir`` (data and helper modules it prepared): it is importable from
the snippet and named by ``SUPPORT_DIR``; the snippet still cannot write. ``AdhocFeedbackStore`` records every use of an ad-hoc tool in a local
SQLite file the host chooses, so the gaps agents work around can be promoted to real tools later. The Python sandbox is a best-effort guard (CPU, memory, file-size and time limits,
no network when user namespaces are available, repository exposed read-only by path), not a security boundary against
hostile code.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

try:
    import resource  # Unix-only stdlib: CPU/memory/file-size/process limits for the sandbox
except ImportError:  # Windows has no `resource` module and no `preexec_fn`; limits are skipped there
    resource = None

MAX_OUTPUT_CHARS = 8000
PYTHON_TIMEOUT_S = 20
PYTHON_MEMORY_BYTES = 512 * 1024 * 1024

_WRAPPER = (
    "import os, runpy, sys\n"
    "sys.path[:] = [p for p in sys.path if p]\n"
    "if os.environ.get('SUPPORT_DIR'):\n"
    "    sys.path.insert(0, os.environ['SUPPORT_DIR'])\n"
    "runpy.run_path(sys.argv[1], run_name='__main__')\n"
)
# The CPU limit is a hard limit: the child is killed (SIGKILL, or SIGXCPU) with whatever it printed already.
_CPU_KILLED = (-9, -24)
TIMEOUT_HINT = (
    "The program ran out of time; its output so far is returned. Narrow the search (one folder, one file type, a list of "
    "candidate files from a first cheap pass) or use the helper modules instead of reading every file in Python."
)


def _limits() -> None:
    """Runs in the child before exec; only used when `resource` exists (see `run_python`)."""
    resource.setrlimit(resource.RLIMIT_CPU, (PYTHON_TIMEOUT_S, PYTHON_TIMEOUT_S))
    resource.setrlimit(resource.RLIMIT_AS, (PYTHON_MEMORY_BYTES, PYTHON_MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # no file can grow: the snippet cannot write
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))


def _text(value: Any) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")


def _timed_out(exc: subprocess.TimeoutExpired, isolated: bool) -> dict[str, Any]:
    out = _text(exc.stdout)
    return {
        "status": "error", "failure_class": "timeout", "error": f"timed out after {PYTHON_TIMEOUT_S + 5}s", "hint": TIMEOUT_HINT,
        "returncode": None, "stdout": out[:MAX_OUTPUT_CHARS], "stderr": _text(exc.stderr)[-2000:],
        "truncated": len(out) > MAX_OUTPUT_CHARS, "network_isolated": isolated, "resource_limits": resource is not None,
    }


def run_python(code: str, repository_root: str | Path | None, support_dir: str | Path | None = None) -> dict[str, Any]:
    """Run ``code`` with ``-I`` in a limited subprocess. ``REPO_ROOT`` is in the environment; print results to stdout.

    ``support_dir`` (optional) goes first on the snippet's import path and is named by ``SUPPORT_DIR``. A program that runs
    out of time or CPU is reported ``failure_class: timeout`` with its output so far and a hint to narrow the search."""
    if not isinstance(code, str) or not code.strip():
        return {"status": "refused", "error": "code is empty"}
    if len(code) > 8000:
        return {"status": "refused", "error": "code exceeds 8000 characters"}
    with tempfile.TemporaryDirectory(prefix="adhoc_py_") as scratch:
        script = Path(scratch) / "snippet.py"
        script.write_text(code, encoding="utf-8")
        command = [sys.executable, "-I", "-u", "-c", _WRAPPER, str(script)]  # -u: output printed before a kill survives
        isolated = False
        if shutil.which("unshare"):
            command = ["unshare", "-rn", *command]  # new user + network namespace: no network
            isolated = True
        env = {"PATH": "/usr/bin:/bin", "REPO_ROOT": str(repository_root or ""), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        if support_dir:
            env["SUPPORT_DIR"] = str(support_dir)
        if os.name == "nt":  # Windows cannot start Python without these
            env.update({key: os.environ[key] for key in ("SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP") if key in os.environ})
        # `preexec_fn` (and `resource`) are Unix-only; on Windows the subprocess runs without the extra limits.
        preexec = _limits if resource is not None else None
        started = time.monotonic()
        try:
            done = subprocess.run(command, cwd=scratch, env=env, capture_output=True, timeout=PYTHON_TIMEOUT_S + 5,
                                  preexec_fn=preexec, text=True, errors="replace")
        except subprocess.TimeoutExpired as exc:
            return _timed_out(exc, isolated)
        if isolated and done.returncode != 0 and "unshare" in (done.stderr or "")[:200]:
            # user namespaces unavailable here: rerun without network isolation rather than fail the tool
            try:
                done = subprocess.run(command[2:], cwd=scratch, env=env, capture_output=True, timeout=PYTHON_TIMEOUT_S + 5,
                                      preexec_fn=preexec, text=True, errors="replace")
                isolated = False
            except subprocess.TimeoutExpired as exc:
                return _timed_out(exc, isolated)
    out, err = done.stdout or "", done.stderr or ""
    seconds = round(time.monotonic() - started, 2)
    result = {
        "status": "ok" if done.returncode == 0 else "error", "returncode": done.returncode,
        "stdout": out[:MAX_OUTPUT_CHARS], "stderr": err[-2000:], "truncated": len(out) > MAX_OUTPUT_CHARS,
        "network_isolated": isolated, "resource_limits": resource is not None, "seconds": seconds,
    }
    if done.returncode in _CPU_KILLED and seconds >= PYTHON_TIMEOUT_S - 2:
        result.update({"failure_class": "timeout", "error": f"stopped after {PYTHON_TIMEOUT_S}s of CPU time", "hint": TIMEOUT_HINT})
    return result


class AdhocFeedbackStore:
    """Append-only SQLite log of ad-hoc tool use. Local file only."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS adhoc_tool_use (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, tool TEXT, "
                "repository TEXT, context TEXT, purpose TEXT, input TEXT, status TEXT, output_preview TEXT)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def record(self, tool: str, *, repository: str, context: str, purpose: str, tool_input: str, result: dict[str, Any]) -> None:
        preview = json.dumps({k: v for k, v in result.items() if k not in {"rows"}}, default=str)[:600]
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO adhoc_tool_use (created_at, tool, repository, context, purpose, input, status, output_preview) "
                "VALUES (datetime('now'), ?, ?, ?, ?, ?, ?, ?)",
                (tool, repository, context[:200], purpose[:500], tool_input[:8000], str(result.get("status")), preview),
            )

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute("SELECT * FROM adhoc_tool_use ORDER BY id DESC LIMIT ?", (limit,))]
