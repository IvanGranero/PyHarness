"""CodeAct agent: a coding-tier model that other agents call as a tool (``codeact``).

The caller hands over one to five related questions about the repository. The ``codeact_agent`` task (tier ``coding``)
writes small Python programs and runs them through the sandbox in ``python_sandbox.run_python``, reusing one program or pass
for several questions. The reply is a hypothesis: ``trust`` is always ``model`` and ``executions`` carries the program
output that backs it. Every question gets its own result; a question the model leaves unanswered is reported as
``insufficient_evidence``, never dropped. Every output is size-capped with an explicit ``truncated`` marker, and a failure
is returned as a record with ``failure_class``, never raised into the calling agent.
"""

from __future__ import annotations

import itertools
import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pyharness.outcomes import classify_failure
from pyharness.tools.python_sandbox import AdhocFeedbackStore, run_python
from pyharness.response_parser import extract_json_object

logger = logging.getLogger(__name__)

# What a calling agent is offered.
MAX_QUESTIONS = 5

CODEACT_TOOL = {
    "type": "function",
    "name": "codeact",
    "description": (
        "Ask a coding agent to compute facts about the repository by writing and running Python (parse a config table, "
        "count or cross-reference matches, find where something is defined). List each lookup as its own entry in "
        "questions (1 to 5, related ones together: they share one run and are cheaper than separate calls) and put the "
        "facts it needs in context. Returns a result per question (status, answer, evidence with path, line and excerpt) "
        "and the program output. Answers are leads backed by that output, not proof. Counts as one tool call."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "questions": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": MAX_QUESTIONS},
            "context": {"type": "string"},
            "purpose": {"type": "string"},
        },
        "required": ["questions", "purpose"],
    },
}

TASK_NAME = "codeact_agent"
STATUSES = ("answered", "insufficient_evidence", "failed")
MAX_QUESTION_CHARS = 1000
MAX_CONTEXT_CHARS = 6000
MAX_ANSWER_CHARS = 1000
MAX_EVIDENCE = 10  # per question
MAX_EXCERPT_CHARS = 200
MAX_EXECUTIONS = 10
MAX_EXECUTION_CODE_CHARS = 2000
MAX_EXECUTION_OUTPUT_CHARS = 1500
MAX_TEXT_CHARS = 800

# The only tool the coding agent itself gets: the sandbox, never the evidence tools or the graph.
RUN_PYTHON_TOOL = {
    "type": "function",
    "name": "run_python",
    "description": (
        "Run a short Python 3 program (stdlib only, no network, cannot write files, 20 s limit). The repository is "
        "under the REPO_ROOT environment variable. print() the result; output is capped."
    ),
    "parameters": {
        "type": "object",
        "properties": {"code": {"type": "string"}, "purpose": {"type": "string"}},
        "required": ["code", "purpose"],
    },
}

def _clip(value: Any, limit: int) -> tuple[str, bool]:
    text = value if isinstance(value, str) else ("" if value is None else str(value))
    return (text[:limit], True) if len(text) > limit else (text, False)


class CodeActRunner:
    """Runs the ``codeact_agent`` task for one calling context (``caller`` names it in logs and the feedback store)."""

    _sequence = itertools.count(1)

    def __init__(
        self,
        llm: Any,
        repository_root: str | Path | None,
        feedback: AdhocFeedbackStore | None = None,
        caller: str = "agent",
        support_dir: str | Path | Callable[[], str | Path | None] | None = None,
        program_limit: int | None = None,
    ) -> None:
        self.llm = llm
        self.repository_root = Path(repository_root) if repository_root else None
        self.feedback = feedback
        self.caller = caller
        # Read-only helper files the host prepared for the snippets (a path, or a callable that returns one or None, called
        # once per ``run``); ``program_limit`` is the most programs one call may run (the task's tool-call budget).
        self.support_dir = support_dir
        self.program_limit = program_limit

    def _record(self, tool: str, purpose: str, tool_input: str, result: dict[str, Any]) -> None:
        if self.feedback is None:
            return
        try:
            self.feedback.record(
                tool, repository=str(self.repository_root or ""), context=f"codeact:{self.caller}",
                purpose=purpose, tool_input=tool_input, result=result,
            )
        except Exception:  # noqa: BLE001 - feedback must never break an investigation
            logger.debug("CodeAct feedback could not be recorded.", exc_info=True)

    @staticmethod
    def _no_answer(index: int, status: str, reason: str) -> dict[str, Any]:
        return {"question": index, "status": status, "answer": "", "evidence": [], "rejected_evidence": 0,
                "limitations": reason, "truncated": False}

    def _failure(
        self, failure_class: str, error: str, executions: list[dict[str, Any]], count: int = 0,
    ) -> dict[str, Any]:
        """The whole call failed: every question it carried is reported ``failed`` with the same reason."""
        error = _clip(error, MAX_TEXT_CHARS)[0]
        return {
            "status": "failed", "failure_class": failure_class, "error": error,
            "results": [self._no_answer(index, "failed", error) for index in range(1, count + 1)],
            "executions": executions, "trust": "model", "truncated": False,
        }

    def _valid_evidence_path(self, raw: Any) -> bool:
        if not isinstance(raw, str) or not raw.strip() or raw.startswith(("/", "\\")) or "\x00" in raw:
            return False
        if ".." in Path(raw.replace("\\", "/")).parts:
            return False
        if self.repository_root is None:
            return True
        try:
            (self.repository_root / raw).resolve().relative_to(self.repository_root.resolve())
        except (ValueError, OSError):
            return False
        return True

    def _validate_item(self, index: int, raw: dict[str, Any]) -> dict[str, Any] | None:
        status = raw.get("status")
        if status not in STATUSES:
            return None
        answer, answer_cut = _clip(raw.get("answer"), MAX_ANSWER_CHARS)
        limitations, limitations_cut = _clip(raw.get("limitations"), MAX_TEXT_CHARS)
        raw_evidence = raw.get("evidence")
        raw_evidence = raw_evidence if isinstance(raw_evidence, list) else []
        evidence: list[dict[str, Any]] = []
        rejected = 0
        excerpt_cut = False
        for item in raw_evidence[:MAX_EVIDENCE]:
            if not isinstance(item, dict) or not self._valid_evidence_path(item.get("path")):
                rejected += 1
                continue
            excerpt, cut = _clip(item.get("excerpt"), MAX_EXCERPT_CHARS)
            excerpt_cut = excerpt_cut or cut
            line = item.get("line")
            evidence.append({
                "path": item["path"].replace("\\", "/"),
                "line": line if isinstance(line, int) and not isinstance(line, bool) and line > 0 else None,
                "excerpt": excerpt,
            })
        return {
            "question": index, "status": status, "answer": answer, "evidence": evidence, "rejected_evidence": rejected,
            "limitations": limitations,
            "truncated": answer_cut or limitations_cut or excerpt_cut or len(raw_evidence) > MAX_EVIDENCE,
        }

    def _validate(self, parsed: dict[str, Any], executions: list[dict[str, Any]], count: int) -> dict[str, Any]:
        """Contract 1.1 returns ``results`` (one entry per question, 1-based ``question``); contract 1.0 returned a single
        ``status``/``answer``/``evidence`` object, read as the answer to question 1."""
        raw_items = parsed.get("results") if isinstance(parsed.get("results"), list) else [{**parsed, "question": 1}]
        by_index: dict[int, dict[str, Any]] = {}
        ignored = 0
        for position, raw in enumerate(raw_items, start=1):
            index = raw.get("question", position) if isinstance(raw, dict) else None
            valid = isinstance(index, int) and not isinstance(index, bool) and 1 <= index <= count and index not in by_index
            item = self._validate_item(index, raw) if valid else None
            if item is None:
                ignored += 1
                continue
            by_index[index] = item
        if not by_index:
            return self._failure(
                "schema", f"response_contract_invalid: no result with a status in {list(STATUSES)}", executions, count,
            )
        results = [
            by_index.get(index) or self._no_answer(
                index, "insufficient_evidence", "the coding agent returned no valid answer for this question",
            )
            for index in range(1, count + 1)
        ]
        statuses = {item["status"] for item in results}
        overall = "answered" if statuses == {"answered"} else "failed" if statuses == {"failed"} else "insufficient_evidence"
        final_code, code_cut = _clip(parsed.get("final_code"), MAX_EXECUTION_CODE_CHARS)
        limitations, limitations_cut = _clip(parsed.get("limitations"), MAX_TEXT_CHARS)
        return {
            "status": overall, "results": results, "ignored_results": ignored, "final_code": final_code,
            "limitations": limitations, "executions": executions, "trust": "model",
            "truncated": code_cut or limitations_cut or any(item["truncated"] for item in results),
        }

    async def run(self, questions: list[str] | str, context: str = "", purpose: str = "") -> dict[str, Any]:
        if isinstance(questions, str):
            questions = [questions]
        asked = [q.strip() for q in questions if isinstance(q, str) and q.strip()] if isinstance(questions, list) else []
        if not asked:
            return self._failure("empty", "questions must list at least one non-empty question", [])
        if len(asked) > MAX_QUESTIONS:
            return self._failure(
                "schema", f"at most {MAX_QUESTIONS} questions per call (got {len(asked)}); split them across calls",
                [], len(asked),
            )
        clipped = [_clip(q, MAX_QUESTION_CHARS) for q in asked]
        question_cut = any(cut for _, cut in clipped)
        asked = [text for text, _ in clipped]
        numbered = "\n".join(f"{index}. {text}" for index, text in enumerate(asked, start=1))
        context, context_cut = _clip(context, MAX_CONTEXT_CHARS)
        executions: list[dict[str, Any]] = []
        executions_cut = False
        programs = 0
        try:
            support = self.support_dir() if callable(self.support_dir) else self.support_dir
        except Exception:  # noqa: BLE001 - helpers are an aid: the programs still run without them
            logger.warning("CodeAct support files are unavailable (%s)", self.caller, exc_info=True)
            support = None

        def handler(name: str, arguments: Any) -> str:
            nonlocal executions_cut, programs
            if name != "run_python":
                return json.dumps({"error": f"Tool '{name}' is not available to this agent."})
            code = str((arguments or {}).get("code") or "")
            run_purpose = str((arguments or {}).get("purpose") or purpose)
            programs += 1
            result = run_python(code, self.repository_root, support)
            self._record("run_python", run_purpose, code, result)
            if len(executions) < MAX_EXECUTIONS:
                shown_code, code_cut = _clip(code, MAX_EXECUTION_CODE_CHARS)
                stdout, out_cut = _clip(result.get("stdout") or result.get("error"), MAX_EXECUTION_OUTPUT_CHARS)
                stderr, err_cut = _clip(result.get("stderr"), MAX_EXECUTION_OUTPUT_CHARS)
                executions.append({
                    "status": result.get("status"), "code": shown_code, "stdout": stdout, "stderr": stderr,
                    "truncated": bool(code_cut or out_cut or err_cut or result.get("truncated")),
                    **({"failure_class": result["failure_class"]} if result.get("failure_class") else {}),
                })
            else:
                executions_cut = True
            return json.dumps(result, ensure_ascii=False)

        context_id = f"codeact:{self.caller}:{next(self._sequence)}"
        try:
            response = await self.llm.execute_task(
                task_name=TASK_NAME,
                kwargs={"caller": self.caller, "questions": numbered, "context": context or "(none)"},
                context_id=context_id,
                tools=[RUN_PYTHON_TOOL],
                tool_handler=handler,
            )
        except Exception as exc:  # noqa: BLE001 - the caller keeps its own conversation going
            logger.warning("CodeAct call failed (%s): %s", context_id, exc)
            result = self._failure(
                classify_failure(f"{type(exc).__name__}: {exc}", provider=True), f"{type(exc).__name__}: {exc}",
                executions, len(asked),
            )
        else:
            try:
                result = self._validate(extract_json_object(response), executions, len(asked))
            except ValueError as exc:
                result = self._failure(classify_failure(str(exc)), str(exc), executions, len(asked))
        result["truncated"] = bool(result.get("truncated") or question_cut or context_cut or executions_cut)
        # Machine-readable: how many programs ran, whether the budget for them was used up, and whether a program was cut
        # short by the sandbox's time or CPU limit (its output so far is in ``executions``).
        result["programs_run"] = programs
        result["budget_exhausted"] = bool(self.program_limit and programs >= self.program_limit)
        result["timed_out_programs"] = sum(1 for item in executions if item.get("failure_class") == "timeout")
        self._record("codeact", purpose, numbered, {
            "status": result["status"], "failure_class": result.get("failure_class"),
            "results": [item["status"] for item in result["results"]],
            "answers": [item["answer"][:150] for item in result["results"]], "executions": len(executions),
        })
        return result
