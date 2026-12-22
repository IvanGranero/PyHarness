# Changelog

## 0.1.0 (unreleased)

First release. The public API is alpha: the names exported from `pyharness` and the documented modules are kept
compatible where possible, but carry no stable-version guarantee yet.

### Included

- `Session`: tool-using conversations on your event loop (`run`, `send`, `call_tool`, `add_exchange`), events, optional
  transcripts and compaction.
- `Policy`: tool-call, output, deadline, token and USD limits; `ask_for` and `deny` by tool effect.
- `LoopHooks` (answer validation, finish notice) and steering of a running turn (`AgentRun.steer`).
- `Session(..., unavailable=...)` offers only the tools that apply right now.
- `AgentRun.finish(notice=None)` ends tool use and asks for the final answer from the results so far; `LoopHooks.finish_notice`
  may be a function of the reason (`tool_calls`, `output`, `deadline`, `budget`, `context`, `finish`).
- `LLMClient` for Chat Completions, Responses and Anthropic Messages / Vertex endpoints; `load_catalog` for `models.json`
  (see `models.example.json`).
- `pyharness.access.Access`: allow / ask / deny rules and an `ask` callback for the workspace tools.
- `pyharness.sandbox.Sandbox` and `pyharness.tools.workspace` (`read`, `grep`, `bash`, `write`, `edit`); `bash` runs in a
  bubblewrap sandbox where available.
- Commands get the host application's Python (and virtual environment) as `python`; `Sandbox.detect(python=..., network=...)`.
- `command_tool` builds a host's own command tool with the sandbox, approval and limits of `bash`.
- On Windows `bash` uses Git Bash when installed, else PowerShell; `PYHARNESS_SHELL` overrides the shell.
- Tools that do nested work: `Tool.deadline_s` (a budget of the tool's own), spending of nested sessions and
  `pyharness.charge` counted toward the turn's limits, and `pyharness.emit` (thread-safe) for events from handlers.
- `UsageLedger` and `LLMBudgets`: host-declared budget windows (`run`, `day`, `week`, `month`, `all`) with soft and hard limits.
- `pyharness.testing.ScriptedModel` for offline tests.
- Named prompt tasks and tiers: `pyharness.service`, `pyharness.router`.

### Added

- `grep(patterns=[...])` and `read(ranges=[[first, last], ...])`: several searches or spans in one call, each accounted
  for. `truncated_by`, `next_offset` and `lines_cut` say what was lost and where to continue.
- `RunResult.ended_by`, `not_run` and `answer_recovered`; `usage["truncation_recovery"]` from `LLMClient`.
- Unknown usage: requests that may have been billed but returned no usage are counted (`unknown_calls`), never estimated.
  `generate_chat(request_unknown_usage_callback=...)`, `execute_task(unknown_usage_callback=...)`, a `usage_unknown`
  event, `Session.unknown_usage_requests` and `ProviderConnectionError.may_have_been_billed`.
- Transcripts record tool calls as they happen. A turn cut off by a crash is restored; calls that were running are answered
  `interrupted` (`Session.interrupted_calls`) and are not run again. `LoopHooks.round_listener`.

### Changed

- `max_tool_calls` (and `hard_max_calls`) count tool rounds: a reply with tool calls counts once, however many it holds.
  Its calls run together, also in a `Session` (before: one at a time), except those of a tool with an effect other than
  `read`, with a `deadline_s` or needing approval. `LoopHooks.runs_concurrently`. The notices to the model say "rounds".
- A turn that is cancelled or fails in the middle of a tool round keeps that round: finished calls with their results,
  running ones answered `interrupted` and listed in `Session.interrupted_calls` (before: the whole round was dropped).
- `AgentRun.cancel()` is safe from any thread (before: from a worker thread the cancellation was not noticed until
  something else woke the loop, so the turn could hang).

- An empty value of an optional argument of the workspace tools (`null`, `0` for `offset`/`limit`, `[]`, `""` where it
  means nothing) is the same as leaving it out: `read` with `ranges: []` reads with `offset` and `limit`, and
  `timeout_s: null` uses the default. `grep` with `pattern` and `patterns` searches all of them (at most 20 together)
  instead of failing. `read_request` gives a host that wraps `read` the same reading of its arguments.
- `read` with non-empty `ranges` reads the ranges and ignores `offset` and `limit` next to them instead of failing
  (models send the schema default `offset: 1` and `limit: 1` along with `ranges`). The result names the ignored
  arguments that would have changed a plain read in `ignored`; `read_request` returns `(1, None, ranges)` for such a call.
  The `read` schema no longer shows `"default": 1` for `offset`. Invalid ranges are still refused.
- The `read`, `grep`, `write` and `edit` descriptions now say what the tools do and return: result shape, `truncated_by`,
  `ignored`, `not_read`, the line, match, result and time limits (built from the constants that enforce them), that `write`
  creates directories and `edit` keeps line endings. A host appends its own limits and conventions to the description
  instead of replacing it.
- A call that meets the conversation's tool-output budget is answered, never failed. A result that finishes after the budget
  was used up is replaced by a fixed marker (`{"truncated": true, "hint": ...}`, at most one marker per call over the
  budget); a call that starts after it is answered `{"status": "not_run", "executed": false, "reason": "output"}`. Before,
  both raised "Tool-output character budget exhausted" and the error output of the failed call raised again. A result cut
  to the per-call limit says how to narrow the request (`hint`) when the envelope has room. The limits are unchanged.
- `read`'s `truncated` now means a limit cost output. A window that simply ends before the file does, or starts after
  line 1, is no longer `truncated`: use `next_offset`.
- A tool call skipped by a limit, deadline or finish request is answered `{"status": "not_run", "executed": false,
  "reason": ...}` in the conversation (before: left out in a `Session`, `"budget_exhausted"` elsewhere). Its
  `tool_actions` entry now holds that output and a `reason`. `executed` is unchanged.
- An adaptive tool budget that ends because calls bring nothing new says so, not that the budget is exhausted.
- A transcript with tool calls has new record types that earlier versions cannot read.

Applications upgrading from an earlier revision: see [MIGRATION.md](MIGRATION.md).

### Removed before release

- CodeAct (`tools/codeact.py`, `tools/python_sandbox.py`): an agent runs code with `bash` in the sandbox. `find` and `ls` are
  gone; `shell` is now `bash`.
- Modules left over from an earlier application: `app_events`, `contracts`, `response_parser`, `agent_loop`, and the
  catalog helpers `resolve_models` and `legacy_model_selections`.
- The monthly and fixed run / daily / project budget fields: budgets are host-declared windows.
- `Tool.mutating`: use `Tool.effects` and `Policy`.

### Moved

- `pyharness.providers.scripted` is now `pyharness.testing`.

### Notes

- The built-in notices sent when the tool budget ends, or after a tool call written as text, no longer ask for JSON. A host
  that relies on that wording sets `LoopHooks.finish_notice` or states the answer format in its own prompt.
