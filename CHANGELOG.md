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
