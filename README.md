# PyHarness

PyHarness lets you put a tool-using LLM agent inside your own Python application. You give it a model, the tools the
agent may use and the limits it must respect. It runs the conversation on your event loop, asks you before anything
risky, and reports every step as an event. No server, database or GUI is needed.
It supports [progressive disclosure of tools](#progressive-disclosure-of-tools): the model is offered only the tools
that apply now.

## What you can do

| I want to | Section |
| --- | --- |
| Run my first agent | [Quickstart](#quickstart) |
| Connect a model and set its options | [Configuring models](#configuring-models-modelsjson) |
| Give the agent my own functions | [Tools](#tools-examples02_custom_toolpy) |
| Hold a conversation, save it, keep it small | [Sessions](#sessions-and-conversations-examples06_sessions_and_transcriptspy) |
| Show progress in my UI, or cancel | [Events](#events) |
| Cap tool calls, time, tokens and money | [Limits](#limits-examples03_budgets_and_limitspy) |
| Ask the user before anything risky | [Approvals](#approvals) |
| Let the agent read and change files | [Files](#files) |
| Let the agent run commands and Python | [Commands](#commands-and-python) |
| Offer only the tools that apply now | [Progressive disclosure](#progressive-disclosure-of-tools) |
| Reject bad answers | [Hooks](#checking-answers-hooks-examples04_hookspy) |
| Redirect the agent while it works | [Steering](#steering-a-running-turn-examples05_steering_and_approvalspy) |
| Test without a model or a key | [Testing](#testing-without-a-model-examplesoffline_testing_with_scripted_modelpy) |
| Keep prompts in a file, use cheap and strong models | [Named tasks](#named-tasks-and-model-tiers) |
| Enforce a daily or monthly spend limit | [Durable budgets](#durable-budgets) |
| Record every request | [Audit log](#audit-log) |

## Install

Python 3.10 or later.

```sh
pip install .                              # from a checkout
pip install pyharness-0.1.0-py3-none-any.whl   # or from a built wheel
```

The only dependencies are `httpx` and `pydantic`. Two programs are optional, for the command tool:
[bubblewrap](https://github.com/containers/bubblewrap) on Linux (the sandbox, for example `apt install bubblewrap`) and
[Git for Windows](https://git-scm.com/download/win) on Windows (a bash shell).

## Quickstart

1. Copy `models.example.json` to `models.json` and replace `YOUR-BMF-HOST` with your endpoint.
2. `export PYHARNESS_API_KEY="..."`
3. Run this:

```python
import asyncio, os
from pyharness import LLMClient, Session, Tool, load_catalog

async def main():
    m = load_catalog("models.json")["BMF Azure OpenAI/gpt-5-nano"]
    client = LLMClient(api_key=os.environ["PYHARNESS_API_KEY"], model_name=m.model_name, deployment=m.deployment,
                       base_url=m.base_url, api_version=m.api_version, api_style=m.api_style,
                       capabilities=m.capabilities, sticky_session_instance=m.sticky_session_instance,
                       vertex_project_id=m.vertex_project_id, vertex_region=m.vertex_region)
    count_words = Tool("count_words", "Count the words in a text.",
                       {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                       handler=lambda text: {"words": len(text.split())})
    try:
        result = await Session(client, [count_words], pricing=m.pricing).run("How many words are in 'a small example'?")
        print(result.text)
    finally:
        await client.aclose()

asyncio.run(main())
```

[examples/](examples/README.md) has the same setup in a reusable helper and one runnable file per concept below.

## Configuring models (`models.json`)

`models.json` lists providers, each with its settings and its models. Prices are USD per million tokens; they are used
for `Policy.max_usd` and for usage reports. See [models.example.json](models.example.json).

| Provider setting | Meaning |
| --- | --- |
| `base_url` | Root URL of the endpoint (required). |
| `api_style` | `chat_completions`, `responses`, `messages` or `anthropic_vertex` (required). |
| `deployment_endpoint`, `api_version` | Azure-style deployment path (each model then needs a `deployment_name`) and `api-version` query. |
| `sticky_session_instance` | Bosch Model Farm, Anthropic styles only: `"01"` or `"02"` pins requests to one backend so prompt caching works. |
| `vertex_project_id`, `vertex_region` | Required for, and only allowed with, `anthropic_vertex`. |

Each model has `model_name`, `input`, `output` and `cached` prices, and optional `capabilities` (reasoning levels, timeouts,
structured-output support).

- **PyHarness does not look for this file.** Your code passes its path to `load_catalog(path)`. The examples read
  `$PYHARNESS_MODELS` and fall back to `./models.json`.
- **API keys do not go in the file** (unknown settings are rejected). Pass the key to `LLMClient`; several keys separated
  by commas are used in turn.
- A missing or invalid file raises `ValueError` that names the file, the provider and the problem.
- The `messages` style sends `Authorization: Bearer`, as Bosch Model Farm and LiteLLM expect; it is not meant for
  `api.anthropic.com` directly.
- Keep your `models.json` out of version control (this repository's `.gitignore` already does).

`capabilities` is optional. Declare only what differs from the defaults:

| Key | Meaning (default) |
| --- | --- |
| `context_window`, `max_output` | Token limits of the model (not set). |
| `reasoning` | `supported` (true), `levels` (`none` to `high`), `counts_against_output`, `output_reserve`, `off_request`. |
| `structured_output` | `json_object` (true), `json_schema` (false). |
| `tools` | `supported`, `parallel`, `with_reasoning`, `with_structured_output` (all true). |
| `verbosity`, `temperature` | Whether verbosity is sent (false); default temperature (not set). |
| `timeout_s` | Seconds per request (300). |

[Named tasks](#named-tasks-and-model-tiers) fit their settings to these capabilities. A plain `Session` sends its
`settings` as you give them, so use only what your model accepts:

```python
session = Session(client, tools, system="You are a code reviewer. Be brief.",
                  settings={"reasoning_effort": "low", "max_output_tokens": 2000})
```

Other settings include `temperature`, `response_format="json_object"` and `tool_round_timeout` (seconds for one tool
round). `LLMClient` also takes `audit_log_dir`, `request_timeout` and `max_connections` (keep it above the number of
concurrent runs). Close it with `await client.aclose()`.

## Tools ([examples/02_custom_tool.py](examples/02_custom_tool.py))

A `Tool` is a name, a description, a JSON schema for its arguments and a handler (sync or async). The handler receives the
arguments by name and its return value goes to the model as JSON. An exception does not end the run: the model is told the
tool failed and can try something else.

```python
save_note = Tool(
    "save_note", "Save a short note.",
    {"type": "object", "properties": {"text": {"type": "string", "maxLength": 200}}, "required": ["text"]},
    handler=lambda text: {"saved": text},
    effects=frozenset({"write"}),     # this tool changes something, so the session asks before each call
)
```

| Field | Meaning |
| --- | --- |
| `effects` | What the tool does outside the conversation: `read` (default), `write`, `exec`, `network`, `destructive`. |
| `cacheable` | An identical call within the same turn returns the first result without running again. Use only for stable reads. |
| `deadline_s` | A wall-clock budget for this tool alone, in place of the turn's (none). See [Tools that do nested work](#tools-that-do-nested-work). |
| `maxLength` in the schema | A longer string argument is rejected before your handler runs. |

### Tools that do nested work

A tool may run a whole `Session` of its own, or call a paid service. Three things make that fit the turn around it:

- `Tool(..., deadline_s=600)`: the handler runs under its own 600 seconds, not what is left of the turn's `Policy.deadline_s`.
  Work inside the handler (an inner session's loop, provider retries) ends by that budget. The turn waits for the tool,
  then ends by its own deadline as usual.
- Spending counts toward the turn. A `Session` run inside a tool is added to the turn's `max_usd` and `max_total_tokens`
  automatically, at its own pricing. For other paid work, call `pyharness.charge(usd=0.02, tokens=0)`; it does nothing
  outside a run.
- `pyharness.emit(kind, **data)` sends an event to the enclosing run, from an async or a sync handler. An inner session's
  events go to the inner run; re-emit the ones you want the outer stream to show.

```python
async def investigate(question: str) -> str:
    emit("progress", step="started")
    inner = Session(client, tools, Policy(deadline_s=600), pricing=m.pricing)
    return (await inner.run(question)).text

Tool("investigate", "Look into a question in depth.", schema, investigate, deadline_s=600)
```

`pyharness.tools.text_stats.text_stats()` is a ready-made tool that only counts characters and words; it is useful as a
first test.

## Sessions and conversations ([examples/06_sessions_and_transcripts.py](examples/06_sessions_and_transcripts.py))

`Session(model, tools, policy)` takes these optional keyword arguments:

| Argument | Meaning |
| --- | --- |
| `system` | The system prompt. |
| `settings` | Model settings, see [Configuring models](#configuring-models-modelsjson). |
| `pricing` | `m.pricing`; needed for `Policy.max_usd`. |
| `approve` | Callback for tools that need [approval](#approvals). |
| `transcript` | Path of a file that saves the conversation and reloads it next time. |
| `compaction` | Shrinks a long history. |
| `hooks` | [Answer checks](#checking-answers-hooks-examples04_hookspy). |
| `unavailable` | [Which tools are offered now](#progressive-disclosure-of-tools). |

```python
result = await session.run("Count the words in 'a b'.")   # one isolated conversation
await session.send("My name is Ada.")                     # send() keeps a history
result = await session.send("What is my name?")

result.text          # the answer
result.tool_calls    # each call with name, arguments, output and whether it ran
result.ended_by      # "answer", or why tool use ended: see Limits
result.not_run       # calls the model asked for that were skipped: name, arguments, reason
result.answer_recovered   # not "" when an answer cut off by the output limit was completed with a further request
session.history      # a copy of the conversation
```

One `send` at a time per session. If a turn fails or is cancelled, the calls it ran stay in the history.

With a `transcript`, each tool call is written to the file before it runs and its result when it finishes, so a crash does
not lose the turn. On the next load, finished rounds are back in the history and a call that was still running is answered
`{"status": "interrupted", "executed": "unknown", ...}` and listed in `session.interrupted_calls`. Nothing is run again:
check what such a call did before you send the message again. A turn that is cancelled or fails while the process keeps
running is kept the same way, with or without a transcript: finished calls with their results, running ones as
`interrupted` in `session.interrupted_calls` (the next `send` clears the list). PyHarness versions before this feature cannot read a
transcript that holds turns with tool calls.

**Saving and compacting.**

```python
from pyharness import Compaction

session = Session(client, tools, transcript="chat.jsonl",
                  compaction=Compaction.for_window(128_000))   # or Compaction(max_tokens=..., keep_turns=2)
```

Before a turn, a history over the limit is shrunk: old tool output first, then a model-written summary. The last
`keep_turns` turns stay as they are. Pass `summarizer=` to have another model write the summary.

**Without a model.** `await session.call_tool("count_words", {"text": "a b"})` runs a tool through the same approvals and
limits and returns its output; add `prompt="..."` to record it in the history. `session.add_exchange(user, assistant)`
records a request and answer that your application produced itself.

## Events

`run()` and `send()` return an `AgentRun`. Await it for the result, or iterate it to follow the work:

```python
async with session.run("...") as run:
    async for event in run:                 # event.kind and event.data
        if event.kind == "tool_start":
            print(event.data["name"], event.data["arguments"])
    result = await run
```

| Kind | `event.data` |
| --- | --- |
| `turn_start` | `messages` |
| `tool_start`, `tool_end` | `name`, and `arguments` or `output` |
| `approval_request`, `approval` | `name`, and `arguments` or `approved` |
| `tool_unavailable` | `name`, `reason` |
| `usage` | `input_tokens`, `output_tokens` and details, per model request |
| `usage_unknown` | `reason`, `error_type`, `attempt`: a request that may have been billed returned no usage |
| `retry` | `attempt`, `error`, `delay_s` |
| `steering` | `text`, `status`, `reason` |
| `answer_rejected`, `answer_validator_error` | `message`, or `error` |
| `compaction` | `compacted`, `tier`, `tokens`, `tokens_after` |
| `text` | `text`, the answer |
| `done`, `error`, `cancelled` | The last event: `result`, or `error` and `exception` |

A tool may add its own kinds with `pyharness.emit` (see [Tools that do nested work](#tools-that-do-nested-work)).

`run.cancel()` stops the turn, and so does leaving the `async with` block early.

## Limits ([examples/03_budgets_and_limits.py](examples/03_budgets_and_limits.py))

```python
from pyharness import Policy

policy = Policy(max_tool_calls=8, deadline_s=60, max_total_tokens=50_000, max_usd=0.10)
session = Session(client, tools, policy, pricing=m.pricing)   # max_usd needs the pricing
```

| `Policy` field | Limits, per `run` or `send` (default) |
| --- | --- |
| `max_tool_calls` | Tool rounds: replies with tool calls, however many calls each holds (8). |
| `deadline_s` | Wall-clock seconds (none). |
| `max_total_tokens`, `max_usd` | Input plus output tokens; money (none). |
| `tool_output_chars` | Characters of one tool result (24000). |
| `conversation_tool_chars` | Characters of all tool results (160000). |
| `context_window`, `context_fraction` | Stop using tools when a request reaches this share of the window (none, 0.85). |
| `ask_for` | Effects that need approval (`write`, `exec`, `network`, `destructive`). |
| `deny` | Effects that are refused outright (none). |

The calls of one reply run together and count as one round, so a model that batches its lookups gets more done within the
same limit. Calls of a tool with an effect other than `read`, with a `deadline_s` of its own or needing approval run alone,
in the order asked. `max_tool_calls` does not bound the number of calls: the character, token, money and time limits do.

`max_usd` and `max_total_tokens` also count what a tool spends: sessions it runs, and `pyharness.charge(...)`.

When a limit is reached, no further tool runs and the model is asked for its final answer from what it has. A call it had
already asked for is answered `{"status": "not_run", "executed": false, "reason": ...}`. `result.ended_by` is `"answer"`,
`"tool_calls"`, `"stagnation"` (with an adaptive budget: calls stopped returning anything new), `"output"`, `"context"`,
`"budget"`, `"deadline"` or `"finish"`. A cut result says `truncated`. For limits across runs, see
[Durable budgets](#durable-budgets).

A request that times out, loses its connection or is cancelled may still be billed by the provider, and returns no usage.
Nothing is estimated: `max_usd` and `max_total_tokens` do not include it, `session.unknown_usage_requests` counts it and
a `usage_unknown` event reports it.

## Approvals

A tool whose effects are in `Policy.ask_for` needs an `approve(name, arguments)` callback, sync or async, which is called
before every use. A session that has such a tool and no callback refuses to be built.

```python
def approve(name, arguments):
    return input(f"{name} {arguments} - allow? [y/N] ") == "y"

session = Session(client, [save_note], approve=approve)
strict = Session(client, tools, Policy(deny=frozenset({"network"})))   # refuses to build with a network tool
```

The built-in file and command tools can decide more finely, per file and per command, with an `Access` object:

```python
from pyharness import Policy
from pyharness.access import Access
from pyharness.tools.workspace import workspace_tools

def confirm(request):                      # request.describe() is a line to show, e.g. "Change: /repo/a.py"
    return input(request.describe() + "? [y/N] ") == "y"

tools = workspace_tools("/path/to/repo", write=True, access=Access(ask=confirm))   # one Access per run
session = Session(client, tools, Policy(ask_for=frozenset()))                      # Access already asks
```

`ask_for=frozenset()` turns off the session's own question for **every** tool, so tools of your own that change things
are then not asked about.

By default `Access` allows reading the workspace and commands in a sandbox that can change nothing and has no network. It
asks about everything else. Without `ask`, anything that needs an answer is refused. An answer is remembered for that file
or exact command as long as the `Access` object lives. Write your own rules to be stricter or looser:

```python
from pyharness.access import ALLOW, ASK, DENY, default_rules

def rules(request):                        # request.action is "read", "write" or "run"; request.target the path or command
    if request.target.endswith(".env"):
        return DENY
    return default_rules(request)

access = Access(rules, ask=confirm, timeout_s=120)
```

Rules on file names apply to the file tools. A command reads files by itself, so keep secrets out of the workspace.
`access.refused` lists what was refused, with the reason.

## Files

`pyharness.tools.workspace` has tools rooted in one directory. Nothing is registered unless you pass it to a `Session`.

| Function | Tools | Needs approval |
| --- | --- | --- |
| `workspace_read_tools(root)` | `read`, `grep` | no |
| `workspace_tools(root)` | `read`, `bash` | only without a sandbox |
| `workspace_tools(root, write=True)` | `read`, `bash`, `write`, `edit` | `write` and `edit` always, and `bash` |
| `workspace_write_tools(root)` | `write`, `edit`, `bash` without a sandbox | yes |
| `bash_tool(root)` | `bash` | only without a sandbox |

`read` returns numbered lines and `grep` searches with a Python regular expression; both page through large files.
`read` takes several spans at once (`ranges=[[10, 20], [300, 340]]`; a span with no room left is reported as `not_read`),
and `grep` several expressions (`patterns=[...]`): each hit then reads `file:line:[0,2] text`, naming the patterns that
matched, and `pattern_hits` counts them for this page only.

`truncated` means a limit cost output, and `truncated_by` says which: `result_chars`, `line_chars` or `limit` for `read`;
`matches`, `chars` or `time` for `grep`, which continues with `after=next_after`. A `read` window that simply ends before
the file does is not truncated: `next_offset` is where the rest starts. `grep` counts matched lines it shortened in
`lines_cut`.
Empty pairs in `ranges` are left out and reversed ones turned round; `adjusted` names both. In a large tree with logs and
generated data, `workspace_read_tools(root, search_first=(".c", ".h"))` makes `grep` search those files before all others,
and a search that stops early says in `search_first_done` whether it got through them.
`edit` replaces exact text. Paths are resolved (`..` and symlinks included) and anything outside `root` is refused unless
your `Access` allows it.

```python
from pyharness.tools.workspace import workspace_read_tools

session = Session(client, workspace_read_tools("/path/to/repo"))   # search and read, nothing else
```

## Commands and Python

`bash` runs one command in the workspace and returns `exit_code`, `output` (long output keeps its beginning and end),
`truncated` and `sandboxed`. The model can set `timeout_s` (120 seconds by default, at most 600).

| System | Shell | Sandbox | Approval |
| --- | --- | --- | --- |
| Linux with bubblewrap | bash | yes | only if the sandbox can write or has network |
| Linux without it, macOS | bash | no | every command |
| Windows | Git Bash, else PowerShell | no | every command |

Without a sandbox a command runs with your user's permissions and environment variables. On Windows, WSL's `bash.exe` is
never used; set the `PYHARNESS_SHELL` environment variable to a program path, or pass `shell=[...]`, to choose another
shell.

### The sandbox

```python
from pyharness.sandbox import Sandbox
from pyharness.tools.workspace import workspace_tools

repo = "/path/to/repo"
sandbox = Sandbox.detect(read_roots=[repo])
print(sandbox.available, sandbox.reason)        # says why there is none, for example bubblewrap is not installed
tools = workspace_tools(repo, sandbox=sandbox)
```

A sandboxed command sees the system programs, the directories you list and your Python environment. It does not see the
rest of your home directory or your environment variables.

| `Sandbox.detect` argument | Meaning |
| --- | --- |
| `read_roots` | Directories the command may read. They must include the workspace unless `write_roots` does. |
| `write_roots` | Directories it may change. |
| `python` | Interpreter to offer (default: the one running your application); `False` for none. |
| `network` | `True` shares the host's network; commands then need approval. |

`/tmp` is private and writable. The home directory, or a directory containing it, is refused as a root.

### Python

`python` in a command is the interpreter that runs your application, with its virtual environment, read-only in the
sandbox. Install what the agent needs beforehand, or point to another environment:

```python
sandbox = Sandbox.detect(read_roots=[repo], python="/path/to/venv/bin/python")
```

The sandbox does not show packages installed with `pip install --user`, or editable installs whose source is outside its
directories.

### Your own command tools ([examples/07_python_tool.py](examples/07_python_tool.py))

`command_tool` builds a tool on the same runner as `bash`, with its sandbox, approval, time limit and output limit. Here
is a `python` tool that takes code, so the model needs no shell quoting and it works with any shell:

```python
from pyharness.tools.workspace import Command, command_tool

sandbox = Sandbox.detect(read_roots=[repo])

def build(code):
    return Command([sandbox.python_path, "-"], target=f"python: {code}", stdin=code.encode())

python = command_tool("python", "Run Python code.",
                      {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
                      build, repo, sandbox=sandbox)
```

`build` receives the tool's arguments. `Command` takes `argv`, `target`, `stdin` and `env`. `target` is what `Access`
shows the user and remembers the answer for, so put in it everything that decides what runs. Pass values to programs as
separate `argv` items rather than building a shell line from them.

## Progressive disclosure of tools

Progressive disclosure means the model sees only the tools it needs now, instead of every tool the application has.
Fewer definitions cost fewer tokens on each request and leave the model fewer wrong choices. PyHarness supports it
with the pieces below. It has no built-in tool search: your application decides what is offered.

**1. A smaller tool set per task.** The simplest form: build each `Session` with only the tools that task needs, for
example read tools for a reviewer and write tools for an implementer. Keep one place that maps a task to its tool names.

**2. Tools offered by application state.** `Session(..., unavailable=callback)`: `callback()` returns
`{tool name: reason}` for the tools that cannot be used now.

```python
rules = {"stop_job": lambda: None if job.running else "No job is running.",
         "start_job": lambda: "A job is already running." if job.running else None}

def unavailable():
    return {name: reason for name, rule in rules.items() if (reason := rule())}

session = Session(client, tools, unavailable=unavailable)
```

- It is asked once when a turn starts and once per `call_tool`, not between the tool rounds of a turn.
- A hidden tool is left out of the request. If it is called anyway, it does not run: the model receives the reason.
- Every name returned must be a tool of the session; an unknown name, or an exception in the callback, fails the turn.
- Providers key their prompt cache on the tool list, so pass the tools that are always offered first and the
  conditional ones last.

**3. Tools the model asks for.** Register every tool, hide the optional groups, and give the model one tool that loads a
group. Because the offered list is fixed for a turn, a loaded group appears in the **next** turn, so your application
sends a follow-up message:

```python
from pyharness import Session, Tool

def disclosing_session(model, core, groups, **options):
    """``core``: tools always offered. ``groups``: {group name: (one line about it, [tools])}."""
    loaded = set()

    def load_tools(group):
        if group not in groups:
            return {"error": f"Unknown group. Choose one of: {', '.join(groups)}"}
        loaded.add(group)
        return {"loaded": [t.name for t in groups[group][1]], "note": "Callable from your next turn. End this turn now."}

    menu = " ".join(f"{name}: {about}" for name, (about, _) in groups.items())
    loader = Tool("load_tools", "Make a group of tools available. Groups: " + menu,
                  {"type": "object", "properties": {"group": {"type": "string", "enum": list(groups)}},
                   "required": ["group"]}, handler=load_tools)

    def unavailable():
        return {t.name: f"Call load_tools('{name}') first." for name, (_, members) in groups.items()
                if name not in loaded for t in members}

    tools = [*core, loader, *(t for _, members in groups.values() for t in members)]
    return Session(model, tools, unavailable=unavailable, **options), loaded

async def answer(session, loaded, prompt):
    before = set(loaded)
    result = await session.send(prompt)
    while loaded != before:               # ends: each pass needs a group that was not loaded yet
        before = set(loaded)
        result = await session.send("The tools you loaded are now available. Continue with my request.")
    return result
```

Use `send`, not `run`, so the follow-up turn sees the conversation. `Policy` limits apply to each turn separately.
Loading a group grants no permission: `Policy.deny`, approval and the other guards apply to its tools as always.

**4. Results disclosed in steps.** The same idea applies to what a tool returns. Return a bounded first answer that says
it is cut and how to get more (`{"items": [...], "truncated": true, "next_offset": 40}`), and take `offset` as an
argument. A few tools that each answer a whole question in sections are often better than many narrow ones.
`Policy.tool_output_chars` cuts what is over the limit, but it cannot offer the next page; your tool can.

## Checking answers: hooks ([examples/04_hooks.py](examples/04_hooks.py))

```python
from pyharness import LoopHooks

def tests_passed(answer, tool_actions):    # tool_actions: every call so far, with name, arguments, output, executed
    ran = [a for a in tool_actions if a["name"] == "run_tests" and a["executed"]]
    return None if ran else "Run the tests before you answer."   # None accepts; text goes back to the model

hooks = LoopHooks(validate_answer=tests_passed, max_answer_repairs=2,
                  finish_notice="No more tool calls. Say what you changed and what is unverified.")
session = Session(client, tools, hooks=hooks)
```

A rejected answer is reported as an `answer_rejected` event. Answers are checked only in sessions that have tools.
`finish_notice` replaces the instruction sent when a limit ends the tool loop. It can also be a function of the reason,
`lambda reason: ...`, with `"tool_calls"`, `"output"`, `"deadline"`, `"budget"` (`max_total_tokens`, `max_usd`),
`"context"` (`context_window`) or `"finish"` (below), so that the answer can say what ended the work.

`tool_actions` also lists skipped calls (`executed: False`, with a `reason`). `round_listener=callback` hears of calls as
they happen: `{"type": "calls", "round", "calls"}` before they run and `{"type": "results", "round", "results"}` as each
finishes, for showing or saving progress. If it raises, the turn fails.

## Steering a running turn ([examples/05_steering_and_approvals.py](examples/05_steering_and_approvals.py))

```python
run = session.send("find the bug")
message = run.steer("the length comes from the network")   # on the event loop that runs the turn
await run
print(message.status, message.reason)                       # "delivered", or "undelivered" and why
```

The message is added as a user turn before the next model request. Only your application should steer: never pass tool or
model output to `steer`. It grants nothing; tools, policy and approval are unchanged. From another thread use
`loop.call_soon_threadsafe(run.steer, text)`.

## Finishing a running turn early

```python
run = session.send("find the bug")
...
run.finish()                      # on the event loop that runs the turn; True if it was taken
result = await run                # the answer, written from what was found so far
```

`finish` ends the tool use the way a limit does: calls already running complete, calls of the reply not yet started are
skipped, and the
model is asked, with no tools, for its final answer from the results so far (`finish("Write the report.")` replaces the
instruction; the first request counts). A `finish_requested` event is reported. It is for a user pressing Stop when a
partial answer is wanted; `cancel()` still ends the turn with no answer. From another thread use
`loop.call_soon_threadsafe(run.finish)`.

## Testing without a model ([examples/offline_testing_with_scripted_model.py](examples/offline_testing_with_scripted_model.py))

```python
from pyharness.testing import ScriptedCall, ScriptedModel, ScriptedReply

model = ScriptedModel([ScriptedReply(calls=[ScriptedCall("1", "count_words", {"text": "a b"})]), "Two words."])
result = await Session(model, [count_words]).run("Count.")
```

`ScriptedModel` replays replies through the same tool loop a real model uses, so your tools, limits, approvals and hooks
behave as in production. It needs no key and sends nothing.

## Named tasks and model tiers

Keep prompts and model settings in a file instead of in code. A catalog maps a task name to a `system` prompt, a
`template` with placeholders, `model_settings` and, for routing, a `tier`:

```json
{"summarize": {"system": "Be brief.", "template": "Summarize: {text}", "tier": "fast",
               "model_settings": {"max_output_tokens": 500}}}
```

```python
from pyharness.prompts import PromptCatalog
from pyharness.router import TieredLLMService
from pyharness.service import LLMService

prompts = PromptCatalog("prompts.json")          # or a dict
service = LLMService(client, m.model_name, m.pricing, prompts, capabilities=m.capabilities)
answer = await service.execute_task("summarize", {"text": "..."})

# One service per tier; each task's "tier" picks the model.
router = TieredLLMService({"fast": service, "strong": strong_service}, prompts, tiers=["fast", "strong"])
answer = await router.execute_task("summarize", {"text": "..."})
```

A `Session` can run on a task: `Session(service.task_model("chat"), tools)`. The task supplies the system prompt and each
message fills `{user_input}` in its template; `variables=callback` fills other placeholders.

**Structured answers.** Register a Pydantic model, name it in the task's settings, and validate the reply yourself. The
model must declare `structured_output.json_schema` in `models.json`:

```python
from pydantic import BaseModel
from pyharness.structured import SchemaRegistry

class Review(BaseModel):
    verdict: str
    problems: list[str]

schemas = SchemaRegistry()
schemas.register("review", Review)
catalog = PromptCatalog({"review": {"system": "Review the code.", "template": "{code}",
                                    "model_settings": {"response_schema": "review"}}})
service = LLMService(client, m.model_name, m.pricing, catalog, schemas, capabilities=m.capabilities)
review = Review.model_validate_json(await service.execute_task("review", {"code": "x = 1"}))
```

## Durable budgets

A `UsageLedger` stores totals in your own store and enforces soft (warn) and hard (stop) limits per `run`, `day`, `week`,
`month` or `all`, in USD or tokens. You choose the windows and their names. Durable budgets apply to requests made through
`LLMService`, including sessions that run on a task; a `Session` directly on an `LLMClient` is bounded by its `Policy`.

```python
from pyharness.budgets import BudgetExceededError, BudgetWindow, LLMBudgets, UsageLedger, UsageScope, usage_scope
from pyharness.usage import TokenTracker

class Store:                                       # replace with your database
    def __init__(self):
        self.rows = []

    def add_llm_usage(self, rows):
        self.rows.extend(rows)

    def load_llm_usage(self, *, run_key=None, from_date=None):
        return [r for r in self.rows if (run_key is None or r["run_key"] == run_key)
                and (from_date is None or r["usage_date"] >= from_date)]

windows = (BudgetWindow(name="day", period="day", label="today", soft_usd=4.0, hard_usd=5.0),
           BudgetWindow(name="job", period="run", hard_tokens=200_000))
ledger = UsageLedger(Store(), LLMBudgets(windows=windows))
tracker = TokenTracker()
tracker.set_sink(ledger.record)
service = LLMService(client, m.model_name, m.pricing, prompts, tracker=tracker)
service.set_request_gate(ledger.before_request)    # raises BudgetExceededError before a request over a hard limit

try:
    with usage_scope(UsageScope(run_key="job-42")):    # what a "run" window counts
        answer = await service.execute_task("summarize", {"text": "..."})
except BudgetExceededError as error:
    print(error)
print(ledger.report(run_key="job-42").windows)     # totals per window
ledger.close()                                     # persists what is pending
```

Pass `notifier=callback(breach, run_key)` to `UsageLedger` to hear about soft limits.

Requests of unknown usage (timed out, dropped, cancelled) are counted as `unknown_calls`, apart from `calls`, tokens and
cost, in the tracker, the report and the rows given to your store; a breach message names them. Add an `unknown_calls`
column to keep the count across restarts; a store that ignores it works as before.

## Audit log

`LLMClient(..., audit_log_dir="audit")` records every request and response. Verify and replay a manifest without calling
a model:

```sh
pyharness-audit audit/<name>.jsonl --verify-only
```

The logs hold full conversations; treat them as sensitive.

## Errors

| Problem | What you get |
| --- | --- |
| Bad configuration (catalog, policy, tools, missing approve callback, missing key) | `ValueError` with a message that says what to change. |
| The endpoint answers with an error (wrong key, quota) | `ProviderHTTPError` with `status_code` and `message`. |
| The endpoint is unreachable or too slow | `ProviderConnectionError` / `ProviderTimeoutError`, after retries with backoff. |
| `Policy.deadline_s` passes while a request is retried | `pyharness.errors.DeadlineExceeded`. |
| A durable budget window is exhausted | `pyharness.budgets.BudgetExceededError` (`.breach` says which). |
| A tool raises, or a call is refused or unavailable | Not raised: the model receives `{"error": ...}` and carries on. |

The `Provider*` classes are in `pyharness.providers.client`.
| `Access` refuses a tool call | Not raised: the model is told; `access.refused` lists it. |

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| "These tools ... need an approve callback" | Pass `approve=` to the `Session`, or use `Access` as in [Approvals](#approvals). |
| `bash` needs approval on Linux | Install bubblewrap; `Sandbox.detect().reason` says what is missing. |
| "Read-only file system" in a command | The workspace is read-only; use `workspace_tools(root, write=True)`. |
| A package is missing in a command | Pass `python=` to `Sandbox.detect` with the environment that has it. |
| `pip install` or a download fails | The sandbox has no network unless you pass `network=True`. |

## Safety

- Nothing is enabled by default: the agent can use only the tools you pass.
- `workspace_tools(root)` resolves every path (`..` and symlinks included) and refuses anything outside `root` unless your
  `Access` allows it. Its `bash` runs in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox where the system
  has one (Linux): no network unless you ask for it, none of your environment variables, the workspace read-only unless
  `write=True`, a private `/tmp`, and the Python environment of your application read-only. Without a sandbox, commands
  run with your user's permissions, so every call needs approval.
  `workspace_write_tools(root)` without a `sandbox` is always unprotected.
- Anything inside the workspace can be read by the agent, `.env` files included. Point it at a narrow directory.
- Approval grants permission; it does not isolate a tool. Supply only tools you authorize.
- Prompts and replies are written to disk only if you ask: `LLMClient(audit_log_dir=...)` writes an audit log and
  `Session(transcript=...)` a transcript. Both hold full conversations, never the API key. Treat them as sensitive.

## Upgrading

[MIGRATION.md](MIGRATION.md) says what an application built on PyHarness has to change after an update. Read it before you
move a pinned revision: some behaviour changes do not raise an error.

## Contributing

```sh
pip install -e ".[dev]"
python -m unittest discover -s tests
```

The suite runs offline and needs no key. Report security problems as described in [SECURITY.md](SECURITY.md).

## License

MIT, see [LICENSE](LICENSE).
