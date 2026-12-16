# PyHarness

PyHarness lets you put a tool-using LLM agent inside your own Python application. You give it a model, the tools the
agent may use and the limits it must respect. It runs the conversation on your event loop, asks you before anything
risky, and reports every step as an event. No server, database or GUI is needed.
It supports [progressive disclosure of tools](#progressive-disclosure-of-tools): the model is offered only the tools
that apply now.

## Install

Python 3.10 or later.

```sh
pip install .                              # from a checkout
pip install pyharness-0.1.0-py3-none-any.whl   # or from a built wheel
```

The only dependencies are `httpx` and `pydantic`.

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

## Concepts

### Tools ([examples/02_custom_tool.py](examples/02_custom_tool.py))

A `Tool` is a name, a description, a JSON schema for its arguments and a handler (sync or async). The return value goes to
the model as JSON. An exception does not end the run: the model is told the tool failed and can try something else.
`effects` says what a tool does outside the conversation: `read` (the default), `write`, `exec`, `network`, `destructive`.

### Progressive disclosure of tools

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

### Limits and budgets ([examples/03_budgets_and_limits.py](examples/03_budgets_and_limits.py))

```python
from pyharness import Policy

policy = Policy(max_tool_calls=8, deadline_s=60, max_total_tokens=50_000, max_usd=0.10)
session = Session(client, tools, policy, pricing=m.pricing)   # max_usd needs the pricing
```

Limits are checked before every request and every tool call. When one is reached, no further tool runs and the model is
asked for its final answer from what it has. `tool_output_chars` and `conversation_tool_chars` cap what tools may return
(a `truncated` marker says so), and `context_window` stops tool use before the model's window overflows.

Budgets that outlive one run (per day, week or month, across runs and processes) are in [Advanced](#advanced).

### Approvals and file access ([examples/05_steering_and_approvals.py](examples/05_steering_and_approvals.py))

A tool whose effects are in `Policy.ask_for` (everything except `read`, by default) needs an `approve(name, arguments)`
callback, sync or async, which is called before every use; a session that has such a tool and no callback refuses to be
built. `Policy(deny=frozenset({"network"}))` refuses tools with those effects outright.

The built-in file and command tools take an `Access` object that decides per file and per command, and can ask your user:

```python
from pyharness import Policy
from pyharness.access import Access
from pyharness.tools.workspace import workspace_tools

def confirm(request):                      # request.describe() is a line to show, e.g. "Change: /repo/a.py"
    return input(request.describe() + "? [y/N] ") == "y"

tools = workspace_tools("/path/to/repo", write=True, access=Access(ask=confirm))   # one Access per run
session = Session(client, tools, Policy(ask_for=frozenset()))                      # Access already asks
```

By default `Access` allows reading the workspace and sandboxed commands, and asks about writing, reading outside the
workspace and commands without a sandbox. Without `ask`, anything that needs an answer is refused.

### Checking answers: hooks ([examples/04_hooks.py](examples/04_hooks.py))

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
`finish_notice` replaces the instruction sent when a limit ends the tool loop.

### Steering a running turn ([examples/05_steering_and_approvals.py](examples/05_steering_and_approvals.py))

```python
run = session.send("find the bug")
message = run.steer("the length comes from the network")   # on the event loop that runs the turn
await run
print(message.status, message.reason)                       # "delivered", or "undelivered" and why
```

The message is added as a user turn before the next model request. Only your application should steer: never pass tool or
model output to `steer`. It grants nothing; tools, policy and approval are unchanged. From another thread use
`loop.call_soon_threadsafe(run.steer, text)`.

### Sessions, transcripts and compaction ([examples/06_sessions_and_transcripts.py](examples/06_sessions_and_transcripts.py))

`session.run(prompt)` is one isolated conversation. `session.send(message)` continues the session's own history, one turn at
a time. `Session(..., transcript="chat.jsonl")` saves the conversation and reloads it next time. `Compaction(max_tokens=...,
keep_turns=2)` shrinks a long history between turns: old tool output first, then a model-written summary.
`session.call_tool(name, arguments)` runs one tool without a model. To offer only some tools at a time, see
[Progressive disclosure of tools](#progressive-disclosure-of-tools).

### Events

`run()` and `send()` return an `AgentRun`. Await it for the `RunResult` (`text`, `tool_calls`), or iterate it for events:

```python
async with session.run("...") as run:
    async for event in run:                 # event.kind and event.data
        print(event.kind)
    result = await run
```

Kinds include `turn_start`, `tool_start`, `tool_end`, `usage`, `approval_request`, `approval`, `tool_unavailable`,
`steering`, `answer_rejected`, `compaction` and `text`. Leaving the `async with` cancels unfinished work.

### Testing without a model ([examples/offline_testing_with_scripted_model.py](examples/offline_testing_with_scripted_model.py))

```python
from pyharness.testing import ScriptedCall, ScriptedModel, ScriptedReply

model = ScriptedModel([ScriptedReply(calls=[ScriptedCall("1", "count_words", {"text": "a b"})]), "Two words."])
result = await Session(model, [count_words]).run("Count.")
```

`ScriptedModel` replays replies through the same tool loop a real model uses, so your tools, limits, approvals and hooks
behave as in production. It needs no key and sends nothing.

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

## Safety

- Nothing is enabled by default: the agent can use only the tools you pass.
- `workspace_tools(root)` resolves every path (`..` and symlinks included) and refuses anything outside `root` unless your
  `Access` allows it. Its `bash` runs in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox where the system
  has one (Linux): no network, none of your environment variables, the workspace read-only unless `write=True`, a
  private `/tmp`. Without a sandbox, commands run with your user's permissions, so every call needs approval.
  `workspace_write_tools(root)` without a `sandbox` is always unprotected.
- Anything inside the workspace can be read by the agent, `.env` files included. Point it at a narrow directory.
- Approval grants permission; it does not isolate a tool. Supply only tools you authorize.
- Prompts and replies are written to disk only if you ask: `LLMClient(audit_log_dir=...)` writes an audit log and
  `Session(transcript=...)` a transcript. Both hold full conversations, never the API key. Treat them as sensitive.

## Advanced

**Named prompt tasks and model tiers.** `pyharness.service.LLMService` runs named tasks (system prompt, template, model
settings from a `PromptCatalog`) on a model, and `pyharness.router.TieredLLMService` routes tasks to tiers. A `Session`
can run on a task with `service.task_model("task")`. Both share the client, retries, usage and audit logs.

**Durable budgets.** A `UsageLedger` stores totals in your own store and enforces soft (warn) and hard (stop) limits per
`run`, `day`, `week`, `month` or `all`. You choose the windows and their names:

```python
from pyharness import TokenPricing
from pyharness.budgets import BudgetWindow, LLMBudgets, UsageLedger
from pyharness.prompts import PromptCatalog
from pyharness.service import LLMService
from pyharness.usage import TokenTracker

# store: your object with add_llm_usage(rows) and load_llm_usage(*, run_key=None, from_date=None) (pyharness.budgets.UsageStore)
windows = (BudgetWindow(name="day", period="day", label="today", soft_usd=4.0, hard_usd=5.0),)
ledger = UsageLedger(store, LLMBudgets(windows=windows))
tracker = TokenTracker()
tracker.set_sink(ledger.record)
service = LLMService(client, m.model_name, m.pricing, PromptCatalog({"ask": {"system": "Be brief.", "template": "{question}"}}),
                     tracker=tracker)
service.set_request_gate(ledger.before_request)   # raises BudgetExceededError before a request over a hard limit
answer = await service.execute_task("ask", {"question": "hi"})
ledger.close()                                     # persists what is pending
```

Durable budgets apply to requests made through `LLMService`; a plain `Session` is bounded by its `Policy`.

**Request timeouts.** The model capability `timeout_s` bounds each request; `tool_round_timeout` sets a shorter bound for tool
rounds. Calling the client directly, pass `RequestOptions(timeout=...)`.

**Audit log.** `python -m pyharness.audit manifest.jsonl [--verify-only]` verifies and replays an audit manifest without
calling a model.

## Contributing

```sh
pip install -e ".[dev]"
python -m unittest discover -s tests
```

The suite runs offline and needs no key. Report security problems as described in [SECURITY.md](SECURITY.md).

## License

MIT, see [LICENSE](LICENSE).
