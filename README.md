# PyHarness

PyHarness is an alpha Python library for embedding tool-using agents in an application. The host supplies the model, tools, approval policy and event loop. It does not need a database or a GUI.

## Install and try

From a checkout, Python 3.10 or later:

```sh
python -m pip install .
python examples/scripted_agent.py
```

The example runs offline and needs no credentials. It demonstrates a caller-supplied tool and a scripted model.
For a real model, pass an `LLMClient` (Chat Completions, Responses or Anthropic Messages; the host supplies credentials and
configuration and closes it with `await client.aclose()`). Replies are not streamed. A `Session` and a named prompt task
(`pyharness.service`) run on the same client and the same tool loop, so retries, prompt caching, usage and audit logs apply to both.

## Embedding

- Construct `Session(model, tools, ...)` on the host's terms. Create `run()` or `send()` on a running event loop:
  the returned `AgentRun` is awaitable, an async event iterator and an async context manager. Exiting that context
  cancels unfinished work and waits for cleanup.
- `run()` starts an isolated conversation; `send()` continues session history, with one turn at a time. Optional
  JSONL transcripts reload history; treat transcript files as sensitive application data.
- `Tool` supplies a name, description, JSON-schema parameters, a handler and its `effects` (`read` by default; `write`,
  `exec`, `network`, `destructive`). `Policy` is the one guardrail input of a session:
  - `max_tool_calls`, `tool_output_chars`, `conversation_tool_chars` bound tool use; every cap carries a `truncated` marker.
  - `deadline_s`, `max_total_tokens` and `max_usd` (the last needs the session's `pricing`) bound a turn. They are checked
    before every request and every tool call: when one is reached, no further tool call runs and the model is asked for its
    final answer from the results so far (a `deadline_finalize` or `budget_finalize` degradation is recorded). The request
    that crosses a budget completes; a request already in flight runs to its own timeout, and a failed request is not retried
    after the deadline (`DeadlineExceeded`).
  - `context_window` (tokens) with `context_fraction` (default 0.85) stops tool use before the model's window overflows:
    once a request's measured input reaches that share, the model is asked for its final answer (`context_finalize`).
  - `ask_for` names the effects whose tools need the `approve` callback before every call (default: all but `read`, never
    approved by default); `deny` names effects whose tools cannot be registered.
- `Compaction(max_tokens, keep_turns)` (or `Compaction.for_window(context_window, 0.7)`) shrinks a long `send()` history before
  a turn, using the larger of a character estimate and the last request's measured tokens. Tier 1 replaces old tool outputs
  with a marked digest; if that is not enough a structured summary is requested from the model; if that fails the digest
  stands. The system prompt, the tools and the last `keep_turns` turns are never compacted. Compaction runs between turns,
  not inside a turn's tool loop. `Compaction(summarizer=..., prompt=...)` lets the host write the summary with a model of its own.
- `Session(..., unavailable=callback)` offers only what applies right now: `callback()` returns `{tool name: reason}` for
  the tools that cannot be used. It is asked once when a turn starts and once per `call_tool`. The model is offered the
  other tools in their registered order; a call to a named tool is refused with the reason (a `tool_unavailable` event,
  then the usual refused tool result), before any approval is asked. Naming an unregistered tool, or an exception from
  the callback, fails the turn or call. Providers key their prompt cache on the tool list, so keep tools that are always
  offered first.
- `session.call_tool(name, arguments, prompt=...)` runs one tool without a model through the session's guards, approval, caps and events;
  `session.add_exchange(user, assistant)` records an answer the host produced itself.
- `llm_service.task_model("task", variables=...)` (also on `TieredLLMService`) is a catalog task as a `Model`: a `Session` on it uses
  the task's system prompt, settings, tier, usage accounting and audit record, because each request is one `execute_task`.
- A model is anything with the `Model.generate_chat` method: `LLMClient` for a real provider, `ScriptedModel` for tests (it runs the same tool loop, so limits, deadlines and answer validation behave as in production). Usage is emitted as an event.
- `pyharness.router`, `service`, `contracts`, `structured` and `tool_registry` also support existing integrations;
  configuration, prompts, keys, tier names and resource lifetimes belong to the host.

The documented top-level exports and integration modules are alpha APIs: preserve compatibility when possible, but
they are not yet covered by a stable-version guarantee. Modules or underscored names not documented here are internal.

## Steering a running turn

Send a message to a turn while it runs, to correct it, redirect it or give it more information:

```python
run = session.send("find the bug")
...
message = run.steer("the length comes from the network")   # on the run's event loop
await run
print(message.status, message.reason)                       # "delivered", or "undelivered" and why
```

- The message is added as a user turn after the tool results and before the next model request. It is only appended, so a
  cached prompt prefix stays valid.
- One that arrives while the model writes its answer is sent after that answer, and the model answers again.
- One that arrives during the tool-free request made when a budget ends, or after the turn, is `undelivered` with the
  reason. Tasks without tools and `single_tool_call` tasks cannot be steered.
- Every outcome is a `steering` event. Delivered messages are kept in the history and transcript, marked `steering`.
- Without a `Session`, pass `LoopHooks(steering=Steering(listener))` and call `put(text)`; `close(reason)` settles what is
  left when the conversation is over. A conversation that is started again needs a new `Steering`.
- Only the host steers: never pass tool output or model output to it. Steering grants nothing; tools, policy and approval
  are unchanged. From another thread, use `loop.call_soon_threadsafe(run.steer, text)`.

## Loop hooks

`LoopHooks` is the host's policy for one tool loop. Pass it as `hooks=` to `Session`, `LLMClient.generate_chat`,
`LLMService.execute_task`, `TieredLLMService.execute_task` or `AgentRuntime.execute` (with an `LLMService` behind it).

| Field | Default | Meaning |
| --- | --- | --- |
| `validate_answer(text, tool_actions)` | `None` | Checks an answer. `None` or `""` accepts it; another string is sent back as one user turn in the same conversation. May be `async`. |
| `max_answer_repairs` | `2` | How many corrections may be requested. The answer after the last one is returned unchecked. |
| `finish_notice` | `None` | Replaces the instruction sent when the tool-call budget, the tool-output budget or the deadline ends, exactly as written. |
| `steering` | `None` | A `Steering` queue: messages the user sends while the loop runs (see below). |

- `tool_actions` is a copy of the tool calls so far, each with `name`, `arguments`, `output` and `executed`.
- A correction consumes no tool call. The model may call tools again if budget remains.
- If the validator raises or returns another type, the answer is accepted; the failure is logged and reported as an
  `answer_validator_error` event. A rejected answer is reported as `answer_rejected`, so a listener knows that the
  text it just received was sent back.
- Cancelling the run cancels an `async` validator. A rejected answer and its correction enter the conversation
  together, only after the validator has returned.
- Not validated: tasks without tools, `single_tool_call` tasks, and the answer to the tool-free request made when a
  budget ends.

A coding assistant that may only say "done" after the tests passed (`python examples/loop_hooks.py`, offline):

```python
"""Offline: a coding assistant may only say it is done after the tests have passed."""

import asyncio
import json

from pyharness import LoopHooks, Session, Tool
from pyharness.providers.scripted import ScriptedCall, ScriptedModel, ScriptedReply


def tests_have_passed(text, tool_actions):
    """``None`` accepts the answer; a message sends the model back, in the same conversation."""
    runs = [json.loads(a["output"]) for a in tool_actions if a["name"] == "run_tests" and a["executed"]]
    if runs and runs[-1].get("passed"):
        return None
    return "The tests have not passed yet. Run them and fix any failure before you answer."


async def main() -> None:
    run_tests = Tool(
        name="run_tests",
        description="Run the project's test suite.",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=lambda: {"passed": True},
    )
    model = ScriptedModel([
        "Done, I fixed the bug.",
        ScriptedReply(calls=[ScriptedCall("1", "run_tests", {})]),
        "Done, and the tests pass.",
    ])
    hooks = LoopHooks(
        validate_answer=tests_have_passed,
        finish_notice="No more tool calls. Say what you changed and what is still unverified.",
    )
    async with Session(model, [run_tests], hooks=hooks).send("Fix the failing test.") as run:
        async for event in run:
            if event.kind == "answer_rejected":
                print("sent back:", event.data["message"])
        print((await run).text)


if __name__ == "__main__":
    asyncio.run(main())
```

## Request options and timeouts

The model capability `timeout_s` bounds each provider request. The model setting `tool_round_timeout` (seconds) sets a
shorter bound for requests sent at the reduced reasoning level of tool rounds; a timeout is retried once. Code that
calls the provider client directly passes `RequestOptions(timeout=...)` as the positional argument of
`chat_completions`, `responses` or `messages`; it is never part of the request body. The value is httpx's read timeout.
Replies are not streamed, so it bounds the wait for the reply.

## Changes

- Added `Session(..., unavailable=...)` to offer only the tools that apply in the host's current state and refuse the rest.
- Added `pyharness.access.Access`: the host's rules (allow, ask, deny) and an `ask` callback for the workspace tools.
  `read` and `write`/`edit` handlers are now coroutines.
- Removed CodeAct (`tools/codeact.py`, `tools/python_sandbox.py`): an agent runs code with `bash` in the sandbox.
  `workspace_tools` is now `read` and `bash` (plus `write`, `edit`); `shell` is renamed `bash`; `find` and `ls` are gone;
  long command output keeps its beginning and end.
- Added `pyharness.sandbox.Sandbox` and `tools.workspace.workspace_tools`. Fixed `workspace_write_tools`, which raised
  `TypeError`. `grep` and `read` accept Latin-1 files and files of any size; `grep` stops after 30 s or at its result
  limit and resumes with `after=next_after`.
- Added `task_model` on the services, `Compaction.summarizer`/`prompt`, `Session.call_tool` and `Session.add_exchange`; `execute_task` takes `can_dispatch`.
- Added `LoopHooks`, `RequestOptions` and the `tool_round_timeout` model setting.
- The built-in notices sent when the tool budget ends, or after a tool call written as text, no longer ask for JSON.
  A host that relies on that wording sets `finish_notice`, or states the answer format in its own prompt.

## Trust and safety

No workspace tools are enabled automatically. `workspace_tools(root)` runs `bash` in a bubblewrap sandbox where this
system offers one (Linux with `bwrap` and user namespaces): the command sees system programs, the workspace (read-only
unless `write=True`) and a private `/tmp`, with no network and none of the host's environment variables. Such a
read-only `bash` runs without approval. Where there is no sandbox, commands execute with the operating-system user's
permissions, and the tool's effects make a session require an `approve` callback and ask before every call.
`workspace_write_tools(root)` without a `sandbox` argument is always unprotected.

Approval grants
permission; it does not isolate a tool. Supply only authorized tools and protect credentials, logs and transcripts:
anything inside the workspace can be read.

### Authorization

Without an `access` argument the file tools refuse any path outside their root. A host that wants to decide, or to let
the user decide, passes one:

```python
from pyharness.access import Access

async def ask(request):                      # request.describe(), request.target, request.action, request.contained
    return await my_ui.confirm(request.describe())

tools = workspace_tools(repository, write=True, access=Access(ask=ask))   # one Access per run
session = Session(model, tools, Policy(ask_for=frozenset()))              # access asks, so the session need not
```

The default rules allow reading the workspace and sandboxed commands, and ask about writing, reading outside and
unsandboxed commands. Without `ask`, or without an answer, the request is refused. Pass `Access(rules, ask)` to set your
own; a rule that returns `DENY` cannot be approved. An unsandboxed command that the user approves can do anything the
user can.

## Contributing

Install the package and run the offline suite:

```sh
python -m pip install .
python -m unittest discover -s tests -v
```

Tests must not need model credentials or external services. CI also builds a wheel and runs the suite and example
outside the checkout. Open an issue for non-sensitive bugs; report security issues privately to the maintainers
through the repository's private vulnerability reporting mechanism when it is enabled. Do not post secrets or
exploitable details publicly.

## License

PyHarness is distributed under the [MIT License](LICENSE).
