# Upgrading

For applications built on PyHarness. This page covers what to change; [CHANGELOG.md](CHANGELOG.md) lists what is new and
the [README](README.md) describes each feature.

## From revision `09c0e0f` or earlier

Existing calls keep working: new parameters and fields are optional and come after the old ones. Some **behaviour**
changed, though, and code can go wrong without raising. Check section 1 before you move the pinned revision.

### 1. Check these first

| If your application... | What changed | What to do |
| --- | --- | --- |
| pages through a file while `read` says `truncated` | A window that ends where you asked it to is no longer `truncated`, so the loop stops early | Continue while the result has `next_offset` |
| treats `truncated: false` from `read` as "I have the whole file" | It now means "no limit cost output" | The whole file is `first_line == 1` with no `next_offset` and `truncated: false` |
| removes or recomputes `truncated` in a wrapper around `read` | PyHarness now does this and names the reason | Delete the workaround and pass the result through |
| reads `output` of skipped calls in `tool_actions` or `result.tool_calls` | It was `None` in a `Session` and `"budget_exhausted"` elsewhere; it is now `{"status": "not_run", ...}` | Test `executed`, not the output |
| implements its own `ToolLoopAdapter` | `append_round(reply, outputs)` gets every call of the reply, skipped ones included, also when none ran | Send one result per call; do not assume all of them ran |
| parses transcript files itself | New record types: `turn_start`, `calls`, `results`, `turn_end`, `turn_restored` | Read history through `Session(transcript=...).history`, or handle them |
| may have to roll back | Older versions cannot load a transcript that holds turns with tool calls | Copy transcripts before upgrading |
| opens a transcript that another running session is writing | Loading now treats an unfinished turn as a crash and appends to the file | One `Session` per transcript file at a time |
| has a usage sink that counts records as requests | It also gets records with `usage_known=False`, zero tokens and zero cost | Count those apart |
| has a `UsageStore` that rejects unexpected row keys | Rows have a new key, `unknown_calls` | Add the column, or ignore the key |

Reading a whole file page by page:

```python
offset = 1
while offset:
    page = await read(path, offset=offset)
    handle(page["content"])
    offset = page.get("next_offset")        # not: while page["truncated"]
```

`grep` pages as before: continue with `after=page["next_after"]` while `page["truncated"]`.

A line longer than `MAX_LINE_CHARS` is cut and marked `line_chars`; no later call returns the rest of it.

### 2. Wrappers around the workspace tools

Nothing to do if you pass the tools to a `Session` as they are.

If your wrapper **replaces the tool's schema or signature**, the model does not see the new parameters until you add them:

- `read(path, offset, limit, ranges)`: `ranges` is a list of `[first, last]` pairs and excludes `offset` and `limit`.
  The result then has `ranges`, one entry per request, in place of `content`. A span that did not fit has
  `"status": "not_read"` and no `content`. `limit` now defaults to `None`.
- `grep(pattern, path, glob, ignore_case, after, patterns)`: give `pattern` or `patterns`, so neither is required in the
  schema. With `patterns`, a hit reads `file:line:[0,2] text` and the result has `pattern_hits`.

If your wrapper **shortens a `grep` page**, also:

- recompute `pattern_hits`, or remove it: it counts the page `grep` returned, not the one you pass on;
- set `truncated` and a `next_after` that points after the last hit you kept;
- keep `pattern_hits_note`, or say yourself that a zero on a partial page proves nothing.

### 3. Your own `Model` or task executor

- A `Model` whose `generate_chat` does not take `request_unknown_usage_callback` is not given it, and works as before.
- A wrapper that accepts `**kwargs` **is** given it. Pass it to the model you wrap only if that one accepts it.
- The same applies to `unknown_usage_callback` of a custom `execute_task` behind a `TaskModel`.
- A `Model` that runs its own loop instead of `run_tool_loop` reports `ended_by="answer"` and `answer_recovered=""`.
  `not_run` comes from the entries of `tool_trace` that have `executed: False`.

### 4. Use the new information

None of this is required. PyHarness reports what happened; what it means for your records is your decision.

```python
result = await session.send(prompt)

if result.ended_by != "answer":        # tool_calls, stagnation, output, context, budget, deadline, finish
    ...                                 # the answer was written with work left out
for call in result.not_run:             # id, name, arguments, reason
    ...                                 # never treat these as checked
if result.answer_recovered:
    ...                                 # the answer was cut off and completed by a further request
if session.unknown_usage_requests:
    ...                                 # spend totals are a lower bound
```

`ended_by` says why tool use stopped, not whether the answer is good. With an adaptive tool budget, calls can be skipped
and the turn still end with `"answer"`, so test `not_run` as well as `ended_by`.

**After a crash or a cancelled turn**, look at `session.interrupted_calls` before you send the message again. Each may or
may not have taken effect. For a tool that writes, check the target first or make the tool safe to repeat. `send` clears
the list, so read it before the next message.

**Usage.** To keep the count of requests of unknown usage across restarts:

```sql
ALTER TABLE your_usage_table ADD COLUMN unknown_calls INTEGER NOT NULL DEFAULT 0;
```

Add it up like `calls`, and return it from `load_llm_usage`. A breach (`BudgetBreach.unknown_calls`) and the report
totals carry it. Budgets do not count these requests as spend.

**Events and hooks.** `usage_unknown` is a new event kind: a consumer that rejects unknown kinds needs it.
`LoopHooks.round_listener` reports calls and results as they happen. If it raises, the turn fails, so catch errors in a
listener that is only for observation.

**Rounds.** `max_tool_calls`, and `hard_max_calls` of an adaptive budget, now count replies with tool calls, not calls:
the same number allows more calls. Rely on `conversation_tool_chars`, `max_total_tokens`, `max_usd` and `deadline_s` to
bound volume. Read-only calls of one reply run at the same time, so their handlers must be safe to run concurrently; give
a tool that is not another effect, or set `LoopHooks.runs_concurrently`.

### 5. Verify

With `pyharness.testing.ScriptedModel`, without a real model, test that your application:

1. reads a file longer than one page completely;
2. does the right thing when `ended_by` is not `"answer"` and `not_run` is not empty
   (for example `AgentRun.finish` while a tool that writes runs, in a reply with two such calls);
3. handles a cancelled turn that has `interrupted_calls`;
4. stores usage with `ScriptedReply(..., unknown_requests=1)`;
5. loads a transcript written by your current version.
