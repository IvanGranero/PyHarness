# Examples

Each file is one concept from the [README](../README.md), small enough to read in a minute.

| File | Shows |
| --- | --- |
| [01_basic_agent.py](01_basic_agent.py) | A model, one tool, one question. Start here. |
| [02_custom_tool.py](02_custom_tool.py) | Async tools, argument limits, tools that need approval, tools that fail. |
| [03_budgets_and_limits.py](03_budgets_and_limits.py) | `Policy`: tool calls, deadline, tokens and money; reading usage from events. |
| [04_hooks.py](04_hooks.py) | `LoopHooks`: reject an answer and send the model back; the finish notice. |
| [05_steering_and_approvals.py](05_steering_and_approvals.py) | Workspace file and command tools with `Access`; steering a running turn. |
| [06_sessions_and_transcripts.py](06_sessions_and_transcripts.py) | A conversation over several turns, saved to a file and reloaded, with compaction. |
| [07_python_tool.py](07_python_tool.py) | Your own `python` tool with `command_tool`: sandbox, approval and limits included. |
| [offline_testing_with_scripted_model.py](offline_testing_with_scripted_model.py) | **Offline, no key.** Test your tools, policy and hooks with `ScriptedModel`. |

## Running them

All except the offline one call a real model:

```sh
pip install pyharness                       # or: pip install .  from the repository root
cp models.example.json models.json          # from the repository root; replace YOUR-BMF-HOST
export PYHARNESS_API_KEY="..."
python examples/01_basic_agent.py
```

Environment variables, all read by [`_model.py`](_model.py) and not by PyHarness itself:

| Variable | Meaning | Default |
| --- | --- | --- |
| `PYHARNESS_API_KEY` | Your API key. | none (required) |
| `PYHARNESS_MODELS` | Path to your catalog. | `./models.json` |
| `PYHARNESS_MODEL` | Model to use, as `Provider/model` from the catalog. | `BMF Azure OpenAI/gpt-5-nano` |

If something is wrong (no key, no file, a model that is not in the file, the endpoint refusing or unreachable) the
example stops with one line that says what to fix.

Example 05 asks for your confirmation on the terminal before the agent changes a file.

`_model.py` is the only place that builds the client; copy it into your own application and adapt it.
