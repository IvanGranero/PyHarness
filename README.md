# PyHarness

PyHarness is an alpha Python library for embedding tool-using agents in an application. The host supplies the provider, tools, approval policy and event loop. It does not need CodeAnalyzer, Neo4j or a GUI.

## Install and try

From a checkout, Python 3.10 or later:

```sh
python -m pip install .
python examples/scripted_agent.py
```

The example runs offline and needs no credentials. It demonstrates a caller-supplied tool and a scripted provider.
For a real model, `pyharness.providers.http.HTTPProvider` wraps an `LLMClient`; the host supplies credentials and
configuration and must close the provider with `await provider.aclose()`. Its HTTP provider does not stream replies.

## Embedding

- Construct `Session(provider, tools, ...)` on the host's terms. Create `run()` or `send()` on a running event loop:
  the returned `AgentRun` is awaitable, an async event iterator and an async context manager. Exiting that context
  cancels unfinished work and waits for cleanup.
- `run()` starts an isolated conversation; `send()` continues session history, with one turn at a time. Optional
  JSONL transcripts reload history; treat transcript files as sensitive application data.
- `Tool` supplies a name, description, JSON-schema parameters and a handler. Tools marked `mutating` require an
  approval callback and are never approved by default. `Limits` bounds tool calls and tool output.
- Hosts can implement the `Provider` protocol or use `ScriptedProvider`. Usage is emitted as an event when provided.
- `pyharness.router`, `service`, `contracts`, `structured` and `tool_registry` also support existing integrations;
  configuration, prompts, keys, tier names and resource lifetimes belong to the host.

The documented top-level exports and integration modules are alpha APIs: preserve compatibility when possible, but
they are not yet covered by a stable-version guarantee. Modules or underscored names not documented here are internal.

## Trust and safety

No workspace tools are enabled automatically. Opt-in shell commands execute with the operating-system user's
permissions; a workspace root is not a shell sandbox. CodeAct's Python subprocess has best-effort restrictions, not a
security boundary against hostile code. Approval grants permission; it does not isolate a tool. Supply only authorized
tools, run untrusted work in an independently secured environment, and protect credentials, logs and transcripts.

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
