# Security

PyHarness runs tools on behalf of a model, so a flaw can mean unintended file access or command execution.

To report a vulnerability, contact the maintainers privately (Ivan Granero, via your usual internal channel) and
do not open a public issue. Include the version (`pyharness.__version__`), what you did and what happened.
Never include API keys, `models.json`, audit logs or transcripts in a report: they can hold secrets and full conversations.

Things you should know when you embed PyHarness are in the README under "Safety": nothing is enabled by default, `bash`
is sandboxed only where bubblewrap is available, approval grants permission without isolating a tool, and audit logs and
transcripts contain full conversations.
