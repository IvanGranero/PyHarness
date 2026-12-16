# Security

PyHarness runs tools on behalf of a model, so a flaw can mean unintended file access or command execution.

To report a vulnerability, contact the maintainers privately (Ivan Granero, via your usual internal channel) and
do not open a public issue. Include the version (`pyharness.__version__`), what you did and what happened.
Never include API keys, `models.json`, audit logs or transcripts in a report: they can hold secrets and full conversations.

Things you should know when you embed PyHarness are in the README under "Safety": nothing is enabled by default, `bash`
is sandboxed only where bubblewrap is available, approval grants permission without isolating a tool, and audit logs and
transcripts contain full conversations.

A sandboxed command can read the Python installation and virtual environment of your application (or of the `python` you
give `Sandbox.detect`), configuration files in them included, such as a `pip.conf` that holds an index token. Pass
`python=False` to leave them out. `Sandbox.detect(network=True)` shares the host's network, services listening on
localhost included, so anything a command can read it can also send.
