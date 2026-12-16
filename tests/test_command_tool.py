import os
import shutil
import subprocess
import sysconfig
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pyharness import Session
from pyharness.access import ASK, Access, AccessDenied, Request, default_rules
from pyharness.sandbox import Sandbox
from pyharness.testing import ScriptedModel
from pyharness.tools import workspace
from pyharness.tools.workspace import Command, bash_tool, command_tool, resolve_shell

SANDBOX = Sandbox.detect().available
CODE = {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}


def python_tool(root, **options):
    sandbox = options.pop("sandbox", None) or Sandbox.detect(read_roots=[root])

    def build(code):
        return Command([sandbox.python_path, "-"], f"python: {code}", stdin=code.encode())

    return command_tool("python", "Run Python.", CODE, build, root, sandbox=sandbox, **options)


class Directory(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()


class Unsandboxed(Directory):
    async def test_it_needs_approval_and_shows_the_target(self):
        tool = python_tool(self.root, sandbox=Sandbox.none())
        self.assertEqual(tool.effects, {"exec", "write", "network"})
        with self.assertRaises(ValueError):
            Session(ScriptedModel(["x"]), [tool])
        asked = []
        tool = python_tool(self.root, sandbox=Sandbox.none(), access=Access(ask=lambda r: asked.append(r) or False))
        with self.assertRaises(AccessDenied):
            await tool.handler(code="print(1)")
        self.assertEqual(asked, [Request("run", "python: print(1)", False)])

    async def test_stdin_arrives_and_the_host_interpreter_is_first_on_path(self):
        tool = python_tool(self.root, sandbox=Sandbox.none(), env={"GREETING": "hi"})
        result = await tool.handler(code="import os; print(os.environ['PATH']); print(os.environ['GREETING'])")
        path, greeting = result["output"].splitlines()
        self.assertEqual(path.split(os.pathsep)[0], str(Path(sys.executable).parent), result)
        self.assertEqual((greeting, result["sandboxed"]), ("hi", False))

    async def test_a_timeout_stops_the_program(self):
        tool = python_tool(self.root, sandbox=Sandbox.none())
        result = await tool.handler(code="import time; time.sleep(30)", timeout_s=1)
        self.assertIn("stopped", result["error"])

    def test_timeout_s_is_reserved(self):
        with self.assertRaises(ValueError):
            command_tool("t", "t", {"type": "object", "properties": {"timeout_s": {}}}, lambda: Command([], ""),
                         self.root, sandbox=Sandbox.none())


@unittest.skipUnless(SANDBOX, "bwrap cannot build a sandbox here")
class SandboxedPython(Directory):
    def setUp(self):
        super().setUp()
        self.venv = self.base / "venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(self.venv)], check=True)
        self.interpreter = self.venv / "bin" / "python"
        site = next((self.venv / "lib").glob("python*/site-packages"))
        (site / "only_in_venv.py").write_text("VALUE = 'from the venv'\n")
        self.sandbox = Sandbox.detect(read_roots=[self.root], python=self.interpreter)

    async def test_python_and_python3_are_the_given_environment(self):
        shell = bash_tool(self.root, sandbox=self.sandbox).handler
        for name in ("python", "python3"):
            result = await shell(f"{name} -c 'import sys, only_in_venv; print(sys.prefix); print(only_in_venv.VALUE)'")
            self.assertEqual(result["output"].splitlines(), [str(self.venv), "from the venv"], result)

    async def test_the_environment_is_read_only(self):
        result = await bash_tool(self.root, sandbox=self.sandbox).handler(f"touch {self.venv}/x")
        self.assertNotEqual(result["exit_code"], 0)
        self.assertFalse((self.venv / "x").exists())

    async def test_code_needs_no_quoting_and_has_the_effects_of_bash(self):
        tool = python_tool(self.root, sandbox=self.sandbox)
        self.assertEqual(tool.effects, bash_tool(self.root, sandbox=self.sandbox).effects)
        result = await tool.handler(code="import only_in_venv\nprint('''$HOME \"quoted\" 'single' \\\\''')")
        self.assertEqual(result["output"], "$HOME \"quoted\" 'single' \\\n", result)

    async def test_python_without_a_virtual_environment_and_none(self):
        base = Path(sys.base_prefix) / "bin" / "python3"
        result = await bash_tool(self.root, sandbox=Sandbox.detect(read_roots=[self.root], python=base)).handler(
            "python -c 'print(1)'")
        self.assertEqual(result["output"], "1\n", result)
        self.assertIsNone(Sandbox.detect(read_roots=[self.root], python=False).python)

    def test_an_interpreter_that_would_expose_the_home_directory_is_not_mounted(self):
        home = self.base / "home"
        (home / "bin").mkdir(parents=True)
        (home / "bin" / "python3").write_text("")
        with mock.patch.object(Path, "home", return_value=home):
            sandbox = Sandbox.detect(read_roots=[self.root], python=home / "bin" / "python3")
        self.assertEqual((sandbox.python, sandbox.python_mounts), (None, ()))

    async def test_an_installation_outside_usr_behind_links_as_uv_and_pyenv_make_them(self):
        version = f"python{sys.version_info[0]}.{sys.version_info[1]}"
        install = self.base / "python-3.x.y"
        (install / "bin").mkdir(parents=True)
        (install / "lib").mkdir()
        shutil.copy(Path(sys.base_prefix) / "bin" / version, install / "bin" / version)
        (install / "lib" / version).symlink_to(sysconfig.get_path("stdlib"))
        (self.base / "python-3").symlink_to(install.name)  # a directory link to the current patch release
        (self.base / "shims").mkdir()  # like ~/.local/bin: links only, not an installation
        (self.base / "shims" / version).symlink_to(self.base / "python-3" / "bin" / version)
        venv = self.base / "linked"
        subprocess.run([self.base / "shims" / version, "-m", "venv", "--without-pip", venv], check=True,
                       env={**os.environ, "PYTHONHOME": str(install)})
        sandbox = Sandbox.detect(read_roots=[self.root], python=venv / "bin" / "python")
        result = await bash_tool(self.root, sandbox=sandbox).handler("python -c 'import sys, json; print(sys.prefix)'")
        self.assertEqual(result["output"], f"{venv}\n", result)

    async def test_the_prompt_for_a_writable_sandbox_does_not_say_there_is_none(self):
        for network, expected in ((False, "Run in a sandbox that can change files: true"),
                                  (True, "Run with network access in a sandbox that can change files: true")):
            asked = []
            sandbox = Sandbox.detect(write_roots=[self.root], network=network)
            access = Access(ask=lambda request: asked.append(request) or True)
            await bash_tool(self.root, sandbox=sandbox, access=access).handler("true")
            self.assertEqual(asked[0].describe(), expected)

    async def test_network_is_opt_in_and_needs_approval(self):
        script = "import socket; print(len(socket.if_nameindex()))"
        closed = await python_tool(self.root, sandbox=self.sandbox).handler(code=script)
        self.assertEqual(closed["output"], "1\n", closed)  # loopback only
        sandbox = Sandbox.detect(read_roots=[self.root], python=self.interpreter, network=True)
        tool = bash_tool(self.root, sandbox=sandbox)
        self.assertEqual(tool.effects, {"read", "network"})
        self.assertIn("network access", tool.description)
        asked = []
        access = Access(ask=lambda request: asked.append(request) or True)
        result = await python_tool(self.root, sandbox=sandbox, access=access).handler(code=script)
        self.assertGreater(int(result["output"]), 1, result)  # assumes this host has a network interface
        self.assertEqual(default_rules(asked[0]), ASK)
        self.assertTrue(asked[0].describe().startswith("Run with network access: "))


class Shells(unittest.TestCase):
    ENVIRON = {"ProgramFiles": r"C:\Program Files", "PATH": r"C:\Windows\System32;C:\tools"}
    GIT_BASH = r"C:\Program Files\Git\bin\bash.exe"

    def resolve(self, files, environ=None, which=lambda name: None):
        return resolve_shell(True, environ or self.ENVIRON, which, set(files).__contains__)

    def test_git_bash_in_program_files_wins(self):
        self.assertEqual(self.resolve([self.GIT_BASH, r"C:\tools\bash.exe"]), [self.GIT_BASH, "-c"])

    def test_git_bash_is_found_from_git(self):
        which = {"git": r"D:\Git\mingw64\bin\git.exe"}.get
        self.assertEqual(self.resolve([r"D:\Git\bin\bash.exe"], which=which), [r"D:\Git\bin\bash.exe", "-c"])

    def test_wsl_is_skipped_and_powershell_is_the_fallback(self):
        wsl = r"C:\Windows\System32\bash.exe"
        self.assertEqual(self.resolve([wsl, r"C:\tools\bash.exe"]), [r"C:\tools\bash.exe", "-c"])
        self.assertEqual(self.resolve([wsl], which={"powershell": "powershell.exe"}.get),
                         ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"])

    def test_the_variable_overrides(self):
        environ = {**self.ENVIRON, "PYHARNESS_SHELL": r"C:\pwsh\pwsh.exe"}
        self.assertEqual(self.resolve([self.GIT_BASH], environ)[:2], [r"C:\pwsh\pwsh.exe", "-NoProfile"])

    def test_git_bash_reads_the_command_from_a_variable(self):
        argv, variables = workspace._shell_command([self.GIT_BASH, "-c"], "echo hi", True)
        self.assertNotIn("echo hi", argv)
        self.assertEqual(variables, {"PYHARNESS_COMMAND": "echo hi"})
        self.assertEqual(workspace._shell_command(["/bin/bash", "-c"], "echo hi", False),
                         (["/bin/bash", "-c", "echo hi"], {}))

    @unittest.skipUnless(os.name == "posix", "runs the script with a POSIX bash")
    def test_that_script_runs_a_long_command_and_hides_the_variable(self):
        command = 'echo "${PYHARNESS_COMMAND:-unset}"; x="' + "a" * 20000 + '"; echo ${#x}'
        argv, variables = workspace._shell_command(["bash", "-c"], command, True)
        done = subprocess.run(argv, env={**os.environ, **variables}, capture_output=True, text=True, check=True)
        self.assertEqual(done.stdout.split(), ["unset", "20000"])


if __name__ == "__main__":
    unittest.main()
