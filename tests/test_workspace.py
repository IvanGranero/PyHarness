import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pyharness import Policy, Session
from pyharness.providers.scripted import ScriptedCall, ScriptedModel, ScriptedReply
from pyharness.sandbox import Sandbox
from pyharness.tools import workspace
from pyharness.tools.workspace import bash_tool, workspace_read_tools, workspace_tools, workspace_write_tools


def handlers(tools):
    return {tool.name: tool.handler for tool in tools}


class Directories(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.outside = base / "repo", base / "outside"
        self.root.mkdir()
        self.outside.mkdir()


class SearchTests(Directories):
    async def pages(self, grep, pattern):
        found, after = [], ""
        for _ in range(1000):
            result = await grep(pattern, after=after)
            found += result["matches"]
            if not result["truncated"]:
                return found
            after = result["next_after"]
        self.fail("grep did not finish")

    def fill(self):
        for name in ("z.c", "a/b.c", "a/a/c.c", "m.c", "b/z.c"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(f"hit {name} {n}\nmiss\n" for n in range(5)))

    async def test_pages_cover_every_match_exactly_once(self):
        self.fill()
        grep = handlers(workspace_read_tools(self.root))["grep"]
        whole = (await grep("hit"))["matches"]
        self.assertEqual(len(whole), 25)
        for limit in (1, 3, 7):
            with mock.patch.object(workspace, "MAX_MATCHES", limit):
                self.assertEqual(await self.pages(grep, "hit"), whole, limit)

    async def test_a_search_out_of_time_still_makes_progress_and_finishes(self):
        self.fill()
        grep = handlers(workspace_read_tools(self.root))["grep"]
        whole = (await grep("hit"))["matches"]
        with mock.patch.object(workspace, "GREP_TIME_S", -1), mock.patch.object(workspace, "READ_CHUNK_BYTES", 8):
            self.assertTrue((await grep("hit"))["truncated"])
            self.assertEqual(await self.pages(grep, "hit"), whole)

    async def test_latin1_and_large_files_are_searched_and_read(self):
        (self.root / "latin.c").write_bytes(b"/* Gr\xf6\xdfe */\r\nint size;\r\n")
        (self.root / "big.arxml").write_text("x\n" * 6_000_000 + "needle\n")  # over the old 10 MB limit
        (self.root / "blob.bin").write_bytes(b"\x00needle")
        tools = handlers(workspace_read_tools(self.root))
        result = await tools["grep"]("needle|int size")
        self.assertEqual(result["matches"], ["big.arxml:6000001:needle", "latin.c:2:int size;"])
        self.assertEqual(result["skipped_files"], 1)
        self.assertEqual((await tools["read"]("latin.c"))["content"], "1\t/* Größe */\n2\tint size;")
        tail = await tools["read"]("big.arxml", offset=6_000_001)
        self.assertEqual((tail["content"], tail["total_lines"]), ("6000001\tneedle", 6_000_001))

    async def test_edit_keeps_latin1_bytes(self):
        path = self.root / "latin.c"
        path.write_bytes(b"/* Gr\xf6\xdfe */\r\nint size;\r\n")
        await handlers(workspace_write_tools(self.root))["edit"]("latin.c", "int size;", "long size;")
        self.assertEqual(path.read_bytes(), b"/* Gr\xf6\xdfe */\r\nlong size;\r\n")


class EffectTests(Directories):
    def test_write_tools_build_and_need_approval(self):
        tools = {tool.name: tool for tool in workspace_write_tools(self.root)}
        self.assertEqual(tools["write"].effects, {"write"})
        self.assertEqual(tools["bash"].effects, {"exec", "write", "network"})
        with self.assertRaises(ValueError):
            Session(ScriptedModel(["x"]), tools.values())

    def test_without_bwrap_the_shell_needs_approval(self):
        with mock.patch("shutil.which", lambda name: None if name == "bwrap" else "/bin/" + name):
            sandbox = Sandbox.detect(read_roots=[self.root])
        self.assertFalse(sandbox.available)
        self.assertIn("not installed", sandbox.reason)
        bash = {tool.name: tool for tool in workspace_tools(self.root, sandbox=sandbox)}["bash"]
        self.assertIn("exec", bash.effects)

    def test_a_root_that_exposes_the_home_directory_is_refused(self):
        for root in (Path.home(), Path("/")):
            with self.assertRaises(ValueError):
                Sandbox.detect(read_roots=[root])


@unittest.skipUnless(Sandbox.detect().available, "bwrap cannot build a sandbox here")
class SandboxTests(Directories):
    def setUp(self):
        super().setUp()
        (self.root / "a.c").write_text("keep\n")
        (self.outside / "victim").write_text("victim\n")

    async def run_command(self, command, **options):
        shell = handlers(workspace_tools(self.root, **options))["bash"]
        return await shell(command)

    async def test_search_and_pipes_work_without_approval(self):
        tools = workspace_tools(self.root)
        model = ScriptedModel([ScriptedReply(calls=[ScriptedCall("1", "bash", {"command": "grep -rn keep . | wc -l"})]),
                               "done"])
        result = await Session(model, tools, Policy()).run("go")
        output = json.loads(result.tool_calls[0]["output"])
        self.assertEqual((output["exit_code"], output["output"].strip(), output["sandboxed"]), (0, "1", True))

    async def test_nothing_outside_can_be_read_changed_or_deleted(self):
        program = f"""
import os, socket
for action in (lambda: os.remove({str(self.outside / 'victim')!r}),
               lambda: open({str(self.root / 'a.c')!r}, 'w').close(),
               lambda: open({str(self.outside / 'victim')!r}).read(),
               lambda: os.listdir({str(Path.home())!r}),
               lambda: socket.create_connection(("1.1.1.1", 53), timeout=2)):
    try:
        action(); print("ALLOWED")
    except OSError:
        print("blocked")
open("/tmp/scratch", "w").write("x"); print("tmp")
"""
        with mock.patch.dict(os.environ, {"PYHARNESS_TEST_SECRET": "s3cret"}):
            result = await self.run_command(f"python3 - <<'EOF'\n{program}\nEOF\nenv")
        self.assertEqual(result["output"].split()[:6], ["blocked"] * 5 + ["tmp"], result)
        self.assertNotIn("s3cret", result["output"])
        self.assertEqual((self.root / "a.c").read_text(), "keep\n")
        self.assertEqual((self.outside / "victim").read_text(), "victim\n")

    async def test_a_writable_workspace_can_be_written_and_nothing_else(self):
        result = await self.run_command(f"echo new > b.c; echo x > {self.outside}/victim", write=True)
        self.assertEqual((self.root / "b.c").read_text(), "new\n", result)
        self.assertEqual((self.outside / "victim").read_text(), "victim\n")

    async def test_timeout_and_cancel_stop_the_command(self):
        shell = handlers(workspace_tools(self.root, write=True))["bash"]
        timed = await shell("sleep 30", timeout_s=1)
        self.assertIn("stopped", timed["error"])
        task = asyncio.create_task(shell("sleep 2; echo late > late"))
        await asyncio.sleep(0.5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.sleep(2.5)
        self.assertFalse((self.root / "late").exists())

    async def test_long_output_keeps_the_beginning_and_the_end(self):
        result = await bash_tool(self.root, max_output_bytes=200).handler("echo FIRST; seq 1 10000; echo LAST")
        self.assertTrue(result["truncated"])
        self.assertTrue(result["output"].startswith("FIRST\n"), result)
        self.assertTrue(result["output"].endswith("LAST\n"), result)
        self.assertIn("bytes omitted", result["output"])
        self.assertLess(len(result["output"]), 260)

    async def test_the_minimal_tool_set_and_python(self):
        self.assertEqual([tool.name for tool in workspace_tools(self.root)], ["read", "bash"])
        self.assertEqual([tool.name for tool in workspace_tools(self.root, write=True)], ["read", "bash", "write", "edit"])
        result = await self.run_command("python3 -c 'print(sum(range(10)))'")
        self.assertEqual(result["output"].strip(), "45", result)

    async def test_output_cannot_fill_the_disk(self):
        with mock.patch("pyharness.sandbox.MAX_FILE_BYTES", 100_000):
            result = await self.run_command("yes", write=False)
        self.assertNotEqual(result["exit_code"], 0)
        self.assertTrue(result["truncated"])


if __name__ == "__main__":
    unittest.main()
