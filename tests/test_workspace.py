import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pyharness import Policy, Session
from pyharness.testing import ScriptedCall, ScriptedModel, ScriptedReply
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


class SeveralTests(Directories):
    """Several patterns or line ranges in one call, and what ``truncated`` means."""

    def tools(self):
        return handlers(workspace_read_tools(self.root))

    async def test_each_hit_names_its_patterns_and_one_pattern_output_is_unchanged(self):
        (self.root / "a.txt").write_text("alpha\nbeta\nalpha beta\nnone\n")
        grep = self.tools()["grep"]
        result = await grep(patterns=["alpha", "beta", "gamma"])
        self.assertEqual(result["matches"], ["a.txt:1:[0] alpha", "a.txt:2:[1] beta", "a.txt:3:[0,1] alpha beta"])
        self.assertEqual([hit["hits_this_page"] for hit in result["pattern_hits"]], [2, 2, 0])
        self.assertNotIn("pattern_hits_note", result)  # the whole search: a zero is a real zero
        single = await grep("alpha")
        self.assertEqual(single["matches"], ["a.txt:1:alpha", "a.txt:3:alpha beta"])
        self.assertEqual(sorted(single), ["matches", "skipped_files", "truncated"])

    async def test_pages_of_several_patterns_cover_every_hit_once(self):
        for name in ("b.txt", "a/c.txt"):
            (self.root / name).parent.mkdir(exist_ok=True)
            (self.root / name).write_text("".join(f"one {n}\ntwo {n}\nboth one two {n}\nmiss\n" for n in range(4)))
        grep = self.tools()["grep"]
        whole = (await grep(patterns=["one", "two"]))["matches"]
        self.assertEqual(len(whole), 24)
        for name, limit, reason in (("MAX_MATCHES", 5, "matches"), ("MAX_RESULT_CHARS", 60, "chars")):
            with mock.patch.object(workspace, name, limit):
                found, after = [], ""
                while True:
                    page = await grep(patterns=["one", "two"], after=after)
                    found += page["matches"]
                    if not page["truncated"]:
                        break
                    self.assertEqual(page["truncated_by"], [reason])
                    self.assertIn("this page only", page["pattern_hits_note"])
                    after = page["next_after"]
            self.assertEqual(found, whole, name)

    async def test_a_page_that_runs_out_of_time_says_so(self):
        (self.root / "a.txt").write_text("x\n" * 20)
        grep = self.tools()["grep"]
        with mock.patch.object(workspace, "GREP_TIME_S", -1), mock.patch.object(workspace, "READ_CHUNK_BYTES", 8):
            self.assertEqual((await grep("x"))["truncated_by"], ["time"])
        self.assertNotIn("truncated_by", await grep("x"))

    async def test_a_cut_line_is_counted(self):
        (self.root / "a.txt").write_text("x" * 400 + "\nx\n")
        self.assertEqual((await self.tools()["grep"]("x"))["lines_cut"], 1)

    async def test_pattern_arguments_are_checked(self):
        grep = self.tools()["grep"]
        for arguments in ({}, {"pattern": "", "patterns": []}, {"pattern": None}, {"patterns": [""]},
                          {"patterns": "ab"}, {"patterns": ""}, {"patterns": [1]},
                          {"patterns": [str(n) for n in range(21)]},
                          {"pattern": "new", "patterns": [str(n) for n in range(20)]}):
            with self.assertRaises(ValueError, msg=arguments):
                await grep(**arguments)

    async def test_a_window_that_ends_is_not_truncated(self):
        (self.root / "a.txt").write_text("".join(f"{n}\n" for n in range(1, 101)))
        read = self.tools()["read"]
        tail = await read("a.txt", offset=50)
        self.assertEqual((tail["truncated"], tail["last_line"]), (False, 100))
        self.assertNotIn("next_offset", tail)
        early = await read("a.txt", limit=10)
        self.assertEqual((early["truncated"], early["next_offset"]), (False, 11))
        self.assertNotIn("truncated_by", early)

    async def test_truncated_says_which_limit_cost_output(self):
        (self.root / "a.txt").write_text("".join(f"{n}\n" for n in range(1, 101)))
        (self.root / "long.txt").write_text("y" * 3000 + "\n")
        read = self.tools()["read"]
        with mock.patch.object(workspace, "MAX_RESULT_CHARS", 30):
            capped = await read("a.txt")
        self.assertEqual((capped["truncated"], capped["truncated_by"]), (True, ["result_chars"]))
        self.assertEqual(capped["next_offset"], capped["last_line"] + 1)
        with mock.patch.object(workspace, "MAX_READ_LINES", 20):
            for arguments in ({}, {"limit": 50}):
                limited = await read("a.txt", **arguments)
                self.assertEqual((limited["truncated_by"], limited["next_offset"]), (["limit"], 21), arguments)
            self.assertFalse((await read("a.txt", limit=20))["truncated"])
        self.assertEqual((await read("long.txt"))["truncated_by"], ["line_chars"])

    async def test_several_ranges_are_all_accounted_for(self):
        (self.root / "a.txt").write_text("".join(f"line {n}\n" for n in range(1, 101)))
        read = self.tools()["read"]
        result = await read("a.txt", ranges=[[90, 95], [2, 3], [99, 200], [500, 600]])
        first, second, past, beyond = result["ranges"]
        self.assertEqual(second["content"], "2\tline 2\n3\tline 3")
        self.assertEqual((first["first_line"], first["last_line"], past["last_line"]), (90, 95, 100))
        self.assertEqual((beyond["content"], result["truncated"]), ("", False))
        with mock.patch.object(workspace, "MAX_RESULT_CHARS", 40):
            capped = await read("a.txt", ranges=[[10, 20], [30, 31], [1, 1]])
        self.assertTrue(capped["truncated"])
        self.assertEqual([window["requested"] for window in capped["ranges"]], [[10, 20], [30, 31], [1, 1]])
        self.assertEqual(capped["ranges"][0]["truncated_by"], ["result_chars"])
        self.assertEqual([window.get("status") for window in capped["ranges"][1:]], ["not_read", "not_read"])
        self.assertEqual(capped["ranges"][1]["next_offset"], 30)

    async def test_range_arguments_are_checked(self):
        (self.root / "a.txt").write_text("a\n")
        read = self.tools()["read"]
        for arguments in ({"ranges": [[0, 1]]}, {"ranges": [[0, 2]]}, {"ranges": [[1]]},
                          {"ranges": [["1", "2"]]}, {"ranges": ""}, {"ranges": [[1, 1]] * 21}):
            with self.assertRaises(ValueError, msg=arguments):
                await read("a.txt", **arguments)

    async def test_empty_and_reversed_ranges_are_read_and_named(self):
        (self.root / "a.txt").write_text("alpha\nbeta\ngamma\n")
        read = handlers(workspace_read_tools(self.root))["read"]
        result = await read("a.txt", ranges=[[], [3, 2], [0, 0], [1, 1]])
        self.assertEqual([window["content"] for window in result["ranges"]], ["2\tbeta\n3\tgamma", "1\talpha"])
        self.assertEqual(result["adjusted"], ["2 empty pair(s) left out", "[3, 2] read as [2, 3]"])
        self.assertNotIn("adjusted", await read("a.txt", ranges=[[2, 3]]))
        self.assertEqual((await read("a.txt", offset=2, limit=1, ranges=[[]]))["content"], "2\tbeta")
        self.assertEqual(workspace.read_request(2, 1, [[]]), (2, 1, None))
        self.assertEqual(workspace.read_request(None, None, [[9, 4]]), (1, None, [(4, 9)]))

    async def test_search_first_finds_the_same_lines_with_the_chosen_files_in_front(self):
        for name in ("a/log.txt", "a/x.c", "b/y.H", "b/z.xml", "c/w.c", "top.txt"):
            (self.root / name).parent.mkdir(exist_ok=True)
            (self.root / name).write_text("hit 1\nno\nhit 2\n")
        plain, first = (handlers(workspace_read_tools(self.root, search_first=chosen))["grep"] for chosen in ((), (".c", ".h")))
        wanted = (await plain("hit"))["matches"]
        found = (await first("hit"))["matches"]
        self.assertEqual(sorted(found), sorted(wanted))
        self.assertEqual([line.split(":")[0] for line in found[::2]],
                         ["a/x.c", "b/y.H", "c/w.c", "top.txt", "a/log.txt", "b/z.xml"])
        for page_size in (1, 2, 3, 5):  # every way of cutting the search into pages gives the same lines
            with mock.patch.object(workspace, "MAX_MATCHES", page_size):
                paged, after, done = [], "", []
                while True:
                    page = await first("hit", after=after)
                    paged += page["matches"]
                    if not page["truncated"]:
                        break
                    after = page["next_after"]
                    done.append((page["search_first_done"], len(paged) >= 6))
            self.assertEqual(paged, found, page_size)
            self.assertTrue(all(said == true for said, true in done), done)
            self.assertNotIn("search_first_done", page)

    async def test_ranges_win_over_offset_and_limit(self):
        (self.root / "a.txt").write_text("alpha\nbeta\ngamma\n")
        read = self.tools()["read"]
        for arguments, ignored in (({"offset": 1, "limit": 1}, ["limit"]), ({"limit": 1}, ["limit"]),
                                   ({"offset": 2}, ["offset"]), ({"offset": 440, "limit": 250}, ["offset", "limit"]),
                                   ({"offset": 1, "limit": None}, None), ({"offset": 0, "limit": 0}, None), ({}, None)):
            result = await read("a.txt", ranges=[[2, 3]], **arguments)
            self.assertEqual(result["ranges"][0]["content"], "2\tbeta\n3\tgamma", arguments)
            self.assertEqual(result.get("ignored"), ignored, arguments)
        alone = await read("a.txt", limit=1)
        self.assertEqual(alone["content"], "1\talpha")
        self.assertNotIn("ignored", alone)
        with self.assertRaises(ValueError):
            await read("a.txt", offset=1, limit=1, ranges=[[3, -2]])

    def test_descriptions_state_the_limits_the_tools_enforce(self):
        from pyharness.tools import workspace as module
        descriptions = {tool.name: tool.description for tool in workspace_read_tools(self.root)}
        for text in (module.MAX_RESULT_CHARS, module.MAX_LINE_CHARS):
            self.assertIn(str(text), descriptions["read"])
        for text in (module.MAX_MATCHES, module.MAX_MATCH_CHARS, module.MAX_RESULT_CHARS, int(module.GREP_TIME_S)):
            self.assertIn(str(text), descriptions["grep"])
        for name in ("ignored", "truncated_by", "next_offset", "total_lines"):
            self.assertIn(name, descriptions["read"])

    def test_the_read_schema_does_not_show_a_default_offset(self):
        tool = next(tool for tool in workspace_read_tools(self.root) if tool.name == "read")
        self.assertNotIn("default", tool.parameters["properties"]["offset"])

    async def test_empty_optional_arguments_are_the_same_as_none(self):
        (self.root / "a.txt").write_text("alpha\nbeta\n")
        read, grep = self.tools()["read"], self.tools()["grep"]
        plain = await read("a.txt")
        for arguments in ({"offset": 1, "limit": 80, "ranges": []}, {"offset": None, "limit": None, "ranges": None},
                          {"offset": 0, "limit": 0, "ranges": []}):
            self.assertEqual(await read("a.txt", **arguments), plain, arguments)
        ranged = await read("a.txt", offset=1, limit=None, ranges=[[2, 2]])
        self.assertEqual(ranged["ranges"][0]["content"], "2\tbeta")
        found = await grep("alpha")
        self.assertEqual(await grep("alpha", path=None, glob=None, ignore_case=None, after=None, patterns=[]), found)
        self.assertEqual(await grep("alpha", path="", glob="", after=""), found)

    async def test_pattern_and_patterns_are_searched_together(self):
        (self.root / "a.txt").write_text("A\nB = A\nC\n")
        grep = self.tools()["grep"]
        merged = await grep(pattern="A|C", patterns=["B"], glob="*.txt")
        self.assertEqual(merged["matches"], ["a.txt:1:[1] A", "a.txt:2:[0,1] B = A", "a.txt:3:[1] C"])
        self.assertEqual([item["pattern"] for item in merged["pattern_hits"]], ["B", "A|C"])
        self.assertIn("pattern_merged", merged)
        duplicate = await grep(pattern="A", patterns=["A", "A"])
        self.assertEqual([item["pattern"] for item in duplicate["pattern_hits"]], ["A"])
        self.assertNotIn("pattern_merged", await grep(patterns=["A"]))

    async def test_a_session_accepts_the_new_parameters(self):
        (self.root / "a.txt").write_text("alpha\nbeta\n")
        model = ScriptedModel([ScriptedReply(calls=[
            ScriptedCall("1", "grep", {"patterns": ["alpha", "beta"]}),
            ScriptedCall("2", "read", {"path": "a.txt", "ranges": [[2, 2]]}),
            ScriptedCall("3", "read", {"path": "a.txt", "offset": 1, "limit": 80, "ranges": []}),
            ScriptedCall("4", "grep", {"pattern": "alpha|beta = alpha", "patterns": ["beta"], "glob": "*.txt"}),
            ScriptedCall("5", "read", {"path": "a.txt", "offset": 1, "limit": 1, "ranges": [[2, 2]]})]),
            "done"])
        result = await Session(model, workspace_read_tools(self.root)).run("go")
        self.assertEqual([call["id"] for call in result.tool_calls], ["1", "2", "3", "4", "5"])
        first, second, third, fourth, fifth = (json.loads(call["output"]) for call in result.tool_calls)
        self.assertEqual(len(first["matches"]), 2)
        self.assertEqual(second["ranges"][0]["content"], "2\tbeta")
        self.assertEqual(third["content"], "1\talpha\n2\tbeta")
        self.assertEqual(len(fourth["matches"]), 2)
        self.assertEqual((fifth["ranges"][0]["content"], fifth["ignored"]), ("2\tbeta", ["limit"]))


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

    async def test_a_null_timeout_uses_the_default(self):
        bash = handlers([bash_tool(self.root)])["bash"]
        self.assertEqual((await bash("echo ok", timeout_s=None))["output"], "ok\n")

    async def test_nothing_outside_can_be_read_changed_or_deleted(self):
        home_file = tempfile.NamedTemporaryFile("w", dir=Path.home(), prefix=".pyharness-test-")
        self.addCleanup(home_file.close)
        home_file.write("home\n")
        home_file.flush()
        program = f"""
import os, socket
for action in (lambda: os.remove({str(self.outside / 'victim')!r}),
               lambda: open({str(self.root / 'a.c')!r}, 'w').close(),
               lambda: open({str(self.outside / 'victim')!r}).read(),
               lambda: open({home_file.name!r}).read(),
               lambda: socket.create_connection(("1.1.1.1", 53), timeout=2)):
    try:
        action(); print("ALLOWED")
    except OSError:
        print("blocked")
open("/tmp/scratch", "w").write("x"); print("tmp")
try:
    print("HOME", *os.listdir({str(Path.home())!r}))
except OSError:
    print("HOME")
"""
        with mock.patch.dict(os.environ, {"PYHARNESS_TEST_SECRET": "s3cret"}):
            result = await self.run_command(f"python3 - <<'EOF'\n{program}\nEOF\nenv")
        self.assertEqual(result["output"].split()[:6], ["blocked"] * 5 + ["tmp"], result)
        # The home directory may show the way down to what is mounted (this interpreter), and nothing else.
        listed = next(line for line in result["output"].splitlines() if line.startswith("HOME")).split()[1:]
        home = Path.home()
        ways = {path.relative_to(home).parts[0] for path in map(Path, (sys.prefix, sys.base_prefix, sys.executable))
                if home in path.parents}
        self.assertLessEqual(set(listed), ways)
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
