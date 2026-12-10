import asyncio
import tempfile
import unittest
from pathlib import Path

from pyharness.access import ALLOW, ASK, DENY, Access, AccessDenied, Request, default_rules
from pyharness.sandbox import Sandbox
from pyharness.tools.workspace import bash_tool, workspace_read_tools, workspace_tools


def handlers(tools):
    return {tool.name: tool.handler for tool in tools}


class Asker:
    def __init__(self, answer=True):
        self.answer, self.asked = answer, []

    def __call__(self, request):
        self.asked.append(request)
        return self.answer


class AccessTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root, self.outside = base / "repo", base / "outside"
        self.root.mkdir()
        (self.outside / "sub").mkdir(parents=True)
        (self.root / "a.c").write_text("int inside;\n")
        (self.outside / "sub" / "b.h").write_text("int outside;\n")
        (self.outside / "secret.key").write_text("int secret;\n")

    def tools(self, access):
        return handlers(workspace_tools(self.root, write=True, sandbox=Sandbox.none(), access=access))

    async def test_default_rules_ask_for_everything_but_reading_the_workspace(self):
        self.assertEqual(default_rules(Request("read", "/r/a", True)), ALLOW)
        self.assertEqual(default_rules(Request("run", "ls", True)), ALLOW)
        for request in (Request("read", "/x", False), Request("write", "/r/a", True), Request("write", "/x", False),
                        Request("run", "ls", False)):
            self.assertEqual(default_rules(request), ASK, request)

    async def test_with_nobody_to_ask_nothing_outside_the_defaults_happens(self):
        access = Access()
        tools = self.tools(access)
        self.assertIn("inside", (await tools["read"]("a.c"))["content"])
        for call in (tools["read"](str(self.outside / "sub" / "b.h")), tools["write"]("new.c", "x"),
                     tools["edit"]("a.c", "inside", "changed"), tools["bash"]("echo x > ran")):
            with self.assertRaises(AccessDenied):
                await call
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["a.c"])
        self.assertEqual((self.root / "a.c").read_text(), "int inside;\n")
        self.assertEqual([request.action for request, _ in access.refused], ["read", "write", "write", "run"])

    async def test_approval_allows_exactly_what_was_asked(self):
        ask = Asker()
        tools = self.tools(Access(ask=ask))
        await tools["write"]("new.c", "int made;\n")
        self.assertTrue((self.root / "new.c").exists())
        self.assertEqual((ask.asked[0].action, ask.asked[0].target, ask.asked[0].contained),
                         ("write", str(self.root / "new.c"), True))
        await tools["edit"]("new.c", "made", "edited")  # the same file: not asked again
        self.assertEqual(len(ask.asked), 1)
        await tools["write"]("other.c", "x")
        self.assertEqual(len(ask.asked), 2)

    async def test_a_directory_approval_covers_reading_inside_it_and_nothing_else(self):
        ask = Asker()
        tools = handlers(workspace_read_tools(self.root, access=Access(ask=ask)))
        found = await tools["grep"]("int", path=str(self.outside / "sub"))
        self.assertEqual(len(found["matches"]), 1)
        await tools["read"](str(self.outside / "sub" / "b.h"))
        self.assertEqual(len(ask.asked), 1)
        await tools["read"](str(self.outside / "secret.key"))
        self.assertEqual(len(ask.asked), 2)

    async def test_a_refusal_is_remembered(self):
        ask = Asker(False)
        tools = self.tools(Access(ask=ask))
        for _ in range(3):
            with self.assertRaises(AccessDenied):
                await tools["read"](str(self.outside / "sub" / "b.h"))
        self.assertEqual(len(ask.asked), 1)

    async def test_forbidden_files_are_never_asked_about_and_are_left_out_of_a_search(self):
        ask = Asker()
        rules = lambda request: DENY if request.target.endswith(".key") else default_rules(request)
        (self.root / "in.key").write_text("int hidden;\n")
        tools = handlers(workspace_read_tools(self.root, access=Access(rules, ask)))
        with self.assertRaises(AccessDenied):
            await tools["read"]("in.key")
        found = await tools["grep"]("int")
        self.assertEqual((found["matches"], found["refused_files"]), (["a.c:1:int inside;"], 1))
        outside = await tools["grep"]("int", path=str(self.outside))
        self.assertEqual(outside["refused_files"], 1)
        self.assertNotIn("secret", " ".join(outside["matches"]))
        self.assertTrue(all(not request.target.endswith(".key") for request in ask.asked))

    async def test_a_symlink_out_of_the_workspace_is_judged_by_where_it_leads(self):
        (self.root / "link.h").symlink_to(self.outside / "sub" / "b.h")
        tools = handlers(workspace_read_tools(self.root, access=Access()))
        with self.assertRaises(AccessDenied):
            await tools["read"]("link.h")
        self.assertEqual((await tools["grep"]("int outside"))["matches"], [])

    async def test_an_unanswered_or_broken_prompt_refuses(self):
        async def silent(request):
            await asyncio.sleep(5)
            return True

        def broken(request):
            raise RuntimeError("no window")

        for ask in (silent, broken, lambda request: "yes"):  # only True approves
            with self.assertRaises(AccessDenied):
                await Access(ask=ask, timeout_s=0.05).check(Request("write", "/x", False))

    async def test_concurrent_identical_requests_ask_once(self):
        asked = []

        async def slow(request):
            asked.append(request)
            await asyncio.sleep(0.05)
            return True

        access = Access(ask=slow)
        await asyncio.gather(*(access.check(Request("write", "/x", False)) for _ in range(5)))
        self.assertEqual(len(asked), 1)

    @unittest.skipUnless(Sandbox.detect().available, "bwrap cannot build a sandbox here")
    async def test_a_sandboxed_command_runs_without_asking(self):
        ask = Asker(False)
        result = await bash_tool(self.root, access=Access(ask=ask)).handler("cat a.c")
        self.assertEqual((result["exit_code"], ask.asked), (0, []))

    async def test_an_unsandboxed_command_runs_only_when_approved(self):
        no, yes = Asker(False), Asker(True)
        with self.assertRaises(AccessDenied):
            await bash_tool(self.root, sandbox=Sandbox.none(), access=Access(ask=no)).handler("echo x > ran")
        self.assertFalse((self.root / "ran").exists())
        await bash_tool(self.root, sandbox=Sandbox.none(), access=Access(ask=yes)).handler("echo x > ran")
        self.assertTrue((self.root / "ran").exists())
        self.assertEqual((yes.asked[0].target, yes.asked[0].contained), ("echo x > ran", False))


if __name__ == "__main__":
    unittest.main()
