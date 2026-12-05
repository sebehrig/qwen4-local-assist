import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

from qwen_assist.workspace import Workspace, create_worktree
from qwen_assist.agent import Agent
from tests.smoke import SOURCE, fixture


def reply(*calls):
    return {"finish_reason": "tool_calls", "message": {"tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        for call_id, name, args in calls
    ]}}


class AgentIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "fixture"
        fixture(self.repo)
        self.workspace = Workspace(create_worktree(self.repo, self.root / "worktrees"))

    def test_reads_edits_and_reports_in_a_worktree(self):
        def model(messages, tools, max_tokens):
            if len(messages) == 2:
                return reply(("read", "read_file", {"path": "clamp.py"}))
            if len(messages) == 4:
                self.assertEqual(messages[-1]["tool_call_id"], "read")
                self.assertIn("min(max(value, upper), lower)", messages[-1]["content"])
                return reply(("edit", "replace_text", {"path": "clamp.py",
                             "old": "min(max(value, upper), lower)", "new": "min(max(value, lower), upper)"}))
            self.assertNotIn("error", json.loads(messages[-1]["content"]))
            return {"message": {"content": "Fixed clamp."}}

        self.assertEqual(Agent(model, self.workspace).run("Fix clamp"), "Fixed clamp.")
        self.assertEqual((self.repo / "clamp.py").read_text(), SOURCE)
        self.assertIn("min(max(value, lower), upper)", (self.workspace.root / "clamp.py").read_text())
        self.assertEqual(subprocess.check_output(["git", "status", "--porcelain"], cwd=self.repo), b"")

    def test_codex_is_absent_and_inert_without_opt_in(self):
        worker = Mock()
        agent = Agent(Mock(), self.workspace, codex=worker)
        self.assertNotIn("delegate_to_codex", agent.functions)
        self.assertIn("error", agent.execute("delegate_to_codex", "{}"))
        worker.assert_not_called()

    def test_delegation_is_scoped_once_and_returns_to_qwen(self):
        args = {"mode": "edit", "task": "Fix clamp", "acceptance": "Pass tests", "paths": ["clamp.py"]}
        worker = Mock(return_value={"status": "ok", "summary": "Changed the clamp expression"})

        def model(messages, tools, max_tokens):
            if len(messages) == 2:
                self.assertEqual(tools[-1]["function"]["name"], "delegate_to_codex")
                return reply(("one", "delegate_to_codex", args), ("two", "delegate_to_codex", args))
            self.assertIn("Changed the clamp expression", messages[-2]["content"])
            self.assertIn("already been used", messages[-1]["content"])
            return {"message": {"content": "Delegated."}}

        self.assertEqual(Agent(model, self.workspace, allow_codex=True, codex=worker).run("Fix it"), "Delegated.")
        worker.assert_called_once_with(self.workspace.root, task="Fix clamp", acceptance="Pass tests",
                                       paths=["clamp.py"], writable=True)

    def test_delegation_rejects_outside_path_and_scope_override(self):
        worker = Mock()
        agent = Agent(Mock(), self.workspace, allow_codex=True, codex=worker)
        args = {"mode": "read", "task": "Read", "acceptance": "Summary", "paths": ["../outside"]}
        for extras in ({}, {"workspace": "/"}):
            self.assertIn("error", agent.execute("delegate_to_codex", json.dumps({**args, **extras})))
        worker.assert_not_called()

    def test_duplicate_call_id_does_not_apply_partial_batch(self):
        model = Mock(return_value=reply(("same", "write_file", {"path": "new.txt", "content": "text"}),
                                        ("same", "diff", {})))
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            Agent(model, self.workspace).run("Edit")
        self.assertFalse((self.workspace.root / "new.txt").exists())

    def test_step_and_completion_budget_errors_are_visible(self):
        with self.assertRaisesRegex(RuntimeError, "step limit"):
            Agent(Mock(return_value=reply(("one", "diff", {}))), self.workspace).run("Diff", max_steps=1)
        model = Mock(return_value={"finish_reason": "length", "message": {"content": "truncated"}})
        with self.assertRaisesRegex(RuntimeError, "token limit"):
            Agent(model, self.workspace).run("Diff")


if __name__ == "__main__":
    unittest.main()
