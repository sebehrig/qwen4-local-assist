import json
import os
from pathlib import Path
import tempfile
import textwrap
import tomllib
import unittest
from unittest.mock import patch

from qwen_assist.codex_worker import _arguments, delegate


class CodexWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.workspace = self.root / 'repo.space "quoted"'
        self.workspace.mkdir()
        self.executable = self.root / "fake-codex"

    def write_fixture(self, body):
        self.executable.write_text("#!/usr/bin/env python3\n" + textwrap.dedent(body))
        self.executable.chmod(0o700)

    def run_worker(self, **overrides):
        return delegate(
            self.workspace,
            task="Fix the helper; keep $variables literal.",
            acceptance="Tests pass",
            paths=["src/example.py"],
            writable=True,
            executable=str(self.executable),
            **overrides,
        )

    def test_workspace_profile_is_scoped_in_both_modes(self):
        (self.workspace / "nested").mkdir()
        (self.workspace / "nested" / "SIGNING.PEM").write_text("synthetic secret")
        for writable, access in ((False, "read"), (True, "write")):
            argv = _arguments("codex", self.workspace, writable)
            settings = tomllib.loads("\n".join(
                argv[index + 1] for index, value in enumerate(argv) if value == "-c"
            ))
            profile = settings["permissions"][settings["default_permissions"]]
            self.assertEqual(profile["filesystem"][":root"], "deny")
            self.assertEqual(profile["filesystem"][":workspace_roots"]["."], access)
            self.assertEqual(profile["filesystem"][":workspace_roots"][".git"], "deny")
            self.assertEqual(profile["filesystem"][":workspace_roots"][".aws"], "deny")
            self.assertEqual(profile["filesystem"][":workspace_roots"]["nested/SIGNING.PEM"], "deny")
            self.assertFalse(profile["network"]["enabled"])
            self.assertEqual(settings["projects"][str(self.workspace)]["trust_level"], "untrusted")
            self.assertEqual(settings["web_search"], "disabled")
            self.assertFalse(settings["features"]["hooks"])
            self.assertNotIn("--trust", argv)
            self.assertNotIn("--sandbox", argv)

    def test_process_receives_task_on_stdin_and_returns_final_message(self):
        self.write_fixture("""
            import json, os, sys
            message = json.loads(sys.stdin.read().split("\\n\\n", 1)[1])
            assert message["task"] == "Fix the helper; keep $variables literal."
            assert message["relevant_paths"] == ["src/example.py"]
            assert message["acceptance_criteria"] == "Tests pass"
            assert "OPENAI_API_KEY" not in os.environ
            assert "SSH_AUTH_SOCK" not in os.environ
            assert sys.argv[-1] == "-"
            assert "--model=frontier-model" in sys.argv
            assert sys.argv[sys.argv.index("-C") + 1] == os.getcwd()
            print(json.dumps({"type": "thread.started", "thread_id": "test-thread"}))
            print("invalid line")
            print(json.dumps({"type": "item.completed", "item": {
                "type": "reasoning", "text": "Hidden scratch result"
            }}))
            for text in ("Working on it", "Fixed and tested"):
                print(json.dumps({"type": "item.completed", "item": {
                    "type": "agent_message", "text": text
                }}))
            print(json.dumps({"type": "turn.completed"}))
        """)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-secret", "SSH_AUTH_SOCK": "/test"}):
            self.assertEqual(self.run_worker(model="frontier-model"), {
                "status": "ok", "summary": "Fixed and tested", "thread_id": "test-thread"
            })

    def test_failed_turn_does_not_forward_diagnostics(self):
        self.write_fixture("""
            import json, sys
            print(json.dumps({"type": "item.completed", "item": {
                "type": "agent_message", "text": "Partial message"
            }}))
            print(json.dumps({"type": "turn.failed"}))
            print("network secret-debug-string", file=sys.stderr)
            sys.exit(5)
        """)
        result = self.run_worker()
        self.assertEqual(result["status"], "error")
        self.assertIn("exit 5", result["summary"])
        self.assertNotIn("secret-debug-string", json.dumps(result))
        self.assertNotIn("Partial message", json.dumps(result))

    def test_worker_times_out_and_closes_inherited_pipes(self):
        self.write_fixture("""
            import subprocess, sys
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(20)"])
        """)
        self.assertEqual(self.run_worker(timeout=0.25)["status"], "timeout")

    def test_stdout_budget_limits_worker_output(self):
        self.write_fixture("""
            import sys
            sys.stdout.write("x" * 10000)
        """)
        with patch("qwen_assist.codex_worker._MAX_EVENTS", 100):
            result = self.run_worker()
        self.assertEqual(result["status"], "error")
        self.assertIn("exceeded the limit", result["summary"])


if __name__ == "__main__":
    unittest.main()
