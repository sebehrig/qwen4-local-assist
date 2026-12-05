#!/usr/bin/env python3
"""Exercise live Qwen and optional hosted Codex on disposable Python code."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from qwen_assist.workspace import GIT_ENV, Workspace, create_worktree
from qwen_assist.codex_worker import delegate
from qwen_assist.agent import Agent, LocalModel, terminal_text
from qwen_assist.runtime import project_directory


SOURCE = '''def clamp(value, lower, upper):
    """Return value constrained to the inclusive bounds."""
    return min(max(value, upper), lower)
'''
TESTS = '''import unittest
from clamp import clamp


class ClampTests(unittest.TestCase):
    def test_bounds_and_middle(self):
        self.assertEqual(clamp(-4, 0, 5), 0)
        self.assertEqual(clamp(3, 0, 5), 3)
        self.assertEqual(clamp(8, 0, 5), 5)
'''
TEST_COMMAND = ["python3", "-B", "-m", "unittest", "-v"]
TASK = "Fix clamp.py so values already within bounds are preserved and values outside are clamped."


def fixture(repo):
    repo.mkdir()
    (repo / "clamp.py").write_text(SOURCE, encoding="utf-8")
    (repo / "test_clamp.py").write_text(TESTS, encoding="utf-8")
    for args in (["init", "-q"], ["add", "--", "clamp.py", "test_clamp.py"], ["commit", "-qm", "Fixture"]):
        subprocess.run(["git", "-c", "user.name=Qwen Lab", "-c", "user.email=lab@example.invalid",
                        "-c", "commit.gpgSign=false", "-c", "core.hooksPath=/dev/null", *args],
                       cwd=repo, env=GIT_ENV, check=True, timeout=20)


def verify(workspace):
    # The agent and worker see the tests. Confirm they verified the original test suite.
    workspace.validate_path("clamp.py")
    if workspace.validate_path("test_clamp.py").read_bytes() != TESTS.encode():
        raise RuntimeError("The worktree changed the original fixture test file")
    changes = workspace.diff()
    if changes.get("changed") != ["clamp.py"] or changes.get("untracked") or changes.get("truncated"):
        raise RuntimeError("The fixture should have exactly one change in clamp.py")
    result = workspace.run_tests()
    if not result.get("ok"):
        raise RuntimeError(f"Fixture tests did not pass: {result}")


def smoke(root, port, use_codex):
    repo = root / "fixture"
    fixture(repo)
    worktrees = root / "worktrees"
    baseline = Workspace(create_worktree(repo, worktrees), TEST_COMMAND)
    before = baseline.run_tests()
    if before.get("exit_code") != 1 or "AssertionError" not in str(before):
        raise RuntimeError(f"Could not reproduce the fixture's failing test in the sandbox: {before}")
    model = LocalModel(port, "qwen4", 300)

    def trace(name):
        print(terminal_text(f"Tool: {name}"), file=sys.stderr, flush=True)

    begin = time.monotonic()
    answer = Agent(model, baseline, trace=trace).run(TASK)
    verify(baseline)
    print(f"Qwen local edit passed in {time.monotonic() - begin:.1f}s")
    print(terminal_text(answer))
    if use_codex:
        delegated = Workspace(create_worktree(repo, worktrees), TEST_COMMAND)
        successful = False

        def worker(path, **request):
            nonlocal successful
            result = delegate(path, **request)
            if result.get("status") == "ok" and request["writable"]:
                verify(delegated)
                successful = True
            return result

        begin = time.monotonic()
        prompt = (f"{TASK} Delegate the edit to Codex in edit mode as your first tool call. "
                  "Inspect the resulting diff and run the tests. Keep the fixture tests unchanged.")
        answer = Agent(model, delegated, allow_codex=True, trace=trace, codex=worker).run(prompt)
        if not successful:
            raise RuntimeError("No hosted Codex edit passed the fixture tests before Qwen resumed")
        verify(delegated)
        print(f"Qwen → Codex edit passed in {time.monotonic() - begin:.1f}s")
        print(terminal_text(answer))
    if (repo / "clamp.py").read_bytes() != SOURCE.encode():
        raise RuntimeError("The original fixture was modified")
    print(f"Fixture and reviewable worktrees: {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--allow-codex", action="store_true", help="Test one hosted Codex delegation using synthetic code")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    root = None
    try:
        state = project_directory(".local-llm")
        root = Path(tempfile.mkdtemp(prefix="smoke-", dir=state))
        smoke(root, args.port, args.allow_codex)
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(terminal_text(f"Smoke test failed: {exc}"), file=sys.stderr)
        if root is not None:
            print(terminal_text(f"Fixture retained: {root}"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
