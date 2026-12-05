from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from qwen_assist.workspace import Workspace, create_worktree


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.PIPE,
    ).strip()


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.scratch = Path(temp.name)
        self.repo = self.scratch / "example"
        self.repo.mkdir()
        git(self.repo, "init", "-b", "main")
        git(self.repo, "config", "user.name", "Fixture")
        git(self.repo, "config", "user.email", "fixture@example.invalid")
        git(self.repo, "config", "commit.gpgsign", "false")
        (self.repo / "calc.py").write_text("answer = 40\nrepeat = 1\nrepeat = 1\n")
        (self.repo / ".env").write_text("PRIVATE = secret\n")
        (self.repo / ".gitignore").write_text("ignored.txt\n")
        (self.repo / "escape").symlink_to(self.scratch)
        git(self.repo, "add", ".")
        git(self.repo, "commit", "-m", "Fixture")

    def create(self):
        return Workspace(create_worktree(self.repo, self.scratch / "worktrees"))

    def test_detached_head_and_changes_are_isolated(self):
        (self.repo / "calc.py").write_text("dirty original\n")
        workspace = self.create()
        self.assertEqual(git(workspace.root, "rev-parse", "--abbrev-ref", "HEAD"), "HEAD")
        workspace.replace_text("calc.py", "40", "42")
        workspace.write_file("tests/test_calc.py", "assert True\n")
        self.assertEqual((self.repo / "calc.py").read_text(), "dirty original\n")
        diff = workspace.diff()
        self.assertIn("+answer = 42", diff["patch"])
        self.assertEqual(diff["changed"], ["calc.py"])
        self.assertEqual(diff["untracked"], ["tests/test_calc.py"])

    def test_checkout_disables_filters_and_hooks(self):
        attributes = self.repo / ".gitattributes"
        attributes.write_text("calc.py filter=custom\n")
        git(self.repo, "add", ".gitattributes")
        git(self.repo, "commit", "-m", "Configure filter")
        git(self.repo, "config", "filter.custom.smudge", "sed s/40/99/")
        git(self.repo, "config", "filter.custom.required", "true")
        hook_output = self.scratch / "hook-ran"
        hook = self.repo / ".git" / "hooks" / "post-checkout"
        hook.write_text(f"#!/bin/sh\ntouch '{hook_output}'\n")
        hook.chmod(0o755)
        workspace = self.create()
        self.assertIn("answer = 40", workspace.read_file("calc.py")["content"])
        self.assertFalse(hook_output.exists())

        git(self.repo, "config", "filter.custom.clean", f"touch '{hook_output}'")
        workspace.replace_text("calc.py", "40", "42")
        self.assertIn("+answer = 42", workspace.diff()["patch"])
        self.assertFalse(hook_output.exists())

    def test_bounds_and_edit_validation(self):
        workspace = self.create()
        content = workspace.read_file("calc.py", 2, 2)
        self.assertEqual(content["content"], "repeat = 1\n")
        matches = workspace.search("answer", "*.py")["matches"]
        self.assertEqual(matches, [{"path": "calc.py", "line": 1, "text": "answer = 40"}])
        with self.assertRaises(ValueError):
            workspace.replace_text("calc.py", "repeat", "change")
        with self.assertRaises(ValueError):
            workspace.read_file("calc.py", 1, 201)
        with self.assertRaises(ValueError):
            workspace.write_file("calc.py", "overwrite")
        with self.assertRaises(ValueError):
            workspace.write_file("ignored.txt", "ignored")
        with self.assertRaises(ValueError):
            workspace.write_file("huge.txt", "x" * (256 * 1024 + 1))

    def test_protected_paths_are_not_listed_read_searched_or_diffed(self):
        workspace = self.create()
        paths = workspace.list_files()["paths"]
        self.assertNotIn(".env", paths)
        self.assertNotIn("escape", paths)
        (workspace.root / ".env").write_text("more secret\n")
        (workspace.root / "escape").unlink()
        (workspace.root / "escape").symlink_to("/etc")
        self.assertEqual(workspace.search("secret")["matches"], [])
        self.assertEqual(workspace.diff()["changed"], [])
        with self.assertRaises(ValueError):
            workspace.read_file(".env")
        for path in (".git", "../outside.py", "/etc/passwd", "escape/passwd", ".codex/config.toml"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                workspace.write_file(path, "blocked")

    def test_patch_does_not_expose_protected_former_descendants(self):
        private_dir = self.repo / "config"
        private_dir.mkdir()
        (private_dir / ".env").write_text("PRIVATE = secret\n")
        git(self.repo, "add", "-f", "config/.env")
        git(self.repo, "commit", "-m", "Add fixture inside directory")
        workspace = self.create()
        git(workspace.root, "rm", "config/.env")
        (workspace.root / "config").write_text("replacement\n")
        git(workspace.root, "add", "config")
        diff = workspace.diff()
        self.assertIn("+replacement", diff["patch"])
        self.assertNotIn("PRIVATE", diff["patch"])
        self.assertEqual(diff["protected_changes"], 1)

    def test_test_command_needs_bubblewrap(self):
        workspace = self.create()
        with self.assertRaises(ValueError):
            workspace.run_tests()
        workspace.test_command = ["python3", "-m", "unittest"]
        with patch("qwen_assist.workspace.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "require bubblewrap"):
                workspace.run_tests()

    def test_test_command_runs_inside_restricted_argv(self):
        workspace = self.create()
        workspace.test_command = ["python3", "-m", "unittest"]
        with (
            patch("qwen_assist.workspace.shutil.which", return_value="/usr/bin/bwrap"),
            patch("qwen_assist.workspace._run", return_value=(0, b"passed", b"", False)) as runner,
        ):
            result = workspace.run_tests()
        args = runner.call_args.args[0]
        self.assertEqual(args[0], "/usr/bin/bwrap")
        self.assertIn("--unshare-all", args)
        self.assertIn("--clearenv", args)
        mount = args.index(str(workspace.root))
        self.assertEqual(args[mount - 1:mount + 2], ["--ro-bind", str(workspace.root), "/workspace"])
        private = args.index("/workspace/.env")
        self.assertEqual(args[private - 2:private], ["--ro-bind", "/dev/null"])
        self.assertEqual(args[-4:], ["--", "python3", "-m", "unittest"])
        self.assertEqual(result["stdout"], "passed")
        self.assertTrue(result["ok"])


if __name__ == "__main__":
    unittest.main()
