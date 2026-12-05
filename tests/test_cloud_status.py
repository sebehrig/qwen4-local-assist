from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen_assist.cloud_mcp import dispatch
from qwen_assist.cloud_status import describe, read_status, record_status
from qwen_assist.responses_bridge import show_cloud_proposals


class CloudStatusTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        patcher = patch("qwen_assist.cloud_status.status_directory", return_value=self.directory)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_proposal_and_approved_brief_are_visible_in_order(self):
        brief = "First line.\nSecond line."
        seen = set()
        item = {"type": "function_call", "namespace": "mcp__cloud_codex", "name": "consult",
                "arguments": '{"brief":"First line.\\nSecond line."}'}
        show_cloud_proposals([item], seen)
        proposed = read_status(self.directory)
        self.assertEqual(proposed["brief"], brief)
        self.assertIn("Nothing has been sent", describe(proposed, proposed["updated"]))
        self.assertEqual((self.directory / "latest.json").stat().st_mode & 0o777, 0o600)

        def consult(actual, *, progress):
            self.assertEqual(actual, brief)
            progress("Hosted turn running")
            running = read_status(self.directory)
            self.assertEqual(running["brief"], brief)
            self.assertIn("last update 7s ago", describe(running, running["updated"] + 7))
            return "Advice"

        with patch("qwen_assist.cloud_mcp.consult", side_effect=consult):
            self.assertEqual(dispatch("tools/call", {
                "name": "consult", "arguments": {"brief": brief},
            })["content"][0]["text"], "Advice")
        show_cloud_proposals([item], seen)
        self.assertEqual(read_status(self.directory)["phase"], "completed")

    def test_late_updates_cannot_replace_the_latest_call(self):
        older = record_status("Older", "Starting hosted session")
        record_status("Newer", "proposed")
        record_status("Older", "completed", call_id=older, started=0)
        self.assertEqual(read_status(self.directory)["brief"], "Newer")
