from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from qwen_assist.cloud_mcp import app_turn, dispatch


class CloudMcpTests(unittest.TestCase):
    def test_consultation_uses_an_ephemeral_thread_and_preserves_the_brief(self):
        thread = {"thread": {"id": "thread"}}
        turn = {"turn": {"id": "turn"}}
        events = [
            {"id": 1, "result": {}},
            {"id": 2, "result": thread},
            {"method": "item/completed", "params": {
                "threadId": "thread", "turnId": "turn", "item": {"type": "agentMessage", "text": "Advice"},
            }},
            {"id": 3, "result": turn},
            {"method": "turn/completed", "params": {
                "threadId": "thread", "turn": {"id": "turn", "status": "completed"},
            }},
        ]
        process = SimpleNamespace(stdin=StringIO(), stdout=StringIO("\n".join(map(json.dumps, events))))

        phases = []
        self.assertEqual(app_turn(process, Path("/empty"), "Synthetic brief", progress=phases.append), "Advice")
        self.assertEqual(phases, ["Starting hosted session", "Submitting approved brief", "Hosted turn running"])
        requests = [json.loads(line) for line in process.stdin.getvalue().splitlines()]
        self.assertEqual([request["method"] for request in requests], [
            "initialize", "initialized", "thread/start", "turn/start",
        ])
        self.assertEqual(requests[2]["params"]["cwd"], "/empty")
        self.assertEqual(requests[2]["params"]["modelProvider"], "openai")
        self.assertTrue(requests[2]["params"]["ephemeral"])
        self.assertEqual(requests[3]["params"]["input"][0]["text"], "Synthetic brief")

    def test_discovery_and_invalid_briefs_do_not_start_a_worker(self):
        with patch("qwen_assist.cloud_mcp.consult") as consult:
            tool, = dispatch("tools/list", {})["tools"]
            self.assertEqual(tool["name"], "consult")
            failure = dispatch("tools/call", {"name": "consult", "arguments": {"brief": ""}})
            self.assertTrue(failure["isError"])
            consult.assert_not_called()
