import unittest

from qwen_assist.responses_bridge import check_images, flatten_request, restore_calls


class ResponsesBridgeTests(unittest.TestCase):
    def test_image_attachments_survive_tool_translation(self):
        image = {"type": "input_image", "image_url": "data:image/png;base64,abc"}
        request = {"input": [{"role": "user", "content": [image]}]}
        with self.assertRaisesRegex(ValueError, "Vision is disabled"):
            check_images(request, vision=False)
        check_images(request, vision=True)
        flatten_request(request)
        self.assertEqual(request["input"][0]["content"], [image])
        image["image_url"] = "https://example.invalid/file.png"
        with self.assertRaisesRegex(ValueError, "Attach a local image"):
            check_images(request, vision=True)

    def test_round_trips_mcp_tools_and_keeps_call_ids(self):
        consultation = {"type": "function", "name": "consult", "parameters": {"type": "object"}}
        namespace = {"type": "namespace", "name": "mcp__cloud_codex", "tools": [consultation]}
        call = {"type": "function_call", "name": "consult", "namespace": "mcp__cloud_codex",
                "call_id": "call_1", "arguments": "{}"}
        output = {"type": "function_call_output", "call_id": "call_1", "output": "Advice"}
        request = {
            "input": [{"type": "additional_tools", "tools": [namespace]}, call, output],
            "tools": [
                {"type": "function", "name": "exec_command"}, namespace,
                {"type": "namespace", "name": "mcp__other", "tools": [consultation]},
                {"type": "function", "name": "mcp__other__consult"},
            ],
        }
        names = flatten_request(request)
        flat = "mcp__cloud_codex__consult"
        self.assertEqual([tool["name"] for tool in request["tools"]], ["exec_command", flat])
        self.assertEqual(request["input"][0]["name"], flat)
        self.assertNotIn("namespace", request["input"][0])
        self.assertEqual(request["input"][1], output)
        event = {"type": "response.completed", "response": {"output": request["input"][:1]}}
        restore_calls(event, names)
        self.assertEqual(event["response"]["output"], [call])
