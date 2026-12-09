from argparse import Namespace
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from qwen_assist.codex_worker import _arguments, delegate
from qwen_assist.agent import Agent, LocalModel
from qwen_assist.inference import configure_engine, strata_command
from qwen_assist.session import interactive, local_server, send_handoff, server_state


def events(*choices):
    return BytesIO(b"".join(
        b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"
        for choice in choices
    ) + b"data: [DONE]\n\n")


class SessionTest(unittest.TestCase):
    def test_follow_up_model_request_includes_previous_turn(self):
        model = Mock(side_effect=[
            {"message": {"content": "The number is 42."}},
            {"message": {"content": "It was 42."}},
        ])
        history = []
        agent = Agent(model, None)
        agent.run("Choose a number.", history=history)
        agent.run("What was it?", history=history)
        messages, tools, _ = model.call_args.args
        self.assertEqual(tools, [])
        self.assertEqual([entry["role"] for entry in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[2]["content"], "The number is 42.")
        self.assertEqual(history[-1]["content"], "It was 42.")

    def test_streaming_tool_call_is_reassembled_before_execution(self):
        on_text = Mock()
        model = LocalModel(8080, "qwen4", 60, on_text=on_text)
        model.opener = Mock()
        model.opener.open.side_effect = [
            events(
                {"delta": {"tool_calls": [{"index": 0, "id": "call", "function": {"name": "read_file"}}]}},
                {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"path":'}}]}},
                {"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"module.py"}'}}]}},
                {"delta": {}, "finish_reason": "tool_calls"},
            ),
            events(
                {"delta": {"reasoning_content": "Internal.", "content": "Readable "}},
                {"delta": {"content": "file."}},
                {"delta": {}, "finish_reason": "stop"},
            ),
        ]
        workspace = Mock()
        workspace.read_file.return_value = {"content": "print(42)"}
        history = []
        self.assertEqual(Agent(model, workspace).run("Read the file.", history=history), "Readable file.")
        workspace.read_file.assert_called_once_with(path="module.py")
        request = model.opener.open.call_args.args[0]
        self.assertTrue(json.loads(request.data)["stream"])
        self.assertEqual([call.args[0] for call in on_text.call_args_list], ["Readable ", "file."])
        self.assertEqual(history[2]["tool_call_id"], "call")

    def test_truncated_stream_does_not_execute_tools(self):
        model = LocalModel(8080, "qwen4", 60, on_text=Mock())
        model.opener = Mock()
        model.opener.open.return_value = events(
            {"delta": {"tool_calls": [{"index": 0, "id": "call", "function": {
                "name": "write_file", "arguments": '{"path":"oops","content":"x"}',
            }}]}},
        )
        workspace = Mock()
        with self.assertRaisesRegex(RuntimeError, "ended the stream"):
            Agent(model, workspace).run("Write something.")
        workspace.write_file.assert_not_called()

    def test_ready_server_must_expose_qwen4_alias(self):
        opener = Mock()
        opener.open.side_effect = [BytesIO(b'{"status":"ok"}'), BytesIO(b'{"data":[{"id":"other"}]}')]
        with self.assertRaisesRegex(RuntimeError, "model named qwen4"):
            server_state(opener, "http://127.0.0.1:8080")

    def test_strata_reports_loading_before_advertising_models(self):
        opener = Mock()
        opener.open.return_value = BytesIO(b'{"status":"ok","service":"strata","loaded":false}')
        self.assertEqual(server_state(opener, "http://127.0.0.1:8080", engine="strata"), ("loading", None))
        opener.open.assert_called_once()

    def test_strata_ready_reports_its_context(self):
        opener = Mock()
        opener.open.side_effect = [
            BytesIO(b'{"status":"ok","service":"strata","loaded":true,"max_context":65536}'),
            BytesIO(b'{"data":[{"id":"qwen4"}]}'),
        ]
        self.assertEqual(server_state(opener, "http://127.0.0.1:8080", engine="strata"), ("ready", 65536))

    def test_existing_server_of_a_different_engine_is_rejected(self):
        opener = Mock()
        opener.open.return_value = BytesIO(b'{"status":"ok"}')
        with self.assertRaisesRegex(RuntimeError, r"serving llama\.cpp"):
            server_state(opener, "http://127.0.0.1:8080", engine="strata")

    def test_configured_strata_is_preferred_and_legacy_backend_selects_llama(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {}, clear=True), patch(
            "qwen_assist.inference.STRATA_DIRECTORY", Path(directory)
        ):
            for profile_exists, backend, expected in (
                (False, None, "llama.cpp"), (True, None, "strata"), (True, "cpu", "llama.cpp"),
            ):
                with self.subTest(profile_exists=profile_exists, backend=backend):
                    if profile_exists:
                        (Path(directory) / "profile.json").touch()
                    args = Namespace(engine=None, backend=backend, strata_profile=None)
                    configure_engine(args, llama_backend="vulkan")
                    self.assertEqual(args.engine, expected)
                    self.assertEqual(args.backend, backend or "vulkan")

    def test_strata_run_config_adds_alias_and_preserves_mtp(self):
        with TemporaryDirectory() as directory, patch.dict("os.environ", {"QWEN_STRATA_BIN": "/opt/strata"}):
            state = Path(directory)
            source = state / "source.json"
            original = {"args": ["--max-ctx", "32768", "--spec", "2"], "aliases": ["local"],
                        "qwen4_mtp": "/models/draft", "qwen4_mtp_mode": "on"}
            source.write_text(json.dumps(original))
            args = Namespace(strata_profile=source, context=65536, port=18082)
            with strata_command(args, state) as command:
                profile = Path(command[command.index("--profile") + 1])
                config = json.loads(profile.read_text())
                self.assertEqual(config["aliases"], ["local", "qwen4"])
                self.assertEqual(config["args"], ["--spec", "2", "--max-context", "65536"])
                self.assertEqual(config["qwen4_mtp"], "/models/draft")
                self.assertEqual(config["qwen4_mtp_mode"], "on")
                self.assertIn("--offline", command)
                self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
            self.assertFalse(profile.exists())
            self.assertEqual(json.loads(source.read_text()), original)

    def test_vision_session_rejects_an_existing_text_server(self):
        opener = Mock()
        opener.open.side_effect = [
            BytesIO(b'{"status":"ok"}'),
            BytesIO(b'{"data":[{"id":"qwen4","architecture":{"input_modalities":["text"]}}]}'),
        ]
        with self.assertRaisesRegex(RuntimeError, "text-only mode"):
            server_state(opener, "http://127.0.0.1:8080", require_images=True)

    def test_reuses_ready_server_without_starting_or_stopping_it(self):
        args = Namespace(port=8080)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), patch(
            "qwen_assist.session.project_directory", return_value=Path(directory)
        ), patch("qwen_assist.session.server_state", return_value=("ready", 65536)), patch(
            "qwen_assist.session.subprocess.Popen"
        ) as start:
            with local_server(args):
                self.assertEqual(args.context, 65536)
            start.assert_not_called()

    def test_started_server_is_stopped_when_session_raises(self):
        args = Namespace(port=8080, backend="vulkan", context=32768)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), patch(
            "qwen_assist.session.project_directory", return_value=Path(directory)
        ), patch("qwen_assist.session.server_state", return_value=("absent", None)), patch(
            "qwen_assist.session.runtime_directory", return_value=Path(directory)
        ), patch("qwen_assist.session.find_server", return_value="llama-server"), patch(
            "qwen_assist.session.server_environment", return_value={}
        ), patch("qwen_assist.session.wait_for_server", return_value=None), patch(
            "qwen_assist.session.subprocess.Popen"
        ) as start:
            args.model_file = Path(directory) / "cached.gguf"
            args.model_file.touch()
            process = start.return_value
            process.poll.return_value = None
            with self.assertRaisesRegex(ValueError, "session failed"):
                with local_server(args):
                    raise ValueError("session failed")
            command = start.call_args.args[0]
            self.assertIn("--offline", command)
            self.assertEqual(command[command.index("--gpu-layers") + 1], "40")
            process.terminate.assert_called_once()
            process.wait.assert_called_once_with(timeout=10)

    def test_handoff_requires_approval_and_passes_only_the_brief(self):
        def worker(workspace, **kwargs):
            self.assertEqual(list(workspace.iterdir()), [])
            self.assertEqual(kwargs["task"], "Synthetic repro")
            self.assertEqual(kwargs["paths"], [])
            self.assertFalse(kwargs["writable"])
            self.assertTrue(kwargs["brief_only"])
            return {"status": "ok", "summary": "Reviewed."}

        output = StringIO()
        with redirect_stdout(output), patch("builtins.input", side_effect=["", "yes"]), patch(
            "qwen_assist.session.delegate", side_effect=worker
        ) as send:
            send_handoff("Synthetic repro")
            send.assert_not_called()
            send_handoff("Synthetic repro")
            send.assert_called_once()
        self.assertIn("Reviewed.", output.getvalue())

    def test_terminal_does_not_send_a_brief_by_default(self):
        args = Namespace(port=8080, allow_codex=False)
        model = Mock(return_value={"message": {"content": "I'll review this locally."}})
        with redirect_stdout(StringIO()) as output, patch("builtins.input", side_effect=[
            "/codex Synthetic repro", "Use Codex to review the repo", "/quit",
        ]), patch("qwen_assist.session.send_handoff") as send, patch("qwen_assist.session.LocalModel", return_value=model):
            interactive(args, None)
        send.assert_not_called()
        self.assertEqual(model.call_args.args[1], [])
        self.assertIn("enable reviewed briefs", output.getvalue())

    def test_qwen_resumes_local_work_after_the_operator_reviews_a_brief(self):
        request = "Investigate the flaky test and fix it"
        brief = "Compare strategies for isolating flaky tests in a Python library."
        for reply, status in (("n", "declined"), ("y", "ok")):
            with self.subTest(reply=reply):
                workspace = Mock()
                workspace.read_file.return_value = {"content": "Confidential repository content."}
                workspace.run_tests.return_value = {"ok": True}
                responses = [
                    {"message": {"tool_calls": [{"id": "read", "function": {
                        "name": "read_file", "arguments": '{"path":"private.py"}',
                    }}]}},
                    {"message": {"tool_calls": [{"id": "handoff", "function": {
                        "name": "delegate_to_codex", "arguments": json.dumps({"brief": brief}),
                    }}]}},
                ]
                if status == "ok":
                    responses.append({"message": {"tool_calls": [{"id": "test", "function": {
                        "name": "run_tests", "arguments": "{}",
                    }}]}})
                responses.append({"message": {"content": "Finished the request."}})
                model = Mock(side_effect=responses)

                def worker(root, **kwargs):
                    self.assertEqual(list(root.iterdir()), [])
                    self.assertEqual(kwargs["task"], brief)
                    self.assertEqual(kwargs["paths"], [])
                    self.assertFalse(kwargs["writable"])
                    self.assertTrue(kwargs["brief_only"])
                    self.assertEqual(kwargs["model"], "frontier-model")
                    return {"status": "ok", "summary": "Reproduce the test in isolation."}

                with redirect_stdout(StringIO()) as output, patch("builtins.input", side_effect=[
                    request, reply, "/quit",
                ]), patch("qwen_assist.session.LocalModel", return_value=model), patch(
                    "qwen_assist.session.delegate", side_effect=worker
                ) as send:
                    interactive(Namespace(port=8080, allow_codex=True, codex_model="frontier-model"), workspace)

                workspace.read_file.assert_called_once_with(path="private.py")
                self.assertIn(brief, output.getvalue())
                messages, tools, _ = model.call_args.args
                handoff = next(tool["function"] for tool in tools if tool["function"]["name"] == "delegate_to_codex")
                self.assertEqual(handoff["parameters"]["required"], ["brief"])
                result = next(message for message in messages if message.get("tool_call_id") == "handoff")
                self.assertEqual(json.loads(result["content"])["status"], status)
                if status == "ok":
                    send.assert_called_once()
                    workspace.run_tests.assert_called_once_with()
                    self.assertIn("Reproduce the test in isolation.", result["content"])
                else:
                    send.assert_not_called()
                    workspace.run_tests.assert_not_called()

    def test_initial_prompt_runs_before_input_and_status_does_not_call_qwen(self):
        args = Namespace(port=8080, allow_codex=False, plain=True, prompt="Explain the setup")
        model = Mock(side_effect=[
            {"message": {"content": "Setup explained."}},
            {"message": {"content": "Install Git."}},
        ])
        with redirect_stdout(StringIO()) as output, patch("builtins.input", side_effect=[
            "/status", "What should I install?", "/quit",
        ]), patch("qwen_assist.session.LocalModel", return_value=model):
            interactive(args, None)

        self.assertIn("127.0.0.1:8080", output.getvalue())
        self.assertIn("text chat", output.getvalue())
        self.assertEqual(model.call_count, 2)
        messages, _, _ = model.call_args.args
        self.assertEqual([entry["content"] for entry in messages[1:]], [
            "Explain the setup", "Setup explained.", "What should I install?",
        ])

    def test_brief_worker_rejects_nonempty_directory_and_forces_chatgpt(self):
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            argv = _arguments("/usr/bin/codex", workspace, False, brief_only=True)
            self.assertIn('forced_login_method="chatgpt"', argv)
            self.assertIn("--skip-git-repo-check", argv)
            (workspace / "private.txt").touch()
            with self.assertRaisesRegex(ValueError, "empty read-only workspace"):
                delegate(workspace, task="brief", acceptance="answer", paths=[], writable=False,
                         brief_only=True)

    def test_brief_worker_rejects_global_instructions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "work"
            workspace.mkdir()
            (root / "AGENTS.md").write_text("Private guidance.")
            with patch.dict("os.environ", {"CODEX_HOME": str(root)}), patch("qwen_assist.codex_worker.subprocess.Popen") as start:
                with self.assertRaisesRegex(ValueError, "would load global instructions"):
                    delegate(workspace, task="brief", acceptance="answer", paths=[], writable=False,
                             brief_only=True)
            start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
