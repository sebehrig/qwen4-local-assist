from contextlib import contextmanager, nullcontext
import json
import unittest
from unittest.mock import MagicMock, patch

from qwen_assist.codex_session import main, model_catalog


class CodexSessionTests(unittest.TestCase):
    def test_waits_for_the_local_server_before_launching_codex(self):
        events = []

        @contextmanager
        def server(args):
            self.assertEqual(args.port, 8080)
            events.append("ready")
            yield
            events.append("stopped")

        def launch(command, **kwargs):
            events.append("launch")
            self.assertEqual(command[:3], ["codex", "--profile", "qwen"])
            self.assertEqual(command[-1], "initial request")
            self.assertIn('model_providers.local_qwen.base_url="http://127.0.0.1:32100/v1"', command)
            self.assertIn("127.0.0.1", kwargs["env"]["NO_PROXY"].split(","))
            return child

        child = MagicMock()
        child.__enter__.return_value = child
        child.wait.side_effect = [KeyboardInterrupt, 0]
        with (
            patch("qwen_assist.codex_session.cached_projector", return_value=None),
            patch("qwen_assist.codex_session.local_server", side_effect=server),
            patch("qwen_assist.codex_session.responses_bridge", return_value=nullcontext("http://127.0.0.1:32100/v1")),
            patch("qwen_assist.codex_session.subprocess.Popen", side_effect=launch) as popen,
        ):
            self.assertEqual(main(["initial request"]), 0)
            popen.assert_called_once()

        self.assertEqual(events, ["ready", "launch", "stopped"])

    def test_catalog_advertises_images_only_with_vision(self):
        for vision in (False, True):
            with self.subTest(vision=vision), model_catalog(vision=vision) as catalog:
                modes = json.loads(catalog.read_text())["models"][0]["input_modalities"]
                self.assertEqual(modes, ["text", "image"] if vision else ["text"])

    def test_version_does_not_start_the_model(self):
        with patch("qwen_assist.codex_session.local_server") as server, patch(
            "qwen_assist.codex_session.subprocess.Popen"
        ) as popen:
            popen.return_value.__enter__.return_value.wait.return_value = 0
            self.assertEqual(main(["--version"]), 0)
            server.assert_not_called()
