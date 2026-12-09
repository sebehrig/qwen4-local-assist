from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from qwen_assist.codex_session import main, model_catalog


class CodexSessionTests(unittest.TestCase):
    def test_waits_for_the_local_server_before_launching_codex(self):
        events = []

        @contextmanager
        def server(args):
            self.assertEqual(args.port, 8080)
            self.assertEqual(args.engine, "strata")
            events.append("ready")
            yield
            events.append("stopped")

        def launch(command, **kwargs):
            events.append("launch")
            self.assertEqual(command[:3], ["codex", "--profile", "qwen"])
            self.assertEqual(command[-1], "initial request")
            self.assertNotIn("--engine", command)
            self.assertIn('model_providers.local_qwen.base_url="http://127.0.0.1:32100/v1"', command)
            self.assertIn("127.0.0.1", kwargs["env"]["NO_PROXY"].split(","))
            return child

        child = MagicMock()
        child.__enter__.return_value = child
        child.wait.side_effect = [KeyboardInterrupt, 0]
        with (
            patch("qwen_assist.codex_session.cached_projector") as projector,
            patch("qwen_assist.codex_session.local_server", side_effect=server),
            patch("qwen_assist.codex_session.responses_bridge", return_value=nullcontext("http://127.0.0.1:32100/v1")),
            patch("qwen_assist.codex_session.subprocess.Popen", side_effect=launch) as popen,
        ):
            self.assertEqual(main(["--engine", "strata", "initial request"]), 0)
            popen.assert_called_once()
            projector.assert_not_called()

        self.assertEqual(events, ["ready", "launch", "stopped"])

    def test_explicit_llama_engine_loads_vision(self):
        projector = Path("/models/projector.gguf")
        with (
            patch("qwen_assist.codex_session.cached_projector", return_value=projector),
            patch("qwen_assist.codex_session.local_server", return_value=nullcontext()) as server,
            patch("qwen_assist.codex_session.responses_bridge", return_value=nullcontext()) as bridge,
            patch("qwen_assist.codex_session.subprocess.Popen") as popen,
        ):
            popen.return_value.__enter__.return_value.wait.return_value = 0
            self.assertEqual(main(["--engine", "llama.cpp", "initial request"]), 0)
            self.assertEqual(server.call_args.args[0].projector, projector)
            bridge.assert_called_once_with(8080, vision=True)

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
