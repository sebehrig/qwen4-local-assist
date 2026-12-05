import hashlib
import io
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from qwen_assist import runtime


def archive_with(filename):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        content = b"#!/bin/sh\nexit 0\n"
        member = tarfile.TarInfo(filename)
        member.size = len(content)
        member.mode = 0o755
        archive.addfile(member, io.BytesIO(content))
    return output.getvalue()


class RuntimeTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory).resolve()
        self.enterContext(patch.object(runtime, "PROJECT_ROOT", self.root))

    def mock_release(self, contents, *, digest=None):
        if digest is None:
            digest = hashlib.sha256(contents).hexdigest()
        self.enterContext(patch.dict(runtime.RELEASES, {"cpu": ("release.tar.gz", digest)}))
        return self.enterContext(patch.object(runtime, "urlopen", return_value=io.BytesIO(contents)))

    def test_setup_verifies_and_reuses_local_runtime(self):
        request = self.mock_release(archive_with("bin/llama-server"))
        server = runtime.install_runtime("cpu")
        self.assertEqual(server, runtime.runtime_directory("cpu") / "bin/llama-server")
        self.assertTrue(os.access(server, os.X_OK))
        self.assertEqual(runtime.install_runtime("cpu"), server)
        request.assert_called_once()

    def test_incorrect_hash_does_not_publish_runtime(self):
        self.mock_release(archive_with("llama-server"), digest="0" * 64)
        with self.assertRaisesRegex(RuntimeError, "SHA-256"):
            runtime.install_runtime("cpu")
        self.assertFalse(runtime.runtime_directory("cpu").exists())

    def test_escaping_archive_does_not_publish_runtime(self):
        self.mock_release(archive_with("../llama-server"))
        with self.assertRaises(tarfile.OutsideDestinationError):
            runtime.install_runtime("cpu")
        self.assertFalse(runtime.runtime_directory("cpu").exists())

    def test_default_serve_uses_project_cache_and_loopback(self):
        server = self.root / "llama-server"
        server.touch(mode=0o755)
        with patch.dict(os.environ, {
            "LLAMA_ARG_HOST": "0.0.0.0", "HF_TOKEN": "unused", "LLAMA_API_KEY": "unused",
        }):
            with patch.object(runtime.os, "execve") as launch:
                self.assertEqual(runtime.main(["serve", "--server", str(server)]), 0)
        executable, command, environment = launch.call_args.args
        self.assertEqual(executable, server)
        expected = {
            "--host": "127.0.0.1", "--port": "8080", "--cors-origins": "localhost",
            "--alias": "qwen4",
            "--ctx-size": "32768", "--parallel": "1", "--device": "none",
            "--hf-repo": f"{runtime.MODEL_REPO}:UD-IQ4_XS",
            "--load-mode": "mmap", "--lazy-mode": "on", "--spec-type": "none",
            "--reasoning-effort": "low",
        }
        for flag, value in expected.items():
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn("--no-mmproj", command)
        self.assertEqual(environment["LLAMA_CACHE"], str(self.root / ".local-llm/models"))
        self.assertNotIn("LLAMA_ARG_HOST", environment)
        self.assertNotIn("HF_TOKEN", environment)
        self.assertNotIn("LLAMA_API_KEY", environment)
        self.assertNotIn("--threads", command)
        self.assertNotIn("--threads-batch", command)

    def test_split_model_snapshot_path_and_vulkan_options(self):
        blob = self.root / "hash"
        blob.touch()
        model = self.root / "Qwen4-00001-of-00002.gguf"
        model.symlink_to(blob)
        command = runtime.server_arguments(
            "llama-server", backend="vulkan", context=65536, quant="UD-IQ3_XXS",
            port=8081, gpu_layers=16, model=model,
        )
        self.assertNotIn("--hf-repo", command)
        self.assertEqual(command[command.index("--model") + 1], str(model))
        self.assertEqual(command[command.index("--gpu-layers") + 1], "16")
        self.assertEqual(command[command.index("--ctx-size") + 1], "65536")

    def test_serve_can_disable_reasoning_and_enable_embedded_mtp(self):
        server = self.root / "llama-server"
        server.touch(mode=0o755)
        with patch.object(runtime.os, "execve") as launch:
            self.assertEqual(runtime.main([
                "serve", "--server", str(server), "--reasoning", "off", "--mtp-draft-tokens", "1",
            ]), 0)
        _, command, _ = launch.call_args.args
        for flag, value in (("--reasoning", "off"), ("--spec-type", "draft-mtp"), ("--spec-draft-n-max", "1")):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertNotIn("--reasoning-effort", command)

    def test_setup_vision_publishes_only_a_verified_projector(self):
        def verify(_url, destination, _sha, *, description):
            self.assertEqual(description, "Qwen4 vision projector")
            self.assertIsNone(runtime.cached_projector())
            destination.write_bytes(b"synthetic projector")
            raise RuntimeError("checksum failed")

        with patch.object(runtime, "download_verified", side_effect=verify):
            with self.assertRaisesRegex(RuntimeError, "checksum failed"):
                runtime.install_projector()
        self.assertIsNone(runtime.cached_projector())

    def test_serve_vision_loads_the_cached_projector_on_cpu(self):
        server = self.root / "llama-server"
        server.touch(mode=0o755)
        projector = self.root / "mmproj-F16.gguf"
        projector.touch()
        with patch.object(runtime, "cached_projector", return_value=projector), patch.object(runtime.os, "execve") as launch:
            self.assertEqual(runtime.main(["serve", "--server", str(server), "--vision"]), 0)
        _, command, _ = launch.call_args.args
        self.assertEqual(command[command.index("--mmproj") + 1], str(projector))
        self.assertIn("--no-mmproj-offload", command)
        self.assertNotIn("--no-mmproj", command)

    def test_serve_passes_through_cpu_thread_counts(self):
        server = self.root / "llama-server"
        server.touch(mode=0o755)
        with patch.object(runtime.os, "execve") as launch:
            self.assertEqual(runtime.main([
                "serve", "--server", str(server), "--threads", "4", "--threads-batch", "6",
            ]), 0)
        _, command, _ = launch.call_args.args
        self.assertEqual(command[command.index("--threads") + 1], "4")
        self.assertEqual(command[command.index("--threads-batch") + 1], "6")


if __name__ == "__main__":
    unittest.main()
