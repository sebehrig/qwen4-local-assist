from contextlib import contextmanager, redirect_stdout
import difflib
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.probe import measure
from benchmarks.suite import identify_model, main, startup_details, trial
from benchmarks.host import gpu_counters, resource_delta
from benchmarks.scoring import RETRY_CHECKS, score_invoice, score_retry
from benchmarks.workloads import INVOICE_EXPECTED, RETRY_FILE, RETRY_SOURCE, WORKLOADS, coding_prompt


TIMINGS = {"cache_n": 0, "prompt_n": 118, "prompt_ms": 1000, "prompt_per_second": 118,
           "predicted_n": 128, "predicted_ms": 16000, "predicted_per_second": 8}


class BenchmarkSuiteTests(unittest.TestCase):
    def test_chat_stream_excludes_reasoning_and_uses_final_timings(self):
        chunks = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"reasoning_content": "Internal"}}]},
            {"choices": [{"delta": {"content": "Answer"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "timings": TIMINGS},
        ]
        wire = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        with patch("benchmarks.probe.build_opener") as opener:
            request = opener.return_value.open
            request.return_value = BytesIO(wire.encode())
            result, answer, finish = measure("fixture", 8080, 128, 120, chat=True)
        sent = request.call_args.args[0]
        self.assertTrue(sent.full_url.endswith("/v1/chat/completions"))
        self.assertEqual(json.loads(sent.data)["max_tokens"], 128)
        self.assertEqual(answer, "Answer")
        self.assertEqual(finish, "stop")
        self.assertEqual(result["timings"], TIMINGS)

    def test_coding_prompts_are_repeatable_and_keep_the_same_regression(self):
        short = coding_prompt(23)
        long = coding_prompt(106)
        self.assertEqual(long, coding_prompt(106))
        self.assertGreater(len(long), len(short) * 4)
        for prompt in (short, long):
            self.assertEqual(prompt.count(RETRY_FILE), 1)
            self.assertIn("revision 4", prompt)
            self.assertIn("legacy/bulk-import-policy.md", prompt)
            self.assertIn("from relayworks.delivery.retry import retry_delay", prompt)
        self.assertEqual(WORKLOADS["coding-52k"].min_context, 65536)

    def test_invoice_requires_exact_keys_and_fields(self):
        correct = json.dumps(INVOICE_EXPECTED)
        self.assertTrue(score_invoice(correct)["passed"])
        fenced = score_invoice("```json\n" + correct + "\n```")
        self.assertFalse(fenced["passed"])
        self.assertEqual(fenced["field_matches"], 6)
        self.assertEqual(fenced["format"], "fenced-json")
        self.assertFalse(score_invoice(correct[:-1] + ', "currency": "NOK"}')["passed"])
        wrong = json.dumps(dict(INVOICE_EXPECTED, total=11000))
        self.assertEqual(score_invoice(wrong)["cases_passed"], 5)

    def test_model_patch_must_apply_without_recount_and_touch_only_retry(self):
        changed = RETRY_SOURCE.replace("BASE_DELAY = 2", "BASE_DELAY = 3")
        valid = "".join(difflib.unified_diff(
            RETRY_SOURCE.splitlines(keepends=True), changed.splitlines(keepends=True),
            f"a/{RETRY_FILE}", f"b/{RETRY_FILE}",
        ))
        results = [True] * (len(RETRY_CHECKS) - 1) + [False]
        with patch("benchmarks.scoring.Workspace") as workspace:
            workspace.return_value.run_tests.return_value = {"ok": True, "stdout": json.dumps(results)}
            grade = score_retry("```diff\n" + valid + "```")
            self.assertTrue(grade["patch_applies"])
            self.assertEqual(grade["cases_passed"], len(RETRY_CHECKS) - 1)
            self.assertFalse(grade["passed"])
            for invalid in (valid.replace("@@ -3,7 +3,7 @@", "@@ -3,7 +3,99 @@"),
                            valid.replace(RETRY_FILE, "check.py")):
                self.assertNotEqual(invalid, valid)
                self.assertFalse(score_retry(invalid)["patch_applies"])
            workspace.return_value.run_tests.assert_called_once()

    def test_model_identity_checks_all_shards(self):
        with TemporaryDirectory() as directory:
            first = Path(directory) / "m-00001-of-00002.gguf"
            second = Path(directory) / "m-00002-of-00002.gguf"
            first.write_bytes(b"GGUFfirst")
            with self.assertRaisesRegex(ValueError, "Missing model shard"):
                identify_model(first)
            second.write_bytes(b"GGUFsecond")
            with redirect_stdout(StringIO()):
                model, files = identify_model(first)
            self.assertEqual(model, first)
            self.assertEqual([entry["file"] for entry in files], [first.name, second.name])
            self.assertNotEqual(files[0]["sha256"], files[1]["sha256"])

    def test_gpu_count_deduplicates_shared_descriptors(self):
        client = "drm-pdev:\t0000:00:02.0\ndrm-client-id:\t12\ndrm-cycles-ccs:\t700"
        with patch("benchmarks.host.read", return_value=client), patch.object(
            Path, "iterdir", return_value=iter([Path("1"), Path("2")])
        ):
            after = gpu_counters(42)
        before = {("0000:00:02.0", "12"): {"ccs": 150}}
        with patch("benchmarks.host.read", return_value=""):
            delta = resource_delta(({}, before), ({}, after), 42)
        self.assertEqual(delta["gpu_busy_cycles"], {"ccs": 550})

    def test_trial_rejects_cache_reuse(self):
        metrics = {"timings": dict(TIMINGS, cache_n=1)}
        with patch("benchmarks.suite.measure", return_value=(metrics, "", None)), patch(
            "benchmarks.suite.resources", return_value=({}, {})
        ), patch("benchmarks.suite.speculation", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "reused prompt"):
                trial(WORKLOADS["decode"], 32768, 8080, 1, None, 60)

    def test_failed_profile_retains_samples_and_next_profile_runs(self):
        @contextmanager
        def server(*_):
            yield 8080, 42, None

        sample = {"timings": TIMINGS, "first_token_seconds": 1.1, "total_seconds": 17}
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()), patch.multiple(
            "benchmarks.suite",
            project_directory=lambda *_: Path(directory),
            local_port=lambda: 8080,
            probe_runtime=lambda *_: (Path("llama-server"), {}),
            identify_model=lambda path: (path, []),
            running_server=server,
            measure=lambda *_: ({}, "", None),
            startup_details=lambda *_: {},
            host_info=lambda: {},
        ), patch("benchmarks.suite.trial", side_effect=[sample, TimeoutError("fixture"), sample, sample]), patch(
            "benchmarks.suite.server_environment", return_value={}
        ), patch("sys.stderr", new_callable=StringIO):
            status = main(["--model", "mock.gguf", "--workloads", "decode", "--repeats", "2",
                           "--context", "32768", "65536"])
            result = next(Path(directory).glob("run-*/report.json"))
            profiles = json.loads(result.read_text())["profiles"]
            self.assertEqual(status, 1)
            self.assertEqual([profile["status"] for profile in profiles], ["failed", "complete"])
            self.assertEqual(len(profiles[0]["samples"]["decode"]), 1)
            self.assertEqual(len(profiles[1]["samples"]["decode"]), 2)
            self.assertIn("1/2", result.with_name("summary.md").read_text())

    def test_startup_checks_allocated_slot(self):
        with TemporaryDirectory() as directory:
            log = Path(directory) / "server.log"
            log.write_text("offloaded 10/41 layers to GPU\nn_ctx_slot = 32768\n")
            self.assertEqual(startup_details(log, 32768)["offloaded_layers"], 10)
            with self.assertRaisesRegex(RuntimeError, "requested context"):
                startup_details(log, 65536)


if __name__ == "__main__":
    unittest.main()
