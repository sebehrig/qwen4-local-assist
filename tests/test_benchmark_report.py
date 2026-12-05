import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.report import END, START, collect, publish_results, workload_table


def make_report():
    settings = {"backend": "vulkan", "context": 32768, "gpu_layers": 10, "mtp": 0,
                "kv_cache": "f16", "threads": 2, "threads_batch": 4}
    samples = [
        {"timings": {"prompt_n": 313, "predicted_n": 97,
                     "prompt_per_second": prefill, "predicted_per_second": decode},
         "quality": {"passed": passed}}
        for prefill, decode, passed in [(50, 6, True), (90, 4, False), (60, 5, True)]
    ]
    return {
        "schema": 1, "requested_trials": 3,
        "workloads": {"invoice": {}},
        "host": {"cpu": "Fixture CPU", "os": "Fixture OS"},
        "runtime": {"vulkan": {"build": 12973, "commit": "59b716523"}},
        "model_files": [{"file": "fixture.gguf"}],
        "profiles": [
            {"id": 1, "status": "complete", "settings": settings, "samples": {"invoice": samples}},
            {"id": 2, "status": "failed", "settings": settings, "samples": {"invoice": samples[:1]}},
        ],
    }


class BenchmarkReportTests(unittest.TestCase):
    def test_completed_trials_supply_medians_ranges_and_quality(self):
        workloads, omitted = collect(make_report())
        self.assertEqual(omitted, 1)
        self.assertEqual(len(workloads["invoice"]), 1)
        table = workload_table(workloads["invoice"])
        self.assertIn("60.00 (50.00–90.00)", table)
        self.assertIn("5.00 (4.00–6.00)", table)
        self.assertIn("| 2/3 |", table)

    def test_invoice_field_matches_are_separate_from_strict_passes(self):
        report = make_report()
        samples = report["profiles"][0]["samples"]["invoice"]
        for sample in samples:
            sample["quality"].update(field_matches=6, cases_total=6)
        workloads, _ = collect(report)
        table = workload_table(workloads["invoice"])
        self.assertIn("Fields or tests passed", table)
        self.assertIn("| 2/3 | 18/18 |", table)

    def test_updates_only_results_section_and_links_a_chart(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            readme = root / "README.md"
            report = root / "report.json"
            original = f"# Project\n\n{START}\nOld results\n{END}\n\n## More\n"
            readme.write_text(original)
            report.write_text(json.dumps(make_report()))
            with patch("benchmarks.report.plot_throughput", side_effect=lambda _, __, path: path.touch()):
                publish_results([report], readme)
                first = readme.read_text()
                publish_results([report], readme)
            self.assertEqual(readme.read_text(), first)
            self.assertTrue(first.startswith(f"# Project\n\n{START}"))
            self.assertTrue(first.endswith(f"{END}\n\n## More\n"))
            self.assertIn("1 incomplete or failed profile was omitted.", first)
            chart = Path("benchmarks/figures/qwen4-run-1-invoice.png")
            self.assertIn(f"]({chart.as_posix()})", first)
            self.assertTrue((root / chart).is_file())

    def test_incomplete_report_keeps_existing_readme(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            readme = root / "README.md"
            report = root / "report.json"
            original = f"{START}\nResults\n{END}\n"
            readme.write_text(original)
            data = make_report()
            data["profiles"][0]["status"] = "running"
            report.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "no completed profiles"):
                publish_results([report], readme)
            self.assertEqual(readme.read_text(), original)

    def test_project_results_page_links_to_sibling_figures_and_data(self):
        with TemporaryDirectory() as directory:
            benchmarks = Path(directory) / "benchmarks"
            readme = benchmarks / "RESULTS.md"
            report = benchmarks / "results" / "trial.json"
            report.parent.mkdir(parents=True)
            report.write_text(json.dumps(make_report()))
            readme.write_text(f"# Qwen4 measurements\n\n{START}\n{END}\n")
            with patch("benchmarks.report.BENCHMARKS", benchmarks), patch(
                "benchmarks.report.RESULTS_PAGE", readme,
            ), patch("benchmarks.report.plot_throughput", side_effect=lambda _, __, path: path.touch()):
                publish_results([report], readme)
            generated = readme.read_text()
            self.assertIn("[benchmark protocol](README.md)", generated)
            self.assertIn("[Measurement data](results/trial.json)", generated)
            chart = "figures/qwen4-run-1-invoice.png"
            self.assertIn(f"]({chart})", generated)
            self.assertTrue((benchmarks / chart).is_file())


if __name__ == "__main__":
    unittest.main()
