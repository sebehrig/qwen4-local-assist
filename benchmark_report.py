#!/usr/bin/env python3
"""Write measured throughput tables and GitHub-ready PNG charts to a report page."""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
from tempfile import TemporaryDirectory


START = "<!-- benchmark-results:start -->"
END = "<!-- benchmark-results:end -->"
ROOT = Path(__file__).resolve().parent
BENCHMARKS = ROOT / "benchmarks"
RESULTS_PAGE = BENCHMARKS / "RESULTS.md"
WORKLOAD_TITLES = {
    "native-512-128": "Native 512/128",
    "decode": "Fixed-length decode",
    "invoice": "Invoice extraction",
    "coding-12k": "12K coding task",
    "coding-52k": "52K coding task",
}


@dataclass(frozen=True)
class Result:
    settings: dict
    trials: int
    prompt_tokens: float
    output_tokens: float
    prefill: tuple[float, ...]
    decode: tuple[float, ...]
    quality: str
    checks: str

    @property
    def profile(self):
        backend = self.settings["backend"]
        layers = self.settings["gpu_layers"]
        return "CPU" if backend == "cpu" else f"Vulkan {layers}L"

    @property
    def context(self):
        return f"{self.settings['context'] // 1024}K"

    @property
    def threads(self):
        return f"{self.settings['threads']}/{self.settings['threads_batch']}"

    @property
    def chart_label(self):
        return (f"{self.context}  ·  {self.profile}  ·  T {self.threads}  ·  "
                f"MTP {self.settings['mtp']}  ·  {self.settings['kv_cache']}")


def collect(report):
    """Select profiles that completed every requested repeat."""
    repeats = report["requested_trials"]
    if report["schema"] != 1 or type(repeats) is not int or repeats < 1:
        raise ValueError("Expected a schema-1 benchmark report with a positive trial count")
    workloads = {name: [] for name in report["workloads"]}
    omitted = 0
    for entry in report["profiles"]:
        if entry["status"] != "complete":
            omitted += 1
            continue
        for name, samples in entry["samples"].items():
            if len(samples) != repeats:
                raise ValueError(f"Completed profile {entry['id']} has the wrong number of {name} trials")
            timings = [sample["timings"] for sample in samples]
            prefill = tuple(timing["prompt_per_second"] for timing in timings)
            decode = tuple(timing["predicted_per_second"] for timing in timings)
            if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                   for value in prefill + decode):
                raise ValueError(f"Non-positive or invalid throughput for {name}")
            scores = [sample["quality"]["passed"] for sample in samples if "quality" in sample]
            checks = []
            for sample in samples:
                quality = sample.get("quality", {})
                if "field_matches" in quality:
                    checks.append((quality["field_matches"], quality["cases_total"]))
                elif "patch_applies" in quality:
                    checks.append((quality["cases_passed"], quality["cases_total"]))
            workloads[name].append(Result(
                entry["settings"], repeats, median(timing["prompt_n"] for timing in timings),
                median(timing["predicted_n"] for timing in timings), prefill, decode,
                f"{sum(scores)}/{len(scores)}" if scores else "—",
                f"{sum(score for score, _ in checks)}/{sum(total for _, total in checks)}" if checks else "—",
            ))
    return {name: results for name, results in workloads.items() if results}, omitted


def plot_throughput(title, results, destination):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    count = len(results)
    figure = Figure(figsize=(10.5, max(2.7, 1.65 + 0.35 * count)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    colors = ["#385f9b" if result.settings["backend"] == "cpu" else "#0a7665" for result in results]
    labels = [result.chart_label for result in results]
    for axis, field, name in zip(axes, ("prefill", "decode"), ("Prompt prefill", "Output decode")):
        values = [getattr(result, field) for result in results]
        rates = [median(series) for series in values]
        highs = [max(series) for series in values]
        bars = axis.barh(range(count), rates, height=0.57, color=colors)
        if any(len(series) > 1 for series in values):
            axis.errorbar(rates, range(count), xerr=[
                [rate - min(series) for rate, series in zip(rates, values)],
                [high - rate for rate, high in zip(rates, highs)],
            ], fmt="none", ecolor="#243144", elinewidth=1.1, capsize=3)
        span = max(highs)
        for bar, high, rate in zip(bars, highs, rates):
            axis.text(high + span * 0.035, bar.get_y() + bar.get_height() / 2,
                      f"{rate:.2f}", va="center", color="#182334", fontsize=9)
        axis.set(xlim=(0, 1.25 * span), xlabel="Tokens per second", title=name)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dbe1e9", linewidth=0.7)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#aab5c2")
        axis.tick_params(axis="both", length=0, labelcolor="#27354a")
    axes[0].set_yticks(range(count), labels, fontsize=9)
    axes[0].set_ylim(count - 0.5, -0.5)
    figure.suptitle(title, fontweight="bold", color="#182334")
    figure.savefig(destination, dpi=140, facecolor="white")


def markdown(value):
    return str(value).replace("\n", " ").replace("|", r"\|").replace("<", "&lt;").replace(">", "&gt;")


def workload_table(results):
    show_checks = any(row.checks != "—" for row in results)
    rows = [
        "| Profile | Context | Threads¹ | MTP | KV | Trials | Input tokens | Output tokens | Prefill tok/s | Decode tok/s | Quality passes |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if show_checks:
        rows[0] += " Fields or tests passed |"
        rows[1] += " ---: |"
    for row in results:
        rates = [f"{median(series):.2f}" if len(series) == 1
                 else f"{median(series):.2f} ({min(series):.2f}–{max(series):.2f})"
                 for series in (row.prefill, row.decode)]
        cells = [row.profile, row.context, row.threads, row.settings["mtp"], row.settings["kv_cache"],
                 row.trials, f"{row.prompt_tokens:g}", f"{row.output_tokens:g}", *rates, row.quality]
        if show_checks:
            cells.append(row.checks)
        rows.append("| " + " | ".join(markdown(cell) for cell in cells) + " |")
    return "\n".join(rows)


def publish_results(paths, readme):
    original = readme.read_text(encoding="utf-8")
    if original.count(START) != 1 or original.count(END) != 1 or original.index(START) > original.index(END):
        raise ValueError("README needs exactly one ordered pair of benchmark results markers")
    sources = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        workloads, omitted = collect(report)
        if not workloads:
            raise ValueError(f"{path.name} has no completed profiles")
        sources.append((path, report, workloads, omitted))

    protocol = os.path.relpath(BENCHMARKS / "README.md", readme.parent)
    assets = BENCHMARKS if readme.resolve() == RESULTS_PAGE else readme.parent / "benchmarks"
    figures = assets / "figures"
    figure_links = Path(os.path.relpath(figures, readme.parent))
    blocks = [
        "## Benchmark results",
        "Rates are medians. Error bars and parenthetical ranges give the observed minimum and maximum. "
        f"Prefill and decode use separate axes. See the [benchmark protocol]({protocol}) for reproduction.",
        "¹ Threads are generation / prompt-processing threads. MTP is the speculative draft depth. "
        "Vulkan profiles show the requested GPU layer count.",
    ]
    figures.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="render-", dir=figures) as temporary:
        staging = Path(temporary)
        chart_names = []
        for number, (path, report, workloads, omitted) in enumerate(sources, 1):
            exploratory = report.get("measurement") == "llama-batched-bench"
            title = "Exploratory native sweep" if exploratory else "Repeated server benchmark"
            cpu = markdown(report["host"]["cpu"])
            builds = ", ".join(sorted({
                f"b{info['build']} ({info['commit']})" for info in report["runtime"].values()
            }))
            shard = Path(report["model_files"][0]["file"]).name
            device = next((info.get("vulkan_device") for info in report["runtime"].values()
                           if info.get("vulkan_device")), None)
            gpu = f" · {markdown(device)}" if device else ""
            blocks.extend((
                f"### {title}" + (f" · Run {number}" if len(sources) > 1 else ""),
                f"{cpu}{gpu} · {markdown(report['host']['os'])} · llama.cpp {markdown(builds)}. "
                f"Model shard `{markdown(shard)}`.",
            ))
            if exploratory:
                blocks.append(
                    "One trial per profile with a 512-token input and 128 generated tokens. "
                    "The 32K and 64K numbers describe allocated context. "
                    "These measurements use a separate harness from the repeated server benchmark."
                )
            unstarted = report.get("planned_profiles", len(report["profiles"])) - len(report["profiles"])
            if report.get("snapshot") or omitted or unstarted > 0:
                blocks.append("This snapshot shows completed profiles only.")
            if omitted:
                blocks.append(f"{omitted} incomplete or failed "
                              f"profile{'s were' if omitted != 1 else ' was'} omitted.")
            if unstarted > 0:
                blocks.append(f"{unstarted} planned profile{'s have' if unstarted != 1 else ' has'} yet to start.")
            if path.resolve().parent == (assets / "results").resolve():
                data_link = os.path.relpath(path, readme.parent)
                blocks.append(f"[Measurement data]({data_link})")
            for workload, results in workloads.items():
                if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", workload):
                    raise ValueError(f"Unexpected workload identifier {workload!r}")
                title = WORKLOAD_TITLES.get(workload, workload)
                filename = f"qwen4-run-{number}-{workload}.png"
                plot_throughput(f"{title} · {results[0].trials} "
                                f"trial{'s' if results[0].trials != 1 else ''} per profile",
                                results, staging / filename)
                chart_names.append(filename)
                blocks.extend((f"#### {title}",
                               f"![{title} prefill and decode throughput by profile]({(figure_links / filename).as_posix()})",
                               workload_table(results)))
        before, _, suffix = original.partition(START)
        _, _, after = suffix.partition(END)
        updated = staging / "README.md"
        updated.write_text(before + START + "\n\n" + "\n\n".join(blocks) + "\n\n" + END + after,
                           encoding="utf-8")
        if readme.read_text(encoding="utf-8") != original:
            raise RuntimeError("README changed during render. Run the command again.")
        for filename in chart_names:
            (staging / filename).replace(figures / filename)
        updated.replace(readme)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="Benchmark report.json files in display order")
    parser.add_argument("--readme", type=Path, default=RESULTS_PAGE, help="Markdown page with benchmark results markers")
    args = parser.parse_args(argv)
    try:
        publish_results(args.reports, args.readme)
    except ImportError:
        print("benchmark-report: matplotlib is required to generate charts", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as error:
        print(f"benchmark-report: {error}", file=sys.stderr)
        return 1
    print(f"Updated {args.readme} and its benchmark charts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
