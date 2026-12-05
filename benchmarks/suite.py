#!/usr/bin/env python3
"""Run repeatable Qwen4 CPU and Vulkan benchmarks on a local Linux host."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from itertools import product
import json
import math
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

from .probe import measure
from benchmarks.host import host_info, resource_delta, resources
from benchmarks.scoring import sandbox_preflight, score_invoice, score_retry
from benchmarks.workloads import WORKLOADS
from qwen_assist.agent import NoRedirect, terminal_text
from qwen_assist.runtime import (
    QUANTS, RUNTIME_VERSION, find_server, project_directory, runtime_directory,
    server_arguments, server_environment,
)


def identify_model(path):
    path = path.expanduser().absolute()
    match = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", path.name)
    if path.suffix != ".gguf" or (match and int(match[2]) != 1):
        raise ValueError("Select a GGUF file or the first shard of a split model")
    shards = [path]
    if match:
        shards = [path.with_name(f"{match[1]}-{index:05d}-of-{match[3]}.gguf")
                  for index in range(1, int(match[3]) + 1)]
        if not shards:
            raise ValueError("The GGUF shard count must be positive")
    for shard in shards:
        if not shard.is_file():
            raise ValueError(f"Missing model shard {shard.name}")

    files = []
    for shard in shards:
        print(f"Fingerprinting {shard.name}", flush=True)
        with shard.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                raise ValueError(f"{shard.name} does not have a GGUF header")
            stream.seek(0)
            files.append({"file": shard.name, "bytes": shard.stat().st_size,
                          "sha256": file_digest(stream, "sha256").hexdigest()})
    return path, files


def probe_runtime(backend, environment):
    server = find_server(runtime_directory(backend))
    version = subprocess.run([server, "--version"], env=environment, timeout=30, check=True,
                             capture_output=True, text=True)
    build = re.search(r"build (\d+), commit ([a-f0-9]+)", version.stdout + version.stderr)
    if not build or f"b{build[1]}" != RUNTIME_VERSION:
        raise RuntimeError(f"Expected llama.cpp {RUNTIME_VERSION} for {backend}")
    details = {"build": int(build[1]), "commit": build[2], "vulkan_device": None}
    if backend == "vulkan":
        devices = subprocess.run([server, "--list-devices"], env=environment, timeout=30,
                                 check=True, capture_output=True, text=True)
        device = re.search(r"^\s*Vulkan0: (.+?) \(\d+ MiB,", devices.stdout + devices.stderr, re.MULTILINE)
        if not device or any(word in device[1].lower() for word in ("llvmpipe", "lavapipe", "swiftshader")):
            raise RuntimeError("The Vulkan runtime did not find a hardware Vulkan0 device")
        details["vulkan_device"] = device[1]
    return server, details


def local_port():
    try:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]
    except PermissionError as error:
        raise RuntimeError("Loopback sockets are unavailable in this session. Run on the benchmark host.") from error


def get_local(opener, port, endpoint, timeout):
    with opener.open(f"http://127.0.0.1:{port}/{endpoint}", timeout=timeout) as response:
        return response.read(64 * 1024)


def startup_details(log_path, expected_context):
    with log_path.open(encoding="utf-8", errors="replace") as log:
        contents = log.read(512 * 1024)
    slot = re.search(r"n_ctx_slot = (\d+)", contents)
    if not slot or int(slot[1]) != expected_context:
        raise RuntimeError("The server did not confirm the requested context")
    layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", contents)
    return {
        "context_per_slot": int(slot[1]),
        "offloaded_layers": int(layers[1]) if layers else None,
        "model_layers": int(layers[2]) if layers else None,
    }


@contextmanager
def running_server(server, model, profile, environment, log_path):
    port = local_port()
    command = server_arguments(
        server, model=model, quant=QUANTS[0], port=port, backend=profile["backend"],
        context=profile["context"], gpu_layers=profile["gpu_layers"],
        reasoning="off", mtp_draft_tokens=profile["mtp"], threads=profile["threads"],
        threads_batch=profile["threads_batch"],
    )
    command.extend(("--offline", "--metrics", "--no-context-shift", "--log-verbosity", "4"))
    if profile["backend"] == "vulkan":
        command.extend(("--device", "Vulkan0"))
    if profile["kv_cache"] == "q8_0":
        command.extend(("--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"))
    with log_path.open("wb") as log, subprocess.Popen(
        command, env=environment, stdout=log, stderr=subprocess.STDOUT
    ) as process:
        opener = build_opener(ProxyHandler({}), NoRedirect())
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"llama-server exited with status {process.returncode}")
                try:
                    if json.loads(get_local(opener, port, "health", 1)).get("status") == "ok":
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("llama-server did not become ready in 300 seconds")
            yield port, process.pid, opener
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def speculation(opener, port):
    metrics = get_local(opener, port, "metrics", 5).decode()
    return {match[1]: int(float(match[2])) for match in re.finditer(
        r"^llamacpp:spec_decode_num_(draft_tokens|accepted_tokens)_total ([0-9.e+]+)$",
        metrics, re.MULTILINE,
    )}


def show_progress(progress, elapsed):
    message = (f"Prefill {progress['processed']}/{progress['total']} tokens" if progress
               else "Request in progress")
    print(f"    {message}  {elapsed:.0f}s elapsed", flush=True)


def trial(workload, context, port, pid, opener, timeout):
    before = resources(pid)
    draft_before = speculation(opener, port)
    result, output, finish = measure(workload.prompt, port, workload.tokens, timeout,
                                     chat=workload.score is not None, progress=show_progress)
    result["resources"] = resource_delta(before, resources(pid), pid)
    draft_after = speculation(opener, port)
    result["speculation"] = {
        key: draft_after[key] - draft_before[key] for key in sorted(draft_before.keys() & draft_after.keys())
    }
    timing_keys = ("cache_n", "prompt_n", "prompt_ms", "prompt_per_second", "predicted_n",
                   "predicted_ms", "predicted_per_second")
    timings = result["timings"]
    if any(type(timings.get(key)) not in (int, float) or not math.isfinite(timings[key])
           or timings[key] < 0 for key in timing_keys):
        raise RuntimeError("Expected complete numeric llama.cpp timings")
    if timings["cache_n"] != 0:
        raise RuntimeError("The request reused prompt tokens")
    if not workload.min_prompt_tokens <= timings["prompt_n"] <= context - workload.tokens:
        raise RuntimeError("Prompt length falls outside the workload's required context range")
    if not 0 < timings["predicted_n"] <= workload.tokens:
        raise RuntimeError("Unexpected generation token count")
    if workload.score is None and timings["predicted_n"] != workload.tokens:
        raise RuntimeError("The fixed-length decode run ended early")
    result["timings"] = {key: timings[key] for key in timing_keys}
    result["finish_reason"] = finish
    if workload.score == "invoice":
        result["quality"] = score_invoice(output)
    if workload.score == "retry":
        result["quality"] = score_retry(output)
    if finish == "length" and "quality" in result:
        result["quality"]["passed"] = False
    return result


def summary(report):
    model = Path(report["model_files"][0]["file"]).stem if report["model_files"] else "Qwen"
    rows = [f"# {model} benchmark results", "", "Medians across completed timed trials. Decode also shows the observed range.", "",
            "| Backend | Context | GPU layers | MTP | KV | Workload | Trials | Input tokens | Output tokens | Prefill tok/s | Decode tok/s | First token (s) | Wall (s) | Quality passes |",
            "| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for entry in report["profiles"]:
        settings = entry["settings"]
        for name, samples in entry["samples"].items():
            if not samples:
                continue
            timing_values = [sample["timings"] for sample in samples]
            timing = {key: median(value[key] for value in timing_values) for key in timing_values[0]}
            first = median(sample["first_token_seconds"] for sample in samples)
            total = median(sample["total_seconds"] for sample in samples)
            decode = [sample["timings"]["predicted_per_second"] for sample in samples]
            scored = [sample["quality"]["passed"] for sample in samples if "quality" in sample]
            quality = f"{sum(scored)}/{len(scored)}" if scored else "—"
            count = f"{len(samples)}/{report['requested_trials']}"
            layers = settings["gpu_layers"] or 0
            rows.append(
                f"| {settings['backend']} | {settings['context']} | {layers} | {settings['mtp']} | "
                f"{settings['kv_cache']} | {name} | {count} | {timing['prompt_n']:g} | {timing['predicted_n']:g} | "
                f"{timing['prompt_per_second']:.2f} | {median(decode):.2f} ({min(decode):.2f}–{max(decode):.2f}) | "
                f"{first:.2f} | {total:.2f} | {quality} |"
            )
        if entry["status"] in {"failed", "interrupted"}:
            rows.extend(("", f"Profile {entry['id']} {entry['status']} during {entry['phase']}."))
    return "\n".join(rows) + "\n"


def save_report(directory, report):
    staging = directory / "report.tmp"
    staging.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(directory / "report.json")


def run(args, configurations):
    local_port()
    if any(WORKLOADS[name].score == "retry" for name in args.workloads):
        sandbox_preflight()
    environment = server_environment()
    runtimes = {backend: probe_runtime(backend, environment) for backend in args.backend}
    model, files = identify_model(args.model)
    if args.output_dir is None:
        parent = project_directory(".local-llm", "benchmarks")
        directory = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    else:
        directory = args.output_dir.expanduser().absolute()
        directory.mkdir(mode=0o700)
    print(f"Reports and private logs at {directory}", flush=True)
    report = {
        "schema": 1, "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": host_info(), "model_files": files, "requested_trials": args.repeats,
        "planned_profiles": len(configurations),
        "runtime": {backend: details for backend, (_, details) in runtimes.items()},
        "workloads": {
            name: {"prompt_sha256": sha256(WORKLOADS[name].prompt.encode()).hexdigest(),
                   "generation_budget": WORKLOADS[name].tokens}
            for name in args.workloads
        },
        "condition": {"temperature": 0, "seed": 418, "reasoning": "off", "prompt_cache": False,
                      "warmup_tokens": 16, "threads": args.threads, "threads_batch": args.threads_batch},
        "profiles": [],
    }
    try:
        for index, (backend, context, layers, mtp, cache) in enumerate(configurations, 1):
            settings = {"backend": backend, "context": context, "gpu_layers": layers, "mtp": mtp,
                        "kv_cache": cache, "threads": args.threads, "threads_batch": args.threads_batch}
            samples = {name: [] for name in args.workloads if WORKLOADS[name].min_context <= context}
            entry = {"id": index, "settings": settings, "status": "running", "phase": "startup", "samples": samples}
            report["profiles"].append(entry)
            log = directory / f"profile-{index}.server.log"
            print(f"Profile {index}/{len(configurations)}  {backend}  context {context}  "
                  f"GPU layers {layers or 0}  MTP {mtp}  KV {cache}", flush=True)
            try:
                with running_server(runtimes[backend][0], model, settings, environment, log) as (port, pid, opener):
                    entry["loaded"] = startup_details(log, context)
                    entry["phase"] = "warmup"
                    measure(WORKLOADS["decode"].prompt, port, 16, args.timeout)
                    for attempt in range(1, args.repeats + 1):
                        for name in samples:
                            entry["phase"] = name
                            print(f"  {name}  trial {attempt}/{args.repeats}", flush=True)
                            sample = trial(WORKLOADS[name], context, port, pid, opener, args.timeout)
                            samples[name].append(sample)
                            timing = sample["timings"]
                            print(f"    {timing['prompt_per_second']:.2f} prefill tok/s, "
                                  f"{timing['predicted_per_second']:.2f} decode tok/s, "
                                  f"{sample['total_seconds']:.2f}s wall", flush=True)
                            save_report(directory, report)
                entry.update(status="complete", phase="complete")
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                entry["status"] = "failed"
                print(terminal_text(f"Profile {index} failed. {error}. See {log}"), file=sys.stderr, flush=True)
            except KeyboardInterrupt:
                entry["status"] = "interrupted"
                raise
            finally:
                save_report(directory, report)
    finally:
        (directory / "summary.md").write_text(summary(report), encoding="utf-8")
    print(f"Summary at {directory / 'summary.md'}")
    return int(any(entry["status"] != "complete" for entry in report["profiles"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local GGUF or first shard")
    parser.add_argument("--backend", nargs="+", choices=("cpu", "vulkan"), default=["cpu"])
    parser.add_argument("--context", type=int, nargs="+", choices=(32768, 65536), default=[32768])
    parser.add_argument("--gpu-layers", type=int, nargs="+", default=[10], help="Used for Vulkan profiles")
    parser.add_argument("--mtp", type=int, nargs="+", choices=(0, 1, 2), default=[0])
    parser.add_argument("--kv-cache", nargs="+", choices=("f16", "q8_0"), default=["f16"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--threads-batch", type=int, default=4)
    parser.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=["decode", "invoice"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", type=Path, help="Create this directory for the report and server logs")
    parser.add_argument("--timeout", type=int, default=3600, help="Request time limit in seconds")
    args = parser.parse_args(argv)
    if any(value < 1 for value in (args.threads, args.threads_batch, args.repeats, args.timeout, *args.gpu_layers)):
        parser.error("Threads, repeats, timeout and GPU layer counts must be positive")
    args.workloads = list(dict.fromkeys(args.workloads))
    args.backend = list(dict.fromkeys(args.backend))
    configurations = [
        (backend, context, layers, mtp, cache)
        for backend in args.backend
        for context, layers, mtp, cache in product(
            dict.fromkeys(args.context),
            dict.fromkeys(args.gpu_layers) if backend == "vulkan" else (None,),
            dict.fromkeys(args.mtp), dict.fromkeys(args.kv_cache),
        )
        if any(WORKLOADS[name].min_context <= context for name in args.workloads)
    ]
    if any(WORKLOADS[name].min_context > max(args.context) for name in args.workloads):
        parser.error("coding-52k requires --context 65536")
    try:
        return run(args, configurations)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(terminal_text(f"qwen-benchmark-suite: {error}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
