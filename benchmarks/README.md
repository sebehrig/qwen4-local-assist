# Qwen4 on Intel Arc 140V

This benchmark measures the Linux llama.cpp CPU and Vulkan paths for the same Qwen4 GGUF. It records uncached prompt throughput, generation throughput, time to first streamed token, total request time, and exact correctness for two synthetic tasks.

## Run on a Linux host

Run the commands below from the repository root. Vulkan profiles require host access to the render device. The matrix starts one llama.cpp server at a time on an automatically selected loopback port. Stop any interactive model server first to leave memory available. Run with AC power and a consistent power profile. The suite reads the power profile and CPU energy preference when Linux exposes them.

Both runtime packages can be installed with `python3 -m qwen_assist.runtime setup --backend cpu` and `python3 -m qwen_assist.runtime setup --backend vulkan`. The suite takes an existing model file and fingerprints each shard before launching the server. It uses no model download or hosted inference. The coding tasks require `bwrap` and `/usr/bin/python3` on a host that allows the same sandbox used by the coding smoke test.

Find the first shard of the locally cached 4-bit model.

```bash
model=$(find .local-llm/models -name '*UD-IQ4_XS-00001-of-00002.gguf' -print -quit)
```

Screen the current Vulkan settings and the 40-layer candidate. Compare MTP depths 0 and 1 on fixed generation and on a scored invoice extraction.

```bash
python3 -m benchmarks.suite --model "$model" --backend vulkan --context 32768 \
  --gpu-layers 10 40 --mtp 0 1 --workloads decode invoice
```

Run the CPU and current Vulkan profiles against the same 12K coding task at both context sizes. The defaults are 2 generation threads and 4 batch threads. Use `--threads` and `--threads-batch` to measure a separately identified CPU or Vulkan thread configuration.

```bash
python3 -m benchmarks.suite --model "$model" --backend cpu vulkan \
  --context 32768 65536 --gpu-layers 10 --mtp 0 --workloads coding-12k
```

Include the shortlisted Vulkan configuration in a separate run. For example, if 40 layers with MTP depth 1 wins the short run, measure it at both context sizes, with the longer task included at 64K.

```bash
python3 -m benchmarks.suite --model "$model" --backend vulkan \
  --context 32768 65536 --gpu-layers 40 --mtp 1 \
  --workloads coding-12k coding-52k
```

A 52K prefill took about 14 minutes in the exploratory run. Use `--repeats 1` for a shakedown before the three-trial run. Each row explicitly reports the number of completed trials. Optional settings include `--mtp 2` and `--kv-cache f16 q8_0`. The `q8_0` setting forces Flash Attention on alongside the cache change. The FP16 profile uses the runtime's automatic Flash Attention selection. A failed configuration is recorded and the remaining profiles continue.

## Compare Qwen3.6 and Qwen4

Run this with the Hugging Face `hf` command on your `PATH` and the cached 4-bit Qwen4 weights. Set `QWEN4_MODEL` to the first shard you want to measure, such as the `$model` found above. The script downloads the pinned Qwen3.6 `UD-IQ4_XS` GGUF (17.7 GB) and verifies its SHA-256. Add `--download-only` to stop there. Rerunning the command lets Hugging Face reuse partial downloads. [Pinned model file](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/blob/2dec1c88bbaf53491829e5e3721eb2563ee79f7e/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf)

```bash
QWEN4_MODEL="$model" bash benchmarks/compare-qwen.sh
```

The script runs the models sequentially with 32K context, 40 requested Vulkan layers, FP16 KV, and MTP off. Both receive the same decode, invoice, and 12K coding prompts three times. The report records strict JSON passes separately from matching invoice fields, so JSON inside a code fence can earn field credit. Coding passes require an applicable patch and all 20 tests. Use the actual prompt and output token counts and request duration alongside tokens per second, since tokenizer and output length can differ between models.

The script prints the directory under `.local-llm/benchmarks/` containing each model's report and the comparison README with charts. A coding fixture requires the same working `bwrap` setup as the smoke test. Matplotlib generates the charts after collection.

## Workloads

| Workload | Prompt size on UD-IQ4_XS | Output budget | Correctness |
| --- | ---: | ---: | --- |
| `decode` | 118 raw tokens | Exactly 128 tokens | Fixed-length throughput probe |
| `invoice` | About 290 tokens | Up to 192 tokens | Exact six-field JSON |
| `coding-12k` | About 12,087 tokens | Up to 2,048 tokens | Strict Git patch apply and 20 regression cases |
| `coding-52k` | About 52,545 tokens | Up to 2,048 tokens | Same regression with unrelated files spread across a larger prompt |

Prompt sizes are from the pinned tokenizer before chat framing. Actual timed token counts are in the report. Both coding prompts scatter the current policy, the legacy policy, the production code, and its caller among generated files. The 52K task runs at 65,536 context only. Each patch must apply as emitted to the original production file. Tests execute the resulting code in the read-only, network-isolated test sandbox.

## Read the results

The report directory is printed at launch. `summary.md` lists medians plus the observed decode range. `report.json` holds every trial, GPU and swap counters, MTP draft and acceptance counts where available, prompt hashes, model shard hashes, and the runtime build. An interrupted or failed profile retains completed trials. Raw server logs are kept beside them for diagnosis.

- Prefill and decode rates come from llama.cpp's server timings. First-token and total latency come from the client stream. For coding, the wall metric covers inference through the final stream event. Patch validation runs afterward.
- Each profile gets one untimed 16-token warm-up. Timed requests run sequentially at temperature zero with a fixed seed, reasoning off, and prompt reuse disabled. The runner rejects reuse, a truncated request detected by the endpoint, or a token count outside the workload's bounds.
- GPU layers are the requested layer count. The report records the loaded context and the actual offload count when printed by llama.cpp. Per-process DRM busy-cycle deltas identify hardware activity independently of a desktop monitor. An unavailable counter is recorded as null. The counters are cycle counts. [Linux DRM usage stats](https://docs.kernel.org/gpu/drm-usage-stats.html)
- Swap-in, swap-out, and major-fault counts are system-wide deltas. Compare them alongside wall time and parse startup failures before promoting a higher-offload profile. Report the fastest measured profile per workload with its quality and trial count.

The [CogniTech Arc 140V experiment](https://www.cognitech.systems/blog/artificial-intelligence/ai-pcs/entry/qwen3-635b-a3b-arc-140v-igpu) provides an external reference of 20.5 decode tok/s for Qwen3.6 INT4 with OpenVINO Model Server on Windows, using about 190-token invoice prompts. A direct runtime comparison requires both stacks to run the same fixtures, settings, and metrics on the same host. The pinned Qwen4 GGUF CPU/Vulkan suite supplies no NPU measurements. An NPU comparison needs a compatible runtime and model export.

## Generate the GitHub results section

The [results page](RESULTS.md) embeds the generated PNGs and token-per-second tables. Rebuild it from the included measurements. Report generation needs Matplotlib, while inference and data collection use the standard library.

```bash
python3 -m benchmarks.report \
  benchmarks/results/arc-140v-native-512-128.json \
  benchmarks/results/arc-140v-server-short.json
```

For a new run, pass its `report.json` in display order with any earlier reports you want to keep. The generator updates the benchmark section and its PNGs under `benchmarks/figures/`. It shows profiles with all requested trials, creates a separate plot for each workload, and keeps measurements from separate runs in separate sections. Bars show medians, with observed minima and maxima on repeated runs. The historical native sweep used `llama-batched-bench` instead of HTTP, with 512 prompt tokens, 128 generated tokens, one slot, mmap, lazy loading, and the per-layer token embedding tensor on CPU. The native sweep is stored as a single-trial dataset.

Before sharing, review the selected host metadata and place the measured JSON files you want to include under `benchmarks/results/`. The results page then links to the data. Keep model files, raw server logs, local cache, and worktrees out of the public repository.
