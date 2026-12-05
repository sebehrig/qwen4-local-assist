#!/usr/bin/env bash
# Download the pinned Qwen3.6 artifact and run the same synthetic tests on Qwen3.6 and Qwen4.
set -euo pipefail

if (( $# > 1 )) || { (( $# == 1 )) && [[ $1 != --download-only ]]; }; then
    printf 'Usage: bash benchmarks/compare-qwen.sh [--download-only]\n' >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
cache="$PWD/.local-llm/models"
repo=unsloth/Qwen3.6-35B-A3B-GGUF
revision=2dec1c88bbaf53491829e5e3721eb2563ee79f7e
model_file=Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
digest=649d7508507b84638732c4f52c24c8b15843c6dca2f3ff793ae07c14a67ebbb3
qwen36="$cache/models--unsloth--Qwen3.6-35B-A3B-GGUF/snapshots/$revision/$model_file"
qwen4="${QWEN4_MODEL:-$cache/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"

if [[ ! -f $qwen36 ]]; then
    printf 'Downloading Qwen3.6 UD-IQ4_XS (17.7 GB). Rerun this command to resume.\n'
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_XET_CACHE="$cache/xet" \
        hf download "$repo" "$model_file" --revision "$revision" --cache-dir "$cache"
fi
printf 'Verifying the Qwen3.6 SHA-256.\n'
printf '%s  %s\n' "$digest" "$qwen36" | sha256sum --check --quiet
printf 'Verified %s\n' "$qwen36"
if [[ ${1:-} == --download-only ]]; then
    exit 0
fi
if [[ ! -f $qwen4 ]]; then
    printf 'Cached Qwen4 shard missing. Set QWEN4_MODEL to its first GGUF shard.\n' >&2
    exit 1
fi

mkdir -p -- .local-llm/benchmarks
comparison=$(mktemp -d "$PWD/.local-llm/benchmarks/qwen-compare-XXXXXX")
printf 'Comparison results: %s\n' "$comparison"
settings=(--backend vulkan --context 32768 --gpu-layers 40 --mtp 0
          --threads 2 --threads-batch 4 --repeats 3 --workloads decode invoice coding-12k)
status=0
for model in qwen36 qwen4; do
    result=0
    python3 -m benchmarks.suite --model "${!model}" "${settings[@]}" \
        --output-dir "$comparison/$model" || result=$?
    if (( result == 130 )); then
        exit 130
    elif (( result != 0 )); then
        status=1
    fi
done

if (( status == 0 )); then
    cat > "$comparison/README.md" <<'MD'
# Qwen3.6 and Qwen4 comparison

[Qwen3.6 measurements](qwen36/report.json) · [Qwen4 measurements](qwen4/report.json)

<!-- benchmark-results:start -->
<!-- benchmark-results:end -->
MD
    MPLCONFIGDIR="$comparison/mpl-cache" python3 -m benchmarks.report \
        "$comparison/qwen36/report.json" "$comparison/qwen4/report.json" --readme "$comparison/README.md"
    printf 'Comparison charts and tables: %s/README.md\n' "$comparison"
fi
exit "$status"
