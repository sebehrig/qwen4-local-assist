# Local Qwen4 coding lab

Qwen4 runs in a local `llama.cpp` server and drives a terminal coding agent. Each task starts from the selected repository's committed `HEAD` in a new detached Git worktree. The agent can inspect code, make edits, and run a test command you supply. With a per-run opt-in, it can also hand one scoped task to hosted Codex and inspect the resulting changes.

## Start Qwen4 on the Ubuntu host

Requires Python 3.12+, Git, and an x86-64 Linux host. The server and model cache live under `.local-llm/` on the project's filesystem. The model download needs about 32 GB of disk space. `setup` verifies the checksum of the upstream llama.cpp `b12973` release archive. The first `serve` downloads the selected Unsloth GGUF shards.

```bash
python3 qwen_runtime.py setup
python3 qwen_runtime.py serve
```

The default is `UD-IQ4_XS`, 32,768 tokens, one slot, CPU, and `127.0.0.1:8080`. Engram is read on demand from the NVMe-backed model files. Run one of these alternatives after stopping the server to compare memory and latency.

```bash
# Same weights with a 64K context
python3 qwen_runtime.py serve --context 65536

# 64K with roughly 3.1 GiB fewer non-Engram weights
python3 qwen_runtime.py serve --context 65536 --quant UD-IQ3_XXS

# Intel Arc Vulkan test, starting with partial offload
python3 qwen_runtime.py setup --backend vulkan
python3 qwen_runtime.py serve --backend vulkan --gpu-layers 10
```

If you already have a compatible `llama-server` or the GGUF shards, pass `--server /path/to/llama-server` or `--model /path/to/first-shard.gguf` to `serve`. Keep both GGUF shards together on NVMe. The Vulkan build needs the host Vulkan loader, driver, and render device access.

## Run the coding agent

In a second terminal, select a trusted Git repository with a committed `HEAD`. Uncommitted files in the original checkout are outside the detached snapshot. `--test-command` is optional and is parsed as an argument list. On Linux, tests require working `bubblewrap` user namespaces. Tests see the worktree and system tooling read-only, have writable temporary space, and use an isolated network namespace. Use test tools installed under `/usr` or available in the worktree. Projects that write build artifacts next to sources need to direct them to `/tmp` for this runner.

```bash
python3 qwen_agent.py --repo /path/to/repository \
  --test-command 'python3 -B -m unittest -v' \
  'Fix the edge case covered by the failing test and verify the result.'

python3 qwen_agent.py --repo /path/to/repository --allow-codex \
  --test-command 'python3 -B -m unittest -v' \
  'Delegate the parser fix to Codex, then review the diff and run the tests.'
```

`--allow-codex` grants one hosted task for that run against the selected worktree. It reuses the installed Codex CLI login. Its shell is scoped to the worktree and required system paths, with network access disabled. Hosted inference can receive the task and files Codex reads. The suggested paths are pointers, and the worker can inspect other files permitted in the worktree. Use a repository whose contents you are willing to share with hosted Codex. The local agent and test runner also filter common credential filenames and Git metadata.

The CLI prints the worktree path up front and retains it after success, failure, or interruption. Git registers the worktree in the source repository's metadata. Use `git -C "$WORKTREE" status --short` to see changed and new files, and `git -C "$WORKTREE" diff HEAD` to review tracked changes. Apply or commit the changes separately after review. If you provided a test command, the CLI runs it once more after Qwen finishes and returns a nonzero exit code if verification fails.

## Verify and benchmark

```bash
# Offline suite. Uses real disposable Git worktrees and mocked transports.
python3 -m unittest discover -s tests -v

# Host smoke test against the running server, with synthetic code only.
python3 smoke_test.py
python3 smoke_test.py --allow-codex

# Run against each server profile with the same representative input.
python3 benchmark_qwen.py /path/to/prompt.txt --tokens 128
```

The live smoke test requires sandboxed tests to run and checks both the edited fixture and its untouched source checkout. The optional hosted check also verifies Codex's edit before Qwen resumes. The benchmark reports first-token time, total time, and llama.cpp prompt and generation timings. Compare 32K with 64K using the same prompt first, then use a larger prompt at 64K. Run `vmstat 1` alongside the benchmark and watch `si` and `so` for sustained swapping. Keep the 64K IQ4 profile if it remains responsive while your ordinary dev tools are open.
