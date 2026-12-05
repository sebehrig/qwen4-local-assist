# Qwen4 Local Assist contributor guide

This Ubuntu-focused Python project runs Qwen4 through a local llama.cpp server and provides an interactive coding CLI. It also contains a smoke test and a benchmark suite for 32K and 64K context profiles.

See the [usage guide](docs/usage.md) for runtime and terminal options and the [benchmark protocol](benchmarks/README.md) for measurement and reporting.

## Code map

- `bin/qwen` launches `qwen_assist/session.py`. `qwen_assist/terminal.py` handles input and presentation.
- `qwen_assist/runtime.py` manages the pinned llama.cpp runtime, cached models, and server settings.
- `qwen_assist/agent.py` handles local completions and the tool loop. `qwen_assist/workspace.py` owns Git worktrees, repository tools, and bubblewrap test isolation.
- `qwen_assist/codex_worker.py` runs the optional hosted handoff through the user's Codex CLI login.
- `benchmarks/` contains the probe, suite, and report modules alongside workloads and results.
- `tests/` contains the offline suite and the live smoke test (`python3 -m tests.smoke`).

## Development and verification

- Run `python3 -m unittest discover -s tests -q` for the offline suite. A pseudo-terminal can exercise styled input and handoff approval with mocked model responses. The plain interface supports redirected input and output.
- Live Vulkan runs require the host's render device, Vulkan loader, and loopback access. Record the model quantization, backend, prompt length, context limit, and build when reporting measured performance.
- Keep downloaded runtimes, weights, worktrees, and private transcripts in local storage. `.local-llm/` is Git-ignored.

## Local and hosted boundaries

- Keep local inference on loopback. Repository edits go into a detached worktree for the operator to review. Preserve the test runner's read-only workspace and network isolation.
- Interactive hosted delegation is opt-in. Show the exact brief and get explicit approval before dispatch. Send the approved brief from an empty workspace. The separate one-shot agent has a workspace delegation mode documented in the README.
- Use synthetic fixtures for tests. Keep credentials, private prompts, and private source material out of committed test data and benchmark reports.
