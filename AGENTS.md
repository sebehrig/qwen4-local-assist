# Qwen4 Local Assist contributor guide

This Ubuntu-focused Python project runs Qwen4 locally through Strata or llama.cpp. Qwen leads interactive coding tasks and can ask hosted Codex for advice via an operator-reviewed brief.

See the [usage guide](docs/usage.md) for runtime, terminal, and handoff options.

## Code map

- `bin/qwen` launches `qwen_assist/session.py`. `qwen_assist/terminal.py` handles input and presentation.
- `bin/qwen-codex` launches `qwen_assist/codex_session.py` with the local Qwen profile. `qwen_assist/responses_bridge.py` translates Codex tool calls for the local server, and `qwen_assist/local_gateway.py` provides a stable loopback endpoint for direct profile sessions.
- `qwen_assist/inference.py` selects the local engine and prepares a Strata run config for each session.
- `qwen_assist/runtime.py` manages the pinned llama.cpp runtime, cached models, vision projector, and server settings.
- `qwen_assist/agent.py` handles local completions and the tool loop. `qwen_assist/workspace.py` owns Git worktrees, repository tools, and bubblewrap test isolation.
- `qwen_assist/codex_worker.py` runs the optional hosted handoff through the user's Codex CLI login.
- `qwen_assist/cloud_mcp.py` exposes the reviewed consultation through Codex App Server. `qwen_assist/cloud_status.py` records the latest brief and observed status in private local state.
- `tests/` contains the offline suite and the live smoke test (`python3 -m tests.smoke`).
- `.github/workflows/ci.yml` runs offline checks on Ubuntu.

## Development and verification

- Run `python3 -m unittest discover -s tests -q` for the offline suite. A pseudo-terminal can exercise styled input and handoff approval with mocked model responses. The plain interface supports redirected input and output.
- Live Vulkan runs require the host's render device, Vulkan loader, and loopback access.
- Keep downloaded runtimes, weights, worktrees, and private transcripts in local storage. `.local-llm/` is Git-ignored.

## Local and hosted boundaries

- Keep local inference and image processing on loopback. The standalone `bin/qwen` launcher edits a detached worktree, and the Codex profile uses Codex's workspace settings. Preserve the standalone test runner's read-only workspace and network isolation.
- Interactive hosted delegation requires explicit approval of the exact text brief. Send it from an empty workspace. The [one-shot agent](docs/usage.md#one-shot-agent) has a separate workspace delegation mode.
- Use synthetic fixtures for tests. Keep credentials, private prompts, and private source material out of committed test data.
