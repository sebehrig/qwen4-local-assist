# Qwen4 Local Assist

[![Model Qwen4 35B-A3B](docs/badges/model.svg)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
[![GGUF UD-IQ4_XS](docs/badges/quantization.svg)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)
[![llama.cpp b12973](docs/badges/runtime.svg)](https://github.com/ggml-org/llama.cpp/releases/tag/b12973)
[![Linux CPU and Vulkan](docs/badges/platform.svg)](docs/usage.md#runtime-and-model-cache)
[![Context 32K and 64K](docs/badges/context.svg)](docs/usage.md#runtime-and-model-cache)
[![MIT license](docs/badges/license.svg)](LICENSE)

Run Qwen4 on your own machine as a terminal assistant for code and text. It can inspect a repository, make edits in an isolated Git worktree, and run tests you configure. For demanding tasks, such as a second opinion on a design or a difficult bug, you can ask it to bring in hosted Codex.

[Quick start](#quick-start) · [Ask Codex for help](#ask-codex-for-help) · [Usage guide](docs/usage.md) · [Benchmarks](benchmarks/RESULTS.md)

## Local coding and text work

Use `qwen` from a regular terminal or the VS Code terminal. In a repository, Qwen can list and search files, read code, make targeted edits, and inspect its diff. Follow-up prompts share the same worktree and conversation. Use `/diff` to review changes and `/worktree` to find the checkout. The worktree stays available after the session so you can review and apply the changes yourself.

Use `qwen --chat` for text work such as drafting, summarizing pasted documents, or thinking through a problem. Qwen processes those prompts on the local llama.cpp server.

## Ask Codex for help

Start a session with `qwen --allow-codex` when you want the option to escalate a task. For example:

> Inspect this repository locally, then ask Codex for a second opinion on the architecture.

Qwen gathers evidence locally and proposes a standalone brief. You review the exact text before approving it. Hosted Codex receives the approved brief and starts in an empty workspace, while your repository and private transcript stay with Qwen. Qwen can incorporate the advice into its answer. Use `/codex-result` to read the full Codex reply.

The handoff uses the Codex CLI's ChatGPT sign-in and your plan's Codex allowance, including on Plus. It requires no API key. [Codex plan access](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan)

## Quick start

Use an x86-64 Linux host with Python 3.12+, Git, and room for the default 32 GB GGUF download. Run these commands from the checkout. `setup` installs the pinned llama.cpp build. On its first launch, `serve` downloads the model and starts the server at `127.0.0.1:8080`.

```bash
python3 qwen_runtime.py setup
python3 qwen_runtime.py serve
```

With the server running, open a second terminal in the lab checkout and point Qwen at a Git repository with a committed `HEAD`.

```bash
bin/qwen --repo /path/to/your/git-repo
```

Use `bin/qwen --chat` for text chat. The [usage guide](docs/usage.md) covers adding `qwen` to your path, setting up the styled composer, selecting CPU or Vulkan and 32K or 64K context, and enabling tests with `--test-command`.

## Key components

| File | Role |
| --- | --- |
| `bin/qwen`, `qwen_session.py`, `qwen_terminal.py` | Launch the terminal session, handle input and display, and coordinate approved handoffs. |
| `qwen_runtime.py` | Install the pinned llama.cpp build, manage the local model cache, and start the inference server. |
| `qwen_agent.py` | Run the agent's tool loop and provide a Python entry point for one-shot tasks. |
| `agent_workspace.py` | Create worktrees, implement file tools, and execute the configured test command inside bubblewrap. |
| `codex_worker.py` | Run the optional hosted Codex worker and return its result. |
| `smoke_test.py`, `tests/` | Verify the coding flow on a synthetic repository and test individual components offline. |

### Design priorities

- **Privacy.** Local inference uses a loopback address. Interactive Codex handoffs are opt-in and require approval for each brief.
- **Reviewability.** Repository sessions start from committed `HEAD` in a detached worktree. The operator decides what to apply or commit.
- **Bounded tools.** File tools are scoped to the worktree and filter common credential files. Configured tests run with read-only workspace access and an isolated network namespace.

Run `python3 -m unittest discover -s tests -q` for the offline suite. See the [contributor guide](AGENTS.md) for development and verification.

## Benchmarks

On the tested Intel Arc 140V, the best repeated fixed-length decode profile reached **10.36 tokens/s** median at 32K configured context. The input was 118 tokens. See the [full results and charts](benchmarks/RESULTS.md) and the [benchmark protocol](benchmarks/README.md).

## License

The project code and documentation are available under the [MIT License](LICENSE). The downloaded model weights and third-party runtimes retain their upstream license terms.
