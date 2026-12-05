# Qwen4 Local Assist

Run Qwen4-35B-A3B on your machine as a terminal assistant for code and text. Use it to explore a repository, edit code in a separate Git worktree, or summarize pasted documents. For a difficult bug or a second opinion on a design, you can ask Qwen to hand an approved brief to hosted Codex.

[![Qwen4-35B-A3B model on Hugging Face](docs/badges/model.svg)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
[![Read the project's MIT License](docs/badges/license.svg)](LICENSE)

## Quick start

You’ll need Linux on x86-64, Python 3.12 or later, Git, and about 32 GB of disk space for the default 4-bit model.

### 1. Start the local server

Run both commands from the Qwen4 Local Assist checkout.

```bash
python3 -m qwen_assist.runtime setup
python3 -m qwen_assist.runtime serve
```

`setup` installs the pinned llama.cpp build. On its first run, `serve` downloads the model and starts the server on `127.0.0.1:8080`.

### 2. Open a Qwen session

Leave the server running. In a second terminal, open the Qwen4 Local Assist checkout and point Qwen at a Git repository that has at least one commit.

```bash
bin/qwen --repo /path/to/your/git-repo
```

Use `bin/qwen --chat` for text chat. The [usage guide for terminal and runtime settings](docs/usage.md) covers adding `qwen` to your path, enabling the styled composer and sandboxed tests, and choosing CPU or Vulkan with a 32K or 64K context window.

## Local coding and text work

Use Qwen from a regular terminal or the VS Code terminal. In a coding session, Qwen can search and read files, make edits, and run the test command you configure. An isolated Git worktree holds the changes and stays available after you exit.

- `/diff` shows your changes for review.
- `/worktree` shows where the separate checkout lives.
- `/help` lists the available commands.

In text chat, you can draft prose or summarize pasted documents using the same local server.

## Ask Codex for help

Add `--allow-codex` when you start the terminal session. For an architecture review, try this prompt.

> Inspect this repository locally, then ask Codex for a second opinion on the architecture.

Qwen gathers evidence locally and drafts a brief for you to review. After you approve it, hosted Codex receives the brief in an empty workspace. The repository and private conversation stay local. Use `/codex-result` to read the full Codex reply.

The handoff uses your ChatGPT sign-in through the installed Codex CLI and works with the Codex allowance included in Plus. It requires no API key. [Codex availability by ChatGPT plan](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan)

## Key components

- [Terminal launcher](bin/qwen) starts the interactive assistant.
- [Assistant source](qwen_assist/) includes the local runtime, terminal session, and Codex integration.
- [Benchmark suite and data](benchmarks/) includes measurement tools, synthetic workloads, scoring, and results.
- [Tests](tests/) includes offline tests and a synthetic smoke test. Run `python3 -m unittest discover -s tests -q` to run the offline suite.

See the [contributor guide for development and sandbox boundaries](AGENTS.md).

## Benchmarks

On the tested Intel Arc 140V, the best repeated fixed-length decode profile reached **10.36 tokens/s** median at 32K configured context. The input was 118 tokens. See the [full results and charts](benchmarks/RESULTS.md) and the [benchmark protocol](benchmarks/README.md).

## License

The project code and documentation are available under the [MIT License](LICENSE). The downloaded model weights and third-party runtimes retain their upstream license terms.
