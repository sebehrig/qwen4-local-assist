# Qwen4 Local Assist

**A local-first coding assistant for your terminal.** Qwen4 runs on your machine, reads and edits code in a detached Git worktree, and can ask hosted Codex for a second opinion on hard tasks. You review each brief before it leaves your machine. Qwen uses the reply to continue the work locally.

[![Qwen4-35B-A3B model on Hugging Face](docs/badges/model.svg)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
[![MIT License](docs/badges/license.svg)](LICENSE)

[Usage guide](docs/usage.md) · [Codex terminal](#use-qwen-in-the-codex-terminal) · [Codex handoffs](#ask-codex-for-help) · [Contributing](#contributing)

## Quick start

You'll need Linux x86-64, Python 3.12+, Git, and about 32 GB of disk space for the default model. Install `bubblewrap` to run a project's tests from Qwen.

Both launchers prefer a prepared [Strata profile](docs/usage.md#choosing-an-inference-engine). For a fresh checkout, the commands below set up llama.cpp.

```bash
git clone https://github.com/sebehrig/qwen4-local-assist.git
cd qwen4-local-assist
python3 -m qwen_assist.runtime setup
python3 -m qwen_assist.runtime serve
```

The first `serve` downloads the model. Once the server is ready, open a second terminal in the assistant checkout and point Qwen at a Git repository with at least one commit.

```bash
bin/qwen --repo /path/to/project 'Find out why the parser rejects empty input.'
```

Omit the final argument to open an empty prompt. Use `bin/qwen --chat` for text work. See the [usage guide](docs/usage.md) for running on Vulkan, installing the styled terminal, and starting offline from cached weights.

## Work in the terminal

The styled terminal has a multiline composer, slash-command completion, streamed replies, and rendered Markdown. Enter sends a prompt and Alt+Enter adds a line break.

| Command | Action |
| --- | --- |
| `/diff` | Preview edits and see which files were added |
| `/test` | Run the command supplied via `--test-command` |
| `/worktree` | Locate the detached checkout |
| `/status` | Check the local endpoint, worktree, and Codex availability |
| `/new` | Start a fresh conversation in the same worktree |
| `/help` | List commands available in this session |

The worktree starts from the project's committed `HEAD` and stays on disk after the session. Review the changes there before applying them to your branch.

## Ask Codex for help

Install the [Codex CLI](https://github.com/openai/codex#quickstart), sign in with `codex login`, and launch Qwen with hosted handoffs enabled.

```bash
bin/qwen --repo /path/to/project --allow-codex \
  'Investigate the flaky test. Ask Codex for a second opinion if the evidence points to multiple causes.'
```

Qwen investigates locally and can propose a standalone brief when it needs help. It sends the approved brief from an empty workspace, then checks the suggestions against the repository and continues the task. Use `/codex <brief>` to write the brief yourself or `/codex-result` to read the latest reply. [Handoff settings and data sharing](docs/usage.md#optional-codex-handoff)

## Use Qwen in the Codex terminal

Set up the [local Qwen profile](docs/usage.md#codex-cli-profile-with-local-qwen), then run `bin/qwen-codex`. This opens the Codex terminal with Qwen4 as the local model and `cloud_codex` available for approved consultations. Plain `codex` uses its regular configuration.

- **Local images.** Run `python3 -m qwen_assist.runtime setup-vision` once, then open a session with `bin/qwen-codex --engine llama.cpp` and attach a chart or screenshot. [Image setup](docs/usage.md#local-image-input)
- **Handoff progress.** Run `bin/qwen-codex cloud-status` in a second terminal to see the proposed brief, dispatch status, elapsed time, and last confirmed activity.

## Contributing

Run the offline suite with `python3 -m unittest discover -s tests -q`. See [AGENTS.md](AGENTS.md) for the code map and development conventions, and the [usage guide](docs/usage.md#verification) for the live smoke test.

## License

The project code and documentation are available under the [MIT License](LICENSE). Downloaded model weights and third-party runtimes retain their upstream license terms.
