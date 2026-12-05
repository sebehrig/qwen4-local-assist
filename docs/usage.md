# Using Qwen4 Local Assist

## Runtime and model cache

Run the bootstrap from the repository root. `setup` installs the pinned llama.cpp release and checks the archive's SHA-256. `serve` starts a loopback-only server and fetches the selected GGUF on first use. Both the runtime and model cache live under `.local-llm/`.

| Setting | Default for `python3 -m qwen_assist.runtime serve` |
| --- | --- |
| Model | Unsloth Qwen4-35B-A3B `UD-IQ4_XS`, about 32 GB on disk |
| Backend | CPU |
| Context | 32,768 tokens in one slot |
| Address | `127.0.0.1:8080` |
| Reasoning and MTP | Low reasoning with MTP off |

For Vulkan, the host needs Vulkan drivers and access to a GPU render device. The default manual Vulkan profile requests 10 GPU layers.

```bash
python3 -m qwen_assist.runtime setup --backend vulkan
python3 -m qwen_assist.runtime serve --backend vulkan --gpu-layers 10
```

Use `--context 65536` for a 64K slot or `--quant UD-IQ3_XXS` to select the smaller 3-bit download. `--reasoning off` suits short extraction tasks. `--mtp-draft-tokens 1` enables one-token speculative drafting with a compatible GGUF. Engram data is read on demand from the memory-mapped files, so disk size and resident memory differ.

To use an existing llama.cpp build or a local model, pass `serve --server /path/to/llama-server` or `serve --model /path/to/first-shard.gguf`. Keep both GGUF shards together. Stop the preceding server before changing its profile on the same port.

## Terminal sessions

The launcher reuses a ready loopback server that advertises `qwen4`. Once the runtime and 4-bit shards are installed, it can also start a server offline. By default that launch uses Vulkan, 40 requested GPU layers, 32K context, and MTP depth 1. `--backend cpu` and `--context 65536` select other launch profiles. The launcher stops the server it started when you exit.

From the lab checkout, add the launcher to your current shell's path to use `qwen` in other repositories, including from the VS Code terminal.

```bash
export PATH="$PWD/bin:$PATH"
```

The styled composer uses `prompt-toolkit` and `rich` from the current Python, a project-local environment, or Conda base. If the launcher falls back to the plain prompt, install the terminal dependencies locally.

```bash
python3 -m venv .local-llm/terminal-venv
.local-llm/terminal-venv/bin/python -m pip install -r requirements-terminal.txt
```

**Enter** sends a prompt, **Alt+Enter** inserts a line break, and **/** opens the command menu. **Ctrl+C** cancels the current input or request. The transcript stays in terminal scrollback and input history stays in memory. Use `--plain` for the line-based prompt or `--chat` for text work without repository tools. Pass a quoted initial request to send it immediately and keep the session open for follow-ups.

| Command | Action |
| --- | --- |
| `/diff` | Review changes and new files in the worktree |
| `/worktree` | Show the worktree path |
| `/test` | Run the configured test command |
| `/status` | Show the local model endpoint, workspace, and Codex availability |
| `/new` | Reset the conversation and the latest Codex reply in the current worktree |
| `/help` | List available commands |
| `/quit` | Exit the session |

### Worktrees and tests

Start from a trusted Git repository with a committed `HEAD`. The session copies that commit into a detached worktree, so uncommitted changes from the source checkout are outside the session. Qwen's file tools operate inside the worktree, which is retained for review. Review and apply changes separately.

```bash
qwen --repo /path/to/project --test-command 'python3 -B -m unittest -v'
```

Tests require working `bubblewrap` user namespaces on Linux. On Ubuntu, install it with `sudo apt install bubblewrap` if `bwrap` is missing. The configured command runs in a read-only worktree with an isolated network namespace and writable temporary space. Use tools available under `/usr` or the worktree. Direct build output to `/tmp` if the test command needs to write files.

### Optional Codex handoff

Start `qwen --allow-codex` to let Qwen propose a handoff when you ask or local investigation leaves a hard question. Qwen gathers evidence and drafts a standalone brief. Review it for private details, then press **Y** to approve or **Esc** to cancel. In plain mode, enter `y` or `n` at the confirmation prompt.

The handoff sends the approved brief with a fixed request for concise advice. Codex starts in an empty read-only workspace. During a Qwen task, the reply becomes input for Qwen to check and act on locally. Use `/codex <brief>` to send your own question directly and `/codex-result` to show the latest reply.

The worker uses the installed Codex CLI's ChatGPT sign-in and plan allowance. Check login with `codex login status`. It uses the Codex CLI's default model unless you pass `--codex-model MODEL` with `--allow-codex`. If your Codex home contains global `AGENTS.md` guidance, use a separate `CODEX_HOME` signed into the same account for reviewed briefs. [Codex plan access](https://help.openai.com/en/articles/11369540-using-codex-with-your-chatgpt-plan) · [Global instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md)

## One-shot agent

With the server running, use the Python entry point for a single task or a scripted run.

```bash
python3 -m qwen_assist.agent --repo /path/to/project \
  --test-command 'python3 -B -m unittest -v' \
  'Fix the failing test and verify the result.'
```

The one-shot agent runs the configured test command after its task and returns a nonzero exit status if verification fails. Its own `--allow-codex` enables one hosted task with scoped access to the selected worktree. Hosted inference can receive files Codex inspects in that mode. Use it with a repository you are willing to share. For a handoff limited to an approved brief, use the interactive `qwen --allow-codex` flow above.

## Verification

Run `python3 -m unittest discover -s tests -q` for the offline suite. GitHub Actions runs the same suite on Ubuntu.

With the local server running, `python3 -m tests.smoke` exercises the coding flow on a disposable Python project. `python3 -m tests.smoke --allow-codex` also sends the synthetic task to the hosted workspace worker. Both live modes require the local test sandbox.
