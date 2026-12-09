# Using Qwen4 Local Assist

## Choosing an inference engine

`bin/qwen`, `bin/qwen-codex`, and `python3 -m qwen_assist.local_gateway` prefer Strata when `.local-llm/strata/profile.json` is present. A fresh checkout uses llama.cpp until a Strata profile is configured. Both engines serve `qwen4` on loopback. The launcher stops a server it started when the session exits.

For Strata, prepare a Qwen4 run config with [Strata Terminal](https://github.com/Niko1221/Strata) and enable MTP in that config. Use the generated JSON with its absolute paths to the prepared weights, tokenizer, and drafter. Put the config at `.local-llm/strata/profile.json` for automatic selection, or choose it for a session.

```bash
bin/qwen --strata-profile /path/to/strata-qwen4.json --chat
bin/qwen-codex --strata-profile /path/to/strata-qwen4.json
bin/qwen-codex --engine llama.cpp
```

The launcher uses `.local-llm/strata/bin/strata` when available, or `strata` on `PATH`. Use `QWEN_STRATA_BIN` for another executable, `QWEN_STRATA_PROFILE` for another run config, or `QWEN_ENGINE` to choose `auto`, `strata`, or `llama.cpp`. Command-line choices take precedence over their environment equivalents. `--backend cpu` and `--backend vulkan` select llama.cpp. Run `bin/qwen-codex --launcher-help` for launcher options.

Strata uses the downloaded and prepared files specified by its run config. The launcher creates a temporary copy with a `qwen4` alias and starts it in offline mode with one request slot. For `bin/qwen`, `--context` overrides the run config's context window. If port 8080 already serves the other engine, stop that server before switching.

## Runtime and model cache

Run the llama.cpp bootstrap from the repository root. `setup` installs the pinned release and checks the archive's SHA-256. `serve` starts a loopback-only server and fetches the selected GGUF on first use. Both the runtime and model cache live under `.local-llm/`.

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

The launcher reuses a ready server of the selected engine that advertises `qwen4`. When `bin/qwen` starts llama.cpp from the cached runtime and weights, it uses Vulkan, 40 requested GPU layers, 32K context, and MTP depth 1 by default. `--backend cpu` and `--context 65536` select other settings.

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

## Codex CLI profile with local Qwen

Codex CLI versions that support separate profiles can use Qwen through the loopback Responses API. Add a `qwen.config.toml` file in your Codex home, set `PYTHONPATH` to the absolute path of this checkout, and launch `bin/qwen-codex`. The launcher starts the selected local engine or reuses a ready server on port 8080. When it starts llama.cpp, it uses Vulkan if a render device is available. You can point a Bash alias at the absolute launcher path to use `qwen` from any directory. Plain `codex` uses its regular configuration.

If an existing Bash terminal still has the old `codex --profile qwen` alias, reload it with `source ~/.bashrc` after closing the old Codex session. Use `type qwen` to confirm that the command points to `bin/qwen-codex`.

To keep the profile's port 8080 available between terminal sessions, run `python3 -m qwen_assist.local_gateway` in a separate terminal. It starts the selected engine on an internal loopback port and exposes the Responses bridge on 8080. The model stays loaded until the gateway stops. With a gateway running, `codex --profile qwen` can connect directly.

```toml
model = "qwen4"
model_provider = "local_qwen"
model_context_window = 32768
approval_policy = "on-request"
web_search = "disabled"
developer_instructions = """
The active model is Qwen4-35B-A3B running locally. Codex is the terminal that hosts it.
State that distinction when asked which model is answering.
Do routine work locally. For complex refactoring, deep debugging, or a blocker
after two attempts, propose a cloud_codex consultation. Include the relevant evidence,
file paths if appropriate, and a focused question in the brief for the operator to review.
Check the reply against local evidence before acting on it.
"""

[model_providers.local_qwen]
name = "Local Qwen4"
base_url = "http://127.0.0.1:8080/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false

[mcp_servers.cloud_codex]
command = "python3"
args = ["-m", "qwen_assist.cloud_mcp"]
env = { PYTHONPATH = "/path/to/qwen4-local-assist" }
default_tools_approval_mode = "prompt"
tool_timeout_sec = 310
```

The adapter exposes one consultation tool and uses the installed `codex app-server` with ChatGPT sign-in. Codex CLI prompts before dispatch. The cloud worker runs in an empty read-only directory and receives the approved brief as text. Put the necessary shareable context in that brief.

Run `qwen cloud-status` in a second terminal to watch the latest consultation. It shows the exact proposed and approved brief, whether it has been dispatched, elapsed time, and time since the last confirmed activity. Use `qwen cloud-status --once` for a snapshot. The latest brief is kept locally in `.local-llm/cloud-status/latest.json` with owner-only access. Codex CLI continues to handle approval in the main terminal.

The launcher translates Codex tool namespaces over loopback so Qwen can call `cloud_codex`. The local model receives Codex's built-in tools and the `cloud_codex` MCP tool. Other registered MCP tools stay out of its context.

### Local image input

Run `python3 -m qwen_assist.runtime setup-vision` once from this checkout to download and verify the matching Qwen4 projector (899 MB). Stop any text-only server on port 8080, then launch `bin/qwen-codex --engine llama.cpp`. The launcher loads the cached projector on CPU and advertises image input to Codex. For a manually managed server, use `python3 -m qwen_assist.runtime serve --backend vulkan --vision`.

Paste or attach a local image in the terminal, or run `bin/qwen-codex --engine llama.cpp exec --image=/path/to/chart.png 'Describe the visible trend and labeled levels.'` from Bash. Image inference runs through loopback. The optional Codex consultation still sends an approved text brief.

## Verification

Run `python3 -m unittest discover -s tests -q` for the offline suite. GitHub Actions runs the same suite on Ubuntu.

With the local server running, `python3 -m tests.smoke` exercises the coding flow on a disposable Python project. `python3 -m tests.smoke --allow-codex` also sends the synthetic task to the hosted workspace worker. Both live modes require the local test sandbox.
