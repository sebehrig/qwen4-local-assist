"""Start a Qwen4 Local Assist session in your terminal."""

import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import json
import os
from pathlib import Path
import readline
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from unicodedata import category
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener

from .workspace import GIT_ARGS, GIT_ENV, Workspace, create_worktree
from .codex_worker import delegate
from .agent import Agent, LocalModel, NoRedirect, terminal_text, tool_result
from .inference import DEFAULT_CONTEXT, add_engine_options, configure_engine, strata_command
from .runtime import (
    MODEL_ALIAS, MODEL_REPO, QUANTS, find_server, project_directory,
    runtime_directory, server_arguments, server_environment,
)
from .terminal import PlainTerminal, StyledTerminal


PROMPT_LIMIT = 100_000
HANDOFF_LIMIT = 8_000


def repository_root(directory):
    result = subprocess.run([*GIT_ARGS, "rev-parse", "--show-toplevel"], cwd=directory.expanduser(),
                            env=GIT_ENV, capture_output=True, timeout=10)
    if result.returncode:
        raise RuntimeError("Start in a Git repository, pass --repo, or use --chat for text only")
    return Path(os.fsdecode(result.stdout.rstrip(b"\n")))


def cached_model():
    cache = project_directory(".local-llm", "models")
    source = cache / f"models--{MODEL_REPO.replace('/', '--')}"
    pattern = f"*/{QUANTS[0]}/Qwen4-35B-A3B-{QUANTS[0]}-00001-of-00002.gguf"
    snapshots = source / "snapshots"
    candidates = sorted(snapshots.glob(pattern))
    for first in candidates:
        second = first.with_name(first.name.replace("-00001-", "-00002-"))
        if first.is_file() and second.is_file():
            return first
    raise RuntimeError("The cached Qwen4 4-bit shards are missing. Run python3 -m qwen_assist.runtime serve to download them.")


def server_state(opener, base_url, *, require_images=False, engine=None):
    def get(endpoint):
        with opener.open(base_url + endpoint, timeout=2) as response:
            return json.loads(response.read(64 * 1024))

    try:
        health = get("/health")
    except HTTPError as error:
        with error:
            if error.code == 503:
                return "loading", None
        raise RuntimeError(f"The service at {base_url} returned HTTP {error.code} for /health") from error
    except URLError as error:
        if isinstance(error.reason, ConnectionRefusedError):
            return "absent", None
        raise RuntimeError(f"Cannot reach the loopback server at {base_url}: {error.reason}") from error
    if not isinstance(health, dict) or health.get("status") != "ok":
        raise RuntimeError(f"The service at {base_url} did not return a Qwen server health response")
    running_engine = "strata" if health.get("service") == "strata" else "llama.cpp"
    if engine and engine != running_engine:
        raise RuntimeError(f"{base_url} is serving {running_engine}. Stop that server to start {engine}.")
    if running_engine == "strata" and health.get("loaded") is False:
        return "loading", None
    models = get("/v1/models")
    available = models.get("data") if isinstance(models, dict) else None
    available = available if isinstance(available, list) else []
    local_model = next(
        (model for model in available if isinstance(model, dict) and model.get("id") == MODEL_ALIAS), None
    )
    if local_model is None:
        raise RuntimeError(f"The server at {base_url} does not expose a model named {MODEL_ALIAS}")
    if require_images:
        architecture = local_model.get("architecture")
        if not isinstance(architecture, dict) or "image" not in (architecture.get("input_modalities") or []):
            raise RuntimeError(f"The {MODEL_ALIAS} server at {base_url} is running in text-only mode. "
                               "Stop that server and relaunch qwen to load the cached vision projector.")
    context = health.get("max_context") if running_engine == "strata" else None
    return "ready", context if type(context) is int and context > 0 else None


def wait_for_server(opener, base_url, *, process=None, require_images=False, engine=None):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"{engine or 'Qwen server'} exited with status {process.returncode}")
        state, context = server_state(opener, base_url, require_images=require_images, engine=engine)
        if state == "ready":
            return context
        time.sleep(0.5)
    raise RuntimeError(f"{engine or 'Qwen server'} took more than 180 seconds to become ready")


def llama_command(args, projector):
    runtime = runtime_directory(args.backend)
    if not runtime.is_dir():
        raise RuntimeError(f"Run python3 -m qwen_assist.runtime setup --backend {args.backend} first")
    vulkan = args.backend == "vulkan"
    args.context = args.context or DEFAULT_CONTEXT
    command = server_arguments(
        find_server(runtime), backend=args.backend, context=args.context, quant=QUANTS[0], port=args.port,
        gpu_layers=40 if vulkan else None, model=args.model_file or cached_model(),
        projector=projector, reasoning="off", mtp_draft_tokens=1 if vulkan and projector is None else 0,
        threads=2 if vulkan else 4, threads_batch=4,
    )
    return [*command, "--offline"]


@contextmanager
def local_server(args):
    base_url = f"http://127.0.0.1:{args.port}"
    opener = build_opener(ProxyHandler({}), NoRedirect())
    state_dir = project_directory(".local-llm", "sessions")
    engine = getattr(args, "engine", None)
    projector = getattr(args, "projector", None)
    require_images = projector is not None
    with (state_dir / f"port-{args.port}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another qwen terminal session is using port {args.port}") from error
        state, context = server_state(opener, base_url, require_images=require_images, engine=engine)
        if state != "absent":
            if state == "loading":
                print(f"Waiting for the server at {base_url} …", flush=True)
                context = wait_for_server(opener, base_url, require_images=require_images, engine=engine)
            if context is not None:
                args.context = context
            print(f"Using the running Qwen server at {base_url}.", flush=True)
            yield
            return

        engine = engine or "llama.cpp"
        launch = (strata_command(args, state_dir) if engine == "strata"
                  else nullcontext(llama_command(args, projector)))
        log_path = state_dir / f"server-{args.port}.log"
        vision = " with vision" if require_images else ""
        with launch as command, log_path.open("wb") as log:
            print(f"Starting Qwen4{vision} with {engine} at {args.context} tokens …", flush=True)
            process = subprocess.Popen(command, env=server_environment(),
                                       stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                try:
                    context = wait_for_server(opener, base_url, process=process,
                                              require_images=require_images, engine=engine)
                    if context is not None:
                        args.context = context
                except (OSError, RuntimeError, ValueError) as error:
                    raise RuntimeError(f"{error}. Server log: {log_path}") from error
                yield
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()


def send_handoff(brief, *, terminal=None, show_reply=True, model=None):
    terminal = terminal or PlainTerminal()
    if (not brief.strip() or len(brief) > HANDOFF_LIMIT or terminal_text(brief) != brief
            or any(category(character) == "Cf" for character in brief)):
        raise ValueError(f"Provide a plain-text handoff of 1–{HANDOFF_LIMIT} characters")
    if not terminal.confirm(brief):
        terminal.message("Handoff canceled.")
        return {"status": "declined", "summary": "The operator declined the handoff."}
    terminal.progress("Waiting for Codex …")
    try:
        with tempfile.TemporaryDirectory(prefix="qwen-codex-brief-", dir="/tmp") as directory:
            result = delegate(Path(directory), task=brief,
                              acceptance="Answer the brief directly with concise findings or recommendations.",
                              paths=[], writable=False, brief_only=True, model=model)
    finally:
        terminal.stop()
    if show_reply or result["status"] != "ok":
        terminal.message(result["summary"], label="Codex", language="markdown")
    else:
        terminal.message("Codex replied. View its full response with /codex-result.")
    return result


def interactive(args, workspace):
    commands = {
        "/help": "Show commands", "/status": "Show session settings",
        "/new": "Reset the conversation", "/quit": "Exit",
    }
    if workspace is not None:
        commands.update({"/diff": "Show changes", "/test": "Run configured tests", "/worktree": "Show worktree path"})
    if args.allow_codex:
        commands["/codex"] = "Review and send a brief to hosted Codex"
        commands["/codex-result"] = "Show the latest Codex reply"

    terminal = PlainTerminal()
    if (not getattr(args, "plain", False) and sys.stdin.isatty() and sys.stdout.isatty()
            and os.environ.get("TERM") not in (None, "dumb")):
        try:
            terminal = StyledTerminal(commands, allow_codex=args.allow_codex)
        except ModuleNotFoundError:
            terminal.message("Styled terminal requires prompt-toolkit and rich. Using the plain prompt.")
    if not terminal.styled:
        readline.parse_and_bind("set enable-bracketed-paste on")

    history = []
    text_started = False
    last_codex_reply = None
    initial_prompt = getattr(args, "prompt", None)
    codex_model = getattr(args, "codex_model", None)

    def show_text(value):
        nonlocal text_started
        if terminal.styled:
            terminal.stream(value)
            return
        text_started = True
        print(terminal_text(value), end="", flush=True)

    def finish_line():
        nonlocal text_started
        if text_started:
            print(flush=True)
            text_started = False

    def show_tool(name):
        finish_line()
        label = f"Qwen · {name.replace('_', ' ')}" if terminal.styled else f"Tool: {name}"
        terminal.progress(terminal_text(label))

    def review_handoff(brief, *, manual=False):
        nonlocal last_codex_reply
        result = send_handoff(brief, terminal=terminal, show_reply=manual or not terminal.styled, model=codex_model)
        if result["status"] == "ok":
            last_codex_reply = result["summary"]
        if not manual:
            label = "Qwen is checking Codex's reply …" if result["status"] == "ok" else "Qwen is continuing locally …"
            terminal.start(label)
        return result

    agent = Agent(
        LocalModel(args.port, MODEL_ALIAS, 300, on_text=show_text), workspace,
        reviewed_handoff=review_handoff if args.allow_codex else None, trace=show_tool,
    )
    if not terminal.styled:
        terminal.message("Type a request. /help shows commands. /quit exits.")
    while True:
        try:
            if initial_prompt is None:
                prompt = terminal.prompt().strip()
            else:
                prompt, initial_prompt = initial_prompt, None
            if prompt in ("/quit", "/exit"):
                return
            if prompt == "/help":
                terminal.message("\n".join(f"{command:10} {description}" for command, description in commands.items()))
                if args.allow_codex:
                    terminal.message("Qwen can propose a Codex brief. Use /codex <brief> to write one yourself.")
            elif prompt == "/status":
                hosted = (codex_model or "CLI default") if args.allow_codex else "disabled"
                lines = [f"Qwen model  {MODEL_ALIAS} · 127.0.0.1:{args.port}",
                         f"Codex       {hosted}" + (" · review required" if args.allow_codex else "")]
                if workspace is None:
                    lines.append("Workspace   text chat")
                else:
                    lines.append(f"Worktree    {workspace.root}")
                    lines.append("Tests       " + ("configured" if workspace.test_command else "disabled"))
                terminal.message("\n".join(lines))
            elif prompt == "/new":
                history.clear()
                last_codex_reply = None
                terminal.message("Conversation reset.")
            elif prompt == "/codex-result":
                if not args.allow_codex:
                    terminal.message("Start qwen with --allow-codex to enable reviewed briefs.")
                elif last_codex_reply is None:
                    terminal.message("No Codex reply in this conversation yet.")
                else:
                    terminal.message(last_codex_reply, label="Codex", language="markdown")
            elif prompt.startswith("/codex ") or prompt == "/codex":
                if not args.allow_codex:
                    terminal.message("Start qwen with --allow-codex to enable reviewed briefs.")
                elif prompt == "/codex":
                    terminal.message("Use /codex <brief> or ask Qwen to gather context and propose a brief.")
                else:
                    review_handoff(prompt[len("/codex"):].strip(), manual=True)
            elif workspace is not None and prompt == "/diff":
                diff = workspace.diff()
                terminal.message(diff["patch"] or "No tracked changes.", language="diff" if diff["patch"] else None)
                if diff["untracked"]:
                    terminal.message("New files: " + ", ".join(diff["untracked"]))
                if diff["truncated"]:
                    terminal.message("Diff preview truncated.")
                if diff["protected_changes"]:
                    terminal.message(f"Protected paths omitted: {diff['protected_changes']}")
            elif workspace is not None and prompt == "/test":
                terminal.start("Running local tests …")
                terminal.message(tool_result(workspace.run_tests()))
            elif workspace is not None and prompt == "/worktree":
                terminal.message(workspace.root)
            elif prompt:
                if len(prompt) > PROMPT_LIMIT:
                    raise ValueError(f"Keep each request within {PROMPT_LIMIT:,} characters")
                terminal.show_prompt(prompt)
                terminal.start("Qwen is thinking …")
                answer = agent.run(prompt, history=history)
                if not text_started:
                    terminal.message(answer, label="Qwen", language="markdown")
                finish_line()
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            finish_line()
            terminal.message("Interrupted. /quit exits.")
        except (OSError, RuntimeError, ValueError) as error:
            finish_line()
            terminal.message(f"qwen: {error}", error=True)
        finally:
            terminal.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qwen", description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="Start from this directory in a Git repository")
    parser.add_argument("--chat", action="store_true", help="Text chat without repository tools")
    parser.add_argument("--allow-codex", action="store_true", help="Let Qwen propose Codex briefs for your approval")
    parser.add_argument("--codex-model", help="Use this hosted model instead of the Codex CLI default")
    parser.add_argument("--plain", action="store_true", help="Use the line-based prompt without terminal styling")
    parser.add_argument("--test-command", metavar="COMMAND", help="Local sandboxed test command")
    add_engine_options(parser)
    parser.add_argument("--context", type=int, choices=(32768, 65536), help="Override the server's context size")
    parser.add_argument("--port", type=int, default=8080, help="Local inference server port")
    parser.add_argument("--model-file", type=Path, help="Local Qwen4 GGUF to use when starting a server")
    parser.add_argument("prompt", nargs="?", help="Submit this initial request and keep the session open")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.chat and args.test_command is not None:
        parser.error("--test-command requires repository mode")
    if args.codex_model is not None:
        args.codex_model = args.codex_model.strip()
        if not args.allow_codex or not args.codex_model:
            parser.error("--codex-model requires --allow-codex and a nonempty model name")
    if args.prompt is not None:
        args.prompt = args.prompt.strip()
        if not args.prompt or len(args.prompt) > PROMPT_LIMIT:
            parser.error(f"Provide an initial request of 1–{PROMPT_LIMIT:,} characters")
    try:
        configure_engine(args, llama_backend="vulkan")
        command = shlex.split(args.test_command) if args.test_command is not None else None
        if command == []:
            parser.error("Provide a nonempty test command")
        repo = None if args.chat else repository_root(args.repo)
        with local_server(args):
            workspace = None
            if repo is not None:
                root = create_worktree(repo, project_directory(".local-llm", "worktrees"))
                workspace = Workspace(root, command)
                print(terminal_text(f"Worktree: {root}"), flush=True)
            interactive(args, workspace)
        return 0
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(terminal_text(f"qwen: {error}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
