"""Run one explicitly authorized Codex job in the selected workspace."""

import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import tempfile
import time

from .workspace import PRIVATE_NAMES, protected_paths


_MAX_EVENTS = 8 * 1024 * 1024
_MAX_SUMMARY = 8000
_HOST_ENV = {
    "CODEX_HOME", "DBUS_SESSION_BUS_ADDRESS", "HOME", "LANG", "LC_ALL",
    "LC_CTYPE", "LOGNAME", "PATH", "SHELL", "TERM", "USER", "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_RUNTIME_DIR", "XDG_STATE_HOME",
}


def worker_overrides(workspace: Path, writable: bool, *, brief_only: bool = False) -> list[str]:
    access = "write" if writable else "read"
    # Keep the whole TOML table in one override. Some paths contain dots.
    workspace_key = json.dumps(str(workspace), ensure_ascii=False).replace("\x7f", "\\u007f")
    denied = set(PRIVATE_NAMES) | {".env"}
    for path in protected_paths(workspace):
        relative = path.relative_to(workspace).as_posix()
        if any(character in relative for character in "*?[{\\"):
            raise ValueError("Cannot safely express a protected workspace path in the Codex sandbox")
        denied.add(relative)
        if len(denied) > 200:
            raise ValueError("Too many protected workspace paths for one Codex run")
    deny_rules = ", ".join(f"{json.dumps(path, ensure_ascii=False)} = \"deny\"" for path in sorted(denied))
    permissions = (
        'permissions={ local_worker = { filesystem = { '
        '":root" = "deny", ":minimal" = "read", '
        '":tmpdir" = "deny", ":slash_tmp" = "deny", '
        '":workspace_roots" = { "." = "' + access + '", ' + deny_rules + ' } }, '
        'network = { enabled = false } } }'
    )
    overrides = [
        'default_permissions="local_worker"',
        permissions,
        'projects={ ' + workspace_key + ' = { trust_level = "untrusted" } }',
        'model_provider="openai"',
        'web_search="disabled"',
        'allow_login_shell=false',
        'shell_environment_policy.inherit="core"',
        'shell_environment_policy.ignore_default_excludes=false',
        'shell_environment_policy.include_only=["PATH","LANG","LC_*","TERM"]',
        'features.hooks=false',
        'features.plugins=false',
        'features.browser_use=false',
        'features.in_app_browser=false',
        'features.multi_agent=false',
        'features.multi_agent_v2=false',
        'skills.include_instructions=false',
        'features.skip_host_skill_discovery=true',
    ]
    if brief_only:
        overrides.extend(('forced_login_method="chatgpt"', "features.memories=false"))
    return overrides


def _arguments(
    executable: str, workspace: Path, writable: bool, *, brief_only: bool = False, model: str | None = None,
) -> list[str]:
    command = [
        executable, "-a", "never", "exec", "--ignore-user-config", "--ephemeral",
        "--strict-config", "--json", "--color", "never", "-C", str(workspace),
    ]
    if brief_only:
        command.append("--skip-git-repo-check")
    if model is not None:
        command.append(f"--model={model}")
    for override in worker_overrides(workspace, writable, brief_only=brief_only):
        command.extend(("-c", override))
    command.append("-")
    return command


def _result(status: str, summary: str, thread_id: str | None = None) -> dict:
    return {"status": status, "summary": summary, "thread_id": thread_id}


def _read_events(process: subprocess.Popen, deadline: float) -> tuple[bytes, bytes]:
    outputs = {"stdout": bytearray(), "stderr": bytearray()}
    with selectors.DefaultSelector() as selector:
        for name, stream in (("stdout", process.stdout), ("stderr", process.stderr)):
            selector.register(stream, selectors.EVENT_READ, name)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            for entry, _ in selector.select(remaining):
                chunk = os.read(entry.fd, 65536)
                if not chunk:
                    selector.unregister(entry.fd)
                    continue
                output = outputs[entry.data]
                output.extend(chunk)
                if entry.data == "stderr":
                    del output[:-8192]
                elif len(output) > _MAX_EVENTS:
                    raise ValueError("Codex event output exceeded the limit.")
    return bytes(outputs["stdout"]), bytes(outputs["stderr"])


def _parse_events(output: bytes, stderr: bytes, exit_code: int) -> dict:
    completed = False
    failed = False
    summary = ""
    thread_id = None
    for raw_line in output.splitlines():
        try:
            event = json.loads(raw_line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(event, dict):
            continue
        event_type = event.get("type")
        if event_type == "thread.started" and isinstance(event.get("thread_id"), str):
            thread_id = event["thread_id"][:100]
        elif event_type == "turn.completed":
            completed = True
        elif event_type == "turn.failed":
            failed = True
        elif event_type == "item.completed":
            item = event.get("item")
            if isinstance(item, dict) and item.get("type") == "agent_message":
                if isinstance(item.get("text"), str):
                    summary = item["text"][:_MAX_SUMMARY]
    if exit_code == 0 and completed and not failed and summary.strip():
        return _result("ok", summary, thread_id)

    # Keep diagnostics out of the parent model's tool context. They can contain
    # paths, credentials, or excerpts from tool output.
    diagnostics = stderr.lower()
    if any(hint in diagnostics for hint in (b"not logged in", b"login required", b"authentication")):
        reason = "Check your Codex CLI sign-in."
    elif any(hint in diagnostics for hint in (b"bubblewrap", b"sandbox", b"permission profile")):
        reason = "Check that Codex can start its restricted sandbox on the host."
    elif any(hint in diagnostics for hint in (b"connect", b"network", b"resolve host")):
        reason = "Check the host connection to Codex."
    else:
        reason = "Check the Codex CLI version, sign-in, and host connection."
    return _result("error", f"Codex did not return a completed result (exit {exit_code}). {reason}", thread_id)


def _terminate(process: subprocess.Popen) -> None:
    # A worker command may still hold an output pipe after Codex exits.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def delegate(
    workspace: Path,
    *,
    task: str,
    acceptance: str,
    paths: list[str],
    writable: bool,
    executable: str = "codex",
    timeout: float = 300,
    brief_only: bool = False,
    model: str | None = None,
) -> dict:
    """Return a short Codex result. The caller owns consent and workspace setup."""
    if brief_only and (writable or paths or any(workspace.iterdir())):
        raise ValueError("A brief-only Codex handoff needs an empty read-only workspace")
    host_env = {name: os.environ[name] for name in _HOST_ENV if name in os.environ}
    if brief_only:
        codex_home = Path(host_env.get("CODEX_HOME") or Path.home() / ".codex").expanduser().resolve()
        for name in ("AGENTS.override.md", "AGENTS.md"):
            path = codex_home / name
            if path.is_file() and path.stat().st_size:
                raise ValueError("Codex would load global instructions. Use a separate CODEX_HOME for reviewed briefs.")
        host_env["CODEX_HOME"] = str(codex_home)
    path = host_env.get("PATH", os.defpath)
    host_env["PATH"] = os.pathsep.join(part for part in path.split(os.pathsep) if os.path.isabs(part))
    binary = shutil.which(executable, path=host_env["PATH"])
    if binary is None:
        return _result("error", "Codex CLI executable is unavailable.")

    workspace = workspace.resolve()
    request = json.dumps(
        {"task": task, "acceptance_criteria": acceptance, "relevant_paths": paths},
        ensure_ascii=False,
    )
    mode = "Edit files only inside this workspace." if writable else "Inspect files and report findings."
    if brief_only:
        instructions = (
            "Answer the approved brief below using the evidence it supplies. The workspace is empty. "
            "Give concise findings or recommendations. If an important fact is missing, identify it or state "
            "your assumption. Do not request a checkout or source archive."
        )
    else:
        instructions = (
            "Complete this delegated coding task in the current Git workspace. "
            f"{mode} Use the relevant paths as pointers. "
            "Report the outcome, changes, and checks performed in a concise final message."
        )
    prompt = (instructions + "\n\n" + request).encode()
    deadline = time.monotonic() + timeout
    try:
        with tempfile.TemporaryFile() as prompt_file:
            prompt_file.write(prompt)
            prompt_file.seek(0)
            with subprocess.Popen(
                _arguments(os.path.abspath(binary), workspace, writable, brief_only=brief_only, model=model),
                cwd=workspace,
                env=host_env,
                stdin=prompt_file,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            ) as process:
                try:
                    events, diagnostics = _read_events(process, deadline)
                    exit_code = process.wait(timeout=max(0, deadline - time.monotonic()))
                finally:
                    _terminate(process)
    except (TimeoutError, subprocess.TimeoutExpired):
        return _result("timeout", "Codex exceeded its time limit. Check the worktree for partial changes.")
    except ValueError as error:
        return _result("error", str(error))
    except OSError:
        return _result("error", "Codex could not start or communicate with its worker.")
    return _parse_events(events, diagnostics, exit_code)
