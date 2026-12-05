"""Expose a reviewed, brief-only Codex App Server turn as a stdio MCP tool."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
from unicodedata import category

from .codex_worker import _HOST_ENV, _terminate, worker_overrides
from .agent import terminal_text
from .cloud_status import MAX_BRIEF, record_status


MAX_LINE = 1024 * 1024
TOOL = {
    "name": "consult",
    "description": "Ask cloud Codex for advice using a self-contained brief. The workspace is empty.",
    "inputSchema": {
        "type": "object",
        "properties": {"brief": {"type": "string", "minLength": 1, "maxLength": MAX_BRIEF}},
        "required": ["brief"],
        "additionalProperties": False,
    },
}


def send(stream, message):
    print(json.dumps({"jsonrpc": "2.0", **message}), file=stream, flush=True)


def receive(stream):
    line = stream.readline(MAX_LINE + 1)
    if not line:
        raise EOFError
    if len(line) > MAX_LINE:
        raise ValueError("JSON-RPC message exceeded the size limit")
    message = json.loads(line)
    if not isinstance(message, dict):
        raise ValueError("Expected a JSON-RPC object")
    return message


def app_request(process, request_id, method, params, *, notifications=None):
    send(process.stdin, {"id": request_id, "method": method, "params": params})
    while True:
        event = receive(process.stdout)
        if "method" in event and "id" in event:
            deny_request(process, event)
        elif event.get("id") == request_id:
            if "error" in event:
                raise RuntimeError(f"Codex rejected {method}")
            return event["result"]
        elif notifications is not None and event.get("method") in ("item/completed", "turn/completed"):
            notifications.append(event)


def deny_request(process, event):
    send(process.stdin, {"id": event["id"], "error": {
        "code": -32601, "message": "Interactive requests are unavailable in this worker",
    }})


def app_turn(process, workspace, brief, *, progress=None):
    progress = progress or (lambda _phase: None)
    progress("Starting hosted session")
    app_request(process, 1, "initialize", {"clientInfo": {"name": "qwen-cloud-mcp", "version": "1"}})
    send(process.stdin, {"method": "initialized"})
    started = app_request(process, 2, "thread/start", {
        "cwd": str(workspace), "ephemeral": True, "modelProvider": "openai", "approvalPolicy": "never",
        "developerInstructions": "Answer the supplied brief concisely from the given evidence.",
    })
    thread_id = started["thread"]["id"]
    pending = []
    progress("Submitting approved brief")
    started = app_request(process, 3, "turn/start", {
        "threadId": thread_id, "input": [{"type": "text", "text": brief, "text_elements": []}],
    }, notifications=pending)
    turn_id = started["turn"]["id"]
    progress("Hosted turn running")
    answer = ""
    last_output = 0.0
    while True:
        event = pending.pop(0) if pending else receive(process.stdout)
        if "id" in event and "method" in event:
            deny_request(process, event)
            continue
        params = event.get("params", {})
        if params.get("threadId") != thread_id:
            continue
        if event.get("method") == "item/agentMessage/delta" and params.get("turnId") == turn_id:
            now = time.monotonic()
            if now - last_output >= 3:
                progress("Receiving Codex response")
                last_output = now
        if event.get("method") == "item/completed" and params.get("turnId") == turn_id:
            item = params["item"]
            if item.get("type") == "agentMessage":
                answer = item["text"][:MAX_BRIEF]
        if event.get("method") == "turn/completed" and params["turn"]["id"] == turn_id:
            if params["turn"]["status"] != "completed" or not answer.strip():
                raise RuntimeError("Codex did not return a completed answer")
            return answer


def timed_out(_signum, _frame):
    raise TimeoutError("Codex exceeded its five-minute time limit")


def consult(brief, *, progress=None):
    env = {name: os.environ[name] for name in _HOST_ENV if name in os.environ}
    home = Path(env.get("CODEX_HOME") or Path.home() / ".codex").expanduser().resolve()
    if any(path.is_file() and path.stat().st_size for path in
           (home / "AGENTS.md", home / "AGENTS.override.md")):
        raise ValueError("Global Codex instructions would enter the brief-only session")
    env["CODEX_HOME"] = str(home)
    env["PATH"] = os.pathsep.join(path for path in env.get("PATH", os.defpath).split(os.pathsep)
                                 if os.path.isabs(path))
    config_path = home / "config.toml"
    config = tomllib.loads(config_path.read_text()) if config_path.is_file() else {}
    mcp = ", ".join(f"{json.dumps(name)} = {{ enabled = false }}" for name in config.get("mcp_servers", {}))
    with tempfile.TemporaryDirectory(prefix="qwen-app-server-") as directory:
        workspace = Path(directory)
        command = ["codex", "app-server", "--listen", "stdio://"]
        overrides = worker_overrides(workspace, False, brief_only=True)
        overrides.extend(("features.apps=false", "mcp_servers={ " + mcp + " }"))
        for override in overrides:
            command.extend(("-c", override))
        with subprocess.Popen(command, cwd=workspace, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, encoding="utf-8", start_new_session=True) as process:
            previous = signal.signal(signal.SIGALRM, timed_out)
            signal.alarm(300)
            try:
                return app_turn(process, workspace, brief, progress=progress)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous)
                _terminate(process)


def dispatch(method, params):
    if method == "initialize":
        versions = ("2025-11-25", "2025-06-18", "2025-03-26")
        requested = params.get("protocolVersion")
        return {"protocolVersion": requested if requested in versions else versions[0],
                "serverInfo": {"name": "cloud_codex", "version": "1"}, "capabilities": {"tools": {}}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [TOOL]}
    if method == "tools/call" and params.get("name") == TOOL["name"]:
        arguments = params.get("arguments") or {}
        brief = arguments.get("brief") if isinstance(arguments, dict) else None
        if (not isinstance(brief, str) or not brief.strip() or len(brief) > MAX_BRIEF
                or terminal_text(brief) != brief or any(category(character) == "Cf" for character in brief)):
            return {"isError": True, "content": [{"type": "text", "text": "Supply a plain-text brief of 1–8,000 characters."}]}
        started = time.time()
        call_id = record_status(brief, "Approved · preparing worker", started=started)

        def progress(phase):
            record_status(brief, phase, call_id=call_id, started=started)

        try:
            answer = consult(brief, progress=progress)
            progress("completed")
            return {"content": [{"type": "text", "text": answer}]}
        except TimeoutError:
            error = "Codex exceeded its five-minute time limit."
        except (KeyboardInterrupt, SystemExit):
            progress("cancelled")
            raise
        except (EOFError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            error = "Codex consultation failed. Check the CLI's sign-in and local configuration."
        progress("failed")
        return {"isError": True, "content": [{"type": "text", "text": error}]}
    raise LookupError


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        try:
            request = receive(sys.stdin)
        except EOFError:
            return
        except ValueError:
            send(sys.stdout, {"id": None, "error": {"code": -32700, "message": "Invalid JSON-RPC message"}})
            continue
        if "id" not in request:
            continue
        try:
            result = {"result": dispatch(request.get("method"), request.get("params") or {})}
        except LookupError:
            result = {"error": {"code": -32601, "message": "Method or tool unavailable"}}
        except AttributeError:
            result = {"error": {"code": -32602, "message": "Invalid parameters"}}
        send(sys.stdout, {"id": request["id"], **result})


if __name__ == "__main__":
    main()
