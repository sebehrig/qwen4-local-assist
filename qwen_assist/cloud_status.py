"""Private local status for the latest cloud Codex consultation."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from uuid import uuid4

from .agent import terminal_text
from .runtime import project_directory


TERMINAL_STATES = {"completed", "failed", "cancelled"}
MAX_BRIEF = 8_000


def status_directory():
    return project_directory(".local-llm", "cloud-status")


def read_status(directory):
    try:
        return json.loads((directory / "latest.json").read_text())
    except FileNotFoundError:
        return None


def record_status(brief, phase, *, call_id=None, started=None):
    directory = status_directory()
    now = time.time()
    with (directory / "status.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = read_status(directory)
        if call_id is not None and (previous is None or previous["id"] != call_id):
            return None
        if call_id is None and phase == "proposed" and previous and previous["brief"] == brief:
            if previous["phase"] == "proposed" and now - previous["started"] < 300:
                return previous["id"]
        record = {"id": call_id or uuid4().hex, "brief": brief, "phase": phase,
                  "started": now if started is None else started, "updated": now,
                  "worker_pid": os.getpid()}
        with tempfile.TemporaryDirectory(prefix="update-", dir=directory) as staging:
            path = Path(staging) / "latest.json"
            with open(path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
                json.dump(record, stream)
            path.replace(directory / "latest.json")
        return record["id"]


def describe(record, now):
    phase = record["phase"]
    if phase == "proposed":
        return "Cloud Codex brief proposed. Nothing has been sent. Review it in the main terminal."
    until = record["updated"] if phase in TERMINAL_STATES else now
    elapsed = max(0, round(until - record["started"]))
    if phase not in TERMINAL_STATES:
        try:
            os.kill(record["worker_pid"], 0)
        except ProcessLookupError:
            return f"Cloud Codex · worker exited without reporting a result · {elapsed}s since approval"
    message = f"Cloud Codex · {phase} · {elapsed}s elapsed"
    if phase not in TERMINAL_STATES:
        quiet = max(0, round(now - record["updated"]))
        message += f" · last update {quiet}s ago"
    return message


def main(argv=None):
    parser = argparse.ArgumentParser(prog="qwen cloud-status", description=__doc__)
    parser.add_argument("--once", action="store_true", help="Print the current status and exit")
    args = parser.parse_args(argv)
    tty = sys.stdout.isatty() and not args.once
    previous_id = previous_update = None
    directory = status_directory()
    try:
        while True:
            record = read_status(directory)
            if record is None:
                if previous_update is None:
                    print("Waiting for a cloud Codex consultation …", flush=True)
                    previous_update = 0
            else:
                if record["id"] != previous_id:
                    if tty and previous_id is not None:
                        print()
                    label = "Proposed brief" if record["phase"] == "proposed" else "Approved brief"
                    print(f"{label}\n\n{terminal_text(record['brief'])}\n", flush=True)
                    previous_id = record["id"]
                running = record["phase"] not in TERMINAL_STATES | {"proposed"}
                if (tty and running) or record["updated"] != previous_update:
                    end = "\r" if tty else "\n"
                    prefix = "\033[2K" if tty else ""
                    print(prefix + describe(record, time.time()), end=end, flush=True)
                    previous_update = record["updated"]
            if args.once:
                return 0
            time.sleep(1)
    except KeyboardInterrupt:
        if tty:
            print()
        return 0
