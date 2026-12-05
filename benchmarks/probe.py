#!/usr/bin/env python3
"""Measure uncached prompt processing and generation on the local server."""

import argparse
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from qwen_assist.agent import NoRedirect, terminal_text


def benchmark(prompt, port, tokens, timeout):
    metrics, _, _ = measure(prompt, port, tokens, timeout)
    return metrics


def measure(prompt, port, tokens, timeout, *, chat=False, progress=None):
    endpoint = "completion"
    body = {"stream": True, "cache_prompt": False, "temperature": 0, "seed": 418,
            "timings_per_token": True}
    if chat:
        endpoint = "v1/chat/completions"
        body.update(model="qwen4", messages=[{"role": "user", "content": prompt}], max_tokens=tokens)
    else:
        body.update(prompt=prompt, n_predict=tokens, ignore_eos=True)
    if progress is not None:
        body.update(return_progress=True, sse_ping_interval=5)

    request = Request(f"http://127.0.0.1:{port}/{endpoint}", json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    opener = build_opener(ProxyHandler({}), NoRedirect())
    started = time.monotonic()
    first_token = None
    timings = None
    stopped = False
    content = []
    finish = None
    last_progress = started
    truncated = False
    try:
        with opener.open(request, timeout=timeout) as stream:
            for raw in stream:
                now = time.monotonic()
                if now - started > timeout:
                    raise TimeoutError("Benchmark request exceeded its time limit")
                if not raw.startswith(b"data: "):
                    continue
                if raw.strip() == b"data: [DONE]":
                    break
                event = json.loads(raw[6:])
                if "error" in event:
                    raise RuntimeError(f"llama-server error: {event['error']}")
                if chat:
                    for choice in event.get("choices", []):
                        finish = choice.get("finish_reason") or finish
                        delta = choice.get("delta", {})
                        if delta.get("content"):
                            content.append(delta["content"])
                        if first_token is None and (delta.get("content") or delta.get("reasoning_content")):
                            first_token = now - started
                    stopped = finish is not None
                else:
                    if first_token is None and event.get("content"):
                        first_token = now - started
                    stopped = bool(event.get("stop")) or stopped
                if progress and now - last_progress >= 15:
                    progress(event.get("prompt_progress"), now - started)
                    last_progress = now
                timings = event.get("timings") or timings
                truncated = truncated or event.get("truncated", False)
    except HTTPError as exc:
        with exc:
            detail = exc.read(512).decode(errors="replace")
        raise RuntimeError(f"llama-server returned HTTP {exc.code}: {detail}") from exc
    if not timings or first_token is None or not stopped:
        raise RuntimeError("The server did not return a complete benchmark with timings")
    if truncated:
        raise RuntimeError("The server truncated the context")
    metrics = {"first_token_seconds": round(first_token, 3),
               "total_seconds": round(time.monotonic() - started, 3), "timings": timings}
    return metrics, "".join(content), finish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt_file", type=Path, help="Use the same UTF-8 prompt file for all comparisons")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.tokens <= 4096 or not 1 <= args.timeout <= 3600:
        parser.error("Invalid port, generation budget, or timeout")
    try:
        with args.prompt_file.open(encoding="utf-8") as source:
            prompt = source.read(500_001)
        if not prompt.strip() or len(prompt) > 500_000:
            raise ValueError("Use a nonempty prompt file up to 500,000 characters")
        print(json.dumps(benchmark(prompt, args.port, args.tokens, args.timeout), indent=2))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(terminal_text(f"qwen-benchmark: {exc}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
