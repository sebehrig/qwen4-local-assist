"""Translate Codex's Responses tool namespaces for the local inference server."""

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from .agent import NoRedirect
from .cloud_status import MAX_BRIEF, record_status


MAX_BODY = 16 * 1024 * 1024
CLOUD_NAMESPACE = "mcp__cloud_codex"


def check_images(payload, *, vision):
    items = payload.get("input")
    if not isinstance(items, list):
        return
    for item in items:
        parts = item.get("content")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if part.get("type") != "input_image":
                continue
            if not vision:
                raise ValueError("Vision is disabled. Install the projector with "
                                 "python3 -m qwen_assist.runtime setup-vision and launch qwen-codex --engine llama.cpp.")
            if not str(part.get("image_url", "")).startswith("data:image/"):
                raise ValueError("Attach a local image file to Qwen.")


def flat_name(namespace, name):
    qualified = f"{namespace}__{name}"
    if len(qualified) <= 64:
        return qualified
    digest = hashlib.sha256(qualified.encode()).hexdigest()[:16]
    return f"{qualified[:46]}__{digest}"


def flatten_request(payload):
    names = {}
    tools = []
    items = []
    discovered = []
    for item in payload.get("input", []) if isinstance(payload.get("input"), list) else []:
        if item.get("type") == "additional_tools":
            discovered.extend(item.get("tools", []))
            continue
        if item.get("type") == "function_call" and item.get("namespace"):
            item = dict(item)
            item["name"] = flat_name(item.pop("namespace"), item["name"])
        items.append(item)
    if isinstance(payload.get("input"), list):
        payload["input"] = items

    for tool in [*payload.get("tools", []), *discovered]:
        name = tool.get("name", "")
        if tool.get("type") != "namespace":
            if not name.startswith("mcp__") or name.startswith(CLOUD_NAMESPACE + "__"):
                tools.append(tool)
            continue
        namespace = name
        if namespace.startswith("mcp__") and namespace != CLOUD_NAMESPACE:
            continue
        for function in tool.get("tools", []):
            if function.get("type") != "function":
                continue
            qualified = flat_name(namespace, function["name"])
            if qualified not in names:
                tools.append({**function, "name": qualified})
                names[qualified] = (namespace, function["name"])
    if tools or "tools" in payload:
        payload["tools"] = tools
    return names


def restore_calls(event, names):
    if isinstance(event, list):
        for item in event:
            restore_calls(item, names)
    elif isinstance(event, dict):
        if event.get("type") == "function_call" and event.get("name") in names:
            event["namespace"], event["name"] = names[event["name"]]
        for key in ("item", "response", "output"):
            if key in event:
                restore_calls(event[key], names)


def show_cloud_proposals(output, seen):
    for item in output:
        if (item.get("type") != "function_call" or item.get("namespace") != CLOUD_NAMESPACE
                or item.get("name") != "consult"):
            continue
        try:
            brief = json.loads(item["arguments"])["brief"]
            if isinstance(brief, str) and 0 < len(brief) <= MAX_BRIEF and brief not in seen:
                record_status(brief, "proposed")
                seen.add(brief)
        except (KeyError, OSError, TypeError, ValueError):
            continue


class ResponsesHandler(BaseHTTPRequestHandler):
    def log_message(self, _format, *_args):
        pass

    def do_GET(self):
        if self.path not in ("/health", "/v1/models"):
            self.send_error(404)
            return
        self.forward()

    def do_POST(self):
        if self.path != "/v1/responses":
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                self.send_error(413)
                return
            payload = json.loads(self.rfile.read(size))
            check_images(payload, vision=self.server.vision)
            names = flatten_request(payload)
        except (AttributeError, KeyError, TypeError, json.JSONDecodeError):
            self.send_error(400, "Invalid Responses request")
            return
        except ValueError as error:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": str(error), "type": "invalid_request_error"}}).encode())
            return
        self.forward(json.dumps(payload).encode(), names)

    def forward(self, body=None, names=None):
        request = Request(self.server.upstream + self.path, data=body,
                          headers={"Content-Type": "application/json"})
        try:
            response = self.server.opener.open(request, timeout=300)
        except HTTPError as error:
            response = error
        except (URLError, OSError):
            self.send_error(502, "Cannot reach the local inference server")
            return

        with response:
            content_type = response.headers.get("Content-Type", "application/json")
            self.send_response(response.code)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            try:
                if content_type.startswith("text/event-stream"):
                    proposals = set()
                    for line in response:
                        if names and line.startswith(b"data: {"):
                            event = json.loads(line[6:])
                            restore_calls(event, names)
                            if event.get("type") == "response.output_item.done":
                                show_cloud_proposals([event["item"]], proposals)
                            elif event.get("type") == "response.completed":
                                show_cloud_proposals(event["response"].get("output", []), proposals)
                            line = b"data: " + json.dumps(event).encode() + b"\n"
                        self.wfile.write(line)
                else:
                    data = response.read(MAX_BODY)
                    if names and response.code == 200:
                        result = json.loads(data)
                        restore_calls(result, names)
                        show_cloud_proposals(result.get("output", []), set())
                        data = json.dumps(result).encode()
                    self.wfile.write(data)
            except (OSError, ValueError):
                self.close_connection = True


@contextmanager
def responses_bridge(upstream_port, *, vision=False, listen_port=0):
    with ThreadingHTTPServer(("127.0.0.1", listen_port), ResponsesHandler) as bridge:
        bridge.upstream = f"http://127.0.0.1:{upstream_port}"
        bridge.vision = vision
        bridge.opener = build_opener(ProxyHandler({}), NoRedirect())
        thread = Thread(target=bridge.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{bridge.server_port}/v1"
        finally:
            bridge.shutdown()
            thread.join()
