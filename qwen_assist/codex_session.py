"""Run the Codex terminal with a managed loopback Qwen server."""

from argparse import Namespace
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

from .agent import terminal_text
from .cloud_status import main as cloud_status
from .responses_bridge import responses_bridge
from .runtime import cached_projector
from .session import local_server


@contextmanager
def model_catalog(*, vision):
    source = Path(__file__).with_name("qwen_codex_models.json")
    if not vision:
        yield source
        return
    catalog = json.loads(source.read_text())
    catalog["models"][0]["input_modalities"].append("image")
    with tempfile.TemporaryDirectory(prefix="qwen-catalog-") as directory:
        path = Path(directory) / source.name
        path.write_text(json.dumps(catalog))
        yield path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["cloud-status"]:
        return cloud_status(argv[1:])
    informational = (
        any(arg in ("-h", "--help", "-V", "--version") for arg in argv)
        or argv[:1] == ["mcp"]
    )
    backend = "vulkan" if any(Path("/dev/dri").glob("renderD*")) else "cpu"
    projector = None if informational else cached_projector()
    server = nullcontext() if informational else local_server(
        Namespace(port=8080, backend=backend, context=32768, model_file=None, projector=projector)
    )
    bridge = nullcontext() if informational else responses_bridge(8080, vision=projector is not None)
    env = os.environ.copy()
    for key in ("NO_PROXY", "no_proxy"):
        bypass = env.get(key, "")
        env[key] = ",".join(filter(None, (bypass, "127.0.0.1")))
    try:
        with server, bridge as endpoint, model_catalog(vision=projector is not None) as catalog:
            command = ["codex", "--profile", "qwen", "-c", f"model_catalog_json={json.dumps(str(catalog))}"]
            if endpoint:
                command.extend((
                    "-c", f"model_providers.local_qwen.base_url={json.dumps(endpoint)}",
                    "-c", "features.apps=false",
                ))
            with subprocess.Popen([*command, *argv], env=env) as codex:
                try:
                    while True:
                        try:
                            return codex.wait()
                        except KeyboardInterrupt:
                            # The foreground Codex terminal also receives Ctrl+C and handles cancellation.
                            continue
                finally:
                    if codex.poll() is None:
                        codex.terminate()
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(terminal_text(f"qwen: {error}"), file=sys.stderr)
        return 1


def close_terminal(signum, _frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGHUP, close_terminal)
    signal.signal(signal.SIGTERM, close_terminal)
    raise SystemExit(main())
