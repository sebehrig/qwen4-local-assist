"""Run the Codex terminal with a managed loopback Qwen server."""

from argparse import ArgumentParser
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
from .inference import DEFAULT_CONTEXT, add_engine_options, configure_engine
from .responses_bridge import responses_bridge
from .runtime import cached_projector
from .session import local_server


@contextmanager
def model_catalog(*, vision, context=DEFAULT_CONTEXT):
    source = Path(__file__).with_name("qwen_codex_models.json")
    if not vision and context == DEFAULT_CONTEXT:
        yield source
        return
    catalog = json.loads(source.read_text())
    model = catalog["models"][0]
    model.update(context_window=context, max_context_window=context)
    if vision:
        model["input_modalities"].append("image")
    with tempfile.TemporaryDirectory(prefix="qwen-catalog-") as directory:
        path = Path(directory) / source.name
        path.write_text(json.dumps(catalog))
        yield path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["cloud-status"]:
        return cloud_status(argv[1:])
    parser = ArgumentParser(prog="qwen-codex", add_help=False, allow_abbrev=False)
    add_engine_options(parser)
    parser.add_argument("--launcher-help", action="help", help="Show local Qwen launcher options")
    args, argv = parser.parse_known_args(argv)
    args.port = 8080
    args.context = None
    args.model_file = None
    informational = (
        any(arg in ("-h", "--help", "-V", "--version") for arg in argv)
        or argv[:1] == ["mcp"]
    )
    env = os.environ.copy()
    for key in ("NO_PROXY", "no_proxy"):
        bypass = env.get(key, "")
        env[key] = ",".join(filter(None, (bypass, "127.0.0.1")))
    try:
        args.projector = None
        if not informational:
            backend = "vulkan" if any(Path("/dev/dri").glob("renderD*")) else "cpu"
            configure_engine(args, llama_backend=backend)
            if args.engine == "llama.cpp":
                args.projector = cached_projector()
        vision = args.projector is not None
        server = nullcontext() if informational else local_server(args)
        bridge = nullcontext() if informational else responses_bridge(args.port, vision=vision)
        with server, bridge as endpoint, model_catalog(vision=vision, context=args.context or DEFAULT_CONTEXT) as catalog:
            command = ["codex", "--profile", "qwen", "-c", f"model_catalog_json={json.dumps(str(catalog))}"]
            if endpoint:
                command.extend((
                    "-c", f"model_providers.local_qwen.base_url={json.dumps(endpoint)}",
                    "-c", "features.apps=false",
                ))
                if args.context and args.context != DEFAULT_CONTEXT:
                    command.extend(("-c", f"model_context_window={args.context}"))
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
