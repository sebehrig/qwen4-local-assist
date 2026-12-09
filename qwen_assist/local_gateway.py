"""Keep a local Responses endpoint available to direct Codex Qwen profiles."""

from argparse import ArgumentParser
from pathlib import Path
import signal
from threading import Event

from .inference import add_engine_options, configure_engine
from .responses_bridge import responses_bridge
from .runtime import cached_projector
from .session import local_server


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_engine_options(parser)
    args = parser.parse_args(argv)
    args.port = 18080
    args.context = None
    args.model_file = None
    backend = "vulkan" if any(Path("/dev/dri").glob("renderD*")) else "cpu"
    try:
        configure_engine(args, llama_backend=backend)
    except ValueError as error:
        parser.error(str(error))
    args.projector = cached_projector() if args.engine == "llama.cpp" else None
    stopping = Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    with local_server(args), responses_bridge(args.port, vision=args.projector is not None, listen_port=8080):
        print("Qwen gateway ready at http://127.0.0.1:8080/v1", flush=True)
        stopping.wait()


if __name__ == "__main__":
    main()
