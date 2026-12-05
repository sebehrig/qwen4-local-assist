"""Keep a local Responses endpoint available to direct Codex Qwen profiles."""

from argparse import Namespace
from pathlib import Path
import signal
from threading import Event

from .responses_bridge import responses_bridge
from .runtime import cached_projector
from .session import local_server


def main():
    stopping = Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    projector = cached_projector()
    backend = "vulkan" if any(Path("/dev/dri").glob("renderD*")) else "cpu"
    args = Namespace(port=18080, backend=backend, context=32768, model_file=None, projector=projector)
    with local_server(args), responses_bridge(args.port, vision=projector is not None, listen_port=8080):
        print("Qwen gateway ready at http://127.0.0.1:8080/v1", flush=True)
        stopping.wait()


if __name__ == "__main__":
    main()
