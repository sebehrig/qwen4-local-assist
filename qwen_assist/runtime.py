"""Install and run the local Qwen4 inference server on Linux x86-64."""

import argparse
import hashlib
import os
import platform
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_VERSION = "b12973"
RELEASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_VERSION}"
# Published at https://github.com/ggml-org/llama.cpp/releases/expanded_assets/b12973
RELEASES = {
    "cpu": (
        f"llama-{RUNTIME_VERSION}-bin-ubuntu-x64.tar.gz",
        "ab43171d0d7abe93d89c5eb87f4e0979ed1f576a151e60ffda3562d6fd347b04",
    ),
    "vulkan": (
        f"llama-{RUNTIME_VERSION}-bin-ubuntu-vulkan-x64.tar.gz",
        "aadbc4fdc0ea7fea4ed613768fa225f8fe2742b6d85c3cfb8363a8748b2297fa",
    ),
}
MODEL_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
MODEL_ALIAS = "qwen4"
QUANTS = ("UD-IQ4_XS", "UD-IQ3_XXS")
PROJECTOR_NAME = "mmproj-F16.gguf"
PROJECTOR_REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
PROJECTOR_SHA256 = "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6"


def project_directory(*parts):
    directory = PROJECT_ROOT
    for part in parts:
        directory = directory / part
        if directory.is_symlink():
            raise RuntimeError(f"Expected a project-local directory at {directory}")
        directory.mkdir(mode=0o700, exist_ok=True)
    return directory


def runtime_directory(backend):
    return PROJECT_ROOT / ".local-llm" / "runtimes" / f"llama-{RUNTIME_VERSION}-{backend}"


def find_server(runtime):
    resolved_runtime = runtime.resolve()
    if not resolved_runtime.is_relative_to(PROJECT_ROOT):
        raise RuntimeError(f"Runtime path leaves the workspace: {runtime}")
    servers = [
        path for path in runtime.rglob("llama-server")
        if path.is_file() and os.access(path, os.X_OK)
        and path.resolve().is_relative_to(resolved_runtime)
    ]
    if len(servers) != 1:
        raise RuntimeError(f"Expected one executable llama-server under {runtime}")
    return servers[0]


def download_verified(url, destination, expected_sha256, *, description):
    digest = hashlib.sha256()
    with urlopen(url, timeout=60) as response, destination.open("wb") as archive:
        while chunk := response.read(1024 * 1024):
            archive.write(chunk)
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise RuntimeError(f"The {description} failed SHA-256 verification")


def download_archive(url, destination, expected_sha256):
    download_verified(url, destination, expected_sha256, description="llama.cpp release archive")


def cached_projector():
    path = PROJECT_ROOT / ".local-llm" / "models" / "qwen4-35b-a3b" / PROJECTOR_NAME
    return path if path.is_file() else None


def install_projector():
    existing = cached_projector()
    if existing is not None:
        return existing
    cache = project_directory(".local-llm", "models", "qwen4-35b-a3b")
    destination = cache / PROJECTOR_NAME
    print("Downloading the Qwen4 vision projector (899 MB) …", flush=True)
    with tempfile.TemporaryDirectory(prefix="vision-", dir=cache) as directory:
        staged = Path(directory) / PROJECTOR_NAME
        url = f"https://huggingface.co/{MODEL_REPO}/resolve/{PROJECTOR_REVISION}/{PROJECTOR_NAME}"
        download_verified(url, staged, PROJECTOR_SHA256, description="Qwen4 vision projector")
        staged.replace(destination)
    return destination


def install_runtime(backend):
    if sys.platform != "linux" or platform.machine() not in {"x86_64", "amd64"}:
        raise RuntimeError("This installer requires Linux x86-64. Use serve --server for an existing build.")

    destination = runtime_directory(backend)
    parent = project_directory(".local-llm", "runtimes")
    if destination.exists():
        return find_server(destination)

    archive_name, sha256 = RELEASES[backend]
    print(f"Downloading llama.cpp {RUNTIME_VERSION} ({backend})", flush=True)
    with tempfile.TemporaryDirectory(prefix="install-", dir=parent) as temporary:
        staging = Path(temporary)
        archive = staging / archive_name
        download_archive(f"{RELEASE_URL}/{archive_name}", archive, sha256)
        extracted = staging / "runtime"
        extracted.mkdir()
        with tarfile.open(archive, mode="r:gz") as release:
            release.extractall(extracted, filter="data")
        find_server(extracted)
        try:
            extracted.rename(destination)
        except OSError:
            # A concurrent setup may already have published this same release.
            if not destination.is_dir():
                raise
    return find_server(destination)


def server_arguments(server, *, backend, context, quant, port, gpu_layers=None, model=None, projector=None,
                     reasoning="low", mtp_draft_tokens=0, threads=None, threads_batch=None):
    if backend == "cpu":
        if gpu_layers is not None:
            raise ValueError("--gpu-layers applies only to the Vulkan backend")
        device_flags = ["--device", "none"]
    else:
        device_flags = ["--gpu-layers", str(10 if gpu_layers is None else gpu_layers)]

    model_flags = ["--hf-repo", f"{MODEL_REPO}:{quant}"]
    if model is not None:
        # Preserve shard names when using the symlinks in a Hugging Face snapshot.
        model = model.expanduser().absolute()
        if model.suffix != ".gguf" or not model.is_file():
            raise ValueError("--model must point to an existing GGUF file")
        model_flags = ["--model", str(model)]
    vision_flags = ["--no-mmproj"]
    if projector is not None:
        projector = projector.expanduser().absolute()
        if projector.suffix != ".gguf" or not projector.is_file():
            raise ValueError("The vision projector must be an existing GGUF file")
        vision_flags = ["--mmproj", str(projector), "--no-mmproj-offload"]

    reasoning_flags = ["--reasoning", "off"] if reasoning == "off" else ["--reasoning-effort", reasoning]
    speculative_flags = ["--spec-type", "none"]
    if mtp_draft_tokens:
        speculative_flags = ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp_draft_tokens)]

    thread_flags = []
    if threads is not None:
        thread_flags.extend(["--threads", str(threads)])
    if threads_batch is not None:
        thread_flags.extend(["--threads-batch", str(threads_batch)])

    return [
        str(server), *model_flags, *device_flags, *thread_flags,
        "--host", "127.0.0.1", "--port", str(port), "--cors-origins", "localhost",
        "--alias", MODEL_ALIAS,
        "--ctx-size", str(context), "--parallel", "1",
        "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        *vision_flags, "--cache-ram", "0", "--ctx-checkpoints", "2",
        "--jinja", *reasoning_flags, *speculative_flags,
        "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0",
    ]


def server_environment():
    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith("LLAMA_ARG_")
        and key not in {"HF_TOKEN", "HF_ENDPOINT", "MODEL_ENDPOINT", "LLAMA_API_KEY"}
    }
    environment["LLAMA_CACHE"] = str(project_directory(".local-llm", "models"))
    return environment


def serve(args):
    if args.server is None:
        runtime = runtime_directory(args.backend)
        if not runtime.exists():
            raise RuntimeError(f"Run python3 -m qwen_assist.runtime setup --backend {args.backend} first")
        server = find_server(runtime)
    else:
        server = args.server.expanduser().resolve()
        if not server.is_file() or not os.access(server, os.X_OK):
            raise ValueError("--server must point to an executable llama-server")

    projector = cached_projector() if getattr(args, "vision", False) else None
    if getattr(args, "vision", False) and projector is None:
        raise RuntimeError("Run python3 -m qwen_assist.runtime setup-vision to install the projector")
    command = server_arguments(
        server, backend=args.backend, context=args.context, quant=args.quant,
        port=args.port, gpu_layers=args.gpu_layers, model=args.model, projector=projector,
        reasoning=args.reasoning, mtp_draft_tokens=args.mtp_draft_tokens,
        threads=args.threads, threads_batch=args.threads_batch,
    )
    print(f"Starting Qwen4 at http://127.0.0.1:{args.port} with a {args.context}-token context", flush=True)
    os.execve(server, command, server_environment())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup_parser = commands.add_parser("setup", help="Download the pinned llama.cpp release")
    commands.add_parser("setup-vision", help="Download the matching Qwen4 vision projector")
    serve_parser = commands.add_parser("serve", help="Start Qwen4 on the local interface")
    for command in (setup_parser, serve_parser):
        command.add_argument("--backend", choices=RELEASES, default="cpu")
    serve_parser.add_argument("--context", type=int, choices=(32768, 65536), default=32768)
    serve_parser.add_argument("--quant", choices=QUANTS, default=QUANTS[0])
    serve_parser.add_argument("--port", type=int, default=8080)
    serve_parser.add_argument("--gpu-layers", type=int, help="Vulkan layers to offload (default 10)")
    serve_parser.add_argument("--threads", type=int, help="CPU threads for generation")
    serve_parser.add_argument("--threads-batch", type=int, help="CPU threads for prompt processing")
    serve_parser.add_argument("--reasoning", choices=("off", "low", "high", "xhigh"), default="low",
                              help="Default reasoning effort for chat requests (default low)")
    serve_parser.add_argument("--mtp-draft-tokens", type=int, choices=(0, 1, 2), default=0,
                              help="Tokens to draft with the model's embedded MTP head (0 disables)")
    serve_parser.add_argument("--server", type=Path, help="Use an existing llama-server executable")
    serve_parser.add_argument("--model", type=Path, help="Use an existing GGUF or the first of its shards")
    serve_parser.add_argument("--vision", action="store_true", help="Load the cached Qwen4 vision projector")
    args = parser.parse_args(argv)

    try:
        if args.command == "setup":
            print(f"llama-server available at {install_runtime(args.backend)}")
        elif args.command == "setup-vision":
            print(f"Qwen4 vision projector available at {install_projector()}")
        else:
            if not 1 <= args.port <= 65535:
                parser.error("--port must be between 1 and 65535")
            if args.gpu_layers is not None and args.gpu_layers < 0:
                parser.error("--gpu-layers must be nonnegative")
            if any(value is not None and value < 1 for value in (args.threads, args.threads_batch)):
                parser.error("CPU thread counts must be positive")
            serve(args)
    except (OSError, RuntimeError, tarfile.TarError, ValueError) as error:
        print(f"qwen-runtime: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
