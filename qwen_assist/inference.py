"""Select a local Qwen engine and prepare Strata's per-session run config."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tempfile

from .runtime import MODEL_ALIAS, PROJECT_ROOT


DEFAULT_CONTEXT = 32768
ENGINES = ("auto", "strata", "llama.cpp")
STRATA_DIRECTORY = PROJECT_ROOT / ".local-llm" / "strata"
CONTEXT_FLAGS = ("--max-context", "--max-ctx")


def add_engine_options(parser):
    parser.add_argument("--engine", choices=ENGINES,
                        help="Local engine (default: QWEN_ENGINE or auto, which prefers configured Strata)")
    parser.add_argument("--backend", choices=("vulkan", "cpu"), help="Select a llama.cpp backend")
    parser.add_argument("--strata-profile", type=Path, help="Prepared Strata run config JSON (or QWEN_STRATA_PROFILE)")


def configure_engine(args, *, llama_backend):
    llama_option = args.backend is not None or getattr(args, "model_file", None) is not None
    if llama_option and (args.engine == "strata" or args.strata_profile is not None):
        raise ValueError("--backend and --model-file require llama.cpp")
    if args.engine == "llama.cpp" and args.strata_profile is not None:
        raise ValueError("--strata-profile requires Strata")

    requested = args.engine
    if requested in (None, "auto") and llama_option:
        requested = "llama.cpp"
    if args.strata_profile is not None:
        requested = "strata"
    requested = requested or os.environ.get("QWEN_ENGINE") or "auto"
    if requested not in ENGINES:
        raise ValueError(f"Invalid QWEN_ENGINE {requested!r}. Choose {', '.join(ENGINES)}.")

    profile_override = args.strata_profile or os.environ.get("QWEN_STRATA_PROFILE")
    profile = Path(profile_override).expanduser().resolve() if profile_override else STRATA_DIRECTORY / "profile.json"
    if requested == "auto":
        requested = "strata" if profile_override or profile.is_file() else "llama.cpp"
    args.engine = requested
    args.backend = args.backend or llama_backend
    args.strata_profile = profile


def strata_config(profile):
    try:
        config = json.loads(profile.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as error:
        raise RuntimeError(f"Strata run config is missing at {profile}. "
                           "Set --strata-profile to a prepared Qwen4 run config.") from error
    if not isinstance(config, dict) or not isinstance(config.get("args"), list) or not all(
        isinstance(arg, str) for arg in config["args"]
    ):
        raise ValueError(f"Strata run config at {profile} needs an args array of strings")
    return config


def strata_context(config, override=None):
    engine_args = iter(config["args"])
    updated = []
    context = DEFAULT_CONTEXT
    for arg in engine_args:
        flag, equals, value = arg.partition("=")
        if flag in CONTEXT_FLAGS:
            value = value if equals else next(engine_args, "")
            if not value.isdecimal() or int(value) < 1:
                raise ValueError(f"Strata requires a positive integer after {flag}")
            context = int(value)
        else:
            updated.append(arg)
    context = override or context
    config["args"] = [*updated, "--max-context", str(context)]
    return context


@contextmanager
def strata_command(args, state_dir):
    config = strata_config(args.strata_profile)
    args.context = strata_context(config, args.context)
    aliases = config.get("aliases") or []
    if isinstance(aliases, str):
        aliases = aliases.split(",")
    if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
        raise ValueError("Strata aliases must be a list of model names")
    aliases = [alias.strip() for alias in aliases]
    config["aliases"] = list(dict.fromkeys([*aliases, MODEL_ALIAS]))
    config.setdefault("cwd", str(args.strata_profile.parent))

    local_bin = STRATA_DIRECTORY / "bin" / "strata"
    executable = os.environ.get("QWEN_STRATA_BIN")
    if not executable:
        executable = str(local_bin) if local_bin.is_file() else shutil.which("strata")
    if not executable:
        raise RuntimeError("Strata CLI is missing. Install strata on PATH or set QWEN_STRATA_BIN.")

    with tempfile.TemporaryDirectory(prefix="strata-", dir=state_dir) as directory:
        profile = Path(directory) / "profile.json"
        profile.write_text(json.dumps(config), encoding="utf-8")
        yield [str(Path(executable).expanduser()), "serve", "--profile", str(profile),
               "--host", "127.0.0.1", "--port", str(args.port), "--parallel", "1",
               "--offline", "--shutdown-timeout", "5"]
