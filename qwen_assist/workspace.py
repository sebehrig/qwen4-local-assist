"""Git worktrees and bounded repository operations for the local coding agent."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
import time
from uuid import uuid4


MAX_FILE_BYTES = 256 * 1024
MAX_REPLY_BYTES = 24 * 1024
MAX_GIT_LIST_BYTES = 2 * 1024 * 1024
MAX_PATHS = 100
MAX_SEARCH_FILES = 2_000

PRIVATE_NAMES = {
    ".agents", ".aws", ".codex", ".docker", ".git", ".gnupg", ".kube",
    ".local-llm", ".netrc", ".npmrc", ".pypirc", ".ssh",
    "credentials.json", "secrets.json", "secrets.toml", "secrets.yaml", "secrets.yml",
}
PRIVATE_SUFFIXES = {".key", ".p12", ".pem", ".pfx"}

GIT_ENV = {
    "PATH": os.defpath,
    "LC_ALL": "C.UTF-8",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_TERMINAL_PROMPT": "0",
}
GIT_ARGS = [
    "git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
    "-c", "submodule.recurse=false",
]


def _run(
    argv: list[str], cwd: Path, *, timeout: float, limit: int, env: dict[str, str],
) -> tuple[int, bytes, bytes, bool]:
    """Drain both pipes with a time limit and a fixed in-memory capture limit."""
    process = subprocess.Popen(
        argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True,
    )
    deadline = time.monotonic() + timeout
    streams = (process.stdout, process.stderr)
    captures = (bytearray(), bytearray())
    truncated = False
    try:
        with selectors.DefaultSelector() as selector:
            for stream, capture in zip(streams, captures):
                selector.register(stream, selectors.EVENT_READ, capture)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(argv, timeout)
                for key, _ in selector.select(remaining):
                    chunk = os.read(key.fd, 16 * 1024)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    capture = key.data
                    remaining_bytes = max(0, limit - len(capture))
                    capture.extend(chunk[:remaining_bytes])
                    truncated |= len(chunk) > remaining_bytes
        exit_code = process.wait(timeout=max(0, deadline - time.monotonic()))
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise
    finally:
        for stream in streams:
            stream.close()
    return exit_code, bytes(captures[0]), bytes(captures[1]), truncated


def _git(
    root: Path, *args: str, limit: int = MAX_GIT_LIST_BYTES, codes: tuple[int, ...] = (0,),
) -> tuple[int, bytes, bool]:
    try:
        code, stdout, stderr, truncated = _run(
            [*GIT_ARGS, *args], root, timeout=60, limit=limit, env=GIT_ENV,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"Git operation timed out in {root}") from exc
    if code not in codes:
        detail = stderr.decode("utf-8", errors="replace").strip()[:500]
        raise RuntimeError(f"Git operation failed in {root}. {detail}")
    return code, stdout, truncated


def _disable_filters(repo: Path) -> list[str]:
    _, keys, truncated = _git(
        repo, "config", "--null", "--name-only", "--get-regexp", r"^filter\.",
        codes=(0, 1),
    )
    if truncated:
        raise ValueError("Too many configured Git checkout filters")
    drivers = {key.rsplit(b".", 1)[0] for key in keys.split(b"\0") if key}
    return [
        arg
        for driver in sorted(drivers)
        for setting in ("process=", "smudge=", "clean=", "required=false")
        for arg in ("-c", f"{os.fsdecode(driver)}.{setting}")
    ]


def create_worktree(repo: Path, worktrees: Path) -> Path:
    """Check out the current committed HEAD in a new detached worktree."""
    repo = repo.expanduser().resolve(strict=True)
    _, root, _ = _git(repo, "rev-parse", "--show-toplevel")
    if Path(os.fsdecode(root.rstrip(b"\n"))).resolve() != repo:
        raise ValueError(f"Select the top-level Git checkout instead of {repo}")
    _, head, _ = _git(repo, "rev-parse", "--verify", "HEAD^{commit}")
    worktrees = worktrees.expanduser().resolve()
    worktrees.mkdir(parents=True, exist_ok=True)
    target = worktrees / f"{repo.name}-{uuid4().hex[:12]}"
    _git(
        repo, *_disable_filters(repo), "worktree", "add", "--detach",
        str(target), head.decode("ascii").strip(),
    )
    return target


def _split_paths(output: bytes, truncated: bool) -> list[str]:
    parts = output.split(b"\0")
    if truncated:
        parts.pop()
    return [os.fsdecode(part) for part in parts if part]


def _limited_text(text: str, limit: int = MAX_REPLY_BYTES) -> tuple[str, bool]:
    data = text.encode("utf-8", errors="replace")
    return data[:limit].decode("utf-8", errors="ignore"), len(data) > limit


def _private_name(name: str) -> bool:
    lower = name.lower()
    return (
        lower in PRIVATE_NAMES or lower.startswith((".env.", "id_rsa", "id_ed25519"))
        or lower == ".env" or Path(lower).suffix in PRIVATE_SUFFIXES
    )


def protected_paths(root: Path):
    """Find protected entry points, skipping the contents of protected directories."""
    def fail(error):
        raise error

    for directory, subdirectories, files in os.walk(root, onerror=fail):
        for name in subdirectories + files:
            if _private_name(name):
                if name in subdirectories:
                    subdirectories.remove(name)
                yield Path(directory) / name


class Workspace:
    """Expose selected text files and a preconfigured sandboxed test command."""

    def __init__(self, root: Path, test_command: list[str] | None = None):
        self.root = root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Workspace root must be a directory")
        self.test_command = test_command

    def _path(self, relative: str, *, missing_ok: bool = False) -> Path:
        parts = relative.split("/")
        if not relative or len(relative) > 1024 or any(
            part in {"", ".", ".."} or
            any(ord(character) < 32 or ord(character) == 127 for character in part) or
            "\\" in part
            for part in parts
        ):
            raise ValueError("Expected a plain repository-relative file path")
        path = self.root
        for part in parts:
            if _private_name(part):
                raise ValueError("Protected paths are outside the agent's file tools")
            path = path / part
            if path.is_symlink():
                raise ValueError("Symlinks are outside the agent's file tools")
        if not path.is_file() and (not missing_ok or path.exists()):
            raise ValueError("Expected a regular file in the worktree")
        return path

    def validate_path(self, path: str) -> Path:
        return self._path(path)

    def _listed(self, pattern: str, *, tracked: bool = True) -> tuple[list[str], bool]:
        if len(pattern) > 256:
            raise ValueError("File glob must be at most 256 characters")
        options = ["--cached"] if tracked else []
        _, data, truncated = _git(
            self.root, "ls-files", *options, "--others", "--exclude-standard", "-z",
        )
        paths = []
        for relative in dict.fromkeys(_split_paths(data, truncated)):
            if pattern and not fnmatch.fnmatchcase(relative, pattern):
                continue
            try:
                self._path(relative)
            except ValueError:
                continue
            paths.append(relative)
        return paths, truncated

    def list_files(self, pattern: str = "") -> dict:
        paths, truncated = self._listed(pattern)
        return {"paths": paths[:MAX_PATHS], "truncated": truncated or len(paths) > MAX_PATHS}

    def _read_text(self, path: Path) -> str:
        with path.open("rb") as stream:
            content = stream.read(MAX_FILE_BYTES + 1)
        if len(content) > MAX_FILE_BYTES or b"\0" in content:
            raise ValueError("File must be text of at most 256 KiB")
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("File must contain UTF-8 text") from exc

    def search(self, query: str, pattern: str = "") -> dict:
        if not query or len(query) > 500:
            raise ValueError("Supply a literal search term of 1 to 500 characters")
        paths, truncated = self._listed(pattern)
        results = []
        for relative in paths[:MAX_SEARCH_FILES]:
            try:
                lines = self._read_text(self._path(relative)).splitlines()
            except (OSError, ValueError):
                continue
            for number, line in enumerate(lines, 1):
                if query in line:
                    if len(results) >= 40:
                        return {"matches": results, "truncated": True}
                    start = max(0, line.index(query) - 100)
                    excerpt, _ = _limited_text(line[start:], 500)
                    results.append({"path": relative, "line": number, "text": excerpt})
        return {"matches": results, "truncated": truncated or len(paths) > MAX_SEARCH_FILES}

    def read_file(self, path: str, start: int = 1, end: int = 200) -> dict:
        if not (1 <= start <= end and end - start < 200):
            raise ValueError("Request at most 200 lines with an inclusive one-based range")
        lines = self._read_text(self._path(path)).splitlines(keepends=True)
        excerpt, truncated = _limited_text("".join(lines[start - 1:end]))
        return {
            "path": path, "start": start, "total_lines": len(lines),
            "content": excerpt, "truncated": truncated,
        }

    def write_file(self, path: str, content: str) -> dict:
        destination = self._path(path, missing_ok=True)
        if destination.exists():
            raise ValueError("File already exists. Use replace_text to edit it")
        code, _, _ = _git(self.root, "check-ignore", "-q", "--", f"./{path}", codes=(0, 1))
        if code == 0:
            raise ValueError("Cannot create an ignored file")
        self._write(destination, content, replace=False)
        return {"path": path, "created": True}

    def replace_text(self, path: str, old: str, new: str) -> dict:
        destination = self._path(path)
        content = self._read_text(destination)
        if not old or content.count(old) != 1:
            raise ValueError("The old text must match exactly once")
        self._write(destination, content.replace(old, new, 1), replace=True)
        return {"path": path, "replaced": True}

    def _write(self, path: Path, content: str, *, replace: bool) -> None:
        data = content.encode("utf-8")
        if len(data) > MAX_FILE_BYTES or b"\0" in data:
            raise ValueError("Content must be text of at most 256 KiB")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(data)
                stream.close()
                if replace:
                    temporary.chmod(stat.S_IMODE(path.stat().st_mode))
                    temporary.replace(path)
                else:
                    path.hardlink_to(temporary)
            finally:
                temporary.unlink(missing_ok=True)

    def diff(self) -> dict:
        flags = ("--no-ext-diff", "--no-textconv", "--no-renames", "--no-color")
        options = _disable_filters(self.root)
        _, data, truncated = _git(self.root, *options, "diff", *flags, "--raw", "-z", "HEAD")
        records = _split_paths(data, truncated)
        changed = []
        omitted = []
        for metadata, relative in zip(records[::2], records[1::2]):
            old_mode, new_mode, *_ = metadata.removeprefix(":").split()
            if {old_mode, new_mode} & {"120000", "160000"}:
                omitted.append(relative)
                continue
            try:
                self._path(relative, missing_ok=True)
            except ValueError:
                omitted.append(relative)
                continue
            changed.append(relative)
        patch = b""
        patch_truncated = False
        if changed and not truncated:
            pathspecs = [f":(top,literal){path}" for path in changed[:MAX_PATHS]]
            # A directory replaced with a file can match former descendants.
            pathspecs.extend(f":(top,exclude,literal){path}" for path in omitted)
            _, patch, patch_truncated = _git(
                self.root, *options, "diff", *flags, "HEAD", "--", *pathspecs,
                limit=MAX_REPLY_BYTES,
            )
        untracked, untracked_truncated = self._listed("", tracked=False)
        return {
            "patch": patch.decode("utf-8", errors="replace"),
            "changed": changed[:MAX_PATHS], "untracked": untracked[:MAX_PATHS],
            "protected_changes": len(omitted),
            "truncated": (
                truncated or patch_truncated or untracked_truncated or
                len(changed) > MAX_PATHS or len(untracked) > MAX_PATHS
            ),
        }

    def _test_masks(self) -> list[str]:
        masks = []
        for path in protected_paths(self.root):
            if path.is_symlink():
                # The target, if present, is independently covered by its mount.
                continue
            target = str(Path("/workspace") / path.relative_to(self.root))
            if path.is_dir():
                masks.extend(("--tmpfs", target, "--remount-ro", target))
            elif path.is_file():
                masks.extend(("--ro-bind", os.devnull, target))
            if len(masks) > 400:
                raise ValueError("Too many protected paths for the test sandbox")
        return masks

    def run_tests(self) -> dict:
        if not self.test_command:
            raise ValueError("Configure a test command for this run first")
        bubblewrap = shutil.which("bwrap")
        if bubblewrap is None:
            raise RuntimeError("Sandboxed tests require bubblewrap (bwrap)")
        env = {
            "PATH": "/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp",
            "LC_ALL": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
        }
        argv = [
            bubblewrap, "--unshare-all", "--die-with-parent", "--new-session",
            "--cap-drop", "ALL", "--clearenv", "--ro-bind", "/usr", "/usr",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--ro-bind", str(self.root), "/workspace", "--chdir", "/workspace",
        ]
        argv.extend(self._test_masks())
        for directory in ("/bin", "/sbin", "/lib", "/lib64"):
            path = Path(directory)
            if path.is_symlink():
                argv.extend(("--symlink", os.readlink(path), directory))
            elif path.is_dir():
                argv.extend(("--ro-bind", directory, directory))
        for name, value in env.items():
            argv.extend(("--setenv", name, value))
        argv.extend(("--", *self.test_command))
        try:
            code, stdout, stderr, truncated = _run(
                argv, self.root, timeout=120, limit=MAX_REPLY_BYTES, env=env,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "Sandboxed test command timed out after 120 seconds"}
        return {
            "ok": code == 0, "exit_code": code,
            "stdout": stdout.decode("utf-8", errors="replace"),
            "stderr": stderr.decode("utf-8", errors="replace"),
            "truncated": truncated,
        }
