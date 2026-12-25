"""One gVisor container per attempt, driven through the Docker CLI.

Behaviour under gVisor that shapes this module (see docs/part2-sandbox.md):
`docker cp` does not work with a read-only root and tmpfs, so files go through `exec`;
exceeding the container's pid or memory cap can kill the whole sandbox, so lower
per-command `ulimit`s are applied first.
"""

import json
import os
import subprocess
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..tasks.schema import DEFAULT_IMAGE

LABEL = "rlsandbox"
WORKSPACE = "/workspace"
# The container's main process has its own user, so model commands cannot kill it and
# `kill -9 -1` as the model's user clears exactly what the model left running.
MAIN_USER = "1001:1001"
USER = "1000:1000"
# Applied to every model command. An unprivileged process cannot raise these again.
WRAPPER = 'ulimit -u "$1"; ulimit -v "$2"; shift 2; exec "$@"'
SEED = """
import json, os, sys
for path, content in json.load(sys.stdin).items():
    os.makedirs(os.path.dirname("./" + path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(content)
"""
EXPORT = """
import json, os, stat, sys
max_files, max_bytes, files, total = int(sys.argv[1]), int(sys.argv[2]), {}, 0
for root, dirs, names in os.walk("."):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for name in names:
        path = os.path.relpath(os.path.join(root, name))
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode):
            continue
        total += info.st_size
        if len(files) >= max_files or total > max_bytes:
            sys.exit(3)
        try:
            with open(path, encoding="utf-8", newline="") as handle:
                files[path] = handle.read()
        except UnicodeError:
            continue
print(json.dumps(files))
"""


class SandboxError(RuntimeError):
    """The infrastructure failed. Never to be scored as the model's fault."""


@dataclass(frozen=True)
class Limits:
    memory_mb: int = 512  # whole sandbox
    process_memory_mb: int = 384  # virtual memory per process in a model command
    cpus: float = 1.0
    processes: int = 64  # per model command
    sandbox_pids: int = 512  # backstop; hitting it kills the sandbox
    workspace_mb: int = 32
    tmp_mb: int = 16
    command_timeout_s: float = 10.0
    output_bytes: int = 8000
    lifetime_s: int = 3600  # an orphaned container removes itself after this


@dataclass(frozen=True)
class ExecResult:
    output: str
    exit_code: int
    timed_out: bool = False
    truncated: bool = False
    sandbox_died: bool = False


def _docker(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise SandboxError(f"docker {args[0]} failed: {error}") from error


class _Capture:
    """Keeps the first and last part of a stream, so endless output cannot fill host memory."""

    def __init__(self, limit: int):
        self.half = max(limit // 2, 1)
        self.head, self.tail, self.total = bytearray(), bytearray(), 0

    def add(self, chunk: bytes) -> None:
        self.total += len(chunk)
        room = self.half - len(self.head)
        if room > 0:
            self.head += chunk[:room]
            chunk = chunk[room:]
        self.tail = (self.tail + chunk)[-self.half :]

    @property
    def truncated(self) -> bool:
        return self.total > len(self.head) + len(self.tail)

    def text(self) -> str:
        head, tail = bytes(self.head), bytes(self.tail)
        if not self.truncated:
            return (head + tail).decode(errors="replace")
        omitted = self.total - len(head) - len(tail)
        return f"{head.decode(errors='replace')}\n... [{omitted} bytes omitted] ...\n{tail.decode(errors='replace')}"


def check_path(path: str) -> str:
    """Return a normalised workspace-relative path, or raise ValueError."""
    pure = PurePosixPath(path)
    if not pure.parts or pure.is_absolute() or ".." in pure.parts or "\0" in path:
        raise ValueError(f"path must be relative and inside the workspace: {path!r}")
    path.encode()  # lone surrogates raise here rather than inside subprocess
    return str(pure)


class DockerSandbox:
    """Use as a context manager; the container is destroyed on exit."""

    def __init__(
        self,
        files: Mapping[str, str] | None = None,
        image: str = DEFAULT_IMAGE,
        limits: Limits = Limits(),
        runtime: str = "runsc",
    ):
        self.files = dict(files or {})
        self.image, self.limits, self.runtime = image, limits, runtime
        self.name = f"{LABEL}-{uuid.uuid4().hex[:12]}"
        self.dead = False

    def __enter__(self) -> "DockerSandbox":
        limits = self.limits
        memory = f"{limits.memory_mb}m"
        try:  # any failure, including a slow `docker run`, must not leave a container behind
            started = _docker(
                "run", "--detach", "--rm", "--init", "--pull=never",
                "--name", self.name,
                "--label", LABEL, "--label", f"{LABEL}.owner={os.getpid()}",
                # No fallback: an unknown runtime makes `docker run` fail.
                f"--runtime={self.runtime}",
                "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                f"--user={MAIN_USER}", f"--memory={memory}", f"--memory-swap={memory}",
                f"--cpus={limits.cpus}", f"--pids-limit={limits.sandbox_pids}",
                f"--tmpfs={WORKSPACE}:rw,size={limits.workspace_mb}m,uid=1000,gid=1000,mode=700",
                f"--tmpfs=/tmp:rw,size={limits.tmp_mb}m,mode=1777",
                "--workdir=/", "--env=HOME=/tmp", "--env=PYTHONDONTWRITEBYTECODE=1",
                self.image, "sleep", str(limits.lifetime_s),
            )
            if started.returncode != 0:
                raise SandboxError(f"could not start sandbox: {started.stderr.strip()}")
            if self.files:
                files = json.dumps({check_path(path): content for path, content in self.files.items()})
                seeded = self._exec(["python3", "-I", "-c", SEED], stdin=files.encode(), timeout=30)
                if seeded.exit_code != 0:
                    raise SandboxError(f"could not seed the workspace: {seeded.output}")
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        _docker("rm", "--force", self.name)

    def _exec(self, argv: list[str], stdin: bytes = b"", timeout: float | None = None,
              output_bytes: int | None = None) -> ExecResult:
        timeout = timeout or self.limits.command_timeout_s
        if self.dead:
            return ExecResult("the sandbox is no longer running", 137, sandbox_died=True)
        capture = _Capture(output_bytes or self.limits.output_bytes)
        started = time.monotonic()
        process = subprocess.Popen(
            ["docker", "exec", "--interactive", f"--user={USER}", f"--workdir={WORKSPACE}", self.name,
             "timeout", "-s", "KILL", str(timeout), *argv],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )

        def read() -> None:
            while chunk := process.stdout.read1(65536):
                capture.add(chunk)

        def feed() -> None:
            try:
                process.stdin.write(stdin)
                process.stdin.close()
            except OSError:
                pass  # the command exited without reading its input

        threads = [threading.Thread(target=f, daemon=True) for f in (read, feed)]
        for thread in threads:
            thread.start()
        hung = False
        try:
            # The in-container timeout can be stopped by the command, so the host has its own.
            process.wait(timeout + 5)
        except subprocess.TimeoutExpired:
            hung = True
            self.close()
            process.kill()
            process.wait()
        for thread in threads:
            thread.join(5)

        code = process.returncode
        timed_out = hung or (code in (124, 137) and time.monotonic() - started >= timeout)
        if hung or (code != 0 and not self._alive()):
            self.dead = True
        return ExecResult(capture.text(), code, timed_out, capture.truncated, self.dead)

    def _alive(self) -> bool:
        if _docker("exec", self.name, "true").returncode == 0:
            return True
        if _docker("version").returncode != 0:
            raise SandboxError("the Docker daemon is unreachable")
        return False

    def run(self, command: str, timeout: float | None = None) -> ExecResult:
        """Run a shell command as the model would."""
        return self.run_argv(["bash", "-c", command], timeout=timeout)

    def run_argv(self, argv: list[str], stdin: bytes = b"", timeout: float | None = None,
                 output_bytes: int | None = None) -> ExecResult:
        """Run untrusted code under the per-command limits, then kill whatever it left running."""
        limits = self.limits
        result = self._exec(
            ["bash", "-c", WRAPPER, "run", str(limits.processes), str(limits.process_memory_mb * 1024), *argv],
            stdin=stdin, timeout=timeout, output_bytes=output_bytes,
        )
        # Otherwise strays would use up the process limit of later commands.
        self._exec(["bash", "-c", "kill -9 -1"])
        return result

    def write(self, path: str, content: str) -> ExecResult:
        script = 'mkdir -p -- "$(dirname -- "$1")" && cat > "$1"'
        return self._exec(["sh", "-c", script, "sh", "./" + check_path(path)], stdin=content.encode())

    def read(self, path: str) -> ExecResult:
        return self._exec(["cat", "--", "./" + check_path(path)])

    def list_files(self) -> ExecResult:
        return self._exec(["sh", "-c", "find . -type f -not -path '*/__pycache__/*' | sed 's|^\\./||' | sort"])

    def export(self, max_files: int = 100, max_bytes: int = 1_000_000) -> dict[str, str]:
        """Copy the workspace's regular text files out. The result is untrusted data."""
        # -I stops files in the workspace from shadowing the modules the script imports.
        result = self._exec(["python3", "-I", "-c", EXPORT, str(max_files), str(max_bytes)],
                            output_bytes=max_bytes * 8)
        if result.exit_code != 0 or result.truncated:
            raise ValueError(f"workspace could not be exported (exit {result.exit_code})")
        files = json.loads(result.output)
        return {check_path(path): content for path, content in files.items()}


def sweep() -> int:
    """Remove containers left behind by processes that no longer exist."""
    listed = _docker("ps", "--all", "--filter", f"label={LABEL}",
                     "--format", '{{.ID}} {{.Label "rlsandbox.owner"}}')
    if listed.returncode != 0:
        raise SandboxError(listed.stderr.strip())
    removed = 0
    for line in listed.stdout.splitlines():
        container, _, owner = line.partition(" ")
        if not (owner.isdigit() and os.path.exists(f"/proc/{owner}")):
            removed += _docker("rm", "--force", container).returncode == 0
    return removed
