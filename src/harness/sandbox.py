"""Isolated Linux bubblewrap (`bwrap`) bash sandbox with hard caps and tail truncation."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from src.settings import MAX_OUTPUT_CHARS, SANDBOX_TIMEOUT_SEC


class SandboxError(RuntimeError):
    """Base error for sandbox failures."""


class SandboxBackendUnavailableError(SandboxError):
    """Raised when Linux bubblewrap (`bwrap`) is requested on an unsupported host."""


class SandboxPathEscapeError(SandboxError):
    """Raised when a path escapes the isolated workspace root."""


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    timeout_sec: float = SANDBOX_TIMEOUT_SEC
    max_output_chars: int = MAX_OUTPUT_CHARS
    max_memory_mb: int = 1536
    max_cpu_seconds: int = 10
    max_file_size_mb: int = 64
    network_isolated: bool = True


@dataclass(frozen=True, slots=True)
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_sec: float
    stdout_truncated: bool = False
    stderr_truncated: bool = False


def has_bwrap() -> bool:
    """Return True only when running on Linux with `bwrap` installed on PATH."""
    return sys.platform.startswith("linux") and shutil.which("bwrap") is not None


def truncate_tail(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> tuple[str, bool]:
    """Keep the tail of stdout/stderr up to `max_chars` (preserving Python traceback endings)."""
    if max_chars <= 0:
        return "", bool(text)
    if len(text) <= max_chars:
        return text, False

    dropped = len(text) - max_chars
    prefix = f"...[truncated {dropped} chars]...\n"
    if len(prefix) >= max_chars:
        return text[-max_chars:], True

    keep = max_chars - len(prefix)
    # Recompute exact dropped count after reserving prefix budget
    dropped_actual = len(text) - keep
    prefix = f"...[truncated {dropped_actual} chars]...\n"
    if len(prefix) > max_chars:
        return text[-max_chars:], True
    keep = max_chars - len(prefix)
    return prefix + text[-keep:], True


def resolve_workspace_path(workspace: Path, candidate: str | Path) -> Path:
    """Resolve `candidate` relative to `workspace` and forbid escaping outside `workspace`."""
    root = workspace.resolve()
    raw = Path(candidate)
    if raw.is_absolute():
        resolved = raw.resolve()
    else:
        resolved = (root / raw).resolve()

    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise SandboxPathEscapeError(f"Path '{candidate}' escapes workspace '{root}'") from exc
    return resolved


_SYSTEM_BIN_ROOTS = ("/usr", "/bin", "/lib", "/lib64", "/sbin")


def _is_under_system_root(path_str: str) -> bool:
    return any(path_str == root or path_str.startswith(root + "/") for root in _SYSTEM_BIN_ROOTS)


def _python_runtime_binds() -> tuple[list[tuple[str, str]], str | None]:
    """Return read-only `(src, dst)` mounts for the active Python/pytest venv without exposing repo files."""
    prefix = Path(sys.prefix)
    base = Path(sys.base_prefix).resolve()
    exe = Path(sys.executable)
    candidates: list[tuple[Path, Path]] = [(prefix, prefix), (base, base)]
    if exe.is_symlink():
        raw_target = Path(os.readlink(exe))
        if not raw_target.is_absolute():
            raw_target = exe.parent / raw_target
        raw_base = Path(os.path.normpath(str(raw_target))).parent.parent
        candidates.append((base, raw_base))

    binds: list[tuple[str, str]] = []
    seen_dst: set[str] = set()
    for src, dst in candidates:
        src_str, dst_str = str(src), str(dst)
        if _is_under_system_root(dst_str) or dst_str in seen_dst or not src.exists():
            continue
        seen_dst.add(dst_str)
        binds.append((src_str, dst_str))

    venv_bin = prefix / "bin"
    extra_path = str(venv_bin) if venv_bin.is_dir() and not _is_under_system_root(str(venv_bin)) else None
    return binds, extra_path


def build_bwrap_command(
    workspace: Path,
    cmd: str,
    config: SandboxConfig,
    *,
    existing_paths: set[str] | None = None,
) -> list[str]:
    """Construct a bubblewrap invocation with network/env isolation and hard resource limits."""
    resolved_ws = workspace.resolve()
    runtime_binds, extra_bin_dir = _python_runtime_binds() if existing_paths is None else ([], None)
    base_path = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    sandbox_path = f"{extra_bin_dir}:{base_path}" if extra_bin_dir else base_path

    bwrap_args: list[str] = [
        "bwrap",
        "--die-with-parent",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
    ]
    if config.network_isolated:
        bwrap_args.append("--unshare-net")

    bwrap_args.extend(
        [
            "--clearenv",
            "--setenv",
            "PATH",
            sandbox_path,
            "--setenv",
            "HOME",
            "/workspace",
            "--setenv",
            "LANG",
            "C.UTF-8",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
        ]
    )

    ro_candidates = (
        "/usr",
        "/bin",
        "/lib",
        "/lib64",
        "/sbin",
        "/etc/alternatives",
        "/etc/ld.so.cache",
        "/etc/ssl",
    )
    for ro_path in ro_candidates:
        exists = (ro_path in existing_paths) if existing_paths is not None else Path(ro_path).exists()
        if exists:
            bwrap_args.extend(["--ro-bind", ro_path, ro_path])
    for src_path, dst_path in runtime_binds:
        bwrap_args.extend(["--ro-bind", src_path, dst_path])

    bwrap_args.extend(
        [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(resolved_ws),
            "/workspace",
            "--chdir",
            "/workspace",
        ]
    )

    mem_kb = max(1, config.max_memory_mb) * 1024
    fsize_blocks = max(1, config.max_file_size_mb) * 2048  # 512-byte POSIX blocks
    cpu_sec = max(1, config.max_cpu_seconds)
    inner_script = (
        f"ulimit -t {cpu_sec}; "
        f"ulimit -v {mem_kb}; "
        f"ulimit -f {fsize_blocks}; "
        'exec /bin/bash -lc "$1"'
    )
    bwrap_args.extend(["/bin/bash", "-c", inner_script, "_", cmd])
    return bwrap_args


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate a timed-out subprocess and any detached child processes."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
    proc.kill()


def _default_popen_run(args: list[str], timeout_sec: float) -> tuple[int, str, str, bool]:
    """Execute `args` in its own session/process-group and kill the tree on timeout."""
    popen_kwargs: dict[str, object] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    elif os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(args, **popen_kwargs)  # type: ignore[arg-type]
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return int(proc.returncode or 0), stdout or "", stderr or "", False
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        stdout, stderr = proc.communicate()
        timeout_msg = f"\n[sandbox timeout after {timeout_sec:.1f}s]"
        return 124, stdout or "", (stderr or "") + timeout_msg, True


CommandExecutor = Callable[[list[str], float], tuple[int, str, str, bool]]


class SandboxRunner:
    """Isolated bash runner targeting Linux `bwrap` with strict output/timeout/env guarantees."""

    def __init__(
        self,
        config: SandboxConfig | None = None,
        *,
        executor: CommandExecutor | None = None,
    ) -> None:
        self.config = config or SandboxConfig()
        self._executor = executor

    @contextmanager
    def workspace_session(self, prefix: str = "miniagent_ws_") -> Iterator[Path]:
        """Allocate and cleanly tear down a disjoint temporary workspace directory."""
        with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
            yield Path(tmp)

    def run(self, cmd: str, workdir: Path) -> SandboxResult:
        """Execute `cmd` inside `workdir` using Linux `bwrap` (or an injected test executor)."""
        if not isinstance(cmd, str) or not cmd.strip():
            raise ValueError("Sandbox command must be a non-empty string.")

        resolved_ws = workdir.resolve()
        if not resolved_ws.is_dir():
            raise FileNotFoundError(f"Sandbox workdir does not exist: {resolved_ws}")

        if self._executor is None and not has_bwrap():
            raise SandboxBackendUnavailableError(
                "Linux bubblewrap (`bwrap`) is unavailable on this host. "
                "Run full sandbox execution inside Linux or WSL2."
            )

        bwrap_cmd = build_bwrap_command(
            resolved_ws,
            cmd,
            self.config,
            existing_paths=set() if self._executor is not None else None,
        )
        executor = self._executor or _default_popen_run

        start = time.monotonic()
        exit_code, raw_stdout, raw_stderr, timed_out = executor(bwrap_cmd, self.config.timeout_sec)
        duration_sec = time.monotonic() - start

        stdout, stdout_trunc = truncate_tail(raw_stdout, self.config.max_output_chars)
        stderr, stderr_trunc = truncate_tail(raw_stderr, self.config.max_output_chars)
        return SandboxResult(
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            duration_sec=duration_sec,
            stdout_truncated=stdout_trunc,
            stderr_truncated=stderr_trunc,
        )
