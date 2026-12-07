"""Tests for sandbox isolation, timeout killing, path escape prevention, and tail truncation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.harness.sandbox import (
    SandboxBackendUnavailableError,
    SandboxConfig,
    SandboxPathEscapeError,
    SandboxRunner,
    _default_popen_run,
    build_bwrap_command,
    has_bwrap,
    resolve_workspace_path,
    truncate_tail,
)


def test_truncate_tail_keeps_traceback_ending() -> None:
    short = "ok\nline2"
    out, truncated = truncate_tail(short, max_chars=600)
    assert out == short
    assert truncated is False

    prefix = "noise line\n" * 100
    tail = "Traceback (most recent call last):\n  File 'a.py', line 9\nValueError: exact root cause"
    out, truncated = truncate_tail(prefix + tail, max_chars=600)
    assert truncated is True
    assert len(out) <= 600
    assert out.endswith("ValueError: exact root cause")
    assert out.startswith("...[truncated ")


def test_resolve_workspace_path_blocks_escapes(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    inside = resolve_workspace_path(ws, "sub/file.txt")
    assert inside == (ws / "sub" / "file.txt").resolve()

    with pytest.raises(SandboxPathEscapeError):
        resolve_workspace_path(ws, "../outside.txt")

    with pytest.raises(SandboxPathEscapeError):
        resolve_workspace_path(ws, (tmp_path / "outside.txt").resolve())

    outside_target = tmp_path / "secret.txt"
    outside_target.write_text("nope", encoding="utf-8")
    symlink_path = ws / "escape_link"
    try:
        symlink_path.symlink_to(outside_target)
    except (OSError, NotImplementedError):
        # Windows without Developer Mode / elevated symlink privilege
        return
    with pytest.raises(SandboxPathEscapeError):
        resolve_workspace_path(ws, "escape_link")


def test_build_bwrap_command_enforces_isolation_and_clears_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("HF_TOKEN", "hf_secret_do_not_leak")

    ws = tmp_path / "workspace"
    ws.mkdir()
    cmd = build_bwrap_command(
        ws,
        "echo hello && env",
        SandboxConfig(timeout_sec=10.0, max_memory_mb=1024, max_cpu_seconds=10),
        existing_paths={"/usr", "/bin", "/lib", "/lib64"},
    )

    assert cmd[0] == "bwrap"
    assert "--unshare-net" in cmd
    assert "--die-with-parent" in cmd
    assert "--clearenv" in cmd
    assert "--bind" in cmd
    assert str(ws.resolve()) in cmd
    assert "--chdir" in cmd
    assert "/workspace" in cmd
    joined = " ".join(cmd)
    assert "sk-secret-do-not-leak" not in joined
    assert "hf_secret_do_not_leak" not in joined
    assert "ulimit -t 10" in joined
    assert "ulimit -v 1048576" in joined


def test_runner_truncates_output_and_reports_timeout(tmp_path: Path) -> None:
    captured_cmds: list[list[str]] = []

    def fake_executor(args: list[str], timeout: float) -> tuple[int, str, str, bool]:
        captured_cmds.append(args)
        assert timeout == 10.0
        return 124, "A" * 1200 + "TAIL_OUT", "B" * 1200 + "TAIL_ERR", True

    runner = SandboxRunner(executor=fake_executor)
    with runner.workspace_session() as ws:
        res = runner.run("sleep 99", workdir=ws)
        assert ws.is_dir()

    assert not ws.exists()
    assert len(captured_cmds) == 1
    assert res.timed_out is True
    assert res.exit_code == 124
    assert res.stdout_truncated is True
    assert res.stderr_truncated is True
    assert len(res.stdout) <= 600
    assert len(res.stderr) <= 600
    assert res.stdout.endswith("TAIL_OUT")
    assert res.stderr.endswith("TAIL_ERR")


def test_default_popen_kills_timed_out_subprocess() -> None:
    rc, _, stderr, timed_out = _default_popen_run(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        timeout_sec=0.25,
    )
    assert timed_out is True
    assert rc == 124
    assert "sandbox timeout" in stderr


@pytest.mark.skipif(has_bwrap(), reason="Only runs when Linux bwrap is absent (e.g., Windows)")
def test_runner_errors_cleanly_without_bwrap(tmp_path: Path) -> None:
    runner = SandboxRunner()
    with pytest.raises(SandboxBackendUnavailableError):
        runner.run("echo hi", workdir=tmp_path)


@pytest.mark.skipif(not has_bwrap(), reason="Linux bwrap isolation requires Linux/WSL2")
def test_real_bwrap_isolation_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINIAGENT_TEST_SECRET", "top_secret_value")
    runner = SandboxRunner(SandboxConfig(timeout_sec=3.0, max_output_chars=600))

    with runner.workspace_session() as ws1, runner.workspace_session() as ws2:
        assert ws1 != ws2
        res_env = runner.run("printenv MINIAGENT_TEST_SECRET || echo CLEAN", workdir=ws1)
        assert res_env.exit_code == 0
        assert "top_secret_value" not in res_env.stdout
        assert "CLEAN" in res_env.stdout

        res_write = runner.run("echo hello > created.txt && pwd", workdir=ws1)
        assert res_write.exit_code == 0
        assert (ws1 / "created.txt").read_text(encoding="utf-8").strip() == "hello"
        assert not (ws2 / "created.txt").exists()
        assert "/workspace" in res_write.stdout

        res_timeout = runner.run("sleep 5", workdir=ws1)
        assert res_timeout.timed_out is True
        assert res_timeout.exit_code == 124

        res_py = runner.run("command -v python && python -m pytest --version", workdir=ws1)
        assert res_py.exit_code == 0, res_py.stderr
        assert "pytest" in res_py.stdout

        repo_env = Path(__file__).resolve().parent.parent / ".env"
        res_no_leak = runner.run(f'test ! -e "{repo_env}" && echo SAFE', workdir=ws1)
        assert res_no_leak.exit_code == 0
        assert "SAFE" in res_no_leak.stdout
