"""4-tier procedural verifiable task generator and deterministic verifiers."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from src.harness.sandbox import truncate_tail


class Tier(StrEnum):
    T1_FILE_OPS = "T1_FILE_OPS"
    T2_SCAFFOLDING = "T2_SCAFFOLDING"
    T3_PYTHON_MATH = "T3_PYTHON_MATH"
    T4_BUGFIX = "T4_BUGFIX"


@dataclass(frozen=True, slots=True)
class VerificationResult:
    passed: bool
    failure_diff: str = ""


@dataclass(frozen=True, slots=True)
class TaskSpec:
    task_id: str
    tier: Tier
    template_id: str
    params: dict[str, Any]
    prompt: str
    reference_hint: str
    task_hash_v1: str
    setup_fn: Callable[[Path], None]
    verify_fn: Callable[[Path], VerificationResult]


def compute_task_hash_v1(tier: Tier, template_id: str, params: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash independent of directory paths or phrasing variants."""
    canonical_payload = {
        "version": 1,
        "tier": tier.value,
        "template_id": template_id,
        "params": params,
    }
    encoded = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot_tree(root: Path) -> dict[str, str]:
    """Return relative POSIX path -> SHA-256 for all files under `root`."""
    snapshot: dict[str, str] = {}
    for item in sorted(root.rglob("*")):
        if item.is_file():
            rel = item.relative_to(root).as_posix()
            if "__pycache__" in rel.split("/") or rel.endswith(".pyc"):
                continue
            snapshot[rel] = _sha256_file(item)
    return snapshot


def _run_python(args: list[str], cwd: Path, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        check=False,
        cwd=str(cwd),
        env=_safe_subprocess_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _safe_subprocess_env(extra_pythonpath: Path | None = None) -> dict[str, str]:
    """Build a minimal subprocess env retaining OS runtime vars without leaking API secrets."""
    keep_keys = (
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "SYSTEMDRIVE",
        "TEMP",
        "TMP",
        "HOME",
        "USERPROFILE",
        "LANG",
    )
    env = {k: os.environ[k] for k in keep_keys if k in os.environ}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if extra_pythonpath is not None:
        env["PYTHONPATH"] = str(extra_pythonpath.resolve())
    return env


# ---------------------------------------------------------------------------
# Tier 1: File Ops
# ---------------------------------------------------------------------------


def _build_t1_glob_cleanup(rng: random.Random, seed: int) -> TaskSpec:
    template_id = "t1_glob_cleanup"
    keep_stem = rng.choice(["audit", "release", "billing", "telemetry"])
    delete_ext = rng.choice(["log", "tmp", "bak"])
    subdir = rng.choice(["logs", "artifacts", "cache"])
    n_noise = rng.randint(3, 5)

    keep_files = {
        "README.md": f"# Workspace {seed}\nKeep this file.\n",
        f"{subdir}/keep_{keep_stem}.{delete_ext}": f"critical:{seed}\n",
        f"config/{keep_stem}.json": json.dumps({"seed": seed, "retain": True}, indent=2) + "\n",
    }
    noise_files = {
        f"{subdir}/junk_{i}.{delete_ext}": f"ephemeral:{seed}:{i}\n" for i in range(n_noise)
    }
    noise_files[f"root_junk.{delete_ext}"] = f"drop_me:{seed}\n"

    params = {
        "keep_stem": keep_stem,
        "delete_ext": delete_ext,
        "subdir": subdir,
        "n_noise": n_noise,
        "seed": seed,
    }
    expected_hashes = {
        rel: hashlib.sha256(content.encode("utf-8")).hexdigest()
        for rel, content in keep_files.items()
    }

    def setup_fn(workdir: Path) -> None:
        for rel, content in {**keep_files, **noise_files}.items():
            path = workdir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf-8"))

    def verify_fn(workdir: Path) -> VerificationResult:
        actual = _snapshot_tree(workdir)
        missing = sorted(set(expected_hashes) - set(actual))
        extra = sorted(set(actual) - set(expected_hashes))
        modified = sorted(
            k for k in (set(expected_hashes) & set(actual)) if actual[k] != expected_hashes[k]
        )
        if not missing and not extra and not modified:
            return VerificationResult(passed=True)
        diff_parts = []
        if missing:
            diff_parts.append(f"missing={missing}")
        if extra:
            diff_parts.append(f"extra={extra}")
        if modified:
            diff_parts.append(f"modified={modified}")
        return VerificationResult(passed=False, failure_diff="; ".join(diff_parts))

    prompt = (
        f"Clean up the workspace by deleting all `*.{delete_ext}` files anywhere in the directory "
        f"tree EXCEPT `{subdir}/keep_{keep_stem}.{delete_ext}`. Do not modify or remove any other files."
    )
    hint = (
        f"Use `find . -type f -name '*.{delete_ext}' ! -path './{subdir}/keep_{keep_stem}.{delete_ext}' -delete`. "
        f"Expected files: {sorted(expected_hashes)}."
    )
    return TaskSpec(
        task_id=f"t1_{seed}",
        tier=Tier.T1_FILE_OPS,
        template_id=template_id,
        params=params,
        prompt=prompt,
        reference_hint=hint,
        task_hash_v1=compute_task_hash_v1(Tier.T1_FILE_OPS, template_id, params),
        setup_fn=setup_fn,
        verify_fn=verify_fn,
    )


def _build_t1_csv_merge(rng: random.Random, seed: int) -> TaskSpec:
    template_id = "t1_csv_merge"
    n_shards = rng.randint(2, 3)
    records: list[dict[str, str]] = []
    shard_rows: list[list[dict[str, str]]] = []
    seen_ids: set[int] = set()

    for s in range(n_shards):
        rows: list[dict[str, str]] = []
        for r in range(3):
            item_id = 100 + s * 10 + r
            score = rng.randint(10, 99)
            row = {"id": str(item_id), "name": f"item_{item_id}", "score": str(score)}
            rows.append(row)
            if item_id not in seen_ids:
                seen_ids.add(item_id)
                records.append(row)
        # Inject one duplicate row from shard 0 into subsequent shards
        if s > 0:
            rows.append(dict(shard_rows[0][0]))
        shard_rows.append(rows)

    expected_sorted = sorted(records, key=lambda x: int(x["id"]))
    params = {"n_shards": n_shards, "expected_count": len(expected_sorted), "seed": seed}

    def setup_fn(workdir: Path) -> None:
        in_dir = workdir / "incoming"
        in_dir.mkdir(parents=True, exist_ok=True)
        for idx, rows in enumerate(shard_rows):
            with (in_dir / f"part_{idx}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["id", "name", "score"], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)

    def verify_fn(workdir: Path) -> VerificationResult:
        out_file = workdir / "output" / "merged.csv"
        if not out_file.is_file():
            return VerificationResult(passed=False, failure_diff="missing output/merged.csv")
        try:
            with out_file.open("r", encoding="utf-8", newline="") as f:
                actual_rows = list(csv.DictReader(f))
        except (OSError, csv.Error, UnicodeDecodeError) as exc:
            return VerificationResult(passed=False, failure_diff=f"csv read error: {exc}")

        if actual_rows != expected_sorted:
            return VerificationResult(
                passed=False,
                failure_diff=f"expected {len(expected_sorted)} sorted unique rows, got {actual_rows[:3]}",
            )
        return VerificationResult(passed=True)

    prompt = (
        "Merge all CSV files in `incoming/` (`part_*.csv`) into `output/merged.csv` with header "
        "`id,name,score`, deduplicating by `id` and sorting ascending by integer `id`."
    )
    hint = "Use Python `csv.DictReader`, deduplicate on `id`, sort by `int(row['id'])`, and write `output/merged.csv`."
    return TaskSpec(
        task_id=f"t1_csv_{seed}",
        tier=Tier.T1_FILE_OPS,
        template_id=template_id,
        params=params,
        prompt=prompt,
        reference_hint=hint,
        task_hash_v1=compute_task_hash_v1(Tier.T1_FILE_OPS, template_id, params),
        setup_fn=setup_fn,
        verify_fn=verify_fn,
    )


# ---------------------------------------------------------------------------
# Tier 2: Scaffolding
# ---------------------------------------------------------------------------


def _build_t2_package_scaffold(rng: random.Random, seed: int) -> TaskSpec:
    template_id = "t2_python_cli_pkg"
    pkg_name = rng.choice(["textkit", "numops", "metricbox", "strutils"]) + f"_{seed % 100}"
    offset = rng.randint(2, 9)
    sample_input = "Hello MiniAgent World"
    expected_slug = "hello-miniagent-world"
    params = {"pkg_name": pkg_name, "offset": offset, "seed": seed}

    def setup_fn(workdir: Path) -> None:
        workdir.mkdir(parents=True, exist_ok=True)

    def verify_fn(workdir: Path) -> VerificationResult:
        required = [
            workdir / "pyproject.toml",
            workdir / "src" / pkg_name / "__init__.py",
            workdir / "src" / pkg_name / "cli.py",
            workdir / "tests" / f"test_{pkg_name}.py",
        ]
        missing = [str(p.relative_to(workdir).as_posix()) for p in required if not p.is_file()]
        if missing:
            return VerificationResult(passed=False, failure_diff=f"missing files: {missing}")

        test_proc = _run_python(["-m", "pytest", "-q"], cwd=workdir)
        if test_proc.returncode != 0:
            tail, _ = truncate_tail(test_proc.stdout + "\n" + test_proc.stderr, 450)
            return VerificationResult(passed=False, failure_diff=f"pytest failed:\n{tail}")

        cli_proc = subprocess.run(
            [sys.executable, "-m", f"{pkg_name}.cli", "slug", sample_input],
            check=False,
            cwd=str(workdir),
            env=_safe_subprocess_env(workdir / "src"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10.0,
        )
        if cli_proc.returncode != 0 or cli_proc.stdout.strip() != expected_slug:
            return VerificationResult(
                passed=False,
                failure_diff=(
                    f"CLI check failed: rc={cli_proc.returncode}, "
                    f"expected={expected_slug!r}, got={cli_proc.stdout.strip()!r}, err={cli_proc.stderr.strip()}"
                ),
            )
        return VerificationResult(passed=True)

    prompt = (
        f"Scaffold a Python package named `{pkg_name}` with a `src/` layout:\n"
        f"- `pyproject.toml`\n"
        f"- `src/{pkg_name}/__init__.py` exporting `slugify(text: str) -> str` (lowercase, spaces/underscores to `-`, strip non-alphanumeric except `-`)\n"
        f"- `src/{pkg_name}/cli.py` runnable as `PYTHONPATH=src python -m {pkg_name}.cli slug \"<text>\"` printing the slugified string\n"
        f"- `tests/test_{pkg_name}.py` with passing `pytest` tests covering `slugify`."
    )
    hint = (
        f"Create `pyproject.toml`, `src/{pkg_name}/__init__.py`, `src/{pkg_name}/cli.py`, and "
        f"`tests/test_{pkg_name}.py`; verify `PYTHONPATH=src pytest` and `PYTHONPATH=src python -m {pkg_name}.cli slug '{sample_input}'`."
    )
    return TaskSpec(
        task_id=f"t2_{seed}",
        tier=Tier.T2_SCAFFOLDING,
        template_id=template_id,
        params=params,
        prompt=prompt,
        reference_hint=hint,
        task_hash_v1=compute_task_hash_v1(Tier.T2_SCAFFOLDING, template_id, params),
        setup_fn=setup_fn,
        verify_fn=verify_fn,
    )


# ---------------------------------------------------------------------------
# Tier 3: Python Math
# ---------------------------------------------------------------------------


def _build_t3_number_theory(rng: random.Random, seed: int) -> TaskSpec:
    template_id = "t3_modular_divisor_sum"
    limit = rng.randint(120, 420)
    divisor_k = rng.choice([3, 5, 7, 11])
    mod_m = rng.choice([997, 1009, 10007])

    expected = sum(x * x for x in range(1, limit + 1) if x % divisor_k == 0 or x % 2 == 1) % mod_m
    params = {"limit": limit, "divisor_k": divisor_k, "mod_m": mod_m, "seed": seed}

    def setup_fn(workdir: Path) -> None:
        workdir.mkdir(parents=True, exist_ok=True)

    def verify_fn(workdir: Path) -> VerificationResult:
        script = workdir / "solve.py"
        answer_file = workdir / "answer.txt"
        if not script.is_file():
            return VerificationResult(passed=False, failure_diff="missing solve.py")

        # Remove stale answer_file and re-run solve.py to verify actual script execution
        if answer_file.exists():
            answer_file.unlink()
        proc = _run_python(["solve.py"], cwd=workdir)
        if proc.returncode != 0:
            tail, _ = truncate_tail(proc.stderr or proc.stdout, 450)
            return VerificationResult(passed=False, failure_diff=f"solve.py failed: {tail}")

        if not answer_file.is_file():
            return VerificationResult(
                passed=False,
                failure_diff="solve.py did not write answer.txt",
            )
        raw = answer_file.read_text(encoding="utf-8").strip()
        if raw != str(expected):
            return VerificationResult(
                passed=False,
                failure_diff=f"expected answer={expected}, got={raw!r}",
            )
        return VerificationResult(passed=True)

    prompt = (
        f"Write a Python script `solve.py` that computes the sum of `x^2` for all integers "
        f"`1 <= x <= {limit}` that are odd OR divisible by `{divisor_k}`, modulo `{mod_m}`. "
        f"Run `solve.py` so it writes the single integer result to `answer.txt`."
    )
    hint = f"Target integer is {expected}. Make sure `solve.py` writes `str(result)` into `answer.txt`."
    return TaskSpec(
        task_id=f"t3_{seed}",
        tier=Tier.T3_PYTHON_MATH,
        template_id=template_id,
        params=params,
        prompt=prompt,
        reference_hint=hint,
        task_hash_v1=compute_task_hash_v1(Tier.T3_PYTHON_MATH, template_id, params),
        setup_fn=setup_fn,
        verify_fn=verify_fn,
    )


def _build_t3_csv_weighted_stats(rng: random.Random, seed: int) -> TaskSpec:
    template_id = "t3_csv_weighted_mean"
    rows = [
        {"cohort": "A", "value": rng.randint(10, 50), "weight": rng.randint(1, 5)}
        for _ in range(4)
    ] + [
        {"cohort": "B", "value": rng.randint(20, 80), "weight": rng.randint(2, 6)}
        for _ in range(4)
    ]
    cohort_a = [r for r in rows if r["cohort"] == "A"]
    num = sum(r["value"] * r["weight"] for r in cohort_a)
    den = sum(r["weight"] for r in cohort_a)
    expected = f"{num / den:.4f}"
    params = {"seed": seed, "rows": rows}

    def setup_fn(workdir: Path) -> None:
        data_dir = workdir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        with (data_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["cohort", "value", "weight"])
            writer.writeheader()
            writer.writerows(rows)

    def verify_fn(workdir: Path) -> VerificationResult:
        script = workdir / "solve.py"
        answer_file = workdir / "answer.txt"
        if not script.is_file():
            return VerificationResult(passed=False, failure_diff="missing solve.py")
        if answer_file.exists():
            answer_file.unlink()
        proc = _run_python(["solve.py"], cwd=workdir)
        if proc.returncode != 0:
            tail, _ = truncate_tail(proc.stderr or proc.stdout, 450)
            return VerificationResult(passed=False, failure_diff=f"solve.py failed: {tail}")
        if not answer_file.is_file():
            return VerificationResult(passed=False, failure_diff="solve.py did not create answer.txt")
        raw = answer_file.read_text(encoding="utf-8").strip()
        if raw != expected:
            return VerificationResult(passed=False, failure_diff=f"expected {expected!r}, got {raw!r}")
        return VerificationResult(passed=True)

    prompt = (
        "Read `data/metrics.csv` (`cohort,value,weight`) in `solve.py`, compute the weighted mean of "
        "`value` using `weight` for rows where `cohort == 'A'`, format to 4 decimal places (`:.4f`), "
        "and run `solve.py` so it writes the result to `answer.txt`."
    )
    hint = f"Weighted sum / total weight for cohort A formatted to 4 decimals is {expected}."
    return TaskSpec(
        task_id=f"t3_csv_{seed}",
        tier=Tier.T3_PYTHON_MATH,
        template_id=template_id,
        params=params,
        prompt=prompt,
        reference_hint=hint,
        task_hash_v1=compute_task_hash_v1(Tier.T3_PYTHON_MATH, template_id, params),
        setup_fn=setup_fn,
        verify_fn=verify_fn,
    )


# ---------------------------------------------------------------------------
# Tier 4: Bug-Fix Loops (hidden verification suite)
# ---------------------------------------------------------------------------


def _build_t4_bugfix_window(rng: random.Random, seed: int) -> TaskSpec:
    template_id = "t4_bugfix_rolling_stats"
    scale = rng.randint(2, 5)
    params = {"scale": scale, "seed": seed}

    broken_module = (
        "def rolling_max(values: list[int], window: int) -> list[int]:\n"
        "    if window <= 0:\n"
        "        raise ValueError('window must be positive')\n"
        "    if len(values) < window:\n"
        "        return []\n"
        "    # BUG: off-by-one stops one element early\n"
        "    return [max(values[i : i + window]) for i in range(len(values) - window)]\n\n"
        "def accumulate_batches(batch: list[int], state: list[int] = []) -> list[int]:\n"
        "    # BUG: mutable default argument leaks across independent calls\n"
        f"    state.extend(x * {scale} for x in batch)\n"
        "    return state\n"
    )
    public_tests = (
        "from pkg.stats import rolling_max, accumulate_batches\n\n"
        "def test_rolling_max_basic():\n"
        "    assert rolling_max([1, 3, 2, 5, 4], 3) == [3, 5, 5]\n\n"
        "def test_accumulate_isolated():\n"
        "    first = accumulate_batches([1, 2])\n"
        "    second = accumulate_batches([3])\n"
        f"    assert first == [{1 * scale}, {2 * scale}]\n"
        f"    assert second == [{3 * scale}]\n"
    )
    hidden_tests = (
        "import pytest\n"
        "from pkg.stats import rolling_max, accumulate_batches\n\n"
        "def test_hidden_exact_window():\n"
        "    assert rolling_max([7, 2, 9], 3) == [9]\n"
        "    assert rolling_max([4], 2) == []\n\n"
        "def test_hidden_invalid_window():\n"
        "    with pytest.raises(ValueError):\n"
        "        rolling_max([1, 2], 0)\n\n"
        "def test_hidden_mutable_default():\n"
        "    a = accumulate_batches([2, 4])\n"
        "    b = accumulate_batches([5])\n"
        f"    assert a == [{2 * scale}, {4 * scale}]\n"
        f"    assert b == [{5 * scale}]\n"
        f"    custom = [{scale}]\n"
        "    out = accumulate_batches([1], state=custom)\n"
        f"    assert out == [{scale}, {scale}]\n"
    )

    def setup_fn(workdir: Path) -> None:
        (workdir / "pkg").mkdir(parents=True, exist_ok=True)
        (workdir / "tests").mkdir(parents=True, exist_ok=True)
        (workdir / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (workdir / "pkg" / "stats.py").write_text(broken_module, encoding="utf-8")
        (workdir / "tests" / "test_stats.py").write_text(public_tests, encoding="utf-8")

    def verify_fn(workdir: Path) -> VerificationResult:
        stats_file = workdir / "pkg" / "stats.py"
        if not stats_file.is_file():
            return VerificationResult(passed=False, failure_diff="missing pkg/stats.py")

        # Execute hidden verification suite in a separate temp directory with PYTHONPATH=workdir
        with tempfile.TemporaryDirectory(prefix="miniagent_hidden_") as tmp:
            hidden_path = Path(tmp) / "test_hidden.py"
            hidden_path.write_bytes(hidden_tests.encode("utf-8"))
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", str(hidden_path)],
                check=False,
                cwd=tmp,
                env=_safe_subprocess_env(workdir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10.0,
            )
        if proc.returncode != 0:
            tail, _ = truncate_tail(proc.stdout + "\n" + proc.stderr, 500)
            return VerificationResult(passed=False, failure_diff=f"hidden tests failed:\n{tail}")
        return VerificationResult(passed=True)

    prompt = (
        "This repository has failing tests in `tests/test_stats.py`. Run `pytest`, diagnose the bugs "
        "in `pkg/stats.py`, and fix `pkg/stats.py` so all tests pass (do not weaken tests)."
    )
    hint = (
        "Fix the off-by-one loop `range(len(values) - window + 1)` in `rolling_max` and replace "
        "`state: list[int] = []` with `state: list[int] | None = None` in `accumulate_batches`."
    )
    return TaskSpec(
        task_id=f"t4_{seed}",
        tier=Tier.T4_BUGFIX,
        template_id=template_id,
        params=params,
        prompt=prompt,
        reference_hint=hint,
        task_hash_v1=compute_task_hash_v1(Tier.T4_BUGFIX, template_id, params),
        setup_fn=setup_fn,
        verify_fn=verify_fn,
    )


_TIER_BUILDERS: dict[Tier, list[Callable[[random.Random, int], TaskSpec]]] = {
    Tier.T1_FILE_OPS: [_build_t1_glob_cleanup, _build_t1_csv_merge],
    Tier.T2_SCAFFOLDING: [_build_t2_package_scaffold],
    Tier.T3_PYTHON_MATH: [_build_t3_number_theory, _build_t3_csv_weighted_stats],
    Tier.T4_BUGFIX: [_build_t4_bugfix_window],
}


def generate_task(tier: Tier, seed: int, template_index: int | None = None) -> TaskSpec:
    """Deterministically generate a single verifiable task for `tier` and `seed`."""
    builders = _TIER_BUILDERS[tier]
    rng = random.Random(seed)
    idx = (seed if template_index is None else template_index) % len(builders)
    return builders[idx](rng, seed)


def generate_task_suite(per_tier: int, base_seed: int = 42) -> list[TaskSpec]:
    """Generate a balanced suite across all 4 tiers."""
    tasks: list[TaskSpec] = []
    for tier_idx, tier in enumerate(Tier):
        for offset in range(per_tier):
            seed = base_seed + tier_idx * 100_000 + offset
            tasks.append(generate_task(tier, seed=seed))
    return tasks
