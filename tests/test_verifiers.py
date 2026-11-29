"""Tests for deterministic procedural tasks, canonical hashes, and anti-cheat verifiers."""

from __future__ import annotations

import csv
from pathlib import Path

from src.harness.tasks import Tier, generate_task, generate_task_suite


def test_canonical_task_hash_determinism() -> None:
    t_a = generate_task(Tier.T1_FILE_OPS, seed=101, template_index=0)
    t_b = generate_task(Tier.T1_FILE_OPS, seed=101, template_index=0)
    t_c = generate_task(Tier.T1_FILE_OPS, seed=102, template_index=0)

    assert t_a.task_hash_v1 == t_b.task_hash_v1
    assert t_a.task_hash_v1 != t_c.task_hash_v1

    suite = generate_task_suite(per_tier=2, base_seed=42)
    assert len(suite) == 8
    assert len({t.task_hash_v1 for t in suite}) == 8


def test_t1_glob_cleanup_verifier(tmp_path: Path) -> None:
    task = generate_task(Tier.T1_FILE_OPS, seed=11, template_index=0)
    ws = tmp_path / "t1_glob"
    task.setup_fn(ws)

    initial = task.verify_fn(ws)
    assert initial.passed is False
    assert "extra=" in initial.failure_diff

    ext = task.params["delete_ext"]
    keep_rel = f"{task.params['subdir']}/keep_{task.params['keep_stem']}.{ext}"
    for p in list(ws.rglob(f"*.{ext}")):
        if p.relative_to(ws).as_posix() != keep_rel:
            p.unlink()

    solved = task.verify_fn(ws)
    assert solved.passed is True, solved.failure_diff

    # Deleting the retained exclusion must fail verification
    (ws / keep_rel).unlink()
    broken = task.verify_fn(ws)
    assert broken.passed is False
    assert "missing=" in broken.failure_diff


def test_t1_csv_merge_verifier(tmp_path: Path) -> None:
    task = generate_task(Tier.T1_FILE_OPS, seed=12, template_index=1)
    ws = tmp_path / "t1_csv"
    task.setup_fn(ws)

    assert task.verify_fn(ws).passed is False

    seen: dict[int, dict[str, str]] = {}
    for p in sorted((ws / "incoming").glob("part_*.csv")):
        with p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                seen[int(row["id"])] = row

    out_dir = ws / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "merged.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "name", "score"])
        writer.writeheader()
        for key in sorted(seen):
            writer.writerow(seen[key])

    assert task.verify_fn(ws).passed is True


def test_t2_package_scaffolding_verifier(tmp_path: Path) -> None:
    task = generate_task(Tier.T2_SCAFFOLDING, seed=21, template_index=0)
    ws = tmp_path / "t2_pkg"
    task.setup_fn(ws)

    initial = task.verify_fn(ws)
    assert initial.passed is False
    assert "missing files" in initial.failure_diff

    pkg = task.params["pkg_name"]
    (ws / "pyproject.toml").write_text(f'[project]\nname = "{pkg}"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "src" / pkg).mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    (ws / "src" / pkg / "__init__.py").write_text(
        "import re\n\n"
        "def slugify(text: str) -> str:\n"
        "    cleaned = re.sub(r'[\\s_]+', '-', text.strip().lower())\n"
        "    return re.sub(r'[^a-z0-9-]', '', cleaned)\n",
        encoding="utf-8",
    )
    (ws / "src" / pkg / "cli.py").write_text(
        "import sys\n"
        f"from {pkg} import slugify\n\n"
        "if __name__ == '__main__':\n"
        "    print(slugify(sys.argv[2]))\n",
        encoding="utf-8",
    )
    (ws / "tests" / f"test_{pkg}.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))\n"
        f"from {pkg} import slugify\n\n"
        "def test_slugify():\n"
        "    assert slugify('Hello MiniAgent World') == 'hello-miniagent-world'\n",
        encoding="utf-8",
    )

    solved = task.verify_fn(ws)
    assert solved.passed is True, solved.failure_diff


def test_t3_python_math_verifiers_require_script_execution(tmp_path: Path) -> None:
    # Template 0: modular divisor sum
    task_math = generate_task(Tier.T3_PYTHON_MATH, seed=31, template_index=0)
    ws1 = tmp_path / "t3_math"
    task_math.setup_fn(ws1)

    assert task_math.verify_fn(ws1).passed is False
    # Writing answer.txt without solve.py must fail
    (ws1 / "answer.txt").write_text("0", encoding="utf-8")
    assert task_math.verify_fn(ws1).passed is False

    limit = task_math.params["limit"]
    k = task_math.params["divisor_k"]
    m = task_math.params["mod_m"]
    (ws1 / "solve.py").write_text(
        "from pathlib import Path\n"
        f"ans = sum(x * x for x in range(1, {limit} + 1) if x % {k} == 0 or x % 2 == 1) % {m}\n"
        "Path('answer.txt').write_text(str(ans), encoding='utf-8')\n",
        encoding="utf-8",
    )
    assert task_math.verify_fn(ws1).passed is True

    # Template 1: CSV weighted mean
    task_csv = generate_task(Tier.T3_PYTHON_MATH, seed=32, template_index=1)
    ws2 = tmp_path / "t3_csv"
    task_csv.setup_fn(ws2)
    assert task_csv.verify_fn(ws2).passed is False

    (ws2 / "solve.py").write_text(
        "import csv\nfrom pathlib import Path\n"
        "with open('data/metrics.csv', encoding='utf-8') as f:\n"
        "    rows = [r for r in csv.DictReader(f) if r['cohort'] == 'A']\n"
        "num = sum(int(r['value']) * int(r['weight']) for r in rows)\n"
        "den = sum(int(r['weight']) for r in rows)\n"
        "Path('answer.txt').write_text(f'{num / den:.4f}', encoding='utf-8')\n",
        encoding="utf-8",
    )
    assert task_csv.verify_fn(ws2).passed is True


def test_t4_bugfix_verifier_blocks_test_deletion_cheat(tmp_path: Path) -> None:
    task = generate_task(Tier.T4_BUGFIX, seed=41, template_index=0)
    ws = tmp_path / "t4_bug"
    task.setup_fn(ws)

    initial = task.verify_fn(ws)
    assert initial.passed is False
    assert "hidden tests failed" in initial.failure_diff

    # Weakening or deleting public tests must NOT pass hidden verifier
    (ws / "tests" / "test_stats.py").write_text("def test_noop(): assert True\n", encoding="utf-8")
    cheated = task.verify_fn(ws)
    assert cheated.passed is False

    scale = task.params["scale"]
    (ws / "pkg" / "stats.py").write_text(
        "def rolling_max(values: list[int], window: int) -> list[int]:\n"
        "    if window <= 0:\n"
        "        raise ValueError('window must be positive')\n"
        "    if len(values) < window:\n"
        "        return []\n"
        "    return [max(values[i : i + window]) for i in range(len(values) - window + 1)]\n\n"
        "def accumulate_batches(batch: list[int], state: list[int] | None = None) -> list[int]:\n"
        "    if state is None:\n"
        "        state = []\n"
        f"    state.extend(x * {scale} for x in batch)\n"
        "    return state\n",
        encoding="utf-8",
    )
    fixed = task.verify_fn(ws)
    assert fixed.passed is True, fixed.failure_diff
