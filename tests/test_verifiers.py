"""Tests for deterministic procedural tasks, canonical hashes, and anti-cheat verifiers."""

from __future__ import annotations

import csv
from pathlib import Path

from src.harness.tasks import Tier, _run_hidden_pytest, generate_task, generate_task_suite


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


def test_unseen_and_extended_templates_across_tiers(tmp_path: Path) -> None:
    import json as _json

    # T1 template 2: JSON tree reorg
    t1_json = generate_task(Tier.T1_FILE_OPS, seed=13, template_index=2)
    ws_t1 = tmp_path / "t1_json"
    t1_json.setup_fn(ws_t1)
    assert t1_json.verify_fn(ws_t1).passed is False
    summary = []
    for p in sorted((ws_t1 / "raw").rglob("*.json")):
        rec = _json.loads(p.read_text(encoding="utf-8"))
        if rec["active"]:
            summary.append({"id": rec["id"], "dept": rec["dept"], "total": rec["total"]})
        dest = ws_t1 / "archive" / p.relative_to(ws_t1 / "raw")
        dest.parent.mkdir(parents=True, exist_ok=True)
        p.replace(dest)
    summary.sort(key=lambda x: int(x["id"]))
    (ws_t1 / "output").mkdir(parents=True, exist_ok=True)
    (ws_t1 / "output" / "summary.json").write_text(_json.dumps(summary), encoding="utf-8")
    assert t1_json.verify_fn(ws_t1).passed is True

    # T2 template 1: stats CLI package
    t2_stats = generate_task(Tier.T2_SCAFFOLDING, seed=22, template_index=1)
    ws_t2 = tmp_path / "t2_stats"
    t2_stats.setup_fn(ws_t2)
    assert t2_stats.verify_fn(ws_t2).passed is False
    pkg2 = t2_stats.params["pkg_name"]
    (ws_t2 / "pyproject.toml").write_text(f'[project]\nname = "{pkg2}"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws_t2 / "src" / pkg2).mkdir(parents=True, exist_ok=True)
    (ws_t2 / "tests").mkdir(parents=True, exist_ok=True)
    (ws_t2 / "src" / pkg2 / "__init__.py").write_text(
        "def summarize(values):\n"
        "    return {'count': len(values), 'sum': sum(values), 'mean': sum(values) / len(values), 'min': min(values), 'max': max(values)}\n",
        encoding="utf-8",
    )
    (ws_t2 / "src" / pkg2 / "cli.py").write_text(
        "import sys\n"
        f"from {pkg2} import summarize\n\n"
        "if __name__ == '__main__':\n"
        "    vals = [float(x) for x in sys.argv[2:]]\n"
        "    print(f\"{summarize(vals)['mean']:.2f}\")\n",
        encoding="utf-8",
    )
    (ws_t2 / "tests" / f"test_{pkg2}.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))\n"
        f"from {pkg2} import summarize\n\n"
        "def test_summarize():\n"
        "    assert summarize([2.0, 4.0])['mean'] == 3.0\n",
        encoding="utf-8",
    )
    assert t2_stats.verify_fn(ws_t2).passed is True

    # T3 template 2: grid combinatorics DP
    t3_dp = generate_task(Tier.T3_PYTHON_MATH, seed=33, template_index=2)
    ws_t3 = tmp_path / "t3_dp"
    t3_dp.setup_fn(ws_t3)
    assert t3_dp.verify_fn(ws_t3).passed is False
    rows = t3_dp.params["rows"]
    cols = t3_dp.params["cols"]
    blocked = t3_dp.params["blocked"]
    mod_m = t3_dp.params["mod_m"]
    (ws_t3 / "solve.py").write_text(
        "from pathlib import Path\n"
        f"rows, cols, mod_m = {rows}, {cols}, {mod_m}\n"
        f"blocked = {{tuple(x) for x in {blocked}}}\n"
        "dp = [[0] * cols for _ in range(rows)]\n"
        "dp[0][0] = 1\n"
        "for r in range(rows):\n"
        "    for c in range(cols):\n"
        "        if (r, c) in blocked:\n"
        "            dp[r][c] = 0\n"
        "            continue\n"
        "        if r > 0: dp[r][c] = (dp[r][c] + dp[r - 1][c]) % mod_m\n"
        "        if c > 0: dp[r][c] = (dp[r][c] + dp[r][c - 1]) % mod_m\n"
        "Path('answer.txt').write_text(str(dp[rows - 1][cols - 1]), encoding='utf-8')\n",
        encoding="utf-8",
    )
    assert t3_dp.verify_fn(ws_t3).passed is True

    # T4 template 1 & 2: intervals + TTL cache
    t4_int = generate_task(Tier.T4_BUGFIX, seed=42, template_index=1)
    ws_int = tmp_path / "t4_int"
    t4_int.setup_fn(ws_int)
    assert t4_int.verify_fn(ws_int).passed is False
    (ws_int / "pkg" / "intervals.py").write_text(
        "def merge_intervals(intervals):\n"
        "    if not intervals:\n"
        "        return []\n"
        "    ordered = sorted(intervals)\n"
        "    merged = [ordered[0]]\n"
        "    for start, end in ordered[1:]:\n"
        "        ps, pe = merged[-1]\n"
        "        if start <= pe:\n"
        "            merged[-1] = (ps, max(pe, end))\n"
        "        else:\n"
        "            merged.append((start, end))\n"
        "    return merged\n",
        encoding="utf-8",
    )
    assert t4_int.verify_fn(ws_int).passed is True

    t4_ttl = generate_task(Tier.T4_BUGFIX, seed=43, template_index=2)
    ws_ttl = tmp_path / "t4_ttl"
    t4_ttl.setup_fn(ws_ttl)
    assert t4_ttl.verify_fn(ws_ttl).passed is False
    (ws_ttl / "pkg" / "cache.py").write_text(
        "from collections import OrderedDict\n\n"
        "class TTLCache:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        self.capacity = capacity\n"
        "        self._store = OrderedDict()\n"
        "    def set(self, key: str, value: object, now: int, ttl: int) -> None:\n"
        "        self._store[key] = (value, now + ttl)\n"
        "        self._store.move_to_end(key)\n"
        "        if len(self._store) > self.capacity:\n"
        "            self._store.popitem(last=False)\n"
        "    def get(self, key: str, now: int) -> object | None:\n"
        "        if key not in self._store:\n"
        "            return None\n"
        "        val, exp = self._store[key]\n"
        "        if now >= exp:\n"
        "            del self._store[key]\n"
        "            return None\n"
        "        self._store.move_to_end(key)\n"
        "        return val\n",
        encoding="utf-8",
    )
    assert t4_ttl.verify_fn(ws_ttl).passed is True


def test_hidden_pytest_timeout_returns_failed_result(tmp_path: Path) -> None:
    res = _run_hidden_pytest(
        tmp_path,
        "import time\n\ndef test_hang():\n    time.sleep(2)\n",
        timeout=0.2,
    )
    assert res.passed is False
    assert "timed out" in res.failure_diff


def test_t2_verifier_sets_src_pythonpath_for_pytest(tmp_path: Path) -> None:
    t2 = generate_task(Tier.T2_SCAFFOLDING, seed=42, template_index=0)
    ws = tmp_path / "t2_src_pp"
    t2.setup_fn(ws)
    pkg = t2.params["pkg_name"]
    (ws / "pyproject.toml").write_text(f'[project]\nname = "{pkg}"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "src" / pkg).mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    (ws / "src" / pkg / "__init__.py").write_text(
        "import re\n"
        "def slugify(text: str) -> str:\n"
        "    s = text.lower().replace(' ', '-').replace('_', '-')\n"
        "    return re.sub(r'[^a-z0-9-]', '', s)\n",
        encoding="utf-8",
    )
    (ws / "src" / pkg / "cli.py").write_text(
        f"import sys\nfrom {pkg} import slugify\n"
        "if __name__ == '__main__':\n"
        "    print(slugify(sys.argv[2]))\n",
        encoding="utf-8",
    )
    # Normal pytest import without sys.path hacks must succeed
    (ws / "tests" / f"test_{pkg}.py").write_text(
        f"from {pkg} import slugify\n"
        "def test_slug():\n"
        "    assert slugify('Hello MiniAgent_World!') == 'hello-miniagent-world'\n",
        encoding="utf-8",
    )
    ver = t2.verify_fn(ws)
    assert ver.passed is True, ver.failure_diff
