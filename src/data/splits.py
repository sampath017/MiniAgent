"""Leakage-free canonical split builder (train / val / sealed_test) using `task_hash_v1`."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.harness.tasks import (
    TaskSpec,
    Tier,
    generate_task,
    reconstruct_task,
    serialize_task_record,
)
from src.settings import (
    DEFAULT_SEALED_PER_TIER,
    DEFAULT_TRAIN_PER_TIER,
    DEFAULT_VAL_PER_TIER,
    MANIFESTS_DIR,
    SPLITS_DIR,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _generate_unique_split(
    split_name: str,
    per_tier: int,
    seed_base: int,
    seen_hashes: set[str],
    *,
    allow_unseen: bool,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for tier_idx, tier in enumerate(Tier):
        collected = 0
        cursor = 0
        while collected < per_tier:
            seed = seed_base + tier_idx * 1_000_000 + cursor
            cursor += 1
            task = generate_task(tier, seed=seed, allow_unseen=allow_unseen)
            if task.task_hash_v1 in seen_hashes:
                continue
            seen_hashes.add(task.task_hash_v1)
            records.append(serialize_task_record(task, split=split_name))
            collected += 1
    return records


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_splits(
    *,
    splits_dir: Path = SPLITS_DIR,
    manifests_dir: Path = MANIFESTS_DIR,
    train_per_tier: int = DEFAULT_TRAIN_PER_TIER,
    val_per_tier: int = DEFAULT_VAL_PER_TIER,
    sealed_per_tier: int = DEFAULT_SEALED_PER_TIER,
    base_seed: int = 42,
) -> dict[str, Any]:
    """Generate strictly disjoint `train`, `val`, and `sealed_test` JSONL splits + SHA-256 manifest."""
    seen_hashes: set[str] = set()

    train_rows = _generate_unique_split(
        "train", train_per_tier, base_seed, seen_hashes, allow_unseen=False
    )
    val_rows = _generate_unique_split(
        "val", val_per_tier, base_seed + 10_000_000, seen_hashes, allow_unseen=False
    )
    sealed_rows = _generate_unique_split(
        "sealed_test", sealed_per_tier, base_seed + 20_000_000, seen_hashes, allow_unseen=True
    )

    train_hashes = {r["task_hash_v1"] for r in train_rows}
    val_hashes = {r["task_hash_v1"] for r in val_rows}
    sealed_hashes = {r["task_hash_v1"] for r in sealed_rows}
    assert train_hashes.isdisjoint(val_hashes)
    assert train_hashes.isdisjoint(sealed_hashes)
    assert val_hashes.isdisjoint(sealed_hashes)

    train_path = splits_dir / "train_tasks.jsonl"
    val_path = splits_dir / "val_tasks.jsonl"
    sealed_path = splits_dir / "sealed_test.jsonl"
    _write_jsonl(train_path, train_rows)
    _write_jsonl(val_path, val_rows)
    _write_jsonl(sealed_path, sealed_rows)

    def _split_stats(rows: list[dict[str, Any]], path: Path) -> dict[str, Any]:
        return {
            "path": str(path),
            "count": len(rows),
            "sha256": _sha256_file(path),
            "by_tier": dict(sorted(Counter(r["tier"] for r in rows).items())),
            "by_template": dict(sorted(Counter(r["template_id"] for r in rows).items())),
        }

    manifest: dict[str, Any] = {
        "version": 1,
        "base_seed": base_seed,
        "disjoint_task_hash_v1": True,
        "splits": {
            "train": _split_stats(train_rows, train_path),
            "val": _split_stats(val_rows, val_path),
            "sealed_test": _split_stats(sealed_rows, sealed_path),
        },
    }
    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests_dir / "tasks_v1.json"
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def select_stratified_records(
    records: Sequence[dict[str, Any]],
    *,
    limit: int | None = None,
    tier_weights: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Select up to `limit` records via deterministic tier-weighted round-robin."""
    if not records:
        return []
    if (limit is None or limit >= len(records)) and not tier_weights:
        return list(records)

    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_tier[str(rec.get("tier") or "UNKNOWN")].append(rec)

    tiers = list(by_tier.keys())
    cursors = {t: 0 for t in tiers}
    credits = {t: 0.0 for t in tiers}
    weights = {t: max(0.0, float((tier_weights or {}).get(t, 1.0))) for t in tiers}
    target = len(records) if (limit is None or limit <= 0) else min(limit, len(records))

    selected: list[dict[str, Any]] = []
    while len(selected) < target:
        available_tiers = [t for t in tiers if cursors[t] < len(by_tier[t]) and weights[t] > 0.0]
        if not available_tiers:
            break
        if not tier_weights:
            for t in available_tiers:
                if len(selected) >= target:
                    break
                selected.append(by_tier[t][cursors[t]])
                cursors[t] += 1
            continue

        progressed = False
        for t in available_tiers:
            credits[t] += weights[t]
            while credits[t] >= 1.0 - 1e-9 and cursors[t] < len(by_tier[t]) and len(selected) < target:
                selected.append(by_tier[t][cursors[t]])
                cursors[t] += 1
                credits[t] -= 1.0
                progressed = True
        if not progressed:
            best_t = max(available_tiers, key=lambda t: credits[t])
            selected.append(by_tier[best_t][cursors[best_t]])
            cursors[best_t] += 1
            credits[best_t] = 0.0
    return selected


def load_stratified_tasks(
    split_path: Path,
    *,
    limit: int | None = None,
    tier_weights: Mapping[str, float] | None = None,
) -> list[TaskSpec]:
    """Load `TaskSpec` records with balanced (or tier-weighted) representation across tiers."""
    rows: list[dict[str, Any]] = []
    with split_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    chosen = select_stratified_records(rows, limit=limit, tier_weights=tier_weights)
    return [reconstruct_task(r) for r in chosen]


def load_split_tasks(split_path: Path, *, limit: int | None = None) -> list[TaskSpec]:
    """Load and reconstruct deterministic `TaskSpec` objects from a split JSONL file."""
    tasks: list[TaskSpec] = []
    with split_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            tasks.append(reconstruct_task(json.loads(line)))
            if limit is not None and len(tasks) >= limit:
                break
    return tasks
