"""Tests for canonical task_hash_v1 splits, disjointness, and JSONL reconstruction."""

from __future__ import annotations

import json
from pathlib import Path

from src.data.splits import build_splits, load_split_tasks, load_stratified_tasks


def test_build_splits_disjoint_and_reconstructs_verifiers(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    manifests_dir = tmp_path / "manifests"

    manifest = build_splits(
        splits_dir=splits_dir,
        manifests_dir=manifests_dir,
        train_per_tier=6,
        val_per_tier=3,
        sealed_per_tier=4,
        base_seed=100,
    )

    assert manifest["disjoint_task_hash_v1"] is True
    assert manifest["splits"]["train"]["count"] == 24
    assert manifest["splits"]["val"]["count"] == 12
    assert manifest["splits"]["sealed_test"]["count"] == 16

    # Sealed test includes unseen template combinations (e.g. t1_tree_reorg_json, t4_bugfix_ttl_cache)
    sealed_templates = manifest["splits"]["sealed_test"]["by_template"]
    assert "t1_tree_reorg_json" in sealed_templates
    assert "t4_bugfix_ttl_cache" in sealed_templates

    train_tasks = load_split_tasks(splits_dir / "train_tasks.jsonl")
    val_tasks = load_split_tasks(splits_dir / "val_tasks.jsonl")
    sealed_tasks = load_split_tasks(splits_dir / "sealed_test.jsonl")

    train_h = {t.task_hash_v1 for t in train_tasks}
    val_h = {t.task_hash_v1 for t in val_tasks}
    sealed_h = {t.task_hash_v1 for t in sealed_tasks}

    assert len(train_h) == 24
    assert len(val_h) == 12
    assert len(sealed_h) == 16
    assert train_h.isdisjoint(val_h)
    assert train_h.isdisjoint(sealed_h)
    assert val_h.isdisjoint(sealed_h)

    # Reconstructed tasks must have working setup_fn & verify_fn
    sample_task = sealed_tasks[0]
    ws = tmp_path / "ws_sample"
    sample_task.setup_fn(ws)
    assert sample_task.verify_fn(ws).passed is False

    manifest_disk = json.loads((manifests_dir / "tasks_v1.json").read_text(encoding="utf-8"))
    assert manifest_disk["splits"]["sealed_test"]["sha256"] == manifest["splits"]["sealed_test"]["sha256"]


def test_load_stratified_tasks_and_weighted_selection(tmp_path: Path) -> None:
    from collections import Counter

    splits_dir = tmp_path / "splits"
    build_splits(
        splits_dir=splits_dir,
        manifests_dir=tmp_path / "manifests",
        train_per_tier=6,
        val_per_tier=2,
        sealed_per_tier=2,
        base_seed=55,
    )
    balanced = load_stratified_tasks(splits_dir / "train_tasks.jsonl", limit=8)
    counts = Counter(t.tier.value for t in balanced)
    assert len(balanced) == 8
    assert all(v == 2 for v in counts.values())

    weighted = load_stratified_tasks(
        splits_dir / "train_tasks.jsonl",
        limit=14,
        tier_weights={"T1_FILE_OPS": 1, "T2_SCAFFOLDING": 3, "T3_PYTHON_MATH": 1, "T4_BUGFIX": 2},
    )
    w_counts = Counter(t.tier.value for t in weighted)
    assert len(weighted) == 14
    assert w_counts["T2_SCAFFOLDING"] == 6
    assert w_counts["T4_BUGFIX"] == 4
    assert w_counts["T1_FILE_OPS"] == 2
    assert w_counts["T3_PYTHON_MATH"] == 2
