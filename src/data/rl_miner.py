"""Phase 3A RL prompt miner: 60% hard/mixed + 40% passing anchor replay from Phase 2 SFT rollouts."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.data.collector import format_privileged_hint_prompt
from src.data.splits import load_split_tasks, select_stratified_records
from src.eval.evaluator import BatchGenerator, VLLMChatGenerator, run_batched_episodes
from src.harness.protocol import configure_tokenizer
from src.harness.sandbox import SandboxRunner
from src.harness.tasks import TaskSpec, reconstruct_task
from src.settings import (
    CHECKPOINTS_DIR,
    MANIFESTS_DIR,
    MAX_SEQ_LENGTH,
    MAX_TURN_TOKENS,
    MAX_TURNS,
    RL_DATA_DIR,
    SPLITS_DIR,
    load_env,
)
from src.training.artifacts import (
    configure_mlflow,
    end_mlflow_run,
    log_mlflow_metrics,
    resolve_hf_repo_id,
    resolve_model_source,
    sync_file_to_azure,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def _stratified_sample(
    rows: Sequence[dict[str, Any]],
    count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample up to `count` items balanced cleanly across `tier` buckets."""
    if count <= 0 or not rows:
        return []
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tier[str(r.get("tier") or "UNKNOWN")].append(dict(r))
    for tier_rows in by_tier.values():
        rng.shuffle(tier_rows)

    selected: list[dict[str, Any]] = []
    tiers = sorted(by_tier.keys())
    while len(selected) < count:
        progressed = False
        for tier in tiers:
            bucket = by_tier[tier]
            if bucket and len(selected) < count:
                selected.append(bucket.pop())
                progressed = True
        if not progressed:
            break
    return selected


def partition_mined_tasks(
    mined_records: Sequence[Mapping[str, Any]],
    *,
    k_samples: int = 8,
    hard_ratio: float = 0.60,
    target_total: int | None = None,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Partition rollouts into ~60% hard/mixed (`1-4/8` + hint-solvable `0/8`) and ~40% passing anchors."""
    if not mined_records:
        raise ValueError("Cannot partition 0 mined RL records.")

    rng = random.Random(seed)
    mixed_max = max(1, k_samples // 2)

    mixed: list[dict[str, Any]] = []
    zero_hint: list[dict[str, Any]] = []
    zero_unsolved: list[dict[str, Any]] = []
    anchor_mid: list[dict[str, Any]] = []
    anchor_full: list[dict[str, Any]] = []

    for rec in mined_records:
        item = dict(rec)
        passes = int(item.get("base_pass_count") or 0)
        hint_ok = bool(item.get("hint_passed", False))
        if passes == 0:
            if hint_ok:
                item["rl_bucket"] = "hard_zero_hint"
                zero_hint.append(item)
            else:
                item["rl_bucket"] = "hard_zero_unsolved"
                zero_unsolved.append(item)
        elif passes <= mixed_max and passes < k_samples:
            item["rl_bucket"] = "hard_mixed"
            mixed.append(item)
        elif passes < k_samples:
            item["rl_bucket"] = "anchor_partial"
            anchor_mid.append(item)
        else:
            item["rl_bucket"] = "anchor_full"
            anchor_full.append(item)

    hard_primary = mixed + zero_hint
    hard_all = hard_primary if hard_primary else (zero_unsolved if zero_unsolved else anchor_mid)
    if not hard_all:
        hard_all = anchor_full

    anchor_pool = anchor_mid + anchor_full
    if not anchor_pool:
        anchor_pool = zero_unsolved

    if target_total is not None and target_total > 0:
        hard_cap = max(1, round(target_total * hard_ratio))
    else:
        hard_cap = len(hard_all)

    selected_hard = _stratified_sample(hard_all, hard_cap, rng)
    if len(selected_hard) < hard_cap and hard_primary and zero_unsolved:
        # Top up remaining hard slots conservatively if mixed+zero_hint is smaller than requested cap.
        selected_hard.extend(_stratified_sample(zero_unsolved, hard_cap - len(selected_hard), rng))

    if not selected_hard:
        selected_hard = _stratified_sample(list(mined_records), max(1, round(len(mined_records) * hard_ratio)), rng)

    desired_anchor = (
        max(0, target_total - len(selected_hard))
        if (target_total is not None and target_total > 0)
        else round(len(selected_hard) * (1.0 - hard_ratio) / max(hard_ratio, 1e-6))
    )
    used_hashes = {str(r["task_hash_v1"]) for r in selected_hard}
    unused_anchors = [r for r in anchor_pool if str(r["task_hash_v1"]) not in used_hashes]

    # Prefer `5-7/8` partial anchors slightly ahead of `8/8` full anchors while staying balanced across tiers.
    mid_unused = [r for r in unused_anchors if r.get("rl_bucket") == "anchor_partial"]
    full_unused = [r for r in unused_anchors if r.get("rl_bucket") != "anchor_partial"]
    selected_anchor = _stratified_sample(mid_unused, min(len(mid_unused), round(desired_anchor * 0.4)), rng)
    rem_anchor = desired_anchor - len(selected_anchor)
    selected_anchor.extend(_stratified_sample(full_unused, rem_anchor, rng))
    if len(selected_anchor) < desired_anchor:
        already = {str(r["task_hash_v1"]) for r in selected_anchor}
        leftover = [r for r in unused_anchors if str(r["task_hash_v1"]) not in already]
        selected_anchor.extend(_stratified_sample(leftover, desired_anchor - len(selected_anchor), rng))

    combined: list[dict[str, Any]] = []
    for row in selected_hard + selected_anchor:
        out = dict(row)
        out["split"] = "rl_train"
        combined.append(out)
    rng.shuffle(combined)

    total_zero = len(zero_hint) + len(zero_unsolved)
    stats = {
        "mined_total": len(mined_records),
        "k_samples": k_samples,
        "pool_counts": {
            "mixed_1_to_half": len(mixed),
            "zero_hint_solvable": len(zero_hint),
            "zero_unsolved": len(zero_unsolved),
            "anchor_partial": len(anchor_mid),
            "anchor_full": len(anchor_full),
        },
        "zero_solve_hint_jump": round(len(zero_hint) / max(total_zero, 1), 4),
        "selected_total": len(combined),
        "selected_hard": len(selected_hard),
        "selected_anchor": len(selected_anchor),
        "selected_hard_ratio": round(len(selected_hard) / max(len(combined), 1), 4),
        "selected_buckets": dict(sorted(Counter(str(r["rl_bucket"]) for r in combined).items())),
        "selected_by_tier": dict(sorted(Counter(str(r["tier"]) for r in combined).items())),
    }
    return combined, stats


def resolve_rl_init_model(checkpoint_ref: str | None = None) -> str:
    """Resolve the default promoted Phase 2 checkpoint (local `epoch-2` or HF `sampath017/MiniAgent`)."""
    env = load_env()
    if checkpoint_ref:
        return resolve_model_source(checkpoint_ref, env=env)
    local_ep2 = CHECKPOINTS_DIR / "sft_full" / "epoch-2"
    if (local_ep2 / "config.json").is_file():
        return str(local_ep2)
    repo_id = resolve_hf_repo_id(env)
    if repo_id:
        return resolve_model_source(repo_id, revision="main", env=env)
    raise FileNotFoundError(
        "No Phase 2 checkpoint found locally at checkpoints/sft_full/epoch-2 and HF_REPO_ID is not set."
    )


def parse_tier_weights(spec: str | None) -> dict[str, float] | None:
    """Parse CLI tier weights like `'T1_FILE_OPS=1,T2_SCAFFOLDING=3,T3_PYTHON_MATH=1,T4_BUGFIX=2'`."""
    if not spec or not spec.strip():
        return None
    out: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid tier weight entry {item!r}; expected TIER=WEIGHT.")
        name, val = item.split("=", 1)
        out[name.strip()] = float(val.strip())
    return out or None


def mine_rl_dataset(
    *,
    split_path: Path = SPLITS_DIR / "train_tasks.jsonl",
    splits_dir: Path = SPLITS_DIR,
    checkpoint: str | None = None,
    hf_revision: str | None = None,
    k_samples: int = 8,
    limit: int | None = None,
    tier_weights: Mapping[str, float] | None = None,
    chunk_size: int = 125,
    max_turns: int = MAX_TURNS,
    max_turn_tokens: int = MAX_TURN_TOKENS,
    max_length: int = MAX_SEQ_LENGTH,
    backend: str = "auto",
    hard_ratio: float = 0.60,
    target_total: int | None = None,
    seed: int = 42,
    output_dir: Path = RL_DATA_DIR,
    manifest_path: Path = MANIFESTS_DIR / "rl_mine.json",
    push_cloud: bool = False,
    generator_factory: Callable[[str, Any], BatchGenerator] | None = None,
    tokenizer_factory: Callable[[str], Any] | None = None,
    sandbox_factory: Callable[[], SandboxRunner] | None = None,
) -> dict[str, Any]:
    """Sample `k=8` rollouts on `train_tasks.jsonl` + hint rescue on `0/8` tasks to build `rl_train.jsonl`."""
    env = load_env()
    if not split_path.is_file():
        raise FileNotFoundError(f"Training split not found: '{split_path}'")

    raw_records = _read_jsonl(split_path)
    if limit is not None or tier_weights:
        raw_records = select_stratified_records(raw_records, limit=limit, tier_weights=tier_weights)
    if not raw_records:
        raise ValueError(f"Training split '{split_path}' has 0 tasks.")

    raw_by_hash = {str(r["task_hash_v1"]): r for r in raw_records}
    tasks_all = [reconstruct_task(r) for r in raw_records]

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_cache_path = output_dir / "rl_mine_raw.jsonl"
    cached_rows = {str(r["task_hash_v1"]): r for r in _read_jsonl(raw_cache_path)}
    pending: list[TaskSpec] = [t for t in tasks_all if t.task_hash_v1 not in cached_rows]

    model_path = resolve_model_source(checkpoint, revision=hf_revision, env=env) if checkpoint else resolve_rl_init_model()
    use_mlflow = configure_mlflow(
        run_name="phase3a-rl-mine",
        tags={"phase": "3a_mine", "k_samples": str(k_samples)},
    )
    del use_mlflow

    sandbox = sandbox_factory() if sandbox_factory is not None else SandboxRunner()

    try:
        if pending:
            if tokenizer_factory is not None:
                tokenizer = configure_tokenizer(tokenizer_factory(model_path))
            else:
                from transformers import AutoTokenizer

                tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(model_path))
            if generator_factory is not None:
                generator = generator_factory(model_path, tokenizer)
            elif backend == "vllm" or (backend == "auto" and _has_vllm()):
                generator = VLLMChatGenerator(model_path, max_model_len=max_length)
            else:
                from src.eval.evaluator import TransformersChatGenerator

                generator = TransformersChatGenerator(model_path, tokenizer)

            try:
                with raw_cache_path.open("a", encoding="utf-8", newline="\n") as cache_f:
                    for start in range(0, len(pending), max(1, chunk_size)):
                        chunk = pending[start : start + max(1, chunk_size)]
                        rollouts = run_batched_episodes(
                            chunk,
                            generator,
                            tokenizer,
                            sandbox,
                            k_samples=k_samples,
                            max_turns=max_turns,
                            max_turn_tokens=max_turn_tokens,
                        )
                        by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
                        for r in rollouts:
                            by_hash[str(r["task_hash_v1"])].append(r)

                        zero_tasks: list[TaskSpec] = []
                        hint_prompts: dict[str, str] = {}
                        sample_diffs: dict[str, str] = {}
                        for t in chunk:
                            t_rows = by_hash[t.task_hash_v1]
                            diff = next((str(x.get("failure_diff") or "") for x in t_rows if x.get("failure_diff")), "")
                            sample_diffs[t.task_hash_v1] = diff
                            if sum(1 for x in t_rows if x["passed"]) == 0:
                                zero_tasks.append(t)
                                hint_prompts[t.task_hash_v1] = format_privileged_hint_prompt(t, diff)

                        hint_passed_map: dict[str, bool] = {}
                        if zero_tasks:
                            hint_rollouts = run_batched_episodes(
                                zero_tasks,
                                generator,
                                tokenizer,
                                sandbox,
                                k_samples=1,
                                max_turns=max_turns,
                                max_turn_tokens=max_turn_tokens,
                                prompt_overrides=hint_prompts,
                            )
                            for hr in hint_rollouts:
                                hint_passed_map[str(hr["task_hash_v1"])] = bool(hr["passed"])

                        for t in chunk:
                            t_rows = by_hash[t.task_hash_v1]
                            pass_cnt = sum(1 for x in t_rows if x["passed"])
                            base_row = dict(raw_by_hash[t.task_hash_v1])
                            base_row.update(
                                {
                                    "base_pass_count": pass_cnt,
                                    "base_k_samples": k_samples,
                                    "hint_passed": bool(hint_passed_map.get(t.task_hash_v1, False)),
                                    "sample_failure_diff": sample_diffs.get(t.task_hash_v1, ""),
                                    "base_avg_turns": round(
                                        sum(int(x.get("turns_used") or 0) for x in t_rows) / max(len(t_rows), 1),
                                        2,
                                    ),
                                }
                            )
                            cached_rows[t.task_hash_v1] = base_row
                            cache_f.write(json.dumps(base_row, ensure_ascii=False) + "\n")
                        cache_f.flush()
                        done_n = len(cached_rows)
                        print(
                            f"[RL Mine] {done_n}/{len(tasks_all)} mined | chunk_zero={len(zero_tasks)} "
                            f"hint_rescued={sum(1 for v in hint_passed_map.values() if v)}",
                            flush=True,
                        )
            finally:
                generator.close()

        mined_list = [cached_rows[t.task_hash_v1] for t in tasks_all if t.task_hash_v1 in cached_rows]
        rl_rows, part_stats = partition_mined_tasks(
            mined_list,
            k_samples=k_samples,
            hard_ratio=hard_ratio,
            target_total=target_total,
            seed=seed,
        )

        # Strict split isolation check against val & sealed_test.
        rl_hashes = {str(r["task_hash_v1"]) for r in rl_rows}
        for guard_name in ("val_tasks.jsonl", "sealed_test.jsonl"):
            guard_file = splits_dir / guard_name
            if guard_file.is_file():
                guard_hashes = {str(t.task_hash_v1) for t in load_split_tasks(guard_file)}
                overlap = rl_hashes & guard_hashes
                if overlap:
                    raise RuntimeError(f"Leakage detected between rl_train and {guard_name}: {len(overlap)} hashes")

        rl_train_path = output_dir / "rl_train.jsonl"
        _write_jsonl(rl_train_path, rl_rows)

        summary: dict[str, Any] = {
            "version": 1,
            "checkpoint": checkpoint or model_path,
            "resolved_model_path": model_path,
            "split_path": str(split_path),
            "rl_train_path": str(rl_train_path),
            "rl_train_sha256": _sha256_file(rl_train_path),
            "disjoint_from_val_and_test": True,
            **part_stats,
        }
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))

        if push_cloud:
            cloud: dict[str, str] = {}
            b_train = sync_file_to_azure(rl_train_path, phase="phase-3-rl", blob_name="data/rl_train.jsonl")
            if b_train:
                cloud["rl_train_azure"] = b_train
            b_raw = sync_file_to_azure(raw_cache_path, phase="phase-3-rl", blob_name="data/rl_mine_raw.jsonl")
            if b_raw:
                cloud["rl_raw_azure"] = b_raw
            b_man = sync_file_to_azure(manifest_path, phase="phase-3-rl", blob_name="rl_mine.json")
            if b_man:
                cloud["manifest_azure"] = b_man
            summary["cloud_uploads"] = cloud
            manifest_path.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))

        log_mlflow_metrics(
            params={"checkpoint": checkpoint or model_path, "k_samples": k_samples, "hard_ratio": hard_ratio},
            metrics={
                "mined_total": float(summary["mined_total"]),
                "selected_total": float(summary["selected_total"]),
                "zero_solve_hint_jump": float(summary["zero_solve_hint_jump"]),
                "selected_hard_ratio": float(summary["selected_hard_ratio"]),
            },
            artifact_paths=[manifest_path],
        )
        return summary
    finally:
        end_mlflow_run()


def _has_vllm() -> bool:
    import importlib.util

    return importlib.util.find_spec("vllm") is not None
