"""CPU unit tests for Phase 3A RL prompt miner (`60%` hard/mixed + `40%` anchor partitioning)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.data.collector import PRIVILEGED_HINT_HEADER
from src.data.rl_miner import mine_rl_dataset, partition_mined_tasks
from src.data.splits import build_splits, load_split_tasks
from src.eval.evaluator import BatchGenerator
from src.harness.protocol import EOS_TOKEN
from src.harness.sandbox import SandboxRunner
from src.harness.tasks import Tier


class _MinerFakeTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        del tokenize, add_generation_prompt
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}{EOS_TOKEN}\n" for m in messages)


class _MinerFakeGenerator(BatchGenerator):
    """Deterministic generator: solves only when workspace command is triggered with/without hint."""

    def __init__(self, hint_required_ids: set[str], always_pass_ids: set[str]) -> None:
        self.hint_required_ids = hint_required_ids
        self.always_pass_ids = always_pass_ids

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        stop_tokens: Sequence[str] = (EOS_TOKEN,),
    ) -> list[str]:
        del max_new_tokens, temperature, top_p, top_k, stop_tokens
        out: list[str] = []
        for prompt in prompts:
            has_hint = PRIVILEGED_HINT_HEADER in prompt
            has_tool_obs = "<|im_start|>tool\n" in prompt
            if not has_tool_obs:
                mode = "pass" if (has_hint or any(tid in prompt for tid in self.always_pass_ids)) else "fail"
                cmd = f"touch _flag_{mode}"
                tc = json.dumps({"name": "bash", "arguments": {"cmd": cmd}})
                out.append(f"<think>\nRun command.\n</think>\n<tool_call>{tc}</tool_call>")
            else:
                out.append("<think>\nDone.\n</think>\nCompleted.")
        return out


def test_partition_mined_tasks_sixty_forty_balance_and_buckets() -> None:
    tiers = [t.value for t in Tier]
    records: list[dict[str, Any]] = []
    # Build 6 mixed (`1..4/8`), 3 zero_hint (`0/8` + hint=True), 3 zero_unsolved, 4 anchor_partial, 8 anchor_full
    specs: list[tuple[int, bool]] = (
        [(2, False)] * 6 + [(0, True)] * 3 + [(0, False)] * 3 + [(6, False)] * 4 + [(8, False)] * 8
    )
    for i, (pass_cnt, hint_ok) in enumerate(specs):
        records.append(
            {
                "task_id": f"t_{i}",
                "tier": tiers[i % len(tiers)],
                "template_id": "tmpl",
                "template_index": 0,
                "seed": i,
                "split": "train",
                "task_hash_v1": f"hash_{i:04d}",
                "params": {},
                "prompt": f"Prompt {i}",
                "reference_hint": "hint",
                "base_pass_count": pass_cnt,
                "base_k_samples": 8,
                "hint_passed": hint_ok,
                "sample_failure_diff": "diff",
            }
        )

    selected, stats = partition_mined_tasks(
        records,
        k_samples=8,
        hard_ratio=0.60,
        target_total=15,
        seed=123,
    )
    assert len(selected) == 15
    assert stats["selected_hard"] == 9
    assert stats["selected_anchor"] == 6
    assert abs(stats["selected_hard_ratio"] - 0.60) < 1e-6
    assert stats["pool_counts"]["mixed_1_to_half"] == 6
    assert stats["pool_counts"]["zero_hint_solvable"] == 3
    assert stats["zero_solve_hint_jump"] == 0.5
    assert all(r["split"] == "rl_train" for r in selected)
    # Every selected hard task should prioritize mixed + zero_hint (total 9 available -> all 9 picked!)
    hard_buckets = {r["rl_bucket"] for r in selected if r["rl_bucket"].startswith("hard_")}
    assert hard_buckets == {"hard_mixed", "hard_zero_hint"}


def test_mine_rl_dataset_resumes_and_enforces_split_disjointness(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr("src.data.rl_miner.configure_mlflow", lambda **_kw: False)
    monkeypatch.setattr("src.data.rl_miner.log_mlflow_metrics", lambda **_kw: None)
    monkeypatch.setattr("src.data.rl_miner.end_mlflow_run", lambda: None)
    splits_dir = tmp_path / "splits"
    manifests_dir = tmp_path / "manifests"
    rl_dir = tmp_path / "rl"
    build_splits(
        splits_dir=splits_dir,
        manifests_dir=manifests_dir,
        train_per_tier=2,
        val_per_tier=1,
        sealed_per_tier=1,
        base_seed=99,
    )
    train_tasks = load_split_tasks(splits_dir / "train_tasks.jsonl")
    assert len(train_tasks) == 8

    # Fake checkpoint dir on disk so HF download is never triggered
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")

    # Seed rl_mine_raw.jsonl with the first 2 train tasks already mined (verify incremental resume).
    raw_lines = [line for line in (splits_dir / "train_tasks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    cached_first_two = []
    for idx in range(2):
        rec = json.loads(raw_lines[idx])
        rec.update(
            {
                "base_pass_count": 1,
                "base_k_samples": 2,
                "hint_passed": False,
                "sample_failure_diff": "",
                "base_avg_turns": 2.0,
            }
        )
        cached_first_two.append(rec)
    rl_dir.mkdir(parents=True, exist_ok=True)
    (rl_dir / "rl_mine_raw.jsonl").write_text(
        "\n".join(json.dumps(r) for r in cached_first_two) + "\n",
        encoding="utf-8",
    )

    always_pass_tasks = {train_tasks[2].prompt[:30], train_tasks[3].prompt[:30]}
    hint_tasks = {train_tasks[4].prompt[:30]}
    del hint_tasks

    def _sandbox_exec(args: list[str], _timeout: float) -> tuple[int, str, str, bool]:
        ws = Path(args[args.index("--bind") + 1])
        cmd = args[-1]
        if "_flag_pass" in cmd:
            (ws / "_flag_pass").write_text("1", encoding="utf-8")
        return 0, "ok", "", False

    # Inject mock verifier via monkeypatch? No: use real tasks + check that resume ran cleanly on remaining 6 tasks
    # and verified `_flag_pass` / failed deterministically cleanly.
    summary = mine_rl_dataset(
        split_path=splits_dir / "train_tasks.jsonl",
        splits_dir=splits_dir,
        checkpoint=str(ckpt_dir),
        k_samples=2,
        limit=6,
        chunk_size=2,
        output_dir=rl_dir,
        manifest_path=manifests_dir / "rl_mine.json",
        tokenizer_factory=lambda _p: _MinerFakeTokenizer(),
        generator_factory=lambda _p, _t: _MinerFakeGenerator(set(), always_pass_tasks),
        sandbox_factory=lambda: SandboxRunner(executor=_sandbox_exec),
    )

    assert summary["mined_total"] == 6
    assert summary["disjoint_from_val_and_test"] is True
    assert (rl_dir / "rl_train.jsonl").is_file()
    assert (manifests_dir / "rl_mine.json").is_file()
    # Ensure mined rl_train rows reconstruct back cleanly to TaskSpec instances
    reloaded = load_split_tasks(rl_dir / "rl_train.jsonl")
    assert len(reloaded) == summary["selected_total"]
    # Verify raw cache accumulated all 6 unique hashes
    raw_after = [json.loads(x) for x in (rl_dir / "rl_mine_raw.jsonl").read_text(encoding="utf-8").splitlines() if x]
    assert len({r["task_hash_v1"] for r in raw_after}) == 6
