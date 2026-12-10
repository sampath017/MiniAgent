"""MiniAgent CLI entrypoint for data splits, harness smoke checks, and SFT data collection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.collector import (
    OpenRouterClient,
    build_sft_dataset,
    build_slice_c_hints,
    collect_slice_a,
    load_configured_tokenizer,
    load_slice_b,
    load_slice_c_chat,
    rebalance_slice_a,
)
from src.data.hf_agents import (
    DEFAULT_V2_OPENTHOUGHTS_AGENT_TARGET,
    DEFAULT_V2_SLICE_A_TARGET,
    DEFAULT_V2_SLICE_B_MAX_TOKENS,
    DEFAULT_V2_SLICE_B_TARGET,
    DEFAULT_V2_SLICE_C_CHAT_TARGET,
    DEFAULT_V2_SLICE_C_HINT_TARGET,
    DEFAULT_V2_SWE_SMITH_TARGET,
    build_sft_v2_command,
)
from src.data.splits import build_splits, load_split_tasks
from src.harness.sandbox import SandboxRunner
from src.settings import (
    BASE_MODEL_ID,
    CHECKPOINTS_DIR,
    DEFAULT_RECOVERY_TARGET_RATIO,
    DEFAULT_SEALED_PER_TIER,
    DEFAULT_SLICE_A_TARGET,
    DEFAULT_SLICE_B_TARGET,
    DEFAULT_SLICE_C_CHAT_TARGET,
    DEFAULT_SLICE_C_HINT_TARGET,
    DEFAULT_TEACHER_BASE_URL,
    DEFAULT_TEACHER_MODEL,
    DEFAULT_TRAIN_PER_TIER,
    DEFAULT_VAL_PER_TIER,
    MANIFESTS_DIR,
    MAX_SEQ_LENGTH,
    MAX_TURN_TOKENS,
    MAX_TURNS,
    RL_DATA_DIR,
    SFT_DATA_DIR,
    SPLITS_DIR,
    load_env,
)


def _cmd_prepare_splits(args: argparse.Namespace) -> None:
    manifest = build_splits(
        splits_dir=Path(args.splits_dir),
        manifests_dir=Path(args.manifests_dir),
        train_per_tier=args.train_per_tier,
        val_per_tier=args.val_per_tier,
        sealed_per_tier=args.sealed_per_tier,
        base_seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))


def _cmd_smoke_harness(args: argparse.Namespace) -> None:
    split_path = Path(args.split_path)
    if not split_path.exists():
        build_splits()
    tasks = load_split_tasks(split_path, limit=args.limit)
    sandbox = SandboxRunner()
    raw_path = Path(args.output)
    if raw_path.exists():
        raw_path.unlink()

    with OpenRouterClient(model=args.teacher_model, base_url=args.teacher_base_url) as client:
        episodes = collect_slice_a(
            tasks,
            client.generate_turn,
            sandbox,
            raw_output_path=raw_path,
            concurrency=args.concurrency,
        )
        passed = sum(1 for e in episodes if e.passed)
        rec = sum(1 for e in episodes if e.has_error_recovery)
        summary = {
            "teacher_model": args.teacher_model,
            "teacher_base_url": client.base_url,
            "tasks": len(episodes),
            "passed": passed,
            "pass_rate": round(passed / max(len(episodes), 1), 4),
            "error_recovery_passed": rec,
            "prompt_tokens": client.prompt_tokens,
            "completion_tokens": client.completion_tokens,
            "estimated_cost_usd": round(client.total_cost_usd, 4),
            "raw_output": str(raw_path),
        }
    print(json.dumps(summary, indent=2))


def _cmd_collect_sft(args: argparse.Namespace) -> None:
    load_env()
    train_split = Path(args.train_split)
    if not train_split.exists():
        build_splits()
    tasks = load_split_tasks(train_split, limit=args.limit)

    sandbox = SandboxRunner()
    tokenizer = load_configured_tokenizer()

    with OpenRouterClient(model=args.teacher_model, base_url=args.teacher_base_url) as client:
        raw_episodes = collect_slice_a(
            tasks,
            client.generate_turn,
            sandbox,
            raw_output_path=Path(args.raw_slice_a),
            concurrency=args.concurrency,
        )
        slice_a = rebalance_slice_a(
            raw_episodes,
            target_count=args.slice_a_target,
            target_recovery_ratio=args.recovery_ratio,
        )
        slice_c_hints = build_slice_c_hints(
            tasks,
            raw_episodes,
            turn_fn=client.generate_turn,
            sandbox=sandbox,
            target_count=args.slice_c_hint_target,
            concurrency=args.concurrency,
        )
        api_stats = {
            "teacher_model": args.teacher_model,
            "teacher_base_url": client.base_url,
            "prompt_tokens": client.prompt_tokens,
            "completion_tokens": client.completion_tokens,
            "estimated_cost_usd": round(client.total_cost_usd, 4),
        }

    slice_b = load_slice_b(
        target_count=args.slice_b_target,
        tokenizer=tokenizer,
        max_length=MAX_SEQ_LENGTH,
    )
    slice_c_chat = load_slice_c_chat(
        target_count=args.slice_c_chat_target,
        tokenizer=tokenizer,
        max_length=MAX_SEQ_LENGTH,
    )
    manifest = build_sft_dataset(
        slice_a,
        slice_b,
        slice_c_hints + slice_c_chat,
        tokenizer,
        output_path=Path(args.output),
        manifest_path=Path(args.manifest),
        max_length=MAX_SEQ_LENGTH,
    )
    manifest["openrouter_usage"] = api_stats
    Path(args.manifest).write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, indent=2))


def _cmd_sft_v2(args: argparse.Namespace) -> None:
    load_env()
    build_sft_v2_command(
        raw_slice_a_path=Path(args.raw_slice_a),
        splits_dir=Path(args.splits_dir),
        output_dir=Path(args.output_dir),
        manifest_path=Path(args.manifest),
        model_id=args.model_id,
        swe_target=args.swe_target,
        openthoughts_target=args.openthoughts_target,
        slice_a_target=args.slice_a_target,
        hint_target=args.hint_target,
        slice_b_target=args.slice_b_target,
        slice_b_max_tokens=args.slice_b_max_tokens,
        slice_c_chat_target=args.slice_c_chat_target,
        max_turns=args.max_turns,
        max_length=args.max_length,
        seed=args.seed,
    )


def _cmd_sft(args: argparse.Namespace) -> None:
    from src.training.sft import run_sft

    eval_arg = str(args.eval_dataset or "").strip()
    eval_path = None if eval_arg.lower() in {"", "none"} else Path(eval_arg)
    summary = run_sft(
        preset_name=args.preset,
        dataset_path=Path(args.dataset),
        eval_dataset_path=eval_path,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        manifest_path=Path(args.manifest) if args.manifest else None,
        model_id=args.model_id,
        limit=args.limit,
        max_steps_override=args.max_steps,
        eval_steps=args.eval_steps,
        per_device_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        probe_step=args.probe_step,
        push_cloud=args.push_cloud,
    )
    print(json.dumps(summary, indent=2))


def _cmd_eval(args: argparse.Namespace) -> None:
    from src.eval.evaluator import evaluate_phase2_promotion_gate

    summary = evaluate_phase2_promotion_gate(
        split_name=args.split,
        checkpoint_dir=Path(args.checkpoint_dir) if args.checkpoint_dir else None,
        explicit_checkpoints=args.checkpoint,
        baseline_model=None if args.no_baseline else args.baseline,
        include_baseline=not args.no_baseline,
        k_samples=args.k,
        limit=args.limit,
        max_turns=args.max_turns,
        max_length=args.max_length,
        backend=args.backend,
        tag=args.tag,
        manifest_path=Path(args.manifest) if args.manifest else None,
        splits_dir=Path(args.splits_dir),
        push_cloud=args.push_cloud,
        phase=args.phase,
        hf_tag=args.hf_tag,
    )
    print(json.dumps(summary, indent=2))


def _cmd_rl_mine(args: argparse.Namespace) -> None:
    from src.data.rl_miner import mine_rl_dataset, parse_tier_weights

    summary = mine_rl_dataset(
        split_path=Path(args.split_path),
        splits_dir=Path(args.splits_dir),
        checkpoint=args.sft_checkpoint,
        hf_revision=args.hf_revision,
        k_samples=args.k,
        limit=args.limit,
        tier_weights=parse_tier_weights(args.tier_weights),
        chunk_size=args.chunk_size,
        max_turns=args.max_turns,
        max_turn_tokens=args.max_turn_tokens,
        max_length=args.max_length,
        backend=args.backend,
        hard_ratio=args.hard_ratio,
        target_total=args.target_total,
        seed=args.seed,
        output_dir=Path(args.output_dir),
        manifest_path=Path(args.manifest),
        push_cloud=args.push_cloud,
    )
    print(json.dumps(summary, indent=2))


def _cmd_rl(args: argparse.Namespace) -> None:
    from src.training.rl import run_rl

    summary = run_rl(
        preset_name=args.preset,
        dataset_path=Path(args.dataset),
        val_split_path=Path(args.val_split),
        init_checkpoint=args.init_checkpoint,
        hf_revision=args.hf_revision,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        manifest_path=Path(args.manifest) if args.manifest else None,
        limit=args.limit,
        val_limit=args.val_limit,
        val_k_override=args.val_k,
        max_steps_override=args.max_steps,
        batch_prompts_override=args.batch_prompts,
        eval_steps_override=args.eval_steps,
        save_steps_override=args.save_steps,
        backend=args.backend,
        seed=args.seed,
        push_cloud=args.push_cloud,
        phase=args.phase,
        hf_tag=args.hf_tag,
    )
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="miniagent", description="MiniAgent data & pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_splits = sub.add_parser("prepare-splits", help="Generate canonical train/val/sealed_test splits")
    p_splits.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p_splits.add_argument("--manifests-dir", default=str(MANIFESTS_DIR))
    p_splits.add_argument("--train-per-tier", type=int, default=DEFAULT_TRAIN_PER_TIER)
    p_splits.add_argument("--val-per-tier", type=int, default=DEFAULT_VAL_PER_TIER)
    p_splits.add_argument("--sealed-per-tier", type=int, default=DEFAULT_SEALED_PER_TIER)
    p_splits.add_argument("--seed", type=int, default=42)
    p_splits.set_defaults(func=_cmd_prepare_splits)

    p_smoke = sub.add_parser("smoke-harness", help="Run N-task OpenRouter harness validation")
    p_smoke.add_argument("--split-path", default=str(SPLITS_DIR / "train_tasks.jsonl"))
    p_smoke.add_argument("--limit", type=int, default=20)
    p_smoke.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    p_smoke.add_argument("--teacher-base-url", default=DEFAULT_TEACHER_BASE_URL)
    p_smoke.add_argument("--concurrency", type=int, default=4)
    p_smoke.add_argument("--output", default=str(SFT_DATA_DIR / "smoke_harness.jsonl"))
    p_smoke.set_defaults(func=_cmd_smoke_harness)

    p_collect = sub.add_parser("collect-sft", help="Collect Slice A + B + C and build agent_sft_v1.jsonl")
    p_collect.add_argument("--train-split", default=str(SPLITS_DIR / "train_tasks.jsonl"))
    p_collect.add_argument("--limit", type=int, default=None)
    p_collect.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    p_collect.add_argument("--teacher-base-url", default=DEFAULT_TEACHER_BASE_URL)
    p_collect.add_argument("--concurrency", type=int, default=6)
    p_collect.add_argument("--raw-slice-a", default=str(SFT_DATA_DIR / "slice_a_raw.jsonl"))
    p_collect.add_argument("--slice-a-target", type=int, default=DEFAULT_SLICE_A_TARGET)
    p_collect.add_argument("--slice-b-target", type=int, default=DEFAULT_SLICE_B_TARGET)
    p_collect.add_argument("--slice-c-hint-target", type=int, default=DEFAULT_SLICE_C_HINT_TARGET)
    p_collect.add_argument("--slice-c-chat-target", type=int, default=DEFAULT_SLICE_C_CHAT_TARGET)
    p_collect.add_argument("--recovery-ratio", type=float, default=DEFAULT_RECOVERY_TARGET_RATIO)
    p_collect.add_argument("--output", default=str(SFT_DATA_DIR / "agent_sft_v1.jsonl"))
    p_collect.add_argument("--manifest", default=str(MANIFESTS_DIR / "sft_v1.json"))
    p_collect.set_defaults(func=_cmd_collect_sft)

    p_v2 = sub.add_parser("sft-v2", help="Build v2 HF+cached train/val/test SFT datasets")
    p_v2.add_argument("--raw-slice-a", default=str(SFT_DATA_DIR / "slice_a_raw.jsonl"))
    p_v2.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p_v2.add_argument("--output-dir", default=str(SFT_DATA_DIR))
    p_v2.add_argument("--manifest", default=str(MANIFESTS_DIR / "sft_v2.json"))
    p_v2.add_argument("--model-id", default=BASE_MODEL_ID)
    p_v2.add_argument("--swe-target", type=int, default=DEFAULT_V2_SWE_SMITH_TARGET)
    p_v2.add_argument("--openthoughts-target", type=int, default=DEFAULT_V2_OPENTHOUGHTS_AGENT_TARGET)
    p_v2.add_argument("--slice-a-target", type=int, default=DEFAULT_V2_SLICE_A_TARGET)
    p_v2.add_argument("--hint-target", type=int, default=DEFAULT_V2_SLICE_C_HINT_TARGET)
    p_v2.add_argument("--slice-b-target", type=int, default=DEFAULT_V2_SLICE_B_TARGET)
    p_v2.add_argument("--slice-b-max-tokens", type=int, default=DEFAULT_V2_SLICE_B_MAX_TOKENS)
    p_v2.add_argument("--slice-c-chat-target", type=int, default=DEFAULT_V2_SLICE_C_CHAT_TARGET)
    p_v2.add_argument("--max-turns", type=int, default=MAX_TURNS)
    p_v2.add_argument("--max-length", type=int, default=MAX_SEQ_LENGTH)
    p_v2.add_argument("--seed", type=int, default=42)
    p_v2.set_defaults(func=_cmd_sft_v2)

    p_sft = sub.add_parser("sft", help="Run Phase 2 Cold-Start SFT")
    p_sft.add_argument("--preset", default="sft_full")
    p_sft.add_argument("--dataset", default=str(SFT_DATA_DIR / "agent_sft_train.jsonl"))
    p_sft.add_argument("--eval-dataset", default=str(SFT_DATA_DIR / "agent_sft_val.jsonl"))
    p_sft.add_argument("--output-dir", default=None)
    p_sft.add_argument("--manifest", default=None)
    p_sft.add_argument("--model-id", default=None)
    p_sft.add_argument("--limit", type=int, default=None)
    p_sft.add_argument("--max-steps", type=int, default=None)
    p_sft.add_argument("--eval-steps", type=int, default=None)
    p_sft.add_argument("--batch-size", type=int, default=None)
    p_sft.add_argument("--grad-accum", type=int, default=None)
    p_sft.add_argument("--probe-step", type=int, default=None)
    p_sft.add_argument("--push-cloud", action="store_true")
    p_sft.set_defaults(func=_cmd_sft)

    p_eval = sub.add_parser("eval", help="Evaluate baseline/checkpoints on val or sealed_test")
    p_eval.add_argument("--split", choices=("val", "test"), default="val")
    p_eval.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p_eval.add_argument("--checkpoint-dir", default=str(CHECKPOINTS_DIR / "sft_full"))
    p_eval.add_argument("--checkpoint", nargs="+", default=None)
    p_eval.add_argument("--baseline", default=BASE_MODEL_ID)
    p_eval.add_argument("--no-baseline", action="store_true")
    p_eval.add_argument("--k", type=int, default=8)
    p_eval.add_argument("--limit", type=int, default=None)
    p_eval.add_argument("--max-turns", type=int, default=MAX_TURNS)
    p_eval.add_argument("--max-length", type=int, default=MAX_SEQ_LENGTH)
    p_eval.add_argument("--backend", choices=("auto", "vllm", "transformers"), default="auto")
    p_eval.add_argument("--tag", default="phase2")
    p_eval.add_argument("--manifest", default=None)
    p_eval.add_argument("--push-cloud", action="store_true")
    p_eval.add_argument("--phase", default="phase-2-sft")
    p_eval.add_argument("--hf-tag", default="v0.2-sft")
    p_eval.set_defaults(func=_cmd_eval)

    p_mine = sub.add_parser("rl-mine", help="Phase 3A: mine mixed hard + passing anchor RL prompts")
    p_mine.add_argument("--split-path", default=str(SPLITS_DIR / "train_tasks.jsonl"))
    p_mine.add_argument("--splits-dir", default=str(SPLITS_DIR))
    p_mine.add_argument("--sft-checkpoint", default=None)
    p_mine.add_argument("--hf-revision", default=None)
    p_mine.add_argument("--k", type=int, default=8)
    p_mine.add_argument("--limit", type=int, default=None)
    p_mine.add_argument("--tier-weights", default=None)
    p_mine.add_argument("--chunk-size", type=int, default=125)
    p_mine.add_argument("--max-turns", type=int, default=MAX_TURNS)
    p_mine.add_argument("--max-turn-tokens", type=int, default=MAX_TURN_TOKENS)
    p_mine.add_argument("--max-length", type=int, default=MAX_SEQ_LENGTH)
    p_mine.add_argument("--backend", choices=("auto", "vllm", "transformers"), default="auto")
    p_mine.add_argument("--hard-ratio", type=float, default=0.60)
    p_mine.add_argument("--target-total", type=int, default=None)
    p_mine.add_argument("--seed", type=int, default=42)
    p_mine.add_argument("--output-dir", default=str(RL_DATA_DIR))
    p_mine.add_argument("--manifest", default=str(MANIFESTS_DIR / "rl_mine.json"))
    p_mine.add_argument("--push-cloud", action="store_true")
    p_mine.set_defaults(func=_cmd_rl_mine)

    for rl_cmd, default_preset, help_text in (
        ("grpo", "grpo_baseline", "Run Phase 3B Pure Multi-Turn GRPO control baseline"),
        ("sdar", "sdar_full", "Run Phase 3B Multi-Turn GRPO + SDAR Self-Distillation"),
    ):
        p_rl = sub.add_parser(rl_cmd, help=help_text)
        p_rl.add_argument("--preset", default=default_preset)
        p_rl.add_argument("--dataset", default=str(RL_DATA_DIR / "rl_train.jsonl"))
        p_rl.add_argument("--val-split", default=str(SPLITS_DIR / "val_tasks.jsonl"))
        p_rl.add_argument("--init-checkpoint", default=None)
        p_rl.add_argument("--hf-revision", default=None)
        p_rl.add_argument("--output-dir", default=None)
        p_rl.add_argument("--manifest", default=None)
        p_rl.add_argument("--limit", type=int, default=None)
        p_rl.add_argument("--val-limit", type=int, default=None)
        p_rl.add_argument("--val-k", type=int, default=None)
        p_rl.add_argument("--max-steps", type=int, default=None)
        p_rl.add_argument("--batch-prompts", type=int, default=None)
        p_rl.add_argument("--eval-steps", type=int, default=None)
        p_rl.add_argument("--save-steps", type=int, default=None)
        p_rl.add_argument("--backend", choices=("auto", "vllm", "transformers"), default="auto")
        p_rl.add_argument("--seed", type=int, default=42)
        p_rl.add_argument("--push-cloud", action="store_true")
        p_rl.add_argument("--phase", default="phase-3-rl")
        p_rl.add_argument("--hf-tag", default="v0.3-rl")
        p_rl.set_defaults(func=_cmd_rl)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
