"""Batched multi-turn agent evaluation (vLLM/HF), Pass@k, hygiene & Hint-Jump gate."""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.data.collector import format_privileged_hint_prompt
from src.data.splits import load_split_tasks
from src.harness.protocol import (
    EOS_TOKEN,
    SYSTEM_PROMPT,
    configure_tokenizer,
    format_tool_observation,
    parse_assistant_turn,
)
from src.harness.sandbox import SandboxRunner
from src.harness.tasks import TaskSpec, VerificationResult
from src.settings import (
    BASE_MODEL_ID,
    CHECKPOINTS_DIR,
    DECODE_TEMPERATURE,
    DECODE_TOP_K,
    DECODE_TOP_P,
    MANIFESTS_DIR,
    MAX_SEQ_LENGTH,
    MAX_TURN_TOKENS,
    MAX_TURNS,
    SPLITS_DIR,
    load_env,
)
from src.training.artifacts import (
    configure_mlflow,
    end_mlflow_run,
    log_mlflow_metrics,
    sync_checkpoint_to_cloud,
    sync_file_to_azure,
)

HYGIENE_GATE_THRESHOLD = 0.95


class BatchGenerator(ABC):
    """Abstract batched text completion interface shared by vLLM, HF, and unit-test fakes."""

    @abstractmethod
    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_TURN_TOKENS,
        temperature: float = DECODE_TEMPERATURE,
        top_p: float = DECODE_TOP_P,
        top_k: int = DECODE_TOP_K,
        stop_tokens: Sequence[str] = (EOS_TOKEN,),
    ) -> list[str]:
        """Generate one assistant reply string per input prompt."""

    def close(self) -> None:
        """Release underlying GPU/model buffers if allocated."""
        return


class VLLMChatGenerator(BatchGenerator):
    """High-throughput batched generator backed by `vllm.LLM` with prefix caching."""

    def __init__(
        self,
        model_path: str,
        *,
        max_model_len: int = MAX_SEQ_LENGTH,
        gpu_memory_utilization: float = 0.78,
        max_num_seqs: int = 256,
        enable_lora: bool = False,
        max_loras: int = 2,
        max_lora_rank: int = 64,
        enable_sleep_mode: bool = False,
    ) -> None:
        from vllm import LLM

        self.model_path = model_path
        self.active_lora_request: Any | None = None
        llm_kwargs: dict[str, Any] = {
            "model": model_path,
            "dtype": "bfloat16",
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_num_seqs": max_num_seqs,
            "enable_prefix_caching": True,
            "trust_remote_code": False,
        }
        if enable_lora:
            llm_kwargs["enable_lora"] = True
            llm_kwargs["max_loras"] = max_loras
            llm_kwargs["max_lora_rank"] = max_lora_rank
        if enable_sleep_mode:
            llm_kwargs["enable_sleep_mode"] = True
        self.llm = LLM(**llm_kwargs)

    def set_lora_request(self, lora_request: Any | None) -> None:
        self.active_lora_request = lora_request

    def sleep(self, level: int = 1) -> None:
        sleep_fn = getattr(self.llm, "sleep", None)
        if callable(sleep_fn):
            sleep_fn(level=level)

    def wake_up(self) -> None:
        wake_fn = getattr(self.llm, "wake_up", None)
        if callable(wake_fn):
            wake_fn()

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_TURN_TOKENS,
        temperature: float = DECODE_TEMPERATURE,
        top_p: float = DECODE_TOP_P,
        top_k: int = DECODE_TOP_K,
        stop_tokens: Sequence[str] = (EOS_TOKEN,),
    ) -> list[str]:
        from vllm import SamplingParams

        if not prompts:
            return []
        params = SamplingParams(
            temperature=temperature,
            top_p=1.0 if temperature == 0.0 else top_p,
            top_k=-1 if temperature == 0.0 else top_k,
            max_tokens=max_new_tokens,
            stop=list(stop_tokens),
        )
        gen_kwargs: dict[str, Any] = {"use_tqdm": False}
        if self.active_lora_request is not None:
            gen_kwargs["lora_request"] = self.active_lora_request
        outputs = self.llm.generate(list(prompts), params, **gen_kwargs)
        return [out.outputs[0].text if out.outputs else "" for out in outputs]

    def close(self) -> None:
        llm = getattr(self, "llm", None)
        if llm is not None:
            for attr in ("llm_engine", "engine"):
                eng = getattr(llm, attr, None)
                core = getattr(eng, "engine_core", None)
                for target in (core, eng):
                    if target is not None and callable(getattr(target, "shutdown", None)):
                        try:
                            target.shutdown()
                        except Exception as exc:  # noqa: BLE001
                            print(f"[vLLM] Shutdown note: {type(exc).__name__}: {exc}", flush=True)
            del self.llm
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception as exc:  # noqa: BLE001
            del exc
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class TransformersChatGenerator(BatchGenerator):
    """Batched fallback generator using HuggingFace `transformers`."""

    def __init__(
        self,
        model_path: str,
        tokenizer: Any,
        *,
        batch_size: int = 8,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "left"
        self.batch_size = max(1, batch_size)
        use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype)
        if torch.cuda.is_available():
            self.model = self.model.to("cuda")
        self.model.eval()
        self.eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = MAX_TURN_TOKENS,
        temperature: float = DECODE_TEMPERATURE,
        top_p: float = DECODE_TOP_P,
        top_k: int = DECODE_TOP_K,
        stop_tokens: Sequence[str] = (EOS_TOKEN,),
    ) -> list[str]:
        import torch

        del stop_tokens
        if not prompts:
            return []

        results: list[str] = []
        device = next(self.model.parameters()).device
        do_sample = temperature > 0.0

        with torch.inference_mode():
            for start in range(0, len(prompts), self.batch_size):
                chunk = list(prompts[start : start + self.batch_size])
                encoded = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                ).to(device)
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "eos_token_id": self.eos_id,
                    "pad_token_id": self.tokenizer.pad_token_id,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p
                    gen_kwargs["top_k"] = top_k

                out_ids = self.model.generate(**encoded, **gen_kwargs)
                prompt_len = encoded["input_ids"].shape[1]
                for row_ids in out_ids:
                    completion_ids = row_ids[prompt_len:]
                    text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
                    results.append(text)
        return results

    def close(self) -> None:
        del self.model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute exact unbiased Pass@k estimator `1 - comb(n - c, k) / comb(n, k)`."""
    if k <= 0 or n <= 0:
        return 0.0
    effective_k = min(k, n)
    if c <= 0:
        return 0.0
    if n - c < effective_k:
        return 1.0
    return 1.0 - (math.comb(n - c, effective_k) / math.comb(n, effective_k))


def build_generation_prompt(tokenizer: Any, messages: Sequence[dict[str, str]]) -> str:
    """Render ChatML prompt up to the assistant generation header."""
    rendered = tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=True,
    )
    if isinstance(rendered, str):
        return rendered
    raise TypeError(f"Expected string prompt from apply_chat_template, got {type(rendered).__name__}")


@dataclass
class _ActiveRollout:
    task: TaskSpec
    sample_idx: int
    workdir: Path
    messages: list[dict[str, str]]
    turns_used: int = 0
    valid_turns: int = 0
    hallucinated_turns: int = 0
    saw_nonzero_exit: bool = False
    finished_cleanly: bool = False
    error: str | None = None
    done: bool = False
    passed: bool = False
    failure_diff: str = ""
    turn_errors: list[str] = field(default_factory=list)

    @property
    def has_error_recovery(self) -> bool:
        return self.passed and self.saw_nonzero_exit


def run_batched_episodes(
    tasks: Sequence[TaskSpec],
    generator: BatchGenerator,
    tokenizer: Any,
    sandbox: SandboxRunner,
    *,
    k_samples: int = 1,
    max_turns: int = MAX_TURNS,
    max_turn_tokens: int = MAX_TURN_TOKENS,
    temperature: float = DECODE_TEMPERATURE,
    top_p: float = DECODE_TOP_P,
    top_k: int = DECODE_TOP_K,
    prompt_overrides: dict[str, str] | None = None,
    sandbox_workers: int = 16,
    include_messages: bool = False,
) -> list[dict[str, Any]]:
    """Run `len(tasks) * k_samples` multi-turn episodes in turn-synchronized batches."""
    if not tasks or k_samples <= 0:
        return []

    rollouts: list[_ActiveRollout] = []
    try:
        for task in tasks:
            user_prompt = (
                prompt_overrides[task.task_hash_v1]
                if prompt_overrides and task.task_hash_v1 in prompt_overrides
                else task.prompt
            )
            for sample_idx in range(k_samples):
                ws = Path(tempfile.mkdtemp(prefix=f"ma_eval_{task.task_id}_{sample_idx}_"))
                task.setup_fn(ws)
                rollouts.append(
                    _ActiveRollout(
                        task=task,
                        sample_idx=sample_idx,
                        workdir=ws,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                    )
                )

        for _ in range(max_turns):
            active = [r for r in rollouts if not r.done]
            if not active:
                break

            prompts = [build_generation_prompt(tokenizer, r.messages) for r in active]
            replies = generator.generate(
                prompts,
                max_new_tokens=max_turn_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_tokens=(EOS_TOKEN,),
            )
            if len(replies) != len(active):
                raise RuntimeError(
                    f"BatchGenerator returned {len(replies)} completions for {len(active)} prompts."
                )

            pending_cmds: list[tuple[_ActiveRollout, str]] = []
            for rollout, reply in zip(active, replies, strict=True):
                rollout.turns_used += 1
                rollout.messages.append({"role": "assistant", "content": reply})
                parsed = parse_assistant_turn(reply, require_think=True)
                if parsed.hallucinated_turn:
                    rollout.hallucinated_turns += 1
                if not parsed.is_valid:
                    rollout.error = f"syntax_error:{parsed.error}"
                    rollout.turn_errors.append(str(parsed.error or "invalid_turn"))
                    rollout.done = True
                    continue

                rollout.valid_turns += 1
                if parsed.is_final:
                    rollout.finished_cleanly = True
                    rollout.done = True
                    continue

                assert parsed.cmd is not None
                pending_cmds.append((rollout, parsed.cmd))

            if pending_cmds:
                if len(pending_cmds) == 1 or sandbox_workers <= 1:
                    results = [sandbox.run(cmd, workdir=r.workdir) for r, cmd in pending_cmds]
                else:
                    with ThreadPoolExecutor(max_workers=min(sandbox_workers, len(pending_cmds))) as pool:
                        results = list(
                            pool.map(lambda pair: sandbox.run(pair[1], workdir=pair[0].workdir), pending_cmds)
                        )
                for (rollout, _cmd), res in zip(pending_cmds, results, strict=True):
                    if res.exit_code != 0 or res.timed_out:
                        rollout.saw_nonzero_exit = True
                    rollout.messages.append(
                        {
                            "role": "tool",
                            "content": format_tool_observation(res.exit_code, res.stdout, res.stderr),
                        }
                    )

        # Verify all workspaces (marking unfinished rollouts as max_turns_exceeded).
        for rollout in rollouts:
            if not rollout.done:
                rollout.error = "max_turns_exceeded"
                rollout.done = True
            try:
                ver = rollout.task.verify_fn(rollout.workdir)
            except (subprocess.TimeoutExpired, OSError, RuntimeError, ValueError) as exc:
                ver = VerificationResult(
                    passed=False,
                    failure_diff=f"verifier_error:{type(exc).__name__}:{exc}",
                )
            rollout.passed = bool(ver.passed and rollout.finished_cleanly and rollout.error is None)
            rollout.failure_diff = ver.failure_diff

        results_rows: list[dict[str, Any]] = []
        for r in rollouts:
            row: dict[str, Any] = {
                "task_id": r.task.task_id,
                "tier": r.task.tier.value,
                "task_hash_v1": r.task.task_hash_v1,
                "sample_idx": r.sample_idx,
                "passed": r.passed,
                "finished_cleanly": r.finished_cleanly,
                "turns_used": r.turns_used,
                "valid_turns": r.valid_turns,
                "hallucinated_turns": r.hallucinated_turns,
                "has_error_recovery": r.has_error_recovery,
                "error": r.error,
                "turn_errors": r.turn_errors,
                "failure_diff": r.failure_diff,
            }
            if include_messages:
                row["messages"] = [dict(m) for m in r.messages]
            results_rows.append(row)
        return results_rows
    finally:
        for rollout in rollouts:
            shutil.rmtree(rollout.workdir, ignore_errors=True)


def evaluate_generation_hygiene(rollouts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize Pass@1, Pass@k, turn hygiene (>95% gate), and tier breakdowns."""
    if not rollouts:
        return {
            "num_rollouts": 0,
            "num_tasks": 0,
            "pass_at_1": 0.0,
            "pass_at_k": 0.0,
            "turn_hygiene_rate": 0.0,
            "episode_hygiene_rate": 0.0,
            "hallucination_rate": 0.0,
            "avg_turns": 0.0,
            "error_recovery_rate": 0.0,
            "passed_hygiene_gate": False,
            "per_tier_pass_at_1": {},
        }

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tier_by_task: dict[str, str] = {}
    for row in rollouts:
        th = str(row["task_hash_v1"])
        by_task[th].append(row)
        tier_by_task[th] = str(row["tier"])

    pass1_scores: list[float] = []
    passk_scores: list[float] = []
    per_tier_pass1: dict[str, list[float]] = defaultdict(list)

    for th, task_rows in by_task.items():
        n = len(task_rows)
        c = sum(1 for r in task_rows if r["passed"])
        p1 = compute_pass_at_k(n, c, 1)
        pk = compute_pass_at_k(n, c, n)
        pass1_scores.append(p1)
        passk_scores.append(pk)
        per_tier_pass1[tier_by_task[th]].append(p1)

    total_turns = sum(int(r.get("turns_used") or 0) for r in rollouts)
    total_valid_turns = sum(int(r.get("valid_turns") or 0) for r in rollouts)
    total_hallucinated = sum(int(r.get("hallucinated_turns") or 0) for r in rollouts)
    clean_syntax_eps = sum(1 for r in rollouts if not str(r.get("error") or "").startswith("syntax_error:"))
    passed_eps = [r for r in rollouts if r.get("passed")]
    recov_eps = sum(1 for r in passed_eps if r.get("has_error_recovery"))

    turn_hygiene = total_valid_turns / max(total_turns, 1)
    episode_hygiene = clean_syntax_eps / len(rollouts)

    return {
        "num_rollouts": len(rollouts),
        "num_tasks": len(by_task),
        "k_samples": max(len(v) for v in by_task.values()),
        "pass_at_1": round(sum(pass1_scores) / len(pass1_scores), 4),
        "pass_at_k": round(sum(passk_scores) / len(passk_scores), 4),
        "turn_hygiene_rate": round(turn_hygiene, 4),
        "episode_hygiene_rate": round(episode_hygiene, 4),
        "hallucination_rate": round(total_hallucinated / max(total_turns, 1), 4),
        "avg_turns": round(total_turns / len(rollouts), 2),
        "error_recovery_rate": round(recov_eps / max(len(passed_eps), 1), 4),
        "passed_hygiene_gate": turn_hygiene >= HYGIENE_GATE_THRESHOLD,
        "per_tier_pass_at_1": {
            tier: round(sum(vals) / len(vals), 4) for tier, vals in sorted(per_tier_pass1.items())
        },
        "error_breakdown": dict(sorted(Counter(str(r.get("error") or "none") for r in rollouts).items())),
    }


def discover_candidate_checkpoints(
    checkpoint_root: Path = CHECKPOINTS_DIR / "sft_full",
) -> list[tuple[str, str]]:
    """Return candidate `(label, model_path)` checkpoints (`epoch-1`, `epoch-2`, `final`)."""
    candidates: list[tuple[str, str]] = []
    for label in ("epoch-1", "epoch-2", "final"):
        cand = checkpoint_root / label
        if (cand / "config.json").is_file():
            candidates.append((label, str(cand)))
    if not candidates and (checkpoint_root / "config.json").is_file():
        candidates.append((checkpoint_root.name, str(checkpoint_root)))
    return candidates


def _create_generator(
    model_path: str,
    tokenizer: Any,
    *,
    backend: str = "auto",
    max_length: int = MAX_SEQ_LENGTH,
) -> BatchGenerator:
    has_vllm = importlib.util.find_spec("vllm") is not None
    if backend == "vllm" or (backend == "auto" and has_vllm):
        return VLLMChatGenerator(model_path, max_model_len=max_length)
    return TransformersChatGenerator(model_path, tokenizer)


def evaluate_checkpoint(
    label: str,
    model_path: str,
    tasks: Sequence[TaskSpec],
    sandbox: SandboxRunner,
    *,
    k_samples: int = 8,
    max_turns: int = MAX_TURNS,
    max_length: int = MAX_SEQ_LENGTH,
    backend: str = "auto",
    hint_jump_limit: int = 24,
    generator_factory: Any | None = None,
) -> dict[str, Any]:
    """Run Pass@1/Pass@k + hygiene + Privileged-Hint Jump on one model checkpoint."""
    from transformers import AutoTokenizer

    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(model_path))
    generator = (
        generator_factory(model_path, tokenizer)
        if generator_factory is not None
        else _create_generator(model_path, tokenizer, backend=backend, max_length=max_length)
    )
    try:
        rollouts = run_batched_episodes(
            tasks,
            generator,
            tokenizer,
            sandbox,
            k_samples=k_samples,
            max_turns=max_turns,
        )
        metrics = evaluate_generation_hygiene(rollouts)

        # Privileged-Hint Jump diagnostic on tasks that had 0 passes without hints.
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rollouts:
            by_task[str(row["task_hash_v1"])].append(row)

        failed_tasks: list[TaskSpec] = []
        hint_prompts: dict[str, str] = {}
        for task in tasks:
            task_rows = by_task.get(task.task_hash_v1, [])
            if any(r["passed"] for r in task_rows):
                continue
            failed_tasks.append(task)
            sample_diff = next((str(r.get("failure_diff") or "") for r in task_rows if r.get("failure_diff")), "")
            hint_prompts[task.task_hash_v1] = format_privileged_hint_prompt(task, sample_diff)
            if len(failed_tasks) >= hint_jump_limit:
                break

        hint_metrics: dict[str, Any] = {
            "num_failed_probed": 0,
            "hint_pass_rate": 0.0,
            "hint_jump": 0.0,
        }
        if failed_tasks:
            hint_rollouts = run_batched_episodes(
                failed_tasks,
                generator,
                tokenizer,
                sandbox,
                k_samples=1,
                max_turns=max_turns,
                prompt_overrides=hint_prompts,
            )
            hint_passes = sum(1 for r in hint_rollouts if r["passed"])
            hint_rate = hint_passes / len(hint_rollouts)
            hint_metrics = {
                "num_failed_probed": len(hint_rollouts),
                "hint_passes": hint_passes,
                "hint_pass_rate": round(hint_rate, 4),
                "hint_jump": round(hint_rate, 4),
            }

        return {
            "label": label,
            "model_path": model_path,
            "metrics": metrics,
            "privileged_hint_probe": hint_metrics,
        }
    finally:
        generator.close()


def evaluate_phase2_promotion_gate(
    *,
    split_name: str = "val",
    checkpoint_dir: Path | None = None,
    explicit_checkpoints: Sequence[str] | None = None,
    baseline_model: str | None = BASE_MODEL_ID,
    include_baseline: bool = True,
    k_samples: int = 8,
    limit: int | None = None,
    max_turns: int = MAX_TURNS,
    max_length: int = MAX_SEQ_LENGTH,
    backend: str = "auto",
    tag: str = "phase2",
    manifest_path: Path | None = None,
    splits_dir: Path = SPLITS_DIR,
    push_cloud: bool = False,
    phase: str = "phase-2-sft",
    hf_tag: str | None = "v0.2-sft",
) -> dict[str, Any]:
    """Compare baseline vs Phase 2 candidate checkpoints and select best epoch."""
    load_env()
    split_file = splits_dir / ("val_tasks.jsonl" if split_name == "val" else "sealed_test.jsonl")
    if not split_file.is_file():
        raise FileNotFoundError(f"Task split file not found: '{split_file}'")
    tasks = load_split_tasks(split_file, limit=limit)
    if not tasks:
        raise ValueError(f"Task split '{split_file}' returned 0 tasks.")

    targets: list[tuple[str, str]] = []
    if include_baseline and baseline_model:
        targets.append(("baseline", baseline_model))

    if explicit_checkpoints:
        for cp in explicit_checkpoints:
            cp_path = Path(cp)
            targets.append((cp_path.name or cp, cp))
    else:
        root = checkpoint_dir or (CHECKPOINTS_DIR / "sft_full")
        targets.extend(discover_candidate_checkpoints(root))

    if not targets:
        raise ValueError("No baseline or candidate checkpoints found to evaluate.")

    resolved_manifest = manifest_path or (MANIFESTS_DIR / f"eval_{tag}_{split_name}.json")
    resolved_manifest.parent.mkdir(parents=True, exist_ok=True)
    sandbox = SandboxRunner()
    use_mlflow = configure_mlflow(
        run_name=f"eval-{tag}-{split_name}",
        tags={"phase": "2_eval", "split": split_name, "tag": tag},
    )
    del use_mlflow

    reports: list[dict[str, Any]] = []
    try:
        for label, model_path in targets:
            print(f"[Eval] Evaluating {label} ({model_path}) on {len(tasks)} {split_name} tasks (k={k_samples})...", flush=True)
            rep = evaluate_checkpoint(
                label,
                model_path,
                tasks,
                sandbox,
                k_samples=k_samples,
                max_turns=max_turns,
                max_length=max_length,
                backend=backend,
            )
            reports.append(rep)
            m = rep["metrics"]
            h = rep["privileged_hint_probe"]
            print(
                f"[Eval] {label}: Pass@1={m['pass_at_1']:.3f} Pass@{m['k_samples']}={m['pass_at_k']:.3f} "
                f"Hygiene={m['turn_hygiene_rate']:.3f} HintJump=+{h['hint_jump']:.3f}",
                flush=True,
            )

        candidates = [r for r in reports if r["label"] != "baseline"] or reports
        best = max(
            candidates,
            key=lambda r: (
                bool(r["metrics"]["passed_hygiene_gate"]),
                float(r["metrics"]["pass_at_1"]),
                float(r["metrics"]["pass_at_k"]),
                float(r["metrics"]["turn_hygiene_rate"]),
            ),
        )

        promoted_cloud: dict[str, str] = {}
        if push_cloud:
            best_path = Path(best["model_path"])
            if best_path.is_dir():
                promoted_cloud = sync_checkpoint_to_cloud(
                    best_path,
                    phase=phase,
                    tag="promoted",
                    hf_tag=hf_tag,
                    update_hf_main=True,
                    push_hf=True,
                    push_azure=True,
                )

        summary = {
            "version": 2,
            "split": split_name,
            "num_tasks": len(tasks),
            "k_samples": k_samples,
            "max_turns": max_turns,
            "max_length": max_length,
            "hygiene_gate_threshold": HYGIENE_GATE_THRESHOLD,
            "best_checkpoint": best["label"],
            "best_model_path": best["model_path"],
            "promotion_gate_passed": bool(
                best["metrics"]["passed_hygiene_gate"]
                and (
                    best["privileged_hint_probe"]["num_failed_probed"] == 0
                    or best["privileged_hint_probe"]["hint_jump"] > 0.0
                )
            ),
            "promoted_cloud": promoted_cloud,
            "reports": reports,
        }
        resolved_manifest.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
        if push_cloud:
            manifest_blob = sync_file_to_azure(resolved_manifest, phase=phase)
            if manifest_blob:
                promoted_cloud["manifest_azure"] = manifest_blob
                summary["promoted_cloud"] = promoted_cloud
                resolved_manifest.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))

        bm = best["metrics"]
        log_mlflow_metrics(
            params={"split": split_name, "best_checkpoint": best["label"], "k_samples": k_samples},
            metrics={
                "best_pass_at_1": float(bm["pass_at_1"]),
                "best_pass_at_k": float(bm["pass_at_k"]),
                "best_turn_hygiene": float(bm["turn_hygiene_rate"]),
                "best_hint_jump": float(best["privileged_hint_probe"]["hint_jump"]),
            },
            artifact_paths=[resolved_manifest],
        )
        return summary
    finally:
        end_mlflow_run()
