"""Phase 3 Multi-Turn GRPO baseline and SDAR self-distillation RL trainer."""

from __future__ import annotations

import copy
import gc
import importlib.util
import json
import math
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.data.collector import format_privileged_hint_prompt
from src.data.rl_miner import resolve_rl_init_model
from src.data.splits import load_split_tasks, load_stratified_tasks
from src.eval.evaluator import (
    HYGIENE_GATE_THRESHOLD,
    BatchGenerator,
    VLLMChatGenerator,
    compute_pass_at_k,
    evaluate_generation_hygiene,
    run_batched_episodes,
)
from src.harness.protocol import configure_tokenizer, tokenize_with_assistant_labels
from src.harness.sandbox import SandboxRunner
from src.harness.tasks import TaskSpec
from src.settings import (
    CHECKPOINTS_DIR,
    MANIFESTS_DIR,
    PRESETS,
    RL_DATA_DIR,
    SPLITS_DIR,
    RLPreset,
    load_env,
)
from src.training.artifacts import (
    configure_mlflow,
    end_mlflow_run,
    log_mlflow_metrics,
    sync_checkpoint_to_cloud,
    sync_file_to_azure,
)
from src.training.sdar_loss import compute_sdar_auxiliary_loss, gather_token_logprobs
from src.training.sft import apply_chat_tokens_to_model


def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@dataclass(slots=True)
class PreparedTrajectory:
    """Aligned student and privileged-teacher tensors for one multi-turn rollout."""

    task_hash_v1: str
    reward: float
    advantage: float
    turns_used: int
    passed: bool
    timed_out: bool
    student_input_ids: torch.Tensor
    student_attention_mask: torch.Tensor
    student_asst_mask: torch.Tensor
    student_targets: torch.Tensor
    teacher_input_ids: torch.Tensor | None
    teacher_attention_mask: torch.Tensor | None
    teacher_asst_mask: torch.Tensor | None
    has_aligned_teacher: bool
    num_asst_tokens: int


def compute_rollout_reward(
    rollout: Mapping[str, Any],
    *,
    timeout_penalty: float = -0.05,
) -> float:
    """Deterministic outcome verifier reward with zero partial formatting reward hacks."""
    if bool(rollout.get("passed")):
        return 1.0
    if rollout.get("error") == "max_turns_exceeded":
        return float(timeout_penalty)
    return 0.0


def compute_group_advantages(
    rollouts: Sequence[Mapping[str, Any]],
    *,
    group_size: int,
    timeout_penalty: float = -0.05,
) -> tuple[list[float], list[float], dict[str, float]]:
    """Compute within-group normalized GRPO advantages across consecutive G rollouts per task."""
    if not rollouts:
        return [], [], {
            "mean_reward": 0.0,
            "train_pass_rate": 0.0,
            "frac_mixed_groups": 0.0,
            "frac_all_zero_groups": 0.0,
            "frac_all_pass_groups": 0.0,
            "timeout_rate": 0.0,
            "avg_turns": 0.0,
        }

    rewards = [compute_rollout_reward(r, timeout_penalty=timeout_penalty) for r in rollouts]
    advantages = [0.0] * len(rollouts)

    num_groups = 0
    mixed_groups = 0
    all_zero_groups = 0
    all_pass_groups = 0

    for start in range(0, len(rollouts), max(1, group_size)):
        end = min(len(rollouts), start + max(1, group_size))
        grp_r = rewards[start:end]
        grp_p = [bool(rollouts[i].get("passed")) for i in range(start, end)]
        num_groups += 1
        if all(grp_p):
            all_pass_groups += 1
        elif not any(grp_p):
            all_zero_groups += 1

        if len(grp_r) > 1 and (max(grp_r) - min(grp_r)) > 1e-8:
            mean_r = sum(grp_r) / len(grp_r)
            var_r = sum((x - mean_r) ** 2 for x in grp_r) / len(grp_r)
            std_r = math.sqrt(var_r)
            if std_r > 1e-6:
                mixed_groups += 1
                for idx in range(start, end):
                    advantages[idx] = (rewards[idx] - mean_r) / (std_r + 1e-8)

    timeouts = sum(1 for r in rollouts if r.get("error") == "max_turns_exceeded")
    avg_turns = sum(int(r.get("turns_used") or 0) for r in rollouts) / len(rollouts)
    pass_rate = sum(1 for r in rollouts if r.get("passed")) / len(rollouts)

    stats = {
        "mean_reward": round(sum(rewards) / len(rewards), 4),
        "train_pass_rate": round(pass_rate, 4),
        "frac_mixed_groups": round(mixed_groups / max(num_groups, 1), 4),
        "frac_all_zero_groups": round(all_zero_groups / max(num_groups, 1), 4),
        "frac_all_pass_groups": round(all_pass_groups / max(num_groups, 1), 4),
        "timeout_rate": round(timeouts / len(rollouts), 4),
        "avg_turns": round(avg_turns, 2),
    }
    return rewards, advantages, stats


def build_rl_trajectory_tensors(
    task: TaskSpec,
    rollout: Mapping[str, Any],
    tokenizer: Any,
    *,
    reward: float,
    advantage: float,
    max_length: int,
    build_teacher: bool = True,
) -> PreparedTrajectory | None:
    """Tokenize `(x, y)` and hint-augmented `(x, c+, y)` with identical aligned assistant targets."""
    messages = list(rollout.get("messages") or [])
    if len(messages) < 3:
        return None

    s_enc = tokenize_with_assistant_labels(tokenizer, messages, add_generation_prompt=False)
    s_ids = s_enc["input_ids"][:max_length]
    s_attn = s_enc["attention_mask"][:max_length]
    s_mask = s_enc["assistant_masks"][:max_length]
    if len(s_ids) < 2:
        return None

    s_ids_t = torch.tensor(s_ids, dtype=torch.long)
    s_attn_t = torch.tensor(s_attn, dtype=torch.long)
    s_asst_t = torch.tensor(s_mask[1:], dtype=torch.bool)
    s_targets_t = s_ids_t[1:].clone()
    num_asst = int(s_asst_t.sum().item())
    if num_asst <= 0:
        return None

    t_ids_t: torch.Tensor | None = None
    t_attn_t: torch.Tensor | None = None
    t_asst_t: torch.Tensor | None = None
    has_aligned_teacher = False

    if build_teacher:
        diff = str(rollout.get("failure_diff") or "") or f"Initial attempt failed ({task.tier.value})."
        teacher_msgs = [dict(m) for m in messages]
        teacher_msgs[1] = {
            "role": "user",
            "content": format_privileged_hint_prompt(task, diff),
        }
        t_enc = tokenize_with_assistant_labels(tokenizer, teacher_msgs, add_generation_prompt=False)
        t_ids = t_enc["input_ids"][:max_length]
        t_attn = t_enc["attention_mask"][:max_length]
        t_mask = t_enc["assistant_masks"][:max_length]
        if len(t_ids) >= 2:
            cand_ids = torch.tensor(t_ids, dtype=torch.long)
            cand_attn = torch.tensor(t_attn, dtype=torch.long)
            cand_asst = torch.tensor(t_mask[1:], dtype=torch.bool)
            cand_targets = cand_ids[1:]
            if int(cand_asst.sum().item()) == num_asst and torch.equal(
                s_targets_t[s_asst_t], cand_targets[cand_asst]
            ):
                t_ids_t = cand_ids
                t_attn_t = cand_attn
                t_asst_t = cand_asst
                has_aligned_teacher = True

    return PreparedTrajectory(
        task_hash_v1=task.task_hash_v1,
        reward=reward,
        advantage=advantage,
        turns_used=int(rollout.get("turns_used") or 0),
        passed=bool(rollout.get("passed")),
        timed_out=(rollout.get("error") == "max_turns_exceeded"),
        student_input_ids=s_ids_t,
        student_attention_mask=s_attn_t,
        student_asst_mask=s_asst_t,
        student_targets=s_targets_t,
        teacher_input_ids=t_ids_t,
        teacher_attention_mask=t_attn_t,
        teacher_asst_mask=t_asst_t,
        has_aligned_teacher=has_aligned_teacher,
        num_asst_tokens=num_asst,
    )


def _resolve_backbone_and_head(model: nn.Module) -> tuple[nn.Module | None, nn.Module | None]:
    """Extract `(transformer_backbone, lm_head)` from CausalLM / PEFT CausalLM when available."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = getattr(base, "model", None)
    lm_head = getattr(base, "lm_head", None)
    if isinstance(backbone, nn.Module) and isinstance(lm_head, nn.Module):
        return backbone, lm_head
    return None, None


def _adapter_disable_ctx(model: nn.Module) -> Any:
    if hasattr(model, "disable_adapter") and callable(model.disable_adapter):
        return model.disable_adapter()
    return nullcontext()


def _forward_asst_features_or_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    asst_mask: torch.Tensor,
) -> tuple[torch.Tensor, nn.Module | None]:
    """Run forward pass once and return `([N_asst, H], lm_head)` or `([N_asst, V], None)` fallback."""
    backbone, lm_head = _resolve_backbone_and_head(model)
    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = out.last_hidden_state[0, :-1, :][asst_mask]
        return hidden, lm_head

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits[0, :-1, :][asst_mask]
    return logits, None


def _compute_logprobs_for_trajectory(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    asst_mask: torch.Tensor,
    targets: torch.Tensor,
    *,
    device: torch.device,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute detached `[N_asst]` token log-probabilities cleanly with bounded chunk VRAM."""
    ids = input_ids.unsqueeze(0).to(device)
    attn = attention_mask.unsqueeze(0).to(device)
    mask = asst_mask.to(device)
    tgt_asst = targets[asst_mask].to(device)

    with torch.no_grad():
        feats_or_logits, lm_head = _forward_asst_features_or_logits(model, ids, attn, mask)
        if lm_head is None:
            return gather_token_logprobs(feats_or_logits, tgt_asst).detach()
        chunks: list[torch.Tensor] = []
        n = feats_or_logits.shape[0]
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            logits_c = lm_head(feats_or_logits[start:end])
            chunks.append(gather_token_logprobs(logits_c, tgt_asst[start:end]).detach())
        return torch.cat(chunks, dim=0)


def train_rl_batch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    trajectories: Sequence[PreparedTrajectory],
    *,
    preset: RLPreset,
    device: torch.device,
    chunk_size: int = 128,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Run one on-policy GRPO + detached-gate SDAR optimizer update across a batch of trajectories."""
    if not trajectories:
        return {
            "grpo_loss": 0.0,
            "kl_div": 0.0,
            "opsd_aux_loss": 0.0,
            "token_entropy": 0.0,
            "clip_frac": 0.0,
            "gate_mean_pos": 0.0,
            "gate_mean_neg": 0.0,
            "grad_norm_grpo": 0.0,
            "grad_norm_sdar": 0.0,
            "grad_norm_total": 0.0,
            "active_tokens": 0.0,
            "sdar_tokens": 0.0,
        }

    total_asst_tokens = sum(t.num_asst_tokens for t in trajectories)
    sdar_flags = [
        preset.lambda_sdar > 0.0
        and t.has_aligned_teacher
        and (not preset.sdar_failed_only or t.reward <= 0.0)
        for t in trajectories
    ]
    total_sdar_tokens = sum(t.num_asst_tokens for t, flag in zip(trajectories, sdar_flags, strict=True) if flag)

    was_training = model.training
    model.eval()
    old_lps: list[torch.Tensor] = []
    ref_lps: list[torch.Tensor] = []
    for t in trajectories:
        old_lps.append(
            _compute_logprobs_for_trajectory(
                model,
                t.student_input_ids,
                t.student_attention_mask,
                t.student_asst_mask,
                t.student_targets,
                device=device,
                chunk_size=chunk_size,
            )
        )
        with _adapter_disable_ctx(model):
            ref_lps.append(
                _compute_logprobs_for_trajectory(
                    model,
                    t.student_input_ids,
                    t.student_attention_mask,
                    t.student_asst_mask,
                    t.student_targets,
                    device=device,
                    chunk_size=chunk_size,
                )
            )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    sum_pg_loss = 0.0
    sum_kl = 0.0
    sum_opsd = 0.0
    sum_entropy = 0.0
    sum_clipped = 0.0
    pos_gate_sum = 0.0
    pos_gate_cnt = 0
    neg_gate_sum = 0.0
    neg_gate_cnt = 0
    grpo_grad_sq = 0.0
    sdar_grad_sq = 0.0

    for idx, t in enumerate(trajectories):
        use_sdar = sdar_flags[idx]
        s_ids = t.student_input_ids.unsqueeze(0).to(device)
        s_attn = t.student_attention_mask.unsqueeze(0).to(device)
        s_mask = t.student_asst_mask.to(device)
        tgt_asst = t.student_targets[t.student_asst_mask].to(device)
        old_lp = old_lps[idx]
        ref_lp = ref_lps[idx]

        s_feats, lm_head = _forward_asst_features_or_logits(model, s_ids, s_attn, s_mask)
        t_feats: torch.Tensor | None = None
        if use_sdar:
            assert t.teacher_input_ids is not None
            assert t.teacher_attention_mask is not None
            assert t.teacher_asst_mask is not None
            t_ids = t.teacher_input_ids.unsqueeze(0).to(device)
            t_attn = t.teacher_attention_mask.unsqueeze(0).to(device)
            t_mask = t.teacher_asst_mask.to(device)
            with torch.no_grad():
                t_feats, _ = _forward_asst_features_or_logits(model, t_ids, t_attn, t_mask)

        n = s_feats.shape[0]
        if lm_head is None:
            # Direct-logits fallback (used by lightweight unit-test models without `.model`/`.lm_head` split).
            s_logits = s_feats
            new_lp = gather_token_logprobs(s_logits, tgt_asst)
            ratio = torch.exp(new_lp - old_lp)
            surr1 = ratio * t.advantage
            surr2 = torch.clamp(ratio, 1.0 - preset.clip_eps, 1.0 + preset.clip_eps) * t.advantage
            pg = -torch.minimum(surr1, surr2)
            log_r = ref_lp - new_lp
            kl = (torch.exp(log_r) - log_r - 1.0).clamp(min=0.0)
            probs = torch.softmax(s_logits.float().detach(), dim=-1)
            ent = -(probs * torch.log_softmax(s_logits.float().detach(), dim=-1)).sum(dim=-1)
            sum_pg_loss += float(pg.sum().item())
            sum_kl += float(kl.sum().item())
            sum_entropy += float(ent.sum().item())
            sum_clipped += float(((ratio < 1.0 - preset.clip_eps) | (ratio > 1.0 + preset.clip_eps)).sum().item())

            rl_loss = (pg.sum() + preset.kl_coef * kl.sum()) / max(total_asst_tokens, 1)
            g_rl = torch.autograd.grad(rl_loss, s_feats, retain_graph=use_sdar, allow_unused=True)[0]
            if g_rl is None:
                g_rl = torch.zeros_like(s_feats)
            grpo_grad_sq += float(g_rl.float().pow(2).sum().item())
            upstream = g_rl
            if use_sdar and t_feats is not None:
                sdar_out = compute_sdar_auxiliary_loss(
                    s_logits.unsqueeze(0),
                    t_feats.unsqueeze(0),
                    tgt_asst.unsqueeze(0),
                    torch.ones((1, n), dtype=torch.bool, device=device),
                    beta=preset.beta,
                    lambda_sdar=preset.lambda_sdar,
                    top_k=preset.topk_kl,
                )
                scaled_sdar = sdar_out.loss * (n / max(total_sdar_tokens, 1))
                sum_opsd += float((sdar_out.loss.detach() * n).item())
                pos_mask = sdar_out.delta[0] > 0
                neg_mask = sdar_out.delta[0] < 0
                if pos_mask.any():
                    pos_gate_sum += float(sdar_out.gate[0][pos_mask].sum().item())
                    pos_gate_cnt += int(pos_mask.sum().item())
                if neg_mask.any():
                    neg_gate_sum += float(sdar_out.gate[0][neg_mask].sum().item())
                    neg_gate_cnt += int(neg_mask.sum().item())
                g_sd = torch.autograd.grad(scaled_sdar, s_feats, allow_unused=True)[0]
                if g_sd is None:
                    g_sd = torch.zeros_like(s_feats)
                sdar_grad_sq += float(g_sd.float().pow(2).sum().item())
                upstream = upstream + g_sd
            s_feats.backward(upstream)
            continue

        grpo_upstream = torch.zeros_like(s_feats)
        sdar_upstream = torch.zeros_like(s_feats) if use_sdar else None

        for start in range(0, n, max(1, chunk_size)):
            end = min(n, start + max(1, chunk_size))
            c = end - start
            h_c = s_feats[start:end].detach().requires_grad_(True)
            s_logits_c = lm_head(h_c)
            tgt_c = tgt_asst[start:end]
            new_lp_c = gather_token_logprobs(s_logits_c, tgt_c)
            old_lp_c = old_lp[start:end]
            ref_lp_c = ref_lp[start:end]

            ratio = torch.exp(new_lp_c - old_lp_c)
            surr1 = ratio * t.advantage
            surr2 = torch.clamp(ratio, 1.0 - preset.clip_eps, 1.0 + preset.clip_eps) * t.advantage
            pg_c = -torch.minimum(surr1, surr2)
            log_r = ref_lp_c - new_lp_c
            kl_c = (torch.exp(log_r) - log_r - 1.0).clamp(min=0.0)

            with torch.no_grad():
                logp_full = torch.log_softmax(s_logits_c.float(), dim=-1)
                ent_c = -(logp_full.exp() * logp_full).sum(dim=-1)
                sum_pg_loss += float(pg_c.sum().item())
                sum_kl += float(kl_c.sum().item())
                sum_entropy += float(ent_c.sum().item())
                sum_clipped += float(
                    ((ratio < 1.0 - preset.clip_eps) | (ratio > 1.0 + preset.clip_eps)).sum().item()
                )

            rl_chunk = (pg_c.sum() + preset.kl_coef * kl_c.sum()) / max(total_asst_tokens, 1)
            if use_sdar and t_feats is not None and sdar_upstream is not None:
                with torch.no_grad():
                    t_logits_c = lm_head(t_feats[start:end])
                sdar_out = compute_sdar_auxiliary_loss(
                    s_logits_c.unsqueeze(0),
                    t_logits_c.unsqueeze(0),
                    tgt_c.unsqueeze(0),
                    torch.ones((1, c), dtype=torch.bool, device=device),
                    beta=preset.beta,
                    lambda_sdar=preset.lambda_sdar,
                    top_k=preset.topk_kl,
                )
                sdar_chunk = sdar_out.loss * (c / max(total_sdar_tokens, 1))
                with torch.no_grad():
                    sum_opsd += float((sdar_out.loss.detach() * c).item())
                    pos_mask = sdar_out.delta[0] > 0
                    neg_mask = sdar_out.delta[0] < 0
                    if pos_mask.any():
                        pos_gate_sum += float(sdar_out.gate[0][pos_mask].sum().item())
                        pos_gate_cnt += int(pos_mask.sum().item())
                    if neg_mask.any():
                        neg_gate_sum += float(sdar_out.gate[0][neg_mask].sum().item())
                        neg_gate_cnt += int(neg_mask.sum().item())

                g_grpo_c = torch.autograd.grad(rl_chunk, h_c, retain_graph=True, allow_unused=True)[0]
                g_sdar_c = torch.autograd.grad(sdar_chunk, h_c, allow_unused=True)[0]
                if g_grpo_c is None:
                    g_grpo_c = torch.zeros_like(h_c)
                if g_sdar_c is None:
                    g_sdar_c = torch.zeros_like(h_c)
                grpo_upstream[start:end] = g_grpo_c.detach()
                sdar_upstream[start:end] = g_sdar_c.detach()
                grpo_grad_sq += float(g_grpo_c.float().pow(2).sum().item())
                sdar_grad_sq += float(g_sdar_c.float().pow(2).sum().item())
            else:
                g_grpo_c = torch.autograd.grad(rl_chunk, h_c, allow_unused=True)[0]
                if g_grpo_c is None:
                    g_grpo_c = torch.zeros_like(h_c)
                grpo_upstream[start:end] = g_grpo_c.detach()
                grpo_grad_sq += float(g_grpo_c.float().pow(2).sum().item())

        total_upstream = grpo_upstream + sdar_upstream if sdar_upstream is not None else grpo_upstream
        s_feats.backward(total_upstream)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    grad_norm_total = 0.0
    if trainable_params:
        norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        grad_norm_total = float(norm_t.item()) if hasattr(norm_t, "item") else float(norm_t)
    optimizer.step()
    if not was_training:
        model.eval()

    return {
        "grpo_loss": round(sum_pg_loss / max(total_asst_tokens, 1), 5),
        "kl_div": round(sum_kl / max(total_asst_tokens, 1), 5),
        "opsd_aux_loss": round(sum_opsd / max(total_sdar_tokens, 1), 6) if total_sdar_tokens > 0 else 0.0,
        "token_entropy": round(sum_entropy / max(total_asst_tokens, 1), 4),
        "clip_frac": round(sum_clipped / max(total_asst_tokens, 1), 4),
        "gate_mean_pos": round(pos_gate_sum / max(pos_gate_cnt, 1), 4) if pos_gate_cnt > 0 else 0.0,
        "gate_mean_neg": round(neg_gate_sum / max(neg_gate_cnt, 1), 4) if neg_gate_cnt > 0 else 0.0,
        "grad_norm_grpo": round(math.sqrt(grpo_grad_sq), 5),
        "grad_norm_sdar": round(math.sqrt(sdar_grad_sq), 5),
        "grad_norm_total": round(grad_norm_total, 5),
        "active_tokens": float(total_asst_tokens),
        "sdar_tokens": float(total_sdar_tokens),
    }


def save_rl_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    target_dir: Path,
    *,
    save_merged: bool = False,
    init_model_path: str | None = None,
) -> Path:
    """Save PEFT LoRA adapter (or CPU-merged standalone BF16 weights with zero GPU VRAM spike)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = model.module if hasattr(model, "module") else model
    apply_chat_tokens_to_model(unwrapped, tokenizer)
    if save_merged and hasattr(unwrapped, "merge_and_unload"):
        param_dev = next(unwrapped.parameters()).device
        use_cpu_reload = False
        if init_model_path and param_dev.type == "cuda" and _has_package("peft"):
            from peft import PeftModel

            use_cpu_reload = isinstance(unwrapped, PeftModel)
        if use_cpu_reload and init_model_path is not None:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM

            tmp_adapter = Path(tempfile.mkdtemp(prefix="ma_rl_merge_"))
            try:
                unwrapped.save_pretrained(str(tmp_adapter), safe_serialization=True)
                cpu_base = AutoModelForCausalLM.from_pretrained(init_model_path, torch_dtype=torch.bfloat16)
                merged_cpu = PeftModel.from_pretrained(cpu_base, str(tmp_adapter)).merge_and_unload()
                apply_chat_tokens_to_model(merged_cpu, tokenizer)
                merged_cpu.save_pretrained(str(target_dir), safe_serialization=True)
                del merged_cpu, cpu_base
                gc.collect()
            finally:
                shutil.rmtree(tmp_adapter, ignore_errors=True)
        else:
            merged_copy = copy.deepcopy(unwrapped).merge_and_unload()
            apply_chat_tokens_to_model(merged_copy, tokenizer)
            merged_copy.save_pretrained(str(target_dir), safe_serialization=True)
            del merged_copy
            gc.collect()
    else:
        unwrapped.save_pretrained(str(target_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(target_dir))
    return target_dir


def compute_paired_audit(
    current_rollouts: Sequence[Mapping[str, Any]],
    baseline_passed_by_hash: Mapping[str, bool],
) -> dict[str, int]:
    """Compute paired `fixed` vs `broke` counts relative to baseline Phase 2 SFT."""
    current_by_hash: dict[str, bool] = {}
    for row in current_rollouts:
        th = str(row["task_hash_v1"])
        current_by_hash[th] = current_by_hash.get(th, False) or bool(row.get("passed"))

    fixed = 0
    broke = 0
    stayed_pass = 0
    stayed_fail = 0
    for th, now_ok in current_by_hash.items():
        if th not in baseline_passed_by_hash:
            continue
        prev_ok = bool(baseline_passed_by_hash[th])
        if not prev_ok and now_ok:
            fixed += 1
        elif prev_ok and not now_ok:
            broke += 1
        elif prev_ok and now_ok:
            stayed_pass += 1
        else:
            stayed_fail += 1
    return {
        "fixed": fixed,
        "broke": broke,
        "net_delta": fixed - broke,
        "stayed_pass": stayed_pass,
        "stayed_fail": stayed_fail,
    }


def evaluate_rl_validation(
    val_tasks: Sequence[TaskSpec],
    generator: BatchGenerator,
    tokenizer: Any,
    sandbox: SandboxRunner,
    *,
    k_samples: int = 4,
    max_turns: int = 14,
    max_turn_tokens: int = 2048,
    baseline_passed_by_hash: Mapping[str, bool] | None = None,
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Run hint-free validation (`val_pass@1`, `val_pass@k`, per-tier, paired `fixed/broke`)."""
    rollouts = run_batched_episodes(
        val_tasks,
        generator,
        tokenizer,
        sandbox,
        k_samples=k_samples,
        max_turns=max_turns,
        max_turn_tokens=max_turn_tokens,
    )
    summary = evaluate_generation_hygiene(rollouts)

    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rollouts:
        by_task[str(row["task_hash_v1"])].append(row)

    passed_map: dict[str, bool] = {}
    p4_scores: list[float] = []
    for task in val_tasks:
        t_rows = by_task.get(task.task_hash_v1, [])
        c = sum(1 for r in t_rows if r.get("passed"))
        passed_map[task.task_hash_v1] = c > 0
        p4_scores.append(compute_pass_at_k(len(t_rows), c, min(k_samples, len(t_rows))))

    summary["val_pass_at_1"] = summary["pass_at_1"]
    summary[f"val_pass_at_{k_samples}"] = round(sum(p4_scores) / max(len(p4_scores), 1), 4)
    if baseline_passed_by_hash is not None:
        summary["paired_vs_sft"] = compute_paired_audit(rollouts, baseline_passed_by_hash)
    return summary, passed_map


class _ModelAdapterGenerator(BatchGenerator):
    """Lightweight fallback rollout generator wrapping an in-memory HuggingFace policy model."""

    def __init__(self, model: nn.Module, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        stop_tokens: Sequence[str] = ("<|im_end|>",),
    ) -> list[str]:
        del stop_tokens
        if not prompts:
            return []
        was_training = self.model.training
        self.model.eval()
        self.tokenizer.padding_side = "left"
        device = next(self.model.parameters()).device
        eos_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        do_sample = temperature > 0.0
        results: list[str] = []
        with torch.inference_mode():
            for prompt in prompts:
                enc = self.tokenizer([prompt], return_tensors="pt").to(device)
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "do_sample": do_sample,
                    "eos_token_id": eos_id,
                    "pad_token_id": self.tokenizer.pad_token_id,
                }
                if do_sample:
                    gen_kw["temperature"] = temperature
                    gen_kw["top_p"] = top_p
                    gen_kw["top_k"] = top_k
                out_ids = self.model.generate(**enc, **gen_kw)
                prompt_len = enc["input_ids"].shape[1]
                results.append(self.tokenizer.decode(out_ids[0, prompt_len:], skip_special_tokens=True))
        if was_training:
            self.model.train()
        return results


def _sync_vllm_lora(
    actor: VLLMChatGenerator,
    model: nn.Module,
    tokenizer: Any,
    sync_root: Path,
    req_name: str,
    req_id: int,
    *,
    wake: bool = False,
) -> None:
    """Save current LoRA adapter into a fresh subdir and point `vLLM` at it without stale mmap reuse."""
    if wake:
        actor.wake_up()
    step_dir = sync_root / req_name
    save_rl_checkpoint(model, tokenizer, step_dir, save_merged=False)
    for child in sorted(sync_root.iterdir(), key=lambda p: p.stat().st_mtime)[:-2]:
        if child != step_dir and child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
    from vllm.lora.request import LoRARequest

    actor.set_lora_request(LoRARequest(req_name, req_id, str(step_dir)))


def _build_lora_model(
    init_model_path: str,
    preset: RLPreset,
    tokenizer: Any,
    *,
    device: torch.device,
) -> nn.Module:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(init_model_path, torch_dtype=dtype)
    apply_chat_tokens_to_model(base_model, tokenizer)
    if device.type == "cuda":
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=preset.lora_r,
        lora_alpha=preset.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    return peft_model.to(device)


def run_rl(
    *,
    preset_name: str = "sdar_full",
    dataset_path: Path = RL_DATA_DIR / "rl_train.jsonl",
    val_split_path: Path = SPLITS_DIR / "val_tasks.jsonl",
    init_checkpoint: str | None = None,
    hf_revision: str | None = None,
    output_dir: Path | None = None,
    manifest_path: Path | None = None,
    limit: int | None = None,
    val_limit: int | None = None,
    val_k_override: int | None = None,
    max_steps_override: int | None = None,
    batch_prompts_override: int | None = None,
    eval_steps_override: int | None = None,
    save_steps_override: int | None = None,
    backend: str = "auto",
    seed: int = 42,
    push_cloud: bool = False,
    phase: str = "phase-3-rl",
    hf_tag: str | None = "v0.3-rl",
    model_factory: Callable[[str, RLPreset, Any, torch.device], nn.Module] | None = None,
    tokenizer_factory: Callable[[str], Any] | None = None,
    actor_factory: Callable[[str, nn.Module, Any, RLPreset], BatchGenerator] | None = None,
    sandbox_factory: Callable[[], SandboxRunner] | None = None,
) -> dict[str, Any]:
    """Train Phase 3 Multi-Turn GRPO (`lambda_sdar=0`) or SDAR (`lambda_sdar>0`) from Phase 2 SFT."""
    load_env()
    preset_raw = PRESETS.get(preset_name)
    valid = [k for k, v in PRESETS.items() if isinstance(v, RLPreset)]
    if preset_raw is None:
        raise ValueError(f"Unknown RL preset {preset_name!r}. Expected one of {valid}.")
    if not isinstance(preset_raw, RLPreset):
        raise TypeError(f"Preset {preset_name!r} is not an RL preset. Expected one of {valid}.")
    preset = preset_raw

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"RL dataset not found at '{dataset_path}'. Run `miniagent rl-mine` or `--stage rl_mine` first."
        )
    train_tasks = load_split_tasks(dataset_path, limit=limit)
    if not train_tasks:
        raise ValueError(f"RL dataset '{dataset_path}' contains 0 tasks.")
    val_tasks = (
        load_stratified_tasks(val_split_path, limit=val_limit) if val_split_path.is_file() else []
    )

    init_model_path = (
        resolve_rl_init_model(init_checkpoint)
        if not init_checkpoint or not Path(init_checkpoint).exists()
        else str(Path(init_checkpoint))
    )
    if init_checkpoint and hf_revision:
        from src.training.artifacts import resolve_model_source

        init_model_path = resolve_model_source(init_checkpoint, revision=hf_revision)

    resolved_out = output_dir or (CHECKPOINTS_DIR / preset.name)
    resolved_manifest = manifest_path or (MANIFESTS_DIR / f"rl_{preset.name}.json")
    resolved_out.mkdir(parents=True, exist_ok=True)
    resolved_manifest.parent.mkdir(parents=True, exist_ok=True)

    max_steps = max_steps_override if max_steps_override is not None else preset.max_steps
    batch_prompts = batch_prompts_override if batch_prompts_override is not None else preset.batch_prompts
    eval_steps = eval_steps_override if eval_steps_override is not None else preset.eval_steps
    save_steps = save_steps_override if save_steps_override is not None else preset.save_steps
    val_k = val_k_override if val_k_override is not None else preset.val_k_samples

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    if tokenizer_factory is not None:
        tokenizer = configure_tokenizer(tokenizer_factory(init_model_path))
    else:
        from transformers import AutoTokenizer

        tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(init_model_path))

    model = (
        model_factory(init_model_path, preset, tokenizer, device)
        if model_factory is not None
        else _build_lora_model(init_model_path, preset, tokenizer, device=device)
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=preset.learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_steps))

    use_vllm = backend == "vllm" or (backend == "auto" and device.type == "cuda" and _has_package("vllm"))
    sleep_enabled = False
    if actor_factory is not None:
        actor: BatchGenerator = actor_factory(init_model_path, model, tokenizer, preset)
    elif use_vllm:
        max_num_seqs = max(64, batch_prompts * preset.num_generations * 2)
        try:
            actor = VLLMChatGenerator(
                init_model_path,
                max_model_len=preset.max_length,
                gpu_memory_utilization=preset.vllm_gpu_memory_utilization,
                max_num_seqs=max_num_seqs,
                enable_lora=True,
                max_loras=2,
                max_lora_rank=max(64, preset.lora_r),
                enable_sleep_mode=True,
            )
            sleep_enabled = True
        except Exception as exc:  # noqa: BLE001
            print(f"[RL] Note: vLLM sleep mode disabled ({type(exc).__name__}: {exc})", flush=True)
            actor = VLLMChatGenerator(
                init_model_path,
                max_model_len=preset.max_length,
                gpu_memory_utilization=preset.vllm_gpu_memory_utilization,
                max_num_seqs=max_num_seqs,
                enable_lora=True,
                max_loras=2,
                max_lora_rank=max(64, preset.lora_r),
                enable_sleep_mode=False,
            )
    else:
        actor = _ModelAdapterGenerator(model, tokenizer)

    sandbox = sandbox_factory() if sandbox_factory is not None else SandboxRunner()
    use_mlflow = configure_mlflow(
        run_name=f"phase3-{preset.name}",
        tags={"phase": "3_rl", "mode": preset.mode, "preset": preset.name},
    )
    del use_mlflow

    adapter_sync_dir = Path(tempfile.mkdtemp(prefix="ma_rl_lora_sync_"))
    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    cloud_uploads: dict[str, Any] = {}
    best_val_score: tuple[bool, float, float, int] = (False, -1.0, -1.0, -10**9)
    best_step = 0
    best_dir = resolved_out / "best"

    try:
        # Step-0 hint-free baseline on val_tasks for exact paired fixed/broke tracking.
        baseline_val_summary: dict[str, Any] = {}
        baseline_val_map: dict[str, bool] | None = None
        if val_tasks:
            baseline_val_summary, baseline_val_map = evaluate_rl_validation(
                val_tasks,
                actor,
                tokenizer,
                sandbox,
                k_samples=val_k,
                max_turns=preset.max_turns,
                max_turn_tokens=preset.max_turn_tokens,
            )
            print(
                f"[RL Eval @ step 0 (SFT)] Pass@1={baseline_val_summary['val_pass_at_1']:.3f} "
                f"Pass@{val_k}={baseline_val_summary[f'val_pass_at_{val_k}']:.3f} "
                f"Hygiene={baseline_val_summary['turn_hygiene_rate']:.3f}",
                flush=True,
            )
            log_mlflow_metrics(
                metrics={
                    "val_pass_at_1": float(baseline_val_summary["val_pass_at_1"]),
                    f"val_pass_at_{val_k}": float(baseline_val_summary[f"val_pass_at_{val_k}"]),
                    "val_turn_hygiene": float(baseline_val_summary["turn_hygiene_rate"]),
                },
                step=0,
            )

        if sleep_enabled and isinstance(actor, VLLMChatGenerator):
            actor.sleep(level=1)

        task_cursor = 0
        for step in range(1, max_steps + 1):
            batch_tasks: list[TaskSpec] = []
            for _ in range(batch_prompts):
                batch_tasks.append(train_tasks[task_cursor % len(train_tasks)])
                task_cursor += 1

            # Sync current LoRA adapter cleanly into vLLM when colocated.
            if isinstance(actor, VLLMChatGenerator):
                _sync_vllm_lora(
                    actor,
                    model,
                    tokenizer,
                    adapter_sync_dir,
                    f"step_{step}",
                    step,
                    wake=sleep_enabled,
                )

            rollouts = run_batched_episodes(
                batch_tasks,
                actor,
                tokenizer,
                sandbox,
                k_samples=preset.num_generations,
                max_turns=preset.max_turns,
                max_turn_tokens=preset.max_turn_tokens,
                include_messages=True,
            )

            if sleep_enabled and isinstance(actor, VLLMChatGenerator):
                actor.sleep(level=1)

            rewards, advantages, group_stats = compute_group_advantages(
                rollouts,
                group_size=preset.num_generations,
                timeout_penalty=preset.timeout_penalty,
            )
            task_by_hash = {t.task_hash_v1: t for t in batch_tasks}
            prepared: list[PreparedTrajectory] = []
            for r_row, rew, adv in zip(rollouts, rewards, advantages, strict=True):
                spec = task_by_hash.get(str(r_row["task_hash_v1"]))
                if spec is None:
                    continue
                traj = build_rl_trajectory_tensors(
                    spec,
                    r_row,
                    tokenizer,
                    reward=rew,
                    advantage=adv,
                    max_length=preset.max_length,
                    build_teacher=(preset.lambda_sdar > 0.0),
                )
                if traj is not None:
                    prepared.append(traj)

            step_losses = train_rl_batch(
                model,
                optimizer,
                prepared,
                preset=preset,
                device=device,
            )
            scheduler.step()
            current_lr = float(scheduler.get_last_lr()[0])

            step_record = {
                "step": step,
                "lr": current_lr,
                **group_stats,
                **step_losses,
            }
            history.append(step_record)

            if step == 1 or step % max(1, preset.log_steps) == 0 or step == max_steps:
                print(
                    f"[RL {preset.name} step {step}/{max_steps}] "
                    f"reward={group_stats['mean_reward']:.3f} mixed={group_stats['frac_mixed_groups']:.2f} "
                    f"turns={group_stats['avg_turns']:.2f} kl={step_losses['kl_div']:.4f} "
                    f"ent={step_losses['token_entropy']:.3f} opsd={step_losses['opsd_aux_loss']:.5f} "
                    f"g_pos={step_losses['gate_mean_pos']:.3f} g_neg={step_losses['gate_mean_neg']:.3f} "
                    f"gn_grpo={step_losses['grad_norm_grpo']:.4f} gn_sdar={step_losses['grad_norm_sdar']:.4f}",
                    flush=True,
                )
                log_mlflow_metrics(
                    metrics={k: float(v) for k, v in step_record.items() if k != "step"},
                    step=step,
                )

            if save_steps > 0 and step % save_steps == 0:
                step_dir = save_rl_checkpoint(model, tokenizer, resolved_out / f"step-{step}", save_merged=False)
                if push_cloud:
                    cloud_uploads[f"step-{step}"] = sync_checkpoint_to_cloud(
                        step_dir,
                        phase=f"{phase}/{preset.name}",
                        tag=f"step-{step}",
                        push_hf=False,
                        push_azure=True,
                    )

            if val_tasks and eval_steps > 0 and (step % eval_steps == 0 or step == max_steps):
                if isinstance(actor, VLLMChatGenerator):
                    _sync_vllm_lora(
                        actor,
                        model,
                        tokenizer,
                        adapter_sync_dir,
                        f"eval_{step}",
                        max_steps + step,
                        wake=sleep_enabled,
                    )

                val_summary, _ = evaluate_rl_validation(
                    val_tasks,
                    actor,
                    tokenizer,
                    sandbox,
                    k_samples=val_k,
                    max_turns=preset.max_turns,
                    max_turn_tokens=preset.max_turn_tokens,
                    baseline_passed_by_hash=baseline_val_map,
                )
                if sleep_enabled and isinstance(actor, VLLMChatGenerator) and step < max_steps:
                    actor.sleep(level=1)

                val_entry = {"step": step, **val_summary}
                val_history.append(val_entry)
                paired = val_summary.get("paired_vs_sft", {"fixed": 0, "broke": 0, "net_delta": 0})
                print(
                    f"[RL Eval @ step {step}] Pass@1={val_summary['val_pass_at_1']:.3f} "
                    f"Pass@{val_k}={val_summary[f'val_pass_at_{val_k}']:.3f} "
                    f"Hygiene={val_summary['turn_hygiene_rate']:.3f} "
                    f"Fixed/Broke={paired['fixed']}/{paired['broke']}",
                    flush=True,
                )
                log_mlflow_metrics(
                    metrics={
                        "val_pass_at_1": float(val_summary["val_pass_at_1"]),
                        f"val_pass_at_{val_k}": float(val_summary[f"val_pass_at_{val_k}"]),
                        "val_turn_hygiene": float(val_summary["turn_hygiene_rate"]),
                        "val_fixed": float(paired["fixed"]),
                        "val_broke": float(paired["broke"]),
                    },
                    step=step,
                )
                score = (
                    bool(val_summary["turn_hygiene_rate"] >= HYGIENE_GATE_THRESHOLD),
                    float(val_summary["val_pass_at_1"]),
                    float(val_summary[f"val_pass_at_{val_k}"]),
                    int(paired["net_delta"]),
                )
                if score > best_val_score:
                    best_val_score = score
                    best_step = step
                    save_rl_checkpoint(
                        model,
                        tokenizer,
                        best_dir,
                        save_merged=True,
                        init_model_path=init_model_path,
                    )

        final_adapter_dir = save_rl_checkpoint(model, tokenizer, resolved_out / "final_adapter", save_merged=False)
        final_merged_dir = save_rl_checkpoint(
            model,
            tokenizer,
            resolved_out / "final",
            save_merged=True,
            init_model_path=init_model_path,
        )

        if push_cloud:
            promote_src = best_dir if (best_dir / "config.json").is_file() else final_merged_dir
            cloud_uploads["final_adapter"] = sync_checkpoint_to_cloud(
                final_adapter_dir,
                phase=f"{phase}/{preset.name}",
                tag="final_adapter",
                push_hf=False,
                push_azure=True,
            )
            cloud_uploads["promoted"] = sync_checkpoint_to_cloud(
                promote_src,
                phase=phase,
                tag="promoted" if preset.mode == "sdar" else preset.name,
                hf_tag=hf_tag if preset.mode == "sdar" else None,
                update_hf_main=(preset.name == "sdar_full"),
                push_hf=(preset.name == "sdar_full"),
                push_azure=True,
            )

        manifest = {
            "version": 1,
            "preset": preset.name,
            "mode": preset.mode,
            "init_checkpoint": init_checkpoint or init_model_path,
            "resolved_init_model": init_model_path,
            "dataset_path": str(dataset_path),
            "num_train_tasks": len(train_tasks),
            "num_val_tasks": len(val_tasks),
            "max_steps": max_steps,
            "batch_prompts": batch_prompts,
            "num_generations": preset.num_generations,
            "lambda_sdar": preset.lambda_sdar,
            "beta": preset.beta,
            "kl_coef": preset.kl_coef,
            "sdar_failed_only": preset.sdar_failed_only,
            "best_val_step": best_step,
            "best_checkpoint_dir": str(best_dir if best_step > 0 else final_merged_dir),
            "final_merged_dir": str(final_merged_dir),
            "baseline_val_summary": baseline_val_summary,
            "val_history": val_history,
            "last_train_metrics": history[-1] if history else {},
            "cloud_uploads": cloud_uploads,
        }
        resolved_manifest.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
        if push_cloud:
            b_man = sync_file_to_azure(resolved_manifest, phase=f"{phase}/{preset.name}")
            if b_man:
                cloud_uploads["manifest_azure"] = b_man
                manifest["cloud_uploads"] = cloud_uploads
                resolved_manifest.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))

        log_mlflow_metrics(
            params={"preset": preset.name, "mode": preset.mode, "max_steps": max_steps},
            artifact_paths=[resolved_manifest],
        )
        return manifest
    finally:
        actor.close()
        shutil.rmtree(adapter_sync_dir, ignore_errors=True)
        end_mlflow_run()
