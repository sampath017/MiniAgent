"""Detached sigmoid-gated reverse-KL auxiliary OPSD loss for SDAR (arXiv:2605.15155)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True, slots=True)
class SDARLossOutput:
    """Container for SDAR auxiliary loss and Phase 4 monitoring diagnostics."""

    loss: Tensor
    rev_kl: Tensor
    delta: Tensor
    gate: Tensor
    gate_mean_pos: Tensor
    gate_mean_neg: Tensor
    active_tokens: Tensor


def gather_token_logprobs(logits: Tensor, target_ids: Tensor) -> Tensor:
    """Compute log-probabilities of `target_ids` from `[..., V]` logits safely ignoring -100."""
    safe_targets = target_ids.clamp(min=0)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    gathered = torch.gather(log_probs, dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    valid = target_ids >= 0
    return torch.where(valid, gathered, torch.zeros_like(gathered))


def compute_detached_sigmoid_gate(
    teacher_logprobs: Tensor,
    student_logprobs: Tensor,
    beta: float = 5.0,
) -> tuple[Tensor, Tensor]:
    """Compute Δ_t = log π_T(y_t|x,c+,y_<t) - log π_θ(y_t|x,y_<t) and stop_grad(σ(β·Δ_t))."""
    with torch.no_grad():
        delta = (teacher_logprobs - student_logprobs).detach()
        gate = torch.sigmoid(beta * delta).detach()
    return delta, gate


def compute_reverse_kl(
    student_logits: Tensor,
    teacher_logits: Tensor,
    *,
    top_k: int | None = 64,
    eps: float = 1e-8,
) -> Tensor:
    """Compute per-token reverse KL D_KL(π_θ || π_T) via full vocab or Top-K + residual tail bucket."""
    s_logits_f32 = student_logits.float()
    with torch.no_grad():
        t_logits_f32 = teacher_logits.detach().float()

    s_log_probs = F.log_softmax(s_logits_f32, dim=-1)
    t_log_probs = F.log_softmax(t_logits_f32, dim=-1)

    vocab_size = s_logits_f32.shape[-1]
    if top_k is None or top_k >= vocab_size:
        s_probs = s_log_probs.exp()
        rev_kl = (s_probs * (s_log_probs - t_log_probs)).sum(dim=-1)
        return rev_kl.clamp(min=0.0)

    # Top-K student support + residual tail mass bucket keeps KL >= 0 with low memory footprint
    s_probs_full = s_log_probs.exp()
    topk_probs, topk_idx = torch.topk(s_probs_full, k=top_k, dim=-1)
    topk_t_probs = torch.gather(t_log_probs.exp(), dim=-1, index=topk_idx)

    s_tail = (1.0 - topk_probs.sum(dim=-1, keepdim=True)).clamp(min=eps)
    t_tail = (1.0 - topk_t_probs.sum(dim=-1, keepdim=True)).clamp(min=eps)

    p = torch.cat([topk_probs.clamp(min=eps), s_tail], dim=-1)
    q = torch.cat([topk_t_probs.clamp(min=eps), t_tail], dim=-1)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)

    rev_kl = (p * (p.log() - q.log())).sum(dim=-1)
    return rev_kl.clamp(min=0.0)


def compute_sdar_auxiliary_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    target_ids: Tensor,
    assistant_mask: Tensor,
    *,
    beta: float = 5.0,
    lambda_sdar: float = 0.01,
    top_k: int | None = 64,
    rewards: Tensor | None = None,
    failed_only: bool = False,
) -> SDARLossOutput:
    """Compute SDAR detached sigmoid-gated reverse-KL auxiliary loss over assistant tokens."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Logits shape mismatch: student {tuple(student_logits.shape)} vs teacher {tuple(teacher_logits.shape)}"
        )

    mask = assistant_mask.bool() & (target_ids >= 0)
    if failed_only and rewards is not None:
        failed_episodes = (rewards <= 0.0).view(-1, *([1] * (mask.ndim - 1)))
        mask = mask & failed_episodes

    student_tok_lp = gather_token_logprobs(student_logits, target_ids)
    with torch.no_grad():
        teacher_tok_lp = gather_token_logprobs(teacher_logits.detach(), target_ids)

    delta, gate = compute_detached_sigmoid_gate(teacher_tok_lp, student_tok_lp, beta=beta)
    rev_kl = compute_reverse_kl(student_logits, teacher_logits, top_k=top_k)

    mask_f = mask.to(rev_kl.dtype)
    active_count = mask_f.sum()

    if active_count.item() == 0:
        zero = (student_logits.sum() * 0.0).to(rev_kl.dtype)
        return SDARLossOutput(
            loss=zero,
            rev_kl=rev_kl,
            delta=delta,
            gate=gate,
            gate_mean_pos=zero.detach(),
            gate_mean_neg=zero.detach(),
            active_tokens=active_count.detach(),
        )

    weighted_kl = (gate * rev_kl * mask_f).sum() / active_count.clamp(min=1.0)
    loss = lambda_sdar * weighted_kl

    pos_mask = mask & (delta > 0)
    neg_mask = mask & (delta < 0)
    gate_mean_pos = (
        gate[pos_mask].mean().detach()
        if pos_mask.any()
        else torch.zeros((), dtype=gate.dtype, device=gate.device)
    )
    gate_mean_neg = (
        gate[neg_mask].mean().detach()
        if neg_mask.any()
        else torch.zeros((), dtype=gate.dtype, device=gate.device)
    )

    return SDARLossOutput(
        loss=loss,
        rev_kl=rev_kl,
        delta=delta,
        gate=gate,
        gate_mean_pos=gate_mean_pos,
        gate_mean_neg=gate_mean_neg,
        active_tokens=active_count.detach(),
    )
