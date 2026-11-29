"""Tests for SDAR detached sigmoid gate asymmetry, reverse KL, masking, and gradient flow."""

from __future__ import annotations

import torch

from src.training.sdar_loss import (
    compute_detached_sigmoid_gate,
    compute_reverse_kl,
    compute_sdar_auxiliary_loss,
)


def test_detached_sigmoid_gate_asymmetry_and_no_grad() -> None:
    student_lp = torch.tensor([-2.0, -1.0, -1.5], requires_grad=True)
    teacher_lp = torch.tensor([-0.5, -3.0, -1.5])

    delta, gate = compute_detached_sigmoid_gate(teacher_lp, student_lp, beta=5.0)
    assert delta.requires_grad is False
    assert gate.requires_grad is False

    # Δ > 0 -> gate > 0.5; Δ < 0 -> gate < 0.5; Δ == 0 -> gate == 0.5
    assert delta[0].item() > 0.0 and gate[0].item() > 0.5
    assert delta[1].item() < 0.0 and gate[1].item() < 0.5
    assert torch.isclose(delta[2], torch.tensor(0.0))
    assert torch.isclose(gate[2], torch.tensor(0.5))


def test_reverse_kl_properties_full_and_topk() -> None:
    torch.manual_seed(7)
    s_logits = torch.randn(2, 5, 128, requires_grad=True)
    t_logits = torch.randn(2, 5, 128)

    kl_identical = compute_reverse_kl(s_logits, s_logits.detach(), top_k=None)
    assert torch.allclose(kl_identical, torch.zeros_like(kl_identical), atol=1e-6)

    kl_full = compute_reverse_kl(s_logits, t_logits, top_k=None)
    kl_topk = compute_reverse_kl(s_logits, t_logits, top_k=64)
    assert (kl_full >= 0.0).all()
    assert (kl_topk >= 0.0).all()

    loss = kl_topk.mean()
    loss.backward()
    assert s_logits.grad is not None
    assert torch.isfinite(s_logits.grad).all()
    assert s_logits.grad.abs().sum().item() > 0.0


def test_sdar_loss_masks_non_assistant_tokens_and_tracks_gate_stats() -> None:
    torch.manual_seed(11)
    B, T, V = 2, 6, 32
    s_logits = torch.randn(B, T, V, requires_grad=True)
    t_logits = torch.randn(B, T, V, requires_grad=True)

    # Set up controlled positive and negative Δ on active assistant positions
    with torch.no_grad():
        # Batch 0, pos 2: teacher strongly boosts target token 3 (Δ > 0)
        t_logits[0, 2, 3] = 5.0
        s_logits[0, 2, 3] = -2.0
        # Batch 0, pos 3: teacher rejects target token 4 (Δ < 0)
        t_logits[0, 3, 4] = -5.0
        s_logits[0, 3, 4] = 3.0

    targets = torch.tensor(
        [
            [1, 2, 3, 4, 5, -100],
            [6, 7, 8, 9, -100, -100],
        ]
    )
    # Only positions 2, 3 in batch 0 and position 3 in batch 1 are assistant tokens
    assistant_mask = torch.tensor(
        [
            [0, 0, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 0],
        ]
    )

    out = compute_sdar_auxiliary_loss(
        s_logits,
        t_logits,
        targets,
        assistant_mask,
        beta=5.0,
        lambda_sdar=0.01,
        top_k=16,
    )
    assert out.active_tokens.item() == 3.0
    assert out.loss.item() > 0.0
    assert out.gate_mean_pos.item() > 0.5
    assert out.gate_mean_neg.item() < 0.5

    out.loss.backward()
    assert t_logits.grad is None
    assert s_logits.grad is not None

    # Masked tokens (e.g., system/user/tool positions) must receive zero gradient
    assert torch.all(s_logits.grad[0, 0] == 0.0)
    assert torch.all(s_logits.grad[0, 1] == 0.0)
    assert torch.all(s_logits.grad[0, 4] == 0.0)
    assert torch.all(s_logits.grad[0, 5] == 0.0)
    assert torch.all(s_logits.grad[1, :3] == 0.0)
    assert torch.all(s_logits.grad[1, 4:] == 0.0)

    # Active assistant positions must receive non-zero gradient
    assert s_logits.grad[0, 2].abs().sum().item() > 0.0
    assert s_logits.grad[0, 3].abs().sum().item() > 0.0
    assert s_logits.grad[1, 3].abs().sum().item() > 0.0


def test_sdar_loss_handles_empty_mask_and_failed_only() -> None:
    s_logits = torch.randn(2, 4, 16, requires_grad=True)
    t_logits = torch.randn(2, 4, 16)
    targets = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])

    # Empty mask must yield finite zero loss and zero grad without NaNs
    zero_mask = torch.zeros(2, 4, dtype=torch.long)
    out_empty = compute_sdar_auxiliary_loss(s_logits, t_logits, targets, zero_mask)
    assert out_empty.loss.item() == 0.0
    assert out_empty.active_tokens.item() == 0.0
    out_empty.loss.backward()
    assert s_logits.grad is not None
    assert torch.all(s_logits.grad == 0.0)

    # failed_only=True excludes episodes with reward > 0
    s_logits.grad.zero_()
    asst_mask = torch.ones(2, 4, dtype=torch.long)
    rewards = torch.tensor([1.0, 0.0])
    out_failed = compute_sdar_auxiliary_loss(
        s_logits,
        t_logits,
        targets,
        asst_mask,
        rewards=rewards,
        failed_only=True,
        top_k=None,
    )
    assert out_failed.active_tokens.item() == 4.0
    out_failed.loss.backward()
    assert torch.all(s_logits.grad[0] == 0.0)
    assert s_logits.grad[1].abs().sum().item() > 0.0
