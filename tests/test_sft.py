"""CPU unit tests for Phase 2 SFT dataset normalization, config, and loss masking sanity."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.harness.protocol import EOS_TOKEN, SPECIAL_TOKENS, SYSTEM_PROMPT
from src.settings import PRESETS, SFTPreset
from src.training.sft import (
    apply_chat_tokens_to_model,
    build_embedding_param_groups,
    build_sft_config,
    build_weighted_boundary_loss_fn,
    compute_weighted_causal_lm_loss,
    compute_weighted_fused_loss,
    initialize_special_token_embeddings,
    load_sft_rows,
    normalize_sft_messages,
    verify_assistant_masking_sanity,
)


class _MaskingFakeTokenizer:
    """Fake tokenizer with toggleable EOS masking to test fail-fast masking checks."""

    def __init__(self, *, mask_eos: bool = False) -> None:
        self.mask_eos = mask_eos
        self._vocab: dict[str, int] = {"<|endoftext|>": 0, EOS_TOKEN: 1}

    def _id_for(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab)
        return self._vocab[tok]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._id_for(tok)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
        return_assistant_tokens_mask: bool = False,
    ) -> dict[str, list[int]]:
        del tokenize, add_generation_prompt, return_dict
        input_ids: list[int] = []
        masks: list[int] = []
        for msg in messages:
            hdr = [self._id_for(f"<{msg['role']}>")]
            body = [self._id_for(w) for w in msg["content"].split()]
            eos = [self._id_for(EOS_TOKEN)]
            input_ids.extend(hdr + body + eos)
            if msg["role"] == "assistant":
                eos_flag = 0 if self.mask_eos else 1
                masks.extend([0] * len(hdr) + [1] * len(body) + [eos_flag])
            else:
                masks.extend([0] * (len(hdr) + len(body) + len(eos)))

        out = {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}
        if return_assistant_tokens_mask:
            out["assistant_masks"] = masks
        return out


@dataclass
class _DummySFTConfig:
    output_dir: str
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    lr_scheduler_type: str
    warmup_ratio: float
    num_train_epochs: float
    max_steps: int
    bf16: bool
    fp16: bool
    optim: str
    packing: bool
    assistant_only_loss: bool
    use_liger_kernel: bool
    max_length: int
    logging_steps: int = 1
    eval_strategy: str = "no"
    eval_steps: int | None = None
    per_device_eval_batch_size: int = 1


def test_normalize_and_load_sft_rows(tmp_path: Path) -> None:
    good = {
        "slice": "slice_a_sandbox",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Create a.txt"},
            {
                "role": "assistant",
                "content": '<think>\nDo it\n</think>\n<tool_call>{"name": "bash", "arguments": {"cmd": "touch a.txt"}}</tool_call>',
            },
            {"role": "tool", "content": "exit_code=0\nstdout:\n\nstderr:\n"},
            {"role": "assistant", "content": "<think>\nDone\n</think>\nCreated a.txt"},
        ],
    }
    p = tmp_path / "train.jsonl"
    p.write_text(json.dumps(good) + "\n", encoding="utf-8")

    rows = load_sft_rows(p)
    assert len(rows) == 1
    assert rows[0]["slice"] == "slice_a_sandbox"
    assert len(rows[0]["messages"]) == 5

    with pytest.raises(ValueError, match="Unsupported chat role"):
        normalize_sft_messages({"messages": [{"role": "developer", "content": "x"}]})

    with pytest.raises(ValueError, match="zero assistant"):
        normalize_sft_messages({"messages": [{"role": "user", "content": "hello"}]})


def test_verify_assistant_masking_sanity_catches_masked_eos() -> None:
    rows = [
        {
            "messages": [
                {"role": "user", "content": "ping"},
                {"role": "assistant", "content": "<think>\ncheck\n</think>\npong"},
            ]
        }
    ]
    diag = verify_assistant_masking_sanity(_MaskingFakeTokenizer(mask_eos=False), rows)
    assert diag["sample_active_eos"] == 1
    assert diag["sample_active_tokens"] > 0

    with pytest.raises(RuntimeError, match="sanity check failed"):
        verify_assistant_masking_sanity(_MaskingFakeTokenizer(mask_eos=True), rows)


def test_build_sft_config_and_token_alignment(tmp_path: Path) -> None:
    preset = PRESETS["sft_full"]
    assert isinstance(preset, SFTPreset)
    assert preset.max_length == 16384

    cfg = build_sft_config(
        preset,
        tmp_path,
        has_liger=False,
        has_bnb=False,
        use_bf16=True,
        use_mlflow=False,
        has_eval_dataset=True,
        sft_config_cls=_DummySFTConfig,
    )
    assert cfg.max_length == 16384
    assert cfg.optim == "adamw_torch"
    assert cfg.assistant_only_loss is True
    assert cfg.use_liger_kernel is False
    assert cfg.logging_steps == 1
    assert cfg.eval_strategy == "epoch"

    cfg_mid = build_sft_config(
        preset,
        tmp_path,
        has_liger=False,
        has_bnb=False,
        use_bf16=True,
        use_mlflow=False,
        has_eval_dataset=True,
        eval_steps=15,
        sft_config_cls=_DummySFTConfig,
    )
    assert cfg_mid.eval_strategy == "steps"
    assert cfg_mid.eval_steps == 15

    class _Obj:
        eos_token_id = None
        pad_token_id = None

    class _Model:
        config = _Obj()
        generation_config = _Obj()

    model = _Model()
    apply_chat_tokens_to_model(model, _MaskingFakeTokenizer())
    assert model.config.eos_token_id == 1
    assert model.config.pad_token_id == 0
    assert model.generation_config.eos_token_id == 1


def test_initialize_special_token_embeddings_separates_collapsed_cluster() -> None:
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _Tok:
        def __init__(self) -> None:
            self._map = {tok: 20 + i for i, tok in enumerate(SPECIAL_TOKENS)}

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return self._map.get(tok)

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 16)
            with torch.no_grad():
                # Active normal vocab rows ~norm 1.6
                torch.manual_seed(7)
                self.emb.weight[:20].copy_(F.normalize(torch.randn(20, 16), dim=-1) * 1.6)
                # Collapsed base special-token cluster ~norm 0.375
                collapsed = F.normalize(torch.ones(16), dim=-1) * 0.375
                self.emb.weight[20:26].copy_(collapsed.unsqueeze(0).expand(6, 16))
                self.emb.weight[26:].copy_(collapsed.unsqueeze(0).expand(6, 16))

        def get_input_embeddings(self) -> nn.Embedding:
            return self.emb

        def get_output_embeddings(self) -> None:
            return None

    model = _TinyLM()
    tok = _Tok()
    diag1 = initialize_special_token_embeddings(model, tok)
    assert diag1["initialized"] is True
    assert diag1["min_cos_before"] > 0.99
    assert diag1["min_cos_after"] < 0.5
    assert diag1["mean_norm_after"] > 1.0

    # Idempotent once separated
    diag2 = initialize_special_token_embeddings(model, tok)
    assert diag2["initialized"] is False
    assert diag2["reason"] == "already_separated"


def test_compute_weighted_causal_lm_loss_upweights_boundary_tokens() -> None:
    import torch

    torch.manual_seed(0)
    logits = torch.randn(1, 5, 12, requires_grad=True)
    # Shifted targets correspond to indices [1, 2, 3, 4]:
    # pos1=-100 (masked), pos2=3 (normal), pos3=9 (special), pos4=4 (normal)
    labels = torch.tensor([[-100, -100, 3, 9, 4]])

    loss_unweighted = compute_weighted_causal_lm_loss(
        logits, labels, special_token_ids=[9], special_weight=1.0, chunk_size=2
    )
    loss_weighted = compute_weighted_causal_lm_loss(
        logits, labels, special_token_ids=[9], special_weight=8.0, chunk_size=2
    )
    # Check exact single-token weighting math: (ce[3] + 8*ce[9] + ce[4]) / 3
    ce_each = torch.nn.functional.cross_entropy(logits[0, :-1], labels[0, 1:], ignore_index=-100, reduction="none")
    expected = (ce_each[1] + 8.0 * ce_each[2] + ce_each[3]) / 3.0
    assert torch.allclose(loss_weighted, expected, atol=1e-5)
    assert float(loss_weighted.detach()) > float(loss_unweighted.detach())

    # Wrapper accepts ModelOutput mapping and num_items_in_batch
    fn = build_weighted_boundary_loss_fn([9], special_weight=8.0, chunk_size=2)
    loss_ga = fn({"logits": logits}, labels, num_items_in_batch=6)
    assert torch.allclose(loss_ga, (ce_each[1] + 8.0 * ce_each[2] + ce_each[3]) / 6.0, atol=1e-5)

    # Fused log_probs path matches full-logits weighted CE identically
    log_probs_full = torch.log_softmax(logits[:, :-1, :], dim=-1)
    shift_targets = labels[:, 1:]
    valid_mask = shift_targets != -100
    selected_lp = torch.zeros_like(shift_targets, dtype=logits.dtype)
    selected_lp[valid_mask] = log_probs_full[0, torch.arange(4)[valid_mask[0]], shift_targets[valid_mask]]
    loss_fused = compute_weighted_fused_loss(
        selected_lp,
        shift_targets,
        label_mask=valid_mask,
        special_token_ids=[9],
        special_weight=8.0,
        num_items_in_batch=6,
    )
    assert torch.allclose(loss_fused, loss_ga, atol=1e-5)
    loss_ga.backward()
    assert logits.grad is not None


def test_build_embedding_param_groups_assigns_distinct_lr_without_decay() -> None:
    from torch import nn

    class _DummyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, 8)
            self.proj = nn.Linear(8, 8)
            self.norm_w = nn.Parameter(self.proj.weight.data.clone())
            self.lm_head = nn.Linear(8, 16, bias=False)
            self.lm_head.weight = self.embed_tokens.weight  # tied like Qwen3-1.7B-Base

        def get_input_embeddings(self) -> nn.Embedding:
            return self.embed_tokens

        def get_output_embeddings(self) -> nn.Linear:
            return self.lm_head

    net = _DummyNet()
    groups = build_embedding_param_groups(
        net,
        decay_parameters={"proj.weight", "embed_tokens.weight"},
        weight_decay=0.01,
        base_lr=4e-5,
        embedding_lr=1.5e-4,
    )
    lrs_by_param = {id(p): (g["lr"], g["weight_decay"]) for g in groups for p in g["params"]}
    assert lrs_by_param[id(net.embed_tokens.weight)] == (1.5e-4, 0.0)
    assert lrs_by_param[id(net.proj.weight)] == (4e-5, 0.01)
    assert lrs_by_param[id(net.proj.bias)] == (4e-5, 0.0)
    # Tied lm_head + embed_tokens appears exactly once across all groups
    all_params = [id(p) for g in groups for p in g["params"]]
    assert len(all_params) == len(set(all_params))
