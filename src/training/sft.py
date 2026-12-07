"""Phase 2 Cold-Start SFT trainer with assistant-only loss masking and Epoch 1/2 snapshots."""

from __future__ import annotations

import importlib.util
import inspect
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.harness.protocol import (
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    SYSTEM_PROMPT,
    configure_tokenizer,
    tokenize_with_assistant_labels,
)
from src.settings import (
    CHECKPOINTS_DIR,
    MANIFESTS_DIR,
    PRESETS,
    SFT_DATA_DIR,
    SFTPreset,
    load_env,
)
from src.training.artifacts import (
    configure_mlflow,
    end_mlflow_run,
    log_mlflow_metrics,
    sync_checkpoint_to_cloud,
    sync_file_to_azure,
)


def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def normalize_sft_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Validate and coerce one JSONL record into a clean `[{'role', 'content'}, ...]` conversation."""
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ValueError("SFT record missing non-empty `messages` list.")

    cleaned: list[dict[str, str]] = []
    for msg in raw_msgs:
        if not isinstance(msg, Mapping):
            raise TypeError(f"Expected message mapping, got {type(msg).__name__}")
        role = str(msg.get("role") or "").strip()
        content = str(msg.get("content") or "")
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError(f"Unsupported chat role in SFT dataset: {role!r}")
        if not content.strip():
            raise ValueError(f"Empty content for role {role!r} in SFT dataset.")
        cleaned.append({"role": role, "content": content})

    if not any(m["role"] == "assistant" for m in cleaned):
        raise ValueError("SFT conversation contains zero assistant messages.")
    return cleaned


def load_sft_rows(dataset_path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load validated SFT records from a JSONL file such as `agent_sft_train.jsonl`."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"SFT dataset not found at '{dataset_path}'. "
            "Run `bash scripts/prepare_data.sh --stage sft_v2` or `--stage drive_pull` first."
        )

    rows: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            try:
                messages = normalize_sft_messages(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid SFT row at line {line_no} of '{dataset_path}': {exc}") from exc
            rows.append(
                {
                    "messages": messages,
                    "slice": str(raw.get("slice") or "unknown"),
                }
            )
            if limit is not None and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"SFT dataset '{dataset_path}' contains 0 rows.")
    return rows


def build_hf_sft_dataset(rows: Sequence[Mapping[str, Any]]) -> Any:
    """Convert validated rows into a HuggingFace `Dataset` containing only `messages`."""
    from datasets import Dataset

    payload = [{"messages": list(row["messages"])} for row in rows]
    return Dataset.from_list(payload)


def verify_assistant_masking_sanity(tokenizer: Any, rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Fail fast before GPU training if `{% generation %}` masking drops assistant or EOS tokens."""
    sample = next(
        (r for r in rows if any(m["role"] == "tool" for m in r["messages"])),
        rows[0],
    )
    encoded = tokenize_with_assistant_labels(tokenizer, sample["messages"])
    labels = encoded["labels"]
    active_count = sum(1 for tok in labels if tok != -100)
    masked_count = sum(1 for tok in labels if tok == -100)
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    active_eos = sum(1 for tok in labels if tok == eos_id)
    expected_asst_turns = sum(1 for m in sample["messages"] if m["role"] == "assistant")

    if active_count == 0 or masked_count == 0 or active_eos != expected_asst_turns:
        raise RuntimeError(
            "Assistant-only loss masking sanity check failed: "
            f"active={active_count}, masked={masked_count}, active_eos={active_eos}, expected_turns={expected_asst_turns}"
        )
    return {
        "sample_total_tokens": len(labels),
        "sample_active_tokens": active_count,
        "sample_masked_tokens": masked_count,
        "sample_active_eos": active_eos,
    }


def apply_chat_tokens_to_model(model: Any, tokenizer: Any) -> None:
    """Align `model.config` and `generation_config` EOS/PAD token IDs with `<|im_end|>` and `<|endoftext|>`."""
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    pad_id = tokenizer.convert_tokens_to_ids(PAD_TOKEN)
    if getattr(model, "config", None) is not None:
        model.config.eos_token_id = eos_id
        model.config.pad_token_id = pad_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.eos_token_id = eos_id
        model.generation_config.pad_token_id = pad_id


def _resolve_special_token_ids(tokenizer: Any, tokens: Sequence[str] = SPECIAL_TOKENS, vocab_size: int | None = None) -> list[int]:
    seen: set[int] = set()
    resolved: list[int] = []
    for tok in tokens:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if not isinstance(tid, int) or tid < 0:
            continue
        if vocab_size is not None and tid >= vocab_size:
            continue
        if tid not in seen:
            seen.add(tid)
            resolved.append(tid)
    return resolved


def initialize_special_token_embeddings(
    model: Any,
    tokenizer: Any,
    *,
    tokens: Sequence[str] = SPECIAL_TOKENS,
    seed: int = 42,
) -> dict[str, Any]:
    """Break collapsed base-model special-token embeddings into distinct, normal-scale vectors.

    Qwen3-1.7B-Base initializes reserved boundary tokens (`<think>`, `</think>`, `<tool_call>`,
    `</tool_call>`, `<|im_start|>`, `<|im_end|>`) alongside 1,000+ unused tokens to the same
    ~0.375-norm vector (`cos=1.0`). When detected, this replaces those rows with the active vocab
    mean plus mutually orthogonal perturbations scaled to ~0.85x median vocab norm.
    """
    import torch
    import torch.nn.functional as F

    get_in = getattr(model, "get_input_embeddings", None)
    in_emb = get_in() if callable(get_in) else None
    if in_emb is None or not hasattr(in_emb, "weight"):
        return {"initialized": False, "reason": "no_input_embeddings"}

    weight = in_emb.weight.data
    vocab_size, hidden_dim = weight.shape
    special_ids = _resolve_special_token_ids(tokenizer, tokens, vocab_size=vocab_size)
    if len(special_ids) < 2:
        return {"initialized": False, "reason": "insufficient_special_tokens", "token_ids": special_ids}

    with torch.no_grad():
        sp_rows = weight[special_ids].detach().float().cpu()
        sp_normed = F.normalize(sp_rows, dim=-1)
        cos_mat = sp_normed @ sp_normed.T
        min_cos_before = float(cos_mat.min())
        mean_norm_before = float(sp_rows.norm(dim=-1).mean())

        all_norms = weight.detach().float().cpu().norm(dim=-1)
        median_norm = float(all_norms.median())
        if min_cos_before < 0.98 and mean_norm_before >= 0.5 * median_norm:
            return {
                "initialized": False,
                "reason": "already_separated",
                "token_ids": special_ids,
                "min_cos_before": round(min_cos_before, 4),
                "mean_norm_before": round(mean_norm_before, 4),
            }

        special_set = set(special_ids)
        non_special_idx = [i for i in range(vocab_size) if i not in special_set]
        if not non_special_idx:
            non_special_idx = list(range(vocab_size))
        cand = weight[non_special_idx].detach().float().cpu()
        cand_norms = cand.norm(dim=-1)
        active_mask = cand_norms >= (0.5 * median_norm)
        active = cand[active_mask] if bool(active_mask.any()) else cand

        mu = active.mean(dim=0)
        target_norm = float(active.norm(dim=-1).median())

        gen = torch.Generator(device="cpu").manual_seed(seed)
        raw = torch.randn((len(special_ids), hidden_dim), generator=gen, dtype=torch.float32)
        mu_norm = float(mu.norm())
        if mu_norm > 1e-8:
            mu_unit = mu / mu_norm
            raw = raw - (raw @ mu_unit.unsqueeze(-1)) * mu_unit.unsqueeze(0)

        if hidden_dim >= len(special_ids):
            q = torch.linalg.qr(raw.T, mode="reduced").Q.T
        else:
            q = F.normalize(raw, dim=-1)

        desired_norm = max(mu_norm * 1.1, 0.85 * target_norm, 1e-3)
        alpha = math.sqrt(max(1e-6, desired_norm**2 - mu_norm**2))
        new_vecs = mu.unsqueeze(0) + alpha * q

        idx_tensor = torch.tensor(special_ids, device=weight.device, dtype=torch.long)
        weight[idx_tensor] = new_vecs.to(device=weight.device, dtype=weight.dtype)

        get_out = getattr(model, "get_output_embeddings", None)
        out_emb = get_out() if callable(get_out) else None
        if (
            out_emb is not None
            and hasattr(out_emb, "weight")
            and out_emb.weight.data.data_ptr() != weight.data_ptr()
            and out_emb.weight.shape == weight.shape
        ):
            out_w = out_emb.weight.data
            out_idx = torch.tensor(special_ids, device=out_w.device, dtype=torch.long)
            out_w[out_idx] = new_vecs.to(device=out_w.device, dtype=out_w.dtype)

        sp_after = weight[idx_tensor].detach().float().cpu()
        sp_after_normed = F.normalize(sp_after, dim=-1)
        min_cos_after = float((sp_after_normed @ sp_after_normed.T).min())
        mean_norm_after = float(sp_after.norm(dim=-1).mean())

    return {
        "initialized": True,
        "token_ids": special_ids,
        "min_cos_before": round(min_cos_before, 4),
        "mean_norm_before": round(mean_norm_before, 4),
        "min_cos_after": round(min_cos_after, 4),
        "mean_norm_after": round(mean_norm_after, 4),
        "vocab_median_norm": round(target_norm, 4),
    }


def compute_weighted_causal_lm_loss(
    logits: Any,
    labels: Any,
    *,
    special_token_ids: Sequence[int] = (),
    special_weight: float = 1.0,
    chunk_size: int = 1024,
    num_items_in_batch: Any = None,
) -> Any:
    """Memory-safe chunked cross-entropy upweighting target special boundary tokens."""
    import torch
    import torch.nn.functional as F

    if logits.shape[1] < 2:
        return logits.sum() * 0.0

    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    shift_labels = labels[:, 1:].reshape(-1)
    total_tokens = int(shift_labels.shape[0])

    unique_sp = sorted({int(i) for i in special_token_ids if int(i) >= 0})
    sp_tensor = (
        torch.tensor(unique_sp, device=shift_labels.device, dtype=shift_labels.dtype)
        if unique_sp and special_weight != 1.0
        else None
    )

    loss_sum: torch.Tensor | None = None
    valid_count = 0
    step = max(1, int(chunk_size))
    for start in range(0, total_tokens, step):
        end = min(start + step, total_tokens)
        sub_lbl = shift_labels[start:end]
        valid_mask = sub_lbl != -100
        if not bool(valid_mask.any()):
            continue
        valid_logits = shift_logits[start:end][valid_mask].float()
        valid_targets = sub_lbl[valid_mask]
        ce = F.cross_entropy(valid_logits, valid_targets, reduction="none")
        if sp_tensor is not None:
            is_special = torch.isin(valid_targets, sp_tensor)
            weights = torch.where(is_special, float(special_weight), 1.0)
            ce = ce * weights
        chunk_sum = ce.sum()
        loss_sum = chunk_sum if loss_sum is None else (loss_sum + chunk_sum)
        valid_count += int(valid_targets.numel())

    if loss_sum is None:
        return logits.sum() * 0.0

    if num_items_in_batch is not None:
        denom_val = (
            float(num_items_in_batch.item())
            if isinstance(num_items_in_batch, torch.Tensor)
            else float(num_items_in_batch)
        )
        denom = max(1.0, denom_val)
    else:
        denom = float(max(1, valid_count))
    return loss_sum / denom


def compute_weighted_fused_loss(
    log_probs: Any,
    target_labels: Any,
    *,
    label_mask: Any | None = None,
    special_token_ids: Sequence[int] = (),
    special_weight: float = 1.0,
    num_items_in_batch: Any = None,
) -> Any:
    """Apply boundary-token weights directly on TRL fused-LM-head `-log_probs` in 1 pass."""
    import torch

    per_token_loss = -log_probs
    unique_sp = sorted({int(i) for i in special_token_ids if int(i) >= 0})
    if unique_sp and special_weight != 1.0:
        sp_tensor = torch.tensor(unique_sp, device=target_labels.device, dtype=target_labels.dtype)
        is_special = torch.isin(target_labels, sp_tensor)
        weights = torch.where(is_special, float(special_weight), 1.0)
        per_token_loss = per_token_loss * weights

    if num_items_in_batch is not None:
        denom = torch.as_tensor(num_items_in_batch, device=log_probs.device, dtype=torch.float32).clamp(min=1.0)
    elif label_mask is not None:
        denom = label_mask.sum().to(device=log_probs.device, dtype=torch.float32).clamp(min=1.0)
    else:
        denom = (target_labels != -100).sum().to(device=log_probs.device, dtype=torch.float32).clamp(min=1.0)
    return per_token_loss.sum() / denom


def build_weighted_boundary_loss_fn(
    special_token_ids: Sequence[int],
    *,
    special_weight: float = 8.0,
    chunk_size: int = 1024,
) -> Callable[..., Any]:
    """Create a `Trainer.compute_loss_func` callback upweighting boundary control tokens."""

    def _compute_loss(outputs: Any, labels: Any, num_items_in_batch: Any = None) -> Any:
        if labels is None:
            raise ValueError("Weighted boundary loss requires non-None `labels`.")
        logits = outputs["logits"] if isinstance(outputs, Mapping) else getattr(outputs, "logits", outputs[0])
        return compute_weighted_causal_lm_loss(
            logits,
            labels,
            special_token_ids=special_token_ids,
            special_weight=special_weight,
            chunk_size=chunk_size,
            num_items_in_batch=num_items_in_batch,
        )

    return _compute_loss


def build_embedding_param_groups(
    model: Any,
    *,
    decay_parameters: Sequence[str] | set[str],
    weight_decay: float,
    base_lr: float,
    embedding_lr: float,
) -> list[dict[str, Any]]:
    """Split trainable weights into backbone vs embedding/head groups with separate LRs."""
    decay_set = set(decay_parameters)
    embed_param_ids: set[int] = set()
    for getter_name in ("get_input_embeddings", "get_output_embeddings"):
        getter = getattr(model, getter_name, None)
        mod = getter() if callable(getter) else None
        if mod is not None and getattr(mod, "weight", None) is not None:
            embed_param_ids.add(id(mod.weight))

    buckets: dict[tuple[bool, bool], list[Any]] = {
        (False, True): [],
        (False, False): [],
        (True, True): [],
        (True, False): [],
    }
    seen_ptrs: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ptrs:
            continue
        seen_ptrs.add(pid)
        is_embed = pid in embed_param_ids or "embed_tokens" in name or "lm_head" in name
        is_decay = (name in decay_set) and not is_embed
        buckets[(is_embed, is_decay)].append(param)

    groups: list[dict[str, Any]] = []
    for (is_embed, is_decay), params in buckets.items():
        if not params:
            continue
        groups.append(
            {
                "params": params,
                "weight_decay": weight_decay if is_decay else 0.0,
                "lr": embedding_lr if is_embed else base_lr,
            }
        )
    return groups


def build_sft_config(
    preset: SFTPreset,
    output_dir: Path,
    *,
    has_liger: bool,
    has_bnb: bool,
    use_bf16: bool,
    use_mlflow: bool,
    has_eval_dataset: bool = False,
    eval_steps: int | None = None,
    sft_config_cls: Any | None = None,
) -> Any:
    """Build a version-compatible `trl.SFTConfig` matching `SFTPreset` hyperparameters."""
    if sft_config_cls is None:
        from trl import SFTConfig

        sft_config_cls = SFTConfig

    sig_params = set(inspect.signature(sft_config_cls.__init__).parameters.keys())
    selected_optim = preset.optim if (preset.optim != "adamw_8bit" or has_bnb) else "adamw_torch"
    use_liger = bool(preset.use_liger_kernel and has_liger and use_bf16)

    candidates: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": preset.per_device_batch_size,
        "gradient_accumulation_steps": preset.gradient_accumulation_steps,
        "learning_rate": preset.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": preset.warmup_ratio,
        "num_train_epochs": preset.num_train_epochs,
        "max_steps": preset.max_steps,
        "bf16": use_bf16,
        "fp16": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": selected_optim,
        "packing": preset.packing,
        "assistant_only_loss": preset.assistant_only_loss,
        "use_liger_kernel": use_liger,
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "logging_steps": 1,
        "seed": 42,
        "report_to": ["mlflow"] if use_mlflow else "none",
        "run_name": preset.name,
        "remove_unused_columns": True,
        "dataloader_num_workers": 2,
    }
    if has_eval_dataset:
        candidates["per_device_eval_batch_size"] = preset.per_device_batch_size
        strategy_value = "steps" if (eval_steps is not None and eval_steps > 0) else "epoch"
        if "eval_strategy" in sig_params:
            candidates["eval_strategy"] = strategy_value
        elif "evaluation_strategy" in sig_params:
            candidates["evaluation_strategy"] = strategy_value
        if eval_steps is not None and eval_steps > 0:
            candidates["eval_steps"] = eval_steps
    if "max_length" in sig_params:
        candidates["max_length"] = preset.max_length
    elif "max_seq_length" in sig_params:
        candidates["max_seq_length"] = preset.max_length

    filtered = {k: v for k, v in candidates.items() if k in sig_params}
    return sft_config_cls(**filtered)


def save_model_snapshot(model: Any, tokenizer: Any, target_dir: Path) -> Path:
    """Save standalone HuggingFace model + configured tokenizer weights into `target_dir`."""
    target_dir.mkdir(parents=True, exist_ok=True)
    apply_chat_tokens_to_model(model, tokenizer)
    model.save_pretrained(str(target_dir))
    tokenizer.save_pretrained(str(target_dir))
    return target_dir


def _make_epoch_callback(output_dir: Path, tokenizer: Any) -> Any:
    from transformers import TrainerCallback

    class EpochSnapshotCallback(TrainerCallback):
        def __init__(self) -> None:
            self.saved_epochs: dict[int, str] = {}

        def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if not state.is_world_process_zero:
                return
            epoch_idx = max(1, round(float(state.epoch or 1)))
            model = kwargs.get("model")
            if model is None:
                return
            snap_dir = output_dir / f"epoch-{epoch_idx}"
            save_model_snapshot(model, tokenizer, snap_dir)
            self.saved_epochs[epoch_idx] = str(snap_dir)
            print(f"[SFT] Saved epoch {epoch_idx} snapshot -> {snap_dir}", flush=True)

    return EpochSnapshotCallback()


def probe_model_special_tokens(
    model: Any,
    tokenizer: Any,
    eval_row: Mapping[str, Any],
    *,
    task_prompts: Sequence[str] = (),
    max_seq_tokens: int = 2048,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    """Measure special-token cross-entropy/accuracy and check greedy `<think>` generation."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    was_training = bool(model.training)
    orig_use_cache = getattr(getattr(model, "config", None), "use_cache", None)
    enc = tokenize_with_assistant_labels(tokenizer, eval_row["messages"])
    n_tok = min(len(enc["input_ids"]), max_seq_tokens)
    inp = torch.tensor([enc["input_ids"][:n_tok]], device=device, dtype=torch.long)
    lbl = torch.tensor([enc["labels"][:n_tok]], device=device, dtype=torch.long)

    target_special = tuple(t for t in SPECIAL_TOKENS if t != "<|im_start|>")
    sp_ids = _resolve_special_token_ids(tokenizer, target_special)

    model.eval()
    try:
        with torch.inference_mode():
            logits = model(input_ids=inp).logits[0]
            shift_logits = logits[:-1].float()
            shift_labels = lbl[0, 1:]
            valid_mask = shift_labels != -100
            sp_tensor = torch.tensor(sp_ids, device=device, dtype=shift_labels.dtype) if sp_ids else None
            sp_mask = valid_mask & torch.isin(shift_labels, sp_tensor) if sp_tensor is not None else torch.zeros_like(valid_mask)
            norm_mask = valid_mask & (~sp_mask)

            ce = F.cross_entropy(shift_logits, shift_labels.clamp(min=0), reduction="none")
            preds = shift_logits.argmax(dim=-1)
            sp_count = int(sp_mask.sum().item())
            sp_loss = float(ce[sp_mask].mean().item()) if sp_count > 0 else 0.0
            sp_acc = float((preds[sp_mask] == shift_labels[sp_mask]).float().mean().item()) if sp_count > 0 else 0.0
            norm_count = int(norm_mask.sum().item())
            norm_loss = float(ce[norm_mask].mean().item()) if norm_count > 0 else 0.0
            norm_acc = float((preds[norm_mask] == shift_labels[norm_mask]).float().mean().item()) if norm_count > 0 else 0.0

            previews: list[str] = []
            starts_with_think: list[bool] = []
            eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
            pad_id = tokenizer.convert_tokens_to_ids(PAD_TOKEN)
            if task_prompts and getattr(model, "config", None) is not None:
                model.config.use_cache = True
            for user_prompt in task_prompts[:2]:
                rendered = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                gen_in = tokenizer(rendered, return_tensors="pt").to(device)
                gen_out = model.generate(
                    **gen_in,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_id,
                    pad_token_id=pad_id,
                )
                new_ids = gen_out[0, gen_in["input_ids"].shape[1] :]
                decoded = tokenizer.decode(new_ids, skip_special_tokens=False)
                previews.append(decoded[:220])
                starts_with_think.append(decoded.lstrip().startswith("<think>"))
    finally:
        if orig_use_cache is not None and getattr(model, "config", None) is not None:
            model.config.use_cache = orig_use_cache
        if was_training:
            model.train()

    return {
        "sp_count": sp_count,
        "sp_loss": round(sp_loss, 4),
        "sp_acc": round(sp_acc, 4),
        "norm_count": norm_count,
        "norm_loss": round(norm_loss, 4),
        "norm_acc": round(norm_acc, 4),
        "any_starts_with_think": any(starts_with_think),
        "previews": previews,
    }


def _load_sample_task_prompts(splits_path: Path, *, limit: int = 2) -> list[str]:
    if not splits_path.is_file():
        return []
    prompts: list[str] = []
    with splits_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt = str(rec.get("prompt") or "")
            if not prompt:
                from src.harness.tasks import reconstruct_task

                prompt = reconstruct_task(rec).prompt
            prompts.append(prompt)
            if len(prompts) >= limit:
                break
    return prompts


def _make_probe_callback(
    tokenizer: Any,
    eval_row: Mapping[str, Any],
    *,
    probe_step: int,
    task_prompts: Sequence[str],
    abort_on_fail: bool = True,
) -> Any:
    from transformers import TrainerCallback

    class EarlyProbeCallback(TrainerCallback):
        def __init__(self) -> None:
            self.results: list[dict[str, Any]] = []

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            del args
            if not state.is_world_process_zero or int(state.global_step) != int(probe_step):
                return
            model = kwargs.get("model")
            if model is None:
                return
            metrics = probe_model_special_tokens(model, tokenizer, eval_row, task_prompts=task_prompts)
            metrics["step"] = int(state.global_step)
            self.results.append(metrics)
            preview = repr(metrics["previews"][0]) if metrics["previews"] else "'none'"
            print(
                f"[SFT Probe @ step {state.global_step}] "
                f"sp_loss={metrics['sp_loss']} sp_acc={metrics['sp_acc']} "
                f"norm_loss={metrics['norm_loss']} starts_think={metrics['any_starts_with_think']} "
                f"preview={preview}",
                flush=True,
            )
            log_mlflow_metrics(
                metrics={
                    "probe_sp_loss": metrics["sp_loss"],
                    "probe_sp_acc": metrics["sp_acc"],
                    "probe_norm_loss": metrics["norm_loss"],
                    "probe_starts_think": 1.0 if metrics["any_starts_with_think"] else 0.0,
                },
                step=int(state.global_step),
            )
            if abort_on_fail and metrics["sp_acc"] <= 0.05 and not metrics["any_starts_with_think"]:
                control.should_training_stop = True
                raise RuntimeError(
                    f"Early probe failed at step {state.global_step}: "
                    f"sp_acc={metrics['sp_acc']}, sp_loss={metrics['sp_loss']}, preview={metrics['previews'][:1]}"
                )

    return EarlyProbeCallback()


def run_sft(
    *,
    preset_name: str = "sft_full",
    dataset_path: Path = SFT_DATA_DIR / "agent_sft_train.jsonl",
    eval_dataset_path: Path | None = SFT_DATA_DIR / "agent_sft_val.jsonl",
    output_dir: Path | None = None,
    manifest_path: Path | None = None,
    model_id: str | None = None,
    limit: int | None = None,
    max_steps_override: int | None = None,
    eval_steps: int | None = None,
    per_device_batch_size: int | None = None,
    gradient_accumulation_steps: int | None = None,
    probe_step: int | None = None,
    val_tasks_path: Path | None = None,
    push_cloud: bool = False,
) -> dict[str, Any]:
    """Run Phase 2 Cold-Start SFT and return a JSON summary manifest."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTTrainer

    load_env()
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Available: {sorted(PRESETS)}")
    raw_preset = PRESETS[preset_name]
    if not isinstance(raw_preset, SFTPreset):
        raise TypeError(f"Preset '{preset_name}' has mode={raw_preset.mode!r}; expected 'sft'.")

    preset = SFTPreset(
        name=raw_preset.name,
        model_id=model_id or raw_preset.model_id,
        max_length=raw_preset.max_length,
        per_device_batch_size=per_device_batch_size if per_device_batch_size is not None else raw_preset.per_device_batch_size,
        gradient_accumulation_steps=(
            gradient_accumulation_steps
            if gradient_accumulation_steps is not None
            else raw_preset.gradient_accumulation_steps
        ),
        learning_rate=raw_preset.learning_rate,
        embedding_learning_rate=raw_preset.embedding_learning_rate,
        special_token_loss_weight=raw_preset.special_token_loss_weight,
        init_special_tokens=raw_preset.init_special_tokens,
        warmup_ratio=raw_preset.warmup_ratio,
        num_train_epochs=raw_preset.num_train_epochs,
        max_steps=max_steps_override if max_steps_override is not None else raw_preset.max_steps,
        assistant_only_loss=raw_preset.assistant_only_loss,
        use_liger_kernel=raw_preset.use_liger_kernel,
        packing=raw_preset.packing,
        bf16=raw_preset.bf16,
        optim=raw_preset.optim,
    )

    resolved_out = output_dir or (CHECKPOINTS_DIR / preset.name)
    resolved_out.mkdir(parents=True, exist_ok=True)
    resolved_manifest = manifest_path or (MANIFESTS_DIR / f"{preset.name}.json")
    resolved_manifest.parent.mkdir(parents=True, exist_ok=True)

    rows = load_sft_rows(dataset_path, limit=limit)
    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(preset.model_id))
    masking_diag = verify_assistant_masking_sanity(tokenizer, rows)
    train_dataset = build_hf_sft_dataset(rows)
    eval_rows: list[dict[str, Any]] = []
    eval_dataset = None
    if eval_dataset_path is not None and eval_dataset_path.is_file():
        eval_limit = min(limit, 128) if limit is not None else None
        eval_rows = load_sft_rows(eval_dataset_path, limit=eval_limit)
        eval_dataset = build_hf_sft_dataset(eval_rows)

    cuda_available = torch.cuda.is_available()
    use_bf16 = bool(preset.bf16 and cuda_available and torch.cuda.is_bf16_supported())
    has_liger = _has_package("liger_kernel")
    has_bnb = _has_package("bitsandbytes") and cuda_available
    use_mlflow = configure_mlflow(
        run_name=f"phase2-{preset.name}",
        tags={"phase": "2_sft", "preset": preset.name, "model_id": preset.model_id},
    )

    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(preset.model_id, torch_dtype=load_dtype)
    apply_chat_tokens_to_model(model, tokenizer)
    special_init_diag: dict[str, Any] = {"initialized": False, "reason": "disabled"}
    if preset.init_special_tokens:
        special_init_diag = initialize_special_token_embeddings(model, tokenizer)
        print(f"[SFT] Special-token embedding init: {special_init_diag}", flush=True)
    if getattr(model, "config", None) is not None:
        model.config.use_cache = False

    sft_args = build_sft_config(
        preset,
        resolved_out,
        has_liger=has_liger,
        has_bnb=has_bnb,
        use_bf16=use_bf16,
        use_mlflow=use_mlflow,
        has_eval_dataset=eval_dataset is not None,
        eval_steps=eval_steps,
    )
    epoch_cb = _make_epoch_callback(resolved_out, tokenizer)
    callbacks: list[Any] = [epoch_cb]
    probe_cb = None
    if probe_step is not None and probe_step > 0:
        from src.settings import SPLITS_DIR

        probe_row = eval_rows[0] if eval_rows else rows[0]
        prompts_file = val_tasks_path or (SPLITS_DIR / "val_tasks.jsonl")
        task_prompts = _load_sample_task_prompts(prompts_file, limit=2)
        probe_cb = _make_probe_callback(
            tokenizer,
            probe_row,
            probe_step=probe_step,
            task_prompts=task_prompts,
            abort_on_fail=True,
        )
        callbacks.append(probe_cb)

    target_sp_ids = (
        _resolve_special_token_ids(tokenizer, [t for t in SPECIAL_TOKENS if t != "<|im_start|>"])
        if preset.special_token_loss_weight != 1.0
        else []
    )

    class _MiniAgentSFTTrainer(SFTTrainer):
        def __init__(
            self,
            *args: Any,
            embedding_lr: float | None = None,
            special_token_ids: Sequence[int] = (),
            special_weight: float = 1.0,
            **kwargs: Any,
        ) -> None:
            self._embedding_lr = embedding_lr
            self._special_token_ids = list(special_token_ids)
            self._special_weight = float(special_weight)
            super().__init__(*args, **kwargs)

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            pc = getattr(self.accelerator, "parallelism_config", None)
            if (
                self._special_weight == 1.0
                or not self._special_token_ids
                or (pc is not None and pc.sp_backend == "deepspeed" and pc.sp_enabled and self.model.training)
            ):
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            mode = "train" if self.model.training else "eval"
            fwd_inputs = {**inputs, "use_cache": False, "fused_lm_head": True}
            if getattr(self, "aux_loss_enabled", False):
                fwd_inputs["output_router_logits"] = True

            outputs = model(**fwd_inputs)
            target_labels = (
                inputs["shift_labels"]
                if inputs.get("shift_labels") is not None
                else inputs["labels"][:, 1:]
            )
            loss = compute_weighted_fused_loss(
                outputs.log_probs,
                target_labels,
                label_mask=outputs.label_mask,
                special_token_ids=self._special_token_ids,
                special_weight=self._special_weight,
                num_items_in_batch=num_items_in_batch,
            )
            if getattr(self.args, "average_tokens_across_devices", False) and num_items_in_batch is not None:
                loss = loss * (self.accelerator.num_processes // self.get_tp_size())
            if getattr(self, "aux_loss_enabled", False) and getattr(outputs, "aux_loss", None) is not None:
                steps = self.current_gradient_accumulation_steps if num_items_in_batch is not None else 1
                loss = loss + (self.router_aux_loss_coef * outputs.aux_loss) / steps

            # Mirror TRL SFTTrainer metric logging cleanly in the same single pass.
            num_valid = self.accelerator.gather_for_metrics(outputs.label_mask.sum()).sum()
            entropy_sum = self.accelerator.gather_for_metrics(outputs.entropy.detach().sum()).sum()
            num_correct = self.accelerator.gather_for_metrics(outputs.is_top1.sum()).sum()
            self._metrics[mode]["entropy"].append((entropy_sum / num_valid).item() if num_valid > 0 else 0.0)
            self._metrics[mode]["mean_token_accuracy"].append((num_correct / num_valid).item() if num_valid > 0 else 0.0)

            if mode == "train":
                if "attention_mask" in inputs:
                    num_tokens_in_batch = self.accelerator.gather_for_metrics(inputs["attention_mask"].sum()).sum().item()
                elif "position_ids" in inputs:
                    local_num_tokens = torch.tensor(inputs["position_ids"].numel(), device=inputs["position_ids"].device)
                    num_tokens_in_batch = self.accelerator.gather_for_metrics(local_num_tokens).sum().item()
                else:
                    num_tokens_in_batch = 0
                self._total_train_tokens += num_tokens_in_batch // max(1, getattr(self, "_tp_size", 1))
            self._metrics[mode]["num_tokens"] = [self._total_train_tokens]

            if return_outputs:
                logits_inputs = {k: v for k, v in inputs.items() if k != "labels"}
                logits_inputs["use_cache"] = False
                with torch.no_grad():
                    outputs = model(**logits_inputs)
            return (loss, outputs) if return_outputs else loss

        def create_optimizer(self, model: Any = None) -> Any:
            if self._embedding_lr is None or self.optimizer is not None:
                return super().create_optimizer()
            opt_model = self.model if model is None else model
            decay_params = self.get_decay_parameter_names(opt_model)
            groups = build_embedding_param_groups(
                opt_model,
                decay_parameters=decay_params,
                weight_decay=self.args.weight_decay,
                base_lr=self.args.learning_rate,
                embedding_lr=self._embedding_lr,
            )
            opt_cls, opt_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
            opt_kwargs.pop("params", None)
            self.optimizer = opt_cls(groups, **opt_kwargs)
            if "bitsandbytes" in str(opt_cls) and opt_kwargs.get("optim_bits") == 8:
                import bitsandbytes

                manager = bitsandbytes.optim.GlobalOptimManager.get_instance()
                for mod in opt_model.modules():
                    if isinstance(mod, torch.nn.Embedding):
                        manager.register_module_override(mod, "weight", {"optim_bits": 32})
            return self.optimizer

    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in trainer_sig.values())
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_dataset,
        "callbacks": callbacks,
        "embedding_lr": preset.embedding_learning_rate,
        "special_token_ids": target_sp_ids,
        "special_weight": preset.special_token_loss_weight,
    }
    if eval_dataset is not None and ("eval_dataset" in trainer_sig or accepts_kwargs):
        trainer_kwargs["eval_dataset"] = eval_dataset
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    try:
        trainer = _MiniAgentSFTTrainer(**trainer_kwargs)
        train_result = trainer.train()
        eval_metrics = dict(trainer.evaluate()) if eval_dataset is not None else {}
        final_dir = save_model_snapshot(trainer.model, tokenizer, resolved_out / "final")

        cloud_uploads: dict[str, Any] = {}
        if push_cloud:
            # Archive all intermediate epoch snapshots in Azure under phase-2-sft/epoch-{N},
            # and publish only the final checkpoint to the single versioned HF repo (MiniAgent).
            for epoch_idx, snap_str in sorted(epoch_cb.saved_epochs.items()):
                cloud_uploads[f"epoch-{epoch_idx}"] = sync_checkpoint_to_cloud(
                    Path(snap_str),
                    phase="phase-2-sft",
                    tag=f"epoch-{epoch_idx}",
                    push_hf=False,
                    push_azure=True,
                )
            cloud_uploads["final"] = sync_checkpoint_to_cloud(
                final_dir,
                phase="phase-2-sft",
                tag="final",
                hf_tag="v0.2-sft",
                update_hf_main=True,
                push_hf=True,
                push_azure=True,
            )

        combined_metrics = {
            **{k: float(v) for k, v in train_result.metrics.items() if isinstance(v, (int, float))},
            **{k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        }
        summary = {
            "version": 2,
            "preset": preset.name,
            "model_id": preset.model_id,
            "dataset_path": str(dataset_path),
            "eval_dataset_path": str(eval_dataset_path) if eval_dataset is not None else None,
            "num_examples": len(rows),
            "num_eval_examples": len(eval_rows),
            "use_bf16": use_bf16,
            "use_liger_kernel": bool(getattr(sft_args, "use_liger_kernel", False)),
            "optim": str(getattr(sft_args, "optim", preset.optim)),
            "assistant_only_loss": preset.assistant_only_loss,
            "packing": preset.packing,
            "embedding_learning_rate": preset.embedding_learning_rate,
            "special_token_loss_weight": preset.special_token_loss_weight,
            "special_token_init": special_init_diag,
            "masking_sanity": masking_diag,
            "probe_results": list(probe_cb.results) if probe_cb is not None else [],
            "train_metrics": dict(train_result.metrics),
            "eval_metrics": eval_metrics,
            "epoch_snapshots": dict(epoch_cb.saved_epochs),
            "final_checkpoint": str(final_dir),
            "cloud_uploads": cloud_uploads,
        }
        resolved_manifest.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
        if push_cloud:
            manifest_blob = sync_file_to_azure(resolved_manifest, phase="phase-2-sft")
            if manifest_blob:
                cloud_uploads["manifest_azure"] = manifest_blob
                summary["cloud_uploads"] = cloud_uploads
                resolved_manifest.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
        log_mlflow_metrics(
            params={
                "preset": preset.name,
                "model_id": preset.model_id,
                "num_examples": len(rows),
                "num_eval_examples": len(eval_rows),
                "lr": preset.learning_rate,
                "embed_lr": preset.embedding_learning_rate or preset.learning_rate,
                "special_loss_weight": preset.special_token_loss_weight,
                "max_length": preset.max_length,
            },
            metrics=combined_metrics,
            artifact_paths=[resolved_manifest],
        )
        return summary
    finally:
        end_mlflow_run()
