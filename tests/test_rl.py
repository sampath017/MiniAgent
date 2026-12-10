"""CPU unit tests for Phase 3B GRPO + SDAR trainer, chunked gradient flow, and paired audits."""

from __future__ import annotations

import json
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.data.splits import build_splits, load_split_tasks
from src.eval.evaluator import BatchGenerator
from src.harness.protocol import EOS_TOKEN
from src.harness.sandbox import SandboxRunner
from src.harness.tasks import TaskSpec, Tier, VerificationResult, compute_task_hash_v1
from src.settings import RLPreset
from src.training.rl import (
    build_rl_trajectory_tensors,
    compute_group_advantages,
    compute_paired_audit,
    compute_rollout_reward,
    run_rl,
    train_rl_batch,
)


class _RLFakeTokenizer:
    """Self-contained word-level tokenizer implementing Qwen3 {% generation %} masking + save_pretrained."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<|endoftext|>": 0, EOS_TOKEN: 1}
        self.eos_token = EOS_TOKEN
        self.pad_token = "<|endoftext|>"
        self.pad_token_id = 0
        self.chat_template = ""

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = len(self._vocab)
        return self._vocab[tok]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._id(tok)

    def save_pretrained(self, target_dir: str) -> None:
        out = Path(target_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
        return_assistant_tokens_mask: bool = False,
    ) -> Any:
        if not tokenize:
            prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}{EOS_TOKEN}\n" for m in messages)
            if add_generation_prompt:
                prompt += "<|im_start|>assistant\n"
            return prompt

        del return_dict, return_assistant_tokens_mask
        ids: list[int] = []
        masks: list[int] = []
        for msg in messages:
            hdr = [self._id(f"<|{msg['role']}|>")]
            body = [self._id(w) for w in msg["content"].split()]
            eos = [self._id(EOS_TOKEN)]
            ids.extend(hdr + body + eos)
            if msg["role"] == "assistant":
                masks.extend([0] * len(hdr) + [1] * (len(body) + len(eos)))
            else:
                masks.extend([0] * (len(hdr) + len(body) + len(eos)))
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "assistant_masks": masks}


class _DummyBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_dim)
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        self.lora_delta = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.lora_delta.weight)
        self.disable_lora = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> Any:
        del attention_mask, use_cache
        x = self.emb(input_ids)
        # Causal running-mean context so earlier user/hint tokens influence later assistant states.
        pos = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
        ctx = torch.cumsum(x, dim=1) / pos
        h = torch.tanh(self.proj(x + 0.5 * ctx))
        if not self.disable_lora:
            h = h + self.lora_delta(h)
        return type("_BackboneOut", (), {"last_hidden_state": h})()


class _DummyBaseCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_dim: int = 16) -> None:
        super().__init__()
        self.model = _DummyBackbone(vocab_size, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.config = type("_Cfg", (), {"eos_token_id": 1, "pad_token_id": 0, "use_cache": False})()


class _DummyPeftCausalLM(nn.Module):
    """Minimal PEFT-compatible CausalLM supporting chunked backbone+lm_head, disable_adapter, & merge."""

    def __init__(self, vocab_size: int = 128, hidden_dim: int = 16) -> None:
        super().__init__()
        self._base = _DummyBaseCausalLM(vocab_size=vocab_size, hidden_dim=hidden_dim)
        for p in self._base.model.emb.parameters():
            p.requires_grad = False
        for p in self._base.model.proj.parameters():
            p.requires_grad = False
        for p in self._base.lm_head.parameters():
            p.requires_grad = False
        self.config = self._base.config

    def get_base_model(self) -> _DummyBaseCausalLM:
        return self._base

    @contextmanager
    def disable_adapter(self) -> Any:
        prev = self._base.model.disable_lora
        self._base.model.disable_lora = True
        try:
            yield
        finally:
            self._base.model.disable_lora = prev

    def merge_and_unload(self) -> nn.Module:
        return self._base

    def save_pretrained(self, target_dir: str, safe_serialization: bool = True) -> None:
        del safe_serialization
        out = Path(target_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
        torch.save(self.state_dict(), out / "dummy_weights.pt")


def _dummy_save_pretrained(self: _DummyBaseCausalLM, target_dir: str, safe_serialization: bool = True) -> None:
    del safe_serialization
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")
    torch.save(self.state_dict(), out / "dummy_merged.pt")


_DummyBaseCausalLM.save_pretrained = _dummy_save_pretrained  # type: ignore[method-assign]


class _RLFakeActor(BatchGenerator):
    """Alternate valid solve and timeout/failure rollouts so GRPO sees mixed reward groups."""

    def __init__(self) -> None:
        self.call_counter = 0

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
        for idx, p in enumerate(prompts):
            self.call_counter += 1
            if "<|im_start|>tool\n" in p:
                out.append("<think>\nDone checking.\n</think>\nFinished.")
            elif idx % 2 == 0:
                tc = json.dumps({"name": "bash", "arguments": {"cmd": "echo pass > state.txt"}})
                out.append(f"<think>\nCreate state.\n</think>\n<tool_call>{tc}</tool_call>")
            else:
                tc = json.dumps({"name": "bash", "arguments": {"cmd": "echo fail > state.txt"}})
                out.append(f"<think>\nTry other path.\n</think>\n<tool_call>{tc}</tool_call>")
        return out


def test_compute_rollout_reward_and_group_advantages() -> None:
    assert compute_rollout_reward({"passed": True}) == 1.0
    assert compute_rollout_reward({"passed": False, "error": "max_turns_exceeded"}, timeout_penalty=-0.05) == -0.05
    assert compute_rollout_reward({"passed": False, "error": "syntax_error:unclosed_tool_call"}) == 0.0

    rollouts = [
        # Mixed group of 4
        {"passed": True, "turns_used": 2, "error": None},
        {"passed": False, "turns_used": 14, "error": "max_turns_exceeded"},
        {"passed": False, "turns_used": 3, "error": None},
        {"passed": False, "turns_used": 4, "error": None},
        # All-zero group of 4
        {"passed": False, "turns_used": 2, "error": None},
        {"passed": False, "turns_used": 2, "error": None},
        {"passed": False, "turns_used": 2, "error": None},
        {"passed": False, "turns_used": 2, "error": None},
    ]
    rewards, advs, stats = compute_group_advantages(rollouts, group_size=4, timeout_penalty=-0.05)
    assert rewards[0] == 1.0 and rewards[1] == -0.05
    assert abs(sum(advs[:4])) < 1e-6
    assert advs[0] > 1.5 and advs[1] < advs[2]
    assert all(a == 0.0 for a in advs[4:])
    assert stats["frac_mixed_groups"] == 0.5
    assert stats["frac_all_zero_groups"] == 0.5
    assert stats["timeout_rate"] == 0.125


def test_build_rl_trajectory_tensors_teacher_alignment() -> None:
    tok = _RLFakeTokenizer()
    task = TaskSpec(
        task_id="align_t",
        tier=Tier.T1_FILE_OPS,
        template_id="tmp",
        params={"k": 1},
        prompt="Create file out.txt with hello",
        reference_hint="echo hello > out.txt",
        task_hash_v1=compute_task_hash_v1(Tier.T1_FILE_OPS, "tmp", {"k": 1}),
        setup_fn=lambda _ws: None,
        verify_fn=lambda _ws: VerificationResult(passed=True),
    )
    rollout = {
        "task_hash_v1": task.task_hash_v1,
        "passed": False,
        "turns_used": 2,
        "error": None,
        "failure_diff": "missing out.txt",
        "messages": [
            {"role": "system", "content": "sys prompt"},
            {"role": "user", "content": task.prompt},
            {"role": "assistant", "content": "<think> check </think> call tool"},
            {"role": "tool", "content": "exit_code=0"},
            {"role": "assistant", "content": "<think> done </think> answer"},
        ],
    }
    prep = build_rl_trajectory_tensors(
        task,
        rollout,
        tok,
        reward=0.0,
        advantage=-0.5,
        max_length=512,
        build_teacher=True,
    )
    assert prep is not None
    assert prep.has_aligned_teacher is True
    assert prep.teacher_input_ids is not None
    assert prep.teacher_asst_mask is not None
    s_asst = prep.student_targets[prep.student_asst_mask]
    t_asst = prep.teacher_input_ids[1:][prep.teacher_asst_mask]
    assert torch.equal(s_asst, t_asst)


def test_train_rl_batch_chunked_equivalence_and_sdar_gates() -> None:
    tok = _RLFakeTokenizer()
    task = TaskSpec(
        task_id="train_t",
        tier=Tier.T4_BUGFIX,
        template_id="tmp",
        params={"k": 2},
        prompt="Fix bug in module alpha",
        reference_hint="return a + b instead of a - b",
        task_hash_v1=compute_task_hash_v1(Tier.T4_BUGFIX, "tmp", {"k": 2}),
        setup_fn=lambda _ws: None,
        verify_fn=lambda _ws: VerificationResult(passed=True),
    )
    # Pre-seed vocabulary cleanly so model vocab_size=128 covers all IDs
    msgs_pass = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": task.prompt},
        {"role": "assistant", "content": "<think> solve bug </think> fixed"},
    ]
    msgs_fail = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": task.prompt},
        {"role": "assistant", "content": "<think> wrong guess </think> failed"},
    ]
    t_pass = build_rl_trajectory_tensors(
        task,
        {"messages": msgs_pass, "passed": True, "turns_used": 1, "failure_diff": ""},
        tok,
        reward=1.0,
        advantage=1.0,
        max_length=256,
        build_teacher=True,
    )
    t_fail = build_rl_trajectory_tensors(
        task,
        {"messages": msgs_fail, "passed": False, "turns_used": 1, "failure_diff": "expected 5 got 1"},
        tok,
        reward=0.0,
        advantage=-1.0,
        max_length=256,
        build_teacher=True,
    )
    assert t_pass is not None and t_fail is not None

    torch.manual_seed(7)
    m_small = _DummyPeftCausalLM(vocab_size=128, hidden_dim=16)
    m_big = _DummyPeftCausalLM(vocab_size=128, hidden_dim=16)
    m_big.load_state_dict(m_small.state_dict())

    preset_sdar = RLPreset(name="sdar_full", mode="sdar", lambda_sdar=0.05, beta=5.0, topk_kl=8, kl_coef=0.02)
    opt_small = torch.optim.AdamW([p for p in m_small.parameters() if p.requires_grad], lr=1e-2)
    opt_big = torch.optim.AdamW([p for p in m_big.parameters() if p.requires_grad], lr=1e-2)

    m1 = train_rl_batch(
        m_small, opt_small, [t_pass, t_fail], preset=preset_sdar, device=torch.device("cpu"), chunk_size=2
    )
    m2 = train_rl_batch(
        m_big, opt_big, [t_pass, t_fail], preset=preset_sdar, device=torch.device("cpu"), chunk_size=256
    )

    assert m1["opsd_aux_loss"] > 0.0
    assert m1["grad_norm_sdar"] > 0.0
    assert m1["grad_norm_grpo"] > 0.0
    assert abs(m1["opsd_aux_loss"] - m2["opsd_aux_loss"]) < 1e-5
    assert abs(m1["grad_norm_sdar"] - m2["grad_norm_sdar"]) < 1e-4
    assert torch.allclose(
        m_small.get_base_model().model.lora_delta.weight,
        m_big.get_base_model().model.lora_delta.weight,
        atol=1e-5,
    )

    # Control GRPO (lambda_sdar = 0.0) emits zero SDAR loss & grad norm
    preset_grpo = RLPreset(name="grpo_baseline", mode="grpo", lambda_sdar=0.0, kl_coef=0.02)
    m_grpo = _DummyPeftCausalLM(vocab_size=128, hidden_dim=16)
    opt_grpo = torch.optim.AdamW([p for p in m_grpo.parameters() if p.requires_grad], lr=1e-2)
    mg = train_rl_batch(m_grpo, opt_grpo, [t_pass, t_fail], preset=preset_grpo, device=torch.device("cpu"))
    assert mg["opsd_aux_loss"] == 0.0
    assert mg["grad_norm_sdar"] == 0.0
    assert mg["sdar_tokens"] == 0.0

    # failed_only=True activates SDAR exclusively on failed trajectory tokens
    preset_fo = RLPreset(name="sdar_failed_only", mode="sdar", lambda_sdar=0.05, sdar_failed_only=True)
    m_fo = _DummyPeftCausalLM(vocab_size=128, hidden_dim=16)
    opt_fo = torch.optim.AdamW([p for p in m_fo.parameters() if p.requires_grad], lr=1e-2)
    mfo = train_rl_batch(m_fo, opt_fo, [t_pass, t_fail], preset=preset_fo, device=torch.device("cpu"))
    assert mfo["sdar_tokens"] == float(t_fail.num_asst_tokens)


def test_paired_audit_and_run_rl_end_to_end_cpu(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr("src.training.rl.configure_mlflow", lambda **_kw: False)
    monkeypatch.setattr("src.training.rl.log_mlflow_metrics", lambda **_kw: None)
    monkeypatch.setattr("src.training.rl.end_mlflow_run", lambda: None)
    baseline_map = {"h1": True, "h2": False, "h3": True, "h4": False}
    cur_rollouts = [
        {"task_hash_v1": "h1", "passed": True},
        {"task_hash_v1": "h2", "passed": True},  # fixed
        {"task_hash_v1": "h3", "passed": False},  # broke
        {"task_hash_v1": "h4", "passed": False},
    ]
    audit = compute_paired_audit(cur_rollouts, baseline_map)
    assert audit == {"fixed": 1, "broke": 1, "net_delta": 0, "stayed_pass": 1, "stayed_fail": 1}

    splits_dir = tmp_path / "splits"
    manifests_dir = tmp_path / "manifests"
    build_splits(
        splits_dir=splits_dir,
        manifests_dir=manifests_dir,
        train_per_tier=1,
        val_per_tier=1,
        sealed_per_tier=1,
        base_seed=11,
    )
    init_dir = tmp_path / "init_sft"
    init_dir.mkdir()
    (init_dir / "config.json").write_text('{"model_type": "qwen3"}', encoding="utf-8")

    # Point dummy RL train split at the 4 generated train tasks
    rl_split = tmp_path / "rl_train.jsonl"
    rl_split.write_text((splits_dir / "train_tasks.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    def _sb_exec(args: list[str], _timeout: float) -> tuple[int, str, str, bool]:
        del args
        return 0, "ok", "", False

    # Verify load_split_tasks works cleanly on rl_split
    assert len(load_split_tasks(rl_split)) == 4

    out_dir = tmp_path / "checkpoints" / "sdar_pilot"
    manifest_path = manifests_dir / "rl_sdar_pilot.json"
    summary = run_rl(
        preset_name="sdar_pilot",
        dataset_path=rl_split,
        val_split_path=splits_dir / "val_tasks.jsonl",
        init_checkpoint=str(init_dir),
        output_dir=out_dir,
        manifest_path=manifest_path,
        max_steps_override=2,
        batch_prompts_override=2,
        eval_steps_override=1,
        save_steps_override=1,
        val_limit=2,
        backend="transformers",
        model_factory=lambda _p, _pr, _tok, _dev: _DummyPeftCausalLM(vocab_size=4096, hidden_dim=16).to(_dev),
        tokenizer_factory=lambda _p: _RLFakeTokenizer(),
        actor_factory=lambda _p, _m, _tok, _pr: _RLFakeActor(),
        sandbox_factory=lambda: SandboxRunner(executor=_sb_exec),
    )

    assert summary["max_steps"] == 2
    assert len(summary["val_history"]) == 2
    assert (out_dir / "step-1" / "config.json").is_file()
    assert (out_dir / "best" / "config.json").is_file()
    assert (out_dir / "final" / "config.json").is_file()
    assert (out_dir / "final_adapter" / "config.json").is_file()
    assert manifest_path.is_file()
    assert "paired_vs_sft" in summary["val_history"][-1]
