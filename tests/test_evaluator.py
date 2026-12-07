"""CPU unit tests for batched rollout evaluator, Pass@k, and hygiene gates."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from src.eval.evaluator import (
    BatchGenerator,
    compute_pass_at_k,
    discover_candidate_checkpoints,
    evaluate_generation_hygiene,
    run_batched_episodes,
)
from src.harness.protocol import EOS_TOKEN
from src.harness.sandbox import SandboxRunner
from src.harness.tasks import TaskSpec, Tier, VerificationResult, compute_task_hash_v1


class _ScriptedFakeGenerator(BatchGenerator):
    """Turn-synchronized mock generator returning scripted tool calls and final answers."""

    def generate(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 768,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        stop_tokens: Sequence[str] = (EOS_TOKEN,),
    ) -> list[str]:
        del max_new_tokens, temperature, top_p, top_k, stop_tokens
        replies: list[str] = []
        for prompt in prompts:
            if "Task B" in prompt:
                # Emit invalid turn missing <think>
                replies.append("Sure, I fixed it.")
            elif "<|im_start|>tool" not in prompt:
                replies.append(
                    '<think>\nWrite target file.\n</think>\n<tool_call>{"name": "bash", "arguments": {"cmd": "echo done > ok.txt"}}</tool_call>'
                )
            else:
                replies.append("<think>\nVerified.\n</think>\nDone.")
        return replies


class _PromptFakeTokenizer:
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        del tokenize, add_generation_prompt
        return "".join(f"<|im_start|>{m['role']}\n{m['content']}{EOS_TOKEN}\n" for m in messages)


def test_compute_pass_at_k() -> None:
    assert compute_pass_at_k(8, 0, 1) == 0.0
    assert compute_pass_at_k(8, 8, 1) == 1.0
    assert compute_pass_at_k(8, 1, 1) == 0.125
    assert compute_pass_at_k(8, 1, 8) == 1.0
    assert abs(compute_pass_at_k(4, 1, 2) - 0.5) < 1e-9


def test_run_batched_episodes_and_hygiene_summary() -> None:
    created_files: dict[str, bool] = {}

    def _exec(args: list[str], _timeout: float) -> tuple[int, str, str, bool]:
        ws_idx = args.index("--bind") + 1
        ws_path = Path(args[ws_idx])
        (ws_path / "ok.txt").write_text("done\n", encoding="utf-8")
        created_files[str(ws_path)] = True
        return 0, "ok\n", "", False

    task_a = TaskSpec(
        task_id="task_a",
        tier=Tier.T1_FILE_OPS,
        template_id="test_write",
        params={"target": "ok.txt"},
        prompt="Task A: write ok.txt",
        reference_hint="echo done > ok.txt",
        task_hash_v1=compute_task_hash_v1(Tier.T1_FILE_OPS, "test_write", {"target": "ok.txt"}),
        setup_fn=lambda _ws: None,
        verify_fn=lambda ws: VerificationResult(
            passed=(ws / "ok.txt").is_file(),
            failure_diff="" if (ws / "ok.txt").is_file() else "missing ok.txt",
        ),
    )
    task_b = TaskSpec(
        task_id="task_b",
        tier=Tier.T2_SCAFFOLDING,
        template_id="test_fail",
        params={"target": "fail.txt"},
        prompt="Task B: write ok.txt",
        reference_hint="echo done > ok.txt",
        task_hash_v1=compute_task_hash_v1(Tier.T2_SCAFFOLDING, "test_fail", {"target": "fail.txt"}),
        setup_fn=lambda _ws: None,
        verify_fn=lambda _ws: VerificationResult(passed=False, failure_diff="failed"),
    )

    sandbox = SandboxRunner(executor=_exec)
    rollouts = run_batched_episodes(
        [task_a, task_b],
        _ScriptedFakeGenerator(),
        _PromptFakeTokenizer(),
        sandbox,
        k_samples=2,
        max_turns=6,
    )
    assert len(rollouts) == 4
    task_a_rows = [r for r in rollouts if r["task_id"] == "task_a"]
    task_b_rows = [r for r in rollouts if r["task_id"] == "task_b"]
    assert all(r["passed"] for r in task_a_rows)
    assert all(r["turns_used"] == 2 for r in task_a_rows)
    assert all(
        not r["passed"] and r["error"] == "syntax_error:missing_or_unclosed_think" for r in task_b_rows
    )

    summary = evaluate_generation_hygiene(rollouts)
    assert summary["num_tasks"] == 2
    assert summary["pass_at_1"] == 0.5
    assert summary["pass_at_k"] == 0.5
    assert summary["passed_hygiene_gate"] is False


def test_discover_candidate_checkpoints(tmp_path: Path) -> None:
    for name in ("epoch-1", "epoch-2", "final"):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text("{}", encoding="utf-8")

    found = discover_candidate_checkpoints(tmp_path)
    assert [label for label, _ in found] == ["epoch-1", "epoch-2", "final"]
