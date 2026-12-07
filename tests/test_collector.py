"""Tests for Phase 1 OpenRouter collector, recovery tracking, rebalancing, and SFT cleaning gates."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.data.collector import (
    EpisodeRecord,
    FatalTeacherAPIError,
    build_sft_dataset,
    build_slice_c_hints,
    collect_slice_a,
    filter_clean_sft_rows,
    format_messages_for_openrouter,
    has_repetition_loop,
    normalize_teacher_response,
    rebalance_slice_a,
    run_episode,
)
from src.harness.protocol import SYSTEM_PROMPT
from src.harness.sandbox import SandboxRunner
from src.harness.tasks import Tier, generate_task
from tests.test_chat_template import _build_offline_qwen3_tokenizer


def test_normalize_teacher_response_merges_reasoning_and_tool_calls() -> None:
    raw = {
        "reasoning": "First check the directory.",
        "content": '<tool_call>{"name": "bash", "arguments": {"cmd": "ls"}}</tool_call>',
    }
    norm = normalize_teacher_response(raw)
    assert norm.startswith("<think>\nFirst check the directory.\n</think>")
    assert '<tool_call>{"name": "bash", "arguments": {"cmd": "ls"}}</tool_call>' in norm

    openai_tool = {
        "reasoning_content": "Run pytest.",
        "content": "",
        "tool_calls": [{"function": {"name": "bash", "arguments": '{"cmd": "pytest -q"}'}}],
    }
    norm2 = normalize_teacher_response(openai_tool)
    assert "<think>\nRun pytest.\n</think>" in norm2
    assert '"cmd": "pytest -q"' in norm2


def test_run_episode_tracks_error_recovery_and_resumes(tmp_path: Path) -> None:
    task = generate_task(Tier.T3_PYTHON_MATH, seed=55, template_index=0)
    limit = task.params["limit"]
    k = task.params["divisor_k"]
    m = task.params["mod_m"]
    expected = sum(x * x for x in range(1, limit + 1) if x % k == 0 or x % 2 == 1) % m

    # Simulated sandbox executor: turn 1 hits non-zero exit_code, turn 2 succeeds & writes answer.txt
    turn_state = {"calls": 0}

    def fake_executor(args: list[str], timeout: float) -> tuple[int, str, str, bool]:
        ws_idx = args.index("--bind") + 1
        ws_path = Path(args[ws_idx])
        turn_state["calls"] += 1
        if turn_state["calls"] == 1:
            return 1, "", "python3: syntax error on line 1", False
        (ws_path / "solve.py").write_text(
            f"from pathlib import Path\nPath('answer.txt').write_text('{expected}', encoding='utf-8')\n",
            encoding="utf-8",
        )
        return 0, f"{expected}\n", "", False

    sandbox = SandboxRunner(executor=fake_executor)
    model_step = {"n": 0}

    def fake_teacher(messages: list[dict[str, str]]) -> str:
        model_step["n"] += 1
        if model_step["n"] == 1:
            return '<think>Try running script.</think>\n<tool_call>{"name": "bash", "arguments": {"cmd": "python solve.py"}}</tool_call>'
        if model_step["n"] == 2:
            assert "exit_code=1" in messages[-1]["content"]
            return '<think>Fix script and rerun.</think>\n<tool_call>{"name": "bash", "arguments": {"cmd": "python solve.py"}}</tool_call>'
        return f"<think>Verified output matches.</think>\nResult written to answer.txt: {expected}."

    rec = run_episode(task, fake_teacher, sandbox)
    assert rec.passed is True
    assert rec.has_error_recovery is True
    assert rec.finished_cleanly is True
    assert rec.turns_used == 3

    # Verify JSONL resume skips already collected task_hash_v1
    raw_path = tmp_path / "slice_a_raw.jsonl"
    calls_before = model_step["n"]
    eps1 = collect_slice_a([task], fake_teacher, sandbox, raw_output_path=raw_path, concurrency=1)
    assert len(eps1) == 1
    assert eps1[0].passed is False  # fake_teacher ran out of scripted steps on call 4, that's fine
    calls_after_first = model_step["n"]
    assert calls_after_first > calls_before

    eps2 = collect_slice_a([task], fake_teacher, sandbox, raw_output_path=raw_path, concurrency=1)
    assert len(eps2) == 1
    assert model_step["n"] == calls_after_first  # Zero extra teacher calls on resume!


def test_rebalance_slice_a_and_cleaning_gates(tmp_path: Path) -> None:
    good_clean = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Task"},
        {"role": "assistant", "content": "<think>Done</think>\nOK"},
    ]
    episodes = [
        EpisodeRecord(
            task_id=f"rec_{i}",
            tier=Tier.T1_FILE_OPS.value,
            task_hash_v1=f"h_rec_{i}",
            messages=good_clean,
            passed=True,
            failure_diff="",
            turns_used=2,
            has_error_recovery=True,
            finished_cleanly=True,
        )
        for i in range(4)
    ] + [
        EpisodeRecord(
            task_id=f"cln_{i}",
            tier=Tier.T1_FILE_OPS.value,
            task_hash_v1=f"h_cln_{i}",
            messages=good_clean,
            passed=True,
            failure_diff="",
            turns_used=1,
            has_error_recovery=False,
            finished_cleanly=True,
        )
        for i in range(10)
    ]

    balanced = rebalance_slice_a(episodes, target_count=10, target_recovery_ratio=0.40, seed=7)
    assert len(balanced) == 10
    assert sum(1 for r in balanced if r["has_error_recovery"]) == 4

    # Cleaning gate checks: length drop (never truncate), bad syntax, repetition loop
    tok = _build_offline_qwen3_tokenizer()
    assert has_repetition_loop("repeat line that is definitely long enough\n" * 5) is True

    bad_json_row = {
        "slice": "slice_a_sandbox",
        "is_agentic": True,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Do it"},
            {"role": "assistant", "content": "<think>oops</think>\n<tool_call>{bad json}</tool_call>"},
        ],
    }
    too_long_row = {
        "slice": "slice_b_math_code",
        "is_agentic": False,
        "messages": [
            {"role": "user", "content": "Solve"},
            {
                "role": "assistant",
                "content": "<think>long</think>\n" + " ".join(f"step_{i}" for i in range(120)),
            },
        ],
    }
    loop_row = {
        "slice": "slice_b_math_code",
        "is_agentic": False,
        "messages": [
            {"role": "user", "content": "Solve"},
            {"role": "assistant", "content": "<think>loop</think>\n" + ("this exact sentence repeats forever and ever\n" * 5)},
        ],
    }
    valid_row = {
        "slice": "slice_c_chat",
        "is_agentic": False,
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
    }

    kept, stats = filter_clean_sft_rows(
        [bad_json_row, too_long_row, loop_row, valid_row],
        tok,
        max_length=160,
    )
    assert len(kept) == 1
    assert stats["dropped_syntax"] == 1
    assert stats["dropped_repetition"] == 1
    assert stats["dropped_length"] == 1

    # Hint-conditioned Slice C + build_sft_dataset manifest verification
    t = generate_task(Tier.T1_FILE_OPS, seed=11)
    ep = EpisodeRecord(
        task_id=t.task_id,
        tier=t.tier.value,
        task_hash_v1=t.task_hash_v1,
        messages=good_clean,
        passed=True,
        failure_diff="",
        turns_used=1,
        has_error_recovery=False,
        finished_cleanly=True,
    )
    hints = build_slice_c_hints([t], [ep], target_count=1)
    assert len(hints) == 1
    assert "[Privileged Hint / Verifier Diff]" in hints[0]["messages"][1]["content"]

    out_jsonl = tmp_path / "agent_sft_v1.jsonl"
    manifest_json = tmp_path / "sft_v1.json"
    manifest = build_sft_dataset(balanced, [], hints + [valid_row], tok, output_path=out_jsonl, manifest_path=manifest_json)
    assert manifest["truncated_rows"] == 0
    assert out_jsonl.is_file()
    loaded_lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(loaded_lines) == manifest["gate_stats"]["kept"]


def test_run_episode_catches_verifier_timeout(tmp_path: Path) -> None:
    base_task = generate_task(Tier.T1_FILE_OPS, seed=99)

    def hanging_verify(_workdir: Path):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=10.0)

    from dataclasses import replace

    hanging_task = replace(base_task, verify_fn=hanging_verify)
    sandbox = SandboxRunner(executor=lambda _args, _t: (0, "ok", "", False))
    rec = run_episode(
        hanging_task,
        lambda _msgs: "<think>Done</think>\nFinished.",
        sandbox,
    )
    assert rec.passed is False
    assert "TimeoutExpired" in rec.failure_diff


def test_fatal_api_error_aborts_immediately_and_teacher_errors_retry(tmp_path: Path) -> None:
    import pytest

    task = generate_task(Tier.T1_FILE_OPS, seed=105)
    sandbox = SandboxRunner(executor=lambda _args, _t: (0, "ok", "", False))
    raw_path = tmp_path / "slice_a.jsonl"

    # Fatal API error (e.g. 404 bad model slug) must abort instead of writing dead rows
    def fatal_turn(_msgs):
        raise FatalTeacherAPIError("404 model not found")

    with pytest.raises(FatalTeacherAPIError):
        collect_slice_a([task], fatal_turn, sandbox, raw_output_path=raw_path, concurrency=1)
    assert not raw_path.exists() or raw_path.read_text(encoding="utf-8").strip() == ""

    # Pre-existing teacher_error row in JSONL must be retried on resume
    stale = EpisodeRecord(
        task_id=task.task_id,
        tier=task.tier.value,
        task_hash_v1=task.task_hash_v1,
        messages=[],
        passed=False,
        failure_diff="",
        turns_used=0,
        has_error_recovery=False,
        finished_cleanly=False,
        error="teacher_error:HTTPStatusError:404",
    )
    raw_path.write_text(json.dumps(stale.to_dict()) + "\n", encoding="utf-8")
    calls = {"n": 0}

    def recovering_turn(_msgs):
        calls["n"] += 1
        return "<think>ok</think>\nDone."

    res = collect_slice_a([task], recovering_turn, sandbox, raw_output_path=raw_path, concurrency=1)
    assert calls["n"] == 1
    assert res[0].error is None


def test_format_messages_for_openrouter_maps_tool_role() -> None:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Run ls"},
        {"role": "assistant", "content": '<think>ls</think><tool_call>{"name":"bash","arguments":{"cmd":"ls"}}</tool_call>'},
        {"role": "tool", "content": "exit_code=0\nstdout:\na.py\nstderr:\n"},
    ]
    wire = format_messages_for_openrouter(msgs)
    assert all(m["role"] != "tool" for m in wire)
    assert wire[-1]["role"] == "user"
    assert "<tool_response>" in wire[-1]["content"]
    assert "exit_code=0" in wire[-1]["content"]


def test_normalize_teacher_response_handles_leaked_tags_in_reasoning() -> None:
    from src.data.collector import normalize_teacher_response
    from src.harness.protocol import parse_assistant_turn

    # Case 1: Provider puts </think> + <tool_call> inside reasoning and leaves content None
    out1 = normalize_teacher_response(
        {
            "reasoning": 'Check files.\n</think>\n<tool_call>{"name": "bash", "arguments": {"cmd": "ls"}}</tool_call>',
            "content": None,
        }
    )
    parsed1 = parse_assistant_turn(out1, require_think=True)
    assert parsed1.is_valid and parsed1.cmd == "ls"

    # Case 2: Provider leaks <think> and </thinking> typo + <tool_call> inside reasoning
    out2 = normalize_teacher_response(
        {
            "reasoning": '<think>\nCheck files.\n</thinking>\n\n<tool_call>{"name": "bash", "arguments": {"cmd": "pwd"}}</tool_call>',
            "content": "",
        }
    )
    parsed2 = parse_assistant_turn(out2, require_think=True)
    assert parsed2.is_valid and parsed2.cmd == "pwd"

    # Case 3: Reasoning skips </think> entirely while putting <tool_call> in reasoning
    out3 = normalize_teacher_response(
        {
            "reasoning": 'Need directory listing.\n<tool_call>{"name": "bash", "arguments": {"cmd": "ls -la"}}</tool_call>',
            "content": "",
        }
    )
    parsed3 = parse_assistant_turn(out3, require_think=True)
    assert parsed3.is_valid and parsed3.cmd == "ls -la"

    # Case 4: Hybrid thinking fast-path returns empty/whitespace <think> and valid <tool_call> content
    out4 = normalize_teacher_response(
        {
            "reasoning": "<think>\n\n",
            "content": '<tool_call>{"name": "bash", "arguments": {"cmd": "cat a.csv"}}</tool_call>',
        }
    )
    parsed4 = parse_assistant_turn(out4, require_think=True)
    assert parsed4.is_valid and parsed4.cmd == "cat a.csv"

    # Case 5: Structured tool_calls accompanied by plain-text content preamble must not fail syntax
    out5 = normalize_teacher_response(
        {
            "reasoning": "Inspect files first.",
            "content": "Let me check the directory.",
            "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}],
        }
    )
    parsed5 = parse_assistant_turn(out5, require_think=True)
    assert parsed5.is_valid and parsed5.cmd == "ls"
    assert "Let me check the directory." in parsed5.think_content

    # OpenAI tool-mode history mapping uses assistant.tool_calls + tool.tool_call_id
    tool_wire = format_messages_for_openrouter(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Run ls"},
            {"role": "assistant", "content": '<think>check dir</think>\n<tool_call>{"name":"bash","arguments":{"cmd":"ls"}}</tool_call>'},
            {"role": "tool", "content": "exit_code=0\nstdout:\na.py\nstderr:\n"},
        ],
        use_tools=True,
    )
    assert tool_wire[2]["tool_calls"][0]["function"]["name"] == "bash"
    assert tool_wire[3]["role"] == "tool"
    assert tool_wire[3]["tool_call_id"] == tool_wire[2]["tool_calls"][0]["id"]


def test_teacher_client_provider_key_selection_and_cost_fallback(monkeypatch) -> None:
    from src.data.collector import OpenRouterClient
    from src.settings import OPENROUTER_BASE_URL, PRIME_INFERENCE_BASE_URL

    monkeypatch.setattr("src.data.collector.load_env", lambda: {"PRIME_INTELLECT_API_KEY": "pit_test", "OPENROUTER_API_KEY": "or_test"})
    prime_client = OpenRouterClient(base_url=PRIME_INFERENCE_BASE_URL, model="qwen/qwen3.6-35b-a3b-flex")
    assert prime_client._client.headers["Authorization"] == "Bearer pit_test"
    prime_client.close()

    or_client = OpenRouterClient(base_url=OPENROUTER_BASE_URL, model="qwen/qwen3.5-122b-a10b")
    assert or_client._client.headers["Authorization"] == "Bearer or_test"
    or_client.close()
