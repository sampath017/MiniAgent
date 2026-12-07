"""CPU unit tests for HF multi-turn agent converters and v2 split partitioning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data.collector import EpisodeRecord
from src.data.hf_agents import (
    build_balanced_cached_slice_a_and_hints,
    convert_openthoughts_agent_row,
    convert_swe_smith_row,
    split_and_build_sft_v2_datasets,
)
from src.data.splits import build_splits
from src.harness.protocol import EOS_TOKEN, SYSTEM_PROMPT, validate_trajectory_messages


class _WordTokenizer:
    """Minimal CPU fake tokenizer supporting ChatML template rendering + assistant masks."""

    def __init__(self) -> None:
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
    ) -> Any:
        del add_generation_prompt
        if not tokenize:
            return "".join(f"<|im_start|>{m['role']}\n{m['content']}{EOS_TOKEN}\n" for m in messages)

        input_ids: list[int] = []
        masks: list[int] = []
        for msg in messages:
            header = [self._id_for(f"<role:{msg['role']}>")]
            body = [self._id_for(w) for w in msg["content"].split()]
            eos = [self._id_for(EOS_TOKEN)]
            if msg["role"] == "assistant":
                input_ids.extend(header + body + eos)
                masks.extend([0] * len(header) + [1] * (len(body) + len(eos)))
            else:
                tokens = header + body + eos
                input_ids.extend(tokens)
                masks.extend([0] * len(tokens))

        if return_dict:
            out: dict[str, list[int]] = {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
            }
            if return_assistant_tokens_mask:
                out["assistant_masks"] = masks
            return out
        return input_ids


def _swe_row(turns: int = 3, *, extra_tool_block: bool = False, interactive: bool = False) -> dict[str, Any]:
    msgs: list[dict[str, str]] = [
        {"role": "system", "content": "You are an assistant."},
        {
            "role": "user",
            "content": "<pr_description>Fix bug in parser.py</pr_description>\n<instructions>echo MINI_SWE_AGENT_FINAL_OUTPUT</instructions>",
        },
    ]
    for step in range(turns - 1):
        if extra_tool_block and step == 0:
            content = "THOUGHT: inspect\n\n```bash\nls\n```\n\n```bash\npwd\n```"
        elif interactive and step == 0:
            content = "THOUGHT: edit\n\n```bash\nvim parser.py\n```"
        else:
            content = f"THOUGHT: inspect step {step}\n\n```bash\ncat parser.py\n```"
        msgs.append({"role": "assistant", "content": content})
        msgs.append({"role": "user", "content": f"<returncode>0</returncode>\n<output>line {step}</output>"})

    msgs.append(
        {
            "role": "assistant",
            "content": "THOUGHT: all tests pass now\n\n```bash\necho MINI_SWE_AGENT_FINAL_OUTPUT && git diff\n```",
        }
    )
    return {"instance_id": "owner__repo-123", "messages": msgs}


def test_convert_swe_smith_row_valid_and_rejections() -> None:
    converted = convert_swe_smith_row(_swe_row(turns=3), max_turns=14)
    assert converted is not None
    assert converted["slice"] == "slice_a_swe"
    assert converted["turns"] == 3
    msgs = converted["messages"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert "<instructions>" not in msgs[1]["content"]
    assert msgs[-1]["role"] == "assistant"
    assert validate_trajectory_messages(msgs, require_think=True)[0]

    assert convert_swe_smith_row(_swe_row(turns=15), max_turns=14) is None
    assert convert_swe_smith_row(_swe_row(turns=3, extra_tool_block=True), max_turns=14) is None
    assert convert_swe_smith_row(_swe_row(turns=3, interactive=True), max_turns=14) is None


def test_convert_openthoughts_agent_row_valid_and_interactive_rejection() -> None:
    raw = {
        "conversations": [
            {"from": "human", "value": "Wrapper intro\nTask Description:\nWrite hello.txt in workspace."},
            {
                "from": "gpt",
                "value": json.dumps(
                    {
                        "analysis": "Need to create hello.txt",
                        "plan": "Run echo command",
                        "commands": [{"keystrokes": "echo hi > hello.txt\n", "duration": 0.1}],
                        "task_complete": False,
                    }
                ),
            },
            {"from": "human", "value": "New Terminal Output:\ncreated hello.txt"},
            {
                "from": "gpt",
                "value": json.dumps(
                    {
                        "analysis": "hello.txt created successfully",
                        "plan": "Mark task done",
                        "commands": [],
                        "task_complete": True,
                    }
                ),
            },
            {
                "from": "human",
                "value": "Current terminal state:\nAre you sure you want to mark the task as complete?",
            },
            {
                "from": "gpt",
                "value": json.dumps(
                    {"analysis": "Confirmed", "plan": "", "commands": [], "task_complete": True}
                ),
            },
        ]
    }
    converted = convert_openthoughts_agent_row(raw, max_turns=14)
    assert converted is not None
    assert converted["slice"] == "slice_a_terminal"
    assert converted["turns"] == 2
    assert converted["messages"][1]["content"] == "Write hello.txt in workspace."
    assert validate_trajectory_messages(converted["messages"], require_think=True)[0]

    interactive_row = {
        "conversations": [
            raw["conversations"][0],
            {
                "from": "gpt",
                "value": json.dumps(
                    {
                        "analysis": "Interrupt",
                        "plan": "Send C-c",
                        "commands": [{"keystrokes": "\x03", "duration": 0.1}],
                        "task_complete": False,
                    }
                ),
            },
            raw["conversations"][2],
        ]
    }
    assert convert_openthoughts_agent_row(interactive_row, max_turns=14) is None


def test_cached_slice_a_hints_and_v2_disjoint_splits(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    manifests_dir = tmp_path / "manifests"
    split_manifest = build_splits(
        splits_dir=splits_dir,
        manifests_dir=manifests_dir,
        train_per_tier=4,
        val_per_tier=1,
        sealed_per_tier=1,
        base_seed=7,
    )
    assert split_manifest["splits"]["train"]["count"] == 16

    raw_path = tmp_path / "slice_a_raw.jsonl"
    episodes: list[EpisodeRecord] = []
    with (splits_dir / "train_tasks.jsonl").open("r", encoding="utf-8") as f:
        train_tasks = [json.loads(line) for line in f if line.strip()]

    for i, task in enumerate(train_tasks):
        passed = i % 3 != 0
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task["prompt"]},
            {
                "role": "assistant",
                "content": '<think>\nCheck\n</think>\n<tool_call>{"name": "bash", "arguments": {"cmd": "ls"}}</tool_call>',
            },
            {
                "role": "tool",
                "content": "exit_code=1\nstdout:\n\nstderr:\nnot found" if (i % 2 == 0) else "exit_code=0\nstdout:\nok\nstderr:\n",
            },
            {"role": "assistant", "content": "<think>\nDone\n</think>\nVerified output."},
        ]
        episodes.append(
            EpisodeRecord(
                task_id=task["task_id"],
                tier=task["tier"],
                task_hash_v1=task["task_hash_v1"],
                messages=msgs,
                passed=passed,
                failure_diff="expected file missing" if not passed else "",
                turns_used=2,
                has_error_recovery=(passed and i % 2 == 0),
                finished_cleanly=True,
                error=None if passed else "verifier_failed",
            )
        )

    with raw_path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep.to_dict()) + "\n")

    slice_a_rows, hint_rows = build_balanced_cached_slice_a_and_hints(
        raw_path, splits_dir, slice_a_target=8, hint_target=6, seed=42
    )
    assert len(slice_a_rows) == 8
    assert len(hint_rows) == 6
    assert all(r["slice"] == "slice_c_hint" for r in hint_rows)

    swe_rows = [convert_swe_smith_row(_swe_row(turns=3), max_turns=14)]
    assert swe_rows[0] is not None
    # Clone additional distinct instances so all 3 buckets populate
    extra_rows: list[dict[str, Any]] = []
    for idx in range(30):
        r = _swe_row(turns=2)
        r["instance_id"] = f"owner__repo-{idx}"
        r["messages"][1]["content"] = f"Fix distinct issue #{idx}"
        conv = convert_swe_smith_row(r, max_turns=14)
        assert conv is not None
        extra_rows.append(conv)

    tok = _WordTokenizer()
    sft_dir = tmp_path / "sft"
    v2_manifest_path = manifests_dir / "sft_v2.json"
    manifest = split_and_build_sft_v2_datasets(
        slice_a_rows + hint_rows + extra_rows,
        tok,
        output_dir=sft_dir,
        manifest_path=v2_manifest_path,
        max_length=512,
        seed=42,
    )
    assert manifest["cross_split_overlap"] == {
        "train_val_prompts": 0,
        "train_test_prompts": 0,
        "val_test_prompts": 0,
    }
    assert manifest["truncated_rows"] == 0
    for split_name in ("train", "val", "test"):
        assert (sft_dir / f"agent_sft_{split_name}.jsonl").is_file()


def test_multiturn_chat_openers_do_not_collapse_into_single_split(tmp_path: Path) -> None:
    tok = _WordTokenizer()
    chat_rows = [
        {
            "slice": "slice_c_chat",
            "is_agentic": False,
            "source": "HuggingFaceTB/smoltalk",
            "messages": [
                {"role": "user", "content": "Hi!"},
                {"role": "assistant", "content": "Hello! How can I help?"},
                {"role": "user", "content": f"Question topic number {i} about python"},
                {"role": "assistant", "content": f"Here is answer number {i}."},
            ],
        }
        for i in range(60)
    ]
    manifest = split_and_build_sft_v2_datasets(
        chat_rows,
        tok,
        output_dir=tmp_path / "sft",
        manifest_path=tmp_path / "manifests" / "sft_v2.json",
        max_length=512,
        seed=42,
    )
    assert manifest["cross_split_overlap"] == {
        "train_val_prompts": 0,
        "train_test_prompts": 0,
        "val_test_prompts": 0,
    }
    for split_name in ("train", "val", "test"):
        assert manifest["splits"][split_name]["slice_counts"].get("slice_c_chat", 0) > 0
