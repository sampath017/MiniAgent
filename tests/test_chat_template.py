"""Tests for Qwen3 special tokens, protocol parsing, and -100 assistant-only label masking."""

from __future__ import annotations

import os
from typing import Any

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from src.harness.protocol import (
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    SYSTEM_PROMPT,
    configure_tokenizer,
    format_tool_observation,
    parse_assistant_turn,
    tokenize_with_assistant_labels,
    validate_trajectory_messages,
)


def _build_offline_qwen3_tokenizer() -> PreTrainedTokenizerFast:
    """Create a deterministic offline BPE tokenizer containing all Qwen3 agent control tokens."""
    vocab: dict[str, int] = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<think>": 3,
        "</think>": 4,
        "<tool_call>": 5,
        "</tool_call>": 6,
    }
    # Add ASCII byte/char entries for deterministic offline encoding
    for code in range(32, 127):
        ch = chr(code)
        if ch not in vocab:
            vocab[ch] = len(vocab)
    vocab["\n"] = len(vocab)

    tok_backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<|endoftext|>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok_backend.decoder = decoders.Fuse()
    tok_backend.add_special_tokens(list(SPECIAL_TOKENS) + [PAD_TOKEN])

    fast = PreTrainedTokenizerFast(tokenizer_object=tok_backend)
    return configure_tokenizer(fast)


def _sample_multiturn_messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Inspect the directory and report file count."},
        {
            "role": "assistant",
            "content": '<think>Need to list files first.</think>\n<tool_call>{"name": "bash", "arguments": {"cmd": "ls -1"}}</tool_call>',
        },
        {
            "role": "tool",
            "content": format_tool_observation(0, "a.py\nb.py\n", ""),
        },
        {
            "role": "assistant",
            "content": "<think>Two Python files found.</think>\nThere are 2 files: a.py and b.py.",
        },
    ]


def _assert_assistant_only_masking(tokenizer: Any) -> None:
    messages = _sample_multiturn_messages()
    encoded = tokenize_with_assistant_labels(tokenizer, messages)
    input_ids = encoded["input_ids"]
    masks = encoded["assistant_masks"]
    labels = encoded["labels"]

    assert len(input_ids) == len(masks) == len(labels)
    assert any(label == -100 for label in labels)
    assert any(label != -100 for label in labels)

    # Every masked token must be -100; every active token must equal input_id
    for tok_id, mask, label in zip(input_ids, masks, labels, strict=True):
        if mask == 0:
            assert label == -100
        else:
            assert mask == 1
            assert label == tok_id

    # Reconstruct text strictly for active tokens and masked tokens
    active_ids = [tok_id for tok_id, m in zip(input_ids, masks, strict=True) if m == 1]
    masked_ids = [tok_id for tok_id, m in zip(input_ids, masks, strict=True) if m == 0]

    active_text = tokenizer.decode(active_ids, skip_special_tokens=False)
    masked_text = tokenizer.decode(masked_ids, skip_special_tokens=False)

    # Assistant content + <|im_end|> must receive active loss
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    assert masks.count(1) > 0
    assert active_ids.count(eos_id) == 2
    assert "Need to list files first." in active_text
    assert "There are 2 files: a.py and b.py." in active_text

    # System, user, tool turns, and <|im_start|>assistant role headers must all be masked (-100)
    assert "You operate inside an isolated Linux workspace" in masked_text
    assert "Inspect the directory and report file count." in masked_text
    assert "exit_code=0" in masked_text
    assert "Need to list files first." not in masked_text
    assert "There are 2 files" not in masked_text
    assert "<|im_start|>assistant" not in active_text
    assert "<|im_start|>tool" not in active_text


def test_offline_tokenizer_special_tokens_and_masking() -> None:
    tokenizer = _build_offline_qwen3_tokenizer()
    for token in SPECIAL_TOKENS:
        ids = tokenizer.encode(token, add_special_tokens=False)
        assert len(ids) == 1, f"{token} did not map to 1 single token ID: {ids}"

    assert tokenizer.eos_token == EOS_TOKEN
    assert tokenizer.pad_token == PAD_TOKEN
    _assert_assistant_only_masking(tokenizer)


def test_qwen3_base_tokenizer_real_hf_if_available() -> None:
    """Validate real Qwen/Qwen3-1.7B-Base tokenizer when cached or network is enabled."""
    try:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base", local_files_only=True)
    except OSError:
        if os.environ.get("MINIAGENT_ALLOW_HF_DOWNLOAD") != "1":
            pytest.skip("Qwen/Qwen3-1.7B-Base tokenizer not cached locally (set MINIAGENT_ALLOW_HF_DOWNLOAD=1 to fetch)")
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")

    configure_tokenizer(tokenizer)
    for token in SPECIAL_TOKENS:
        ids = tokenizer.encode(token, add_special_tokens=False)
        assert len(ids) == 1, f"Real Qwen3 token {token} split into {ids}"

    assert tokenizer.eos_token_id == tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    assert tokenizer.pad_token_id == tokenizer.convert_tokens_to_ids(PAD_TOKEN)
    _assert_assistant_only_masking(tokenizer)


def test_protocol_parser_and_syntax_gate() -> None:
    tc = parse_assistant_turn(
        '<think>Check files</think>\n<tool_call>{"name": "bash", "arguments": {"cmd": "ls"}}</tool_call>'
    )
    assert tc.is_valid
    assert not tc.is_final
    assert tc.cmd == "ls"

    final = parse_assistant_turn("<think>Verified.</think>\nDone cleanly.")
    assert final.is_valid
    assert final.is_final
    assert final.final_answer == "Done cleanly."

    bad_cases = [
        '<tool_call>{"name": "bash", "arguments": {"cmd": "ls"}}</tool_call>',  # missing <think>
        '<think>oops</think><tool_call>{bad json}</tool_call>',
        '<think>oops</think><tool_call>{"name": "python", "arguments": {"cmd": "1+1"}}</tool_call>',
        '<think>two</think><tool_call>{"name":"bash","arguments":{"cmd":"a"}}</tool_call><tool_call>{"name":"bash","arguments":{"cmd":"b"}}</tool_call>',
        '<think>hallucinate</think>done\n<|im_start|>tool\nexit_code=0',
        '<think>extra</think><tool_call>{"name":"bash","arguments":{"cmd":"ls"}}</tool_call> extra text',
    ]
    for raw in bad_cases:
        assert not parse_assistant_turn(raw).is_valid

    ok, err = validate_trajectory_messages(_sample_multiturn_messages())
    assert ok is True
    assert err is None

    bad_traj = _sample_multiturn_messages()
    bad_traj[2] = {"role": "assistant", "content": "<think>bad</think><tool_call>{not json}</tool_call>"}
    ok, err = validate_trajectory_messages(bad_traj)
    assert ok is False
    assert err is not None and "invalid_tool_json" in err
