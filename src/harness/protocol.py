"""Agent protocol, tool call parsing, and Qwen3 {% generation %} chat template."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

EOS_TOKEN = "<|im_end|>"
PAD_TOKEN = "<|endoftext|>"
SPECIAL_TOKENS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|im_start|>",
    "<|im_end|>",
)

SYSTEM_PROMPT = (
    "You operate inside an isolated Linux workspace. Think inside <think>...</think> before each step.\n"
    "To run a shell command, emit:\n"
    '<tool_call>{"name": "bash", "arguments": {"cmd": "..."}}</tool_call>\n'
    "When all requirements are verified, reply concisely with your final answer (no tool call)."
)

# Wraps assistant content AND <|im_end|> inside {% generation %}...{% endgeneration %}
# so TRL assistant_only_loss=True keeps active loss on EOS while masking system/user/tool with -100.
QWEN3_AGENT_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}"
    "{{- '<|im_start|>system\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- elif message['role'] == 'user' -%}"
    "{{- '<|im_start|>user\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- elif message['role'] == 'tool' -%}"
    "{{- '<|im_start|>tool\\n' + message['content'] + '<|im_end|>\\n' -}}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- generation -%}"
    "{{- message['content'] + '<|im_end|>' -}}"
    "{%- endgeneration -%}"
    "{{- '\\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{{- '<|im_start|>assistant\\n' -}}"
    "{%- endif -%}"
)

_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>(.*)$", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_HALLUCINATED_MARKERS: tuple[str, ...] = (
    "<|im_start|>tool",
    "<|im_start|>user",
    "<|im_start|>system",
    "<tool_response>",
)


@dataclass(frozen=True, slots=True)
class ParsedTurn:
    raw_text: str
    has_valid_think: bool
    think_content: str
    is_final: bool
    cmd: str | None
    final_answer: str | None
    hallucinated_turn: bool
    error: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.error is None and not self.hallucinated_turn


def format_tool_observation(exit_code: int, stdout: str, stderr: str) -> str:
    """Format sandbox command results for the `tool` message role."""
    return f"exit_code={exit_code}\nstdout:\n{stdout}\nstderr:\n{stderr}"


def parse_assistant_turn(text: str, *, require_think: bool = True) -> ParsedTurn:
    """Parse an assistant turn into either a `bash` tool call or a final answer."""
    hallucinated = any(marker in text for marker in _HALLUCINATED_MARKERS)

    think_match = _THINK_RE.match(text)
    if think_match:
        think_content = think_match.group(1)
        remainder = think_match.group(2).strip()
        has_valid_think = True
    else:
        think_content = ""
        remainder = text.strip()
        has_valid_think = False

    if require_think and not has_valid_think:
        return ParsedTurn(
            raw_text=text,
            has_valid_think=False,
            think_content="",
            is_final=False,
            cmd=None,
            final_answer=None,
            hallucinated_turn=hallucinated,
            error="missing_or_unclosed_think",
        )

    tool_matches = _TOOL_CALL_RE.findall(remainder)
    if not tool_matches:
        if "<tool_call>" in remainder or "</tool_call>" in remainder:
            return ParsedTurn(
                raw_text=text,
                has_valid_think=has_valid_think,
                think_content=think_content,
                is_final=False,
                cmd=None,
                final_answer=None,
                hallucinated_turn=hallucinated,
                error="unclosed_tool_call",
            )
        if not remainder:
            return ParsedTurn(
                raw_text=text,
                has_valid_think=has_valid_think,
                think_content=think_content,
                is_final=True,
                cmd=None,
                final_answer="",
                hallucinated_turn=hallucinated,
                error="empty_final_answer",
            )
        return ParsedTurn(
            raw_text=text,
            has_valid_think=has_valid_think,
            think_content=think_content,
            is_final=True,
            cmd=None,
            final_answer=remainder,
            hallucinated_turn=hallucinated,
            error="hallucinated_turn_marker" if hallucinated else None,
        )

    if len(tool_matches) > 1:
        return ParsedTurn(
            raw_text=text,
            has_valid_think=has_valid_think,
            think_content=think_content,
            is_final=False,
            cmd=None,
            final_answer=None,
            hallucinated_turn=hallucinated,
            error="multiple_tool_calls",
        )

    # Ensure there is no stray text outside the single <tool_call>...</tool_call> block.
    stripped_without_tc = _TOOL_CALL_RE.sub("", remainder).strip()
    if stripped_without_tc:
        return ParsedTurn(
            raw_text=text,
            has_valid_think=has_valid_think,
            think_content=think_content,
            is_final=False,
            cmd=None,
            final_answer=None,
            hallucinated_turn=hallucinated,
            error="trailing_text_with_tool_call",
        )

    raw_json = tool_matches[0].strip()
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        return ParsedTurn(
            raw_text=text,
            has_valid_think=has_valid_think,
            think_content=think_content,
            is_final=False,
            cmd=None,
            final_answer=None,
            hallucinated_turn=hallucinated,
            error="invalid_tool_json",
        )

    if not isinstance(payload, dict) or payload.get("name") != "bash":
        return ParsedTurn(
            raw_text=text,
            has_valid_think=has_valid_think,
            think_content=think_content,
            is_final=False,
            cmd=None,
            final_answer=None,
            hallucinated_turn=hallucinated,
            error="invalid_tool_name",
        )

    arguments = payload.get("arguments")
    if not isinstance(arguments, dict) or not isinstance(arguments.get("cmd"), str):
        return ParsedTurn(
            raw_text=text,
            has_valid_think=has_valid_think,
            think_content=think_content,
            is_final=False,
            cmd=None,
            final_answer=None,
            hallucinated_turn=hallucinated,
            error="invalid_tool_arguments",
        )

    cmd = arguments["cmd"]
    if not cmd.strip():
        return ParsedTurn(
            raw_text=text,
            has_valid_think=has_valid_think,
            think_content=think_content,
            is_final=False,
            cmd=None,
            final_answer=None,
            hallucinated_turn=hallucinated,
            error="empty_cmd",
        )

    return ParsedTurn(
        raw_text=text,
        has_valid_think=has_valid_think,
        think_content=think_content,
        is_final=False,
        cmd=cmd,
        final_answer=None,
        hallucinated_turn=hallucinated,
        error="hallucinated_turn_marker" if hallucinated else None,
    )


def validate_trajectory_messages(
    messages: Sequence[dict[str, str]],
    *,
    require_think: bool = True,
) -> tuple[bool, str | None]:
    """Validate syntax hygiene across all assistant turns in a multi-turn trajectory."""
    seen_assistant = False
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            return False, f"invalid_role_at_{idx}:{role}"
        if role == "assistant":
            seen_assistant = True
            parsed = parse_assistant_turn(msg.get("content", ""), require_think=require_think)
            if not parsed.is_valid:
                return False, f"invalid_assistant_turn_at_{idx}:{parsed.error}"
    if not seen_assistant:
        return False, "no_assistant_turns"
    return True, None


def configure_tokenizer(tokenizer: Any) -> Any:
    """Attach MiniAgent special token IDs and {% generation %} chat template to a tokenizer."""
    tokenizer.eos_token = EOS_TOKEN
    tokenizer.pad_token = PAD_TOKEN
    tokenizer.chat_template = QWEN3_AGENT_CHAT_TEMPLATE
    return tokenizer


def tokenize_with_assistant_labels(
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    *,
    add_generation_prompt: bool = False,
) -> dict[str, list[int]]:
    """Tokenize messages and build SFT labels where non-assistant tokens are masked to -100."""
    encoded = tokenizer.apply_chat_template(
        list(messages),
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_assistant_tokens_mask=True,
        return_dict=True,
    )
    input_ids: list[int] = list(encoded["input_ids"])
    assistant_mask: list[int] = list(encoded["assistant_masks"])
    labels = [tok if mask == 1 else -100 for tok, mask in zip(input_ids, assistant_mask, strict=True)]
    return {
        "input_ids": input_ids,
        "attention_mask": list(encoded["attention_mask"]),
        "assistant_masks": assistant_mask,
        "labels": labels,
    }
