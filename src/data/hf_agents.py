"""HF multi-turn agentic trajectory converters and Phase 2 v2 train/val/test builder."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from src.data.collector import (
    EpisodeRecord,
    count_chat_tokens,
    filter_clean_sft_rows,
    format_privileged_hint_prompt,
    load_configured_tokenizer,
    load_slice_b,
    load_slice_c_chat,
    messages_within_char_budget,
    trajectory_has_repetition,
)
from src.data.splits import load_split_tasks
from src.harness.protocol import (
    EOS_TOKEN,
    SYSTEM_PROMPT,
    format_tool_observation,
    tokenize_with_assistant_labels,
    validate_trajectory_messages,
)
from src.settings import (
    BASE_MODEL_ID,
    MANIFESTS_DIR,
    MAX_SEQ_LENGTH,
    MAX_TURNS,
    SFT_DATA_DIR,
    SPLITS_DIR,
)

SWE_SMITH_DATASET_ID = "Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k"
OPENTHOUGHTS_AGENT_DATASET_ID = "open-thoughts/OpenThoughts-Agent-v1-SFT"

DEFAULT_V2_SLICE_A_TARGET = 500
DEFAULT_V2_SLICE_C_HINT_TARGET = 400
DEFAULT_V2_SWE_SMITH_TARGET = 1400
DEFAULT_V2_OPENTHOUGHTS_AGENT_TARGET = 1600
DEFAULT_V2_SLICE_B_TARGET = 800
DEFAULT_V2_SLICE_B_MAX_TOKENS = 6000
DEFAULT_V2_SLICE_C_CHAT_TARGET = 500

_INSTRUCTIONS_RE = re.compile(r"\s*<instructions>.*?</instructions>\s*", re.DOTALL | re.IGNORECASE)
_BASH_BLOCK_RE = re.compile(r"```(?:bash|sh|zsh)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_RETURNCODE_RE = re.compile(r"<returncode>\s*(-?\d+)\s*</returncode>", re.IGNORECASE)
_OUTPUT_TAG_RE = re.compile(r"<output>(.*?)</output>", re.DOTALL | re.IGNORECASE)
_THOUGHT_PREFIX_RE = re.compile(r"^\s*THOUGHT:\s*", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)
_TERM_HEADER_RE = re.compile(
    r"^\s*(?:Current terminal state|New Terminal Output):\s*\n?",
    re.IGNORECASE,
)
_CONFIRM_TAIL_RE = re.compile(
    r"\s*Are you sure you want to mark the task as complete\?.*$",
    re.DOTALL | re.IGNORECASE,
)
_STRAY_TAG_RE = re.compile(
    r"</?(?:think(?:ing)?|tool_call|tool_response)>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>",
    re.IGNORECASE,
)
_INTERACTIVE_RE = re.compile(
    r"(?:[\x03\x04\x1b]|(?:^|\n|[;&|]\s*)(?:vim|vi|nano|emacs|less|top|htop)\b|\bC-[cd]\b)",
    re.IGNORECASE,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_prompt_fp(
    messages: Sequence[Mapping[str, str]],
    *,
    is_agentic: bool = False,
) -> str:
    if is_agentic:
        text = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
    else:
        user_turns = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
        text = "\n".join(user_turns)
    compact = " ".join(text.split()).lower()
    return _sha256_text(compact)


def _sanitize_text(text: str) -> str:
    return _STRAY_TAG_RE.sub("", text).strip()


def assign_split(source_group: str, dedup_key: str) -> Literal["train", "val", "test"]:
    """Assign a deterministic 85% / 7.5% / 7.5% split bucket per `(source_group, dedup_key)`."""
    digest = hashlib.sha256(f"{source_group}:{dedup_key}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 1000
    if bucket < 850:
        return "train"
    if bucket < 925:
        return "val"
    return "test"


def _format_tool_assistant(thought: str, cmd: str) -> str:
    clean_thought = _sanitize_text(thought) or "Inspecting state and executing the next step."
    payload = json.dumps({"name": "bash", "arguments": {"cmd": cmd}}, ensure_ascii=False)
    return f"<think>\n{clean_thought}\n</think>\n<tool_call>{payload}</tool_call>"


def _format_final_assistant(thought: str, summary: str) -> str:
    clean_thought = _sanitize_text(thought) or "All steps verified and ready to conclude."
    clean_summary = _sanitize_text(summary) or "Completed and verified the requested changes."
    return f"<think>\n{clean_thought}\n</think>\n{clean_summary}"


def convert_swe_smith_row(
    row: Mapping[str, Any],
    *,
    max_turns: int = MAX_TURNS,
    max_chars: int = MAX_SEQ_LENGTH * 6,
) -> dict[str, Any] | None:
    """Convert one `SWE-smith-mini_swe_agent_plus` trajectory to MiniAgent ChatML format."""
    raw_messages = row.get("messages")
    if not isinstance(raw_messages, list) or len(raw_messages) < 4:
        return None
    if not messages_within_char_budget(raw_messages, max_chars // 6, chars_per_token=6):
        return None

    idx = 0
    if str(raw_messages[0].get("role") or "").strip().lower() == "system":
        idx = 1
    if idx >= len(raw_messages):
        return None
    if str(raw_messages[idx].get("role") or "").strip().lower() != "user":
        return None

    raw_prompt = str(raw_messages[idx].get("content") or "")
    user_prompt = _sanitize_text(_INSTRUCTIONS_RE.sub("\n", raw_prompt))
    if not user_prompt or "MINI_SWE_AGENT_FINAL_OUTPUT" in user_prompt:
        return None

    converted: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    pos = idx + 1
    assistant_turns = 0
    saw_completion = False

    while pos < len(raw_messages):
        msg = raw_messages[pos]
        role = str(msg.get("role") or "").strip().lower()
        if role != "assistant":
            return None
        content = str(msg.get("content") or "").strip()
        if not content:
            return None

        blocks = _BASH_BLOCK_RE.findall(content)
        if not blocks:
            # Allow a clean prose conclusion if this is already the final turn.
            if pos != len(raw_messages) - 1 or assistant_turns == 0:
                return None
            clean_thought = _THOUGHT_PREFIX_RE.sub("", content)
            converted.append(_role_msg("assistant", _format_final_assistant(clean_thought, clean_thought)))
            assistant_turns += 1
            saw_completion = True
            break

        if len(blocks) != 1:
            return None

        first_fence = _BASH_BLOCK_RE.search(content)
        assert first_fence is not None
        pre_text = content[: first_fence.start()]
        thought = _THOUGHT_PREFIX_RE.sub("", pre_text).strip()
        cmd = blocks[0].strip()
        if not cmd or _INTERACTIVE_RE.search(cmd):
            return None

        if "MINI_SWE_AGENT_FINAL_OUTPUT" in cmd or "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in cmd:
            summary = _sanitize_text(thought) or "Implemented the fix and verified the repository changes."
            converted.append(_role_msg("assistant", _format_final_assistant(thought, summary)))
            assistant_turns += 1
            saw_completion = True
            break

        # Non-final tool call requires a following observation turn.
        if pos + 1 >= len(raw_messages):
            return None
        obs_msg = raw_messages[pos + 1]
        if str(obs_msg.get("role") or "").strip().lower() not in {"user", "tool"}:
            return None
        obs_raw = str(obs_msg.get("content") or "")
        rc_match = _RETURNCODE_RE.search(obs_raw)
        out_match = _OUTPUT_TAG_RE.search(obs_raw)
        rc = int(rc_match.group(1)) if rc_match else 0
        obs_body = (out_match.group(1) if out_match else _RETURNCODE_RE.sub("", obs_raw)).strip()

        converted.append(_role_msg("assistant", _format_tool_assistant(thought, cmd)))
        converted.append(_role_msg("tool", format_tool_observation(rc, obs_body, "")))
        assistant_turns += 1
        pos += 2
        if assistant_turns > max_turns:
            return None

    if not saw_completion or assistant_turns < 2 or assistant_turns > max_turns:
        return None
    if converted[-1]["role"] != "assistant":
        return None
    ok, _ = validate_trajectory_messages(converted, require_think=True)
    if not ok or trajectory_has_repetition(converted):
        return None

    instance_id = str(row.get("instance_id") or "").strip()
    dedup_base = instance_id or user_prompt
    return {
        "slice": "slice_a_swe",
        "is_agentic": True,
        "source": SWE_SMITH_DATASET_ID,
        "instance_id": instance_id,
        "dedup_key": _sha256_text(dedup_base),
        "turns": assistant_turns,
        "messages": converted,
    }


def _parse_terminus_assistant(content: str) -> dict[str, Any] | None:
    text = content.strip()
    fence = _JSON_FENCE_RE.match(text)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def convert_openthoughts_agent_row(
    row: Mapping[str, Any],
    *,
    max_turns: int = MAX_TURNS,
    max_chars: int = MAX_SEQ_LENGTH * 6,
) -> dict[str, Any] | None:
    """Convert one `OpenThoughts-Agent-v1-SFT` (terminus-2) trajectory to MiniAgent format."""
    raw_convs = row.get("conversations") or row.get("messages")
    if not isinstance(raw_convs, list) or len(raw_convs) < 3:
        return None

    normalized: list[tuple[str, str]] = []
    total_chars = 0
    for item in raw_convs:
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role") or item.get("from") or "").strip().lower()
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        content = str(item.get("content") or item.get("value") or "")
        if role not in {"system", "user", "assistant", "tool"} or not content.strip():
            continue
        total_chars += len(content)
        if total_chars > max_chars:
            return None
        normalized.append((role, content))

    first_user_idx = next((i for i, (r, _) in enumerate(normalized) if r == "user"), -1)
    if first_user_idx < 0:
        return None

    raw_first_user = normalized[first_user_idx][1]
    marker = "Task Description:"
    if marker in raw_first_user:
        task_text = raw_first_user.split(marker, 1)[1]
    else:
        task_text = raw_first_user
    task_text = re.split(r"\nCurrent terminal state:\s*\n", task_text, maxsplit=1)[0]
    user_prompt = _sanitize_text(task_text)
    if not user_prompt:
        return None

    converted: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    pos = first_user_idx + 1
    assistant_turns = 0
    saw_completion = False

    while pos < len(normalized):
        role, raw_content = normalized[pos]
        if role != "assistant":
            return None
        payload = _parse_terminus_assistant(raw_content)
        if payload is None:
            return None

        analysis = str(payload.get("analysis") or "").strip()
        plan = str(payload.get("plan") or "").strip()
        thought = "\n".join(part for part in (analysis, plan) if part).strip()
        task_complete = bool(payload.get("task_complete"))
        raw_cmds = payload.get("commands") or []
        if not isinstance(raw_cmds, list):
            return None

        cmd_lines: list[str] = []
        for entry in raw_cmds:
            if isinstance(entry, Mapping):
                ks = str(entry.get("keystrokes") or "")
            elif isinstance(entry, str):
                ks = entry
            else:
                return None
            if _INTERACTIVE_RE.search(ks):
                return None
            cleaned = ks.rstrip("\r\n").strip()
            if cleaned:
                cmd_lines.append(cleaned)

        cmd = "\n".join(cmd_lines).strip()
        if not cmd:
            if not task_complete:
                return None
            summary = analysis or plan or "Completed and verified the task."
            converted.append(_role_msg("assistant", _format_final_assistant(thought, summary)))
            assistant_turns += 1
            saw_completion = True
            break

        # Non-empty command requires a following observation turn.
        if pos + 1 >= len(normalized):
            return None
        obs_role, obs_raw = normalized[pos + 1]
        if obs_role not in {"user", "tool"}:
            return None
        obs_clean = _CONFIRM_TAIL_RE.sub("", _TERM_HEADER_RE.sub("", obs_raw)).strip()

        converted.append(_role_msg("assistant", _format_tool_assistant(thought, cmd)))
        converted.append(_role_msg("tool", format_tool_observation(0, obs_clean, "")))
        assistant_turns += 1
        pos += 2
        if assistant_turns > max_turns:
            return None

        # If task_complete was set alongside the final command and no extra assistant turn follows,
        # emit a concise verified conclusion turn after the final tool observation.
        if task_complete and pos >= len(normalized):
            if assistant_turns + 1 > max_turns:
                return None
            summary = analysis or plan or "Completed the requested commands and verified the final state."
            converted.append(_role_msg("assistant", _format_final_assistant(thought, summary)))
            assistant_turns += 1
            saw_completion = True
            break

    if not saw_completion or assistant_turns < 2 or assistant_turns > max_turns:
        return None
    if converted[-1]["role"] != "assistant":
        return None
    ok, _ = validate_trajectory_messages(converted, require_think=True)
    if not ok or trajectory_has_repetition(converted):
        return None

    return {
        "slice": "slice_a_terminal",
        "is_agentic": True,
        "source": OPENTHOUGHTS_AGENT_DATASET_ID,
        "dedup_key": _sha256_text(user_prompt),
        "turns": assistant_turns,
        "messages": converted,
    }


def _role_msg(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


def _extract_real_tool_error(messages: Sequence[Mapping[str, str]]) -> str:
    """Pull a concise non-zero tool observation from an episode that recovered mid-run."""
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        text = str(msg.get("content") or "")
        if text.startswith("exit_code=0\n"):
            continue
        snippet = " | ".join(line.strip() for line in text.splitlines() if line.strip())
        if snippet:
            return snippet[:280]
    return ""


def _sample_balanced_by_tier(
    by_tier: dict[str, list[EpisodeRecord]],
    target: int,
    rng: random.Random,
) -> list[EpisodeRecord]:
    selected: list[EpisodeRecord] = []
    tiers = sorted(by_tier.keys())
    if not tiers or target <= 0:
        return selected

    pools: dict[str, list[EpisodeRecord]] = {}
    for t in tiers:
        recov = [ep for ep in by_tier[t] if ep.has_error_recovery]
        clean = [ep for ep in by_tier[t] if not ep.has_error_recovery]
        rng.shuffle(recov)
        rng.shuffle(clean)
        n_recov = min(len(recov), max(1, round(len(by_tier[t]) * 0.4)))
        ordered = recov[:n_recov] + clean + recov[n_recov:]
        pools[t] = ordered

    per_tier_quota = max(1, target // len(tiers))
    for t in tiers:
        take = pools[t][:per_tier_quota]
        selected.extend(take)
        pools[t] = pools[t][len(take) :]

    leftovers = [ep for t in tiers for ep in pools[t]]
    rng.shuffle(leftovers)
    need = max(0, target - len(selected))
    selected.extend(leftovers[:need])
    return selected[:target]


def build_balanced_cached_slice_a_and_hints(
    raw_slice_a_path: Path = SFT_DATA_DIR / "slice_a_raw.jsonl",
    splits_dir: Path = SPLITS_DIR,
    *,
    slice_a_target: int = DEFAULT_V2_SLICE_A_TARGET,
    hint_target: int = DEFAULT_V2_SLICE_C_HINT_TARGET,
    max_turns: int = MAX_TURNS,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load cached `slice_a_raw.jsonl` without live LLM calls and return balanced Slice A + Hint rows."""
    if not raw_slice_a_path.is_file():
        return [], []

    tasks = load_split_tasks(splits_dir / "train_tasks.jsonl")
    tasks_by_hash = {t.task_hash_v1: t for t in tasks}

    raw_episodes: list[EpisodeRecord] = []
    with raw_slice_a_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw_episodes.append(EpisodeRecord(**json.loads(line)))

    valid_by_tier: dict[str, list[EpisodeRecord]] = defaultdict(list)
    failed_diff_by_tier: dict[str, list[str]] = defaultdict(list)
    failed_diff_by_hash: dict[str, str] = {}

    for ep in raw_episodes:
        if not ep.passed and ep.failure_diff:
            failed_diff_by_tier[ep.tier].append(ep.failure_diff)
            failed_diff_by_hash[ep.task_hash_v1] = ep.failure_diff
            continue
        if not (ep.passed and ep.finished_cleanly):
            continue
        if ep.turns_used > max_turns or trajectory_has_repetition(ep.messages):
            continue
        if validate_trajectory_messages(ep.messages, require_think=True)[0]:
            valid_by_tier[ep.tier].append(ep)

    rng = random.Random(seed)
    chosen_a = _sample_balanced_by_tier(valid_by_tier, slice_a_target, rng)
    slice_a_rows = [
        {
            "slice": "slice_a_sandbox",
            "is_agentic": True,
            "source": "miniagent/cached_sandbox_v1",
            "task_id": ep.task_id,
            "tier": ep.tier,
            "task_hash_v1": ep.task_hash_v1,
            "dedup_key": ep.task_hash_v1,
            "turns": ep.turns_used,
            "has_error_recovery": ep.has_error_recovery,
            "messages": ep.messages,
        }
        for ep in chosen_a
    ]

    # Sample Slice C Hint rows evenly across remaining valid tasks per tier (disjoint from Slice A
    # where possible, falling back cleanly if a tier is smaller than the quota).
    used_for_a = {ep.task_hash_v1 for ep in chosen_a}
    hint_pool_by_tier: dict[str, list[EpisodeRecord]] = {}
    for tier, eps in valid_by_tier.items():
        unused = [ep for ep in eps if ep.task_hash_v1 not in used_for_a and ep.task_hash_v1 in tasks_by_hash]
        used = [ep for ep in eps if ep.task_hash_v1 in used_for_a and ep.task_hash_v1 in tasks_by_hash]
        hint_pool_by_tier[tier] = unused + used

    chosen_hints = _sample_balanced_by_tier(hint_pool_by_tier, hint_target, random.Random(seed + 1))
    hint_rows: list[dict[str, Any]] = []
    for idx, ep in enumerate(chosen_hints):
        task = tasks_by_hash[ep.task_hash_v1]
        real_diff = failed_diff_by_hash.get(ep.task_hash_v1) or _extract_real_tool_error(ep.messages)
        if not real_diff and failed_diff_by_tier[ep.tier]:
            tier_diffs = failed_diff_by_tier[ep.tier]
            real_diff = tier_diffs[idx % len(tier_diffs)]
        msgs = [dict(m) for m in ep.messages]
        msgs[1] = {"role": "user", "content": format_privileged_hint_prompt(task, real_diff)}
        hint_rows.append(
            {
                "slice": "slice_c_hint",
                "is_agentic": True,
                "source": "miniagent/cached_hint_v1",
                "task_id": ep.task_id,
                "tier": ep.tier,
                "task_hash_v1": ep.task_hash_v1,
                "dedup_key": ep.task_hash_v1,
                "turns": ep.turns_used,
                "messages": msgs,
            }
        )

    return slice_a_rows, hint_rows


def load_swe_smith_rows(
    target_count: int = DEFAULT_V2_SWE_SMITH_TARGET,
    *,
    tokenizer: Any | None = None,
    max_turns: int = MAX_TURNS,
    max_length: int = MAX_SEQ_LENGTH,
    max_per_instance: int = 2,
) -> list[dict[str, Any]]:
    """Stream and convert bounded multi-turn SWE-smith trajectories."""
    from datasets import load_dataset

    ds = load_dataset(SWE_SMITH_DATASET_ID, split="train", streaming=True)
    collected: list[dict[str, Any]] = []
    instance_counts: Counter[str] = Counter()
    max_chars = max_length * 6

    for row in ds:
        converted = convert_swe_smith_row(row, max_turns=max_turns, max_chars=max_chars)
        if converted is None:
            continue
        inst_key = converted.get("instance_id") or converted["dedup_key"]
        if instance_counts[inst_key] >= max_per_instance:
            continue
        if tokenizer is not None and count_chat_tokens(tokenizer, converted["messages"]) > max_length:
            continue
        instance_counts[inst_key] += 1
        collected.append(converted)
        if len(collected) >= target_count:
            break
    return collected


def load_openthoughts_agent_rows(
    target_count: int = DEFAULT_V2_OPENTHOUGHTS_AGENT_TARGET,
    *,
    tokenizer: Any | None = None,
    max_turns: int = MAX_TURNS,
    max_length: int = MAX_SEQ_LENGTH,
) -> list[dict[str, Any]]:
    """Stream and convert bounded multi-turn OpenThoughts-Agent terminal trajectories."""
    from datasets import load_dataset

    ds = load_dataset(OPENTHOUGHTS_AGENT_DATASET_ID, split="train", streaming=True)
    collected: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    max_chars = max_length * 6

    for row in ds:
        converted = convert_openthoughts_agent_row(row, max_turns=max_turns, max_chars=max_chars)
        if converted is None:
            continue
        key = converted["dedup_key"]
        if key in seen_prompts:
            continue
        if tokenizer is not None and count_chat_tokens(tokenizer, converted["messages"]) > max_length:
            continue
        seen_prompts.add(key)
        collected.append(converted)
        if len(collected) >= target_count:
            break
    return collected


def _measure_active_assistant_tokens(tokenizer: Any, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
    active_by_slice: Counter[str] = Counter()
    row_counts: Counter[str] = Counter()
    turns_list: list[int] = []
    lengths: list[int] = []
    invalid_eos = 0

    for row in rows:
        slice_name = str(row.get("slice") or "unknown")
        msgs = row["messages"]
        encoded = tokenize_with_assistant_labels(tokenizer, msgs)
        labels = encoded["labels"]
        active = sum(1 for tok in labels if tok != -100)
        asst_turns = sum(1 for m in msgs if m["role"] == "assistant")
        if sum(1 for tok in labels if tok == eos_id) != asst_turns:
            invalid_eos += 1
        active_by_slice[slice_name] += active
        row_counts[slice_name] += 1
        turns_list.append(asst_turns)
        lengths.append(len(labels))

    total_active = sum(active_by_slice.values()) or 1
    lengths.sort()
    turns_list.sort()
    return {
        "num_rows": len(rows),
        "slice_counts": dict(sorted(row_counts.items())),
        "total_active_assistant_tokens": total_active if rows else 0,
        "active_tokens_by_slice": dict(sorted(active_by_slice.items())),
        "active_token_shares": {
            k: round(v / total_active, 4) for k, v in sorted(active_by_slice.items())
        },
        "token_lengths": {
            "min": lengths[0] if lengths else 0,
            "p50": lengths[len(lengths) // 2] if lengths else 0,
            "p95": lengths[min(len(lengths) - 1, round(0.95 * (len(lengths) - 1)))] if lengths else 0,
            "max": lengths[-1] if lengths else 0,
        },
        "assistant_turns": {
            "min": turns_list[0] if turns_list else 0,
            "p50": turns_list[len(turns_list) // 2] if turns_list else 0,
            "max": turns_list[-1] if turns_list else 0,
        },
        "invalid_eos_rows": invalid_eos,
    }


def split_and_build_sft_v2_datasets(
    rows: Iterable[dict[str, Any]],
    tokenizer: Any,
    *,
    output_dir: Path = SFT_DATA_DIR,
    manifest_path: Path = MANIFESTS_DIR / "sft_v2.json",
    max_length: int = MAX_SEQ_LENGTH,
    seed: int = 42,
) -> dict[str, Any]:
    """Gate all rows and write leak-free `agent_sft_{train,val,test}.jsonl` + `sft_v2.json`."""
    clean_rows, gate_stats = filter_clean_sft_rows(rows, tokenizer, max_length=max_length)

    split_buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    group_to_split: dict[tuple[str, str], Literal["train", "val", "test"]] = {}
    prompt_to_split: dict[str, str] = {}

    for row in clean_rows:
        source_group = "miniagent_sandbox" if str(row.get("slice")) in {"slice_a_sandbox", "slice_c_hint"} else str(row.get("source") or row.get("slice") or "other")
        row_is_agentic = bool(row.get("is_agentic", False))
        prompt_fp = _normalize_prompt_fp(row["messages"], is_agentic=row_is_agentic)
        dedup_key = str(row.get("dedup_key") or prompt_fp)

        # Keep group key and normalized prompt strictly locked to one split across all slices.
        if prompt_fp in prompt_to_split:
            chosen_split = prompt_to_split[prompt_fp]
        elif (source_group, dedup_key) in group_to_split:
            chosen_split = group_to_split[(source_group, dedup_key)]
        else:
            chosen_split = assign_split(source_group, dedup_key)

        group_to_split[(source_group, dedup_key)] = chosen_split  # type: ignore[assignment]
        prompt_to_split[prompt_fp] = chosen_split

        clean_payload: dict[str, Any] = {
            "slice": row.get("slice", "unknown"),
            "is_agentic": bool(row.get("is_agentic", False)),
            "source": row.get("source", ""),
            "turns": sum(1 for m in row["messages"] if m["role"] == "assistant"),
            "token_count": int(row["token_count"]),
            "messages": row["messages"],
        }
        for opt_key in ("task_id", "tier", "task_hash_v1", "instance_id", "has_error_recovery"):
            if row.get(opt_key) is not None and row.get(opt_key) != "":
                clean_payload[opt_key] = row[opt_key]

        split_buckets[chosen_split].append(clean_payload)

    output_dir.mkdir(parents=True, exist_ok=True)
    split_files = {
        "train": output_dir / "agent_sft_train.jsonl",
        "val": output_dir / "agent_sft_val.jsonl",
        "test": output_dir / "agent_sft_test.jsonl",
    }

    split_stats: dict[str, Any] = {}
    split_prompt_fps: dict[str, set[str]] = {}
    for offset, split_name in enumerate(("train", "val", "test")):
        bucket = split_buckets[split_name]
        random.Random(seed + offset).shuffle(bucket)
        target = split_files[split_name]
        with target.open("w", encoding="utf-8", newline="\n") as f:
            for item in bucket:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        split_stats[split_name] = _measure_active_assistant_tokens(tokenizer, bucket)
        split_prompt_fps[split_name] = {
            _normalize_prompt_fp(r["messages"], is_agentic=bool(r.get("is_agentic", False)))
            for r in bucket
        }

    manifest = {
        "version": 2,
        "max_seq_length": max_length,
        "max_turns": MAX_TURNS,
        "gate_stats": gate_stats,
        "files": {k: str(v) for k, v in split_files.items()},
        "cross_split_overlap": {
            "train_val_prompts": len(split_prompt_fps["train"] & split_prompt_fps["val"]),
            "train_test_prompts": len(split_prompt_fps["train"] & split_prompt_fps["test"]),
            "val_test_prompts": len(split_prompt_fps["val"] & split_prompt_fps["test"]),
        },
        "splits": split_stats,
        "truncated_rows": 0,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def build_sft_v2_command(
    *,
    raw_slice_a_path: Path = SFT_DATA_DIR / "slice_a_raw.jsonl",
    splits_dir: Path = SPLITS_DIR,
    output_dir: Path = SFT_DATA_DIR,
    manifest_path: Path = MANIFESTS_DIR / "sft_v2.json",
    model_id: str = BASE_MODEL_ID,
    swe_target: int = DEFAULT_V2_SWE_SMITH_TARGET,
    openthoughts_target: int = DEFAULT_V2_OPENTHOUGHTS_AGENT_TARGET,
    slice_a_target: int = DEFAULT_V2_SLICE_A_TARGET,
    hint_target: int = DEFAULT_V2_SLICE_C_HINT_TARGET,
    slice_b_target: int = DEFAULT_V2_SLICE_B_TARGET,
    slice_b_max_tokens: int = DEFAULT_V2_SLICE_B_MAX_TOKENS,
    slice_c_chat_target: int = DEFAULT_V2_SLICE_C_CHAT_TARGET,
    max_turns: int = MAX_TURNS,
    max_length: int = MAX_SEQ_LENGTH,
    seed: int = 42,
) -> dict[str, Any]:
    """Build v2 SFT `train`, `val`, and `test` datasets from HF agentic/reasoning/chat + cached sandbox."""
    tokenizer = load_configured_tokenizer(model_id)

    print("[SFT v2] Loading cached Slice A sandbox + balanced Hint rows...", flush=True)
    slice_a_rows, hint_rows = build_balanced_cached_slice_a_and_hints(
        raw_slice_a_path,
        splits_dir,
        slice_a_target=slice_a_target,
        hint_target=hint_target,
        max_turns=max_turns,
        seed=seed,
    )
    print(f"[SFT v2] Cached sandbox={len(slice_a_rows)} | hint={len(hint_rows)}", flush=True)

    print(f"[SFT v2] Streaming SWE-smith ({swe_target})...", flush=True)
    swe_rows = load_swe_smith_rows(
        swe_target, tokenizer=tokenizer, max_turns=max_turns, max_length=max_length
    )
    print(f"[SFT v2] SWE-smith collected={len(swe_rows)}", flush=True)

    print(f"[SFT v2] Streaming OpenThoughts-Agent ({openthoughts_target})...", flush=True)
    terminal_rows = load_openthoughts_agent_rows(
        openthoughts_target, tokenizer=tokenizer, max_turns=max_turns, max_length=max_length
    )
    print(f"[SFT v2] OpenThoughts-Agent collected={len(terminal_rows)}", flush=True)

    print(f"[SFT v2] Streaming Slice B math/code ({slice_b_target}, <= {slice_b_max_tokens} tok)...", flush=True)
    slice_b_rows = load_slice_b(slice_b_target, tokenizer=tokenizer, max_length=slice_b_max_tokens)
    print(f"[SFT v2] Slice B collected={len(slice_b_rows)}", flush=True)

    print(f"[SFT v2] Streaming Slice C chat ({slice_c_chat_target})...", flush=True)
    slice_c_chat_rows = load_slice_c_chat(slice_c_chat_target, tokenizer=tokenizer, max_length=4096)
    print(f"[SFT v2] Slice C chat collected={len(slice_c_chat_rows)}", flush=True)

    all_rows = slice_a_rows + hint_rows + swe_rows + terminal_rows + slice_b_rows + slice_c_chat_rows
    manifest = split_and_build_sft_v2_datasets(
        all_rows,
        tokenizer,
        output_dir=output_dir,
        manifest_path=manifest_path,
        max_length=max_length,
        seed=seed,
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return manifest
