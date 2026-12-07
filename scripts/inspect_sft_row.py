"""Export full, untruncated SFT row data, ChatML text, and `-100` loss masks to a readable file.

Examples:
    uv run --no-sync python scripts/inspect_sft_row.py --split train --row 0
    uv run --no-sync python scripts/inspect_sft_row.py --split train --slice slice_a_swe --slice-index 0
    uv run --no-sync python scripts/inspect_sft_row.py --split val --match hydra.0f03eb60 --full-tokens
    uv run --no-sync python scripts/inspect_sft_row.py --split test --slice slice_c_hint --random 2 --seed 7
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.harness.protocol import (  # noqa: E402
    EOS_TOKEN,
    configure_tokenizer,
    tokenize_with_assistant_labels,
)
from src.settings import BASE_MODEL_ID, SFT_DATA_DIR  # noqa: E402


def load_offline_tokenizer(model_id: str = BASE_MODEL_ID) -> Any:
    """Load configured tokenizer from local HF cache first, falling back to Hub if needed."""
    from transformers import AutoTokenizer

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    except OSError:
        os.environ.pop("HF_HUB_OFFLINE", None)
        tok = AutoTokenizer.from_pretrained(model_id)
    return configure_tokenizer(tok)


def select_rows(
    jsonl_path: Path,
    *,
    row_indices: Sequence[int] | None = None,
    slice_name: str | None = None,
    slice_indices: Sequence[int] | None = None,
    match_text: str | None = None,
    random_count: int | None = None,
    seed: int = 42,
) -> list[tuple[int, dict[str, Any]]]:
    """Select matching `(global_row_index, record)` entries from a JSONL split file."""
    all_indexed: list[tuple[int, dict[str, Any]]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        idx = 0
        for line in f:
            if not line.strip():
                continue
            all_indexed.append((idx, json.loads(line)))
            idx += 1

    if row_indices:
        picked: list[tuple[int, dict[str, Any]]] = []
        for r_idx in row_indices:
            if r_idx < 0 or r_idx >= len(all_indexed):
                raise IndexError(f"Row index {r_idx} out of bounds [0, {len(all_indexed) - 1}] in '{jsonl_path}'.")
            picked.append(all_indexed[r_idx])
        return picked

    pool = all_indexed
    if slice_name:
        pool = [(i, r) for i, r in pool if r.get("slice") == slice_name]
        if not pool:
            available = sorted({str(r.get("slice")) for _, r in all_indexed})
            raise ValueError(f"No rows found for slice={slice_name!r}. Available: {available}")

    if match_text:
        needle = match_text.lower()
        matched: list[tuple[int, dict[str, Any]]] = []
        for i, r in pool:
            haystack = " ".join(
                [
                    str(r.get("instance_id") or ""),
                    str(r.get("task_id") or ""),
                    str(r.get("task_hash_v1") or ""),
                    str(r.get("source") or ""),
                    *(str(m.get("content") or "") for m in r.get("messages", [])[:2]),
                ]
            ).lower()
            if needle in haystack:
                matched.append((i, r))
        if not matched:
            raise ValueError(f"No rows matched --match {match_text!r} (slice={slice_name!r}).")
        pool = matched

    if random_count is not None:
        rng = random.Random(seed)
        k = min(max(1, random_count), len(pool))
        chosen = rng.sample(pool, k)
        return sorted(chosen, key=lambda pair: pair[0])

    if slice_indices:
        picked = []
        for s_idx in slice_indices:
            if s_idx < 0 or s_idx >= len(pool):
                raise IndexError(f"Filtered index {s_idx} out of bounds [0, {len(pool) - 1}] (slice={slice_name!r}).")
            picked.append(pool[s_idx])
        return picked

    return [pool[0]]


def _safe_fence(text: str) -> str:
    """Choose a markdown fence longer than any backtick run inside `text`."""
    runs = [len(m.group(0)) for m in re.finditer(r"`+", text)]
    width = max([3, *(r + 1 for r in runs)])
    return "`" * width


def format_row_markdown(
    row_index: int,
    record: dict[str, Any],
    *,
    split_name: str,
    tokenizer: Any | None = None,
    include_full_tokens: bool = False,
) -> str:
    """Render one complete untruncated SFT trajectory + optional exact token/mask dump."""
    meta = {k: v for k, v in record.items() if k != "messages"}
    messages: list[dict[str, str]] = list(record.get("messages") or [])

    lines: list[str] = [
        f"# Row Inspection: `{split_name}` row `{row_index}` (`{record.get('slice', 'unknown')}`)",
        "",
        "## 1. Metadata",
        "```json",
        json.dumps({"split": split_name, "row_index": row_index, **meta, "num_messages": len(messages)}, indent=2),
        "```",
        "",
    ]

    if tokenizer is not None:
        enc = tokenize_with_assistant_labels(tokenizer, messages)
        ids = enc["input_ids"]
        labels = enc["labels"]
        eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)
        active = sum(1 for x in labels if x != -100)
        masked = sum(1 for x in labels if x == -100)
        active_eos = sum(1 for x in labels if x == eos_id)
        asst_turns = sum(1 for m in messages if m.get("role") == "assistant")

        lines.extend(
            [
                "## 2. Tokenization & Assistant-Only Loss Summary",
                f"- **Total ChatML tokens**: `{len(ids):,}`",
                f"- **Active supervised tokens (`label != -100`)**: `{active:,}` (`{100.0 * active / max(len(ids), 1):.1f}%`)",
                f"- **Masked prompt/tool tokens (`label == -100`)**: `{masked:,}` (`{100.0 * masked / max(len(ids), 1):.1f}%`)",
                f"- **Active `<|im_end|>` EOS targets (`id={eos_id}`)**: `{active_eos}` / `{asst_turns}` assistant turns",
                "",
                "| `msg_idx` | `role` | `chars` | `delta_tokens` | `active_tokens` | `masked_-100_tokens` |",
                "| ---: | :--- | ---: | ---: | ---: | ---: |",
            ]
        )

        prev_len = 0
        for idx in range(len(messages)):
            sub = tokenize_with_assistant_labels(tokenizer, messages[: idx + 1])
            d_ids = sub["input_ids"][prev_len:]
            d_lbl = sub["labels"][prev_len:]
            prev_len = len(sub["input_ids"])
            act_i = sum(1 for x in d_lbl if x != -100)
            msk_i = sum(1 for x in d_lbl if x == -100)
            lines.append(
                f"| {idx} | `{messages[idx]['role']}` | {len(messages[idx]['content']):,} | {len(d_ids):,} | {act_i:,} | {msk_i:,} |"
            )
        lines.append("")

    lines.append("## 3. Full Untruncated Messages (`messages[0..N-1]`)")
    lines.append("")
    for idx, msg in enumerate(messages):
        content = str(msg.get("content") or "")
        fence = _safe_fence(content)
        lines.extend(
            [
                f"### `messages[{idx}]` — role: `{msg.get('role')}` ({len(content):,} chars)",
                f"{fence}text",
                content,
                fence,
                "",
            ]
        )

    if tokenizer is not None:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        fence = _safe_fence(rendered)
        lines.extend(
            [
                "## 4. Exact Full ChatML String Fed to Model",
                f"{fence}text",
                rendered,
                fence,
                "",
            ]
        )

        # Always show turn transition boundaries + optionally every single token.
        lines.append("## 5. Shifted Loss Mask Alignment (`input_ids[t] -> shift_label = labels[t+1]`)")
        lines.append("")
        lines.append("| `pos t` | `token_id` | `decoded_piece` | `mask_at_t` | `label_at_t` | `shift_label (target t+1)` |")
        lines.append("| ---: | ---: | :--- | :---: | ---: | ---: |")
        masks = enc["assistant_masks"]
        for t in range(len(ids)):
            is_boundary = (
                t < 4
                or t >= len(ids) - 4
                or (t > 0 and masks[t] != masks[t - 1])
                or (t + 1 < len(ids) and masks[t] != masks[t + 1])
            )
            if include_full_tokens or is_boundary:
                piece = repr(tokenizer.decode([ids[t]]))
                nxt = str(labels[t + 1]) if t + 1 < len(labels) else "END"
                lines.append(f"| {t} | {ids[t]} | `{piece}` | {masks[t]} | {labels[t]} | {nxt} |")
        lines.append("")

    return "\n".join(lines)


def export_sft_inspection(
    *,
    split_name: str = "train",
    jsonl_path: Path | None = None,
    row_indices: Sequence[int] | None = None,
    slice_name: str | None = None,
    slice_indices: Sequence[int] | None = None,
    match_text: str | None = None,
    random_count: int | None = None,
    seed: int = 42,
    output_path: Path | None = None,
    tokenizer: Any | None = None,
    skip_tokenizer: bool = False,
    include_full_tokens: bool = False,
) -> Path:
    """Select one or more rows, render full untruncated details, and write them to a file."""
    target_jsonl = jsonl_path or (SFT_DATA_DIR / f"agent_sft_{split_name}.jsonl")
    if not target_jsonl.is_file():
        raise FileNotFoundError(f"Dataset file not found: '{target_jsonl}'")

    selected = select_rows(
        target_jsonl,
        row_indices=row_indices,
        slice_name=slice_name,
        slice_indices=slice_indices,
        match_text=match_text,
        random_count=random_count,
        seed=seed,
    )

    tok = None if skip_tokenizer else (tokenizer or load_offline_tokenizer())
    sections = [
        format_row_markdown(
            idx,
            rec,
            split_name=split_name,
            tokenizer=tok,
            include_full_tokens=include_full_tokens,
        )
        for idx, rec in selected
    ]

    if output_path is None:
        tag_parts = [split_name]
        if slice_name:
            tag_parts.append(slice_name)
        tag_parts.append(f"rows_{'_'.join(str(i) for i, _ in selected[:4])}")
        output_path = PROJECT_ROOT / "outputs" / f"inspect_{'_'.join(tag_parts)}.md"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n---\n\n".join(sections), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export full untruncated SFT trajectory inspection file.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--file", default=None, help="Optional custom JSONL path overriding --split.")
    parser.add_argument("--row", type=int, nargs="+", default=None, help="0-based JSONL line index(es).")
    parser.add_argument("--slice", default=None, help="Filter by slice name (e.g. slice_a_swe, slice_c_hint).")
    parser.add_argument("--slice-index", type=int, nargs="+", default=None, help="Index(es) after --slice/--match.")
    parser.add_argument("--match", default=None, help="Substring match in instance_id, task_id, source, or prompt.")
    parser.add_argument("--random", type=int, default=None, help="Sample N random matching rows.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-tokens", action="store_true", help="Include every single token in Section 5 table.")
    parser.add_argument("--skip-tokenizer", action="store_true", help="Skip tokenizer/mask analysis (text dump only).")
    parser.add_argument("--out", default=None, help="Output file path (default under outputs/).")
    args = parser.parse_args()

    out_file = export_sft_inspection(
        split_name=args.split,
        jsonl_path=Path(args.file) if args.file else None,
        row_indices=args.row,
        slice_name=args.slice,
        slice_indices=args.slice_index,
        match_text=args.match,
        random_count=args.random,
        seed=args.seed,
        output_path=Path(args.out) if args.out else None,
        skip_tokenizer=args.skip_tokenizer,
        include_full_tokens=args.full_tokens,
    )
    print(f"Wrote untruncated inspection report -> {out_file} ({out_file.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
