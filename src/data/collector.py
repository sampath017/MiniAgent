"""Phase 1 trajectory collection, OpenRouter teacher runner, Slice B/C builders, and SFT cleaning gate."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Self

import httpx

from src.harness.protocol import (
    SYSTEM_PROMPT,
    configure_tokenizer,
    format_tool_observation,
    parse_assistant_turn,
    validate_trajectory_messages,
)
from src.harness.sandbox import SandboxRunner
from src.harness.tasks import TaskSpec, VerificationResult
from src.settings import (
    BASE_MODEL_ID,
    DEFAULT_RECOVERY_TARGET_RATIO,
    DEFAULT_SLICE_A_TARGET,
    DEFAULT_SLICE_B_TARGET,
    DEFAULT_SLICE_C_CHAT_TARGET,
    DEFAULT_SLICE_C_HINT_TARGET,
    DEFAULT_TEACHER_BASE_URL,
    DEFAULT_TEACHER_MODEL,
    MANIFESTS_DIR,
    MAX_OUTPUT_CHARS,
    MAX_SEQ_LENGTH,
    MAX_TURNS,
    SFT_DATA_DIR,
    TEACHER_MODEL_PRICING_PER_M,
    load_env,
)

TurnFn = Callable[[list[dict[str, str]]], str]

PRIVILEGED_HINT_HEADER = "[Privileged Hint / Verifier Diff]"


class FatalTeacherAPIError(RuntimeError):
    """Non-retryable OpenRouter API error (invalid model ID, auth failure, insufficient credit)."""


@dataclass(slots=True)
class EpisodeRecord:
    task_id: str
    tier: str
    task_hash_v1: str
    messages: list[dict[str, str]]
    passed: bool
    failure_diff: str
    turns_used: int
    has_error_recovery: bool
    finished_cleanly: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_THINK_OPEN_RE = re.compile(r"<think(?:ing)?>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think(?:ing)?>", re.IGNORECASE)


def normalize_teacher_response(message: dict[str, Any]) -> str:
    """Merge OpenRouter `reasoning` / `tool_calls` payloads into MiniAgent `<think>` + `<tool_call>` syntax."""
    content = str(message.get("content") or "").strip()
    reasoning = str(message.get("reasoning") or message.get("reasoning_content") or "").strip()

    if reasoning:
        # Some OpenRouter Qwen providers emit </think> or </thinking> plus the tool_call inside `reasoning`.
        close_parts = _THINK_CLOSE_RE.split(reasoning, maxsplit=1)
        if len(close_parts) == 2:
            reasoning = close_parts[0]
            leaked_after = _THINK_OPEN_RE.sub("", _THINK_CLOSE_RE.sub("", close_parts[1])).strip()
            if leaked_after:
                content = f"{leaked_after}\n{content}".strip() if content else leaked_after
        elif not content and "<tool_call>" in reasoning:
            tc_idx = reasoning.find("<tool_call>")
            leaked_after = reasoning[tc_idx:].strip()
            reasoning = reasoning[:tc_idx]
            content = leaked_after

        reasoning = _THINK_OPEN_RE.sub("", _THINK_CLOSE_RE.sub("", reasoning)).strip()

    # Normalize stray </thinking> or missing opening <think> when providers place tags inside `content`.
    if "</thinking>" in content or "</think>" in content:
        content = content.replace("<thinking>", "<think>").replace("</thinking>", "</think>")
        if reasoning and content.lstrip().startswith("</think>"):
            content = content.lstrip()[len("</think>") :].strip()
        elif not reasoning and "<think>" not in content and "</think>" in content:
            content = f"<think>\n{content}".strip()

    # Normalize leaked Qwen3 XML tool call if any OpenRouter provider fails to convert it
    xml_cmd = _extract_qwen_xml_cmd(content)
    if xml_cmd is not None:
        tc_json = json.dumps({"name": "bash", "arguments": {"cmd": xml_cmd}}, ensure_ascii=False)
        content = re.sub(
            r"<tool_call>\s*<function=bash>.*?</tool_call>",
            lambda _m: f"<tool_call>{tc_json}</tool_call>",
            content,
            count=1,
            flags=re.DOTALL,
        )

    # Translate OpenAI-style tool_calls if a provider returns structured calls instead of raw tags
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls and "<tool_call>" not in content:
        first_call = tool_calls[0]
        if isinstance(first_call, dict):
            fn = first_call.get("function", {})
            if isinstance(fn, dict) and fn.get("name") == "bash":
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except (json.JSONDecodeError, TypeError):
                    parsed_args = {}
                cmd = parsed_args.get("cmd")
                if isinstance(cmd, str):
                    preamble = _THINK_OPEN_RE.sub("", _THINK_CLOSE_RE.sub("", content)).strip()
                    if preamble:
                        reasoning = f"{reasoning}\n{preamble}".strip() if reasoning else preamble
                    tc_json = json.dumps({"name": "bash", "arguments": {"cmd": cmd}}, ensure_ascii=False)
                    content = f"<tool_call>{tc_json}</tool_call>"

    if "<think>" not in content:
        if reasoning:
            return f"<think>\n{reasoning}\n</think>\n{content}".strip()
        if content:
            return f"<think>\n</think>\n{content}".strip()
    return content


_BASH_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Run a bash shell command inside the isolated Linux workspace. "
                "Batch related file inspection or setup commands into one call when convenient."
            ),
            "parameters": {
                "type": "object",
                "properties": {"cmd": {"type": "string", "description": "Shell command to execute"}},
                "required": ["cmd"],
            },
        },
    }
]

_TOOLS_SYSTEM_PROMPT = (
    "You operate inside an isolated, offline Linux workspace (`python` and `pytest` are pre-installed; "
    "run tests with `python -m pytest`). Your current working directory is already the task workspace (not `/testbed`); "
    "always use relative paths (never `/workspace/...`) inside scripts and source files.\n"
    "You have at most 5 `bash` tool calls total (Turn 6 MUST be a final text reply with NO tool call).\n"
    "Be efficient: write multi-file packages in a SINGLE `bash` command using heredocs, inspect repo + run failing tests together, "
    "verify once, and then reply concisely with your final answer (no tool call)."
)


def _extract_qwen_xml_cmd(text: str) -> str | None:
    """Recover command if a provider leaks `<function=bash><parameter=cmd>...</parameter></function>` XML."""
    match = re.search(
        r"<tool_call>\s*<function=bash>\s*<parameter=cmd>(.*?)</parameter>\s*</function>\s*</tool_call>",
        text,
        re.DOTALL,
    )
    return match.group(1).strip() if match else None


def format_messages_for_openrouter(
    messages: Sequence[dict[str, str]],
    *,
    use_tools: bool = False,
) -> list[dict[str, Any]]:
    """Map MiniAgent messages for OpenRouter (`tools` schema or `<tool_response>` fallback)."""
    if not use_tools:
        wire_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "tool":
                wire_messages.append({"role": "user", "content": f"<tool_response>\n{content}\n</tool_response>"})
            else:
                wire_messages.append({"role": role, "content": content})
        return wire_messages

    tool_wire: list[dict[str, Any]] = []
    tc_counter = 0
    last_tool_call_id: str | None = None
    for idx, msg in enumerate(messages):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if idx == 0 and role == "system":
            tool_wire.append({"role": "system", "content": _TOOLS_SYSTEM_PROMPT})
        elif role == "assistant":
            parsed = parse_assistant_turn(content, require_think=False)
            if not parsed.is_final and parsed.cmd is not None:
                tc_counter += 1
                last_tool_call_id = f"call_{tc_counter}"
                asst_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": last_tool_call_id,
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"cmd": parsed.cmd}, ensure_ascii=False),
                            },
                        }
                    ],
                }
                if parsed.think_content.strip():
                    asst_msg["reasoning"] = parsed.think_content.strip()
                tool_wire.append(asst_msg)
            else:
                clean_text = (parsed.final_answer or content).strip()
                tool_wire.append({"role": "assistant", "content": clean_text})
        elif role == "tool":
            tool_wire.append(
                {
                    "role": "tool",
                    "tool_call_id": last_tool_call_id or "call_0",
                    "content": content,
                }
            )
        else:
            tool_wire.append({"role": role, "content": content})
    return tool_wire


class OpenRouterClient:
    """Thread-safe OpenAI-compatible teacher client (Prime Intellect default, OpenRouter supported)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_TEACHER_MODEL,
        base_url: str | None = None,
        timeout_sec: float = 120.0,
        max_retries: int = 6,
        temperature: float = 0.6,
        max_tokens: int = 3072,
        reasoning_effort: str | None = "high",
        use_tools: bool = True,
    ) -> None:
        env = load_env()
        resolved_base = (
            base_url
            or env.get("TEACHER_BASE_URL")
            or os.environ.get("TEACHER_BASE_URL")
            or DEFAULT_TEACHER_BASE_URL
        ).strip().rstrip("/")
        is_prime = "pinference.ai" in resolved_base or "primeintellect.ai" in resolved_base
        if api_key:
            resolved_key = api_key.strip()
        elif is_prime:
            resolved_key = (
                env.get("PRIME_INTELLECT_API_KEY")
                or os.environ.get("PRIME_INTELLECT_API_KEY")
                or env.get("PRIME_API_KEY")
                or os.environ.get("PRIME_API_KEY", "")
            ).strip()
            if not resolved_key:
                raise RuntimeError("PRIME_INTELLECT_API_KEY (or PRIME_API_KEY) is required in `.env` or environment.")
        else:
            resolved_key = (env.get("OPENROUTER_API_KEY") or os.environ.get("OPENROUTER_API_KEY", "")).strip()
            if not resolved_key:
                raise RuntimeError("OPENROUTER_API_KEY is required in `.env` or environment.")

        self.model = model
        self.base_url = resolved_base
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.use_tools = use_tools
        self._client = httpx.Client(
            timeout=timeout_sec,
            headers={
                "Authorization": f"Bearer {resolved_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/sampath017/MiniAgent",
                "X-Title": "MiniAgent",
            },
        )
        self._usage_lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_cost_usd = 0.0

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def generate_turn(self, messages: Sequence[dict[str, str]]) -> str:
        """Request one assistant turn from OpenRouter with retries on transient errors."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": format_messages_for_openrouter(messages, use_tools=self.use_tools),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.use_tools:
            payload["tools"] = _BASH_TOOL_SCHEMA
            asst_turns = sum(1 for m in messages if m.get("role") == "assistant")
            if asst_turns >= MAX_TURNS - 1 and payload["messages"]:
                last_msg = dict(payload["messages"][-1])
                last_msg["content"] = (
                    f"{last_msg.get('content', '')}\n\n"
                    f"[System Note: Final turn ({MAX_TURNS}/{MAX_TURNS}). Do NOT call bash; reply with your concise final answer.]"
                ).strip()
                payload["messages"] = [*payload["messages"][:-1], last_msg]
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        url = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(url, json=payload)
                if resp.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        f"Transient status {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                if 400 <= resp.status_code < 500:
                    raise FatalTeacherAPIError(
                        f"OpenRouter fatal {resp.status_code} for model '{self.model}': {resp.text[:300]}"
                    )
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, dict) and data.get("error"):
                    err = data["error"]
                    err_code = err.get("code") if isinstance(err, dict) else None
                    err_msg = str(err.get("message") if isinstance(err, dict) else err)
                    if err_code in {429, 500, 502, 503, 504} or "rate" in err_msg.lower():
                        raise httpx.HTTPStatusError(
                            f"Transient OpenRouter error {err_code}: {err_msg[:200]}",
                            request=resp.request,
                            response=resp,
                        )
                    if isinstance(err_code, int) and 400 <= err_code < 500:
                        raise FatalTeacherAPIError(
                            f"OpenRouter fatal {err_code} for model '{self.model}': {err_msg[:300]}"
                        )
                    raise httpx.HTTPStatusError(
                        f"OpenRouter error response: {err_msg[:200]}",
                        request=resp.request,
                        response=resp,
                    )
                usage = data.get("usage") or {}
                in_toks = int(usage.get("prompt_tokens") or 0)
                out_toks = int(usage.get("completion_tokens") or 0)
                with self._usage_lock:
                    self.prompt_tokens += in_toks
                    self.completion_tokens += out_toks
                    if usage.get("cost") is not None:
                        self.total_cost_usd += float(usage["cost"])
                    elif self.model in TEACHER_MODEL_PRICING_PER_M:
                        in_pm, out_pm = TEACHER_MODEL_PRICING_PER_M[self.model]
                        self.total_cost_usd += (in_toks * in_pm + out_toks * out_pm) / 1_000_000.0

                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"OpenRouter returned empty choices: {data}")
                message = choices[0].get("message") or {}
                normalized = normalize_teacher_response(message)
                parsed_check = parse_assistant_turn(normalized, require_think=True)
                if (
                    (not str(message.get("content") or "").strip() and not message.get("tool_calls"))
                    or parsed_check.error == "empty_final_answer"
                ):
                    if attempt < min(2, self.max_retries):
                        raise httpx.TransportError(f"Empty assistant payload from provider for '{self.model}'")
                    if not str(message.get("content") or "").strip() and not message.get("tool_calls"):
                        raise RuntimeError(f"Empty assistant payload from provider for '{self.model}'")
                return normalized
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(30.0, 2.0 * (2**attempt)) + random.uniform(0.25, 1.5))

        raise RuntimeError(f"OpenRouter request failed after retries: {last_err}") from last_err


def run_episode(
    task: TaskSpec,
    turn_fn: TurnFn,
    sandbox: SandboxRunner,
    *,
    max_turns: int = MAX_TURNS,
    prompt_override: str | None = None,
) -> EpisodeRecord:
    """Run one multi-turn agent rollout inside an isolated `SandboxRunner` workspace."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt_override or task.prompt},
    ]

    saw_nonzero_exit = False
    finished_cleanly = False
    turns_used = 0
    episode_error: str | None = None

    with sandbox.workspace_session(prefix=f"ma_{task.task_id}_") as workdir:
        task.setup_fn(workdir)

        for _ in range(max_turns):
            turns_used += 1
            try:
                reply = turn_fn(messages)
            except FatalTeacherAPIError:
                raise
            except (RuntimeError, httpx.HTTPError, OSError, ValueError) as exc:
                episode_error = f"teacher_error:{type(exc).__name__}:{exc}"
                break

            messages.append({"role": "assistant", "content": reply})
            parsed = parse_assistant_turn(reply, require_think=True)
            if not parsed.is_valid:
                episode_error = f"syntax_error:{parsed.error}"
                break

            if parsed.is_final:
                finished_cleanly = True
                break

            assert parsed.cmd is not None
            res = sandbox.run(parsed.cmd, workdir=workdir)
            if res.exit_code != 0 or res.timed_out:
                saw_nonzero_exit = True
            messages.append(
                {
                    "role": "tool",
                    "content": format_tool_observation(res.exit_code, res.stdout, res.stderr),
                }
            )
        else:
            episode_error = "max_turns_exceeded"

        try:
            ver = task.verify_fn(workdir)
        except (subprocess.TimeoutExpired, OSError, RuntimeError, ValueError) as exc:
            ver = VerificationResult(
                passed=False,
                failure_diff=f"verifier_error:{type(exc).__name__}:{exc}",
            )

    passed = bool(ver.passed and finished_cleanly and episode_error is None)
    return EpisodeRecord(
        task_id=task.task_id,
        tier=task.tier.value,
        task_hash_v1=task.task_hash_v1,
        messages=messages,
        passed=passed,
        failure_diff=ver.failure_diff,
        turns_used=turns_used,
        has_error_recovery=bool(passed and saw_nonzero_exit),
        finished_cleanly=finished_cleanly,
        error=episode_error,
    )


def has_repetition_loop(text: str, *, line_repeats: int = 4, ngram_len: int = 64, ngram_repeats: int = 5) -> bool:
    """Detect degenerate consecutive line loops or repeated long substrings."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 24]
    consecutive = 1
    for idx in range(1, len(lines)):
        if lines[idx] == lines[idx - 1]:
            consecutive += 1
            if consecutive >= line_repeats:
                return True
        else:
            consecutive = 1

    if len(text) >= ngram_len * ngram_repeats:
        counts: Counter[str] = Counter()
        step = max(8, ngram_len // 4)
        for pos in range(0, len(text) - ngram_len + 1, step):
            chunk = text[pos : pos + ngram_len]
            if chunk.strip():
                counts[chunk] += 1
                if counts[chunk] >= ngram_repeats:
                    return True
    return False


def trajectory_has_repetition(messages: Sequence[dict[str, str]]) -> bool:
    """Return True if any assistant turn in `messages` exhibits a repetition loop."""
    return any(
        has_repetition_loop(msg.get("content", ""))
        for msg in messages
        if msg.get("role") == "assistant"
    )


def messages_within_char_budget(
    messages: Sequence[Mapping[str, Any]],
    max_length: int,
    *,
    chars_per_token: int = 6,
) -> bool:
    """Fast pre-check before tokenization to skip traces well above `max_length`."""
    budget = max(1, max_length) * max(1, chars_per_token)
    total_chars = 0
    for msg in messages:
        total_chars += len(str(msg.get("content") or ""))
        if total_chars > budget:
            return False
    return True


def count_chat_tokens(tokenizer: Any, messages: Sequence[dict[str, str]]) -> int:
    """Count exact tokens using the configured MiniAgent ChatML template."""
    ids = tokenizer.apply_chat_template(
        list(messages),
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
    )
    if isinstance(ids, Mapping):
        ids = ids["input_ids"]
    return len(ids)


def filter_clean_sft_rows(
    rows: Iterable[dict[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = MAX_SEQ_LENGTH,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Apply drop-never-truncate length gate, repetition gate, and agent syntax gate."""
    kept: list[dict[str, Any]] = []
    stats = {
        "input": 0,
        "dropped_length": 0,
        "dropped_syntax": 0,
        "dropped_repetition": 0,
        "kept": 0,
    }

    for row in rows:
        stats["input"] += 1
        messages = row.get("messages") or []
        if not messages:
            stats["dropped_syntax"] += 1
            continue

        is_agentic = bool(row.get("is_agentic", False)) or any(m.get("role") == "tool" for m in messages)
        if is_agentic:
            ok, _ = validate_trajectory_messages(messages, require_think=True)
            if not ok:
                stats["dropped_syntax"] += 1
                continue
        else:
            # Ensure even single-turn / general chat traces never hallucinate tool tags
            has_hallucination = any(
                ("<|im_start|>tool" in m.get("content", "") or "<tool_response>" in m.get("content", ""))
                for m in messages
                if m.get("role") == "assistant"
            )
            if has_hallucination:
                stats["dropped_syntax"] += 1
                continue

        if trajectory_has_repetition(messages):
            stats["dropped_repetition"] += 1
            continue

        n_tokens = count_chat_tokens(tokenizer, messages)
        if n_tokens > max_length:
            stats["dropped_length"] += 1
            continue

        kept.append({**row, "token_count": n_tokens})
        stats["kept"] += 1

    return kept, stats


def rebalance_slice_a(
    episodes: Sequence[EpisodeRecord],
    *,
    target_count: int = DEFAULT_SLICE_A_TARGET,
    target_recovery_ratio: float = DEFAULT_RECOVERY_TARGET_RATIO,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Keep verified Slice A episodes targeting ~35% genuine error-recovery traces."""
    rng = random.Random(seed)
    valid = [
        ep
        for ep in episodes
        if ep.passed and validate_trajectory_messages(ep.messages, require_think=True)[0]
    ]
    recovery = [ep for ep in valid if ep.has_error_recovery]
    clean = [ep for ep in valid if not ep.has_error_recovery]
    rng.shuffle(recovery)
    rng.shuffle(clean)

    if len(valid) <= target_count:
        selected = recovery + clean
    else:
        want_recovery = min(len(recovery), round(target_count * target_recovery_ratio))
        want_clean = min(len(clean), target_count - want_recovery)
        selected = recovery[:want_recovery] + clean[:want_clean]
        if len(selected) < target_count:
            extra_rec = recovery[want_recovery : want_recovery + (target_count - len(selected))]
            selected.extend(extra_rec)

    rng.shuffle(selected)
    return [
        {
            "slice": "slice_a_sandbox",
            "is_agentic": True,
            "task_id": ep.task_id,
            "tier": ep.tier,
            "task_hash_v1": ep.task_hash_v1,
            "turns_used": ep.turns_used,
            "has_error_recovery": ep.has_error_recovery,
            "messages": ep.messages,
        }
        for ep in selected
    ]


def collect_slice_a(
    tasks: Sequence[TaskSpec],
    turn_fn: TurnFn,
    sandbox: SandboxRunner,
    *,
    raw_output_path: Path = SFT_DATA_DIR / "slice_a_raw.jsonl",
    concurrency: int = 8,
    max_turns: int = MAX_TURNS,
) -> list[EpisodeRecord]:
    """Collect multi-turn sandbox rollouts in parallel with JSONL resume by `task_hash_v1`."""
    existing_by_hash: dict[str, EpisodeRecord] = {}
    if raw_output_path.exists():
        with raw_output_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                rec = EpisodeRecord(**d)
                # Retry tasks that previously failed only from transient API/worker errors
                if rec.error and rec.error.startswith(("teacher_error:", "worker_error:")):
                    continue
                existing_by_hash[rec.task_hash_v1] = rec

    pending = [t for t in tasks if t.task_hash_v1 not in existing_by_hash]
    if not pending:
        return [existing_by_hash[t.task_hash_v1] for t in tasks if t.task_hash_v1 in existing_by_hash]

    raw_output_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    total_target = len(tasks)
    done_count = len(existing_by_hash)
    passed_count = sum(1 for r in existing_by_hash.values() if r.passed)
    recovery_count = sum(1 for r in existing_by_hash.values() if r.has_error_recovery)

    with (
        raw_output_path.open("a", encoding="utf-8", newline="\n") as out_f,
        ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool,
    ):
        futures = {
            pool.submit(run_episode, task, turn_fn, sandbox, max_turns=max_turns): task
            for task in pending
        }
        for idx, fut in enumerate(as_completed(futures), start=1):
            task = futures[fut]
            try:
                rec = fut.result()
            except FatalTeacherAPIError:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            except (subprocess.TimeoutExpired, OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
                rec = EpisodeRecord(
                    task_id=task.task_id,
                    tier=task.tier.value,
                    task_hash_v1=task.task_hash_v1,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": task.prompt},
                    ],
                    passed=False,
                    failure_diff="",
                    turns_used=0,
                    has_error_recovery=False,
                    finished_cleanly=False,
                    error=f"worker_error:{type(exc).__name__}:{exc}",
                )

            existing_by_hash[rec.task_hash_v1] = rec
            done_count += 1
            if rec.passed:
                passed_count += 1
            if rec.has_error_recovery:
                recovery_count += 1
            with write_lock:
                out_f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
                out_f.flush()

            if idx % 20 == 0 or idx == len(pending):
                rate = (passed_count / max(done_count, 1)) * 100.0
                print(
                    f"[Slice A] {done_count}/{total_target} | passed={passed_count} ({rate:.1f}%) | recovery={recovery_count}",
                    flush=True,
                )

    return [existing_by_hash[t.task_hash_v1] for t in tasks if t.task_hash_v1 in existing_by_hash]


def format_privileged_hint_prompt(task: TaskSpec, failure_diff: str = "") -> str:
    """Format a user prompt containing the privileged context block for Slice C training."""
    diff_line = f"Observed Verifier Diff: {failure_diff}\n" if failure_diff else ""
    return (
        f"{task.prompt}\n\n"
        f"{PRIVILEGED_HINT_HEADER}\n"
        f"{diff_line}"
        f"Reference Hint: {task.reference_hint}"
    )


def build_slice_c_hints(
    tasks: Sequence[TaskSpec],
    raw_episodes: Sequence[EpisodeRecord],
    *,
    turn_fn: TurnFn | None = None,
    sandbox: SandboxRunner | None = None,
    target_count: int = DEFAULT_SLICE_C_HINT_TARGET,
    concurrency: int = 8,
) -> list[dict[str, Any]]:
    """Build hint-conditioned trajectories so the SFT model attends to `(x, c+)` in Phase 3 SDAR."""
    tasks_by_hash = {t.task_hash_v1: t for t in tasks}
    hint_rows: list[dict[str, Any]] = []

    # 1. Prioritize rescuing failed Slice A tasks using teacher + privileged hint (when turn_fn provided)
    failed_eps = [ep for ep in raw_episodes if not ep.passed and ep.task_hash_v1 in tasks_by_hash]
    if turn_fn is not None and sandbox is not None and failed_eps:
        rescue_candidates = failed_eps[:target_count]
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futures = {
                pool.submit(
                    run_episode,
                    tasks_by_hash[ep.task_hash_v1],
                    turn_fn,
                    sandbox,
                    prompt_override=format_privileged_hint_prompt(
                        tasks_by_hash[ep.task_hash_v1], ep.failure_diff
                    ),
                ): ep
                for ep in rescue_candidates
            }
            for fut in as_completed(futures):
                try:
                    rec = fut.result()
                except FatalTeacherAPIError:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                except (subprocess.TimeoutExpired, OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
                    print(f"[Slice C Hint] Skipping failed worker: {type(exc).__name__}: {exc}", flush=True)
                    continue
                if rec.passed and validate_trajectory_messages(rec.messages, require_think=True)[0]:
                    hint_rows.append(
                        {
                            "slice": "slice_c_hint",
                            "is_agentic": True,
                            "task_id": rec.task_id,
                            "tier": rec.tier,
                            "task_hash_v1": rec.task_hash_v1,
                            "messages": rec.messages,
                        }
                    )

    # 2. Top up to `target_count` from verified Slice A traces paired with privileged hint blocks
    if len(hint_rows) < target_count:
        used_hashes = {r["task_hash_v1"] for r in hint_rows}
        for ep in raw_episodes:
            if len(hint_rows) >= target_count:
                break
            if not ep.passed or ep.task_hash_v1 in used_hashes or ep.task_hash_v1 not in tasks_by_hash:
                continue
            task = tasks_by_hash[ep.task_hash_v1]
            msgs = [dict(m) for m in ep.messages]
            msgs[1] = {
                "role": "user",
                "content": format_privileged_hint_prompt(task, f"Initial state failed check ({task.tier.value})."),
            }
            hint_rows.append(
                {
                    "slice": "slice_c_hint",
                    "is_agentic": True,
                    "task_id": ep.task_id,
                    "tier": ep.tier,
                    "task_hash_v1": ep.task_hash_v1,
                    "messages": msgs,
                }
            )
            used_hashes.add(ep.task_hash_v1)

    return hint_rows[:target_count]


def _extract_openr1_row(row: dict[str, Any]) -> dict[str, Any] | None:
    problem = str(row.get("problem") or "").strip()
    generations = row.get("generations") or []
    math_ok = row.get("correctness_math_verify") or []
    complete = row.get("is_reasoning_complete") or []
    if not problem or not generations:
        return None

    chosen = None
    for idx, gen in enumerate(generations):
        is_ok = bool(math_ok[idx]) if idx < len(math_ok) else True
        is_done = bool(complete[idx]) if idx < len(complete) else True
        if is_ok and is_done and isinstance(gen, str) and "<think>" in gen and "</think>" in gen:
            chosen = gen.strip()
            break
    if not chosen:
        return None
    return {
        "slice": "slice_b_math_code",
        "is_agentic": False,
        "source": "open-r1/OpenR1-Math-220k",
        "messages": [
            {"role": "user", "content": problem},
            {"role": "assistant", "content": chosen},
        ],
    }


def _extract_conversational_row(row: dict[str, Any], *, slice_name: str, source: str) -> dict[str, Any] | None:
    raw_msgs = row.get("messages") or row.get("conversations") or []
    normalized: list[dict[str, str]] = []
    for msg in raw_msgs:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "").strip().lower()
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        content = str(msg.get("content") or msg.get("value") or "").strip()
        if role in {"system", "user", "assistant"} and content:
            normalized.append({"role": role, "content": content})

    if not normalized or not any(m["role"] == "assistant" for m in normalized):
        return None
    if slice_name == "slice_b_math_code":
        last_asst = next((m["content"] for m in reversed(normalized) if m["role"] == "assistant"), "")
        if "<think>" not in last_asst or "</think>" not in last_asst:
            return None
    return {
        "slice": slice_name,
        "is_agentic": False,
        "source": source,
        "messages": normalized,
    }


def load_slice_b(
    target_count: int = DEFAULT_SLICE_B_TARGET,
    *,
    tokenizer: Any | None = None,
    max_length: int = MAX_SEQ_LENGTH,
) -> list[dict[str, Any]]:
    """Stream verified single-turn reasoning traces from OpenR1-Math and OpenThoughts3."""
    from datasets import load_dataset

    half = target_count // 2
    collected: list[dict[str, Any]] = []

    def _keep(row_dict: dict[str, Any] | None) -> bool:
        if row_dict is None or trajectory_has_repetition(row_dict["messages"]):
            return False
        if not messages_within_char_budget(row_dict["messages"], max_length):
            return False
        return not (
            tokenizer is not None and count_chat_tokens(tokenizer, row_dict["messages"]) > max_length
        )

    ds_math = load_dataset("open-r1/OpenR1-Math-220k", split="train", streaming=True)
    for row in ds_math:
        candidate = _extract_openr1_row(row)
        if _keep(candidate):
            assert candidate is not None
            collected.append(candidate)
            if len(collected) >= half:
                break

    ds_thoughts = load_dataset("open-thoughts/OpenThoughts3-1.2M", split="train", streaming=True)
    for row in ds_thoughts:
        candidate = _extract_conversational_row(
            row, slice_name="slice_b_math_code", source="open-thoughts/OpenThoughts3-1.2M"
        )
        if _keep(candidate):
            assert candidate is not None
            collected.append(candidate)
            if len(collected) >= target_count:
                break

    return collected


def load_slice_c_chat(
    target_count: int = DEFAULT_SLICE_C_CHAT_TARGET,
    *,
    tokenizer: Any | None = None,
    max_length: int = MAX_SEQ_LENGTH,
) -> list[dict[str, Any]]:
    """Stream short general instruction turns from SmolTalk."""
    from datasets import load_dataset

    ds_chat = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True)
    collected: list[dict[str, Any]] = []
    for row in ds_chat:
        candidate = _extract_conversational_row(
            row, slice_name="slice_c_chat", source="HuggingFaceTB/smoltalk"
        )
        if candidate is None or trajectory_has_repetition(candidate["messages"]):
            continue
        if not messages_within_char_budget(candidate["messages"], max_length):
            continue
        if tokenizer is not None and count_chat_tokens(tokenizer, candidate["messages"]) > max_length:
            continue
        collected.append(candidate)
        if len(collected) >= target_count:
            break
    return collected


def _quantile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, round(q * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def build_sft_dataset(
    slice_a_rows: Sequence[dict[str, Any]],
    slice_b_rows: Sequence[dict[str, Any]],
    slice_c_rows: Sequence[dict[str, Any]],
    tokenizer: Any,
    *,
    output_path: Path = SFT_DATA_DIR / "agent_sft_v1.jsonl",
    manifest_path: Path = MANIFESTS_DIR / "sft_v1.json",
    max_length: int = MAX_SEQ_LENGTH,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge Slice A/B/C through the strict SFT hygiene gate and write JSONL + manifest."""
    combined = list(slice_a_rows) + list(slice_b_rows) + list(slice_c_rows)
    clean_rows, gate_stats = filter_clean_sft_rows(combined, tokenizer, max_length=max_length)

    rng = random.Random(seed)
    rng.shuffle(clean_rows)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in clean_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    lengths = sorted(int(r["token_count"]) for r in clean_rows)
    slice_counts = dict(sorted(Counter(r.get("slice", "unknown") for r in clean_rows).items()))
    a_kept = [r for r in clean_rows if r.get("slice") == "slice_a_sandbox"]
    recovery_rate = (
        sum(1 for r in a_kept if r.get("has_error_recovery")) / len(a_kept)
        if a_kept
        else 0.0
    )

    manifest = {
        "version": 1,
        "output_path": str(output_path),
        "max_length": max_length,
        "gate_stats": gate_stats,
        "slice_counts": slice_counts,
        "slice_a_error_recovery_rate": round(recovery_rate, 4),
        "token_lengths": {
            "min": lengths[0] if lengths else 0,
            "p50": _quantile(lengths, 0.50),
            "p95": _quantile(lengths, 0.95),
            "max": lengths[-1] if lengths else 0,
        },
        "truncated_rows": 0,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return manifest


def load_configured_tokenizer(model_id: str = BASE_MODEL_ID) -> Any:
    """Load and configure the MiniAgent tokenizer (without loading model weights)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    return configure_tokenizer(tok)


def truncate_summary(text: str) -> str:
    return text if len(text) <= MAX_OUTPUT_CHARS else text[:MAX_OUTPUT_CHARS] + "..."
