---
trigger: always_on
---
# MiniAgent Workspace Rules

## Testing & Verification Policy
- Run `uv run pytest` and `uv run ruff check src tests` **only after meaningful code or behavior changes** (edits under `src/`, `tests/`, or `pyproject.toml`), not after trivial documentation, markdown, or non-functional edits.
- Re-use previously verified test results when no relevant code changed.

## Local CPU vs. GPU Compute Policy
- **Do NOT load full LLM model weights on local CPU** (never run `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base")`, full benchmark evaluations like HellaSwag/ARC, or training loops on local CPU).
- Keep local CPU work restricted to fast unit tests (`test_sandbox.py`, `test_chat_template.py`, `test_verifiers.py`, `test_sdar_loss.py`), tokenizer/template checks, and tiny synthetic configs.
- Run real model inference, notebook evaluations, Cold-Start SFT, and GRPO/SDAR training on GPU (Google Colab or Linux CUDA VM).

## Environment, Git & Security
- **Do NOT run `git commit` or `git push` unless explicitly approved by the user** (the user may inspect diffs or use `git commit --amend`). When committing, keep commit messages short and aligned with cookbook phases (`phase 0: ...`, `phase 1: ...`).
- Manage Python dependencies strictly via `uv` (`pyproject.toml` / `uv.lock`); never invoke global `pip install`.
- Keep secrets strictly in `.env` (never commit `.env`, and never forward host `.env` variables into sandboxed `bwrap` commands).
- Work directly in the Windows workspace (no WSL syncing or WSL test runs needed); run tests only on Windows when meaningful code changes require it.
