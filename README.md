# MiniAgent

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Base Model](https://img.shields.io/badge/base-Qwen3--1.7B--Base-6f42c1.svg)](https://huggingface.co/Qwen/Qwen3-1.7B-Base)
[![uv](https://img.shields.io/badge/env-uv-261230.svg)](https://docs.astral.sh/uv/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sampath017/MiniAgent/blob/main/notebooks/phase0_base_model_playground.ipynb)

An end-to-end post-training pipeline turning raw **`Qwen/Qwen3-1.7B-Base`** (`0%` tool use) into a multi-turn Linux coding & terminal agent across **Phases 0–4**: OS-isolated `bubblewrap` (`bwrap`) sandboxes, Cold-Start Thinking SFT, **60/40 Anchor-Replay Multi-Turn GRPO + SDAR** (`arXiv:2605.15155`), and single-shot `400`-task sealed evaluation.

> See [COOKBOOK.md](COOKBOOK.md) for the complete Phase 0–4 design notes, hyperparameters, and audit logs.

---

## Benchmarks (`v0.2-sft` vs. `v0.3-rl`)

* **Validation (`200` tasks, `k=8`):** `Pass@1` improved **`86.19%` $\rightarrow$ `89.56%`** (`Pass@8 = 100.0%`, `Turn Hygiene = 99.43%`), **`T2_SCAFFOLDING` jumped `+15.75 pts`** (`64.00%` $\rightarrow$ `79.75%`), and `max_turns_exceeded` timeouts dropped **`-39.1%`** (`138` $\rightarrow$ `84`).
* **Untouched Sealed Test (`400` unseen tasks, `k=4`, `1,600` rollouts/model):** Improved or held parity across **all 4 tiers** with **zero tier regressions**, plus **`50/50` coherent non-agentic chat** (`0` accidental `<tool_call>` leaks).
* **Observed Prime Compute (Phases 1–4):** **`$41.28 USD`** total (`$2.55` Phase 1 data, `$17.69` Phase 2 SFT + `k=8` gate, `$16.74` Phase 3 GRPO+SDAR RL + gate, `$4.30` Phase 4 `400`-task sealed comparison).

| Candidate | Model Ref / Step | Strict Pass@1 | Pass@4 | Error Recovery | Avg Turns | Paired vs. SFT (`fixed / broke`) | T1 / T2 / T3 / T4 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (`Qwen3-1.7B-Base`)** | Upstream (`HellaSwag`: `48.22%` acc / `64.96%` norm) | `—` | `—` | `—` | `—` | Baseline | `—` |
| **Phase 2 · Cold-Start SFT** | `v0.2-sft` (`epoch-2`) | `54.87%` | `66.00%` | `17.88%` | `7.26` | Baseline | `62.50% / 30.25% / 69.50% / 57.25%` |
| **Phase 3 · GRPO + SDAR** | `v0.3-rl` (`step-60`) | **`57.31%`** | **`67.75%`** | **`18.10%`** | **`7.24`** | **`19 / 12`** (`+7` @4; `73 / 47` `+26` @1) | **`64.75% / 36.75% / 69.50% / 58.25%`** |

---

## Core Engineering Highlights

1. **Isolated `bwrap` Sandbox & Minimal Tool Protocol**: Uses one tool (`bash` via `<think>...</think><tool_call>...</tool_call>`, `max_turns = 14`, `600`-char tail truncation) inside `bwrap --unshare-net --clearenv --die-with-parent` with process-group timeouts and host `.env` isolation.
2. **Deterministic Anti-Cheat Verifiers (`T1–T4`)**: Strict SHA-256 file checks (`T1`), package scaffolding + `pytest` (`T2`), script verification (`T3`), and **hidden grading suites** outside `workdir` (`T4`), hashed into disjoint splits (`2,500` train / `200` val / `400` sealed).
3. **Fixing Silent SFT Rollout Collapse**: Orthogonal special-token initialization + fused `8x` boundary loss + step-20 free-generation probes resolved identical Qwen3 control-token vectors (`cos = 1.0`), lifting vLLM turn hygiene from **`0%` $\rightarrow$ `99.34%`**.
4. **Preventing Failure-Only RL Regressions**: Mines `60%` hard/mixed tasks + `40%` passing anchors (`rl-mine`) and pairs Multi-Turn GRPO (`1.0x`) with gated self-teacher SDAR (`β = 5.0`, `λ = 0.01`, `KL <= 0.0059`)—requiring no second teacher model in VRAM.

---

## Repository Layout

```text
MiniAgent/
├── COOKBOOK.md                     # Full Phase 0–4 build & training notes
├── pyproject.toml                  # uv-managed Python 3.12 env (dev / train / gpu / notebook)
├── scripts/
│   ├── jarvis_labs.sh              # Linux CUDA VM bootstrap (uv, tmux, bwrap, rclone)
│   ├── prepare_data.sh             # Phase 1 splits / SFT v2 / Phase 3A rl-mine runner
│   └── train.sh                    # Phase 2 SFT, Phase 3 GRPO/SDAR, and val/test eval runner
├── src/
│   ├── main.py                     # CLI: prepare-splits, collect-sft, sft-v2, sft, eval, rl-mine, grpo, sdar
│   ├── settings.py                 # Experiment presets & repo constants
│   ├── data/                       # Canonical splits, teacher collector, HF datasets, RL miner
│   ├── harness/                    # Protocol parser/template, bwrap sandbox, T1–T4 verifiers
│   ├── training/                   # BF16 SFT (boundary weighting), GRPO+SDAR trainer, SDAR loss, cloud sync
│   └── eval/evaluator.py           # Batched vLLM evaluator, Pass@k, hygiene gate, hint probe
├── tests/                          # CPU unit tests + Linux bwrap isolation suite
└── notebooks/                      # Phase 0 base playground & SFT token/loss analysis
```

---

## Quickstart

```bash
# 1. Local CPU pre-flight & tests
uv sync
uv run pytest
uv run ruff check src tests

# 2. Data splits & RL mining (Linux CUDA VM for vLLM/bwrap phases)
cp .env.example .env && chmod 600 .env
bash scripts/prepare_data.sh --stage tasks
bash scripts/prepare_data.sh --stage sft_v2

# 3. Training & evaluation (detached in tmux)
bash scripts/train.sh sft --preset sft_full --eval-steps 15 --push-cloud
bash scripts/train.sh eval --checkpoint checkpoints/sft_full/epoch-2 --push-cloud
bash scripts/prepare_data.sh --stage rl_mine --limit 600 --k 4 --push-cloud
bash scripts/train.sh sdar --preset sdar_full --max-steps 120 --batch-prompts 6 --push-cloud
```

| Credential (`.env`) | Purpose |
| --- | --- |
| `HF_TOKEN`, `HF_REPO_ID` | Promoted checkpoints (`sampath017/MiniAgent`: `v0.2-sft`, `v0.3-rl`, `main`) |
| `AZURE_STORAGE_SAS_URL` | Versioned per-phase checkpoints, datasets, and JSON manifests (`miniagent/`) |
| `DATABRICKS_HOST` / `DATABRICKS_TOKEN` | MLflow experiment tracking under `/Shared/MiniAgent` |
| `PRIME_API_KEY` / `OPENROUTER_API_KEY` | Phase 1 trajectory collection & on-demand Prime GPU sandboxes |
| `RCLONE_CONFIG_BASE64` | Optional headless `gdrive:MiniAgent/data` dataset backup |
