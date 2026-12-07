# MiniAgent

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![Base Model](https://img.shields.io/badge/base-Qwen3--1.7B--Base-6f42c1.svg)](https://huggingface.co/Qwen/Qwen3-1.7B-Base)
[![uv](https://img.shields.io/badge/env-uv-261230.svg)](https://docs.astral.sh/uv/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sampath017/MiniAgent/blob/main/notebooks/phase0_base_model_playground.ipynb)

A multi-turn coding and terminal agent built from raw **`Qwen/Qwen3-1.7B-Base`** through an isolated Linux `bubblewrap` (`bwrap`) sandbox harness, Cold-Start Thinking SFT, **Self-Distilled Agentic Reinforcement Learning (SDAR)** (`arXiv:2605.15155`) on a GRPO backbone, single-shot sealed evaluation, and prefix-cached `vLLM` serving on a single 24 GB GPU.

> See [COOKBOOK.md](COOKBOOK.md) for the complete Phase 0–5 engineering playbook, hyperparameters, and decision gates.

---

## Key Design Principles

1. **Single-Tool Minimal Protocol (`bash`)**: Keeps action syntax focused (`<think>...</think>` + `<tool_call>{"name": "bash", "arguments": {"cmd": "..."}}</tool_call>`) within a hard 6-turn budget and 600-character tail-preserving output truncation.
2. **True OS & Env Isolation**: Runs rollouts inside Linux `bwrap --unshare-net --clearenv --die-with-parent` with CPU/RAM `ulimit` caps, process-group timeout kills (`10s`), and strict path-escape checks so `.env` credentials are never exposed to sandboxed commands.
3. **Deterministic Anti-Cheat Verifiers (`T1–T4`)**:
   - **T1 · File Ops**: Selective glob cleanup & CSV merging verified via exact file-tree SHA-256 / content checks.
   - **T2 · Scaffolding**: Python `src/` package layout + `pytest` + CLI smoke verification.
   - **T3 · Python Math**: Requires `solve.py` execution to regenerate `answer.txt` and match exact targets.
   - **T4 · Bug-Fix Loops**: Evaluates fixes against a **hidden** `pytest` suite outside `workdir` so weakening public tests cannot cheat.
4. **Fixing Failure-Only RL Regression**: Following the `MiniReasoner` lesson (where failure-only mining regressed easy problems on sealed test), RL batches mix **60% hard/mixed tasks** with **40% passing anchor replay** across all 4 tiers.
5. **SDAR Asymmetric Self-Distillation (`arXiv:2605.15155`)**: Uses the exact same 1.7B model under privileged verifier context `(x, c+)` as a `no_grad` self-teacher, applying a detached sigmoid gate `g_t = stop_grad(σ(β·Δ_t))` (`β = 5.0`, `λ_SDAR = 0.01`) over Top-64 + residual-tail reverse-KL on assistant tokens only.

---

## Repository Layout

```text
MiniAgent/
├── .agents/rules/miniagent.md              # Workspace rules (test scope, no local CPU LLM load, git approval)
├── .env.example                            # Template for Azure, Databricks MLflow, rclone, OpenRouter, HF
├── COOKBOOK.md                             # Full Phase 0–5 build & training playbook
├── pyproject.toml                          # uv-managed Python 3.12 env (CPU dev core + train/gpu/notebook extras)
├── scripts/
│   ├── jarvis_labs.sh                      # Fresh Ubuntu CUDA VM bootstrap (uv, tmux, bwrap, rclone, userns check)
│   └── prepare_data.sh                     # Phase 1: procedural splits, OpenRouter collector, SFT dataset builder
├── src/
│   ├── main.py                             # CLI entrypoint for splits, smoke harness, collection, & Drive sync
│   ├── settings.py                         # Presets (sft_pilot, sft_full, grpo_baseline, sdar_pilot, sdar_full, sdar_failed_only)
│   ├── data/
│   │   ├── splits.py                       # Canonical task_hash_v1 dedup -> train / val / sealed_test + manifest
│   │   └── collector.py                    # OpenRouter multi-turn harness collector, Slice B/C merger, cleaning gate
│   ├── harness/
│   │   ├── protocol.py                     # <think>, <tool_call> parser, hallucination checks, {% generation %} template
│   │   ├── sandbox.py                      # bwrap runner (--unshare-net, --clearenv, CPU/RAM/stdout caps)
│   │   └── tasks.py                        # 4-tier procedural generator, verify_fn, and canonical task_hash_v1
│   └── training/
│       └── sdar_loss.py                    # Detached sigmoid-gated reverse-KL auxiliary OPSD loss
├── tests/
│   ├── test_sandbox.py                     # Isolation, timeout kill, path escape, env scrub, tail truncation
│   ├── test_chat_template.py               # Special token IDs, parser syntax gate, -100 masking (active <|im_end|>)
│   ├── test_verifiers.py                   # Deterministic pass/fail & anti-cheat verification across T1–T4
│   ├── test_sdar_loss.py                   # Detached gate asymmetry, reverse KL, masking, failed-only support
│   ├── test_splits.py                      # Canonical task_hash_v1 disjoint splits & JSONL reconstruction
│   └── test_collector.py                   # OpenRouter rollout loop, recovery rebalancing, syntax & length gates
└── notebooks/
    └── phase0_base_model_playground.ipynb  # Evaluation/playground only (training runs strictly via scripts/)
```

> **Workflow Convention:** All dataset preparation and training (`Phase 1` data prep, `Phase 2` SFT, `Phase 3` GRPO/SDAR) run strictly via CLI scripts (`scripts/prepare_data.sh`, `scripts/train.sh`) inside `tmux`—notebooks are used strictly for the Phase 0 playground and Phase 2–4 evaluation/diagnostics.

---

## Quickstart

### 1. Local Setup (CPU / WSL2 Pre-Flight)

```bash
uv sync
uv run pytest
uv run ruff check src tests
```

> **Note:** Full `bwrap --unshare-net` sandbox integration tests target Linux / WSL2 and are automatically skipped on native Windows hosts.

### 2. Phase 0 Base Model Playground (Baseline Verified)

Verified on **NVIDIA A30** via [notebooks/phase0_base_model_playground.ipynb](notebooks/phase0_base_model_playground.ipynb) (also runs in Google Colab `T4`/`L4`/`A100`):
- **Full `Rowan/hellaswag` (`validation`, `N=10,042`)**: `acc = 48.22%`, `acc_norm = 64.96%` (`4m 08s` at `40.40 it/s`).

To install notebook dependencies locally (or on a GPU instance):

```bash
uv sync --extra notebook
```

### 3. Phase 1 Data Prep & GPU Training VM Setup

```bash
cp .env.example .env && chmod 600 .env
bash scripts/jarvis_labs.sh
uv sync --extra data --extra notebook
bash scripts/prepare_data.sh --stage tasks
bash scripts/prepare_data.sh --stage smoke_harness --limit 20
bash scripts/prepare_data.sh --stage sft_collect
```

---

## Credentials Policy

All secrets live exclusively in the untracked `.env` file (seeded from `.env.example`):

| Variable | Purpose |
| --- | --- |
| `AZURE_STORAGE_CONNECTION_STRING` | Azure Blob Storage container (`miniagent`) |
| `DATABRICKS_HOST` / `DATABRICKS_TOKEN` | Databricks MLflow tracking under `/Shared/MiniAgent` |
| `RCLONE_CONFIG_BASE64` | Headless `gdrive:MiniAgent/data` dataset/manifest cache |
| `OPENROUTER_API_KEY` | Phase 1 Slice A teacher trajectory collection |
| `HF_TOKEN` | Hugging Face Hub checkpoint push/pull |

---

## Sealed Test Scorecard (`400` Tasks, Hint-Free)

| Candidate | Run ID / Step | Strict Pass@1 | Pass@4 | Error-Recovery Rate | Avg Turns | Paired vs. SFT (`fixed / broke`) | T1 / T2 / T3 / T4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-1.7B-Base`)** | `upstream` (HellaSwag `acc=48.22%`, `acc_norm=64.96%`, `N=10,042`) | `—` | `—` | `—` | `—` | Baseline | `—` |
| **Agent Thinking SFT** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | Baseline | `TBD` |
| **GRPO Baseline (`λ=0`)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **SDAR Best (`λ=0.01, β=5`)** | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **SDAR Failed-Only** *(opt)* | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

---

## Estimated Compute Budget (24 GB L4 / A30 @ ~₹38/hr)

| Phase | Activity | Est. Compute | Est. Cost (INR) |
| --- | --- | --- | --- |
| **0** | Harness, verifiers, unit tests + HellaSwag base eval (`A30`) | ~0.1 hr (eval) | ₹0–₹5 |
| **1** | Procedural splits + OpenRouter Slice A collection | API only | ₹50–₹100 |
| **2** | Full BF16 Cold-Start SFT (`Qwen3-1.7B-Base`, 2 epochs) + Eval | 2.0–2.5 hrs | ₹75–₹95 |
| **3** | RL mining + Multi-Turn GRPO Baseline & SDAR (`G=4`, `max_turns=6`) | 8.5–12.0 hrs | ₹325–₹460 |
| **4–5** | Sealed Test Eval (`400` tasks) + `vLLM` prefix-cache benchmark | 1.5–2.0 hrs | ₹55–₹75 |
| **Total** | Raw Base → Self-Distilled Sandbox Agent | **12–16.5 hrs** | **₹505–₹735** |
