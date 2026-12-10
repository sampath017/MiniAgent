# MiniAgent (SDAR) Full Build Cookbook & Training Plan

A complete end-to-end engineering playbook for **MiniAgent**—building a multi-turn coding and terminal agent from raw **`Qwen/Qwen3-1.7B-Base`** through an isolated Linux sandbox harness, base-model benchmarking, multi-turn Cold-Start Thinking SFT, **Self-Distilled Agentic Reinforcement Learning (SDAR)** on a GRPO backbone, and single-shot sealed evaluation across `400` unseen tasks (**Phases 0–4**).

---

## Phase 0 · Setup, Sandbox Harness & Base Model Playground (`HellaSwag`)

### 0.1 Credentials (`.env`-Only Configuration)

Keep all secrets strictly in the untracked project-root `.env` file (seeded from `.env.example`; never commit `.env`):

| Variable | Purpose | Notes |
| --- | --- | --- |
| `AZURE_STORAGE_CONNECTION_STRING` | Azure Blob Storage container (`miniagent`) | Container-scoped SAS (`sp=rwdl`, HTTPS only, no leading `?`) |
| `DATABRICKS_HOST` | Databricks workspace URL | `https://<workspace>.cloud.databricks.com` |
| `DATABRICKS_TOKEN` | MLflow tracking token | Write permissions under `/Shared/MiniAgent` |
| `RCLONE_CONFIG_BASE64` | Headless Google Drive authorization | Base64 of `rclone.conf` for caching datasets/manifests under `gdrive:MiniAgent/data` |
| `PRIME_INTELLECT_API_KEY` | Teacher trajectory generation (Phase 1) | Primary Serverless Inference key (`https://api.pinference.ai/api/v1`) for Slice A & C rollouts |
| `OPENROUTER_API_KEY` | Teacher trajectory generation (optional fallback) | Alternate gateway when passing `--teacher-base-url https://openrouter.ai/api/v1` |
| `HF_TOKEN` | Hugging Face Hub push/pull | Saves merged SFT/SDAR checkpoints so GPU VMs can be deleted immediately after runs |

### 0.2 Repository Layout (Build Locally Before Training)

```text
MiniAgent/
├── COOKBOOK.md
├── README.md
├── .env.example
├── .python-version                  # Pins Python 3.12 for uv
├── pyproject.toml                   # uv-managed Python 3.12 env (CPU dev core + Linux GPU train/gpu/notebook extras)
├── scripts/
│   ├── jarvis_labs.sh               # Fresh VM bootstrap (uv, tmux, bwrap, rclone, userns check)
│   ├── prepare_data.sh              # Phase 1–3A: procedural splits, collector, SFT v2, rl-mine
│   └── train.sh                     # Phase 2–4 detached tmux runner (sft | grpo | sdar | eval | status | logs | stop)
├── src/
│   ├── __init__.py
│   ├── main.py                      # CLI entrypoint (prepare-splits, sft-v2, sft, eval, rl-mine, grpo, sdar)
│   ├── settings.py                  # Presets (sft_pilot, sft_full, grpo_baseline, sdar_pilot, sdar_full, sdar_failed_only)
│   ├── harness/
│   │   ├── sandbox.py               # Isolated bwrap bash runner (--clearenv, --unshare-net, CPU/RAM/stdout caps)
│   │   ├── protocol.py              # <think>, <tool_call>, parser, hallucination checks, & Qwen3 {% generation %} template
│   │   └── tasks.py                 # 4-tier procedural task generator + deterministic verify(workdir) & task_hash_v1
│   ├── data/
│   │   ├── splits.py                # Canonical hash dedup (task_hash_v1) -> train / val / sealed_test
│   │   ├── collector.py             # Runs teacher/student rollouts inside harness & filters verify() == True
│   │   ├── hf_agents.py             # Hugging Face multi-turn & thinking trace builders for SFT v2
│   │   └── rl_miner.py              # Phase 3A: mines 60% hard/mixed + 40% passing anchors with split isolation
│   ├── training/
│   │   ├── artifacts.py             # MLflow tracking + phase-versioned HuggingFace / Azure Blob sync
│   │   ├── sft.py                   # Phase 2: Full BF16 SFT with assistant_only_loss=True & boundary loss boost
│   │   ├── rl.py                    # Phase 3B: Multi-turn rollout loop + GRPO + SDAR trainer + vLLM LoRA hot-swap
│   │   └── sdar_loss.py             # Phase 3: Detached sigmoid-gated reverse-KL auxiliary OPSD loss (arXiv:2605.15155)
│   └── eval/
│       └── evaluator.py             # Hint-free Pass@1/Pass@4/Pass@8, error-recovery rate, privileged-hint jump
├── tests/
│   ├── test_sandbox.py              # Isolation, timeout kill, path escape block, stdout truncation, env scrub
│   ├── test_chat_template.py        # Verifies -100 masking on system/user/tool and active loss on assistant+<|im_end|>
│   ├── test_verifiers.py            # Deterministic pass/fail & failure-diff hints across all 4 task tiers
│   ├── test_sdar_loss.py            # Verifies detached sigmoid gate asymmetry (Δ>0 boost, Δ<0 attenuate) & grad flow
│   ├── test_splits.py               # Canonical task_hash_v1 disjoint splits & JSONL reconstruction
│   └── test_collector.py            # OpenRouter rollout loop, recovery rebalancing, syntax & length gates
└── notebooks/
    ├── phase0_base_model_playground.ipynb  # Phase 0: raw auto-completion, chat/protocol probes, & full HellaSwag eval
    ├── phase2_sft_evaluation.ipynb         # Phase 2: format hygiene, Pass@1/8 spread, & SDAR privileged-hint jump test
    ├── phase3_sdar_rl.ipynb                # Phase 3: GRPO vs. SDAR curves, entropy, gate stats, paired fixed/broke on val
    └── phase4_final_release.ipynb          # Phase 4: single-shot sealed test evaluation (hint-free internalization)
```

> **Execution Rule:** All dataset generation (`scripts/prepare_data.sh`) and training (`scripts/train.sh` for SFT, GRPO, and SDAR) run strictly via Python/shell CLI scripts in `tmux`—never inside notebooks. Notebooks are reserved strictly for the Phase 0 playground and Phase 2–4 evaluation/diagnostics.

### 0.3 Provision a GPU VM (JarvisLabs / Prime Intellect Ubuntu CUDA)

Recommended hardware: **NVIDIA A100 (40/80 GB) / H100 / RTX PRO 6000** (for full `16,384` sequence length in Phases 2–4), or **NVIDIA L4 / A30 (24 GB)** for smaller sequences and evaluation. Build and unit-test locally on CPU first (`uv sync` without CUDA-only wheels); use the GPU VM for the Phase 0 benchmark and Phases 2–4 training and evaluation.

```bash
# On a fresh Linux CUDA VM: installs git/curl/nvtop/tmux/bubblewrap/rclone, clones repo, syncs Python 3.12 via uv
curl -fsSLo /tmp/jarvis_labs.sh https://raw.githubusercontent.com/sampath017/MiniAgent/main/scripts/jarvis_labs.sh
bash /tmp/jarvis_labs.sh
uv sync --extra train --extra gpu --extra notebook
```

Copy `.env` (`chmod 600`, LF line endings) and re-run `bash scripts/jarvis_labs.sh` to auto-configure `gdrive:` in `rclone`.

> **Ubuntu 24.04 `bwrap` check:** Ubuntu 24.04 restricts unprivileged user namespaces via AppArmor (`kernel.apparmor_restrict_unprivileged_userns=1`), which can block `bwrap --unshare-net` inside non-root shells. Verify `bwrap --ro-bind / / --unshare-net true` during `jarvis_labs.sh` before running Phase 1/3 rollouts.

### 0.4 Pre-Flight Sanity Checks (Run Locally at \$0)

```bash
uv run pytest
uv run ruff check src tests
```

Note for Windows hosts: OS-level `bwrap --unshare-net` integration checks target Linux/WSL2 and are skipped automatically when `bwrap` is unavailable on Windows, while path-containment, timeout/process-group killing, env scrubbing, and tail-truncation unit tests run everywhere.

Confirm:

* `Qwen/Qwen3-1.7B-Base` special tokens (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<|im_start|>`, `<|im_end|>`) each map to **1 single token ID** (requires `transformers>=4.51.0`).
* `labels == -100` on every `system`, `user`, and `tool` token; active loss only on `assistant` tokens + `<|im_end|>` (`{% generation %}...<|im_end|>{% endgeneration %}`).
* Parallel rollouts run in disjoint temp/bubblewrap directories (`bwrap --unshare-net --clearenv --die-with-parent`) with `timeout=10s`, process-group kill on timeout, and `stdout/stderr` truncated to `≤ 600` chars (keeping the **tail** of Python tracebacks).
* `sdar_loss.py` unit test confirms `g_t.requires_grad == False` (detached gate), `g_t > 0.5` for $\Delta_t > 0$, `g_t < 0.5` for $\Delta_t < 0$, non-negative Top-$K$+tail or full-vocab reverse-KL divergence, and zero-gradient masking on non-assistant tokens.

### 0.5 Minimal Agent Protocol, Verifiable Tasks & Base Model Playground (`notebooks/phase0_base_model_playground.ipynb`)

Keep the tool surface to **1 tool (`bash`)** plus a plain final response so a 1.7B model never wastes capacity on complex JSON schemas (`src/harness/protocol.py`):

```text
<|im_start|>system
You operate inside an isolated Linux workspace. Think inside <think>...</think> before each step.
To run a shell command, emit:
<tool_call>{"name": "bash", "arguments": {"cmd": "..."}}</tool_call>
When all requirements are verified, reply concisely with your final answer (no tool call).<|im_end|>
```

* **Hard loop budget:** `max_turns = 6` per episode.
* **Observation formatting:** Always wrap tool outputs as `<|im_start|>tool\nexit_code=<rc>\nstdout:\n<...>\nstderr:\n<...><|im_end|>`.
* **Security invariant:** Never inject `.env` variables into sandboxed `bash` processes; launch `bwrap` with `--clearenv` and an explicit minimal environment (`PATH`, `HOME=/workspace`, `LANG=C.UTF-8`).
* **Four procedural verifiable task tiers (`src/harness/tasks.py`):**

| Tier | Task Family | Deterministic `verify_fn(workdir)` | Privileged Context (`c+`) for SDAR Teacher |
| --- | --- | --- | --- |
| **T1 · File Ops** | Delete matching globs while keeping exclusions, move/rename nested trees, merge CSV/JSON files | Exact file tree + SHA-256 / content equality | Actual vs. expected file-tree diff + missing/extra files |
| **T2 · Scaffolding** | Create a Python package (`src/`, `tests/`, `pyproject.toml`, CLI entrypoint) with passing starter tests | Required paths + `pytest` exit `0` + CLI smoke run | Missing files/imports + raw `pytest` failure tail |
| **T3 · Python Math** | Multi-step combinatorics, number theory, matrix/CSV stats solved by writing `solve.py` & running it to produce `answer.txt` | Verifies `solve.py` exists, executes cleanly, and `answer.txt` matches exact expected value | Exact numeric target + script mismatch note |
| **T4 · Bug-Fix Loops** | Seed workspace with a broken multi-file Python repo & visible failing unit tests; diagnose and fix until green | Runs **hidden** grading `pytest` suite (held outside `workdir` until verify time) so deleting tests cannot cheat (`exit_code == 0`) | Failed assertion tracebacks + concise root-cause hint |

* **Base Model Playground & HellaSwag Baseline (`notebooks/phase0_base_model_playground.ipynb`):**
  * Tests raw `Qwen/Qwen3-1.7B-Base` prefix auto-completion, pre-SFT ChatML / `<tool_call>` syntax gaps, and full-split academic evaluation.
  * **Verified Baseline on NVIDIA A30 (`Rowan/hellaswag` `validation`, `N=10,042`):** **`acc = 48.22%`**, **`acc_norm = 64.96%`** (`4m 08s` at `40.40 it/s`).

---

## Phase 1 · Data Preparation (`scripts/prepare_data.sh`)

### 1.1 Leakage-Free Canonical Splits (`src/data/splits.py`)

* Hash each canonical task specification (`task_hash_v1`, computed from tier + canonical normalized problem parameters, independent of temp directory paths or prompt phrasing variants) **before** splitting into three strictly disjoint sets under `data/splits/`:
  * `data/splits/train_tasks.jsonl` (`2,500` tasks, `625` per tier) — used for Phase 1 SFT collection and Phase 3 RL/SDAR.
  * `data/splits/val_tasks.jsonl` (`200` tasks, `50` per tier) — used for Phase 2 SFT promotion and Phase 3 RL checkpoint selection.
  * `data/splits/sealed_test.jsonl` (`400` tasks, `100` per tier, including unseen template combinations) — **never touched until Phase 4**.
* Record SHA-256 checksums in `data/manifests/tasks_v1.json` and cache to `gdrive:MiniAgent/data/`.

### 1.2 Zero-Cost Harness Validation & Cold-Start SFT Dataset (`src/data/collector.py`)

Before running full collection, validate 20 sample tasks through the harness (`bash scripts/prepare_data.sh --stage smoke_harness --limit 20`) to catch parser bugs, quoting edge cases, and verifier false negatives.

Then generate and inspect clean multi-turn trajectories (**`$2.55 USD`** Prime Inference spend for `v2` `16K` data prep):

| Slice | Share | Count | Construction & Hygiene Rules |
| --- | --- | --- | --- |
| **Slice A · Diverse HF Agentic + Sandbox Traces** | 65% | `~3,100` | Real multi-turn CLI & GitHub bugfix trajectories from `open-thoughts/OpenThoughts-Agent-v1-SFT` + `Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k` (`<= 14` turns, `<= 16,384` tokens), blended with balanced cached sandbox & `[Privileged Hint / Verifier Diff]` trajectories (`T1–T4`). |
| **Slice B · Single-Turn Math/Code Thinking** | 25% | `~800–1,000` | Filter verified `<think>...</think>` reasoning traces from `open-r1/OpenR1-Math-220k` / `open-thoughts/OpenThoughts3-1.2M` (`<= 6,000` tokens, zero repetition loops). |
| **Slice C · General Chat** | 10% | `~440` | Short general multi-turn instruction turns (`HuggingFaceTB/smoltalk`), partitioned cleanly into separate `agent_sft_train.jsonl`, `agent_sft_val.jsonl`, and `agent_sft_test.jsonl` files. |

**Strict Cleaning Invariants:**

* **Drop, never truncate:** Discard any trajectory exceeding `16,384` tokens (`MAX_TURNS = 14`) so `</think>` and `<|im_end|>` are never sliced off.
* **Syntax gate:** Reject any trace containing malformed `<tool_call>` JSON or assistant-hallucinated `tool` turns (`<|im_start|>tool`, `<tool_response>`).

```bash
bash scripts/prepare_data.sh --stage tasks          # Generates train/val/sealed_test + data/manifests/tasks_v1.json
bash scripts/prepare_data.sh --stage sft_v2         # Builds 16K diverse agent_sft_{train,val,test}.jsonl + sft_v2.json
bash scripts/prepare_data.sh --stage drive_push     # Syncs data/splits, data/sft, data/manifests -> gdrive:MiniAgent/data/
```

---

## Phase 2 · Cold-Start Agentic Thinking SFT (`Qwen/Qwen3-1.7B-Base`)

### 2.1 Hyperparameters (`PRESETS["sft_full"]` in `src/settings.py`)

* **Base Model:** `Qwen/Qwen3-1.7B-Base` (`28L`, GQA `16/8`, `vocab_size = 151,936`, native `32,768` context)
* **Tokenizer Config:** `eos_token = "<|im_end|>"`, `pad_token = "<|endoftext|>"`, Jinja chat template with `{% generation %}...<|im_end|>{% endgeneration %}` wrapping every `assistant` turn + `<|im_end|>`
* **Method:** Full **BF16 SFT** (`optim="adamw_8bit"`, `gradient_checkpointing=True`, `use_liger_kernel=True`, `packing=True`, `assistant_only_loss=True`)
* **Schedule:** `max_length = 16384`, effective `batch_size = 32` (`bs=1, grad_accum=32`), `lr = 2e-5` cosine decay with `5%` warmup, `num_train_epochs = 2`, `logging_steps = 1` (**save both Epoch 1 and Epoch 2 checkpoints**; pass `--eval-steps 15` on 60-step runs for mid-epoch validation alongside epoch ends)
* **Budget:** ~`3 hrs` on A100 40 GB or ~`5.75 hrs` on A30 24 GB

```bash
# Quick 50-step dry run to verify VRAM, loss masking, and MLflow logging
bash scripts/train.sh sft --preset sft_pilot

# Full 2-epoch SFT run detached in tmux (with mid-epoch validation every 15 steps)
bash scripts/train.sh sft --preset sft_full --eval-steps 15 --push-cloud

# Phase 2 Promotion Gate CLI (Pass@1 vs Pass@8, hygiene, and Privileged-Hint Jump)
bash scripts/train.sh eval --checkpoint checkpoints/sft_full/epoch-2
```

### 2.2 Phase 2 Promotion Gate (`notebooks/phase2_sft_evaluation.ipynb`)

Evaluate both **Epoch 1** and **Epoch 2** on `data/splits/val_tasks.jsonl` (`200` tasks) using thinking-mode sampling (`temperature=0.6`, `top_p=0.95`, `top_k=20` — avoid greedy decoding for Qwen3 thinking traces):

1. **Format & Stop Hygiene (`> 95%`):** Valid `<think>...</think>`, parseable `<tool_call>` JSON, clean `<|im_end|>` termination without hallucinating tool outputs.
2. **Healthy `Pass@1` vs. `Pass@8` Spread:** Target moderate `Pass@1` (`25%–55%`) with a clear `Pass@8` gap (`+20%` or higher). If Epoch 2 collapsed `Pass@8` toward `Pass@1` (entropy over-sharpening), promote **Epoch 1** into Phase 3.
3. **Privileged-Hint Jump (Mandatory SDAR Pre-Check):** Re-run failed `val` tasks with `(failure_diff + reference_hint)` injected into the prompt. Accuracy must jump sharply (e.g., **2x–3x**). If the model ignores hints, add `500` hint-conditioned traces to Slice C and run `0.5` extra epochs before spending RL compute.
4. **Sync & Snapshot:** Store all phase epochs/checkpoints + manifests in Azure Blob (`miniagent/<phase>/<epoch|final>/`), and promote **only the single winning final checkpoint** per phase to the single HuggingFace Hub repo `sampath017/MiniAgent` using Git branches/tags (e.g. `phase-2-sft` / `v0.2-sft` + `main`), logging frozen pre-RL baseline metrics in Databricks MLflow (`/Shared/MiniAgent`).

---

## Phase 3 · Multi-Turn GRPO + SDAR Self-Distillation (`src/training/sdar_loss.py`)

### 3.1 Mixed Hard + Anchor RL Dataset (Preventing MiniReasoner Regression)

In `MiniReasoner`, pure failure-only mining (`1,198` failures) let GRPO hit `1.0000` train reward yet slightly regress easy problems on sealed test (`fixed=56, broke=68`) because passing problems were absent from the RL batch. Fix this structurally from day one:

1. Sample `4–8` rollouts per task on `data/splits/train_tasks.jsonl` using your promoted Phase 2 SFT checkpoint (verified at `k=4` across `600` weighted tasks + pilot for **`$2.98 USD`** on `A100_80GB`).
2. Partition into:
   * **Hard/Mixed bucket (`60%` of each RL batch):** Tasks solved `1–4` out of `8` times (maximum GRPO reward variance) plus `0/8` tasks that succeed under the privileged teacher (where SDAR's dense token guidance rescues zero-reward GRPO groups).
   * **Passing anchor replay (`40%` of each RL batch):** Tasks solved `5–8` out of `8` times across all 4 tiers, anchoring clean 1-step behavior and preventing over-decomposition.

```bash
bash scripts/prepare_data.sh --stage rl_mine --sft-checkpoint <PHASE2_CKPT>
```

### 3.2 Dual-Branch Single-Model SDAR Architecture (`arXiv:2605.15155`)

SDAR keeps **GRPO as the primary optimization backbone** and treats **On-Policy Self-Distillation (OPSD)** as a **detached, sigmoid-gated auxiliary loss** using the exact same 1.7B weights—no external teacher model in VRAM:

1. **Multi-Turn Rollout (Student $\pi_\theta$, KV cache ON via vLLM):**
   * Sample $G = 4$ multi-turn trajectories per prompt (`max_turns = 14`, `max_turn_tokens = 768`).
   * Execute each `<tool_call>` inside its isolated sandbox; append truncated `tool` output; stop on final answer or `max_turns`.
   * On a single 24 GB GPU, run vLLM in sleep/colocated mode (`gpu_memory_utilization <= 0.40`) during rollouts and wake/offload cleanly before policy backward passes.

2. **Deterministic Outcome Verifier (GRPO Backbone):**
   * Binary task score: `verify_fn(workdir) -> {0.0, 1.0}`.
   * Timeout penalty: `-0.05` if `max_turns` exceeded without finishing; `0.0` formatting hacks (no loose partial rewards that invite reward hacking).
   * Compute group-normalized advantages $A_i$ across the $G=4$ trajectories and standard clipped GRPO loss $\mathcal{L}_{\text{GRPO}}$ over **assistant tokens only** (mask all `system`, `user`, and `tool` observation tokens).

3. **Privileged Self-Teacher Pass ($\pi_T$, `torch.no_grad()`, KV cache OFF):**
   * Construct the privileged prompt $(x, c^+)$ by injecting the verifier's `failure_diff` + `reference_hint` into the context while keeping the student's exact generated trajectory tokens $y$ and tool observations intact.
   * Run one frozen/EMA forward pass to obtain teacher log-probabilities $\log \pi_T(y_t \mid x, c^+, y_{<t})$ on every assistant token.
   * For reverse-KL inside 24 GB VRAM, use **Top-$K$ ($K=64$) student support + residual tail mass bucket** (strictly non-negative, differentiates cleanly through student probabilities over $S_K \cup \{\text{tail}\}$ without transferring `[B, L, 151936]` teacher logits) or chunked full-vocab reverse-KL. Avoid naive single-sample $\log \pi_\theta(y_t) - \log \pi_T(y_t)$ differentiation, whose expected gradient vanishes/misfires without a full-support or score-function term.

4. **SDAR Asymmetric Detached Sigmoid Gate:**

$$\Delta_t = \log \pi_T(y_t \mid x, c^+, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$

$$g_t = \text{stop\_grad}\!\left(\sigma(\beta \cdot \Delta_t)\right), \quad \beta = 5.0$$

* **Positive-gap tokens ($\Delta_t > 0$):** Teacher endorses a token the student under-weighted $\rightarrow$ $g_t > 0.5$ strengthens distillation.
* **Negative-gap tokens ($\Delta_t < 0$):** Teacher rejects a student token $\rightarrow$ $g_t < 0.5$ softly attenuates the rejection to prevent compounding multi-turn drift from imperfect hints.

5. **Combined Objective (Reverse-KL):**

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{GRPO}} + \lambda_{\text{SDAR}} \cdot \frac{1}{\vert{}M_{\text{asst}}\vert{}} \sum_{t \in M_{\text{asst}}} g_t \, \mathcal{D}_{\text{rev-KL}}\!\left(\pi_\theta(\cdot \mid x, y_{<t}) \,\Vert{}\, \pi_T(\cdot \mid x, c^+, y_{<t})\right)$$

* Default hyperparameters: **`λ_SDAR = 0.01`**, **`β = 5.0`**, KL anchor `kl_coef = 0.02`, LoRA `r=32` (`1.99%` of combined parameters, keeping frozen base accessible via `disable_adapter()` with zero duplicate model VRAM), `120` optimizer steps (**`$12.36 USD`** actual training run + **`$1.40 USD`** `val` gate on `A100_80GB`).

### 3.3 Controlled Ablation Runs (`scripts/train.sh`)

Run the pilot first, then execute a clean head-to-head comparison from the **exact same Phase 2 SFT checkpoint** and identical `train` seed:

```bash
# 1. 20-step smoke test (check VRAM, sandbox throughput, gate distribution, no NaNs)
bash scripts/train.sh sdar --preset sdar_pilot

# 2. Control Baseline: Pure Multi-Turn GRPO (lambda_sdar = 0.0)
bash scripts/train.sh grpo --preset grpo_baseline

# 3. Main Run: GRPO + SDAR (lambda_sdar = 0.01, beta = 5.0, reverse-KL)
bash scripts/train.sh sdar --preset sdar_full

# 4. Optional Bonus Ablation: Failed-Only SDAR Masking (apply gate only when reward <= 0)
bash scripts/train.sh sdar --preset sdar_failed_only
```

### 3.4 Metrics Logged Every 10 Steps (`notebooks/phase3_sdar_rl.ipynb`)

* **RL health:** `mean_reward`, `frac_mixed_groups`, `avg_turns`, `timeout_rate`, `kl_div`, `token_entropy`.
* **SDAR gate diagnostics:** `gate_mean_pos` ($\Delta_t > 0$), `gate_mean_neg` ($\Delta_t < 0$), `opsd_aux_loss`, `grad_norm_grpo` vs. `grad_norm_sdar` (confirm SDAR stays an auxiliary signal and never overwhelms GRPO).
* **Val checkpoints (every 50 steps, hint-free):** `val_pass@1`, `val_pass@4`, per-tier accuracy (`T1`–`T4`), and **paired `fixed` vs. `broke` vs. SFT**. Stop early if `token_entropy` collapses or `val_pass@4` drops while `train_reward` keeps rising.

---

## Phase 4 · Final Release & Single-Shot Sealed Evaluation (`notebooks/phase4_final_release.ipynb`)

1. Freeze all candidate checkpoints, chat template, tool parser, decoding parameters (`temp=0.6, top_p=0.95, top_k=20`), and `verify_fn`.
2. Run **exactly once** across all candidates on the **sealed `data/splits/sealed_test.jsonl` (`400` tasks, `100` per tier) completely hint-free** (proving true skill internalization without privileged context):
   * **Primary metrics:** Strict `Pass@1`, `Pass@4`, per-tier breakdown (`T1 File Ops`, `T2 Scaffolding`, `T3 Python Math`, `T4 Bug-Fix`).
   * **Agentic behavior metrics:** **Error-Recovery Rate** (% of episodes that hit a non-zero `exit_code` on an early turn and recovered to `verify() == True`), Average Turns to Solve, Format Validity Rate, and Timeout Rate.
   * **Paired Regression Audit:** Exact `fixed` vs. `broke` counts relative to Phase 2 SFT (ship SDAR **only** if net sealed-test score improves without breaking T1/T2 fundamentals).
   * **General Fluency Check:** Run 50 non-agentic prompts to confirm zero catastrophic forgetting of general reasoning/instruction following.
3. **Storage Hygiene & Provenance:** Record the final Azure blob URIs + SHA-256 checksums, Hugging Face commit SHAs/tags (`v0.2-sft`, `v0.3-rl`, `main`), and Databricks MLflow run IDs before tearing down all GPU VMs (`Sandboxes Total: 0`).

### 4.1 Sealed Test Scorecard (`400` Tasks, Hint-Free, `k=4`)

| Candidate | Run ID / Step | Strict Pass@1 | Pass@4 | Error-Recovery Rate | Avg Turns | Paired vs. SFT (`fixed / broke`) | T1 / T2 / T3 / T4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-1.7B-Base`)** | `upstream` (HellaSwag `acc=48.22%`, `acc_norm=64.96%`, `N=10,042`) | `—` | `—` | `—` | `—` | Baseline | `—` |
| **Agent Thinking SFT** | `v0.2-sft` (`epoch-2`) | `54.87%` | `66.00%` | `17.88%` | `7.26` | Baseline | `62.50% / 30.25% / 69.50% / 57.25%` |
| **GRPO Baseline (`λ=0`)** | `—` *(combined into SDAR run)* | `—` | `—` | `—` | `—` | `—` | `—` |
| **SDAR Best (`λ=0.01, β=5`)** | `v0.3-rl` (`step-60`, `d6c709b3`) | **`57.31%`** | **`67.75%`** | **`18.10%`** | **`7.24`** | **`19 / 12`** (`+7` @4; `73 / 47` `+26` @1) | **`64.75% / 36.75% / 69.50% / 58.25%`** |
| **SDAR Failed-Only** *(opt)* | `—` | `—` | `—` | `—` | `—` | `—` | `—` |

---

## Actual Compute & Budget Summary (Observed Prime Intellect USD Billing)

| Phase | Activity | Hardware / Provider | Observed Cost (USD) |
| --- | --- | --- | :---: |
| **0** | Setup, `bwrap` sandbox harness, unit tests + HellaSwag (`N=10,042`) baseline | Local CPU + NVIDIA A30 | `—` *(separate A30)* |
| **1** | Hash-disjoint splits + `v2` SFT dataset (`OpenRouter` / `Prime Inference`, `~$2.55`) | CPU + Inference API | `$2.55` |
| **2** | Cold-Start SFT Attempt 1 (`$2.69`) + Path-A 2-epoch SFT & `200 × k=8` val gate (`$15.00`) | Prime Sandbox GPUs (`A30` / `RTX PRO 6000`) | `$17.69` |
| **3A** | Tier-weighted `rl-mine` (`600` tasks, `k=4` -> `190` `60/40` tasks) + 8-step `sdar_pilot` | Prime `A100_80GB` (`t3rzafzu`) | `$2.98` |
| **3B** | Multi-Turn GRPO + SDAR (`110+` steps) + `step-60` `200 × k=8` val gate & HF/Azure promotion | Prime `A100_80GB` (`pmteh2w1`, `h9lpjilf`) | `$13.76` |
| **4** | Final single-shot `sealed_test` (`400 × k=4` × 2 models) + `50`-prompt fluency check | Prime `A100_80GB` (`ga8cj728`) | `$4.30` |
| **Total** | **Phases 1–4 End-to-End Prime Intellect Spend** | **`Sandboxes Total: 0`** | **`$41.28`** |

---

## Decision & Milestone Log

| Date / Milestone | Evidence Recorded | Decision |
| --- | --- | --- |
| **Phase 0** *(Done)* | Unit tests green (`test_sandbox`, `test_chat_template`, `test_verifiers`, `test_sdar_loss`); `notebooks/phase0_base_model_playground.ipynb` on A30 (`N=10,042` HellaSwag: `acc=48.22%`, `acc_norm=64.96%`) | Locked harness protocol, SDAR loss gate, & frozen Phase 0 baseline |
| **Phase 1** *(Done)* | `tasks_v1.json` canonical splits (`2,500` train / `200` val / `400` sealed_test, `disjoint_task_hash_v1=true`); `agent_sft_v2` (`16K` diverse split, `63.6%` agentic tokens, `0` truncated rows) | Cached clean `v2` datasets/manifests & launched Phase 2 SFT |
| **Phase 2 (SFT Gate)** *(Done)* | `val` (`200 × k=8`): `epoch-2` `Pass@1 = 86.19%`, `Pass@8 = 100.0%`, `Turn Hygiene = 99.34%`, `T2 = 64.00%`, `T4 = 87.50%` | Promoted `epoch-2` to `sampath017/MiniAgent` (`main`, `phase-2-sft`, `v0.2-sft`) |
| **Phase 3 (SDAR RL)** *(Done)* | Mined `600` train tasks -> `190` (`60%` hard/mixed, `40%` anchors); `sdar_full` (`step-60`) `val` (`200 × k=8`): `Pass@1 = 89.56%` (`+3.37 pts`), `T2 = 79.75%` (`+15.75 pts`), `Turn Hygiene = 99.43%`, `max_turns_exceeded` `138` -> `84` | Merged & promoted `step-60` to `sampath017/MiniAgent` (`main`, `phase-3-rl`, `v0.3-rl`) & Azure |
| **Phase 4 · Sealed Test & Release** *(Done)* | Single-shot `sealed_test` (`400 × k=4`, MLflow `d6c709b3`, `azure://miniagent/phase-4-release/eval_phase4_sealed_test.json`): `v0.3-rl` `Pass@1 = 57.31%` vs `54.87%` (`+2.44 pts`), `Pass@4 = 67.75%` vs `66.00%`, paired `fixed/broke = 19/12` (`+7` @4, `73/47` `+26` @1), `T1–T4` all >= SFT (`T2 +6.50 pts`); `50/50` fluency (`0` tool leaks) | Released final `v0.3-rl` BF16 weights on HF `main` & Azure; all GPU VMs torn down (`Sandboxes Total: 0`) |
