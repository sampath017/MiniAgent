# MiniAgent (SDAR) Full Build Cookbook & Training Plan

A complete end-to-end engineering playbook for **MiniAgent**—building a multi-turn coding and terminal agent from raw **`Qwen/Qwen3-1.7B-Base`** through an isolated Linux sandbox harness, multi-turn Cold-Start Thinking SFT, **Self-Distilled Agentic Reinforcement Learning (SDAR)** on a GRPO backbone, single-shot sealed evaluation, and prefix-cached `vLLM` serving on a single 24 GB GPU (**~₹500–₹730** total compute).

---

## Phase 0 · Before Training (Pre-Flight, Repo Layout & Environment Setup)

### 0.1 Credentials (`.env`-Only Configuration)

Keep all secrets strictly in the untracked project-root `.env` file (seeded from `.env.example`; never commit `.env`):

| Variable | Purpose | Notes |
| --- | --- | --- |
| `AZURE_STORAGE_CONNECTION_STRING` | Azure Blob Storage container (`miniagent`) | Container-scoped SAS (`sp=rwdl`, HTTPS only, no leading `?`) |
| `DATABRICKS_HOST` | Databricks workspace URL | `https://<workspace>.cloud.databricks.com` |
| `DATABRICKS_TOKEN` | MLflow tracking token | Write permissions under `/Shared/MiniAgent` |
| `RCLONE_CONFIG_BASE64` | Headless Google Drive authorization | Base64 of `rclone.conf` for caching datasets/manifests under `gdrive:MiniAgent/data` |
| `OPENROUTER_API_KEY` | Teacher trajectory generation (Phase 2) | Used only for generating Slice A verified multi-turn sandbox trajectories |
| `HF_TOKEN` | Hugging Face Hub push/pull | Saves merged SFT/SDAR checkpoints so GPU VMs can be deleted immediately after runs |

### 0.2 Repository Layout (Build Locally in Antigravity Before Renting GPU)

```text
MiniAgent/
├── COOKBOOK.md
├── .env.example
├── .python-version                  # Pins Python 3.12 for uv
├── pyproject.toml                   # uv-managed Python 3.12 env (CPU dev core + Linux GPU train/gpu extras)
├── scripts/
│   ├── jarvis_labs.sh               # Fresh VM bootstrap (uv, tmux, bwrap, rclone, userns check)
│   ├── prepare_data.sh              # Procedural task gen, Slice A rollout collector, SFT/RL split builder
│   └── train.sh                     # Detached tmux runner (sft | grpo | sdar | status | attach | logs | stop)
├── src/
│   ├── __init__.py
│   ├── main.py                      # CLI entrypoint (eval, cleanup, smoke checks)
│   ├── settings.py                  # Presets (sft_pilot, sft_full, grpo_baseline, sdar_pilot, sdar_full, sdar_failed_only)
│   ├── harness/
│   │   ├── sandbox.py               # Isolated bwrap bash runner (--clearenv, --unshare-net, CPU/RAM/stdout caps)
│   │   ├── protocol.py              # <think>, <tool_call>, parser, hallucination checks, & Qwen3 {% generation %} template
│   │   └── tasks.py                 # 4-tier procedural task generator + deterministic verify(workdir) & task_hash_v1
│   ├── data/
│   │   ├── collector.py             # Runs teacher/student rollouts inside harness & filters verify() == True
│   │   └── splits.py                # Canonical hash dedup (task_hash_v1) -> train / val / sealed_test
│   ├── training/
│   │   ├── sft.py                   # Full BF16 SFT with assistant_only_loss=True (masks user + tool turns)
│   │   ├── grpo_multiturn.py        # Multi-turn rollout loop + binary verifier + anchor replay sampler
│   │   └── sdar_loss.py             # Detached sigmoid-gated reverse-KL auxiliary OPSD loss (arXiv:2605.15155)
│   └── eval/
│       └── evaluator.py             # Hint-free Pass@1/Pass@4/Pass@8, error-recovery rate, paired fixed/broke
├── tests/
│   ├── test_sandbox.py              # Isolation, timeout kill, path escape block, stdout truncation, env scrub
│   ├── test_chat_template.py        # Verifies -100 masking on system/user/tool and active loss on assistant+<|im_end|>
│   ├── test_verifiers.py            # Deterministic pass/fail & failure-diff hints across all 4 task tiers
│   └── test_sdar_loss.py            # Verifies detached sigmoid gate asymmetry (Δ>0 boost, Δ<0 attenuate) & grad flow
└── notebooks/
    ├── phase0_base_model_playground.ipynb  # Raw base auto-completion, chat/protocol probes, & full benchmark eval
    ├── phase3_sft_evaluation.ipynb         # Format hygiene, Pass@1/8 spread, & SDAR privileged-hint jump test
    ├── phase4_sdar_rl.ipynb                # GRPO vs. SDAR curves, entropy, gate stats, paired fixed/broke on val
    └── phase5_final_release.ipynb          # Single-shot sealed test evaluation (hint-free internalization)
```

### 0.3 Provision a GPU VM (JarvisLabs / Ubuntu CUDA)

Recommended hardware: **NVIDIA L4 (24 GB, native FP8)** or **NVIDIA A30 (24 GB, BF16)**. Build and unit-test Phases 0–1 locally on CPU first (`uv sync` without CUDA-only wheels); only rent the GPU for Phases 3–6.

```bash
# On a fresh Linux CUDA VM: installs git/curl/nvtop/tmux/bubblewrap, clones repo, syncs Python 3.12 via uv
curl -fsSLo /tmp/jarvis_labs.sh https://raw.githubusercontent.com/<user>/MiniAgent/main/scripts/jarvis_labs.sh
bash /tmp/jarvis_labs.sh
uv sync --extra train --extra gpu --extra notebook
```

Copy `.env` (`chmod 600`, LF line endings) and re-run `bash scripts/jarvis_labs.sh` to auto-configure `gdrive:` in `rclone`.

> **Ubuntu 24.04 `bwrap` check:** Ubuntu 24.04 restricts unprivileged user namespaces via AppArmor (`kernel.apparmor_restrict_unprivileged_userns=1`), which can block `bwrap --unshare-net` inside non-root shells. Verify `bwrap --ro-bind / / --unshare-net true` during `jarvis_labs.sh` before running Phase 2/4 rollouts.

### 0.4 Pre-Flight Sanity Checks (Run Locally at ₹0 Before Booting GPU)

```bash
uv run pytest tests/test_sandbox.py tests/test_chat_template.py tests/test_verifiers.py tests/test_sdar_loss.py
```

Note for Windows hosts: OS-level `bwrap --unshare-net` integration checks target Linux/WSL2 and are skipped automatically when `bwrap` is unavailable on Windows, while path-containment, timeout/process-group killing, env scrubbing, and tail-truncation unit tests run everywhere.

Confirm:

* `Qwen/Qwen3-1.7B-Base` special tokens (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<|im_start|>`, `<|im_end|>`) each map to **1 single token ID** (requires `transformers>=4.51.0`).
* `labels == -100` on every `system`, `user`, and `tool` token; active loss only on `assistant` tokens + `<|im_end|>` (`{% generation %}...<|im_end|>{% endgeneration %}`).
* Parallel rollouts run in disjoint temp/bubblewrap directories (`bwrap --unshare-net --clearenv --die-with-parent`) with `timeout=10s`, process-group kill on timeout, and `stdout/stderr` truncated to `≤ 600` chars (keeping the **tail** of Python tracebacks).
* `sdar_loss.py` unit test confirms `g_t.requires_grad == False` (detached gate), `g_t > 0.5` for $\Delta_t > 0$, `g_t < 0.5` for $\Delta_t < 0$, non-negative Top-$K$+tail or full-vocab reverse-KL divergence, and zero-gradient masking on non-assistant tokens.

---

## Phase 1 · Sandbox Harness & Procedural Task Suite (₹0 Local Build)

### 1.1 Minimal Agent Protocol (`src/harness/protocol.py`)

Keep the tool surface to **1 tool (`bash`)** plus a plain final response so a 1.7B model never wastes capacity on complex JSON schemas:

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
* **Zero-cost harness validation:** Before generating data or training, run 20 sample tasks through the harness using an off-the-shelf `Qwen3-1.7B` instruct model (or OpenRouter API) to catch parser bugs, quoting edge cases, and verifier false negatives.

### 1.2 Four Procedural Verifiable Task Tiers (`src/harness/tasks.py`)

Every task generator outputs `(task_id, tier, task_hash_v1, prompt, setup_fn(workdir), verify_fn(workdir) -> VerificationResult(passed, failure_diff), reference_hint)`:

| Tier | Task Family | Deterministic `verify_fn(workdir)` | Privileged Context (`c+`) for SDAR Teacher |
| --- | --- | --- | --- |
| **T1 · File Ops** | Delete matching globs while keeping exclusions, move/rename nested trees, merge CSV/JSON files | Exact file tree + SHA-256 / content equality | Actual vs. expected file-tree diff + missing/extra files |
| **T2 · Scaffolding** | Create a Python package (`src/`, `tests/`, `pyproject.toml`, CLI entrypoint) with passing starter tests | Required paths + `pytest` exit `0` + CLI smoke run | Missing files/imports + raw `pytest` failure tail |
| **T3 · Python Math** | Multi-step combinatorics, number theory, matrix/CSV stats solved by writing `solve.py` & running it to produce `answer.txt` | Verifies `solve.py` exists, executes cleanly, and `answer.txt` matches exact expected value | Exact numeric target + script mismatch note |
| **T4 · Bug-Fix Loops** | Seed workspace with a broken multi-file Python repo & visible failing unit tests; diagnose and fix until green | Runs **hidden** grading `pytest` suite (held outside `workdir` until verify time) so deleting tests cannot cheat (`exit_code == 0`) | Failed assertion tracebacks + concise root-cause hint |

### 1.3 Leakage-Free Canonical Splits (`src/data/splits.py`)

* Hash each canonical task specification (`task_hash_v1`, computed from tier + canonical normalized problem parameters, independent of temp directory paths or prompt phrasing variants) **before** splitting into three strictly disjoint sets:
  * `train_tasks.jsonl` (`~2,500` tasks) — used for Phase 2 SFT collection and Phase 4 RL/SDAR.
  * `val_tasks.jsonl` (`200` tasks, `50` per tier) — used for Phase 3 SFT promotion and Phase 4 RL checkpoint selection.
  * `sealed_test.jsonl` (`400` tasks, `100` per tier, including unseen template combinations) — **never touched until Phase 5**.
* Record SHA-256 checksums in `data/manifests/tasks_v1.json` and cache to `gdrive:MiniAgent/data/`.

---

## Phase 2 · Cold-Start Dataset Preparation (`scripts/prepare_data.sh`)

Generate and inspect **`4,000–5,000` clean trajectories** locally before renting the training GPU (~₹50–₹100 OpenRouter spend):

| Slice | Share | Count | Construction & Hygiene Rules |
| --- | --- | --- | --- |
| **Slice A · Multi-Turn Sandbox Traces** | 50% | `2,000–2,500` | Run an open teacher (e.g., `Qwen3-32B` / `DeepSeek` via OpenRouter) inside *your exact harness* on `train_tasks.jsonl`. Keep **only** `verify() == True` episodes. Deliberately retain **~35% failure-recovery traces** where Turn 1 hit a real `stderr` and Turn 2–3 diagnosed and fixed it. |
| **Slice B · Single-Turn Math/Code Thinking** | 30% | `1,200–1,500` | Filter verified `<think>...</think>` reasoning traces from `OpenR1-Math` / `OpenThoughts3` (`< 4,096` tokens, zero repetition loops). |
| **Slice C · Hint-Conditioned & General Chat** | 20% | `800–1,000` | ~500 trajectories where a `"Privileged Hint / Verifier Diff"` block is placed in the user/system prompt + ~500 short general instruction turns (`SmolTalk`). **Essential so the Phase 4 self-teacher actually attends to privileged context.** |

**Strict Cleaning Invariants:**

* **Drop, never truncate:** Discard any trajectory exceeding `4,096` tokens so `</think>` and `<|im_end|>` are never sliced off.
* **Syntax gate:** Reject any trace containing malformed `<tool_call>` JSON or assistant-hallucinated `tool` turns (`<|im_start|>tool`, `<tool_response>`).

```bash
bash scripts/prepare_data.sh --stage tasks        # Generates train/val/sealed_test + manifest
bash scripts/prepare_data.sh --stage sft_collect  # Collects Slice A + merges B & C -> data/sft/agent_sft_v1.jsonl
```

---

## Phase 3 · Cold-Start Agentic Thinking SFT (`Qwen/Qwen3-1.7B-Base`)

### 3.1 Hyperparameters (`PRESETS["sft_full"]` in `src/settings.py`)

* **Base Model:** `Qwen/Qwen3-1.7B-Base` (`28L`, GQA `16/8`, `vocab_size = 151,936`, native `32,768` context)
* **Tokenizer Config:** `eos_token = "<|im_end|>"`, `pad_token = "<|endoftext|>"`, Jinja chat template with `{% generation %}...<|im_end|>{% endgeneration %}` wrapping every `assistant` turn + `<|im_end|>`
* **Method:** Full **BF16 SFT** (`optim="adamw_8bit"`, `gradient_checkpointing=True`, `use_liger_kernel=True`, `packing=True`, `assistant_only_loss=True`)
* **Schedule:** `max_length = 4096`, effective `batch_size = 32` (`bs=2, grad_accum=16`), `lr = 2e-5` cosine decay with `5%` warmup, `num_train_epochs = 2` (**save both Epoch 1 and Epoch 2 checkpoints**)
* **Budget:** ~`1.5–2.0 hrs` on 24 GB L4/A30 (**~₹60–₹80**)

```bash
# Quick 50-step dry run to verify VRAM, loss masking, and MLflow logging
bash scripts/train.sh sft --preset sft_pilot

# Full 2-epoch SFT run detached in tmux
bash scripts/train.sh sft --preset sft_full
```

### 3.2 Phase 3 Promotion Gate (`notebooks/phase3_sft_evaluation.ipynb`)

Evaluate both **Epoch 1** and **Epoch 2** on `val_tasks.jsonl` (`200` tasks) using thinking-mode sampling (`temperature=0.6`, `top_p=0.95`, `top_k=20` — avoid greedy decoding for Qwen3 thinking traces):

1. **Format & Stop Hygiene (`> 95%`):** Valid `<think>...</think>`, parseable `<tool_call>` JSON, clean `<|im_end|>` termination without hallucinating tool outputs.
2. **Healthy `Pass@1` vs. `Pass@8` Spread:** Target moderate `Pass@1` (`25%–55%`) with a clear `Pass@8` gap (`+20%` or higher). If Epoch 2 collapsed `Pass@8` toward `Pass@1` (entropy over-sharpening), promote **Epoch 1** into Phase 4.
3. **Privileged-Hint Jump (Mandatory SDAR Pre-Check):** Re-run failed `val` tasks with `(failure_diff + reference_hint)` injected into the prompt. Accuracy must jump sharply (e.g., **2x–3x**). If the model ignores hints, add `500` hint-conditioned traces to Slice C and run `0.5` extra epochs before spending RL compute.
4. **Sync & Snapshot:** Push the winning SFT checkpoint to Azure Blob (`miniagent`) + Hugging Face Hub (`stage="sft"`) and log the frozen pre-RL baseline metrics in Databricks MLflow (`/Shared/MiniAgent`).

---

## Phase 4 · Multi-Turn GRPO + SDAR Self-Distillation (`src/training/sdar_loss.py`)

### 4.1 Mixed Hard + Anchor RL Dataset (Preventing MiniReasoner Regression)

In `MiniReasoner`, pure failure-only mining (`1,198` failures) let GRPO hit `1.0000` train reward yet slightly regress easy problems on sealed test (`fixed=56, broke=68`) because passing problems were absent from the RL batch. Fix this structurally from day one:

1. Sample `8` rollouts per task on `train_tasks.jsonl` using your promoted Phase 3 SFT checkpoint (`~0.5–1 hr`, ₹20–₹40).
2. Partition into:
   * **Hard/Mixed bucket (`60%` of each RL batch):** Tasks solved `1–4` out of `8` times (maximum GRPO reward variance) plus `0/8` tasks that succeed under the privileged teacher (where SDAR's dense token guidance rescues zero-reward GRPO groups).
   * **Passing anchor replay (`40%` of each RL batch):** Tasks solved `5–8` out of `8` times across all 4 tiers, anchoring clean 1-step behavior and preventing over-decomposition.

```bash
bash scripts/prepare_data.sh --stage rl_mine --sft-checkpoint <PHASE3_CKPT>
```

### 4.2 Dual-Branch Single-Model SDAR Architecture (`arXiv:2605.15155`)

SDAR keeps **GRPO as the primary optimization backbone** and treats **On-Policy Self-Distillation (OPSD)** as a **detached, sigmoid-gated auxiliary loss** using the exact same 1.7B weights—no external teacher model in VRAM:

1. **Multi-Turn Rollout (Student $\pi_\theta$, KV cache ON via vLLM):**
   * Sample $G = 4$ multi-turn trajectories per prompt (`max_turns = 6`, `max_turn_tokens = 768`).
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

* Default hyperparameters: **`λ_SDAR = 0.01`**, **`β = 5.0`**, KL anchor `kl_coef = 0.02`, LoRA `r=32` (keeps frozen base accessible via `disable_adapter()` with zero duplicate model VRAM; or full BF16 with `adamw_8bit`), `200–300` optimizer steps (~`8–10 hrs`, **~₹305–₹420**).

### 4.3 Controlled Ablation Runs (`scripts/train.sh`)

Run the pilot first, then execute a clean head-to-head comparison from the **exact same Phase 3 SFT checkpoint** and identical `train` seed:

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

### 4.4 Metrics Logged Every 10 Steps (`notebooks/phase4_sdar_rl.ipynb`)

* **RL health:** `mean_reward`, `frac_mixed_groups`, `avg_turns`, `timeout_rate`, `kl_div`, `token_entropy`.
* **SDAR gate diagnostics:** `gate_mean_pos` ($\Delta_t > 0$), `gate_mean_neg` ($\Delta_t < 0$), `opsd_aux_loss`, `grad_norm_grpo` vs. `grad_norm_sdar` (confirm SDAR stays an auxiliary signal and never overwhelms GRPO).
* **Val checkpoints (every 50 steps, hint-free):** `val_pass@1`, `val_pass@4`, per-tier accuracy (`T1`–`T4`), and **paired `fixed` vs. `broke` vs. SFT**. Stop early if `token_entropy` collapses or `val_pass@4` drops while `train_reward` keeps rising.

---

## Phase 5 · Final Release & Single-Shot Sealed Evaluation (`notebooks/phase5_final_release.ipynb`)

1. Freeze all candidate checkpoints, chat template, tool parser, decoding parameters (`temp=0.6, top_p=0.95, top_k=20`), and `verify_fn`.
2. Run **exactly once** across all candidates on the **sealed `sealed_test.jsonl` (`400` tasks, `100` per tier) completely hint-free** (proving true skill internalization without privileged context):
   * **Primary metrics:** Strict `Pass@1`, `Pass@4`, per-tier breakdown (`T1 File Ops`, `T2 Scaffolding`, `T3 Python Math`, `T4 Bug-Fix`).
   * **Agentic behavior metrics:** **Error-Recovery Rate** (% of episodes that hit a non-zero `exit_code` on an early turn and recovered to `verify() == True`), Average Turns to Solve, Format Validity Rate, and Timeout Rate.
   * **Paired Regression Audit:** Exact `fixed` vs. `broke` counts relative to Phase 3 SFT (ship SDAR **only** if net sealed-test score improves without breaking T1/T2 fundamentals).
   * **General Fluency Check:** Run 50 non-agentic prompts to confirm zero catastrophic forgetting of general reasoning/instruction following.
3. **Storage Hygiene & Provenance:** Record final Azure blob URI + SHA-256, Hugging Face commit SHA, Databricks MLflow run ID + parent lineage, and Drive manifest, then prune deleted MLflow blobs before deleting the VM:

```bash
uv run python src/main.py cleanup            # Dry-run preview of orphaned Azure blobs
uv run python src/main.py cleanup --delete   # Permanent cleanup after Databricks UI pruning
```

### 5.1 Sealed Test Scorecard Template (`400` Tasks, Hint-Free)

| Candidate | Run ID / Step | Strict Pass@1 | Pass@4 | Error-Recovery Rate | Avg Turns | Paired vs. SFT (`fixed / broke`) | T1 / T2 / T3 / T4 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Base (`Qwen3-1.7B-Base`)** | `upstream` | `—` | `—` | `—` | `—` | Baseline | `—` |
| **Agent Thinking SFT** | `<run_id>` @ `ep2` | `TBD` | `TBD` | `TBD` | `TBD` | Baseline | `TBD` |
| **GRPO Baseline (`λ=0`)** | `<run_id>` @ `<step>` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **SDAR Best (`λ=0.01, β=5`)** | `<run_id>` @ `<step>` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **SDAR Failed-Only** *(opt)* | `<run_id>` @ `<step>` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

---

## Phase 6 · Quantization & Live Harness Serving (~₹40–₹60)

Once the winning checkpoint passes Phase 5, deploy it behind your live agent harness:

1. **Merge & Quantize:** If Phase 4 used LoRA, run `merge_and_unload()` to export standalone BF16 safetensors (plus optional FP8/AWQ or Q4_K_M GGUF for local testing).
2. **Serve via `vLLM` with Prefix Caching:** Multi-turn agent loops resend the growing conversation history every turn—`--enable-prefix-caching` reuses KV states across Turns 1–6 and slashes prefill latency:

```bash
vllm serve checkpoints/miniagent-release \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --enable-prefix-caching \
  --port 8000
```

3. **Connect Live CLI / Antigravity Harness:** Point `src/harness/client.py` to `http://localhost:8000/v1`, benchmark `TTFT`, decode `tok/s`, and prefix-cache hit rate across 10 multi-turn tasks, and log the final demo transcript in `README.md`.

---

## Budget & Compute Summary (24 GB L4 / A30 @ ~₹38/hr)

| Phase | Activity | Est. GPU Time | Est. Cost (INR) |
| --- | --- | --- | --- |
| **0–1** | Antigravity build, sandbox harness, verifiers, unit tests | 0 hrs (Local) | ₹0 |
| **2** | Procedural tasks + OpenRouter Slice A trace collection | 0 hrs (API) | ₹50–₹100 |
| **3** | Full BF16 Cold-Start SFT (`Qwen3-1.7B-Base`, 2 epochs) + Eval | 2.0–2.5 hrs | ₹75–₹95 |
| **4A** | RL prompt mining (60% hard/mixed + 40% anchor replay) | 0.5–1.0 hr | ₹20–₹40 |
| **4B** | Multi-Turn GRPO Baseline + SDAR Run (`G=4`, `max_turns=6`) | 8.0–11.0 hrs | ₹305–₹420 |
| **5–6** | Sealed Test Eval (`400` tasks) + `vLLM` prefix-cache benchmark | 1.5–2.0 hrs | ₹55–₹75 |
| **Total** | Raw Base → Self-Distilled Sandbox Agent | **12–16.5 hrs** | **₹505–₹730** |

---

## Decision & Milestone Log

| Date / Milestone | Evidence Recorded | Decision |
| --- | --- | --- |
| Phase 0–1 (Local) | Unit tests green (`test_sandbox`, `test_chat_template`, `test_verifiers`, `test_sdar_loss`); 20-task harness dry-run clean | Lock protocol + `tasks_v1.json` splits (`train / val / sealed_test`) |
| Phase 2 (Data) | `agent_sft_v1.jsonl` verified (`50%` sandbox w/ ~35% error-recovery, `30%` math/code CoT, `20%` hint/chat; 0 truncated rows) | Cache to `gdrive:MiniAgent/data/` and launch Phase 3 SFT |
| Phase 3 (SFT Gate) | Compare Epoch 1 vs. Epoch 2 on `val_tasks.jsonl`: format `>95%`, `Pass@1` vs. `Pass@8` spread, and **2x–3x privileged-hint jump** | Promote winning SFT checkpoint as Phase 4 GRPO/SDAR parent |
| Phase 4 (SDAR RL) | Compare `grpo_baseline` vs. `sdar_full` (and optional `sdar_failed_only`) on `val` (`Pass@1`, `Pass@4`, entropy, paired `fixed/broke`) | Select top RL checkpoints for single-shot Phase 5 evaluation |
| Phase 5–6 (Release) | Single-shot hint-free `sealed_test.jsonl` (`400` tasks) + error-recovery rate + `vLLM` prefix-cache benchmark | Ship highest net-performing checkpoint; retain negative ablations as reference |
