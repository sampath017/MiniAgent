"""Central configuration, model constants, and training presets for MiniAgent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE_MODEL_ID = "Qwen/Qwen3-1.7B-Base"
AZURE_CONTAINER_NAME = "miniagent"
MLFLOW_EXPERIMENT_PATH = "/Shared/MiniAgent"
RCLONE_REMOTE_DATA_DIR = "gdrive:MiniAgent/data"

PRIME_INFERENCE_BASE_URL = "https://api.pinference.ai/api/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_TEACHER_BASE_URL = PRIME_INFERENCE_BASE_URL
DEFAULT_TEACHER_MODEL = "qwen/qwen3.6-35b-a3b-flex"
TEACHER_MODEL_PRICING_PER_M: dict[str, tuple[float, float]] = {
    "qwen/qwen3.6-35b-a3b-flex": (0.06, 0.45),
    "qwen/qwen3.6-35b-a3b": (0.12, 0.90),
    "qwen/qwen4-35b-a3b-flex": (0.03, 0.18),
    "qwen/qwen4-35b-a3b": (0.06, 0.36),
    "qwen/qwen3.8-27b-flex": (0.06, 1.95),
    "qwen/qwen3.5-122b-a10b": (0.26, 2.08),
    "qwen/qwen3.5-397b-a17b": (0.50, 3.60),
}

DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
SFT_DATA_DIR = DATA_DIR / "sft"
RL_DATA_DIR = DATA_DIR / "rl"
MANIFESTS_DIR = DATA_DIR / "manifests"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"

DEFAULT_TRAIN_PER_TIER = 625
DEFAULT_VAL_PER_TIER = 50
DEFAULT_SEALED_PER_TIER = 100

DEFAULT_SLICE_A_TARGET = 2250
DEFAULT_SLICE_B_TARGET = 1350
DEFAULT_SLICE_C_HINT_TARGET = 500
DEFAULT_SLICE_C_CHAT_TARGET = 500
DEFAULT_RECOVERY_TARGET_RATIO = 0.35

MAX_TURNS = 14
MAX_TURN_TOKENS = 2048
MAX_SEQ_LENGTH = 16384
SANDBOX_TIMEOUT_SEC = 10.0
MAX_OUTPUT_CHARS = 600

# Qwen3 thinking-mode decoding defaults (avoid greedy decoding)
DECODE_TEMPERATURE = 0.6
DECODE_TOP_P = 0.95
DECODE_TOP_K = 20


@dataclass(frozen=True, slots=True)
class SFTPreset:
    name: str
    mode: Literal["sft"] = "sft"
    model_id: str = BASE_MODEL_ID
    max_length: int = MAX_SEQ_LENGTH
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 4e-5
    embedding_learning_rate: float | None = 1.5e-4
    special_token_loss_weight: float = 8.0
    init_special_tokens: bool = True
    warmup_ratio: float = 0.05
    num_train_epochs: float = 2.0
    max_steps: int = -1
    assistant_only_loss: bool = True
    use_liger_kernel: bool = True
    packing: bool = True
    bf16: bool = True
    optim: str = "adamw_8bit"


@dataclass(frozen=True, slots=True)
class RLPreset:
    name: str
    mode: Literal["grpo", "sdar"] = "sdar"
    model_id: str = BASE_MODEL_ID
    num_generations: int = 4
    max_turns: int = MAX_TURNS
    max_turn_tokens: int = MAX_TURN_TOKENS
    max_length: int = MAX_SEQ_LENGTH
    learning_rate: float = 5e-6
    kl_coef: float = 0.02
    lambda_sdar: float = 0.01
    beta: float = 5.0
    topk_kl: int = 64
    sdar_failed_only: bool = False
    lora_r: int = 32
    lora_alpha: int = 64
    max_steps: int = 250
    batch_prompts: int = 4
    clip_eps: float = 0.2
    eval_steps: int = 50
    save_steps: int = 50
    log_steps: int = 10
    val_k_samples: int = 4
    timeout_penalty: float = -0.05
    vllm_gpu_memory_utilization: float = 0.40


Preset = SFTPreset | RLPreset

PRESETS: dict[str, Preset] = {
    "sft_pilot": SFTPreset(
        name="sft_pilot",
        gradient_accumulation_steps=4,
        num_train_epochs=1.0,
        max_steps=50,
    ),
    "sft_full": SFTPreset(
        name="sft_full",
        gradient_accumulation_steps=8,
        num_train_epochs=2.0,
        max_steps=-1,
    ),
    "grpo_baseline": RLPreset(
        name="grpo_baseline",
        mode="grpo",
        lambda_sdar=0.0,
        max_steps=250,
    ),
    "sdar_pilot": RLPreset(
        name="sdar_pilot",
        mode="sdar",
        lambda_sdar=0.01,
        beta=5.0,
        max_steps=20,
    ),
    "sdar_full": RLPreset(
        name="sdar_full",
        mode="sdar",
        lambda_sdar=0.01,
        beta=5.0,
        sdar_failed_only=False,
        max_steps=250,
    ),
    "sdar_failed_only": RLPreset(
        name="sdar_failed_only",
        mode="sdar",
        lambda_sdar=0.01,
        beta=5.0,
        sdar_failed_only=True,
        max_steps=250,
    ),
}


def load_env(env_path: Path | None = None) -> dict[str, str]:
    """Load `.env` into process env for host orchestration (never forwarded to sandbox)."""
    target = env_path or (PROJECT_ROOT / ".env")
    if target.exists():
        load_dotenv(dotenv_path=target, override=False)
    keys = (
        "AZURE_STORAGE_CONNECTION_STRING",
        "AZURE_STORAGE_SAS_URL",
        "DATABRICKS_HOST",
        "DATABRICKS_TOKEN",
        "RCLONE_CONFIG_BASE64",
        "OPENROUTER_API_KEY",
        "PRIME_INTELLECT_API_KEY",
        "HF_TOKEN",
        "HF_REPO_ID",
        "HF_REPO_PREFIX",
    )
    return {k: os.environ.get(k, "") for k in keys}
