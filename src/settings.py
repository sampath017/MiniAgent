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

MAX_TURNS = 6
MAX_TURN_TOKENS = 768
MAX_SEQ_LENGTH = 4096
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
    per_device_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-5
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
        gradient_accumulation_steps=16,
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
        "DATABRICKS_HOST",
        "DATABRICKS_TOKEN",
        "RCLONE_CONFIG_BASE64",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "HF_REPO_PREFIX",
    )
    return {k: os.environ.get(k, "") for k in keys}
