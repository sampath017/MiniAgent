#!/usr/bin/env bash
set -euo pipefail

# Phase 1 data preparation CLI wrapper (runs outside notebooks).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_DIR"

export PATH="$HOME/.local/bin:/root/miniconda3/envs/py3.10/bin:/snap/bin:$PATH"

STAGE=""
LIMIT=""
TEACHER_MODEL=""
TEACHER_BASE_URL=""
CONCURRENCY=""
SFT_CHECKPOINT=""
EXTRA_PASS_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage)
      STAGE="$2"
      shift 2
      ;;
    --limit)
      LIMIT="$2"
      shift 2
      ;;
    --teacher-model)
      TEACHER_MODEL="$2"
      shift 2
      ;;
    --teacher-base-url)
      TEACHER_BASE_URL="$2"
      shift 2
      ;;
    --concurrency)
      CONCURRENCY="$2"
      shift 2
      ;;
    --sft-checkpoint)
      SFT_CHECKPOINT="$2"
      shift 2
      ;;
    *)
      EXTRA_PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$STAGE" ]]; then
  echo "Usage: bash scripts/prepare_data.sh --stage <tasks|smoke_harness|sft_collect|sft_v2|rl_mine|drive_push|drive_pull> [options]" >&2
  exit 1
fi

EXTRA_ARGS=()
[[ -n "$LIMIT" ]] && EXTRA_ARGS+=(--limit "$LIMIT")
[[ -n "$TEACHER_MODEL" ]] && EXTRA_ARGS+=(--teacher-model "$TEACHER_MODEL")
[[ -n "$TEACHER_BASE_URL" ]] && EXTRA_ARGS+=(--teacher-base-url "$TEACHER_BASE_URL")
[[ -n "$CONCURRENCY" ]] && EXTRA_ARGS+=(--concurrency "$CONCURRENCY")

_bootstrap_rclone() {
  if [[ ! -f "$HOME/.config/rclone/rclone.conf" && -f .env ]]; then
    mkdir -p "$HOME/.config/rclone"
    python3 - <<'PY'
import base64, os
for line in open(".env", encoding="utf-8"):
    s = line.strip()
    if s.startswith("RCLONE_CONFIG_BASE64="):
        val = s.split("=", 1)[1].strip().strip('"').strip("'")
        if val:
            cfg = os.path.expanduser("~/.config/rclone/rclone.conf")
            with open(cfg, "wb") as f:
                f.write(base64.b64decode(val))
            os.chmod(cfg, 0o600)
        break
PY
  fi
}

case "$STAGE" in
  tasks)
    uv run --extra data python -m src.main prepare-splits
    ;;
  smoke_harness)
    uv run --extra data python -m src.main smoke-harness "${EXTRA_ARGS[@]}"
    ;;
  sft_collect)
    uv run --extra data python -m src.main collect-sft "${EXTRA_ARGS[@]}"
    ;;
  sft_v2)
    uv run --extra data python -m src.main sft-v2 "${EXTRA_ARGS[@]}" "${EXTRA_PASS_ARGS[@]}"
    ;;
  rl_mine)
    MINE_ARGS=()
    [[ -n "$LIMIT" ]] && MINE_ARGS+=(--limit "$LIMIT")
    [[ -n "$SFT_CHECKPOINT" ]] && MINE_ARGS+=(--sft-checkpoint "$SFT_CHECKPOINT")
    uv run --extra train python -m src.main rl-mine "${MINE_ARGS[@]}" "${EXTRA_PASS_ARGS[@]}"
    ;;
  drive_push)
    _bootstrap_rclone
    for sub in splits sft rl manifests; do
      if [[ -d "data/$sub" ]]; then
        rclone copy "data/$sub" "gdrive:MiniAgent/data/$sub" --progress
      fi
    done
    ;;
  drive_pull)
    _bootstrap_rclone
    mkdir -p data/splits data/sft data/rl data/manifests
    for sub in splits sft rl manifests; do
      if rclone lsf "gdrive:MiniAgent/data/$sub" >/dev/null 2>&1; then
        rclone copy "gdrive:MiniAgent/data/$sub" "data/$sub" --progress
      fi
    done
    ;;
  *)
    echo "Unsupported --stage: $STAGE" >&2
    exit 1
    ;;
esac
