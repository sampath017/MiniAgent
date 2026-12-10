#!/usr/bin/env bash
set -euo pipefail

# MiniAgent Phase 2 & 3 launcher (supports tmux background execution + log tailing).
# Usage:
#   bash scripts/train.sh sft [--preset sft_pilot|sft_full] [--limit N] [--max-steps N] [--push-cloud] [--foreground]
#   bash scripts/train.sh eval [--split val|test] [--checkpoint PATH ...] [--k 8] [--limit N] [--foreground]
#   bash scripts/train.sh grpo [--preset grpo_baseline] [--init-checkpoint PATH] [--max-steps N] [--push-cloud] [--foreground]
#   bash scripts/train.sh sdar [--preset sdar_pilot|sdar_full|sdar_failed_only] [--init-checkpoint PATH] [--max-steps N] [--push-cloud] [--foreground]
#   bash scripts/train.sh status [sft|eval|grpo|sdar]
#   bash scripts/train.sh logs [sft|eval|grpo|sdar]
#   bash scripts/train.sh stop [sft|eval|grpo|sdar]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${1:-}"
if [[ -z "$MODE" ]]; then
  echo "Usage: bash scripts/train.sh {sft|eval|grpo|sdar|status|logs|stop} [options]" >&2
  exit 1
fi
shift || true

mkdir -p logs data/checkpoints data/manifests

_session_name() {
  local target="${1:-sft}"
  echo "miniagent_${target}"
}

_latest_log() {
  local target="${1:-sft}"
  ls -1t "logs/${target}_"*.log 2>/dev/null | head -n 1 || true
}

case "$MODE" in
  status)
    TARGET="${1:-}"
    if [[ -n "$TARGET" ]]; then
      SESS="$(_session_name "$TARGET")"
      if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$SESS" 2>/dev/null; then
        echo "[status] tmux session '$SESS' is RUNNING."
      else
        echo "[status] tmux session '$SESS' is NOT running."
      fi
      exit 0
    fi
    for t in sft eval grpo sdar; do
      SESS="$(_session_name "$t")"
      if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$SESS" 2>/dev/null; then
        echo "[status] $t ($SESS): RUNNING"
      else
        echo "[status] $t ($SESS): idle"
      fi
    done
    exit 0
    ;;
  logs)
    TARGET="${1:-sft}"
    LOG_FILE="$(_latest_log "$TARGET")"
    if [[ -z "$LOG_FILE" ]]; then
      echo "No log files found under logs/${TARGET}_*.log" >&2
      exit 1
    fi
    exec tail -n 100 -f "$LOG_FILE"
    ;;
  stop)
    TARGET="${1:-sft}"
    SESS="$(_session_name "$TARGET")"
    if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$SESS" 2>/dev/null; then
      tmux kill-session -t "$SESS"
      echo "[stop] Killed tmux session '$SESS'."
    else
      echo "[stop] Session '$SESS' was not active."
    fi
    exit 0
    ;;
  sft|eval|grpo|sdar)
    ;;
  *)
    echo "Unknown mode '$MODE'. Expected: sft | eval | grpo | sdar | status | logs | stop" >&2
    exit 1
    ;;
esac

FOREGROUND=0
FORWARD_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --foreground|--fg)
      FOREGROUND=1
      shift
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
      ;;
  esac
done

TS="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="logs/${MODE}_${TS}.log"
UV_ARGS="${MINIAGENT_UV_FLAGS:---extra train --extra gpu}"

CMD_ARR=(uv run $UV_ARGS python -m src.main "$MODE" "${FORWARD_ARGS[@]}")
CMD_ESCAPED="$(printf '%q ' "${CMD_ARR[@]}")"

if [[ "$FOREGROUND" -eq 1 ]] || ! command -v tmux >/dev/null 2>&1; then
  if [[ "$FOREGROUND" -eq 0 ]]; then
    echo "[train.sh] tmux not found; running in foreground and logging to $LOG_PATH"
  fi
  set -o pipefail
  "${CMD_ARR[@]}" 2>&1 | tee -a "$LOG_PATH"
  exit "${PIPESTATUS[0]}"
fi

SESS="$(_session_name "$MODE")"
if tmux has-session -t "$SESS" 2>/dev/null; then
  echo "tmux session '$SESS' is already running. Inspect via 'bash scripts/train.sh logs $MODE' or stop it first." >&2
  exit 1
fi

tmux new-session -d -s "$SESS" "cd $(printf '%q' "$ROOT_DIR") && { $CMD_ESCAPED; } 2>&1 | tee -a $(printf '%q' "$LOG_PATH")"
echo "[train.sh] Started '$MODE' in tmux session '$SESS'."
echo "  Log file : $LOG_PATH"
echo "  Tail logs: bash scripts/train.sh logs $MODE"
echo "  Status   : bash scripts/train.sh status $MODE"
