#!/usr/bin/env bash
set -euo pipefail

# Bootstrap Ubuntu CUDA VM (JarvisLabs / bare Ubuntu) for MiniAgent Phases 1-5.
REPO_DIR="${MINIAGENT_DIR:-$HOME/MiniAgent}"
REPO_URL="${MINIAGENT_REPO_URL:-https://github.com/sampath017/MiniAgent.git}"

echo "[1/5] Installing system packages (git, curl, nvtop, tmux, bubblewrap, rclone)..."
if command -v apt-get >/dev/null 2>&1; then
  SUDO=""
  if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq git curl nvtop tmux bubblewrap rclone unzip ca-certificates
fi

echo "[2/5] Ensuring uv is installed..."
export PATH="$HOME/.local/bin:/root/miniconda3/envs/py3.10/bin:/snap/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "[3/5] Cloning or updating MiniAgent in $REPO_DIR..."
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"

echo "[4/5] Syncing Python 3.12 dependencies..."
if command -v nvidia-smi >/dev/null 2>&1; then
  uv sync --extra train --extra gpu --extra notebook
else
  uv sync --extra data --extra notebook
fi

echo "[5/5] Verifying bubblewrap isolation and rclone Drive config..."
if command -v bwrap >/dev/null 2>&1; then
  if bwrap --ro-bind / / --unshare-net true 2>/dev/null; then
    echo "bwrap --unshare-net check: OK"
  else
    echo "WARNING: bwrap --unshare-net blocked (check Ubuntu 24.04 AppArmor userns settings)." >&2
  fi
fi

if [ -f "$REPO_DIR/.env" ]; then
  # Read only RCLONE_CONFIG_BASE64 cleanly without sourcing arbitrary lines
  RCLONE_B64="$(uv run python -c "from dotenv import dotenv_values; print(dotenv_values('.env').get('RCLONE_CONFIG_BASE64', ''))")"
  if [ -n "$RCLONE_B64" ]; then
    mkdir -p "$HOME/.config/rclone"
    printf '%s' "$RCLONE_B64" | base64 -d > "$HOME/.config/rclone/rclone.conf"
    chmod 600 "$HOME/.config/rclone/rclone.conf"
    echo "Configured headless rclone at $HOME/.config/rclone/rclone.conf"
    rclone lsd gdrive:MiniAgent 2>/dev/null || echo "Note: gdrive:MiniAgent not created yet (will be created on first copy)."
  fi
else
  echo "Note: .env not found in $REPO_DIR. Copy .env (chmod 600) and re-run bash scripts/jarvis_labs.sh."
fi

echo "Bootstrap complete."
