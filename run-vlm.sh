#!/usr/bin/env bash

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${ENV_FILE:-$REPO_DIR/.env.vlm}"
VENV="${VLM_VENV:-$REPO_DIR/.venv-vlm}"
SERVICE="${VLM_SERVICE_NAME:-vllm}"
SESSION_NAME="${TMUX_SESSION_NAME:-$(basename "$REPO_DIR")-${SERVICE}}"
LOG_DIR="${LOG_DIR:-$HOME/logs/$(basename "$REPO_DIR")}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/${SERVICE}.log}"
# Loopback only: the demo calls the VLM on 127.0.0.1, and vLLM has no API key. HOST=0.0.0.0 exposes it.
HOST="${HOST:-127.0.0.1}"

mkdir -p "$LOG_DIR"

if [ -f "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

QWEN_URL="${QWEN_URL:-http://127.0.0.1:8012/v1}"
MODEL_NAME="${VLM_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
VLLM_PORT="$(printf '%s' "$QWEN_URL" | grep -oE ':[0-9]+' | head -n 1 | tr -d ':')"
VLLM_PORT="${VLLM_PORT:-8012}"
GPU_UTIL_VALUE="${GPU_UTIL:-0.7}"
MAX_MODEL_LEN_VALUE="${MAX_MODEL_LEN:-16384}"
# The demo sends one request at a time; vLLM's default (1024) can't fit hybrid models such as Qwen3.6.
MAX_NUM_SEQS_VALUE="${MAX_NUM_SEQS:-32}"
# CUDA graphs speed up decoding; ENFORCE_EAGER=1 turns them off (less memory, faster start).
EAGER_FLAG=""
if [ "${ENFORCE_EAGER:-0}" = "1" ]; then
  EAGER_FLAG="--enforce-eager"
fi

if [ ! -x "$VENV/bin/python" ]; then
  echo "No vLLM environment at $VENV. Run ./setup-vlm.sh first." >&2
  exit 1
fi

tmux kill-session -t "$SESSION_NAME" 2>/dev/null || true
fuser -k "$VLLM_PORT/tcp" 2>/dev/null || true

echo "Launching $SESSION_NAME on port $VLLM_PORT (venv: $VENV, logs: $LOG_FILE)"

tmux new-session -d -s "$SESSION_NAME" "bash -c '
  export HF_HOME=\"${HF_HOME:-$HOME/.cache/huggingface}\"
  # vLLM compiles kernels with ninja, which setup-vlm.sh installs into the venv.
  export PATH=\"$VENV/bin:$PATH\"
  # FlashInfer JIT needs a full CUDA toolkit (see eval/serve.sh).
  [ -z \"\${CUDA_HOME:-}\" ] && [ -x /usr/local/cuda/bin/nvcc ] && export CUDA_HOME=/usr/local/cuda
  \"$VENV/bin/python\" -m vllm.entrypoints.openai.api_server \
    --model \"$MODEL_NAME\" \
    --host \"$HOST\" \
    --port \"$VLLM_PORT\" \
    --trust-remote-code \
    --dtype bfloat16 \
    --max-model-len \"$MAX_MODEL_LEN_VALUE\" \
    --gpu-memory-utilization \"$GPU_UTIL_VALUE\" \
    --max-num-seqs \"$MAX_NUM_SEQS_VALUE\" \
    $EAGER_FLAG 2>&1 | tee \"$LOG_FILE\"
'"

echo "Session: $SESSION_NAME"
echo "Logs: $LOG_FILE"
echo "Attach with: tmux attach -t $SESSION_NAME"
