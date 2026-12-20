#!/bin/bash
# Start a vLLM server for one model, wait until it answers, run a command against it, stop the server.
#
#   bash scripts/start_llm_server.sh <g2b|l3b|g8b> -- <command ...>
#   bash scripts/start_llm_server.sh g2b -- python scripts/run_llm.py --set handling --scenario good --variant 'g2b_*' --seeds 0-29
#
# The command runs with LLM_BASE_URL and LLM_MODEL set. One model per GPU, one request at a time.
# Environment (all optional):
#   LLM_PYTHON     python of the environment that holds vLLM (environment_llm.yml); default: python
#   LLM_MODEL_DIR  local folder with the model weights; default: the Hugging Face repository at the pinned revision
#   LLM_PORT       default 8000
#   LLM_GPU_UTIL   share of the GPU memory given to vLLM; default 0.75
#   LLM_SERVER_LOG default llm_server.log
set -euo pipefail
case "${1:?model: g2b | l3b | g8b}" in
  g2b) REPO_ID=ibm-granite/granite-3.1-2b-instruct; REVISION=bbc2aed595bd38bd770263dc3ab831db9794441d ;;
  l3b) REPO_ID=meta-llama/Llama-3.2-3B-Instruct;    REVISION=0cb88a4f764b7a12671c53f0838cd831a0843b95 ;;
  g8b) REPO_ID=ibm-granite/granite-3.1-8b-instruct; REVISION=4009206d5fc95d2e65a7b7633e159d6e97e25d35 ;;
  *) echo "unknown model $1 (g2b | l3b | g8b)"; exit 2 ;;
esac
shift
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "no command given after --"; exit 2; }
NAME="$(basename "$REPO_ID")"
PORT="${LLM_PORT:-8000}"
LOG="${LLM_SERVER_LOG:-llm_server.log}"
if [ -n "${LLM_MODEL_DIR:-}" ]; then SOURCE=("--model" "$LLM_MODEL_DIR"); else SOURCE=("--model" "$REPO_ID" "--revision" "$REVISION"); fi
"${LLM_PYTHON:-python}" -m vllm.entrypoints.openai.api_server "${SOURCE[@]}" --served-model-name "$NAME" \
  --dtype float16 --max-model-len 8192 --gpu-memory-utilization "${LLM_GPU_UTIL:-0.75}" --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
T0=$(date +%s)
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  if ! kill -0 $SERVER_PID 2>/dev/null; then echo "the server stopped during start-up:"; tail -40 "$LOG"; exit 1; fi
  if [ $(( $(date +%s) - T0 )) -gt 2400 ]; then echo "the server is not ready after 40 minutes"; tail -40 "$LOG"; exit 1; fi
  sleep 5
done
echo "server for $NAME ready after $(( $(date +%s) - T0 )) s on port $PORT"
export LLM_BASE_URL="http://127.0.0.1:$PORT/v1" LLM_MODEL="$NAME"
"$@"
