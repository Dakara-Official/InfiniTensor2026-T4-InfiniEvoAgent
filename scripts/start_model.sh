#!/usr/bin/env bash
# InfiniEvoAgent start_model.sh — launch local self-hosted InfiniLM OpenAI server (loopback 127.0.0.1 only)
# Supports auto-detection across NVIDIA CUDA, MetaX MACA, and CPU, GPU_ID pinning,
# automatic --awq/--gptq quantization flags, and REQUIRE_ZERO_TORCH=1 zero-Torch mode.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
[ -f "$HERE/env.sh" ] && source "$HERE/env.sh"
PY="${EVO_PYTHON:-python3}"

MODEL_PATH="${HOST_MODEL_PATH:-${MODEL_PATH:?MODEL_PATH or HOST_MODEL_PATH must be set}}"
PORT="${PORT:-8120}"
DEVICE="${DEVICE:-auto}"
if [ "$DEVICE" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    DEVICE="nvidia"
  elif command -v mx-smi >/dev/null 2>&1; then
    DEVICE="metax"
  else
    DEVICE="cpu"
  fi
fi
[ "$DEVICE" = "cuda" ] && DEVICE="nvidia"

GPU_ID="${GPU_ID:-0}"
DTYPE="${DTYPE:-$([ "$DEVICE" = "nvidia" ] && echo float16 || echo bfloat16)}"
CTX_LEN="${CTX_LEN:-16384}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
PARSER="${PARSER:-hermes}"
ATTN="${ATTN:-$([ "$DEVICE" = "nvidia" ] && echo flash-attn || echo default)}"
REQUIRE_ZERO_TORCH="${REQUIRE_ZERO_TORCH:-0}"
LOG_DIR="${MODEL_LOG_DIR:-$REPO_ROOT/.runtime/server}"
mkdir -p "$LOG_DIR"

if [ -f "$LOG_DIR/server.pid" ] && kill -0 "$(cat "$LOG_DIR/server.pid")" 2>/dev/null; then
  echo "start_model.sh: server already running (pid $(cat "$LOG_DIR/server.pid"))" >&2
  exit 1
fi

WORKDIR="${WORKDIR:-$REPO_ROOT/.runtime}"
HOST_E="${HOST_ENGINE_DIR:-${WORKDIR}/host_engine}"
HOST_W="${HOST_INFINILM_DIR:-${HOST_ENGINE_SRC:-$HOST_E/src/InfiniLM}}"
HOST_PREFIX="${HOST_ENGINE_INSTALL:-${TARGET_DEPS_PREFIX:-${WORKDIR}/deps_install}}"
[ -d "$HOST_W/python" ] || { echo "start_model.sh: ERROR missing host InfiniLM source at $HOST_W/python (set HOST_INFINILM_DIR or HOST_ENGINE_SRC)" >&2; exit 2; }
[ -d "$HOST_PREFIX/lib" ] || { echo "start_model.sh: ERROR missing host InfiniLM install libs at $HOST_PREFIX/lib (set HOST_ENGINE_INSTALL or TARGET_DEPS_PREFIX)" >&2; exit 2; }

SMOKE_HELPER="${SMOKE_HELPER:-$HERE/wait_and_smoke_server.py}"
[ -f "$SMOKE_HELPER" ] || { echo "start_model.sh: ERROR missing wait_and_smoke_server.py at $SMOKE_HELPER" >&2; exit 2; }

TL=""
if [ "$REQUIRE_ZERO_TORCH" != "1" ] && [ "$DEVICE" != "cpu" ]; then
  TL="$("$PY" -c 'import torch,os;print(os.path.dirname(torch.__file__)+"/lib")' 2>/dev/null || true)"
fi

# Record model weight SHA-256 manifest (dereference symlinks via find -L)
WM="$LOG_DIR/weights.sha256"
WM_FP="# $MODEL_PATH | $(cd "$MODEL_PATH" && find -L . -maxdepth 1 -type f \( -name '*.safetensors' -o -name '*.json' -o -name '*.txt' \) -printf '%f:%s:%T@\n' | sort | sha256sum | cut -d' ' -f1)"
if [ ! -s "$WM" ] || [ "$(head -n1 "$WM" 2>/dev/null)" != "$WM_FP" ]; then
  { echo "$WM_FP"; (cd "$MODEL_PATH" && find -L . -maxdepth 1 -type f \( -name '*.safetensors' -o -name '*.json' -o -name '*.txt' \) -print0 | sort -z | xargs -0 sha256sum); } > "$WM.tmp"
  mv "$WM.tmp" "$WM"
fi

EXTRA_ARGS=()
case "${MODEL_PATH,,}" in
  *awq*) EXTRA_ARGS+=(--awq) ;;
  *gptq*) EXTRA_ARGS+=(--gptq) ;;
esac
if [ -n "${EXTRA_SERVER_FLAGS:-}" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARGS+=(${EXTRA_SERVER_FLAGS})
fi

GPU_ENV=()
if [ "$DEVICE" = "nvidia" ]; then
  GPU_ENV+=(CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU_ID}")
elif [ "$DEVICE" = "metax" ]; then
  GPU_ENV+=(MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-$GPU_ID}")
fi

setsid env \
  ${GPU_ENV[@]+"${GPU_ENV[@]}"} \
  INFINI_ROOT="$HOST_PREFIX" \
  INFINILM_CXX11_ABI="${INFINILM_CXX11_ABI:-1}" \
  INFINI_OPS_TRACE_CALLS=0 \
  INFINILM_SERVER_REQUEST_TIMEOUT="${INFINILM_SERVER_REQUEST_TIMEOUT:-600}" \
  PYTHONPATH="$HOST_W/python" \
  LD_LIBRARY_PATH="$HOST_W/python/infinilm/_lib:$HOST_PREFIX/lib${TL:+:$TL}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$PY" -B -c "import runpy, sys
if '${REQUIRE_ZERO_TORCH}' != '1' and '${DEVICE}' != 'cpu':
    try:
        import torch
    except ImportError:
        pass
sys.argv = ['infinilm.server.inference_server'] + sys.argv[1:]
runpy.run_module('infinilm.server.inference_server', run_name='__main__', alter_sys=True)" \
    --model "$MODEL_PATH" --device "$DEVICE" --dtype "$DTYPE" \
    --host 127.0.0.1 --port "$PORT" --tp "${HOST_TP:-1}" \
    --attn "$ATTN" --max-cache-len "$CTX_LEN" \
    --max-new-tokens "$MAX_NEW_TOKENS" --max-batch-size 1 \
    --temperature 0 --top-k 1 --top-p 1 \
    --tool-call-parser "$PARSER" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  > "$LOG_DIR/server.log" 2>&1 < /dev/null &
SERVER_PID=$!
echo "$SERVER_PID" > "$LOG_DIR/server.pid"

if ! "$PY" -B "$SMOKE_HELPER" --url "http://127.0.0.1:${PORT}" \
     --pid "$SERVER_PID" --timeout "${STARTUP_TIMEOUT:-360}" --out-probe "$LOG_DIR/startup_probe.json"; then
  echo "start_model.sh: server failed health/smoke; see $LOG_DIR/server.log" >&2
  kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
  exit 1
fi
echo "start_model.sh: ready pid=$SERVER_PID port=$PORT gpu=$GPU_ID device=$DEVICE ctx=$CTX_LEN model=$MODEL_PATH zero_torch=$REQUIRE_ZERO_TORCH" >&2
