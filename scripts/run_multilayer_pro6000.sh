#!/usr/bin/env bash
# Self-Contained Live 100%-Local 27B Multi-Layer (Engine + C++/CUDA Kernel + Build) RLCR Campaign (v5.4)
# Executes unattended on single-GPU NVIDIA CUDA hosts (auto-detects A100-SXM4-80GB sm_80 or
# RTX PRO 6000 Blackwell sm_120) with ZERO external APIs:
#   1. Auto-detects GPU compute capability & VRAM to size local zero-Torch 27B host KV pool safely
#   2. Starts local zero-Torch QuantTrio/Qwen3.5-27B-AWQ (or Qwen3.8-27B W4) on http://127.0.0.1:8120
#   3. Runs InfiniEvoAgent v5.4 Humanize RLCR across engine,kernel,build_runtime layers with
#      line_range/unified_diff C++ editor, lexer delimiter gate, truncation recovery,
#      3D Pareto UCB1 archive, 24 deterministic gates, and isolated 27B Reviewer
#   4. Verifies SHA-256 EventLedger, distills L3 empirical InfiniWiki card, runs 24GB/16GB/12GB
#      edge conformance suite, builds deterministic OCI edge layer, and renders offline HTML dashboard.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
[ -f "$HERE/env.sh" ] && source "$HERE/env.sh"
PY="${EVO_PYTHON:-python3}"

HOST_INFINILM_DIR="${HOST_INFINILM_DIR:?HOST_INFINILM_DIR required (InfiniLM with host AWQ support)}"
HOST_MODEL_PATH="${HOST_MODEL_PATH:?HOST_MODEL_PATH required (e.g. QuantTrio/Qwen3.5-27B-AWQ)}"
TARGET_REPO="${TARGET_REPO:?TARGET_REPO required (clean InfiniLM@3d46cab0 clone)}"
DEPS_PREFIX="${TARGET_DEPS_PREFIX:?TARGET_DEPS_PREFIX required}"
TARGET_MODEL_PATH="${TARGET_MODEL_PATH:?TARGET_MODEL_PATH required (e.g. Qwen3-8B or Qwen3-8B-AWQ)}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/v54_multilayer_pro6000}"
PORT="${PORT:-8120}"
ROUNDS="${ROUNDS:-12}"
LAYERS="${LAYERS:-engine,kernel,build_runtime}"
EDGE_PROFILE="${EDGE_PROFILE:-$ROOT/edge/profiles/edge_cuda_pro6000_paged.env}"
MAX_TOKENS_BUDGET="${MAX_TOKENS_BUDGET:-600000}"
BUILDER_MAX_TOKENS="${BUILDER_MAX_TOKENS:-4096}"
KERNEL_MAX_TOKENS="${KERNEL_MAX_TOKENS:-6144}"
MAX_HUNK_LINES="${MAX_HUNK_LINES:-160}"
OBJECTIVE="${OBJECTIVE:-Optimize InfiniLM end-to-end edge inference decode throughput, cold-start latency, and VRAM footprint across Python engine and C++/CUDA kernel layers while preserving bit-exact greedy parity and zero-Torch linkage.}"

mkdir -p "$OUTPUT_DIR"
export PYTHONDONTWRITEBYTECODE=1
export INFINIEVO_LOCAL_ONLY=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

GPU_ID="${GPU_ID:-0}"
GPU_NAME="unknown"
GPU_MEM_MIB="0"
GPU_CAP="unknown"
if command -v nvidia-smi >/dev/null 2>&1; then
  IFS=',' read -r GPU_NAME GPU_MEM_MIB GPU_CAP < <(
    nvidia-smi -i "$GPU_ID" --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null | head -n 1
  ) || true
  GPU_NAME="$(echo "${GPU_NAME:-unknown}" | xargs)"
  GPU_MEM_MIB="$(echo "${GPU_MEM_MIB:-0}" | xargs)"
  GPU_CAP="$(echo "${GPU_CAP:-unknown}" | xargs)"
fi
CUDA_SM="sm_${GPU_CAP//./}"
export INFINIEVO_CUDA_SM="$CUDA_SM"
if [ -z "${HOST_NUM_BLOCKS:-}" ]; then
  if [ "${GPU_MEM_MIB:-0}" -ge 85000 ] 2>/dev/null; then
    HOST_NUM_BLOCKS=192
  else
    HOST_NUM_BLOCKS=96
  fi
fi
HOST_BLOCK_SIZE="${HOST_BLOCK_SIZE:-256}"
HOST_MAX_CACHE_LEN="${HOST_MAX_CACHE_LEN:-$((HOST_NUM_BLOCKS * HOST_BLOCK_SIZE))}"
echo "[multilayer-campaign] Detected GPU[$GPU_ID]: ${GPU_NAME} (${GPU_MEM_MIB} MiB, ${CUDA_SM}) -> HOST_NUM_BLOCKS=${HOST_NUM_BLOCKS} (max_cache_len=${HOST_MAX_CACHE_LEN})"

HOST_PID=""
cleanup() {
  if [ -n "$HOST_PID" ] && kill -0 "$HOST_PID" 2>/dev/null; then
    echo "[multilayer-campaign] Stopping local 27B InfiniLM server (PID=$HOST_PID)..."
    kill -TERM "$HOST_PID" 2>/dev/null || true
    wait "$HOST_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[multilayer-campaign] Launching local 27B InfiniLM OpenAI server on 127.0.0.1:${PORT}..."
HOST_EXTRA_ARGS=()
case "${HOST_MODEL_PATH,,}" in
  *awq*) HOST_EXTRA_ARGS+=(--awq) ;;
  *gptq*) HOST_EXTRA_ARGS+=(--gptq) ;;
esac
(
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  export INFINI_ROOT="$DEPS_PREFIX"
  export PYTHONPATH="$HOST_INFINILM_DIR/python"
  export LD_LIBRARY_PATH="$HOST_INFINILM_DIR/python/infinilm/_lib:$DEPS_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  exec "$PY" -B -m infinilm.server.inference_server \
    --model "$HOST_MODEL_PATH" \
    --device nvidia \
    --dtype float16 \
    --attn flash-attn \
    --enable-paged-attn \
    --num-blocks "$HOST_NUM_BLOCKS" \
    --block-size "$HOST_BLOCK_SIZE" \
    --max-cache-len "$HOST_MAX_CACHE_LEN" \
    --max-batch-size 1 \
    --disable-prefix-caching \
    "${HOST_EXTRA_ARGS[@]}" \
    --host 127.0.0.1 \
    --port "$PORT"
) > "$OUTPUT_DIR/host_server.log" 2>&1 &
HOST_PID=$!

echo "[multilayer-campaign] Waiting for local server http://127.0.0.1:${PORT}/v1/models (PID=$HOST_PID)..."
SERVER_READY=0
for _ in $(seq 1 120); do
  if "$PY" -B -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/v1/models', timeout=2)" 2>/dev/null; then
    echo "[multilayer-campaign] Local 27B InfiniLM server READY."
    SERVER_READY=1
    break
  fi
  if ! kill -0 "$HOST_PID" 2>/dev/null; then
    echo "[multilayer-campaign] ERROR: local 27B server exited early. Tail of host_server.log:" >&2
    tail -n 40 "$OUTPUT_DIR/host_server.log" >&2 || true
    exit 1
  fi
  sleep 1
done
if [ "$SERVER_READY" -ne 1 ]; then
  echo "[multilayer-campaign] ERROR: local 27B server did not become ready within 120s." >&2
  tail -n 40 "$OUTPUT_DIR/host_server.log" >&2 || true
  exit 1
fi

echo "[multilayer-campaign] Starting multi-layer RLCR campaign (ROUNDS=$ROUNDS, LAYERS=$LAYERS)..."
export PYTHONPATH="$ROOT/infinievo/_guard:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
EXTRA_RUN_ARGS=()
[ -n "${ALLOWED_GPU_PIDS:-}" ] && EXTRA_RUN_ARGS+=(--allowed-gpu-pids "$ALLOWED_GPU_PIDS")
"$PY" -B -m infinievo run \
  --target-repo "$TARGET_REPO" \
  --deps-prefix "$DEPS_PREFIX" \
  --model-path "$TARGET_MODEL_PATH" \
  --edge-profile "$EDGE_PROFILE" \
  --output-dir "$OUTPUT_DIR" \
  --server-url "http://127.0.0.1:${PORT}" \
  --device cuda \
  --gpu-id "$GPU_ID" \
  --host-server-pid "$HOST_PID" \
  "${EXTRA_RUN_ARGS[@]}" \
  --layers "$LAYERS" \
  --rounds "$ROUNDS" \
  --max-tokens-budget "$MAX_TOKENS_BUDGET" \
  --builder-max-tokens "$BUILDER_MAX_TOKENS" \
  --kernel-max-tokens "$KERNEL_MAX_TOKENS" \
  --max-hunk-lines "$MAX_HUNK_LINES" \
  --require-zero-torch \
  --thinking-mode off \
  --objective "$OBJECTIVE"

echo "[multilayer-campaign] Verifying SHA-256 EventLedger & running Stage-3 distillation/conformance/OCI..."
"$PY" -B -m infinievo verify-chain --run-dir "$OUTPUT_DIR"
"$PY" -B -m infinievo wiki distill --run-dir "$OUTPUT_DIR" --out-dir "$OUTPUT_DIR/distilled_wiki"
"$PY" -B -m infinievo autotune conformance --repo-root "$ROOT" --out-dir "$OUTPUT_DIR/conformance"
OCI_PATCH_ARG=()
[ -f "$OUTPUT_DIR/cumulative.patch" ] && OCI_PATCH_ARG=(--patch "$OUTPUT_DIR/cumulative.patch")
bash "$ROOT/docker/build_oci_layer.sh" --backend cuda --out-dir "$OUTPUT_DIR/oci_cuda" "${OCI_PATCH_ARG[@]}"
"$PY" -B "$ROOT/scripts/render_dashboard.py" --repo-root "$ROOT" --run-dir "$OUTPUT_DIR" --out "$OUTPUT_DIR/dashboard.html"

echo "[multilayer-campaign] COMPLETE — all verified artifacts saved in $OUTPUT_DIR"
