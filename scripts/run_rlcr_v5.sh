#!/usr/bin/env bash
# One-command live Humanize RLCR runner for InfiniEvoAgent v5.3 (CUDA / MetaX / CPU)
# All Builder & Reviewer calls route 100% to local InfiniLM on 127.0.0.1.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
[ -f "$HERE/env.sh" ] && source "$HERE/env.sh"
PY="${EVO_PYTHON:-python3}"

TARGET_REPO="${TARGET_REPO:?TARGET_REPO required}"
DEPS_PREFIX="${TARGET_DEPS_PREFIX:?TARGET_DEPS_PREFIX required}"
MODEL_PATH="${MODEL_PATH:?MODEL_PATH required}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR required}"
DEVICE="${DEVICE:-cuda}"
GPU_ID="${GPU_ID:-${CUDA_VISIBLE_DEVICES:-${MACA_VISIBLE_DEVICES:-0}}}"
SERVER_URL="${SERVER_URL:-http://127.0.0.1:8120}"
EXPECTED_MODEL="${EXPECTED_MODEL:-}"
EDGE_PROFILE="${EDGE_PROFILE:-$ROOT/edge/profiles/edge_c550_lowvram.env}"
ROUNDS="${ROUNDS:-4}"
LAYERS="${LAYERS:-engine,kernel,build_runtime}"
HOST_SERVER_PID="${HOST_SERVER_PID:-}"
THINKING_MODE="${THINKING_MODE:-adaptive}"
REQUIRE_ZERO_TORCH="${REQUIRE_ZERO_TORCH:-0}"
MIN_GAIN="${MIN_GAIN:-}"
VRAM_BUDGET_MIB="${VRAM_BUDGET_MIB:-}"
OBJECTIVE="${OBJECTIVE:-}"

EXTRA=()
[ -n "$EXPECTED_MODEL" ] && EXTRA+=(--expected-model "$EXPECTED_MODEL")
[ -n "$HOST_SERVER_PID" ] && EXTRA+=(--host-server-pid "$HOST_SERVER_PID")
[ -n "$THINKING_MODE" ] && EXTRA+=(--thinking-mode "$THINKING_MODE")
[ "$REQUIRE_ZERO_TORCH" = "1" ] && EXTRA+=(--require-zero-torch)
[ -n "$MIN_GAIN" ] && EXTRA+=(--min-gain "$MIN_GAIN")
[ -n "$VRAM_BUDGET_MIB" ] && EXTRA+=(--vram-budget-mib "$VRAM_BUDGET_MIB")
[ -n "$OBJECTIVE" ] && EXTRA+=(--objective "$OBJECTIVE")

export PYTHONPATH="$ROOT/infinievo/_guard:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export INFINIEVO_LOCAL_ONLY=1
export PYTHONDONTWRITEBYTECODE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

"$PY" -B -m infinievo run \
  --target-repo "$TARGET_REPO" \
  --deps-prefix "$DEPS_PREFIX" \
  --model-path "$MODEL_PATH" \
  --edge-profile "$EDGE_PROFILE" \
  --output-dir "$OUTPUT_DIR" \
  --server-url "$SERVER_URL" \
  --device "$DEVICE" \
  --gpu-id "$GPU_ID" \
  --layers "$LAYERS" \
  --rounds "$ROUNDS" \
  "${EXTRA[@]}"

"$PY" -B -m infinievo verify-chain --run-dir "$OUTPUT_DIR"
