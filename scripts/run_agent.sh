#!/usr/bin/env bash
# Canonical one-command runner for InfiniEvoAgent (CUDA / MetaX / Ascend / CPU)
# All Builder & Reviewer calls route 100% locally to self-hosted InfiniLM on 127.0.0.1.
# Usage:
#   bash scripts/run_agent.sh --target-repo <dir> --deps-prefix <dir> \
#     --model-path <dir> --output-dir <dir> [--device cuda|metax|ascend|cpu] \
#     [--gpu-id 0] [--rounds 12] [--layers engine,kernel,build_runtime] [--require-zero-torch]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
[ -f "$HERE/env.sh" ] && source "$HERE/env.sh"
PY="${EVO_PYTHON:-python3}"

TARGET_REPO="${TARGET_REPO:-}"
DEPS_PREFIX="${TARGET_DEPS_PREFIX:-}"
MODEL_PATH="${MODEL_PATH:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
DEVICE="${DEVICE:-auto}"
GPU_ID="${GPU_ID:-0}"
SERVER_URL="${SERVER_URL:-http://127.0.0.1:8120}"
EXPECTED_MODEL="${EXPECTED_MODEL:-}"
EDGE_PROFILE="${EDGE_PROFILE:-}"
ROUNDS="${ROUNDS:-12}"
LAYERS="${LAYERS:-engine,kernel,build_runtime}"
HOST_SERVER_PID="${HOST_SERVER_PID:-}"
ALLOWED_GPU_PIDS="${ALLOWED_GPU_PIDS:-}"
THINKING_MODE="${THINKING_MODE:-adaptive}"
REQUIRE_ZERO_TORCH="${REQUIRE_ZERO_TORCH:-0}"
MIN_GAIN="${MIN_GAIN:-}"
VRAM_BUDGET_MIB="${VRAM_BUDGET_MIB:-}"
OBJECTIVE="${OBJECTIVE:-}"

usage() {
  cat <<'EOF'
Usage: bash scripts/run_agent.sh [options]
  --target-repo <path>        Clean InfiniLM git clone to optimize (or env TARGET_REPO)
  --deps-prefix <path>        Installed InfiniRT/InfiniOps prefix (or env TARGET_DEPS_PREFIX)
  --model-path <path>         Target evaluation model directory (or env MODEL_PATH)
  --output-dir <path>         Output workspace directory (or env OUTPUT_DIR)
  --device <cuda|metax|ascend|cpu|auto>  Accelerator backend (default: auto)
  --gpu-id <int>              Target device index (default: 0)
  --edge-profile <path>       Edge .env profile (default: auto-selected by device)
  --server-url <url>          Local loopback InfiniLM URL (default: http://127.0.0.1:8120)
  --expected-model <name>     Expected model ID served on loopback
  --host-server-pid <pid>     Host InfiniLM server PID allowed on shared single-GPU host
  --allowed-gpu-pids <csv>    Comma-separated resident idle GPU PIDs
  --rounds <int>              Maximum RLCR rounds (default: 12)
  --layers <csv>              Allowed RSIBench layers (default: engine,kernel,build_runtime)
  --min-gain <float>          Minimum composite gain G promotion threshold
  --vram-budget-mib <int>     Optional peak VRAM ceiling in MiB
  --thinking-mode <mode>      adaptive|off|on (default: adaptive)
  --require-zero-torch        Enforce zero libtorch linkage via G-BUILD-03
  --objective <text>          Custom optimization objective
  -h, --help                  Show this help message
EOF
}

need_val() { [ $# -ge 2 ] || { echo "run_agent.sh: missing value for $1" >&2; exit 2; }; }

while [ $# -gt 0 ]; do
  case "$1" in
    --target-repo) need_val "$@"; TARGET_REPO="$2"; shift 2 ;;
    --deps-prefix) need_val "$@"; DEPS_PREFIX="$2"; shift 2 ;;
    --model-path) need_val "$@"; MODEL_PATH="$2"; shift 2 ;;
    --output-dir) need_val "$@"; OUTPUT_DIR="$2"; shift 2 ;;
    --device) need_val "$@"; DEVICE="$2"; shift 2 ;;
    --gpu-id) need_val "$@"; GPU_ID="$2"; shift 2 ;;
    --edge-profile) need_val "$@"; EDGE_PROFILE="$2"; shift 2 ;;
    --server-url) need_val "$@"; SERVER_URL="$2"; shift 2 ;;
    --expected-model) need_val "$@"; EXPECTED_MODEL="$2"; shift 2 ;;
    --host-server-pid) need_val "$@"; HOST_SERVER_PID="$2"; shift 2 ;;
    --allowed-gpu-pids) need_val "$@"; ALLOWED_GPU_PIDS="$2"; shift 2 ;;
    --rounds) need_val "$@"; ROUNDS="$2"; shift 2 ;;
    --layers) need_val "$@"; LAYERS="$2"; shift 2 ;;
    --min-gain) need_val "$@"; MIN_GAIN="$2"; shift 2 ;;
    --vram-budget-mib) need_val "$@"; VRAM_BUDGET_MIB="$2"; shift 2 ;;
    --thinking-mode) need_val "$@"; THINKING_MODE="$2"; shift 2 ;;
    --require-zero-torch) REQUIRE_ZERO_TORCH=1; shift ;;
    --objective) need_val "$@"; OBJECTIVE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "run_agent.sh: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

TARGET_REPO="${TARGET_REPO:?--target-repo or TARGET_REPO is required}"
DEPS_PREFIX="${DEPS_PREFIX:?--deps-prefix or TARGET_DEPS_PREFIX is required}"
MODEL_PATH="${MODEL_PATH:?--model-path or MODEL_PATH is required}"
OUTPUT_DIR="${OUTPUT_DIR:?--output-dir or OUTPUT_DIR is required}"

if [ "$DEVICE" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    DEVICE="cuda"
  elif command -v mx-smi >/dev/null 2>&1; then
    DEVICE="metax"
  elif command -v npu-smi >/dev/null 2>&1; then
    DEVICE="ascend"
  else
    DEVICE="cpu"
  fi
fi

if [ -z "$EDGE_PROFILE" ]; then
  case "$DEVICE" in
    cuda) EDGE_PROFILE="$ROOT/edge/profiles/edge_cuda_pro6000_paged.env" ;;
    metax) EDGE_PROFILE="$ROOT/edge/profiles/edge_c550_lowvram.env" ;;
    ascend) EDGE_PROFILE="$ROOT/edge/profiles/edge_ascend_npu.env" ;;
    cpu) EDGE_PROFILE="$ROOT/edge/profiles/edge_cpu_lowmem.env" ;;
    *) echo "run_agent.sh: unsupported device: $DEVICE" >&2; exit 2 ;;
  esac
fi

EXTRA=()
[ -n "$EXPECTED_MODEL" ] && EXTRA+=(--expected-model "$EXPECTED_MODEL")
[ -n "$HOST_SERVER_PID" ] && EXTRA+=(--host-server-pid "$HOST_SERVER_PID")
[ -n "$ALLOWED_GPU_PIDS" ] && EXTRA+=(--allowed-gpu-pids "$ALLOWED_GPU_PIDS")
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
  ${EXTRA[@]+"${EXTRA[@]}"}

"$PY" -B -m infinievo verify-chain --run-dir "$OUTPUT_DIR"
