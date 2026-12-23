# InfiniEvoAgent v4.7.0 runtime environment (parameterized; sourced by automation scripts)
export WORKDIR="${WORKDIR:-/data/contest/t4-agent-p2}"
[ -n "${MACA_ENV_SCRIPT:-}" ] && [ -f "${MACA_ENV_SCRIPT}" ] && source "${MACA_ENV_SCRIPT}"
[ -z "${MACA_ENV_SCRIPT:-}" ] && [ -f /data/contest/env_maca_common.sh ] && source /data/contest/env_maca_common.sh
[ -n "${T4_VENV:-}" ] && [ -f "${T4_VENV}/bin/activate" ] && source "${T4_VENV}/bin/activate"
[ -z "${T4_VENV:-}" ] && [ -f /data/contest/venvs/t4/bin/activate ] && source /data/contest/venvs/t4/bin/activate
export MACA_VISIBLE_DEVICES="${MACA_VISIBLE_DEVICES:-1}"
export HOST_ENGINE_DIR="${HOST_ENGINE_DIR:-${WORKDIR}/host_engine}"
export HOST_ENGINE_INSTALL="${HOST_ENGINE_INSTALL:-${WORKDIR}/deps_install}"
export TARGET_REPO="${TARGET_REPO:-${WORKDIR}/target_infinilm}"
export TARGET_DEPS_PREFIX="${TARGET_DEPS_PREFIX:-${WORKDIR}/deps_install}"
export MODEL_PATH="${MODEL_PATH:-/mnt/moark-models/Qwen3-8B}"
export HOST_MODEL_PATH="${HOST_MODEL_PATH:-${MODEL_PATH}}"
export INFINILM_CXX11_ABI="${INFINILM_CXX11_ABI:-1}"
export INFINI_OPS_TRACE_CALLS="${INFINI_OPS_TRACE_CALLS:-0}"
export EVO_PYTHON="${EVO_PYTHON:-python3}"
