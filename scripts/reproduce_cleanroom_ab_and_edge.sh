#!/usr/bin/env bash
# Clean-Room Patch Apply + Exclusive-GPU 8-Pair Interleaved A/B + Live Edge Deploy Verify (v5.4)
# Usage:
#   bash reproduce_cleanroom_ab_and_edge.sh <cumulative_patch_file> <out_dir> [--calibration] [--force]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$HERE/env.sh" ] && source "$HERE/env.sh"

PATCH_FILE="${1:?patch file required}"
OUT_DIR="${2:?output dir required}"
shift 2
CALIBRATION=0
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --calibration) CALIBRATION=1; shift ;;
    --force) FORCE=1; shift ;;
    *) echo "[cleanroom] Unknown option: $1" >&2; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$HERE/.." && pwd)"
WORKDIR="${WORKDIR:-${REPO_ROOT}/.runtime}"
GPU_ID="${GPU_ID:-${MACA_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}}"
EVO_DIR="${EVO_AGENT_DIR:-$REPO_ROOT}"
[ -d "$EVO_DIR/infinievo" ] || EVO_DIR="${WORKDIR}/evo_agent"
DEPS_PREFIX="${TARGET_DEPS_PREFIX:-${WORKDIR}/deps_install}"
MODEL_PATH="${MODEL_PATH:?MODEL_PATH must be set (e.g. /path/to/Qwen3-8B)}"
SRC_REPO="${TARGET_REPO:-${WORKDIR}/target_infinilm}"
EDGE_DIR="${EDGE_DEPLOY_DIR:-${HERE}/../edge}"
[ -d "${EDGE_DIR}" ] || EDGE_DIR="${WORKDIR}/edge_deploy"
BASELINE_REV="${BASELINE_REV:-3d46cab0e71b895d331c0edd5ba45df6f09d1b62}"
PY="${EVO_PYTHON:-python3}"

# Fail closed if PATCH_FILE is missing or empty unless explicit --calibration flag is provided
if [ "$CALIBRATION" -eq 0 ]; then
  if [ ! -f "${PATCH_FILE}" ] || [ ! -s "${PATCH_FILE}" ]; then
    echo "[cleanroom] FATAL: patch file missing or empty: ${PATCH_FILE} (pass --calibration for explicit A/A calibration)" >&2
    exit 2
  fi
fi

PATCH_ABS="$(realpath "${PATCH_FILE}")"
OUT_ABS="$(realpath -m "${OUT_DIR}")"
BASE_CLONE="${OUT_ABS}/cleanroom_base"
OPT_CLONE="${OUT_ABS}/cleanroom_evolved"
mkdir -p "${OUT_ABS}"

PATCH_SHA="EMPTY_CALIBRATION"
if [ -s "${PATCH_ABS}" ]; then
  PATCH_SHA="$(sha256sum "${PATCH_ABS}" | awk '{print $1}')"
fi
echo "[cleanroom] GPU_ID=${GPU_ID} patch=${PATCH_ABS} sha256=${PATCH_SHA} bytes=$(wc -c < "${PATCH_ABS}")"

# 1. Guard existing clean-room clones against silent overwrite unless --force
if [ "$FORCE" -eq 0 ] && { [ -e "${BASE_CLONE}" ] || [ -e "${OPT_CLONE}" ]; }; then
  echo "[cleanroom] FATAL: ${BASE_CLONE} or ${OPT_CLONE} already exists; refusing to overwrite without --force." >&2
  exit 2
fi
rm -rf "${BASE_CLONE}" "${OPT_CLONE}"
git clone --local --no-hardlinks "${SRC_REPO}" "${BASE_CLONE}"
git -C "${BASE_CLONE}" checkout -q "${BASELINE_REV}"
[ -d "${SRC_REPO}/third_party" ] && rm -rf "${BASE_CLONE}/third_party" && cp -a "${SRC_REPO}/third_party" "${BASE_CLONE}/third_party"
[ -d "${SRC_REPO}/.git/modules" ] && [ ! -d "${BASE_CLONE}/.git/modules" ] && cp -a "${SRC_REPO}/.git/modules" "${BASE_CLONE}/.git/modules"

git clone --local --no-hardlinks "${SRC_REPO}" "${OPT_CLONE}"
git -C "${OPT_CLONE}" checkout -q "${BASELINE_REV}"
[ -d "${SRC_REPO}/third_party" ] && rm -rf "${OPT_CLONE}/third_party" && cp -a "${SRC_REPO}/third_party" "${OPT_CLONE}/third_party"
[ -d "${SRC_REPO}/.git/modules" ] && [ ! -d "${OPT_CLONE}/.git/modules" ] && cp -a "${SRC_REPO}/.git/modules" "${OPT_CLONE}/.git/modules"

for cl in "${BASE_CLONE}" "${OPT_CLONE}"; do
  cat >> "${cl}/.git/info/exclude" << 'EXC'
python/_infinilm*.so
python/infinilm/_lib/libinfinilm_runtime.so
build/
.xmake/
EXC
done

# 2. Strictly validate & apply patch (or run explicit calibration)
if [ "$CALIBRATION" -eq 0 ]; then
  echo "[cleanroom] Checking & applying cumulative patch via git apply --check..."
  git -C "${OPT_CLONE}" apply --check "${PATCH_ABS}"
  git -C "${OPT_CLONE}" apply --stat "${PATCH_ABS}" | tee "${OUT_ABS}/git_apply_stat.log"
  git -C "${OPT_CLONE}" apply "${PATCH_ABS}"
  git -C "${OPT_CLONE}" diff > "${OUT_ABS}/regenerated_cleanroom.diff"
  cmp -s "${PATCH_ABS}" "${OUT_ABS}/regenerated_cleanroom.diff" || {
    echo "[cleanroom] FATAL: regenerated git diff does not match input patch byte-for-byte!" >&2
    exit 2
  }
  git -C "${OPT_CLONE}" add -A
  git -C "${OPT_CLONE}" -c user.name="InfiniEvoAgent CleanRoom" -c user.email="evo@local" \
    commit -m "cleanroom: apply autonomous evolved cumulative patch"
  OPT_TREE="$(git -C "${OPT_CLONE}" rev-parse 'HEAD^{tree}')"
  echo "[cleanroom] git apply --check + byte-identical diff + commit SUCCEEDED (tree=${OPT_TREE})" | tee -a "${OUT_ABS}/git_apply_stat.log"
else
  echo "[cleanroom] Explicit --calibration mode (A/A noise baseline)"
fi

build_clone() {
  local repo="$1"
  local logf="$2"
  echo "[cleanroom] Building ${repo}..."
  (
    cd "${repo}"
    export INFINI_ROOT="${DEPS_PREFIX}"
    export INFINILM_CXX11_ABI="${INFINILM_CXX11_ABI:-1}"
    PYINC="$("$PY" -c 'import sysconfig;print(sysconfig.get_paths()["include"])')"
    PBINC="$("$PY" -c 'import pybind11;print(pybind11.get_include())')"
    export CPATH="${PYINC}${MACA_INCLUDE_DIR:+:$MACA_INCLUDE_DIR}"
    [ -d /opt/maca/include ] && export CPATH="${CPATH}:/opt/maca/include"
    export CPLUS_INCLUDE_PATH="${CPATH}"
    export PYTHON_INCLUDE_DIR="${PYINC}"
    export PYBIND11_INCLUDE="${PBINC}"
    export XMAKE_ROOT=y
    export XMAKE_GLOBALDIR="${XMAKE_GLOBALDIR:-${WORKDIR}/xmake_global}"
    xmake f -m release --cxx11-abi=1 -y
    xmake build -j8 infinilm_runtime _infinilm
    xmake install infinilm_runtime _infinilm
  ) > "${logf}" 2>&1
}

build_clone "${BASE_CLONE}" "${OUT_ABS}/build_cleanroom_base.log"
build_clone "${OPT_CLONE}" "${OUT_ABS}/build_cleanroom_evolved.log"

echo "[cleanroom] Pre-flight exclusive GPU check:"
if command -v mx-smi >/dev/null 2>&1; then
  mx-smi | tee "${OUT_ABS}/preflight_mxsmi.log"
elif command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi | tee "${OUT_ABS}/preflight_nvidiasmi.log"
fi

AB_PAIRS="${AB_PAIRS:-8}"
echo "[cleanroom] Running ${AB_PAIRS}-pair ($((AB_PAIRS * 2))-process) interleaved exclusive-GPU verify-ab..."
PYTHONPATH="${EVO_DIR}" "$PY" -m infinievo verify-ab \
  --baseline-repo "${BASE_CLONE}" \
  --evolved-repo "${OPT_CLONE}" \
  --deps-prefix "${DEPS_PREFIX}" \
  --model-path "${MODEL_PATH}" \
  --device "${DEVICE:-metax}" \
  --dtype "${DTYPE:-bfloat16}" \
  --gpu-id "${GPU_ID}" \
  --max-cache-len 2048 \
  --pairs "${AB_PAIRS}" \
  --repeats "${AB_REPEATS:-4}" \
  --out-json "${OUT_ABS}/ab_verification.json" \
  2>&1 | tee "${OUT_ABS}/ab_verification.log"

echo "[cleanroom] Running live edge deploy_and_verify.sh under edge_c550_lowvram.env (base vs evolved, inherit-defaults=1)..."
EDGE_INHERIT_DEFAULTS=1 MACA_VISIBLE_DEVICES="${GPU_ID}" bash "${EDGE_DIR}/deploy_and_verify.sh" \
  --source-dir "${BASE_CLONE}" \
  --prefix "${DEPS_PREFIX}" \
  --model-path "${MODEL_PATH}" \
  --profile "${EDGE_DIR}/profiles/edge_c550_lowvram.env" \
  --out-json "${OUT_ABS}/edge_c550_base.json" \
  2>&1 | tee "${OUT_ABS}/edge_c550_base.log"

EDGE_INHERIT_DEFAULTS=1 MACA_VISIBLE_DEVICES="${GPU_ID}" bash "${EDGE_DIR}/deploy_and_verify.sh" \
  --source-dir "${OPT_CLONE}" \
  --prefix "${DEPS_PREFIX}" \
  --model-path "${MODEL_PATH}" \
  --profile "${EDGE_DIR}/profiles/edge_c550_lowvram.env" \
  --out-json "${OUT_ABS}/edge_c550_evolved.json" \
  2>&1 | tee "${OUT_ABS}/edge_c550_evolved.log"

# Strict non-removable full edge parity check (exact 2 single prompts + 4 batch4 rows; safe under python -O)
"$PY" - "${OUT_ABS}/edge_c550_base.json" "${OUT_ABS}/edge_c550_evolved.json" << 'PY'
import json, sys

def fail(msg):
    sys.stderr.write(f"[edge_verify] FAIL: {msg}\n")
    raise SystemExit(2)

with open(sys.argv[1], "r", encoding="utf-8") as f:
    b = json.load(f)
with open(sys.argv[2], "r", encoding="utf-8") as f:
    e = json.load(f)
if b.get("ok") is not True or e.get("ok") is not True:
    fail("Non-ok edge report")
brs, ers = b.get("results"), e.get("results")
if not isinstance(brs, list) or not isinstance(ers, list) or len(brs) != 2 or len(ers) != 2:
    fail(f"Single-request count mismatch: expected 2 vs 2, got base={len(brs or [])} evolved={len(ers or [])}")
single_toks = 0
for i, (br, er) in enumerate(zip(brs, ers)):
    if br.get("prompt_idx") != i or er.get("prompt_idx") != i:
        fail(f"prompt_idx mismatch at {i}: base={br.get('prompt_idx')} evolved={er.get('prompt_idx')}")
    bt, et = br.get("token_ids"), er.get("token_ids")
    if not isinstance(bt, list) or not bt or bt != et:
        fail(f"Single-request token mismatch at prompt {i}")
    single_toks += len(bt)

bb4, eb4 = b.get("batch4"), e.get("batch4")
if not isinstance(bb4, dict) or not isinstance(eb4, dict):
    fail("Missing batch4 block")
brows = bb4.get("token_ids_per_prompt")
erows = eb4.get("token_ids_per_prompt")
if not isinstance(brows, list) or not isinstance(erows, list) or len(brows) != 4 or len(erows) != 4:
    fail(f"Batch4 row count mismatch: expected 4 vs 4, got base={len(brows or [])} evolved={len(erows or [])}")
batch_toks = 0
for j, (brow, erow) in enumerate(zip(brows, erows)):
    if not isinstance(brow, list) or not brow or brow != erow:
        fail(f"Batch4 token mismatch on row {j}")
    batch_toks += len(brow)

print(f"[edge_verify] Strict bit-exact greedy parity PASS: single={single_toks} + batch4={batch_toks} = {single_toks + batch_toks} tokens")
PY

echo "[cleanroom] ALL CLEAN-ROOM A/B + EDGE VERIFY PASSED at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
