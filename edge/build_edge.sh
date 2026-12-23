#!/usr/bin/env bash
# Portable InfiniLM Edge Build Script (supports cpu, metax, cuda, ascend; x86_64 & aarch64, v4.7.0)
# Usage:
#   ./build_edge.sh --source-dir /path/to/evolved_infinilm --prefix /path/to/edge_install \
#                   --backend cpu|metax|cuda|ascend|auto [--with-torch ON|OFF] [--with-ccl ON|OFF] [--jobs 8]
set -euo pipefail

SOURCE_DIR=""
PREFIX=""
BACKEND="auto"
JOBS=8
WITH_TORCH=ON
WITH_CCL="auto"
OPS_JSON=""

need_val() { [ $# -ge 2 ] || { echo "Missing value for $1" >&2; exit 2; }; }

while [ $# -gt 0 ]; do
  case "$1" in
    --source-dir) need_val "$@"; SOURCE_DIR="$2"; shift 2 ;;
    --prefix) need_val "$@"; PREFIX="$2"; shift 2 ;;
    --backend) need_val "$@"; BACKEND="$2"; shift 2 ;;
    --jobs) need_val "$@"; JOBS="$2"; shift 2 ;;
    --with-torch) need_val "$@"; WITH_TORCH="$2"; shift 2 ;;
    --with-ccl) need_val "$@"; WITH_CCL="$2"; shift 2 ;;
    --ops-json) need_val "$@"; OPS_JSON="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$BACKEND" = "auto" ]; then
  # Parse detector output safely as key=value data without eval
  while IFS='=' read -r k v; do
    if [ "$k" = "EDGE_BACKEND" ]; then
      BACKEND="${v//\"/}"
    fi
  done < <("$HERE/detect_edge_hw.sh")
fi

SOURCE_DIR="${SOURCE_DIR:?--source-dir required}"
PREFIX="${PREFIX:-$HERE/install_${BACKEND}}"
BUILD_DIR="$PREFIX/build_tmp"
CORE="$SOURCE_DIR/third_party/InfiniCore"
PY="${EDGE_PYTHON:-python3}"

[ -d "$CORE/submodules/InfiniRT" ] || {
  echo "[build_edge.sh] ERROR: missing submodules under $CORE/submodules/. Run:" >&2
  echo "  git -C \"$SOURCE_DIR\" submodule update --init --recursive" >&2
  exit 2
}

mkdir -p "$PREFIX" "$BUILD_DIR"
export INFINI_ROOT="$PREFIX"
export INFINILM_CXX11_ABI=1
PYINC="$("$PY" -c 'import sysconfig;print(sysconfig.get_paths()["include"])')"
PBINC="$("$PY" -c 'import pybind11;print(pybind11.get_include())')"
export PYTHON_INCLUDE_DIR="$PYINC"
export PYBIND11_INCLUDE="$PBINC"
export CPATH="$PYINC${CPATH:+:$CPATH}"
export CPLUS_INCLUDE_PATH="$PYINC${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"

RT_FLAGS=(-DWITH_CPU=ON)
OPS_FLAGS=(-DWITH_CPU=ON "-DWITH_TORCH=${WITH_TORCH}" -DWITH_LINKED=OFF)
CCL_FLAGS=(-DWITH_METAX=OFF -DWITH_MCCL=OFF -DWITH_NCCL=OFF -DWITH_ASCEND=OFF -DWITH_HCCL=OFF -DWITH_OMPI=OFF -DWITH_MPICH=OFF)
case "$BACKEND" in
  cpu)
    RT_FLAGS+=(-DWITH_METAX=OFF -DWITH_NVIDIA=OFF -DWITH_ASCEND=OFF)
    OPS_FLAGS+=(-DWITH_METAX=OFF -DWITH_NVIDIA=OFF -DWITH_ASCEND=OFF)
    [ "$WITH_CCL" = "auto" ] && WITH_CCL=OFF
    ;;
  metax)
    RT_FLAGS+=(-DWITH_METAX=ON)
    OPS_FLAGS+=(-DWITH_METAX=ON -DWITH_LINKED=ON
      "-DCMAKE_C_COMPILER=$CORE/submodules/InfiniOps/scripts/mxcc_wrapper.sh"
      "-DCMAKE_CXX_COMPILER=$CORE/submodules/InfiniOps/scripts/mxcc_wrapper.sh"
      "-DCMAKE_EXE_LINKER_FLAGS=-fopenmp -Wl,--allow-shlib-undefined"
      "-DCMAKE_SHARED_LINKER_FLAGS=-fopenmp -L/opt/maca/mxgpu_llvm/lib -Wl,-rpath,/opt/maca/mxgpu_llvm/lib")
    CCL_FLAGS=(-DWITH_METAX=ON -DWITH_MCCL=ON -DWITH_NCCL=OFF -DWITH_OMPI=OFF -DWITH_MPICH=OFF)
    export CPATH="$PYINC:/opt/maca/include${CPATH:+:$CPATH}"
    export CPLUS_INCLUDE_PATH="$PYINC:/opt/maca/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    [ -n "$OPS_JSON" ] && OPS_FLAGS+=("-DINFINI_OPS_OPS=$OPS_JSON")
    [ "$WITH_CCL" = "auto" ] && WITH_CCL=ON
    ;;
  cuda)
    RT_FLAGS+=(-DWITH_NVIDIA=ON)
    OPS_FLAGS+=(-DWITH_NVIDIA=ON)
    CCL_FLAGS=(-DWITH_METAX=OFF -DWITH_MCCL=OFF -DWITH_NVIDIA=ON -DWITH_NCCL=ON -DWITH_OMPI=OFF -DWITH_MPICH=OFF)
    [ "$WITH_CCL" = "auto" ] && WITH_CCL=ON
    ;;
  ascend)
    RT_FLAGS+=(-DWITH_ASCEND=ON)
    OPS_FLAGS+=(-DWITH_ASCEND=ON)
    CCL_FLAGS=(-DWITH_METAX=OFF -DWITH_MCCL=OFF -DWITH_NCCL=OFF -DWITH_ASCEND=ON -DWITH_HCCL=ON -DWITH_OMPI=OFF -DWITH_MPICH=OFF)
    [ "$WITH_CCL" = "auto" ] && WITH_CCL=ON
    ;;
  *) echo "Unsupported backend: $BACKEND" >&2; exit 2 ;;
esac

echo "=== [build_edge.sh] backend=$BACKEND arch=$(uname -m) jobs=$JOBS with_torch=$WITH_TORCH with_ccl=$WITH_CCL prefix=$PREFIX ==="

echo "--- 1/3 Building InfiniRT ---"
cmake -S "$CORE/submodules/InfiniRT" -B "$BUILD_DIR/rt" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_CXX_FLAGS='-D_GLIBCXX_USE_CXX11_ABI=1' "${RT_FLAGS[@]}"
cmake --build "$BUILD_DIR/rt" --target install -j"$JOBS"

echo "--- 2/3 Building InfiniOps ---"
cmake -S "$CORE/submodules/InfiniOps" -B "$BUILD_DIR/ops" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_CXX_FLAGS='-D_GLIBCXX_USE_CXX11_ABI=1' \
  -DINFINI_RT_ROOT="$PREFIX" -DINFINI_RT_INCLUDE_DIRS="$PREFIX/include" \
  -DINFINI_RT_LIBRARY="$PREFIX/lib/libinfinirt.so" \
  -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$SOURCE_DIR/third_party/json" "${OPS_FLAGS[@]}"
cmake --build "$BUILD_DIR/ops" --target infiniops -j"$JOBS"
cmake --build "$BUILD_DIR/ops" --target install -j"$JOBS"

if [ "$WITH_CCL" = "ON" ]; then
  echo "--- 2.5/3 Building InfiniCCL ($BACKEND) ---"
  cmake -S "$CORE/submodules/InfiniCCL" -B "$BUILD_DIR/ccl" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_CXX_FLAGS='-D_GLIBCXX_USE_CXX11_ABI=1' \
    "${CCL_FLAGS[@]}"
  cmake --build "$BUILD_DIR/ccl" --target install -j"$JOBS"
else
  echo "--- 2.5/3 Skipping InfiniCCL (single-device CPU edge mode; pass --with-ccl ON with system MPI if multi-rank needed) ---"
fi

echo "--- 3/3 Building Evolved InfiniLM ---"
(
  cd "$SOURCE_DIR"
  export XMAKE_ROOT=y
  xmake f -c -y -m release --cxx11-abi=1
  xmake build -j"$JOBS" infinilm_runtime _infinilm
  xmake install infinilm_runtime _infinilm
)

echo "=== [build_edge.sh] SUCCESS: backend=$BACKEND prefix=$PREFIX ==="
