#!/usr/bin/env bash
# Auto-detect edge hardware architecture, RAM, and accelerator backend
set -euo pipefail
ARCH="$(uname -m)"
CPUS="$(nproc 2>/dev/null || echo 1)"
RAM_MIB="$(awk '/MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo 2>/dev/null || echo 0)"
BACKEND="cpu"
VRAM_MIB=0
DEVICE_NAME="CPU-only"

if command -v mx-smi >/dev/null 2>&1 && mx-smi >/dev/null 2>&1; then
  BACKEND="metax"
  DEVICE_NAME="MetaX GPU"
  VRAM_MIB="$(mx-smi | grep -oE '[0-9]+/[0-9]+ MiB' | head -n1 | cut -d/ -f2 | awk '{print $1}' || echo 0)"
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  BACKEND="cuda"
  DEVICE_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || echo 'NVIDIA GPU')"
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 || echo 0)"
elif command -v npu-smi >/dev/null 2>&1 && npu-smi info >/dev/null 2>&1; then
  BACKEND="ascend"
  DEVICE_NAME="Ascend NPU"
fi

PROFILE="edge_cpu_lowmem.env"
case "$BACKEND" in
  metax)  PROFILE="edge_c550_lowvram.env" ;;
  cuda)   PROFILE="edge_cuda_jetson.env" ;;
  ascend) PROFILE="edge_ascend_npu.env" ;;
esac

cat <<EOF
EDGE_ARCH=$ARCH
EDGE_CPUS=$CPUS
EDGE_RAM_MIB=$RAM_MIB
EDGE_BACKEND=$BACKEND
EDGE_DEVICE_NAME="$DEVICE_NAME"
EDGE_VRAM_MIB=$VRAM_MIB
EDGE_RECOMMENDED_PROFILE=$PROFILE
EOF
