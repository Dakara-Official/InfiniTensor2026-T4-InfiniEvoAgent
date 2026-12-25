# Portable Edge Deployment & Verification Suite (`edge/`)

This directory provides hardware auto-detection, zero-Torch / cross-backend native library builds, hardware-tailored deployment profiles, and a strict greedy-parity edge verification harness for the autonomously evolved `InfiniLM` engine ([`../artifacts/final_cumulative.patch`](../artifacts/final_cumulative.patch)).

---

## Contents

| File | Role |
| :--- | :--- |
| [`detect_edge_hw.sh`](detect_edge_hw.sh) | Detects CPU arch (`x86_64`/`aarch64`), RAM, and accelerators (`nvidia`/`metax`/`ascend`/`cpu`) |
| [`build_edge.sh`](build_edge.sh) | Cross-backend CMake + `xmake` builder for `InfiniRT`, `InfiniOps`, optional `InfiniCCL`, and `InfiniLM` |
| [`deploy_and_verify.sh`](deploy_and_verify.sh) | Enforces `realpath` import isolation, polls peak VRAM/RSS, runs 2 single + 4 batch prompts, exports JSON report |
| [`profiles/`](profiles/) | Tuned profiles: `edge_cuda_pro6000_paged.env`, `edge_c550_lowvram.env`, `edge_cuda_jetson.env`, `edge_ascend_npu.env`, `edge_cpu_lowmem.env` |
| [`ops_nvidia_w4.json`](ops_nvidia_w4.json) | Zero-Torch NVIDIA Blackwell operator selection manifest (FlashAttention + `qwen3_5` GatedDeltaNet + Marlin `W4A16`) |
| [`edge_verification_summary.json`](edge_verification_summary.json) | Consolidated machine-readable results across all 4 verified hardware platforms |

---

## Quick Usage

### 1. Detect Hardware & Apply Evolved Patch

```bash
bash edge/detect_edge_hw.sh

git clone https://github.com/InfiniTensor/InfiniLM.git /tmp/infinilm_edge
git -C /tmp/infinilm_edge checkout 3d46cab0e71b895d331c0edd5ba45df6f09d1b62
git -C /tmp/infinilm_edge apply --check "$PWD/artifacts/final_cumulative.patch"
git -C /tmp/infinilm_edge apply "$PWD/artifacts/final_cumulative.patch"
```

### 2. Build Native Core & Engine

```bash
# Pure-CPU edge (x86_64 or ARM64 aarch64, zero GPU/NPU/Torch dependencies)
bash edge/build_edge.sh --backend cpu --source-dir /tmp/infinilm_edge --prefix /tmp/edge_prefix --with-ccl OFF

# NVIDIA CUDA edge (or MetaX via --backend metax)
bash edge/build_edge.sh --backend cuda --source-dir /tmp/infinilm_edge --prefix /tmp/edge_prefix
```

### 3. Deploy & Verify Bit-Exact Parity

```bash
# Inherit autonomously evolved paged defaults (num_blocks=64) on MetaX C550 or NVIDIA CUDA
EDGE_INHERIT_DEFAULTS=1 bash edge/deploy_and_verify.sh \
  --source-dir /tmp/infinilm_edge \
  --prefix /tmp/edge_prefix \
  --model-path /path/to/Qwen3-8B \
  --profile edge/profiles/edge_c550_lowvram.env \
  --out-json /tmp/edge_verify.json
```

---

## Verified 4-Platform Summary ([`edge_verification_summary.json`](edge_verification_summary.json))

| Platform | Profile / Mode | Peak VRAM / Footprint | Throughput | Parity / Link Audit |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA RTX PRO 6000 (CUDA 13.0)** | Paged BF16 (`EDGE_INHERIT_DEFAULTS=1`, `max_cache_len=2048`) | **`34,660 → 18,532 MiB` (`-46.53%` / `-16,128 MiB`)** | `310.32 → 310.14 tok/s` (Batch-4) | **`384/384` tokens bit-exact** |
| **NVIDIA RTX PRO 6000 (CUDA 13.0)** | Static FP16 (`edge_cuda_jetson.env`) | `16,516 MiB` (`load_s = 2.506 s`) | `77.36 tok/s` (Batch-4) | `ok = true` |
| **MetaX C550 (MACA 3.10.2.6)** | Paged BF16 (`edge_c550_lowvram.env`, `EDGE_INHERIT_DEFAULTS=1`) | **`34,336 → 18,208 MiB` (`-46.97%` / `-16,128 MiB`)** | `245.53 → 247.39 tok/s` (`+0.76%`) | **`384/384` tokens bit-exact** |
| **ARM64 `aarch64` Pure-CPU** | Native `InfiniRT` + `InfiniOps` (`openEuler`, GCC 12.3) | `libinfinirt.so` `157 KiB`, `libinfiniops.so` `2.1 MiB` (12 CPU ops) | Native build verified | `ldd` zero NPU/GPU/Torch; patch apply PASS |
| **x86_64 Pure-CPU** | Native `InfiniRT` + `InfiniOps` | `libinfinirt.so` `130 KiB`, `libinfiniops.so` `2.0 MiB` | Native build verified | `ldd` zero GPU/Torch |

---

## Edge `W4` Quantization & `Qwen3.8-27B` Readiness

Per the `2026-12-16` / `2026-12-22` Track 4 official notices, edge targets support **`W4` quantization** and **`Qwen3.8-27B`** is designated for the final stage (official `Qwen3.8-27B` weights and upstream `InfiniLM` architecture support are pending release as of mid-term). Using the curated zero-Torch operator manifest [`ops_nvidia_w4.json`](ops_nvidia_w4.json) (`-DBUILD_NVIDIA_W4_MARLIN=ON`), we verified two Marlin `W4A16` baselines on NVIDIA Blackwell ([`../records/w4_qwen35_readiness.json`](../records/w4_qwen35_readiness.json)):

- **`Qwen/Qwen3-8B-AWQ`** (`W4A16`, evolved `num_blocks=64`, `ldd_zero_torch=true`): **`13,281 MiB`** peak VRAM (`-62.03%`, clearing the **`16GB` edge tier** by `+2,283.8 MiB`), **`166.02 tok/s`** BS=1 (`2.11×`), **`649.50 tok/s`** Batch-4 (`2.07×`).
- **`QuantTrio/Qwen3.5-27B-AWQ`** (`27B` hybrid GatedDeltaNet `W4A16`, `ldd_zero_torch=true`): **`52.58 tok/s`** BS=1, **`174.88 tok/s`** Batch-4, `141,485 nvidia` ops / `0` torch.

All `edge/` build, deploy, and conformance scripts are model-agnostic and ready to target `Qwen3.8-27B` (`BF16`/`W4`) as soon as upstream support and weights are released.
