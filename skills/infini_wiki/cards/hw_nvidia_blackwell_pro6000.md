---
id: hw_nvidia_blackwell_pro6000
title: NVIDIA RTX PRO 6000 Blackwell (sm_120) Inference Profile
category: hardware
confidence: L1
hardware: [cuda, nvidia, blackwell, sm_120]
metrics: [vram, decode, batch4, load, marlin_w4, deltanet]
related_cards: [arch_paged_kv_cache, arch_marlin_w4a16_awq, arch_qwen35_gated_deltanet]
source: Live hardware measurements on RTX PRO 6000 Blackwell Server Edition (96 GiB GDDR7, CUDA 13.0)
---

# NVIDIA RTX PRO 6000 Blackwell (`sm_120`) Characteristics

- **Memory & Bandwidth**: 97,887 MiB device VRAM, high-bandwidth GDDR7 memory subsystem; autoregressive single-stream decode is predominantly memory-bandwidth bound.
- **Native Operator Support**: Compiles native `InfiniOps` with `-DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_NVIDIA_W4_MARLIN=ON`, delivering zero-`libtorch` `W4MarlinGemm`, `FlashAttnWithKvcache`, and GatedDeltaNet kernels (`wiki://arch_marlin_w4a16_awq`, `wiki://arch_qwen35_gated_deltanet`).
- **Observed Baselines (`L1`)**:
  - Paged BF16 requires explicit `attn_backend="flash-attn"` on `InfiniLM@3d46cab0`.
  - First cold-disk model load reflects OS page-cache latency; warm steady loads settle near ~2.44 s for 8B BF16 weights.
  - Decode bandwidth favors INT4 Marlin `W4A16` (>2.0x throughput vs BF16) and warp-32 vectorized `uint4` memory access patterns for GEMV/SplitKV kernels.
- **Diagnostic Signals**: Monitor `peak_vram_mib` against KV pool reservation (`wiki://arch_paged_kv_cache`), verify zero CPU fallback ops via `INFINI_OPS_TRACE_CALLS=1`, and confirm exclusive GPU idle state via `nvidia-smi`.
