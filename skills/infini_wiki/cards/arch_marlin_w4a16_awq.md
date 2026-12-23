---
id: arch_marlin_w4a16_awq
title: Zero-Torch Marlin W4A16 Quantization & AWQ Exemption Mechanics
category: architecture
confidence: L2
hardware: [cuda, nvidia, blackwell]
metrics: [marlin_w4, vram, decode, batch4, zero_torch]
related_cards: [hw_nvidia_blackwell_pro6000, arch_qwen35_gated_deltanet, opt_edge_memory_and_quantization]
source: Upstream InfiniOps Marlin W4A16 kernels and InfiniLM AWQ model plan loader
---

# Zero-Torch Marlin `W4A16` & AWQ Quantization Plan (`L2`)

- **Kernel Stack**: Enabling `-DBUILD_NVIDIA_W4_MARLIN=ON` in `InfiniOps` exports native `W4MarlinParameters`, `W4MarlinRepack`, and `W4MarlinGemm` kernels with zero `libtorch` dependency.
- **Bandwidth Leverage**: Packing weights into 4-bit tiles cuts GEMV weight traffic by ~3.5–4.0x during autoregressive decode, delivering >2.0x throughput gains and >60% total VRAM reduction when paired with right-sized paged KV caches (`wiki://arch_paged_kv_cache`).
- **Hybrid AWQ Model Plan Note**: Standard dense transformers exempt only `lm_head` from AWQ quantization, whereas hybrid `qwen3_5` checkpoints specify additional dense exemptions via `quantization_config.modules_to_not_convert` (e.g., linear-attention or vision projections) in `awq.cpp` / `w4_model_plan.hpp` (`wiki://arch_qwen35_gated_deltanet`).
