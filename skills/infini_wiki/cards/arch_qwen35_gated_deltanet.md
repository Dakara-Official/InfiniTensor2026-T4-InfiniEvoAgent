---
id: arch_qwen35_gated_deltanet
title: Hybrid qwen3_5 GatedDeltaNet + Attention Execution Architecture
category: architecture
confidence: L2
hardware: [cuda, metax, ascend]
metrics: [deltanet, decode, prefill, vram]
related_cards: [hw_nvidia_blackwell_pro6000, arch_marlin_w4a16_awq]
source: Upstream InfiniLM Qwen3_5ForConditionalGeneration and InfiniOps GatedDeltaNet operators
---

# Hybrid `qwen3_5` GatedDeltaNet + Attention Architecture (`L2`)

- **Hybrid Layer Mix**: `Qwen3_5ForConditionalGeneration` (`model_type="qwen3_5"`) interleaves linear-recurrence GatedDeltaNet layers with full attention layers, reducing KV-cache growth at long sequence lengths.
- **Native Operator Path**:
  - Prefill utilizes `CausalConv1d`, `FusedGatedDeltaNetGating`, `ChunkGatedDeltaRule`, and `FlashAttnVarlenFunc`.
  - Autoregressive decode utilizes `RecurrentGatedDeltaRule` and `FlashAttnWithKvcache`.
- **Optimization & Audit Signals**: Check `INFINI_OPS_TRACE_CALLS=1` to confirm GatedDeltaNet and attention kernels dispatch on the accelerator rather than host CPU (`wiki://hw_nvidia_blackwell_pro6000`), and review dense-layer quantization exemptions when combining hybrid architectures with AWQ (`wiki://arch_marlin_w4a16_awq`).
