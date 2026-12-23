---
id: hw_ascend_910_9382
title: Huawei Ascend 910_9382 (CANN / AscendC) Inference Profile
category: hardware
confidence: L1
hardware: [ascend, npu, cann, ascendc]
metrics: [vram, decode, prefill, npu_ops]
related_cards: [arch_paged_kv_cache, opt_edge_memory_and_quantization]
source: CANN / AscendC runtime characteristics and msprof operator profiling
---

# Huawei Ascend `910_9382` Characteristics

- **Compute & Memory Hierarchy**: Cube/Vector dual-engine NPU with Unified Buffer (UB) staging; minimize host-device synchronization and small uncoalesced transfers.
- **Profiling Signals**: Use `msprof` / `INFINI_OPS_TRACE_CALLS=1` to confirm hot operators dispatch on `ascend` rather than falling back to host `cpu`.
- **Memory Discipline**: Keep KV-cache page counts aligned with target concurrency and maximum context length to stay within NPU HBM budgets (`wiki://arch_paged_kv_cache`, `wiki://opt_edge_memory_and_quantization`).
