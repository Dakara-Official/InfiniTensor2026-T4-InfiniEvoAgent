---
id: opt_edge_memory_and_quantization
title: Edge Inference Optimization Principles — Memory, Latency & Quantization
category: optimization
confidence: L1
hardware: [cuda, metax, ascend, cpu]
metrics: [vram, rss, load, decode, batch4, zero_torch, edge_footprint]
related_cards: [arch_paged_kv_cache, arch_marlin_w4a16_awq, hw_metax_c550, hw_edge_arm64_cpu]
source: Cross-platform edge profiling methodology across MetaX, NVIDIA, Ascend, and ARM64 CPU
---

# Edge Inference Optimization Methodology (`L1`)

1. **Measure Before Mutating**: Always capture baseline peak polled VRAM, host `VmHWM`/`Private_Dirty`, cold load time, BS=1 TTFT/TPOT, and Batch-4 throughput under exclusive device isolation.
2. **Eliminate Idle Memory Reservations First**: Match KV-cache block pools (`wiki://arch_paged_kv_cache`) to actual edge concurrency and context bounds so 8B–27B models fit comfortably within tight VRAM budgets without degrading throughput.
3. **Attack Decode Memory Bandwidth**: When decode is memory-bound, apply native zero-Torch `W4A16` quantization (`wiki://arch_marlin_w4a16_awq`) and vectorized memory accesses rather than micro-tuning cold host branches.
4. **Verify Quality First**: Enforce deterministic bit-exact greedy parity across diverse short, multi-step, multilingual, and long-context capacity prompts before promoting any candidate change.
