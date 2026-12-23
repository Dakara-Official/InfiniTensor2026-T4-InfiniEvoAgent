---
id: hw_edge_arm64_cpu
title: ARM64 (aarch64) & x86_64 Pure-CPU Edge Deployment Profile
category: hardware
confidence: L1
hardware: [cpu, arm64, aarch64, x86_64]
metrics: [rss, load, zero_torch, edge_footprint]
related_cards: [opt_edge_memory_and_quantization, arch_paged_kv_cache]
source: Native InfiniRT + InfiniOps pure-CPU edge builds (openEuler aarch64 GCC 12.3 & x86_64)
---

# ARM64 (`aarch64`) & x86_64 Pure-CPU Edge Characteristics

- **Zero-Accelerator Footprint (`L1`)**: Compiling `InfiniRT` + `InfiniOps` with `-DWITH_CPU=ON -DWITH_METAX=OFF` and `--with-ccl OFF` yields compact shared libraries (`libinfinirt.so` ~130–157 KiB, `libinfiniops.so` ~2.0–2.1 MiB) with `ldd` showing zero GPU, NPU, or `libtorch` dependencies.
- **Memory & Threading**: Pin `OMP_NUM_THREADS` to physical performance cores and track `VmRSS`, `VmHWM`, and `/proc/self/smaps_rollup` `Private_Dirty` to prevent edge OOM (`wiki://opt_edge_memory_and_quantization`).
- **Cache Sizing**: Pair static or tightly bounded paged KV caches (`wiki://arch_paged_kv_cache`) with conservative `max_cache_len` on low-RAM nodes.
