---
id: arch_paged_kv_cache
title: InfiniLM PagedKVCache Memory Budgeting & Capacity Principles
category: architecture
confidence: L2
hardware: [cuda, metax, ascend, cpu]
metrics: [vram, load, batch4, long_cap]
related_cards: [hw_nvidia_blackwell_pro6000, hw_metax_c550, opt_edge_memory_and_quantization]
source: Upstream InfiniLM PagedKVCache architecture and KV-block allocation math
---

# PagedKVCache Memory Budgeting (`L2`)

- **Allocation Formula**: Total reserved KV token capacity is `num_blocks * block_size`. Each layer allocates both K and V pages across `num_kv_heads * head_dim * dtype_bytes`.
- **Parameter Propagation (`L2` Upstream Source)**: In upstream `InfiniLM`, `EngineConfig` (`python/infinilm/config/engine_config.py`), `LLM.__init__` / `AsyncLLMEngine.__init__` (`python/infinilm/llm/llm.py`, around `class LLM` / `class AsyncLLMEngine`), and `Scheduler.__init__` (`python/infinilm/llm/scheduler.py`) each declare independent `num_blocks` constructor defaults. Calling `LLM(...)` forwards its own `num_blocks` default into `EngineConfig`, shadowing changes made only in `EngineConfig` unless the entry-point defaults are kept consistent or delegated to `EngineConfig`.
- **Over-Reservation Trade-off**: Default datacenter block counts allocate tens of gigabytes of idle VRAM on edge deployments, raising peak GPU memory and startup initialization latency without accelerating bounded-context workloads.
- **Capacity Guard**: Never shrink KV capacity below the concurrency envelope required by `max_batch_size * active_seq_len` or the long-context capacity oracle (`long_cap`). Always verify bit-exact greedy parity across both BS=1 and Batch-4 after any block-pool change (`wiki://opt_edge_memory_and_quantization`).
