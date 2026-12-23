---
id: hw_metax_c550
title: MetaX C550 (MACA 3.10.2.6) Edge & Inference Profile
category: hardware
confidence: L1
hardware: [metax, maca, c550]
metrics: [vram, decode, batch4, load, rss]
related_cards: [arch_paged_kv_cache, opt_edge_memory_and_quantization]
source: Live hardware measurements on MetaX C550 64 GiB (MACA 3.10.2.6)
---

# MetaX C550 (`MACA 3.10.2.6`) Characteristics

- **Device Isolation**: Control device visibility via `MACA_VISIBLE_DEVICES`; confirm exclusive idle status via `mx-smi` before latency/throughput measurement.
- **Wavefront & ABI Notes**: Uses 64-lane wavefront architecture and `_GLIBCXX_USE_CXX11_ABI=1`; linked FlashAttention on MACA 3.10.2.6 exposes the 23-argument `mha_varlen_fwd` signature.
- **Memory & Cold-Start Behavior (`L1`)**:
  - Cold weight loading (~7.4–7.6 s for 8B BF16) reflects host-to-device copy and KV pool initialization.
  - Excessive KV-cache pre-allocation consumes >18 GiB beyond model weights (`wiki://arch_paged_kv_cache`), inflating peak VRAM and startup allocation latency (`wiki://opt_edge_memory_and_quantization`).
- **Diagnostic Signals**: Poll per-PID VRAM continuously via `mx-smi` during initialization and steady decode, and verify bit-exact greedy parity across both BS=1 and Batch-4 runs.
