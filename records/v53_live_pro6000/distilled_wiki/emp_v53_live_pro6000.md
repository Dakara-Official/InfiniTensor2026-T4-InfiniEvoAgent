---
id: emp_v53_live_pro6000
title: Empirical RLCR Lessons from Verified Run (v53_live_pro6000)
category: optimization
confidence: L3
hardware: [cuda]
metrics: [vram, decode, batch4, load]
related_cards: [opt_edge_memory_and_quantization, arch_paged_kv_cache, hw_nvidia_blackwell_pro6000]
source: Distilled from SHA-256 verified EventLedger (76 events, head=89936960f8bc)
---

# Distilled Empirical Lessons (`L3`) — `v53_live_pro6000`

- **Cryptographic Provenance**: Verified `76` chained events (`head=89936960f8bc2dd0...`, local tokens=`458419`).
- **Measured Trajectory Outcome**: Measured peak VRAM dropped from 34660.0 MiB to 18532.0 MiB (-46.53%) with composite G=1.1047 across 1 promoted round(s).
- **Throughput Trajectory**: BS=1 decode 77.74 to 78.56 tok/s (+1.05%); Batch-4 306.60 to 309.76 tok/s (+1.03%).
- **Multi-Layer Pareto Frontier**: RSIBench-Infra archive evaluated `engine=3, kernel=1, build_runtime=1` (promoted `engine`), achieving exact 3D Pareto `hypervolume=0.046885` (frontier=`round_07`).
- **Humanize Gate Discipline**: `1` round(s) cleared all 24 mechanical gates + isolated Reviewer `COMPLETE`; `0` exploratory round(s) halted safely at PreFlight before mutating source files; `4` round(s) rolled back atomically on gate/Reviewer rejection.
- **Multi-Constructor Consistency Signal**: Ambiguous-snippet redirects confirmed that synchronized edits across duplicate constructor parameter lists prevent partial overrides (see `wiki://arch_paged_kv_cache`).
- **Rollback Root-Cause Guard**: Mechanical gate(s) `G-PERF-05` atomically rejected and rolled back `4` candidate round(s) that failed acceptance criteria (`wiki://opt_edge_memory_and_quantization`).
