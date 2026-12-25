---
id: emp_v54_live_pro6000
title: Empirical RLCR Lessons from Verified Run (v54_live_pro6000)
category: optimization
confidence: L3
hardware: [cuda]
metrics: [vram, decode, batch4, load]
related_cards: [opt_edge_memory_and_quantization, arch_paged_kv_cache, hw_nvidia_blackwell_pro6000]
source: Distilled from SHA-256 verified EventLedger (113 events, head=fa2988dce866)
---

# Distilled Empirical Lessons (`L3`) — `v54_live_pro6000`

- **Cryptographic Provenance**: Verified `113` chained events (`head=fa2988dce866ede3...`, local tokens=`627758`).
- **Measured Trajectory Outcome**: Measured peak VRAM dropped from 34660.0 MiB to 16804.0 MiB (-51.52%) with composite G=1.1208 across 2 promoted round(s).
- **Throughput Trajectory**: BS=1 decode 77.79 to 78.59 tok/s (+1.03%); Batch-4 306.41 to 309.61 tok/s (+1.04%).
- **Multi-Layer Pareto Frontier**: RSIBench-Infra archive evaluated `engine=4, kernel=3, build_runtime=2` (promoted `engine`), achieving exact 3D Pareto `hypervolume=0.053445` (frontier=`round_11`).
- **Humanize Gate Discipline**: `2` round(s) cleared all 24 mechanical gates + isolated Reviewer `COMPLETE`; `2` exploratory round(s) halted safely at PreFlight before mutating source files; `7` round(s) rolled back atomically on gate/Reviewer rejection.
- **Multi-Constructor Consistency Signal**: Ambiguous-snippet redirects confirmed that synchronized edits across duplicate constructor parameter lists prevent partial overrides (see `wiki://arch_paged_kv_cache`).
- **Rollback Root-Cause Guard**: Mechanical gate(s) `G-AUDIT-04, G-BUILD-01, G-PERF-01, G-PERF-02, G-PERF-03, G-PERF-04, G-PERF-05, G-QUAL-01, G-QUAL-02, G-QUAL-03, G-QUAL-04, G-QUAL-05` atomically rejected and rolled back `7` candidate round(s) that failed acceptance criteria (`wiki://opt_edge_memory_and_quantization`).
