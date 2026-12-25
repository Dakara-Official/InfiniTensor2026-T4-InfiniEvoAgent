# Frozen Plan Contract — `v53_live_pro6000`

- **Contract SHA-256**: `f3a9ada663380fefb186fbec1b752fc20d3419477046bfc33a4444b967e5f5b9`
- **Created (UTC)**: `2026-12-25T04:03:23Z`
- **Objective**: Optimize InfiniLM end-to-end edge inference decode throughput, cold-start latency, and VRAM footprint across Python engine and C++/CUDA kernel layers while preserving bit-exact greedy parity and zero-Torch linkage.
- **Target Device / Model**: `cuda` / `Qwen3-8B`
- **Baseline Commit**: `3d46cab0e71b895d331c0edd5ba45df6f09d1b62`
- **RSIBench-Infra Layers**: `engine, kernel, build_runtime`
- **Allowed Path Prefixes**: `python/`, `csrc/config/`, `csrc/engine/`, `csrc/weights/`, `csrc/quantization/`, `csrc/runtime/`, `src/`, `csrc/ops/`, `csrc/kernels/`, `csrc/cache/`, `csrc/execution/`, `csrc/layers/`, `csrc/models/`, `src/native/`, `src/ninetoothed/`, `src/linked/`, `python/ninetoothed/`, `xmake.lua`, `CMakeLists.txt`, `cmake/`, `edge/`, `configs/`, `docker/`
- **Forbidden Prefixes**: `.git/`, `tests/`, `scripts/verify`, `HONOR_CODE.md`
- **Quality Oracle**: `6` prompts, `bit_exact=True`
- **Promotion Criteria**: `G >= 1.0150` (or `M >= 1.0500`), latency regression `<= 1.50%`, throughput regression `<= 1.50%`
- **Budgets**: `max_rounds=8`, `max_tokens=600000`
