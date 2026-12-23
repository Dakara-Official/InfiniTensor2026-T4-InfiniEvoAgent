# Frozen Plan Contract — `v5_live_pro6000`

- **Contract SHA-256**: `9c3ab999128077588755dc559e76ada34c191c884481de55d1e9177b0a2e72d0`
- **Created (UTC)**: `2026-12-23T14:51:29Z`
- **Objective**: Optimize InfiniLM edge inference VRAM footprint, cold load latency, and decode throughput with bit-exact parity.
- **Target Device / Model**: `cuda` / `Qwen3-8B`
- **Baseline Commit**: `3d46cab0e71b895d331c0edd5ba45df6f09d1b62`
- **RSIBench-Infra Layers**: `engine, kernel, build_runtime`
- **Allowed Path Prefixes**: `python/`, `csrc/config/`, `csrc/models/`, `csrc/engine/`, `csrc/cache/`, `csrc/weights/`, `csrc/layers/`, `csrc/quantization/`, `csrc/runtime/`, `src/`, `csrc/ops/`, `csrc/kernels/`, `src/native/`, `src/ninetoothed/`, `src/linked/`, `python/ninetoothed/`, `xmake.lua`, `CMakeLists.txt`, `cmake/`, `edge/`, `configs/`, `docker/`
- **Forbidden Prefixes**: `.git/`, `tests/`, `scripts/verify`, `HONOR_CODE.md`
- **Quality Oracle**: `6` prompts, `bit_exact=True`
- **Promotion Criteria**: `G >= 1.0150` (or `M >= 1.0500`), latency regression `<= 1.50%`, throughput regression `<= 1.50%`
- **Budgets**: `max_rounds=6`, `max_tokens=200000`
