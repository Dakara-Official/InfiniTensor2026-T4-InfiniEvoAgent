# Frozen Plan Contract — `v52_live_pro6000`

- **Contract SHA-256**: `b5e5b63f49c98156408fd771572e42bd881b9031a6608dddbc0d32e997600af9`
- **Created (UTC)**: `2026-12-24T11:47:38Z`
- **Objective**: Optimize InfiniLM end-to-end edge inference decode throughput, cold-start latency, and VRAM footprint across Python engine and C++/CUDA kernel layers while preserving bit-exact greedy parity and zero-Torch linkage.
- **Target Device / Model**: `cuda` / `Qwen3-8B`
- **Baseline Commit**: `3d46cab0e71b895d331c0edd5ba45df6f09d1b62`
- **RSIBench-Infra Layers**: `engine, kernel, build_runtime`
- **Allowed Path Prefixes**: `python/`, `csrc/config/`, `csrc/models/`, `csrc/engine/`, `csrc/cache/`, `csrc/weights/`, `csrc/layers/`, `csrc/quantization/`, `csrc/runtime/`, `src/`, `csrc/ops/`, `csrc/kernels/`, `src/native/`, `src/ninetoothed/`, `src/linked/`, `python/ninetoothed/`, `xmake.lua`, `CMakeLists.txt`, `cmake/`, `edge/`, `configs/`, `docker/`
- **Forbidden Prefixes**: `.git/`, `tests/`, `scripts/verify`, `HONOR_CODE.md`
- **Quality Oracle**: `6` prompts, `bit_exact=True`
- **Promotion Criteria**: `G >= 1.0150` (or `M >= 1.0500`), latency regression `<= 1.50%`, throughput regression `<= 1.50%`
- **Budgets**: `max_rounds=6`, `max_tokens=450000`
