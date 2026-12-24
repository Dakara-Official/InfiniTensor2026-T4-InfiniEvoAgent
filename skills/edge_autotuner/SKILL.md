---
name: edge-autotuner
description: Stage-3 automated shape/batch/VRAM-budget dispatcher, 24GB/16GB/12GB conformance suite, and edge .env profile synthesizer for InfiniEvoAgent v5.1.
version: 5.1.0
---

# Edge Autotuner & VRAM Conformance Skill (Stage-3 Pipeline)

Consumes measured VRAM, latency, and throughput telemetry from Stage 2 RLCR and generates:
1. A shape / batch / VRAM-budget dispatch table (`dispatch_plan.json`) and ready-to-deploy `.env` profiles (`12GB / 16GB / 24GB / 64GB` or `cpu_lowmem`).
2. A strict multi-device **Edge VRAM Budget Conformance Suite (`24GB / 16GB / 12GB`)** (`conformance.py`) enforcing safety-margin VRAM headroom, KV-cache token capacity, parity, and optional zero-Torch linkage.

## Commands

```bash
python3 -m skills.edge_autotuner.autotuner --metrics workspace/baseline_profile.json --device cuda --out-dir workspace/edge_autotuned
python3 -m infinievo autotune conformance --repo-root . --out-dir /tmp/edge_conformance
```
