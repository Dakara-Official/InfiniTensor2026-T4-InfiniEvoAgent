---
name: edge-autotuner
description: Stage-3 automated shape/batch/VRAM-budget dispatcher and edge .env profile synthesizer for InfiniEvoAgent v5.0.
version: 5.0.0
---

# Edge Autotuner Skill (Stage-3 Pipeline)

Consumes measured VRAM, latency, and throughput telemetry from Stage 2 RLCR and generates:
1. A shape / batch / VRAM-budget dispatch table (`dispatch_plan.json`).
2. Ready-to-deploy hardware edge `.env` profiles compatible with `edge/deploy_and_verify.sh`.

## Command

```bash
python3 -m skills.edge_autotuner.autotuner --metrics workspace/baseline_profile.json --device cuda --out-dir workspace/edge_autotuned
```
