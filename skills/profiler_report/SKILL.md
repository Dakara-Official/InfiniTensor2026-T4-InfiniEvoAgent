---
name: profiler-report
description: Chip-agnostic profiling adapters (CUDA, MetaX, Ascend, CPU) with InfiniWiki bidirectional auto-linking and compare-series trajectory rendering.
version: 5.3.0
---

# Profiler Report Skill (Modeled on NVlabs/kda `ncu-report-skill`)

Provides a unified, vendor-neutral telemetry schema across four hardware adapters:
- `nvidia_nvml_trace` (`nvidia-smi` + `INFINI_OPS_TRACE_CALLS=1`)
- `metax_mxsmi_trace` (`mx-smi` + `INFINI_OPS_TRACE_CALLS=1`)
- `ascend_msprof` (`npu-smi` / `msprof` + `INFINI_OPS_TRACE_CALLS=1`)
- `cpu_edge_proc` (`/proc/self/status` + `/proc/self/smaps_rollup`)

## Commands

```bash
# Render an auto-linked bottleneck report from a JSON telemetry snapshot
python3 -m skills.profiler_report.report analyze --input records/ab_nvidia_pro6000.json --device cuda

# Render a multi-round compare-series trajectory table (v0 -> v1 -> ...)
python3 -m skills.profiler_report.report compare-series --input workspace/run_summary.json
```
