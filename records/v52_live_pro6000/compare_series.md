# Evolution Trajectory (`compare-series`)

| Version | Round | Peak VRAM (MiB) | Cold Load (s) | Decode (tok/s) | Batch-4 (tok/s) | `L` | `T` | `M` | Composite `G` |
| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_baseline` | 0 | 34660.0 | 2.488 | 77.70 | 304.56 | 1.0000 | 1.0000 | 1.0000 | **1.0000** |
| `v1_round01` | 1 | 20836.0 | 2.760 | 78.46 | 309.36 | 0.9868 | 1.0134 | 1.2564 | **1.0791** |

## Related InfiniWiki References

- `arch_marlin_w4a16_awq` (`L2`): Zero-Torch Marlin W4A16 Quantization & AWQ Exemption Mechanics (`wiki://arch_marlin_w4a16_awq`)
- `arch_paged_kv_cache` (`L2`): InfiniLM PagedKVCache Memory Budgeting & Capacity Principles (`wiki://arch_paged_kv_cache`)
- `arch_qwen35_gated_deltanet` (`L2`): Hybrid qwen3_5 GatedDeltaNet + Attention Execution Architecture (`wiki://arch_qwen35_gated_deltanet`)
- `hw_metax_c550` (`L1`): MetaX C550 (MACA 3.10.2.6) Edge & Inference Profile (`wiki://hw_metax_c550`)
