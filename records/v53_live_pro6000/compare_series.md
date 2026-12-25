# Evolution Trajectory (`compare-series`)

| Version | Round | Layer | Peak VRAM (MiB) | Cold Load (s) | Decode (tok/s) | Batch-4 (tok/s) | `L` | `T` | `M` | Composite `G` |
| :--- | :-: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_baseline` | 0 | `baseline` | 34660.0 | 2.392 | 77.74 | 306.60 | 1.0000 | 1.0000 | 1.0000 | **1.0000** |
| `v1_round07` | 7 | `engine` | 18532.0 | 2.384 | 78.56 | 309.76 | 1.0076 | 1.0105 | 1.3243 | **1.1047** |

## Related InfiniWiki References

- `arch_marlin_w4a16_awq` (`L2`): Zero-Torch Marlin W4A16 Quantization & AWQ Exemption Mechanics (`wiki://arch_marlin_w4a16_awq`)
- `arch_paged_kv_cache` (`L2`): InfiniLM PagedKVCache Memory Budgeting & Capacity Principles (`wiki://arch_paged_kv_cache`)
- `arch_qwen35_gated_deltanet` (`L2`): Hybrid qwen3_5 GatedDeltaNet + Attention Execution Architecture (`wiki://arch_qwen35_gated_deltanet`)
- `hw_metax_c550` (`L1`): MetaX C550 (MACA 3.10.2.6) Edge & Inference Profile (`wiki://hw_metax_c550`)
