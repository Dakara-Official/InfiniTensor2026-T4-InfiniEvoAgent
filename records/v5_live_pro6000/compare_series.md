# Evolution Trajectory (`compare-series`)

| Version | Round | Peak VRAM (MiB) | Cold Load (s) | Decode (tok/s) | Batch-4 (tok/s) | `L` | `T` | `M` | Composite `G` |
| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_baseline` | 0 | 34660.0 | 2.308 | 77.38 | 306.00 | 1.0000 | 1.0000 | 1.0000 | **1.0000** |
| `v1_round01` | 1 | 20836.0 | 2.298 | 78.38 | 309.05 | 1.0072 | 1.0116 | 1.2562 | **1.0857** |
| `v2_round03` | 3 | 18532.0 | 2.296 | 78.70 | 309.20 | 1.0095 | 1.0128 | 1.3243 | **1.1063** |

## Related InfiniWiki References

- `arch_marlin_w4a16_awq` (`L2`): Zero-Torch Marlin W4A16 Quantization & AWQ Exemption Mechanics (`wiki://arch_marlin_w4a16_awq`)
- `arch_paged_kv_cache` (`L2`): InfiniLM PagedKVCache Memory Budgeting & Capacity Principles (`wiki://arch_paged_kv_cache`)
- `arch_qwen35_gated_deltanet` (`L2`): Hybrid qwen3_5 GatedDeltaNet + Attention Execution Architecture (`wiki://arch_qwen35_gated_deltanet`)
- `hw_metax_c550` (`L1`): MetaX C550 (MACA 3.10.2.6) Edge & Inference Profile (`wiki://hw_metax_c550`)
