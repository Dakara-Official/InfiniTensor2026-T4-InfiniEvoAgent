# Evolution Trajectory (`compare-series`)

| Version | Round | Layer | Peak VRAM (MiB) | Cold Load (s) | Decode (tok/s) | Batch-4 (tok/s) | `L` | `T` | `M` | Composite `G` |
| :--- | :-: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_baseline` | 0 | `baseline` | 34660.0 | 2.136 | 77.79 | 306.41 | 1.0000 | 1.0000 | 1.0000 | **1.0000** |
| `v1_round03` | 3 | `engine` | 20836.0 | 2.142 | 78.55 | 309.66 | 1.0048 | 1.0104 | 1.2564 | **1.0845** |
| `v2_round11` | 11 | `engine` | 16804.0 | 2.138 | 78.59 | 309.61 | 1.0068 | 1.0104 | 1.3841 | **1.1208** |

## Related InfiniWiki References

- `arch_marlin_w4a16_awq` (`L2`): Zero-Torch Marlin W4A16 Quantization & AWQ Exemption Mechanics (`wiki://arch_marlin_w4a16_awq`)
- `arch_paged_kv_cache` (`L2`): InfiniLM PagedKVCache Memory Budgeting & Capacity Principles (`wiki://arch_paged_kv_cache`)
- `arch_qwen35_gated_deltanet` (`L2`): Hybrid qwen3_5 GatedDeltaNet + Attention Execution Architecture (`wiki://arch_qwen35_gated_deltanet`)
- `hw_metax_c550` (`L1`): MetaX C550 (MACA 3.10.2.6) Edge & Inference Profile (`wiki://hw_metax_c550`)
