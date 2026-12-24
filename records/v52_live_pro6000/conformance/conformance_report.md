# Multi-Device Edge VRAM Budget Conformance Suite (`24GB / 16GB / 12GB`)

- **Safety Margin**: `5.0%` | **Min KV Capacity**: `2048` tokens | **Zero-Torch Required**: `False`

| Profile | Tier | Budget (MiB) | Safe Limit (MiB) | Measured VRAM (MiB) | Headroom (MiB) | KV Cap | Parity | Zero-Torch | Verdict |
| :--- | :-: | ---: | ---: | ---: | ---: | :-: | :-: | :-: | :-: |
| `nvidia_bf16_baseline_512blk` | `24GB` | 24576 | 23347.2 | 34660.0 | -11312.8 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_baseline_512blk` | `16GB` | 16384 | 15564.8 | 34660.0 | -19095.2 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_baseline_512blk` | `12GB` | 12288 | 11673.6 | 34660.0 | -22986.4 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_evolved_64blk` | `24GB` | 24576 | 23347.2 | 18532.0 | +4815.2 | OK | OK | OK | **PASS** |
| `nvidia_bf16_evolved_64blk` | `16GB` | 16384 | 15564.8 | 18532.0 | -2967.2 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_evolved_64blk` | `12GB` | 12288 | 11673.6 | 18532.0 | -6858.4 | OK | OK | OK | **FAIL** |
| `metax_c550_evolved_64blk` | `24GB` | 24576 | 23347.2 | 18208.0 | +5139.2 | OK | OK | OK | **PASS** |
| `metax_c550_evolved_64blk` | `16GB` | 16384 | 15564.8 | 18208.0 | -2643.2 | OK | OK | OK | **FAIL** |
| `metax_c550_evolved_64blk` | `12GB` | 12288 | 11673.6 | 18208.0 | -6534.4 | OK | OK | OK | **FAIL** |
| `nvidia_marlin_w4a16_evolved_64blk` | `24GB` | 24576 | 23347.2 | 13281.0 | +10066.2 | OK | OK | OK | **PASS** |
| `nvidia_marlin_w4a16_evolved_64blk` | `16GB` | 16384 | 15564.8 | 13281.0 | +2283.8 | OK | OK | OK | **PASS** |
| `nvidia_marlin_w4a16_evolved_64blk` | `12GB` | 12288 | 11673.6 | 13281.0 | -1607.4 | OK | OK | OK | **FAIL** |
