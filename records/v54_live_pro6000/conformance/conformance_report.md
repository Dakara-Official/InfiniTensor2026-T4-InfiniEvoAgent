# Multi-Device Edge VRAM Budget Conformance Suite (`24GB / 16GB / 12GB`)

- **Safety Margin**: `5.0%` | **Min KV Capacity**: `2048` tokens | **Zero-Torch Required**: `False`

| Profile | Tier | Budget (MiB) | Safe Limit (MiB) | Measured VRAM (MiB) | Headroom (MiB) | KV Cap | Parity | Zero-Torch | Verdict |
| :--- | :-: | ---: | ---: | ---: | ---: | :-: | :-: | :-: | :-: |
| `nvidia_bf16_baseline_512blk` | `24GB` | 24576 | 23347.2 | 34660.0 | -11312.8 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_baseline_512blk` | `16GB` | 16384 | 15564.8 | 34660.0 | -19095.2 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_baseline_512blk` | `12GB` | 12288 | 11673.6 | 34660.0 | -22986.4 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_v54_r03_128blk` | `24GB` | 24576 | 23347.2 | 20836.0 | +2511.2 | OK | OK | OK | **PASS** |
| `nvidia_bf16_v54_r03_128blk` | `16GB` | 16384 | 15564.8 | 20836.0 | -5271.2 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_v54_r03_128blk` | `12GB` | 12288 | 11673.6 | 20836.0 | -9162.4 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_v54_r11_16blk` | `24GB` | 24576 | 23347.2 | 16804.0 | +6543.2 | OK | OK | OK | **PASS** |
| `nvidia_bf16_v54_r11_16blk` | `16GB` | 16384 | 15564.8 | 16804.0 | -1239.2 | OK | OK | OK | **FAIL** |
| `nvidia_bf16_v54_r11_16blk` | `12GB` | 12288 | 11673.6 | 16804.0 | -5130.4 | OK | OK | OK | **FAIL** |
| `nvidia_marlin_w4a16_evolved_64blk` | `24GB` | 24576 | 23347.2 | 13281.0 | +10066.2 | OK | OK | OK | **PASS** |
| `nvidia_marlin_w4a16_evolved_64blk` | `16GB` | 16384 | 15564.8 | 13281.0 | +2283.8 | OK | OK | OK | **PASS** |
| `nvidia_marlin_w4a16_evolved_64blk` | `12GB` | 12288 | 11673.6 | 13281.0 | -1607.4 | OK | OK | OK | **FAIL** |
