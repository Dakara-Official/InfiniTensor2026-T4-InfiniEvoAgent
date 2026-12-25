# Live Multi-Generation Compounding RLCR Evidence (`v54_live_pro6000`)

Self-contained cryptographic evidence from a **100%-local, zero-cloud-API** `InfiniEvoAgent v5.4` 12-round multi-layer compounding campaign on **`NVIDIA RTX PRO 6000 Blackwell (96 GiB, sm_120)`** (`Host Brain`: local `InfiniLM` serving `QuantTrio/Qwen3.5-27B-AWQ` on `127.0.0.1:8120`; `Target Engine`: pristine `InfiniLM@3d46cab0` running `Qwen3-8B BF16`, zero `libtorch`).

## 2-Step Compounding Trajectory

| Version | Round | Edit Mode | Peak VRAM (MiB) | Decode (tok/s) | Batch-4 (tok/s) | `L` (`L_runtime`) | `T` | `M` | Composite `G` | 3D Pareto `HV` |
| :--- | :-: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_baseline` | 0 | — | `34,660.0` | `77.79` | `306.41` | `1.0000` (`1.0000`) | `1.0000` | `1.0000` | **`1.0000`** | `0.010000` |
| `v1_round03` (`852f8bb7`) | 3 | `line_range` | `20,836.0` (`-39.88%`) | `78.55` | `309.66` | `1.0048` (`1.0063`) | `1.0104` | `1.2564` | **`1.0845`** | `0.039347` |
| **`v2_round11`** (`80f6ed83`) | **11** | **`search_replace`** | **`16,804.0` (`-51.52%`)** | **`78.59`** | **`309.61`** | **`1.0068` (`1.0084`)** | **`1.0104`** | **`1.3841`** | **`1.1208`** | **`0.053445`** |

- **Headline Result**: **`G = 1.1208` (`+12.08%`)**, **`-17,856.0 MiB` (`-51.52%`, `2.0626×` VRAM)**, **`+6,543.2 MiB` headroom** on the `24GB` edge tier (`4,096`-token KV pool `>= 2,048` budget), **`6/6` bit-exact parity**, **`0` `libtorch`**, and **`+434.4%`** 3D Pareto Hypervolume expansion (`0.010000 → 0.053445`).
- **Interactive Dashboard**: Open [`dashboard.html`](dashboard.html) offline in any browser (zero external CDN).

## Full 3-Layer Exploration & Provenance (`113` Chained SHA-256 Events, `0` Truncations)

- **Cryptographic Chain**: [`events.jsonl`](events.jsonl) + [`events.sha256`](events.sha256) (`113` events, `head = fa2988dc...`, `627,758` local 27B tokens, `1,084.59 s`, `0` truncations, `0` false `G-PERF-01`).
- **Frozen Plan Contract**: [`docs/plan.json`](docs/plan.json) + [`docs/plan.sha256`](docs/plan.sha256) (`efdf1e81...`).
- **All 3 RSIBench-Infra Layers Live-Edited, Compiled & 24-Gate Evaluated (`layer_visits = {"engine": 4, "kernel": 3, "build_runtime": 2}`)**:
  1. **Layer 1 (`engine` — 2 PROMOTED Commits: R3 & R11)**:
     - R1 ([`diffs/round_01.diff`](diffs/round_01.diff), [`gates/round_01_gates_24.json`](gates/round_01_gates_24.json)): single-file `engine_config.py` (`512 → 128`, `23/24`, rolled back on `G-PERF-05`).
     - **R3 PROMOTED** (`852f8bb7`, `mode="line_range"`, [`diffs/round_03.diff`](diffs/round_03.diff), [`gates/round_03_gates_24.json`](gates/round_03_gates_24.json)): synchronized `num_blocks: 512 → 128` across 3 files (`24/24` PASS + Isolated 27B `COMPLETE`, `G = 1.0845`).
     - R10 ([`diffs/round_10.diff`](diffs/round_10.diff), [`gates/round_10_gates_24.json`](gates/round_10_gates_24.json)): single-file `engine_config.py` (`128 → 32`, `23/24`, rolled back on `G-PERF-05`).
     - **R11 PROMOTED** (`80f6ed83`, `mode="search_replace"`, [`diffs/round_11.diff`](diffs/round_11.diff), [`gates/round_11_gates_24.json`](gates/round_11_gates_24.json)): compounded `num_blocks: 128 → 16` across 3 files (net [`cumulative.patch`](cumulative.patch), `24/24` PASS + Isolated 27B `COMPLETE`, `G = 1.1208`, `HV = 0.053445`).
  2. **Layer 2 (`kernel` C++ — 3 Live Rounds: R4, R6, R8)**:
     - R4 ([`diffs/round_04.diff`](diffs/round_04.diff)): `csrc/cache/kv_cache.cpp` (`line_range`, compiled via `xmake`, `6/6` bit-exact, `23/24`).
     - R6 ([`diffs/round_06.diff`](diffs/round_06.diff)): `csrc/layers/linear/base_linear.cpp` (`line_range`, compiled via `xmake`, `6/6` bit-exact, `23/24`).
     - R8 ([`diffs/round_08.diff`](diffs/round_08.diff), [`gates/round_08_gates_24.json`](gates/round_08_gates_24.json)): `csrc/layers/quantization/w4_marlin_adapter.cpp` (`line_range`, caught cleanly by `G-BUILD-01` `12/24`, rolled back atomically).
  3. **Layer 3 (`build_runtime` — 2 Live Rounds: R5 & R12)**:
     - R5 ([`diffs/round_05.diff`](diffs/round_05.diff)) & R12 ([`diffs/round_12.diff`](diffs/round_12.diff)): `xmake.lua` (`search_replace` / `line_range`, compiled cleanly via `xmake`, `6/6` bit-exact, `23/24`).
- **Stage-3 Outputs**: [`compare_series.md`](compare_series.md), [`distilled_wiki/emp_v54_live_pro6000.md`](distilled_wiki/emp_v54_live_pro6000.md) (`L3`, `0` dead links), [`conformance/conformance_report.md`](conformance/conformance_report.md), [`edge_autotuned/dispatch_plan.json`](edge_autotuned/dispatch_plan.json), [`host_ldd.txt`](host_ldd.txt) (`0 libtorch`), [`oci_layer_manifest.json`](oci_layer_manifest.json).
