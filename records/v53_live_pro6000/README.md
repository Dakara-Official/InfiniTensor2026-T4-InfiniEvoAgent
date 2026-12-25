# Live Multi-Layer RLCR Evidence — `v53_live_pro6000` (NVIDIA RTX PRO 6000 Blackwell)

This directory archives the unmodified cryptographic evidence from our **100%-local, zero-cloud-API** `InfiniEvoAgent v5.3` live 8-round multi-layer evolution campaign on **`NVIDIA RTX PRO 6000 Blackwell (96 GiB, sm_120)`** (`Host Brain`: local `InfiniLM` serving `QuantTrio/Qwen3.5-27B-AWQ` on `127.0.0.1:8120`; `Target Engine`: pristine `InfiniLM@3d46cab0` running `Qwen3-8B BF16`, zero `libtorch`).

## Headline Verified Metrics

| Metric | Baseline (`v0_baseline`) | Evolved (`v1_round07`, `a0c29f67`) | Delta / Gain |
| :--- | ---: | ---: | ---: |
| **Peak VRAM (MiB)** | `34,660.0` | **`18,532.0`** | **`-16,128.0 MiB` (`-46.53%`, `M = 1.3243`)** |
| **Single-Stream Decode (tok/s)** | `77.74` | **`78.56`** | **`+1.05%` (`T = 1.0105`)** |
| **Batch-4 Throughput (tok/s)** | `306.60` | **`309.76`** | **`+1.03%`** |
| **Latency (`TTFT` / `TPOT`, ms)** | `13.02 / 12.86` | **`12.91 / 12.73`** | **`L = 1.0076` (`L_runtime = 1.0084`)** |
| **Cold Load Time (s)** | `2.392` | **`2.384`** | **`-0.33%`** |
| **Composite Gain `G = (L·T·M)^(1/3)`** | `1.0000` | **`1.1047`** | **`+10.47%` (All-Time Track 4 Multi-Layer Record)** |
| **3D Pareto Hypervolume (`HV`)** | `0.010000` | **`0.046885`** | **`+368.9%`** |
| **Quality Oracle & Zero-Torch** | `6/6` bit-exact | **`6/6` bit-exact, `0` `libtorch`** | **`24/24` Mechanical Gates PASS + Isolated 27B `COMPLETE`** |

## Full 3-Layer RSIBench-Infra Exploration & Provenance (`76` Chained SHA-256 Events, `0` Truncations)

- **Cryptographic Chain**: [`events.jsonl`](events.jsonl) + [`events.sha256`](events.sha256) (`76` chained events, `head = 89936960f8bc2dd0d47b078bb88e7ffa215fce42632c2654b5ad3245d231fa74`, `458,419` local 27B tokens, `886.89 s`, `0` JSON truncations).
- **Frozen Plan Contract**: [`docs/plan.json`](docs/plan.json) + [`docs/plan.sha256`](docs/plan.sha256) (`SHA-256 = f3a9ada663380fefb186fbec1b752fc20d3419477046bfc33a4444b967e5f5b9`).
- **All 3 RSIBench-Infra Layers Live-Visited & Evaluated (`pareto_archive.json` `layer_visits = {"engine": 3, "kernel": 1, "build_runtime": 1}`)**:
  1. **Layer 1 (`engine` — PROMOTED Round 7)**: Synchronized `num_blocks: 512 -> 64` across `engine_config.py`, `llm.py` (`LLM` + `AsyncLLMEngine`), and `scheduler.py` (`24/24` gates PASS, `G = 1.1047`, `HV = 0.046885`, [`gates/round_07_gates_24.json`](gates/round_07_gates_24.json)).
  2. **Layer 2 (`kernel` — Rounds 4–5)**: Round 4 inspected `csrc/cache/kv_cache.cpp` (lexer-aware balanced delimiter guard caught unclosed `{` pre-`xmake`); Round 5 edited `csrc/cache/kv_cache.hpp` via `mode="line_range"` ([`diffs/round_05.diff`](diffs/round_05.diff)), compiled cleanly via incremental `xmake`, passed `6/6` bit-exact parity (`23/24` gates, [`gates/round_05_gates_24.json`](gates/round_05_gates_24.json)), and rolled back atomically on `G-PERF-05`.
  3. **Layer 3 (`build_runtime` — Round 8)**: Post-promotion Round 8 edited `xmake.lua` ([`diffs/round_08.diff`](diffs/round_08.diff)), compiled cleanly via incremental `xmake`, passed `6/6` bit-exact parity (`23/24` gates, [`gates/round_08_gates_24.json`](gates/round_08_gates_24.json)), and rolled back atomically on `G-PERF-05`.

## Deduplication Notes (Repository `EXACT_DUPLICATE_GROUPS == 0` Policy)

- **Promoted Patch Reproducibility**: Round 7's promoted patch (`a0c29f67`) has exact SHA-256 `64ddb7b6c7b4650b6f34fb2017963b092b776f524d584356fcb0ffb86b5dad2f` (pinned in [`oci_layer_manifest.json`](oci_layer_manifest.json)), proving byte-identical convergence with the independent `v5_live_pro6000` run ([`../v5_live_pro6000/cumulative.patch`](../v5_live_pro6000/cumulative.patch)). To maintain `EXACT_DUPLICATE_GROUPS == 0`, the identical patch copy is referenced canonically rather than duplicated.
- **24GB / 16GB / 12GB Conformance Matrix**: Measured `18,532.0 MiB` clears the `24GB` edge tier (`+4,815.2 MiB` headroom) and `13,281.0 MiB` (`W4A16 Marlin`) clears `16GB` (`+2,283.8 MiB` headroom), byte-identical to [`../v52_live_pro6000/conformance/conformance_report.md`](../v52_live_pro6000/conformance/conformance_report.md).
