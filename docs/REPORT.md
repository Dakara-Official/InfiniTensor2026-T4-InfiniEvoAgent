# InfiniEvoAgent — Technical & Verification Report

> **2026 Autumn InfiniTensor Competition · Track 4 (Agent Track) · Problem #2: Edge Inference Engine Self-Evolving Agent**
>
> - **Team**: `河豚姥爷（费肖禹、李昆洋、张宏宇）` · **GitHub**: [`Dakara-Official`](https://github.com/Dakara-Official)
> - **Pinned Upstream Baseline**: `InfiniLM@3d46cab0e71b895d331c0edd5ba45df6f09d1b62` (`tree=0abc4875`)
> - **Live PRO 6000 Evidence**: [`../records/v54_live_pro6000/README.md`](../records/v54_live_pro6000/README.md) (`113` SHA-256 events, **`G = 1.1208`**, **`HV = 0.053445`**, `-51.52%` VRAM `34,660 → 16,804 MiB`, interactive offline [`dashboard.html`](../records/v54_live_pro6000/dashboard.html))
> - **Evolved Patches**: [`../records/v54_live_pro6000/cumulative.patch`](../records/v54_live_pro6000/cumulative.patch) (`num_blocks: 512 → 128 → 16`, 3 files / 4 entry points synchronized) & [`../artifacts/final_cumulative.patch`](../artifacts/final_cumulative.patch) (clean-room dual-vendor 8-pair A/B patch)

---

## 1. Architecture: `Humanize × KDA × RSIBench-Infra`

`InfiniEvoAgent` is implemented in pure Python `>=3.10` stdlib with a strict acyclic module DAG (`edit`/`backend`/`ledger` → `rsibench` → `humanize` → `cli`) and **100% Rule-1 locality** (every Builder and Reviewer LLM call routes exclusively to local self-hosted `InfiniLM` on `127.0.0.1`, enforced by loopback URL validation, proxy/redirect stripping, and `infinievo/_guard/sitecustomize.py`):

| Pillar | Modules | Core Capabilities |
| :--- | :--- | :--- |
| **Humanize Judgement Engineering** | [`../infinievo/humanize/`](../infinievo/humanize/) | SHA-256 frozen `PlanContract`, Plan-Comprehension Pre-Flight Gate, **24 Deterministic Mechanical Gates**, strict Dual-Role **Builder ↔ Independent Reviewer** RLCR Markov loop (fresh isolated sessions, zero Builder CoT leakage, mechanical override), SHA-256 `EventLedger`, factual `observed_engine_config` carry + automatic `vram → decode` bottleneck shift once `<= 23,000 MiB`, scoped `grep` / byte-budgeted `read_files` / no-op & duplicate-diff guards / zero-delta diagnostics |
| **KDA Modular Skills** | [`../skills/`](../skills/) | Schema-validated `InfiniWiki` (`8` `L1`/`L2` cards + SHA-256-gated `L3` empirical card distillation, `0` dead links), chip-agnostic `profiler_report` (`nvidia_nvml_trace`, `metax_mxsmi_trace`, `ascend_msprof`, `cpu_edge_proc` + `Profiler ↔ Wiki` auto-linking + layer-aware `compare-series`), Stage-3 `edge_autotuner` + `24GB/16GB/12GB` VRAM conformance suite |
| **RSIBench-Infra Full-Stack Protocol** | [`../infinievo/rsibench/`](../infinievo/rsibench/), [`../infinievo/edit.py`](../infinievo/edit.py), [`../infinievo/cli.py`](../infinievo/cli.py), [`../docker/`](../docker/) | Explicit 3-layer action space (`engine` / `kernel` / `build_runtime`), **Multi-Mode Targeted Kernel Editor** (`search_replace` + `line_range` w/ anchor & hunk caps + pure-stdlib `unified_diff` + lexer-aware C++/CUDA balanced delimiter validator), truncation-aware 1.5× completion recovery (`4096`/`6144` tokens), **3D Pareto Frontier `(Speedup, VRAM, Accuracy)` UCB1 Archive**, `wait_for_gpu_quiet()` before `check_gpu_preflight_idle()` race fix, clean-room interleaved `verify-ab` CLI (vendor GPU pinning, `*_OVERRIDE` propagation, `inner_repeats` median timing, fail-closed drift guard) + immutable `.so` rollback, deterministic `5.4.0` OCI edge layer packaging, zero-CDN offline HTML dashboard (`scripts/render_dashboard.py`), canonical entrypoint trio (`scripts/install.sh`, `scripts/start_model.sh`, `scripts/run_agent.sh`), and 1-command live campaign runner (`scripts/run_multilayer_pro6000.sh`) |

---

## 2. The 24 Deterministic Mechanical Gates (`infinievo/humanize/gates.py`)

Every candidate round is graded programmatically by **24 unskippable gates** across five categories (each verified with both passing and failing tests in [`../tests/test_v5_humanize_kda_rsibench.py`](../tests/test_v5_humanize_kda_rsibench.py)). Deterministic gates **always override** optimistic LLM verdicts:

| Category | Count | Enforced Invariants |
| :--- | :-: | :--- |
| **`G-STATE`** | 5 | `01` Frozen contract SHA-256 intact · `02` Whitelist edit scope · `03` Clean git round start · `04` Round-dir write isolation · `05` Zero `__pycache__`/binary litter |
| **`G-BUILD`** | 4 | `01` Clean incremental `xmake` / Python AST / C++ delimiter compile · `02` Zero unauthorized cloud-API imports · `03` Zero `libtorch` injection · `04` Clean diff hygiene |
| **`G-QUAL`** | 5 | `01` Multi-prompt greedy parity oracle · `02` Dynamic sequence length capacity · `03` BS=1 + Batch-4 parity · `04` Zero NaN/crash/OOM · `05` Baseline quality non-regression |
| **`G-PERF`** | 5 | `01` Exclusive-GPU preflight idle check (after `wait_for_gpu_quiet`) · `02` Warmup + paired/interleaved benchmark · `03` Peak VRAM tracked & within budget · `04` Latency/throughput non-regression · `05` Composite `G` / memory `M` threshold |
| **`G-AUDIT`** | 5 | `01` Unbroken SHA-256 `EventLedger` hash chain · `02` Local loopback endpoint proof · `03` Builder↔Reviewer isolated session & zero CoT leak · `04` Reproducible `git apply --check` · `05` Edge/OCI deployment readiness |

---

## 3. Live 100%-Local 27B Multi-Layer Compounding Campaign (`records/v54_live_pro6000/`)

To validate `InfiniEvoAgent` end-to-end on real silicon with zero external APIs, we first resolved upstream `InfiniLM@3d46cab0`'s AWQ `modules_to_not_convert` exemption limitation ([`../artifacts/deps_provenance/qwen35_awq_modules_to_not_convert.patch`](../artifacts/deps_provenance/qwen35_awq_modules_to_not_convert.patch), isolated strictly to the local host serving environment), unlocking zero-Torch **`QuantTrio/Qwen3.5-27B-AWQ`** (`Qwen3_5ForConditionalGeneration` hybrid GatedDeltaNet + Marlin `W4A16`, `ldd_zero_torch=true`, BS=1 `52.58 tok/s`, Batch-4 `174.88 tok/s`, `141,485 nvidia` ops / `0` torch) on `http://127.0.0.1:8120`.

Running 12 unattended rounds against pristine `InfiniLM@3d46cab0` (`Qwen3-8B` BF16, [`../records/v54_live_pro6000/host_ldd.txt`](../records/v54_live_pro6000/host_ldd.txt) `0 libtorch`) produced **`113` chained SHA-256 events** (`627,758` local 27B tokens, `1,084.59 s`, **`0` truncations**, **`0` false `G-PERF-01`**) across **all 3 RSIBench layers (`engine: 4 / kernel: 3 / build_runtime: 2`)** with **true 2-generation compounding**:

| Round | Layer | Autonomous Action, Safeguards & Compilation | 24-Gate Verdict | Measured Metrics (`Qwen3-8B` BF16) | Decision |
| :-: | :-: | :--- | :-: | :--- | :-: |
| 0 | Baseline | Frozen `PlanContract` (`efdf1e81...`) + `observed_engine_config` + `InfiniWiki` retrieval | — | VRAM `34,660.0 MiB`, Load `2.136 s`, Decode `77.79 tok/s`, Batch-4 `306.41 tok/s`, `HV=0.010000` | Baseline |
| 1 | `engine` | Single-file `engine_config.py` edit (`512 → 128`, [`diffs/round_01.diff`](../records/v54_live_pro6000/diffs/round_01.diff)); diagnosed constructor shadowing | `23/24` (`G-PERF-05`) | VRAM `34,660.0 MiB`, `6/6` bit-exact | **ROLLED BACK** |
| **3** | **`engine`** | Synchronized `mode="line_range"` edit `num_blocks: 512 → 128` across `engine_config.py`, `llm.py`, `scheduler.py` ([`diffs/round_03.diff`](../records/v54_live_pro6000/diffs/round_03.diff)) | **`24/24 PASS`** ([`gates`](../records/v54_live_pro6000/gates/round_03_gates_24.json)) + Isolated 27B `COMPLETE` | VRAM **`20,836.0 MiB` (`-39.88%`)**, Decode **`78.55 tok/s`**, Batch-4 **`309.66 tok/s`**, `L=1.0048`, `T=1.0104`, `M=1.2564`, **`G=1.0845`**, **`HV=0.039347`**, `6/6` bit-exact | **PROMOTED** (`852f8bb7`) |
| 4 & 6 | **`kernel` (C++)** | `mode="line_range"` edits to `csrc/cache/kv_cache.cpp` ([`diffs/round_04.diff`](../records/v54_live_pro6000/diffs/round_04.diff)) & `csrc/layers/linear/base_linear.cpp` ([`diffs/round_06.diff`](../records/v54_live_pro6000/diffs/round_06.diff)), **compiled cleanly via incremental `xmake`**, `6/6` bit-exact oracle | `23/24` (`G-PERF-05`) | `20,836.0 MiB`, `0` regressions, `6/6` bit-exact (heavy compute lives in external `libinfiniops.so`) | **ROLLED BACK** |
| 5 | **`build_runtime`** | `xmake.lua` edit (`search_replace`, [`diffs/round_05.diff`](../records/v54_live_pro6000/diffs/round_05.diff)), **compiled cleanly via incremental `xmake`**, `6/6` bit-exact | `23/24` (`G-PERF-05`) | `20,836.0 MiB`, `6/6` bit-exact | **ROLLED BACK** |
| 8 | **`kernel` (C++)** | `mode="line_range"` edit to `csrc/layers/quantization/w4_marlin_adapter.cpp` ([`diffs/round_08.diff`](../records/v54_live_pro6000/diffs/round_08.diff)); caught at compile time | `12/24` (`G-BUILD-01`, [`gates`](../records/v54_live_pro6000/gates/round_08_gates_24.json)) | Atomic git + `.so` snapshot rollback (`0` residual drift) | **ROLLED BACK** |
| 10 | `engine` | Single-file `engine_config.py` (`128 → 32`, [`diffs/round_10.diff`](../records/v54_live_pro6000/diffs/round_10.diff)) | `23/24` (`G-PERF-05`) | `20,836.0 MiB`, `6/6` bit-exact | **ROLLED BACK** |
| **11** | **`engine`** | Compounding `mode="search_replace"` edit `num_blocks: 128 → 16` across 3 files ([`diffs/round_11.diff`](../records/v54_live_pro6000/diffs/round_11.diff); net [`cumulative.patch`](../records/v54_live_pro6000/cumulative.patch), `4,096`-token KV pool `>= 2,048` budget) | **`24/24 PASS`** ([`gates`](../records/v54_live_pro6000/gates/round_11_gates_24.json)) + Isolated 27B `COMPLETE` | VRAM **`16,804.0 MiB` (`-51.52%`, `2.0626×`)**, Load **`2.138 s`**, Decode **`78.59 tok/s` (`+1.03%`)**, Batch-4 **`309.61 tok/s` (`+1.04%`)**, `L=1.0068`, `T=1.0104`, `M=1.3841`, **`G=1.1208`**, **`HV=0.053445` (`+434.4%`)**, `6/6` bit-exact | **PROMOTED** (`80f6ed83`) |
| 12 | **`build_runtime`** | Post-R11 `mode="line_range"` edit to `xmake.lua` ([`diffs/round_12.diff`](../records/v54_live_pro6000/diffs/round_12.diff)), **compiled cleanly via incremental `xmake`**, `6/6` bit-exact | `23/24` (`G-PERF-05`) | `16,804.0 MiB`, `6/6` bit-exact | **ROLLED BACK** |

- **Stage-3 Artifacts**: Distilled `L3` Wiki card ([`../records/v54_live_pro6000/distilled_wiki/emp_v54_live_pro6000.md`](../records/v54_live_pro6000/distilled_wiki/emp_v54_live_pro6000.md), `0` dead links), live `24GB/16GB/12GB` conformance report ([`../records/v54_live_pro6000/conformance/conformance_report.md`](../records/v54_live_pro6000/conformance/conformance_report.md), **`24GB PASS +6,543.2 MiB`**), OCI manifest ([`../records/v54_live_pro6000/oci_layer_manifest.json`](../records/v54_live_pro6000/oci_layer_manifest.json)), Stage-3 `edge_autotuned` ([`../records/v54_live_pro6000/edge_autotuned/dispatch_plan.json`](../records/v54_live_pro6000/edge_autotuned/dispatch_plan.json)), and zero-CDN HTML dashboard ([`../records/v54_live_pro6000/dashboard.html`](../records/v54_live_pro6000/dashboard.html)).
- **Roofline Finding on `csrc/`**: Because compute-intensive kernels (`gemm`, `rms_norm`, `rotary_embedding`, `flash_attn_with_kvcache`, `silu_and_mul`, `reshape_and_cache_flash`) live inside precompiled external `libinfiniops.so`, single-file edits in `target_infinilm/csrc/` sit near dispatch roofline (`G ≈ 1.000–1.005 < 1.015`). Our autonomous loop honestly evaluated, compiled, oracle-checked, and rolled back these rounds rather than bypassing `G-PERF-05`.

---

## 4. Clean-Room Dual-Vendor 8-Pair Interleaved A/B Verification

Applying [`../artifacts/final_cumulative.patch`](../artifacts/final_cumulative.patch) onto fresh clones of `InfiniLM@3d46cab0` (logs in [`../artifacts/cleanroom_apply_verify.txt`](../artifacts/cleanroom_apply_verify.txt)) and evaluating **8 interleaved pairs (16 isolated processes × 4 inner repeats)** under exclusive GPU control yields statistically significant (`p_two = 0.0078 < 0.01`) gains on both hardware architectures:

| Metric (`Qwen3-8B` BF16 · Median of 8 Pairs) | MetaX C550 Base | MetaX C550 Evolved | C550 Delta | NVIDIA PRO 6000 Base | NVIDIA PRO 6000 Evolved | NVIDIA Delta |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: |
| **Composite Score `G`** | `1.0000` | **`1.0999`** | **`+9.99%` (`8/8`, `p = 0.0078`)** | `1.0000` | **`1.0976`** | **`+9.76%` (`8/8`, `p = 0.0078`)** |
| **Memory Score `M`** | `1.0000` | **`1.3245`** | **`+32.45%` (`8/8`, `p = 0.0078`)** | `1.0000` | **`1.3212`** | **`+32.12%` (`8/8`, `p = 0.0078`)** |
| **Peak Polled VRAM (MiB)** | `34,704` | **`18,576`** | **`-16,128 MiB` (`-46.47%` / `1.868×`)** | `34,982` | **`18,854`** | **`-16,128 MiB` (`-46.10%` / `1.855×`)** |
| **Cold Load Latency (s)** | `7.569` | **`7.405`** | **`+2.21%` faster** | `2.445` | `2.440` | `+0.20%` |
| **Latency `L` / `L_runtime`** | `1.0000` | `1.0045` / `1.0004` | `7/8` / `4/8` wins | `1.0000` | `1.0006` / `1.0002` | `6/8` / `6/8` wins |
| **Throughput `T`** | `1.0000` | `1.0001` | zero regression | `1.0000` | `1.0002` | zero regression |
| **Batch-4 Throughput (`tok/s`)** | `246.86` | `247.25` | `+0.15%` | `313.46` | `313.49` | `+0.01%` |
| **9-Prompt Greedy Oracle** | `8/8 × 9/9` | **`8/8 × 9/9`** | **`100%` bit-exact** | `8/8 × 9/9` | **`8/8 × 9/9`** | **`100%` bit-exact** |

> **Transparency Note**: In [`../records/ab_nvidia_pro6000.json`](../records/ab_nvidia_pro6000.json), Pair 0 baseline experienced cold page-cache loading (`48.32 → 2.78 s`, `G = 1.3398`); warm Pairs 1–7 cluster tightly at `G = 1.0964–1.0985`, confirming the headline median `G = 1.0976`.

---

## 5. Four-Platform Edge Deployment & Official Model Alignment (`Qwen3.8-27B` / Edge `W4`)

- **Official Model & Edge `W4` Alignment (`2026-12-16` / `2026-12-22` Notices)**: Per organizer announcements, **`Qwen3.8-27B`** is the designated final-stage model and **edge `W4` quantization** is supported for edge deployment targets. At mid-term submission, upstream `InfiniLM` does not yet implement `Qwen3.8-27B` and official weights are unreleased. We therefore validate the full 100%-local 27B hybrid-attention `W4A16` loop today on **`QuantTrio/Qwen3.5-27B-AWQ`** (`52.58 tok/s` BS=1, `ldd_zero_torch=true`) and verify edge `W4` deployment with **`Qwen3-8B-AWQ`** (`13,281 MiB`, `16GB` edge PASS `+2,283.8 MiB`). `InfiniEvoAgent`, `scripts/start_model.sh` (auto `--awq`/`--gptq` + backend/GPU detection), `scripts/run_agent.sh`, and `skills/edge_autotuner` are 100% model-agnostic for immediate drop-in switch once `Qwen3.8-27B` and upstream `InfiniLM` support land.
- **4-Platform Edge Matrix** ([`../edge/edge_verification_summary.json`](../edge/edge_verification_summary.json)):
  - **NVIDIA RTX PRO 6000 Blackwell**: Paged BF16 `34,660 → 18,532 MiB` (`-46.53%`, `384/384` bit-exact; live compounded R11 reaches **`16,804 MiB` `-51.52%`**); static FP16 `edge_cuda_jetson.env`: `16,516 MiB`, `77.36 tok/s`.
  - **MetaX C550 Low-VRAM**: `edge_c550_lowvram.env` `34,336 → 18,208 MiB` (`-46.97%`), `245.53 → 247.39 tok/s` (`+0.76%`), `384/384` bit-exact.
  - **ARM64 `aarch64` Pure-CPU (`openEuler`, GCC 12.3)**: `libinfinirt.so` (`157 KiB`) + `libinfiniops.so` (`2.1 MiB`, 12 CPU ops), `ldd` zero GPU/NPU/Torch.
  - **x86_64 Pure-CPU**: `libinfinirt.so` (`130 KiB`) + `libinfiniops.so` (`2.0 MiB`), `ldd` zero GPU/Torch.
- **Zero-Torch `qwen3_5` 27B & Marlin `W4A16` Measurements** ([`../records/w4_qwen35_readiness.json`](../records/w4_qwen35_readiness.json)):
  - **`QuantTrio/Qwen3.5-27B-AWQ`** (`27B` hybrid GatedDeltaNet + Marlin `W4A16`, `ldd_zero_torch=true`): `load_s=6.707 s`, BS=1 **`52.58 tok/s`**, Batch-4 **`174.88 tok/s`**, `39,889 MiB`, **`141,485 nvidia` ops** / `0` torch.
  - **`Qwen/Qwen3.5-0.8B`**: **`203.39 tok/s`**, `19,202` `nvidia` ops + `158` scalar `cpu` ops.
  - **`Qwen/Qwen3-8B-AWQ`** + evolved `num_blocks=64` (`ldd_zero_torch=true`): BS=1 **`166.02 tok/s` (`2.11×`)**, Batch-4 **`649.50 tok/s` (`2.07×`)**, **VRAM `13,281 MiB` (`-62.03%`, `16GB` edge tier PASS `+2,283.8 MiB`)**.

---

## 6. Anti-Cheat & Cryptographic Verification

- **Loopback + Socket Guard**: `infinievo/backend.py` enforces loopback-only `http://127.0.0.1` / `localhost` / `::1`, disables proxies/redirects, and `infinievo/_guard/sitecustomize.py` blocks outbound non-loopback `socket.connect` in subprocesses.
- **Two Canonical Unbroken SHA-256 Hash Chains (`710` Verified Events)**:
  - **Live PRO 6000 2-Step Compounding RLCR (`records/v54_live_pro6000/events.jsonl`)**: `113` events, `627,758` local 27B tokens, `1,084.59 s`, `0` truncations, `0` false `G-PERF-01`, `head=fa2988dc...`, `ok=true`.
  - **Cross-Vendor MetaX C550 Campaign (`records/trajectory.jsonl` + `records/all_22_chains_summary.json`)**: Primary `597`-event chain verified live (`head=a3f0338b...`, `ok=true`); full `22/22` historical waves total `7,558` events, `2,559` local calls, `18,168,144` tokens, and `25,870.4 s` local compute with zero external APIs.
- **One-Command Offline Verification**: `python3 -B scripts/verify_repo.py` + `pytest -q -W error` verify `SHA256SUMS.txt` `100%`, `0` duplicates, verbatim signed `HONOR_CODE.md`, Python AST, `8/8` InfiniWiki cards (`0` dead links), all `162/162` zero-warning unit & integration tests, both cryptographic hash chains (`113 + 597 = 710` events), zero-CDN offline HTML dashboard integrity, and link/secret hygiene.
