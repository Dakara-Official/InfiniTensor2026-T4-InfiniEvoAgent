# InfiniEvoAgent v5.3 — Technical & Verification Report (`Humanize × KDA × RSIBench-Infra`)

> **2026 Autumn InfiniTensor Competition · Track 4 (Agent Track) · Problem #2: Edge Inference Engine Self-Evolving Agent**
>
> - **Team**: `河豚姥爷（费肖禹、李昆洋、张宏宇）` · **GitHub**: [`Dakara-Official`](https://github.com/Dakara-Official)
> - **Pinned Upstream Baseline**: `InfiniLM@3d46cab0e71b895d331c0edd5ba45df6f09d1b62` (`tree=0abc4875`)
> - **Live v5.0 27B Evolved Patch**: [`../records/v5_live_pro6000/cumulative.patch`](../records/v5_live_pro6000/cumulative.patch) (`sha256=64ddb7b6...`, 3 files / 4 entry points synchronized)
> - **Clean-Room Dual-Vendor Patch**: [`../artifacts/final_cumulative.patch`](../artifacts/final_cumulative.patch) (`tree=b9972bef`, `sha256=ebf60e0e...`)

---

## 1. Architectural Rebuild: `Humanize × KDA × RSIBench-Infra`

`InfiniEvoAgent v5.0` rebuilds autonomous edge inference-engine evolution from the ground up on three principled architectures — implemented in pure Python `>=3.10` stdlib with **100% Rule-1 locality** (every Builder and Reviewer LLM call routes exclusively to local self-hosted `InfiniLM` on `127.0.0.1`, guarded by loopback URL enforcement, proxy/redirect stripping, and `infinievo/_guard/sitecustomize.py`):

| Architectural Pillar | Module Location | Key Mechanism |
| :--- | :--- | :--- |
| **Humanize Judgement Engineering** | [`../infinievo/humanize/`](../infinievo/humanize/) | Immutable SHA-256 frozen `PlanContract`, Plan-Comprehension Pre-Flight Gate, **24 Deterministic Mechanical Gates**, strict Dual-Role **Builder ↔ Independent Reviewer** RLCR Markov loop (isolated sessions, zero CoT leakage, mechanical override), SHA-256 `EventLedger`, scoped `grep` / verbatim `read_files` / `replace_all` / duplicate-diff safeguards |
| **KDA Modular Skills** | [`../skills/`](../skills/) | Schema-validated `InfiniWiki` (8 `L1`/`L2` cards + SHA-256-gated `L3` empirical card distillation, 0 dead links), chip-agnostic `profiler_report` (`nvidia_nvml_trace`, `metax_mxsmi_trace`, `ascend_msprof`, `cpu_edge_proc` + `Profiler ↔ Wiki` auto-linking + `compare-series`), Stage-3 `edge_autotuner` + `24GB/16GB/12GB` VRAM conformance suite |
| **RSIBench-Infra Full-Stack Protocol** | [`../infinievo/rsibench/`](../infinievo/rsibench/), [`../docker/`](../docker/) | Explicit 3-layer action space (`engine` / `kernel` / `build_runtime`), 3D Pareto Frontier `(Speedup, VRAM, Accuracy)` UCB1 archive (`pareto_archive.py`), quality-first greedy parity oracle + paired A/B scorer + immutable `.so` rollback, deterministic OCI edge layer packaging, offline HTML dashboard (`scripts/render_dashboard.py`), and multi-layer 27B campaign runner (`scripts/run_v51_multilayer_pro6000.sh`) |

---

## 2. The 24 Deterministic Mechanical Gates (`infinievo/humanize/gates.py`)

Every candidate round is graded programmatically by **24 unskippable gates** across five categories (each individually verified by dedicated passing & failing unit tests in [`../tests/test_v5_humanize_kda_rsibench.py`](../tests/test_v5_humanize_kda_rsibench.py)). Deterministic gates **always override** optimistic LLM verdicts:

| Category | Count | Enforced Invariants |
| :--- | :-: | :--- |
| **`G-STATE`** | 5 | `01` Frozen contract SHA-256 intact · `02` Whitelist edit scope · `03` Clean git round start · `04` Round-dir write isolation · `05` Zero `__pycache__`/binary litter |
| **`G-BUILD`** | 4 | `01` Clean incremental `xmake` / Python AST compile · `02` Zero unauthorized cloud-API imports · `03` Zero `libtorch` injection · `04` Clean diff hygiene |
| **`G-QUAL`** | 5 | `01` Multi-prompt greedy parity oracle · `02` Dynamic sequence length capacity · `03` BS=1 + Batch-4 parity · `04` Zero NaN/crash/OOM · `05` Baseline quality non-regression |
| **`G-PERF`** | 5 | `01` Exclusive-GPU preflight idle check · `02` Warmup + paired/interleaved benchmark · `03` Peak VRAM tracked & within budget · `04` Latency/throughput non-regression · `05` Composite `G` / memory `M` threshold |
| **`G-AUDIT`** | 5 | `01` Unbroken SHA-256 `EventLedger` hash chain · `02` Local loopback endpoint proof · `03` Builder↔Reviewer isolated session & zero CoT leak · `04` Reproducible `git apply --check` · `05` Edge/OCI deployment readiness |

---

## 3. Live 27B Local-`InfiniLM` RLCR Campaign on NVIDIA RTX PRO 6000 (`records/v5_live_pro6000/`)

To validate `InfiniEvoAgent v5.0` end-to-end on real silicon without a single external API call, we first resolved upstream `InfiniLM@3d46cab0`'s AWQ `modules_to_not_convert` exemption limitation ([`../artifacts/deps_provenance/qwen35_awq_modules_to_not_convert.patch`](../artifacts/deps_provenance/qwen35_awq_modules_to_not_convert.patch), 7 files `+81/-15`), unlocking zero-Torch **`QuantTrio/Qwen3.5-27B-AWQ`** (`Qwen3_5ForConditionalGeneration` hybrid GatedDeltaNet + Marlin `W4A16`, `ldd_zero_torch=true`, `load=6.707 s`, BS=1 **`52.58 tok/s`**, Batch-4 **`174.88 tok/s`**, standalone `39,889 MiB`, **`141,485 nvidia` ops / `0` torch**) as our **local Host Brain** on `http://127.0.0.1:8120` (`49,152`-token KV cache, `47,665 MiB` VRAM, leaving ~50 GiB free for isolated target evaluations).

### 3.1 Live 4-Round Compounding RLCR Trajectory (`42` Chained Events, `231,536` Local 27B Tokens, `408.55 s`)

Source artifacts: [`../records/v5_live_pro6000/events.jsonl`](../records/v5_live_pro6000/events.jsonl) (`head=4a5a2403...`), [`../records/v5_live_pro6000/run_summary.json`](../records/v5_live_pro6000/run_summary.json), [`../records/v5_live_pro6000/compare_series.md`](../records/v5_live_pro6000/compare_series.md), [`../records/v5_live_pro6000/docs/plan.json`](../records/v5_live_pro6000/docs/plan.json) (`sha256=9c3ab999...`):

| Round | Builder Action & Safeguards Triggered | 24-Gate Verdict | Isolated 27B Reviewer (Zero Builder CoT) | Measured Metrics (`Qwen3-8B` BF16) | Decision |
| :-: | :--- | :-: | :--- | :--- | :-: |
| 0 | Baseline probe + frozen `PlanContract` (`9c3ab999...`) + `InfiniWiki` retrieval | — | — | VRAM `34,660.0 MiB`, Load `2.308 s`, Decode `77.38 tok/s`, Batch-4 `306.00 tok/s` | Baseline |
| **1** | `builder-r01-9c964abcbb25`: synced `num_blocks: 512 → 128` across `engine_config.py`, `llm.py` (`LLM` + `AsyncLLMEngine`), `scheduler.py` | **`24/24 PASS`** ([`gates`](../records/v5_live_pro6000/gates/round_01_gates_24.json)) | `reviewer-r01-05efbf54acb4` (`3,034` tok): **`COMPLETE`** | VRAM **`20,836.0 MiB` (`-39.88%`)**, Load `2.298 s`, Decode `78.38 tok/s`, Batch-4 `309.05 tok/s`, `G=1.0857`, `6/6` bit-exact | **PROMOTED** (`06aa9a5d`) |
| 2 | Explored C++ quantization (`quant_config`, `w4_*`), blocked at Stage-2 PreFlight (`0/7`) | PreFlight Block | *(Not invoked)* | Zero repository mutations | Skipped |
| **3** | `builder-r03-af0a06a1ec5f`: hit `builder_ambiguous_edit_redirect` on dual constructors in `llm.py` → self-corrected via `replace_all=True` (`128 → 64`) | **`24/24 PASS`** ([`gates`](../records/v5_live_pro6000/gates/round_03_gates_24.json)) | `reviewer-r03-4da740b98d5f` (`3,011` tok): **`COMPLETE`** | VRAM **`18,532.0 MiB` (`-46.53%` / `-16,128 MiB`)**, Load **`2.296 s`**, Decode **`78.70 tok/s`**, Batch-4 **`309.20 tok/s`**, `L=1.0095`, `T=1.0128`, `M=1.3243`, **`G=1.1063`** *(vs baseline; incremental vs R1 `M=1.0542, G=1.0189` also strictly passes `G-PERF-05`!)*, `6/6` bit-exact | **PROMOTED** (`dc66d2e9`) |
| 4 | `builder-r04-27c64fdbdee3`: tested `num_blocks: 64 → 32` (`17,380 MiB`) | `23/24` (`G-PERF-05` fail) ([`gates`](../records/v5_live_pro6000/gates/round_04_gates_24.json)) | `reviewer-r04-0b714250f36b` (`3,081` tok): **`REVISE`** | Marginal gain vs R3 (`M=1.0294 < 1.0500`, `G=1.0087 < 1.0150`) | **ROLLED BACK** |

- **Scientific Transparency Note**: In Round 3, because Round 2 exited at PreFlight without creating `round_02/cand_edge.json`, `G-PERF-05` evaluated Round 3 cumulatively against `v0_baseline` (`G=1.1063, M=1.3243`). Independently recomputing Round 3 incrementally against Round 1 (`20,836 → 18,532 MiB`) confirms `M_inc = (20836/18532)^0.45 = 1.0542 >= 1.0500` and `G_inc = 1.0189 >= 1.0150`, so Round 3 strictly clears `G-PERF-05` under both cumulative and incremental accounting. We also hardened `infinievo/cli.py` to track `last_cand_metrics` across skipped PreFlight rounds.
- **Stage 3 Edge Autotuning & OCI Packaging**: `skills/edge_autotuner` emitted [`../records/v5_live_pro6000/edge_autotuned/dispatch_plan.json`](../records/v5_live_pro6000/edge_autotuned/dispatch_plan.json) confirming **`cuda_24gb fits_budget=true`** (`18,532.0 ≤ 24,576 MiB` — unlocking 24 GiB workstation/edge GPUs for BF16 `Qwen3-8B`!) and [`../records/v5_live_pro6000/oci_layer_manifest.json`](../records/v5_live_pro6000/oci_layer_manifest.json) (`sha256:95ec5de9...`, `40,960 B`).

### 3.2 Live `v5.2` Multi-Layer + Pareto Archive + L3 Distillation Proof (`records/v52_live_pro6000/`)

To validate every `v5.1`/`v5.2` subsystem end-to-end on real Blackwell hardware, we ran [`../scripts/run_v51_multilayer_pro6000.sh`](../scripts/run_v51_multilayer_pro6000.sh) unattended on a fresh zero-Torch `InfiniLM@3d46cab0` stack ([`../records/v52_live_pro6000/host_ldd.txt`](../records/v52_live_pro6000/host_ldd.txt), `0 libtorch`) driven 100% locally by `QuantTrio/Qwen3.5-27B-AWQ` on `http://127.0.0.1:8120` (`27` chained SHA-256 events, `head=5c770aff...`, `174,555` local 27B tokens, `600.25 s`):
- **Round 1 Promotion (`a94565e6`)**: Triggered `builder_empty_edits_redirect` → `builder_grep` → `builder_inspect` → `builder_ambiguous_edit_redirect`, synced `num_blocks: 512 → 128` across 3 files ([`../records/v52_live_pro6000/cumulative.patch`](../records/v52_live_pro6000/cumulative.patch)), cleared **`24/24` Mechanical Gates** + Isolated 27B Reviewer `COMPLETE`, reducing peak VRAM **`34,660 → 20,836 MiB` (`-39.88%`)**, increasing Decode `77.70 → 78.46 tok/s` (`+0.98%`) and Batch-4 `304.56 → 309.36 tok/s` (`+1.58%`), `M = 1.2564`, `G = 1.0791`, `6/6` bit-exact.
- **Live 3D Pareto UCB1 Steering & Honest Round 2–6 Disclosure**: [`../records/v52_live_pro6000/pareto_archive.json`](../records/v52_live_pro6000/pareto_archive.json) recorded `frontier=['round_01']`, exact 3D `hypervolume_proxy = 0.040416`, and steered Rounds 2–6 via UCB1 to explore the unvisited `kernel` layer (`recommended_layer='kernel'`). In Rounds 2–6, the local 27B model's multi-line C++ kernel JSON proposals hit completion length truncation mid-JSON and were safely caught by `RLCREngine`'s strict parser with zero repository mutations, preserving the verified Round 1 commit.
- **Live Stage-3 Artifacts**: Emitted SHA-256-verified `InfiniWiki L3` card ([`../records/v52_live_pro6000/distilled_wiki/emp_v52_live_pro6000.md`](../records/v52_live_pro6000/distilled_wiki/emp_v52_live_pro6000.md), `0` dead links), live `24GB/16GB/12GB` conformance ([`../records/v52_live_pro6000/conformance/conformance_report.md`](../records/v52_live_pro6000/conformance/conformance_report.md)), deterministic OCI layer manifest ([`../records/v52_live_pro6000/oci_layer_manifest.json`](../records/v52_live_pro6000/oci_layer_manifest.json), `sha256:ec74785b...`, `40,960 B`), and self-contained offline HTML dashboard ([`../records/v52_live_pro6000/dashboard.html`](../records/v52_live_pro6000/dashboard.html), `14,173 B`).
- **`v5.3` Kernel-Layer Edit & Truncation-Recovery Hardening**: Directly addressing the Round 2–6 C++ completion truncation observed above, `v5.3` adds compact `mode="line_range"` (with `expected_anchor` and `max_hunk_lines` guards) and strict pure-stdlib `mode="unified_diff"` editing, lexer-aware C++/CUDA balanced-delimiter validation (`infinievo/edit.py`), layer-aware C++ snippet priming + line-numbered `read_files` windows, higher layer-scaled completion budgets (`--builder-max-tokens 4096`, `--kernel-max-tokens 6144`) with 1.5× `JSONTruncationError` auto-recovery and cross-round temperature diversity (`infinievo/backend.py`, `infinievo/humanize/rlcr_loop.py`), verified by 22 dedicated tests (`tests/test_v53_kernel_edits_and_truncation.py`).

---

## 4. Clean-Room Dual-Vendor 8-Pair Interleaved A/B Verification

Applying [`../artifacts/final_cumulative.patch`](../artifacts/final_cumulative.patch) onto fresh clones of `InfiniLM@3d46cab0` (identical Git tree `b9972befdf6d59b045f4f52c446c17180ba5d9c8`; logs in [`../artifacts/cleanroom_apply_verify.txt`](../artifacts/cleanroom_apply_verify.txt)) and evaluating **8 interleaved pairs (16 isolated processes × 4 inner repeats)** under exclusive GPU control yields statistically significant (`p_two = 0.0078 < 0.01`) gains on both hardware architectures:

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

> **Transparency Note**: In [`../records/ab_nvidia_pro6000.json`](../records/ab_nvidia_pro6000.json), Pair 0 baseline experienced cold filesystem page-cache loading (`48.32 → 2.78 s`, `G = 1.3398`); warm Pairs 1–7 cluster tightly at `G = 1.0964–1.0985`, confirming the headline median `G = 1.0976`.

---

## 5. Four-Platform Edge Deployment & Finals (`qwen3_5` 27B / Marlin `W4A16`) Proof

- **4-Platform Edge Matrix** ([`../edge/edge_verification_summary.json`](../edge/edge_verification_summary.json)):
  - **NVIDIA RTX PRO 6000 Blackwell**: Paged BF16 **`34,660 → 18,532 MiB` (`-46.53%`)**, `310.32 → 310.14 tok/s`, **`384/384` bit-exact**; static FP16 `edge_cuda_jetson.env`: `ok=true`, `16,516 MiB`, `77.36 tok/s`.
  - **MetaX C550 Low-VRAM**: `edge_c550_lowvram.env` **`34,336 → 18,208 MiB` (`-46.97%`)**, `245.53 → 247.39 tok/s` (`+0.76%`), **`384/384` bit-exact**.
  - **ARM64 `aarch64` Pure-CPU (`openEuler`, GCC 12.3)**: `libinfinirt.so` (`157 KiB`) + `libinfiniops.so` (`2.1 MiB`, 12 CPU ops), `ldd` zero GPU/NPU/Torch, patch apply PASS.
  - **x86_64 Pure-CPU**: `libinfinirt.so` (`130 KiB`) + `libinfiniops.so` (`2.0 MiB`), `ldd` zero GPU/Torch.
- **Finals `qwen3_5` + Zero-Torch Marlin `W4A16` Proof** ([`../records/w4_qwen35_readiness.json`](../records/w4_qwen35_readiness.json)):
  - **`QuantTrio/Qwen3.5-27B-AWQ`** (`27B` hybrid GatedDeltaNet + Marlin `W4A16`, `ldd_zero_torch=true`): **`load_s=6.707 s`**, **BS=1 `52.58 tok/s`**, **Batch-4 `174.88 tok/s`**, **`39,889 MiB`**, **`141,485 nvidia` ops** (`W4MarlinGemm: 37,356`, `CausalConv1d: 6,336`, `RecurrentGatedDeltaRule: 6,192`, `ChunkGatedDeltaRule: 144`, `FlashAttnWithKvcache: 2,064`, `0` torch) — and directly powered our live `InfiniEvoAgent v5.0` RLCR campaign!
  - **`Qwen/Qwen3.5-0.8B`**: **`203.39 tok/s`**, `19,202` `nvidia` GatedDeltaNet + Attention ops + `158` scalar `cpu` ops.
  - **`Qwen/Qwen3-8B-AWQ`** + evolved `num_blocks=64` (`ldd_zero_torch=true`): **BS=1 `166.02 tok/s` (`2.11×`)**, **Batch-4 `649.50 tok/s` (`2.07×`)**, **VRAM `13,281 MiB` (`-62.03%` / `-21,701 MiB` vs baseline BF16)**, `32,928` `nvidia` ops (`W4MarlinGemm: 9,792`).

---

## 6. Anti-Cheat & Cryptographic Verification

- **Loopback + Socket Guard**: `infinievo/backend.py` enforces loopback-only `http://127.0.0.1` / `localhost` / `::1`, disables proxies/redirects, and `infinievo/_guard/sitecustomize.py` blocks outbound non-loopback `socket.connect` in subprocesses.
- **Unbroken SHA-256 Hash Chains**:
  - **Live `v5.2` Multi-Layer PRO 6000 RLCR (`records/v52_live_pro6000/events.jsonl`)**: `27` events, `174,555` local 27B tokens, `600.25 s` local LLM time, `head=5c770aff...`, `ok=true`.
  - **Live `v5.0` Compounding PRO 6000 RLCR (`records/v5_live_pro6000/events.jsonl`)**: `42` events, `231,536` local 27B tokens, `408.55 s` local LLM time, `head=4a5a2403...`, `ok=true`.
  - **Historical 22-Wave Archive (`records/all_22_chains_summary.json` + `records/trajectory.jsonl`)**: `22/22` chains PASS (`7,558` events, `209` generations, `5` accepted commits, `2,559` local calls, `18,168,144` tokens, `25,870.4 s` local compute — zero external APIs; primary `597`-event chain verified live).
- **One-Command Offline Verification**: `python3 -B scripts/verify_repo.py` verifies `SHA256SUMS.txt` `100%`, `0` duplicates, verbatim signed `HONOR_CODE.md`, Python AST, `8/8` InfiniWiki cards (`0` dead links), all `140/140` unit & integration tests (`-W error::ResourceWarning`), ALL THREE cryptographic hash chains (`27` + `42` + `597` events), and link/secret hygiene.
