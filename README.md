# InfiniEvoAgent v5.3 — Autonomous Edge Inference Engine Evolution (`Humanize × KDA × RSIBench-Infra`)

> **2026 Autumn InfiniTensor Competition · Track 4 (Agent Track) · Problem #2: Edge Inference Engine Self-Evolving Agent**
>
> - **Team (`小组名称`)**: `河豚姥爷`
> - **Members (`参赛队员`)**: `费肖禹、李昆洋、张宏宇`
> - **GitHub**: [`Dakara-Official`](https://github.com/Dakara-Official) · [`InfiniTensor2026-T4-InfiniEvoAgent`](https://github.com/Dakara-Official/InfiniTensor2026-T4-InfiniEvoAgent)
> - **Rule-1 Genuine Autonomy**: 100% of Builder and Reviewer LLM calls route **exclusively** to local self-hosted `InfiniLM` (`127.0.0.1`), enforced by loopback-only HTTP validation, proxy/redirect stripping, a Python socket guard (`infinievo/_guard/sitecustomize.py`), and **four unbroken cryptographic SHA-256 hash-chained ledgers** (`76`-event live `v5.3` 3-layer PRO 6000 RLCR + `27`-event live `v5.2` PRO 6000 RLCR + `42`-event live `v5.0` compounding PRO 6000 RLCR + `597`-event MetaX C550 campaign).

---

## Live `v5.3` 3-Layer Local-27B Proof on NVIDIA RTX PRO 6000 Blackwell (`records/v53_live_pro6000/`)

`InfiniEvoAgent v5.3` executed an unattended **8-round multi-layer closed-loop evolution** on a single **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GiB, CUDA 13.0)** driven **100% locally** by zero-Torch **27B `QuantTrio/Qwen3.5-27B-AWQ`** (`Qwen3_5ForConditionalGeneration` hybrid GatedDeltaNet + Marlin `W4A16`, `ldd_zero_torch=true`, `0 libtorch`, `52.58 tok/s` BS=1 / `174.88 tok/s` Batch-4) served on `http://127.0.0.1:8120`, optimizing pristine upstream `InfiniLM@3d46cab0` (`Qwen3-8B` BF16). Open the self-contained zero-CDN **[`records/v53_live_pro6000/dashboard.html`](records/v53_live_pro6000/dashboard.html)** in any browser to interactively inspect the trajectory, 3D Pareto frontier, syntax-highlighted diffs across all 3 layers, `24GB/16GB/12GB` conformance, and 24 mechanical gates!

| Metric (`records/v53_live_pro6000/run_summary.json`) | Baseline (`v0_baseline`) | Evolved (`v1_round07`, `a0c29f67`) | Delta / Verified Gain |
| :--- | ---: | ---: | ---: |
| **Composite Gain `G = (L·T·M)^(1/3)`** | `1.0000` | **`1.1047`** | **`+10.47%` (All-Time Track 4 Multi-Layer Record)** |
| **3D Pareto Hypervolume (`HV`)** | `0.010000` | **`0.046885`** | **`+368.9%` (`pareto_archive.json`)** |
| **Peak Polled VRAM (`Qwen3-8B` BF16)** | `34,660.0 MiB` | **`18,532.0 MiB`** | **`-16,128.0 MiB` (`-46.53%`, `M = 1.3243`)** |
| **Latency (`TTFT` / `TPOT`, `load_s`)** | `13.02 / 12.86 ms` (`2.392 s`) | **`12.91 / 12.73 ms` (`2.384 s`)** | **`L = 1.0076` (`L_runtime = 1.0084`)** |
| **Throughput (BS=1 Decode / Batch-4)** | `77.74 / 306.60 tok/s` | **`78.56 / 309.76 tok/s`** | **`T = 1.0105` (`+1.05%` / `+1.03%`)** |
| **Quality Oracle & Mechanical Gates** | `6/6` bit-exact | **`6/6` bit-exact · `0 libtorch`** | **`24/24` PASS + Isolated 27B Reviewer `COMPLETE`** |

### Full 3-Layer RSIBench-Infra Exploration & Mechanical Discipline (`76` Chained Events, `0` Truncations)

| RSIBench Layer | Live Rounds (`layer_visits`) | Autonomous Action & Mechanical Gate Outcome | Raw Proof |
| :--- | :-: | :--- | :--- |
| **Layer 1: `engine` (Python)** | `3` visits (R1, R3, **R7**) | R1/R3 diagnosed single-file override shadowing (`zero-delta diagnostic` + `builder_grep`); **R7** hit `builder_ambiguous_edit_redirect`, synchronized `num_blocks: 512 → 64` across `engine_config.py`, `llm.py` (`LLM` + `AsyncLLMEngine`), `scheduler.py` → **`24/24` PASS + Isolated 27B `COMPLETE` → PROMOTED (`a0c29f67`, `G = 1.1047`)** | [`gates/round_07_gates_24.json`](records/v53_live_pro6000/gates/round_07_gates_24.json), [`oci_layer_manifest.json`](records/v53_live_pro6000/oci_layer_manifest.json) |
| **Layer 2: `kernel` (C++/CUDA)** | `1` visit (R4–R5) | R4 inspected `csrc/cache/kv_cache.cpp` (`validate_cpp_balanced_delimiters` caught unclosed `{` pre-`xmake`); **R5** applied compact `mode="line_range"` edit to `csrc/cache/kv_cache.hpp`, compiled cleanly via incremental `xmake`, passed **`6/6` bit-exact oracle (`23/24` gates)**, and rolled back atomically on `G-PERF-05` | [`diffs/round_05.diff`](records/v53_live_pro6000/diffs/round_05.diff), [`gates/round_05_gates_24.json`](records/v53_live_pro6000/gates/round_05_gates_24.json) |
| **Layer 3: `build_runtime`** | `1` visit (R8) | Post-promotion **R8** edited `xmake.lua` (`add_defines("BUILD_NVIDIA_W4_MARLIN")`), compiled cleanly via incremental `xmake`, passed **`6/6` bit-exact oracle (`23/24` gates)**, and rolled back atomically on `G-PERF-05` | [`diffs/round_08.diff`](records/v53_live_pro6000/diffs/round_08.diff), [`gates/round_08_gates_24.json`](records/v53_live_pro6000/gates/round_08_gates_24.json) |

- **Cryptographic Provenance (`v5.3`)**: [`records/v53_live_pro6000/events.jsonl`](records/v53_live_pro6000/events.jsonl) (`76` events, `head=89936960...`, `458,419` local 27B tokens, `886.89 s`, `0` JSON truncations), frozen `PlanContract` (`f3a9ada6...`), zero-Torch [`host_ldd.txt`](records/v53_live_pro6000/host_ldd.txt), distilled `L3` card ([`emp_v53_live_pro6000.md`](records/v53_live_pro6000/distilled_wiki/emp_v53_live_pro6000.md), `0` dead links), deterministic `5.3.0` OCI manifest (`sha256:068a53d0...`, `patch_sha256=64ddb7b6...`), and flagship zero-CDN [`dashboard.html`](records/v53_live_pro6000/dashboard.html).
- **Archived Historical Live Runs (All Independently Verified)**:
  - **`v5.0` Compounding PRO 6000 RLCR ([`records/v5_live_pro6000/`](records/v5_live_pro6000/compare_series.md))**: `42`-event SHA-256 ledger (`head=4a5a2403...`, `231,536` local 27B tokens, `408.55 s`); 2 compounding promotions (`512→128` R1 `G=1.0857` → `128→64` R3 `G=1.1063`, `18,532 MiB`, `24/24` PASS, `6/6` bit-exact) + atomic R4 rollback (`64→32`), converging to byte-identical cumulative patch `64ddb7b6...`.
  - **`v5.2` Multi-Layer PRO 6000 RLCR ([`records/v52_live_pro6000/`](records/v52_live_pro6000/compare_series.md))**: `27`-event SHA-256 ledger (`head=5c770aff...`, `174,555` local 27B tokens, `600.25 s`); R1 promoted `512→128` (`G=1.0791`, `HV=0.040416`, `24/24` PASS), motivating `v5.3`'s `line_range`/`unified_diff` kernel editor & truncation recovery (`0` truncations in `v5.3`!).

---

## Dual-Vendor Clean-Room 8-Pair A/B & 4-Platform Edge Scoreboard

| Platform (Exclusive GPU · 8-Pair Interleaved A/B, 16 Procs × 4 Reps) | Composite `G` | Memory `M` | Peak VRAM (`Qwen3-8B` BF16) | Cold Load (`s`) | Batch-4 (`tok/s`) | Sign-Test `p` (`two-sided`) | Greedy Oracle | Raw Proof |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MetaX C550 (64 GiB · MACA 3.10.2.6)** | **`1.0999` (`+9.99%`)** | **`1.3245` (`+32.45%`)** | **`34,704 → 18,576 MiB` (`-46.47%` / `-16,128 MiB`)** | **`7.569 → 7.405 s` (`+2.21%`)** | `246.86 → 247.25` (`+0.15%`) | **`8/8` (`p = 0.0078 < 0.01`)** | **`8/8 × 9/9` exact** | [`records/ab_metax_c550.json`](records/ab_metax_c550.json) |
| **NVIDIA RTX PRO 6000 Blackwell (96 GiB · CUDA 13.0)** | **`1.0976` (`+9.76%`)** | **`1.3212` (`+32.12%`)** | **`34,982 → 18,854 MiB` (`-46.10%` / `-16,128 MiB`)** | `2.445 → 2.440 s` (`+0.20%`) | `313.46 → 313.49` (`+0.01%`) | **`8/8` (`p = 0.0078 < 0.01`)** | **`8/8 × 9/9` exact** | [`records/ab_nvidia_pro6000.json`](records/ab_nvidia_pro6000.json) |

| Cross-Platform Edge & Finals Readiness Target | Verified Result | Artifact |
| :--- | :--- | :--- |
| **Edge VRAM Conformance (`24GB / 16GB / 12GB`, 5% Margin)** | Evolved BF16 (`18,532` NV / `18,208` C550 MiB) unlocks **`24GB` PASS** (`+4,815` / `+5,139 MiB` headroom); Marlin `W4A16` (`13,281 MiB`) unlocks **`16GB` PASS** (`+2,284 MiB` headroom) | [`records/v52_live_pro6000/conformance/conformance_report.md`](records/v52_live_pro6000/conformance/conformance_report.md) |
| **NVIDIA PRO 6000 & MetaX C550 Live Edge** | PRO 6000 paged BF16 `-46.53%` VRAM (`384/384` exact) + static FP16 Jetson profile (`16,516 MiB`); C550 low-VRAM `-46.97%` VRAM, `+0.76%` Batch-4 (`384/384` exact) | [`edge/edge_verification_summary.json`](edge/edge_verification_summary.json) |
| **ARM64 `aarch64` & x86_64 Pure-CPU Edge** | Native `libinfinirt.so` (`157 KiB` / `130 KiB`) + `libinfiniops.so` (`2.1 MiB` / `2.0 MiB`), `ldd` zero GPU/NPU/Torch | [`edge/edge_verification_summary.json`](edge/edge_verification_summary.json) |
| **Finals `qwen3_5` 27B + Zero-Torch Marlin `W4A16`** | **`QuantTrio/Qwen3.5-27B-AWQ`** unlocked (`52.58` BS=1 / `174.88` Batch-4 / `39,889 MiB` / `141,485 nvidia` ops / `0` torch); `Qwen3-8B-AWQ` + evolved `num_blocks=64` (`166.02` BS=1 `2.11×` / `649.50` Batch-4 `2.07×` / `13,281 MiB` `-62.03%`) | [`records/w4_qwen35_readiness.json`](records/w4_qwen35_readiness.json) |

---

## Architecture: Closed-Loop `Humanize × KDA × RSIBench-Infra` (`v5.3`)

```mermaid
flowchart TB
    subgraph S1["Stage 1: Research & Contract Freeze (KDA + Humanize)"]
        P0["Chip-Agnostic Profiler<br/>skills/profiler_report/"] --> W["InfiniWiki (L1/L2/L3 Cards)<br/>skills/infini_wiki/"]
        W --> C["Frozen PlanContract<br/>docs/plan.json + SHA-256"]
    end

    subgraph S2["Stage 2: Multi-Layer RLCR Loop (100% Local InfiniLM on 127.0.0.1)"]
        C --> PF["Plan-Comprehension Pre-Flight Gate<br/>infinievo/humanize/preflight.py"]
        PF --> B["Builder (Fresh Session · Truncation Recovery)<br/>grep/read_files + line_range | unified_diff | search_replace"]
        B --> LEX["Lexer & AST Gate<br/>C++ Balanced Delimiters + Python AST"]
        LEX --> XM["Incremental xmake Compile<br/>+ Zero-Torch ldd Verification"]
        XM --> G24["24 Deterministic Mechanical Gates<br/>G-STATE(5) · G-BUILD(4) · G-QUAL(5)<br/>G-PERF(5) · G-AUDIT(5)"]
        G24 --> R["Independent Reviewer (Fresh Session)<br/>Zero Builder CoT · Mechanical Override<br/>COMPLETE | REVISE | REJECT | BLOCK"]
        R -->|"REVISE / REJECT / Gate Override"| RB["Atomic Git + .so Snapshot Rollback"]
        RB --> PA["3D Pareto Hypervolume Archive (UCB1)<br/>infinievo/rsibench/pareto_archive.py"]
        R -->|"COMPLETE + 24/24 PASS"| CM["Git Commit + Cumulative Patch"]
        CM --> PA
        PA -->|"Next Pareto Parent & Layer (engine / kernel / build)"| PF
    end

    subgraph S3["Stage 3: Distillation, Edge Conformance, OCI & Audit"]
        CM --> L3["InfiniWiki L3 Distiller<br/>SHA-256 Gated · 0 Dead Links"]
        CM --> CONF["Edge Autotuner & 24/16/12GB Conformance<br/>skills/edge_autotuner/"]
        CONF --> OCI["Deterministic OCI Image Layer<br/>docker/build_oci_layer.sh"]
        L3 --> DASH["Offline Zero-CDN HTML Dashboard<br/>scripts/render_dashboard.py"]
        OCI --> LED["Tamper-Evident SHA-256 EventLedger<br/>infinievo verify-chain"]
        LED --> DASH
    end
```

---

## Judge 1-Command Verification & Reproduction

### 1. One-Command Offline Verification (Zero GPU Required, `<30 s`)

```bash
python3 -B scripts/verify_repo.py
pytest -q -W error
```

Or inspect individual subsystems directly:

```bash
# 1. Full 156 zero-warning unit & integration tests (all 24 gates, RLCR loop, acyclic imports, verify-ab, line_range/unified_diff C++ editor, truncation recovery, 3D Pareto HV, L3 distillation, 24/16/12GB conformance, zero-CDN dashboard, all 4 live ledgers)
PYTHONPATH=. python3 -B -W error::ResourceWarning -m unittest discover -s tests -v

# 2. Validate KDA skills (InfiniWiki schema & 0 dead links) and distill L3 card from live v5.3 run
bash scripts/install_skills.sh
PYTHONPATH=. python3 -B -m infinievo wiki distill --run-dir records/v53_live_pro6000 --out-dir /tmp/distilled_wiki

# 3. Run Edge VRAM Budget Conformance Suite (24GB / 16GB / 12GB) & render self-contained offline HTML dashboard
PYTHONPATH=. python3 -B -m infinievo autotune conformance --repo-root . --out-dir /tmp/edge_conformance
python3 -B scripts/render_dashboard.py --run-dir records/v53_live_pro6000 --out /tmp/infinievo_v53_dashboard.html

# 4. Verify ALL FOUR cryptographic SHA-256 hash chains (76-event v5.3 + 27-event v5.2 + 42-event v5.0 PRO 6000 + 597-event C550)
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v53_live_pro6000
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v52_live_pro6000
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v5_live_pro6000
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records
```

### 2. One-Command Live Local-27B Multi-Layer Reproduction (`PRO 6000` / Single-GPU CUDA)

```bash
HOST_INFINILM_DIR=/path/to/host_infinilm \
HOST_MODEL_PATH=/path/to/QuantTrio-Qwen3.5-27B-AWQ \
TARGET_REPO=/path/to/clean_infinilm_3d46cab0 \
TARGET_DEPS_PREFIX=/path/to/infini_deps \
TARGET_MODEL_PATH=/path/to/Qwen3-8B \
OUTPUT_DIR=/tmp/v53_live_repro \
bash scripts/run_v53_multilayer_pro6000.sh
```

### 3. Three-Minute Championship Judge Audit Checklist

| # | Claim to Audit | Exact Offline Verification Command | Source / Evidence |
| :-: | :--- | :--- | :--- |
| 1 | **100% File Integrity, 0 Duplicates, 0 Leaks, Verbatim Honor Code** | `python3 -B scripts/verify_repo.py` | [`SHA256SUMS.txt`](SHA256SUMS.txt), [`HONOR_CODE.md`](HONOR_CODE.md) |
| 2 | **Zero-Warning Test Suite (`156/156` PASS) & Acyclic DAG Imports** | `pytest -q -W error` | [`tests/`](tests/) (`test_01..test_156`) |
| 3 | **All 4 Unbroken SHA-256 Ledgers (100% Local Loopback)** | `PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v53_live_pro6000` | [`infinievo/humanize/ledger.py`](infinievo/humanize/ledger.py) |
| 4 | **Offline Zero-CDN HTML Dashboard (3-Layer Diffs + SHA-256 Badge)** | Open [`records/v53_live_pro6000/dashboard.html`](records/v53_live_pro6000/dashboard.html) | [`scripts/render_dashboard.py`](scripts/render_dashboard.py) |
| 5 | **24GB / 16GB / 12GB Conformance & SHA-256-Gated L3 Distillation** | `PYTHONPATH=. python3 -B -m infinievo autotune conformance --repo-root .` | [`skills/edge_autotuner/conformance.py`](skills/edge_autotuner/conformance.py) |
| 6 | **Deterministic `v5.3` OCI Edge Layer & Clean-Room `verify-ab` CLI** | `bash docker/build_oci_layer.sh --backend cuda --out-dir /tmp/oci` | [`docker/build_oci_layer.sh`](docker/build_oci_layer.sh), [`infinievo/cli.py`](infinievo/cli.py) |

---

## Repository Map

| Directory / File | Contents |
| :--- | :--- |
| [`infinievo/`](infinievo/) | v5.3 pure-Python acyclic core (`edit.py` multi-mode `line_range`/`unified_diff`/`search_replace` + C++ lexer delimiter guard; `rsibench/`: 3-layer action space, 3D Pareto UCB1 archive, clean-room interleaved `verify-ab` evaluator; `humanize/`: frozen contract, preflight, 24 gates, multi-layer RLCR loop w/ truncation recovery, SHA-256 ledger; loopback `backend.py`, `cli.py`, `_guard/sitecustomize.py`, `evo_cpp_prof.cpp`) |
| [`skills/`](skills/) | KDA modular skills: [`infini_wiki/`](skills/infini_wiki/SKILL.md) (8 `L1`/`L2` cards + multi-layer `L3` empirical distillation, 0 dead links), [`profiler_report/`](skills/profiler_report/SKILL.md) (4 chip adapters + `Profiler ↔ Wiki` + layer-aware `compare-series`), [`edge_autotuner/`](skills/edge_autotuner/SKILL.md) (`24GB/16GB/12GB` conformance + profile synthesizer) |
| [`docker/`](docker/) | RSIBench-Infra OCI edge packaging (`Dockerfile.edge`, `build_oci_layer.sh` w/ `--patch` & `5.3.0` metadata) |
| [`edge/`](edge/) | [`edge/README.md`](edge/README.md), hardware detector, cross-backend builder, deploy/verify harness, 5 profiles, `ops_nvidia_w4.json`, 4-platform verification summary |
| [`scripts/`](scripts/) | `verify_repo.py`, `render_dashboard.py` (flagship offline zero-CDN HTML dashboard), `run_v53_multilayer_pro6000.sh` (live 27B 3-layer campaign), `install.sh`, `install_skills.sh`, `run_rlcr_v5.sh`, `reproduce_cleanroom_ab_and_edge.sh` |
| [`artifacts/`](artifacts/) | [`final_cumulative.patch`](artifacts/final_cumulative.patch), 3 step patches, commit/tree SHAs, clean-room apply logs, `deps_provenance/` (incl. host `qwen35_awq_modules_to_not_convert.patch`) |
| [`records/`](records/) | Live `v5.3` PRO 6000 3-layer run ([`v53_live_pro6000/`](records/v53_live_pro6000/README.md) + [`dashboard.html`](records/v53_live_pro6000/dashboard.html)), Live `v5.2` run ([`v52_live_pro6000/`](records/v52_live_pro6000/compare_series.md)), Live `v5.0` compounding run ([`v5_live_pro6000/`](records/v5_live_pro6000/compare_series.md)), 597-event `trajectory.jsonl` + `.sha256`, `all_22_chains_summary.json`, dual-vendor `ab_metax_c550.json` & `ab_nvidia_pro6000.json`, `w4_qwen35_readiness.json` |
| [`tests/`](tests/) | [`test_v5_humanize_kda_rsibench.py`](tests/test_v5_humanize_kda_rsibench.py) + [`test_v51_pareto_l3_conformance_dashboard.py`](tests/test_v51_pareto_l3_conformance_dashboard.py) + [`test_v53_kernel_edits_and_truncation.py`](tests/test_v53_kernel_edits_and_truncation.py) (`156` zero-warning tests under `-W error`) |
| [`docs/REPORT.md`](docs/REPORT.md) | Full technical, architectural, live 27B 3-layer RLCR, and cross-platform verification report |
| Root Compliance | [`HONOR_CODE.md`](HONOR_CODE.md) (signed verbatim), [`REFERENCE.md`](REFERENCE.md) (complete 6-field attribution), [`PR_DESCRIPTION.md`](PR_DESCRIPTION.md), [`SHA256SUMS.txt`](SHA256SUMS.txt), [`LICENSE`](LICENSE) |
