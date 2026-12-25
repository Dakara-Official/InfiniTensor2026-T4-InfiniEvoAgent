# InfiniEvoAgent v5.3 — Autonomous Edge Inference Engine Evolution (`Humanize × KDA × RSIBench-Infra`)

> **2026 Autumn InfiniTensor Competition · Track 4 (Agent Track) · Problem #2: Edge Inference Engine Self-Evolving Agent**
>
> - **Team (`小组名称`)**: `河豚姥爷`
> - **Members (`参赛队员`)**: `费肖禹、李昆洋、张宏宇`
> - **GitHub**: [`Dakara-Official`](https://github.com/Dakara-Official) · [`InfiniTensor2026-T4-InfiniEvoAgent`](https://github.com/Dakara-Official/InfiniTensor2026-T4-InfiniEvoAgent)
> - **Rule-1 Genuine Autonomy**: 100% of Builder and Reviewer LLM calls route **exclusively** to local self-hosted `InfiniLM` (`127.0.0.1`), enforced by loopback-only HTTP validation, proxy/redirect stripping, a Python socket guard (`infinievo/_guard/sitecustomize.py`), and three cryptographic SHA-256 hash-chained ledgers (`27`-event live `v5.2` multi-layer PRO 6000 RLCR + `42`-event live `v5.0` compounding PRO 6000 RLCR + `597`-event MetaX C550 campaign).

---

## Live 27B Local-`InfiniLM` RLCR Proof on NVIDIA RTX PRO 6000 Blackwell

`InfiniEvoAgent v5.0` ran live end-to-end on a single **NVIDIA RTX PRO 6000 Blackwell (`sm_120`, 96 GiB, CUDA 13.0)** driven **100% locally** by our own zero-Torch **27B `QuantTrio/Qwen3.5-27B-AWQ`** (`Qwen3_5ForConditionalGeneration` hybrid GatedDeltaNet + Marlin `W4A16`, `ldd_zero_torch=true`, `141,485 nvidia` ops, `52.58 tok/s` BS=1 / `174.88 tok/s` Batch-4) served via `InfiniLM` on `http://127.0.0.1:8120` ([`records/v5_live_pro6000/run_summary.json`](records/v5_live_pro6000/run_summary.json)):

| RLCR Version / Round | Autonomous Action (3-File Sync) | Mechanical Gates | Isolated 27B Reviewer | Peak VRAM (`Qwen3-8B` BF16) | Load (`s`) | Decode (`tok/s`) | Batch-4 (`tok/s`) | Composite `G` |
| :--- | :--- | :-: | :-: | ---: | ---: | ---: | ---: | ---: |
| `v0_baseline` (R0) | Upstream `InfiniLM@3d46cab0` | — | — | `34,660.0 MiB` | `2.308` | `77.38` | `306.00` | `1.0000` |
| **`v1_round01` (`06aa9a5d`)** | `num_blocks: 512 → 128` (`engine_config.py`, `llm.py`, `scheduler.py`) | **`24/24 PASS`** | **`COMPLETE`** | **`20,836.0 MiB` (`-39.88%`)** | `2.298` | `78.38` | `309.05` | **`1.0857`** |
| `round_02` (Blocked) | C++ quantization probe (`quant_config`, `w4_*`) | PreFlight `0/7` | *(Skipped)* | *(0 mutations)* | — | — | — | — |
| **`v2_round03` (`dc66d2e9`)** | `builder_ambiguous_edit_redirect` → `replace_all=True`: `128 → 64` | **`24/24 PASS`** | **`COMPLETE`** | **`18,532.0 MiB` (`-46.53%`)** | **`2.296`** | **`78.70`** | **`309.20`** | **`1.1063`** |
| `round_04` (Rolled Back) | `num_blocks: 64 → 32` (`17,380 MiB`, diminishing return) | `23/24` (`G-PERF-05`) | **`REVISE`** | *(Atomic Rollback)* | — | — | — | `1.0087` |

- **Cryptographic Proof (`v5.0` Compounding Run)**: `42`-event unbroken SHA-256 `EventLedger` ([`records/v5_live_pro6000/events.jsonl`](records/v5_live_pro6000/events.jsonl), `231,536` local 27B tokens, `408.55 s` local compute, `head=4a5a2403...`), frozen `PlanContract` (`9c3ab999...`), `6/6` bit-exact BS=1 + Batch-4 parity, Stage-3 `edge_autotuned` unlocking **`cuda_24gb fits_budget=true`** (`18,532 ≤ 24,576 MiB`), and reproducible RSIBench-Infra OCI layer ([`records/v5_live_pro6000/oci_layer_manifest.json`](records/v5_live_pro6000/oci_layer_manifest.json)).
- **Live `v5.2` Multi-Layer + Pareto Archive + L3 Distillation Proof ([`records/v52_live_pro6000/`](records/v52_live_pro6000/compare_series.md))**: Re-executed `scripts/run_v51_multilayer_pro6000.sh` end-to-end on fresh zero-Torch `InfiniLM@3d46cab0` (`host_ldd.txt` `0 libtorch`) driven 100% locally by `QuantTrio/Qwen3.5-27B-AWQ` (`127.0.0.1:8120`, `27`-event SHA-256 ledger `head=5c770aff...`, `174,555` local tokens, `600.25 s`). Round 1 autonomously promoted `num_blocks: 512 → 128` across 3 files (`a94565e6`, `24/24` gates PASS, Isolated 27B Reviewer `COMPLETE`, VRAM **`34,660 → 20,836 MiB [-39.88%]`**, Decode **`77.70 → 78.46 tok/s`**, Batch-4 **`304.56 → 309.36 tok/s [+1.58%]`**, `G = 1.0791`, `6/6` bit-exact), populated live [`pareto_archive.json`](records/v52_live_pro6000/pareto_archive.json) (exact 3D `HV = 0.040416`, UCB1 steered Rounds 2–6 to `kernel`; Rounds 2–6 multi-line C++ replies hit output truncation and were safely caught with `0` mutations), and generated live distilled `InfiniWiki L3` card ([`emp_v52_live_pro6000.md`](records/v52_live_pro6000/distilled_wiki/emp_v52_live_pro6000.md), `0` dead links), live `24GB/16GB/12GB` conformance ([`conformance_report.md`](records/v52_live_pro6000/conformance/conformance_report.md)), deterministic OCI manifest (`sha256:ec74785b...`, `40,960 B`), and offline HTML dashboard ([`dashboard.html`](records/v52_live_pro6000/dashboard.html), `14,173 B`).

---

## Dual-Vendor Clean-Room 8-Pair A/B & 4-Platform Edge Scoreboard

| Platform (Exclusive GPU · 8-Pair Interleaved A/B, 16 Procs × 4 Reps) | Composite `G` | Memory `M` | Peak VRAM (`Qwen3-8B` BF16) | Cold Load (`s`) | Batch-4 (`tok/s`) | Sign-Test `p` (`two-sided`) | Greedy Oracle | Raw Proof |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MetaX C550 (64 GiB · MACA 3.10.2.6)** | **`1.0999` (`+9.99%`)** | **`1.3245` (`+32.45%`)** | **`34,704 → 18,576 MiB` (`-46.47%` / `-16,128 MiB`)** | **`7.569 → 7.405 s` (`+2.21%`)** | `246.86 → 247.25` (`+0.15%`) | **`8/8` (`p = 0.0078 < 0.01`)** | **`8/8 × 9/9` exact** | [`records/ab_metax_c550.json`](records/ab_metax_c550.json) |
| **NVIDIA RTX PRO 6000 Blackwell (96 GiB · CUDA 13.0)** | **`1.0976` (`+9.76%`)** | **`1.3212` (`+32.12%`)** | **`34,982 → 18,854 MiB` (`-46.10%` / `-16,128 MiB`)** | `2.445 → 2.440 s` (`+0.20%`) | `313.46 → 313.49` (`+0.01%`) | **`8/8` (`p = 0.0078 < 0.01`)** | **`8/8 × 9/9` exact** | [`records/ab_nvidia_pro6000.json`](records/ab_nvidia_pro6000.json) |

| Cross-Platform Edge & Finals Readiness Target | Verified Result | Artifact |
| :--- | :--- | :--- |
| **NVIDIA PRO 6000 & MetaX C550 Live Edge** | PRO 6000 paged BF16 `-46.53%` VRAM (`384/384` exact) + static FP16 Jetson profile (`16,516 MiB`); C550 low-VRAM `-46.97%` VRAM, `+0.76%` Batch-4 (`384/384` exact) | [`edge/edge_verification_summary.json`](edge/edge_verification_summary.json) |
| **ARM64 `aarch64` & x86_64 Pure-CPU Edge** | Native `libinfinirt.so` (`157 KiB` / `130 KiB`) + `libinfiniops.so` (`2.1 MiB` / `2.0 MiB`), `ldd` zero GPU/NPU/Torch | [`edge/edge_verification_summary.json`](edge/edge_verification_summary.json) |
| **Finals `qwen3_5` 27B + Zero-Torch Marlin `W4A16`** | **`QuantTrio/Qwen3.5-27B-AWQ`** unlocked (`52.58` BS=1 / `174.88` Batch-4 / `39,889 MiB` / `141,485 nvidia` ops / `0` torch); `Qwen3-8B-AWQ` + evolved `num_blocks=64` (`166.02` BS=1 `2.11×` / `649.50` Batch-4 `2.07×` / `13,281 MiB` `-62.03%`) | [`records/w4_qwen35_readiness.json`](records/w4_qwen35_readiness.json) |

---

## Architecture: `Humanize × KDA × RSIBench-Infra`

```mermaid
flowchart TB
    subgraph S1["Stage 1: Research & Contract Freeze (KDA + Humanize)"]
        P0["Chip-Agnostic Profiler<br/>skills/profiler_report/"] --> W["InfiniWiki (L1/L2 Cards)<br/>skills/infini_wiki/"]
        W --> C["Frozen PlanContract<br/>docs/plan.json + SHA-256"]
    end

    subgraph S2["Stage 2: Dual-Role RLCR Loop (100% Local InfiniLM on 127.0.0.1)"]
        C --> PF["Plan-Comprehension Pre-Flight Gate<br/>infinievo/humanize/preflight.py"]
        PF --> B["Builder (Fresh Session)<br/>Scoped grep/read_files + RSIBench 3-Layer Action Space"]
        B --> G24["24 Deterministic Mechanical Gates<br/>G-STATE(5) · G-BUILD(4) · G-QUAL(5)<br/>G-PERF(5) · G-AUDIT(5)"]
        G24 --> R["Independent Reviewer (Fresh Session)<br/>Zero Builder CoT · Diff + 24 Gates + Oracle<br/>COMPLETE | REVISE | REJECT | BLOCK"]
        R -->|"REVISE / REJECT / Gate Override"| RB["Atomic Git + .so Snapshot Rollback"]
        RB --> PF
    end

    subgraph S3["Stage 3: Autotune, OCI Edge Export & Audit"]
        R -->|"COMPLETE + 24/24 PASS"| CM["Git Commit + Cumulative Patch"]
        CM --> AT["Edge Autotuner & compare-series<br/>skills/edge_autotuner/"]
        AT --> OCI["OCI Image Layer + Edge Harness<br/>docker/ + edge/"]
        OCI --> LED["SHA-256 Chained EventLedger<br/>infinievo verify-chain"]
    end
```

---

## One-Command Offline Verification (Zero GPU Required)

```bash
python3 -B scripts/verify_repo.py
```

Or run individual checks directly:

```bash
# 1. Run all 140 unit & integration tests (all 24 gates, RLCR loop, multi-mode line_range/unified_diff C++ kernel editor, truncation recovery, 3D Pareto UCB1 archive, L3 Wiki distillation, 24GB/16GB/12GB conformance, offline HTML dashboard, socket guard, path traversal, live v5.0 & v5.2 PRO 6000 ledgers)
PYTHONPATH=. python3 -B -W error::ResourceWarning -m unittest discover -s tests -v

# 2. Validate KDA skills (InfiniWiki schema & 0 dead links) and distill L3 empirical card
bash scripts/install_skills.sh
PYTHONPATH=. python3 -B -m infinievo wiki distill --run-dir records/v52_live_pro6000 --out-dir /tmp/distilled_wiki

# 3. Run Edge VRAM Budget Conformance Suite (24GB / 16GB / 12GB) & render self-contained offline HTML dashboard
PYTHONPATH=. python3 -B -m infinievo autotune conformance --repo-root . --out-dir /tmp/edge_conformance
python3 -B scripts/render_dashboard.py --out /tmp/infinievo_dashboard.html

# 4. Verify ALL THREE cryptographic SHA-256 hash chains (27-event live v5.2 + 42-event live v5.0 PRO 6000 + 597-event MetaX C550)
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v52_live_pro6000
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v5_live_pro6000
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records
```

---

## Repository Map

| Directory / File | Contents |
| :--- | :--- |
| [`infinievo/`](infinievo/) | v5.3 pure-Python core (`humanize/`: contract, preflight, 24 gates, multi-layer RLCR loop w/ truncation recovery, SHA-256 ledger; `rsibench/`: 3-layer action space, 3D Pareto UCB1 archive, clean-room evaluator; loopback `backend.py`, multi-mode `line_range`/`unified_diff` + C++ delimiter-guarded `edit.py`, `cli.py`, `_guard/sitecustomize.py`, `evo_cpp_prof.cpp`) |
| [`skills/`](skills/) | KDA modular skills: [`infini_wiki/`](skills/infini_wiki/SKILL.md) (8 `L1`/`L2` cards + `L3` empirical distillation, 0 dead links), [`profiler_report/`](skills/profiler_report/SKILL.md) (4 chip adapters + `Profiler ↔ Wiki` + `compare-series`), [`edge_autotuner/`](skills/edge_autotuner/SKILL.md) (`24GB/16GB/12GB` conformance + profile synthesizer) |
| [`docker/`](docker/) | RSIBench-Infra OCI edge packaging (`Dockerfile.edge`, `build_oci_layer.sh`) |
| [`edge/`](edge/) | [`edge/README.md`](edge/README.md), hardware detector, cross-backend builder, deploy/verify harness, 5 profiles, `ops_nvidia_w4.json`, 4-platform verification summary |
| [`scripts/`](scripts/) | `verify_repo.py`, `render_dashboard.py` (offline HTML dashboard), `run_v51_multilayer_pro6000.sh` (live 27B multi-layer campaign), `install.sh`, `install_skills.sh`, `run_rlcr_v5.sh`, `reproduce_cleanroom_ab_and_edge.sh` |
| [`artifacts/`](artifacts/) | [`final_cumulative.patch`](artifacts/final_cumulative.patch), 3 step patches, commit/tree SHAs, clean-room apply logs, `deps_provenance/` (incl. host `qwen35_awq_modules_to_not_convert.patch`) |
| [`records/`](records/) | Live `v5.2` PRO 6000 multi-layer + Pareto + L3 + dashboard run ([`v52_live_pro6000/`](records/v52_live_pro6000/compare_series.md)), Live `v5.0` PRO 6000 compounding RLCR run ([`v5_live_pro6000/`](records/v5_live_pro6000/compare_series.md)), 597-event `trajectory.jsonl` + `.sha256`, `all_22_chains_summary.json`, dual-vendor `ab_metax_c550.json` & `ab_nvidia_pro6000.json`, `w4_qwen35_readiness.json` |
| [`tests/`](tests/) | [`test_v5_humanize_kda_rsibench.py`](tests/test_v5_humanize_kda_rsibench.py) + [`test_v51_pareto_l3_conformance_dashboard.py`](tests/test_v51_pareto_l3_conformance_dashboard.py) + [`test_v53_kernel_edits_and_truncation.py`](tests/test_v53_kernel_edits_and_truncation.py) (`140` tests under `-W error::ResourceWarning`) |
| [`docs/REPORT.md`](docs/REPORT.md) | Full technical, architectural, live 27B RLCR, and cross-platform verification report |
| Root Compliance | [`HONOR_CODE.md`](HONOR_CODE.md) (signed verbatim), [`REFERENCE.md`](REFERENCE.md) (complete 6-field attribution), [`PR_DESCRIPTION.md`](PR_DESCRIPTION.md), [`SHA256SUMS.txt`](SHA256SUMS.txt), [`LICENSE`](LICENSE) |
