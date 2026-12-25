<div align="center">

# InfiniEvoAgent

**100% Local, Self-Evolving Multi-Layer Agent for Edge Inference Engines**

<p>
  <a href="README.md"><img src="https://img.shields.io/badge/Language-English-0071E3?style=for-the-badge" alt="English" /></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/语言-简体中文-6E56CF?style=for-the-badge" alt="简体中文" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-4338CA?style=for-the-badge" alt="MIT License" /></a>
  <a href="records/v54_live_pro6000/dashboard.html"><img src="https://img.shields.io/badge/Offline_Dashboard-141.5KB-0D9488?style=for-the-badge" alt="Offline Dashboard" /></a>
</p>

**2026 Autumn InfiniTensor Competition · Track 4 (Agent Track) · Problem #2**

Team: **河豚姥爷（费肖禹、李昆洋、张宏宇）** · Pure Python `>=3.10` Stdlib · Zero External Cloud APIs

</div>

---

## Why InfiniEvoAgent?

Optimizing heterogeneous edge inference engines (`InfiniLM` / `InfiniOps`) autonomously faces three recurring engineering failures:

1. **Cross-Layer Edge Coupling & Fragile Edits**: Memory footprint and decode throughput span Python serving configs, C++/CUDA `csrc/` kernels, and `xmake.lua` build flags—hand-tuning rarely transfers across chips, while naive LLM code rewrites truncate C++ files or break greedy token parity.
2. **Self-Grading Loops & Unbounded Agency**: Single-session coding agents routinely trust their own narratives, bypass failing checks, touch test harnesses, or silently call external cloud APIs.
3. **Noisy Benchmarks & Unauditable Claims**: GPU contention, stale `.so` build artifacts, and mutable logs make it impossible to verify whether reported speedups or VRAM savings are genuine and reproducible.

**`InfiniEvoAgent` solves all three by uniting Humanize Judgement Engineering, KDA Modular Skills, and RSIBench-Infra Full-Stack Optimization inside a 100% local loopback (`127.0.0.1`) Markov loop governed by 24 deterministic mechanical gates and tamper-evident SHA-256 hash-chained ledgers.**

---

## How It Works

- **Humanize Judgement Engineering (`infinievo/humanize/`)**: Freezes a SHA-256 `PlanContract`, enforces a Plan-Comprehension Pre-Flight Gate, separates a fresh **Builder** session from an isolated **Independent Reviewer** (zero Builder CoT leakage), and overrides LLM optimism with **24 deterministic mechanical gates** plus atomic git + `.so` snapshot rollback.
- **KDA Modular Skills (`skills/`)**: Combines schema-validated **`InfiniWiki`** (`8` `L1`/`L2` hardware/architecture cards + SHA-256-gated `L3` empirical distillation), chip-agnostic **`profiler_report`** (`NVIDIA` / `MetaX` / `Ascend` / `CPU` adapters + `compare-series`), and **`edge_autotuner`** (`24GB` / `16GB` / `12GB` conformance + `.env` synthesis).
- **RSIBench-Infra Full-Stack Protocol (`infinievo/rsibench/`, `infinievo/edit.py`, `docker/`)**: Covers all three layers (`engine`, `kernel`, `build_runtime`) via a multi-mode AST/C++-delimiter-guarded editor (`line_range`, `unified_diff`, `search_replace`), a **3D Pareto `(Speedup, VRAM, Accuracy)` UCB1 Archive**, clean-room interleaved A/B evaluation (`wait_for_gpu_quiet` → idle preflight), and deterministic OCI edge packaging.

```mermaid
flowchart LR
    subgraph S1["Stage 1 · Research & Frozen Contract"]
        P["Chip-Agnostic Profiler<br/>observed_engine_config"] --> W["InfiniWiki<br/>L1 / L2 / L3 Cards"]
        W --> C["Frozen PlanContract<br/>plan.json + SHA-256"]
    end

    subgraph S2["Stage 2 · 100% Local 127.0.0.1 Multi-Layer RLCR Loop"]
        C --> PF["Pre-Flight Gate"] --> B["Builder (Fresh Session)<br/>line_range | diff | s/r"]
        B --> LEX["C++ Lexer / AST<br/>+ Incremental xmake"] --> G24["24 Mechanical Gates<br/>Greedy Parity + A/B"]
        G24 --> R["Independent Reviewer<br/>Zero CoT · Gate Override"]
        R -->|"Reject / Gate Fail"| RB["Atomic Git + .so Rollback"] --> PA["3D Pareto UCB1 Archive"]
        R -->|"COMPLETE + 24/24"| CM["Git Commit + Patch"] --> PA
        PA -->|"Next Parent & Layer"| PF
    end

    subgraph S3["Stage 3 · Distill, Edge & Audit"]
        CM --> L3["InfiniWiki L3 Distiller"]
        CM --> CONF["24 / 16 / 12 GB Conformance<br/>+ OCI Edge Layer"]
        L3 --> DASH["Zero-CDN HTML Dashboard<br/>+ SHA-256 EventLedger"]
        CONF --> DASH
    end
```

---

## Flagship Results

### Live 100%-Local 27B Multi-Layer Compounding Campaign (`NVIDIA RTX PRO 6000 Blackwell`)

Driven end-to-end by local zero-Torch `QuantTrio/Qwen3.5-27B-AWQ` on `http://127.0.0.1:8120` ([`host_ldd.txt`](records/v54_live_pro6000/host_ldd.txt): `0 libtorch`) against pristine `InfiniLM@3d46cab0` (`Qwen3-8B` BF16) over 12 autonomous rounds (`113` SHA-256 chained events, `0` truncations, all 3 RSIBench layers live-edited & compiled: `engine: 4 / kernel: 3 / build_runtime: 2`):

| Generation | Round | Edit Mode | Peak VRAM (`Qwen3-8B` BF16) | Decode / Batch-4 (`tok/s`) | `L` / `T` / `M` | Composite `G` | 3D Pareto `HV` |
| :--- | :-: | :-: | ---: | ---: | :---: | ---: | ---: |
| `v0_baseline` | 0 | — | `34,660.0 MiB` | `77.79 / 306.41` | `1.0000 / 1.0000 / 1.0000` | **`1.0000`** | `0.010000` |
| `v1_round03` (`852f8bb7`) | 3 | `line_range` | `20,836.0 MiB` (`-39.88%`) | `78.55 / 309.66` | `1.0048 / 1.0104 / 1.2564` | **`1.0845`** | `0.039347` |
| **`v2_round11` (`80f6ed83`)** | **11** | **`search_replace`** | **`16,804.0 MiB` (`-51.52%`)** | **`78.59 / 309.61`** | **`1.0068 / 1.0104 / 1.3841`** | **`1.1208`** | **`0.053445`** |

- **True 2-Step Compounding**: Synchronized `num_blocks: 512 → 128 → 16` (`4,096`-token KV pool `>= 2,048` budget), passing **24/24 gates + Isolated 27B Reviewer `COMPLETE`** and **`6/6` bit-exact greedy parity** on both promotions (`+434.4%` Pareto HV, **`24GB` edge tier PASS with `+6,543.2 MiB` headroom**).
- **Safe Full-Stack Exploration**: C++ `kernel` edits (`kv_cache.cpp`, `base_linear.cpp`, `w4_marlin_adapter.cpp`) and `build_runtime` edits (`xmake.lua`) compiled via incremental `xmake` or rolled back atomically via `G-BUILD-01` / `G-PERF-05`. Open the self-contained zero-CDN showcase [`records/v54_live_pro6000/dashboard.html`](records/v54_live_pro6000/dashboard.html) (`141.5 KB`) in any browser to inspect every round's diff, Pareto curve, conformance table, and 24-gate matrix.

### Cross-Vendor Clean-Room A/B & 4-Platform Edge Verification

| Verification Track | Key Verified Metric | Raw Proof |
| :--- | :--- | :--- |
| **MetaX C550 (64 GiB · 8-Pair A/B)** | **`G = 1.0999`** (`M = 1.3245`), VRAM `34,704 → 18,576 MiB` (`-46.47%`), `8/8` wins (`p = 0.0078`), `8/8 × 9/9` bit-exact | [`records/ab_metax_c550.json`](records/ab_metax_c550.json) |
| **NVIDIA PRO 6000 (96 GiB · 8-Pair A/B)** | **`G = 1.0976`** (`M = 1.3212`), VRAM `34,982 → 18,854 MiB` (`-46.10%`), `8/8` wins (`p = 0.0078`), `8/8 × 9/9` bit-exact | [`records/ab_nvidia_pro6000.json`](records/ab_nvidia_pro6000.json) |
| **Edge VRAM Conformance (`24/16/12GB`)** | BF16 R11 (`16,804 MiB`) clears **`24GB` PASS** (`+6,543.2 MiB`); zero-Torch Marlin `W4A16` `Qwen3-8B-AWQ` (`13,281 MiB`, `166.02 tok/s` `2.11×`) clears **`16GB` PASS** (`+2,283.8 MiB`) | [`conformance_report.md`](records/v54_live_pro6000/conformance/conformance_report.md), [`w4_qwen35_readiness.json`](records/w4_qwen35_readiness.json) |
| **4-Platform Edge & Cryptographic Audit** | Zero-Torch `Qwen3.5-27B-AWQ` (`52.58` BS=1 / `174.88` B4 tok/s, `0` torch); ARM64 & x86_64 pure-CPU builds (`ldd` zero GPU/Torch); **`710` SHA-256 events** (`597` C550 + `113` PRO 6000); **`162/162` zero-warning tests** | [`edge_verification_summary.json`](edge/edge_verification_summary.json), [`records/README.md`](records/README.md) |

---

## Official Model & Edge `W4` Alignment

Per the `2026-12-16` and `2026-12-22` Track 4 official notices, **`Qwen3.8-27B`** is the designated final-stage model and **edge `W4` quantization** is supported for edge deployment targets. As of this mid-term submission, upstream `InfiniLM` does not yet implement the `Qwen3.8-27B` architecture and official `Qwen3.8-27B` weights have not yet been publicly released.

- **Honest Mid-Term Proof**: We validate the complete 100%-local 27B autonomous RLCR loop today on the closest available 27B hybrid-attention `W4A16` model (**`QuantTrio/Qwen3.5-27B-AWQ`**, zero-Torch Marlin on `http://127.0.0.1:8120`) and verify edge `W4` deployment with **`Qwen3-8B-AWQ`** (`13,281 MiB`, `166.02 tok/s`, clearing `16GB` edge by `+2,283.8 MiB`; [`records/w4_qwen35_readiness.json`](records/w4_qwen35_readiness.json)).
- **Zero-Code Drop-In Readiness**: `InfiniEvoAgent`, [`scripts/start_model.sh`](scripts/start_model.sh) (auto-detecting `nvidia`/`metax`/`cpu` and `--awq`/`--gptq`), [`scripts/run_agent.sh`](scripts/run_agent.sh), and [`skills/edge_autotuner/`](skills/edge_autotuner/SKILL.md) are completely model-agnostic—switching to `Qwen3.8-27B` once released requires only changing `--model-path` / `HOST_MODEL_PATH` alongside upstream `InfiniLM` model support.

---

## Quickstart (30 Seconds)

### 1. Offline Full Verification (Zero GPU Required, `<50 s`)

```bash
# Verifies SHA256SUMS.txt (132/132 exact, 0 dup), verbatim HONOR_CODE.md, Python AST,
# InfiniWiki (8 cards, 0 dead links), all 162 zero-warning tests, both SHA-256 chains (710 events), and hygiene
python3 -B scripts/verify_repo.py
pytest -q -W error
```

### 2. Canonical Entrypoint Trio (`install.sh` → `start_model.sh` → `run_agent.sh`)

```bash
# 1. Verify AST, KDA modular skills, and full 162-test suite
bash scripts/install.sh

# 2. Launch 100%-local loopback InfiniLM server (auto-detects nvidia/metax/cpu & --awq/--gptq)
HOST_INFINILM_DIR=/path/to/host_infinilm \
HOST_ENGINE_INSTALL=/path/to/infini_deps \
HOST_MODEL_PATH=/path/to/QuantTrio-Qwen3.5-27B-AWQ \
GPU_ID=0 REQUIRE_ZERO_TORCH=1 bash scripts/start_model.sh

# 3. Run autonomous multi-layer RLCR evolution + SHA-256 ledger verification
bash scripts/run_agent.sh \
  --target-repo /path/to/clean_infinilm_3d46cab0 \
  --deps-prefix /path/to/infini_deps \
  --model-path /path/to/Qwen3-8B \
  --output-dir /tmp/infinievo_live_run \
  --rounds 12 --layers engine,kernel,build_runtime --require-zero-torch
```

> **Single-GPU All-in-One Campaign**: Run `HOST_INFINILM_DIR=... HOST_MODEL_PATH=... TARGET_REPO=... TARGET_DEPS_PREFIX=... TARGET_MODEL_PATH=... ROUNDS=12 OUTPUT_DIR=/tmp/infinievo_campaign bash scripts/run_multilayer_pro6000.sh` to start the local host server, run 12 multi-layer rounds, distill the `L3` Wiki card, check `24/16/12GB` conformance, and render `dashboard.html`.

### 3. Direct Subsystem Inspection (Offline)

```bash
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v54_live_pro6000
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records
python3 -B scripts/render_dashboard.py --run-dir records/v54_live_pro6000 --out /tmp/infinievo_dashboard.html
```

---

## Repository Structure

```text
InfiniEvoAgent/
├── infinievo/                        # Pure-Python acyclic core (zero external cloud SDKs)
│   ├── backend.py                    # Strict 127.0.0.1 loopback client + proxy/redirect stripping
│   ├── cli.py                        # CLI entrypoints: run, verify-chain, verify-ab, wiki, autotune
│   ├── edit.py                       # Multi-mode editor (line_range / unified_diff / search_replace) + C++ lexer guard
│   ├── evo_cpp_prof.cpp              # Lightweight native C++ timing probe
│   ├── _guard/                       # Subprocess non-loopback socket.connect firewall
│   ├── humanize/                     # PlanContract, PreFlight Gate, 24 Mechanical Gates, RLCR loop, SHA-256 EventLedger
│   └── rsibench/                     # 3-layer action space, 3D Pareto UCB1 archive, clean-room interleaved A/B
├── skills/                           # KDA modular skills (SKILL.md + pure-Python engines)
│   ├── infini_wiki/                  # 8 L1/L2 hardware & architecture cards + L3 empirical distiller
│   ├── profiler_report/              # 4 hardware profiler adapters (NVIDIA / MetaX / Ascend / CPU) + compare-series
│   └── edge_autotuner/               # 24/16/12GB VRAM conformance suite & edge .env profile synthesizer
├── docker/                           # Deterministic OCI edge layer packaging (Dockerfile.edge, build_oci_layer.sh)
├── edge/                             # Hardware detector, cross-backend builder, deploy/verify harness, 5 profiles, W4 ops
├── scripts/                          # Official trio (install.sh, start_model.sh, run_agent.sh) + campaign & offline tools
│   ├── install.sh                    # AST, KDA skill, and full 162-test verifier
│   ├── start_model.sh                # Auto-detect nvidia/metax/cpu loopback server (--awq/--gptq, REQUIRE_ZERO_TORCH)
│   ├── run_agent.sh                  # Canonical CLI/env RLCR agent runner + verify-chain
│   ├── run_multilayer_pro6000.sh     # End-to-end single-GPU multi-layer campaign & dashboard pipeline
│   ├── render_dashboard.py           # Zero-CDN offline HTML/SVG dashboard generator
│   └── verify_repo.py                # 1-command offline repository, SHA-256 ledger, Wiki & test verifier
├── records/                          # Canonical evidence index (records/README.md)
│   ├── v54_live_pro6000/             # Live 27B PRO 6000 2-step compounding run (113 events, 9 diffs, dashboard.html)
│   ├── trajectory.jsonl              # MetaX C550 597-event SHA-256 ledger (+ trajectory.sha256, all_22_chains_summary.json)
│   ├── ab_metax_c550.json            # MetaX C550 clean-room 8-pair interleaved A/B proof (G=1.0999, p=0.0078)
│   ├── ab_nvidia_pro6000.json        # NVIDIA PRO 6000 clean-room 8-pair interleaved A/B proof (G=1.0976, p=0.0078)
│   └── w4_qwen35_readiness.json      # Zero-Torch Marlin W4A16 & qwen3_5 verification records
├── artifacts/                        # final_cumulative.patch, step patches, clean-room apply logs, deps_provenance/
├── tests/                            # 162 zero-warning unit & integration tests (pytest -q -W error)
├── docs/REPORT.md                    # Full technical architecture, 24-gate matrix, statistical proofs & anti-cheat audit
├── README.md / README.zh-CN.md       # Bilingual project documentation (English & Simplified Chinese)
├── HONOR_CODE.md                     # Signed verbatim competition honor code
├── REFERENCE.md                      # 6-field open-source attribution & human verification sign-off
├── SHA256SUMS.txt                    # Full 132-file cryptographic integrity manifest (0 duplicates)
└── LICENSE                           # MIT License
```

---

## Deep-Dive Documentation

- **[Technical & Verification Report](docs/REPORT.md)** — Complete `Humanize × KDA × RSIBench-Infra` architecture, all 24 mechanical gates, 12-round live PRO 6000 breakdown, dual-vendor 8-pair statistics, and anti-cheat verification.
- **[Interactive Offline Dashboard](records/v54_live_pro6000/dashboard.html)** — Zero-CDN (`141.5 KB`) standalone HTML showcase with 3 SVG charts, syntax-highlighted diffs across all 9 evaluated rounds, `24/16/12GB` conformance, and SHA-256 chain badge.
- **[Evidence & Cryptographic Ledger Index](records/README.md)** — Full map of [`records/v54_live_pro6000/`](records/v54_live_pro6000/README.md) (`113` events) and cross-vendor MetaX C550 / NVIDIA PRO 6000 records (`597` events + `22`-wave archive).
- **[Portable Edge Deployment Guide](edge/README.md)** — 4-platform hardware detection, native `InfiniRT`/`InfiniOps` builds (`CUDA`, `MACA`, `ARM64`/`x86_64` pure-CPU), and `W4` quantization readiness.
- **[KDA Modular Skills](skills/infini_wiki/SKILL.md)** — Skill specs for [`infini_wiki`](skills/infini_wiki/SKILL.md), [`profiler_report`](skills/profiler_report/SKILL.md), and [`edge_autotuner`](skills/edge_autotuner/SKILL.md).

---

## Compliance, License & Acknowledgments

- **Competition Integrity**: Signed verbatim [`HONOR_CODE.md`](HONOR_CODE.md), complete 6-field external attribution in [`REFERENCE.md`](REFERENCE.md), and 100%-covered [`SHA256SUMS.txt`](SHA256SUMS.txt) (`0` duplicates). Every autonomous evolution run executes strictly over local loopback (`127.0.0.1`) with zero external APIs and zero hardcoded target patches.
- **License**: Released under the **[MIT License](LICENSE)**.
- **Acknowledgments**: Built on the open-source [InfiniTensor](https://github.com/InfiniTensor) ecosystem ([InfiniLM](https://github.com/InfiniTensor/InfiniLM), [InfiniCore](https://github.com/InfiniTensor/InfiniCore), [InfiniRT](https://github.com/InfiniTensor/InfiniRT), [InfiniOps](https://github.com/InfiniTensor/InfiniOps), [InfiniCCL](https://github.com/InfiniTensor/InfiniCCL)) and inspired by open research methodologies from [PolyArch/humanize](https://github.com/PolyArch/humanize), [NVlabs/kda](https://github.com/NVlabs/kda), and [RSIBench-Infra](https://arxiv.org/abs/2611.24395) (zero upstream code copied; see [`REFERENCE.md`](REFERENCE.md)).
