# InfiniEvoAgent — Autonomous Edge Inference Engine Evolution

> **2026 Autumn InfiniTensor Competition · Track 4 (Agent Track) · Problem #2: Edge Inference Engine Self-Evolving Agent**
>
> **Team**: `河豚姥爷（费肖禹、李昆洋、张宏宇）` · **License**: MIT · **Runtime**: Pure Python `>=3.10` Stdlib · **100% Local Self-Hosted `InfiniLM`** (Zero External Cloud APIs)

`InfiniEvoAgent` is a self-contained autonomous evolution agent for `InfiniLM` built on three engineering pillars — **Humanize Judgement Engineering**, **KDA Modular Skills (`InfiniWiki` / `Profiler` / `Edge Autotuner`)**, and **RSIBench-Infra Full-Stack Optimization (`engine` / `kernel` / `build_runtime`)**. Every Builder and Reviewer LLM call routes strictly over local loopback (`127.0.0.1`), guarded by proxy/redirect stripping, a subprocess socket guard, **24 deterministic mechanical gates**, and tamper-evident **SHA-256 hash-chained ledgers**.

> **Interactive Offline Showcase**: Open [`records/v54_live_pro6000/dashboard.html`](records/v54_live_pro6000/dashboard.html) directly in any browser (zero external CDN) to inspect the 2-step compounding Pareto frontier, syntax-highlighted diffs across all 9 evaluated rounds (`engine` / C++ `kernel` / `build_runtime`), `24GB/16GB/12GB` conformance, and all 24 mechanical gates.

---

## Headline Verified Results

### 1. Live 100%-Local 27B Multi-Layer Compounding Campaign (`NVIDIA RTX PRO 6000 Blackwell`)

Driven end-to-end by local zero-Torch `QuantTrio/Qwen3.5-27B-AWQ` on `http://127.0.0.1:8120` (`host_ldd.txt`: `0 libtorch`) against pristine `InfiniLM@3d46cab0` (`Qwen3-8B` BF16) over 12 autonomous rounds (`113` SHA-256 chained events, `0` truncations, all 3 RSIBench layers live-edited & compiled: `engine: 4 / kernel: 3 / build_runtime: 2`):

| Version | Round | Edit Mode | Peak VRAM (`Qwen3-8B` BF16) | Decode / Batch-4 (`tok/s`) | `L` / `T` / `M` | Composite `G` | 3D Pareto `HV` |
| :--- | :-: | :-: | ---: | ---: | :---: | ---: | ---: |
| `v0_baseline` | 0 | — | `34,660.0 MiB` | `77.79 / 306.41` | `1.0000 / 1.0000 / 1.0000` | **`1.0000`** | `0.010000` |
| `v1_round03` (`852f8bb7`) | 3 | `line_range` | `20,836.0 MiB` (`-39.88%`) | `78.55 / 309.66` | `1.0048 / 1.0104 / 1.2564` | **`1.0845`** | `0.039347` |
| **`v2_round11` (`80f6ed83`)** | **11** | **`search_replace`** | **`16,804.0 MiB` (`-51.52%`)** | **`78.59 / 309.61`** | **`1.0068 / 1.0104 / 1.3841`** | **`1.1208`** | **`0.053445`** |

- **True 2-Step Compounding**: Synchronized `num_blocks: 512 → 128 → 16` (`4,096`-token KV pool `>= 2,048` budget), clearing **24/24 gates + Isolated 27B Reviewer `COMPLETE`** and **`6/6` bit-exact greedy parity** on both promotions (`+434.4%` Pareto HV, `+6,543.2 MiB` headroom on the `24GB` edge tier).
- **Safe Multi-Layer Exploration**: C++ `kernel` edits (`kv_cache.cpp`, `base_linear.cpp`, `w4_marlin_adapter.cpp`) and `build_runtime` edits (`xmake.lua`) compiled via incremental `xmake` or were caught cleanly by `G-BUILD-01` / `G-PERF-05` with atomic git + `.so` snapshot rollback. Full per-round breakdown: [`records/v54_live_pro6000/README.md`](records/v54_live_pro6000/README.md).

### 2. Cross-Vendor Clean-Room A/B & 4-Platform Edge Readiness

| Verification Track | Key Verified Metric | Raw Proof |
| :--- | :--- | :--- |
| **MetaX C550 (64 GiB · 8-Pair A/B)** | **`G = 1.0999`** (`M = 1.3245`), VRAM `34,704 → 18,576 MiB` (`-46.47%`), `8/8` wins (`p = 0.0078`), `8/8 × 9/9` bit-exact | [`records/ab_metax_c550.json`](records/ab_metax_c550.json) |
| **NVIDIA PRO 6000 (96 GiB · 8-Pair A/B)** | **`G = 1.0976`** (`M = 1.3212`), VRAM `34,982 → 18,854 MiB` (`-46.10%`), `8/8` wins (`p = 0.0078`), `8/8 × 9/9` bit-exact | [`records/ab_nvidia_pro6000.json`](records/ab_nvidia_pro6000.json) |
| **Edge VRAM Conformance (`24/16/12GB`)** | BF16 R11 (`16,804 MiB`) clears **`24GB` PASS** (`+6,543.2 MiB`); Marlin `W4A16` (`13,281 MiB`) clears **`16GB` PASS** (`+2,283.8 MiB`) | [`records/v54_live_pro6000/conformance/conformance_report.md`](records/v54_live_pro6000/conformance/conformance_report.md) |
| **4-Platform Edge & `qwen3_5` 27B / `W4`** | Zero-Torch `Qwen3.5-27B-AWQ` (`52.58` BS=1 / `174.88` B4 tok/s, `0` torch); `Qwen3-8B-AWQ` (`166.02` BS=1 `2.11×`, `13,281 MiB`); ARM64 & x86_64 pure-CPU builds verified | [`records/w4_qwen35_readiness.json`](records/w4_qwen35_readiness.json), [`edge/edge_verification_summary.json`](edge/edge_verification_summary.json) |

### 3. Official Model & Edge `W4` Alignment (`Qwen3.8-27B` Readiness)

Per the `2026-12-16` / `2026-12-22` Track 4 official notices, **`Qwen3.8-27B`** is the designated final-stage model and **edge `W4` quantization** is supported for edge deployment targets. As of this mid-term submission, upstream `InfiniLM` does not yet implement the `Qwen3.8-27B` architecture and official `Qwen3.8-27B` weights have not yet been publicly released.

- **Honest Mid-Term Proof**: We verify the full 100%-local 27B autonomous closed loop today using the closest available 27B hybrid-attention `W4A16` model (**`QuantTrio/Qwen3.5-27B-AWQ`**, zero-Torch Marlin on `http://127.0.0.1:8120`) and validate edge `W4` deployment with **`Qwen3-8B-AWQ`** (`13,281 MiB`, `166.02 tok/s`, clearing the `16GB` edge tier by `+2,283.8 MiB`; [`records/w4_qwen35_readiness.json`](records/w4_qwen35_readiness.json)).
- **Zero-Code Drop-In Readiness**: `InfiniEvoAgent`, [`scripts/start_model.sh`](scripts/start_model.sh), [`scripts/run_agent.sh`](scripts/run_agent.sh), and [`skills/edge_autotuner/`](skills/edge_autotuner/SKILL.md) are completely model-agnostic — once upstream `InfiniLM` lands `Qwen3.8-27B` support and weights release, switching requires only updating `--model-path` / `HOST_MODEL_PATH` (and auto-detecting `--awq`/`--gptq` for `W4` edge variants).

> Full technical architecture, 24-gate matrix, 8-pair statistical tables, and anti-cheat proofs: **[`docs/REPORT.md`](docs/REPORT.md)**.

---

## Architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1: Research & Contract"]
        P["Chip-Agnostic Profiler<br/>observed_engine_config"] --> W["InfiniWiki<br/>L1 / L2 / L3 Cards"]
        W --> C["Frozen PlanContract<br/>docs/plan.json + SHA-256"]
    end

    subgraph S2["Stage 2: Local 127.0.0.1 Multi-Layer RLCR Loop"]
        C --> PF["Pre-Flight Gate"] --> B["Builder (Fresh Session)<br/>line_range | diff | s/r"]
        B --> LEX["C++ Lexer / AST<br/>+ xmake Build"] --> G24["24 Mechanical Gates<br/>wait_for_gpu_quiet → idle"]
        G24 --> R["Independent Reviewer<br/>Zero CoT · Gate Override"]
        R -->|"Reject / Gate Fail"| RB["Atomic Git + .so Rollback"] --> PA["3D Pareto UCB1 Archive"]
        R -->|"COMPLETE + 24/24"| CM["Git Commit + Patch"] --> PA
        PA -->|"Next Parent & Layer"| PF
    end

    subgraph S3["Stage 3: Distill, Edge & Audit"]
        CM --> L3["InfiniWiki L3 Distiller"]
        CM --> CONF["24/16/12GB Conformance<br/>+ OCI Edge Layer"]
        L3 --> DASH["Zero-CDN HTML Dashboard<br/>+ SHA-256 EventLedger"]
        CONF --> DASH
    end
```

---

## Quickstart & 1-Command Verification

### 1. Offline Full Verification (Zero GPU Required, `<50 s`)

```bash
# Verifies SHA256SUMS.txt (100%, 0 dup), verbatim HONOR_CODE.md, AST, InfiniWiki (0 dead links),
# all 162 unit & integration tests (-W error), both SHA-256 chains (597 + 113 = 710 events), and link/secret hygiene
python3 -B scripts/verify_repo.py
pytest -q -W error
```

Inspect individual subsystems directly:

```bash
# Verify both cryptographic SHA-256 ledgers (PRO 6000 113 events + MetaX C550 597 events)
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v54_live_pro6000
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records

# Validate KDA skills, distill L3 empirical card, run 24/16/12GB conformance, and re-render offline dashboard
bash scripts/install_skills.sh
PYTHONPATH=. python3 -B -m infinievo wiki distill --run-dir records/v54_live_pro6000 --out-dir /tmp/distilled_wiki
PYTHONPATH=. python3 -B -m infinievo autotune conformance --repo-root . --out-dir /tmp/edge_conformance
python3 -B scripts/render_dashboard.py --run-dir records/v54_live_pro6000 --out /tmp/infinievo_dashboard.html
```

### 2. Canonical Entrypoint Trio (`install.sh` / `start_model.sh` / `run_agent.sh`) & Live Campaign

```bash
# Step 1: Verify pure-Python AST, KDA skills & full 162-test suite
bash scripts/install.sh

# Step 2: Launch 100%-local loopback InfiniLM server (auto-detects nvidia/metax/cpu & --awq/--gptq)
HOST_INFINILM_DIR=/path/to/host_infinilm \
HOST_ENGINE_INSTALL=/path/to/infini_deps \
HOST_MODEL_PATH=/path/to/QuantTrio-Qwen3.5-27B-AWQ \
GPU_ID=0 REQUIRE_ZERO_TORCH=1 bash scripts/start_model.sh

# Step 3: Run autonomous multi-layer RLCR evolution + SHA-256 ledger verification
bash scripts/run_agent.sh \
  --target-repo /path/to/clean_infinilm_3d46cab0 \
  --deps-prefix /path/to/infini_deps \
  --model-path /path/to/Qwen3-8B \
  --output-dir /tmp/infinievo_live_run \
  --rounds 12 --layers engine,kernel,build_runtime --require-zero-torch
```

Or execute the end-to-end single-GPU campaign wrapper (launches host server, runs 12 rounds, distills `L3` Wiki card, evaluates `24/16/12GB` conformance, and renders `dashboard.html`):

```bash
HOST_INFINILM_DIR=/path/to/host_infinilm \
HOST_MODEL_PATH=/path/to/QuantTrio-Qwen3.5-27B-AWQ \
TARGET_REPO=/path/to/clean_infinilm_3d46cab0 \
TARGET_DEPS_PREFIX=/path/to/infini_deps \
TARGET_MODEL_PATH=/path/to/Qwen3-8B \
ROUNDS=12 OUTPUT_DIR=/tmp/infinievo_campaign \
bash scripts/run_multilayer_pro6000.sh
```

---

## Repository Map

| Path | Purpose |
| :--- | :--- |
| [`infinievo/`](infinievo/) | Pure-Python acyclic core: `edit.py` (`line_range`/`unified_diff`/`search_replace` + C++ delimiter validator), `humanize/` (frozen contract, preflight, 24 gates, RLCR loop, SHA-256 ledger), `rsibench/` (3-layer action space, 3D Pareto UCB1 archive, interleaved `verify-ab` evaluator), loopback `backend.py`, `cli.py`, `_guard/sitecustomize.py`, `evo_cpp_prof.cpp` |
| [`skills/`](skills/) | Modular KDA skills: [`infini_wiki/`](skills/infini_wiki/SKILL.md) (8 `L1`/`L2` cards + `L3` distiller), [`profiler_report/`](skills/profiler_report/SKILL.md) (4 hardware adapters + `compare-series`), [`edge_autotuner/`](skills/edge_autotuner/SKILL.md) (`24/16/12GB` conformance + `.env` synthesizer) |
| [`docker/`](docker/) & [`edge/`](edge/) | Deterministic OCI edge layer (`Dockerfile.edge`, `build_oci_layer.sh`), hardware detector, cross-backend builder, deploy/verify harness (`*_OVERRIDE` + `inner_repeats` median timing), 5 profiles, `ops_nvidia_w4.json`, 4-platform verification summary |
| [`scripts/`](scripts/) | `install.sh`, `start_model.sh`, `run_agent.sh`, `stop_model.sh`, `run_multilayer_pro6000.sh`, `reproduce_cleanroom_ab_and_edge.sh`, `verify_repo.py`, `render_dashboard.py`, `install_skills.sh`, `wait_and_smoke_server.py`, `env.sh` |
| [`records/`](records/README.md) | Canonical evidence index ([`records/README.md`](records/README.md)): live 27B PRO 6000 compounding run ([`v54_live_pro6000/`](records/v54_live_pro6000/README.md) + [`dashboard.html`](records/v54_live_pro6000/dashboard.html)), MetaX C550 `597`-event `trajectory.jsonl` + `.sha256`, `all_22_chains_summary.json`, dual-vendor `ab_*.json`, `w4_qwen35_readiness.json` |
| [`artifacts/`](artifacts/) | [`final_cumulative.patch`](artifacts/final_cumulative.patch), step patches, clean-room apply logs, `deps_provenance/` (incl. host `qwen35_awq_modules_to_not_convert.patch`) |
| [`tests/`](tests/) | `162` zero-warning unit & integration tests (`pytest -q -W error`) |
| [`docs/REPORT.md`](docs/REPORT.md) | Full technical architecture, 24-gate spec, 12-round live campaign breakdown, and cross-platform proofs |
| Compliance | [`HONOR_CODE.md`](HONOR_CODE.md) (signed verbatim), [`REFERENCE.md`](REFERENCE.md) (6-field attribution), [`SHA256SUMS.txt`](SHA256SUMS.txt), [`LICENSE`](LICENSE) |
