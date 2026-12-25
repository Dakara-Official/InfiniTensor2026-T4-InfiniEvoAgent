# REFERENCE.md — External Open-Source Resources, Research Frameworks & Dev-Assist Disclosure

> Applicable clause: [`HONOR_CODE.md`](HONOR_CODE.md) Section 2, Case 2 ("External open-source code and related resources referenced", disclosed using all 6 mandatory fields per item).
>
> **Track 4 Problem #2 Anti-Cheat Declaration**: Every autonomous optimization run produced by `InfiniEvoAgent` routes 100% of Builder and Reviewer LLM calls exclusively to local self-hosted `InfiniLM` over loopback (`127.0.0.1` / `localhost` / `::1`), enforced by `infinievo/backend.py`, proxy/redirect stripping, `infinievo/_guard/sitecustomize.py`, and five unbroken cryptographic SHA-256 hash-chained ledgers (`infinievo/humanize/ledger.py`, verified across live 27B PRO 6000 RLCR runs [`records/v54_live_pro6000/events.jsonl`](records/v54_live_pro6000/events.jsonl) [`113` events, `627,758` local tokens, `1,084.59 s`], [`records/v53_live_pro6000/events.jsonl`](records/v53_live_pro6000/events.jsonl) [`76` events, `458,419` local tokens, `886.89 s`], [`records/v52_live_pro6000/events.jsonl`](records/v52_live_pro6000/events.jsonl) [`27` events, `174,555` tokens], [`records/v5_live_pro6000/events.jsonl`](records/v5_live_pro6000/events.jsonl) [`42` events, `231,536` tokens] AND the `22/22` historical waves totaling `7,558` events, `2,559` local calls, `18,168,144` tokens, and `25,870.4 s` local compute in [`records/all_22_chains_summary.json`](records/all_22_chains_summary.json)). Neither `infinievo/` nor `skills/` contains any hardcoded winning target diffs, external cloud SDKs, or cloud API endpoints (enforced by `tests/test_v5_humanize_kda_rsibench.py::TestRSIBenchAndAntiCheat::test_70_rule1_authenticity_no_hardcoded_winning_diffs_or_cloud_apis`).

---

## 1. Upstream Inference Engine & Official Stack

### 1. InfiniLM
1. **Resource Name**: `InfiniLM`
2. **Resource URL**: https://github.com/InfiniTensor/InfiniLM (pinned baseline commit: `3d46cab0e71b895d331c0edd5ba45df6f09d1b62`)
3. **Specific Content Referenced**:
   - Local host inference server (`python/infinilm/server/inference_server.py`) serving local OpenAI-compatible completions on `127.0.0.1`;
   - Clean baseline clone (`evo-baseline`) for autonomous evolution (`target_infinilm`), incremental C++ builds (`xmake.lua`), and Python runtime APIs (`python/infinilm/llm/{llm.py,request.py,sampling_params.py}`).
4. **Team Modifications & Independent Contributions**:
   - Target evolution clone: modified **exclusively** by autonomous local `InfiniEvoAgent` runs (verified cumulative diffs archived at [`records/v54_live_pro6000/cumulative.patch`](records/v54_live_pro6000/cumulative.patch), [`records/v5_live_pro6000/cumulative.patch`](records/v5_live_pro6000/cumulative.patch), and [`artifacts/final_cumulative.patch`](artifacts/final_cumulative.patch));
   - Host-server / Finals-readiness AWQ loader compatibility: to serve local zero-Torch `QuantTrio/Qwen3.5-27B-AWQ` as our 27B local Host Brain on NVIDIA Blackwell, our team developed a 7-file (`+81/-15`) `modules_to_not_convert` + `_remap_qwen3_5` host-engine patch transparently archived at [`artifacts/deps_provenance/qwen35_awq_modules_to_not_convert.patch`](artifacts/deps_provenance/qwen35_awq_modules_to_not_convert.patch) (strictly isolated to the host server environment and never injected into `target_infinilm`);
   - Outer `InfiniEvoAgent v5.4` control plane (`infinievo/`), modular skills (`skills/`), OCI edge suite (`docker/`, `edge/`), scripts (`scripts/`), and `160`-test verification suite (`tests/`) were independently developed by our team.
5. **License**: MIT (per `InfiniLM@3d46cab0` `pyproject.toml`)
6. **Additional Notes**: Every evaluation/edge subprocess enforces `os.path.realpath(infinilm.__file__)` and `_infinilm.__file__` import isolation.

### 2. InfiniCore
1. **Resource Name**: `InfiniCore`
2. **Resource URL**: https://github.com/InfiniTensor/InfiniCore (pinned commit: `f9d747820a9d7940eebd7a38f0ef4b2693c4231e`)
3. **Specific Content Referenced**: Submodule layout under `InfiniLM/third_party/InfiniCore` coordinating `InfiniRT`, `InfiniOps`, and `InfiniCCL`.
4. **Team Modifications & Independent Contributions**: Zero source modifications; invoked via `edge/build_edge.sh` across MetaX, CUDA, x86_64 CPU, and ARM64 CPU targets.
5. **License**: MIT (per `InfiniCore@f9d74782` `LICENSE`)
6. **Additional Notes**: Pinned hashes recorded in [`artifacts/commit_shas.txt`](artifacts/commit_shas.txt).

### 3. InfiniRT
1. **Resource Name**: `InfiniRT`
2. **Resource URL**: https://github.com/InfiniTensor/InfiniRT (pinned commit: `05865f0e342d7b8836665a950b3d3cba8ef815e9`)
3. **Specific Content Referenced**: Heterogeneous runtime library (`libinfinirt.so`) CMake build targets for CPU, MetaX, and NVIDIA CUDA backends.
4. **Team Modifications & Independent Contributions**: Zero source modifications; verified pure-CPU x86_64 (`130 KiB`) and ARM64 `aarch64` (`157 KiB`) builds with zero GPU/NPU/Torch linkage ([`edge/edge_verification_summary.json`](edge/edge_verification_summary.json)).
5. **License**: Apache-2.0 (per `InfiniRT@05865f0e` `LICENSE`)
6. **Additional Notes**: Built with `-DWITH_CPU=ON` on pure-CPU edge targets.

### 4. InfiniOps
1. **Resource Name**: `InfiniOps`
2. **Resource URL**: https://github.com/InfiniTensor/InfiniOps (pinned commit: `c81cd47117ca87bc7675c18117bb43eb25301670`)
3. **Specific Content Referenced**: CMake build system (`CMakeLists.txt`), `INFINI_OPS_TRACE_CALLS=1` operator tracing, MetaX linked FlashAttention ops, NVIDIA CUDA FlashAttention + native Marlin `W4A16` (`-DBUILD_NVIDIA_W4_MARLIN=ON`), and pure-CPU ops.
4. **Team Modifications & Independent Contributions**:
   - External MetaX dependency build prefix includes a 2-line build-environment ABI patch adapting `flash_attn_varlen_func` to MACA `3.10.2.6` 23-arg `mha_varlen_fwd` ([`artifacts/deps_provenance/maca310_flash_attn_abi.patch`](artifacts/deps_provenance/maca310_flash_attn_abi.patch));
   - Curated zero-Torch NVIDIA Blackwell operator manifest [`edge/ops_nvidia_w4.json`](edge/ops_nvidia_w4.json) enables `W4MarlinGemm`/`W4MarlinRepack`/`W4MarlinParameters` + `qwen3_5` GatedDeltaNet kernels with `ldd_zero_torch=true`;
   - `skills/profiler_report/adapters.py` parses `INFINI_OPS_TRACE_CALLS=1` read-only.
5. **License**: Apache-2.0 (per `InfiniOps@c81cd471` `LICENSE`)
6. **Additional Notes**: Pure-CPU builds verified `2.0 MiB` (x86_64) and `2.1 MiB` / 12 CPU ops (ARM64 `aarch64`), zero GPU/NPU/Torch links.

### 5. InfiniCCL
1. **Resource Name**: `InfiniCCL`
2. **Resource URL**: https://github.com/InfiniTensor/InfiniCCL (pinned commit: `eed517b0a60d820984cdec86773742364665c4d9`)
3. **Specific Content Referenced**: Collective communications library build target (`libinfiniccl.so`).
4. **Team Modifications & Independent Contributions**: Zero source modifications; disabled by default (`--with-ccl OFF`) for single-node pure-CPU edge deployments in `edge/build_edge.sh`.
5. **License**: MIT (per `InfiniCCL@eed517b0` `LICENSE`)
6. **Additional Notes**: Optional `--with-ccl ON` supported for multi-GPU hosts.

### 6. nlohmann/json & gabime/spdlog (`InfiniLM` Submodules)
1. **Resource Name**: `nlohmann/json` (`5ed07097faa6c50199c4a3b66e5ed37d4fbfccc2`) and `gabime/spdlog` (`88a0e07ad5bb3e2651cd5613530b3f06a15fc400`)
2. **Resource URL**: https://github.com/nlohmann/json and https://github.com/gabime/spdlog
3. **Specific Content Referenced**: Upstream header/logging submodules pinned by `InfiniLM@3d46cab0`.
4. **Team Modifications & Independent Contributions**: Zero modifications.
5. **License**: MIT
6. **Additional Notes**: None.

---

## 2. Architectural & Research Methodologies Referenced (`v5.0` Rebuild)

### 7. PolyArch/humanize (*Humanize: Judgement Engineering for Agentic Coding*)
1. **Resource Name**: `PolyArch/humanize` (Judgement Engineering & Iterative Dual-Role RLCR Methodology)
2. **Resource URL**: https://github.com/PolyArch/humanize
3. **Specific Content Referenced**: High-level methodology and architectural patterns: frozen plan contracts, pre-flight plan-comprehension verification prior to code edits, isolated Builder vs Independent Reviewer loops (RLCR), and deterministic mechanical state-transition gates preventing self-graded LLM exits.
4. **Team Modifications & Independent Contributions**: **Zero code copied**; independently engineered from scratch in pure Python `>=3.10` stdlib under `infinievo/humanize/{contract,preflight,gates,ledger,rlcr_loop}.py`, redesigned for **100% local self-hosted `InfiniLM`** inference (zero cloud APIs), **24 inference-engine mechanical gates** (`G-STATE`, `G-BUILD`, `G-QUAL`, `G-PERF`, `G-AUDIT`), cryptographic SHA-256 `EventLedger` chaining, read-before-edit/grep/dedup safeguards, and atomic git + `.so` snapshot rollback.
5. **License**: Open-source reference methodology (MIT / Apache-style public research framework; no upstream source code copied)
6. **Additional Notes**: Every mechanical gate and Builder↔Reviewer isolation invariant is independently tested in `tests/test_v5_humanize_kda_rsibench.py`.

### 8. NVlabs/kda (*Kernel Design Agents*, `KernelWiki`, `ncu-report-skill`)
1. **Resource Name**: `NVlabs/kda` (Kernel Design Agents modular skills architecture)
2. **Resource URL**: https://github.com/NVlabs/kda
3. **Specific Content Referenced**: Modular `SKILL.md` skill packaging (`scripts/install_skills.sh`), 3-stage `Research → Iterate → Autotune` agent pipeline, structured `KernelWiki` hardware/architecture card organization (`L1` measured vs `L2` source tags), and profiler-to-wiki auto-linking + multi-version `compare-series` trajectory reporting (`ncu-report-skill` pattern).
4. **Team Modifications & Independent Contributions**: **Zero code copied**; independently built from scratch for multi-vendor edge `InfiniLM`/`InfiniOps` under `skills/{infini_wiki,profiler_report,edge_autotuner}/` supporting NVIDIA Blackwell, MetaX C550, Huawei Ascend `910_9382`, and ARM64/x86_64 pure-CPU adapters with bidirectional zero-dead-link validation and edge `.env` profile synthesis.
5. **License**: Open-source reference methodology (Apache-2.0 / NVIDIA Research; no upstream source code copied)
6. **Additional Notes**: All 8 curated cards in `skills/infini_wiki/cards/` document hardware profiles and upstream architecture facts with zero canned target diffs.

### 9. RSIBench-Infra (`arXiv:2611.24395`)
1. **Resource Name**: `RSIBench-Infra` (*"RSIBench-Infra: Can Agents Optimize Training and Inference Infrastructure at Production Scale?"*)
2. **Resource URL**: https://arxiv.org/abs/2611.24395
3. **Specific Content Referenced**: Full-stack 3-layer optimization framing (`engine`, `kernel`, `build_runtime`), quality-first end-to-end evaluation constraints, and reproducible OCI image-layer submission packaging.
4. **Team Modifications & Independent Contributions**: **Zero code copied**; independently implemented under `infinievo/rsibench/{action_space,cleanroom}.py` and `docker/{Dockerfile.edge,build_oci_layer.sh}` tailored to `InfiniLM` edge evolution, greedy parity oracles, paired sign-test A/B verification, and deterministic OCI layer manifests.
5. **License**: Academic benchmark paper (`arXiv:2611.24395`; methodology citation only)
6. **Additional Notes**: None.

---

## 3. Local Model Weights & System Dependencies

### 10. QuantTrio/Qwen3.5-27B-AWQ, Qwen3-14B, Qwen3-8B, Qwen3-8B-AWQ & Qwen3.5-0.8B
1. **Resource Name**: `QuantTrio/Qwen3.5-27B-AWQ` (27B local Host Brain for `v5.0`/`v5.2`/`v5.3`/`v5.4` live PRO 6000 RLCR), `Qwen3-14B` (14B local Host Brain for MetaX C550 campaign), `Qwen3-8B`, `Qwen3-8B-AWQ`, `Qwen3.5-0.8B`
2. **Resource URL**: https://huggingface.co/QuantTrio/Qwen3.5-27B-AWQ , https://huggingface.co/Qwen/Qwen3-14B , https://huggingface.co/Qwen/Qwen3-8B , https://huggingface.co/Qwen/Qwen3-8B-AWQ , https://huggingface.co/Qwen/Qwen3.5-0.8B
3. **Specific Content Referenced**: Read-only safetensors shards and tokenizer configurations used exclusively for local self-hosted `InfiniLM` serving and standardized target evaluation.
4. **Team Modifications & Independent Contributions**: Zero weight modifications or fine-tuning; `Qwen3-14B` 16-file integrity manifest recorded in [`records/weights.sha256`](records/weights.sha256).
5. **License**: Apache-2.0
6. **Additional Notes**: Weights are never duplicated into this repository.

### 11. PyTorch & pybind11
1. **Resource Name**: `PyTorch` (pre-installed on MetaX evaluation hosts; not required for zero-Torch CPU or NVIDIA Blackwell Marlin `W4A16` `InfiniOps` builds) and `pybind11`
2. **Resource URL**: https://github.com/pytorch/pytorch , https://github.com/pybind/pybind11
3. **Specific Content Referenced**: C++/Python extension headers (`pybind11`) and linked FlashAttention runtime on MetaX containers.
4. **Team Modifications & Independent Contributions**: Zero modifications.
5. **License**: BSD-3-Clause
6. **Additional Notes**: ARM64/x86_64 pure-CPU and NVIDIA Blackwell Marlin `W4A16` `libinfiniops.so` are verified `ldd_zero_torch=true`.

---

## 4. Development-Time AI Assistance Disclosure

### 12. Offline Development-Time Coding Assistant (Outer Framework & Docs Only)
1. **Resource Name**: Google Gemini (offline development aid for outer `InfiniEvoAgent v5.0`–`v5.4` architecture engineering, unit tests, build/OCI scripts, host AWQ compatibility debugging, and documentation)
2. **Resource URL**: https://deepmind.google/technologies/gemini/ (offline development aid only; **not** a runtime dependency)
3. **Specific Content Referenced**:
   - Assisted with outer framework engineering (`infinievo/`, `skills/`, `docker/`, `scripts/`, `tests/`, `docs/`) and host-server AWQ `modules_to_not_convert` loader support;
   - **Strict Isolation Boundary**: Completely disabled and unreachable during evolution runtime (`infinievo/backend.py` + `infinievo/_guard/sitecustomize.py` enforce loopback-only `127.0.0.1`); **never** authored, injected, or hinted any optimization patch inside `target_infinilm`.
4. **Team Modifications & Independent Contributions**: All outer code and scripts were reviewed, tested via `scripts/verify_repo.py` (`160/160` tests, `12/12` `bash -n`, `0` dead Wiki links), and validated live on MetaX C550, NVIDIA RTX PRO 6000, ARM64, and x86_64 hardware.
5. **License**: N/A (development-time tool)
6. **Additional Notes**: See [`docs/REPORT.md`](docs/REPORT.md) and `tests/test_v5_humanize_kda_rsibench.py::TestRSIBenchAndAntiCheat`.

---

## 5. Human Team Verification Sign-Off

| Check Item | Verification Scope | Status | Reviewer | Date |
| :--- | :--- | :---: | :---: | :---: |
| 1. v5.4 Pure Source & 160 Tests | Run `python3 -B scripts/verify_repo.py` & `pytest -q -W error` (`160/160` tests PASS, `24/24` gates verified, `0` duplicates, `SHA256SUMS.txt` `100%`) | [x] Verified | 河豚姥爷（费肖禹、李昆洋、张宏宇） | 2026-12-25 |
| 2. Live 27B PRO 6000 RLCR Proofs | Verify [`records/v54_live_pro6000/events.jsonl`](records/v54_live_pro6000/events.jsonl) (`113` events `ok=true`, 2-step compounding `G=1.1208`, `HV=0.053445`, zero-CDN dashboard), [`records/v53_live_pro6000/events.jsonl`](records/v53_live_pro6000/events.jsonl) (`76` events `ok=true`, `G=1.1047`), [`records/v52_live_pro6000/events.jsonl`](records/v52_live_pro6000/events.jsonl) (`27` events `ok=true`), & [`records/v5_live_pro6000/events.jsonl`](records/v5_live_pro6000/events.jsonl) (`42` events `ok=true`) | [x] Verified | 河豚姥爷（费肖禹、李昆洋、张宏宇） | 2026-12-25 |
| 3. KDA Skills & Wiki Integrity | Run `bash scripts/install_skills.sh` (`8/8` `L1`/`L2` cards, `0` dead links, zero canned diffs) | [x] Verified | 河豚姥爷（费肖禹、李昆洋、张宏宇） | 2026-12-23 |
| 4. Dual-Vendor A/B & 4-Platform Edge | Verify `ab_metax_c550.json` (`G=1.0999`), `ab_nvidia_pro6000.json` (`G=1.0976`), `edge_verification_summary.json`, and `w4_qwen35_readiness.json` | [x] Verified | 河豚姥爷（费肖禹、李昆洋、张宏宇） | 2026-12-23 |
| 5. Honor Code Execution | Confirm [`HONOR_CODE.md`](HONOR_CODE.md) verbatim preamble + team signature | [x] Verified | 河豚姥爷（费肖禹、李昆洋、张宏宇） | 2026-12-23 |
