# Verification Evidence & Cryptographic Ledgers (`records/`)

This directory archives the two canonical, tamper-evident verification sets for `InfiniEvoAgent`. Every hash-chained ledger is checked offline by `python3 -B scripts/verify_repo.py` and `python3 -B -m infinievo verify-chain`.

## 1. Live 100%-Local 27B Multi-Layer Campaign ([`v54_live_pro6000/`](v54_live_pro6000/README.md))

- **Hardware & Host Brain**: NVIDIA RTX PRO 6000 Blackwell, driven 100% locally on `http://127.0.0.1:8120` by zero-Torch `QuantTrio/Qwen3.5-27B-AWQ` ([`v54_live_pro6000/host_ldd.txt`](v54_live_pro6000/host_ldd.txt): `0 libtorch`).
- **Outcome**: 12 unattended rounds across all 3 RSIBench layers (`engine: 4 / kernel: 3 / build_runtime: 2`), `113` SHA-256 chained events ([`events.jsonl`](v54_live_pro6000/events.jsonl)), true 2-step compounding **`G = 1.1208`**, **`HV = 0.053445`**, **`-51.52%` VRAM (`34,660 → 16,804 MiB`)**, `24/24` mechanical gates + `6/6` bit-exact parity.
- **Interactive Showcase**: Open [`v54_live_pro6000/dashboard.html`](v54_live_pro6000/dashboard.html) directly in any browser (zero external CDN). Full artifact inventory: [`v54_live_pro6000/README.md`](v54_live_pro6000/README.md).

## 2. Cross-Vendor A/B, MetaX C550 Campaign & Edge `W4` Records (`records/` root)

| File | Description |
| :--- | :--- |
| [`trajectory.jsonl`](trajectory.jsonl) + [`trajectory.sha256`](trajectory.sha256) | Primary `597`-event MetaX C550 SHA-256 hash-chained autonomous evolution ledger (`Qwen3-14B` local host, `ok=true`) |
| [`all_22_chains_summary.json`](all_22_chains_summary.json) | Summary across all `22/22` historical MetaX C550 waves (`7,558` events, `2,559` local calls, `18,168,144` tokens, `25,870.4 s` compute) |
| [`ab_metax_c550.json`](ab_metax_c550.json) | Clean-room 8-pair interleaved A/B on MetaX C550 (`G = 1.0999`, `M = 1.3245`, `34,704 → 18,576 MiB`, `p = 0.0078`, `8/8 × 9/9` bit-exact) |
| [`ab_nvidia_pro6000.json`](ab_nvidia_pro6000.json) | Clean-room 8-pair interleaved A/B on NVIDIA PRO 6000 (`G = 1.0976`, `M = 1.3212`, `34,982 → 18,854 MiB`, `p = 0.0078`, `8/8 × 9/9` bit-exact) |
| [`w4_qwen35_readiness.json`](w4_qwen35_readiness.json) | Zero-Torch Marlin `W4A16` & `qwen3_5` verification (`Qwen3.5-27B-AWQ` `52.58 tok/s`, `Qwen3-8B-AWQ` `166.02 tok/s` / `13,281 MiB` clearing `16GB` edge) |
| [`weights.sha256`](weights.sha256), [`startup_probe.json`](startup_probe.json) | Read-only local model weight manifest (`Qwen3-14B`) and loopback server startup smoke probe |
| [`experiment_ledger.jsonl`](experiment_ledger.jsonl), [`pareto_archive.json`](pareto_archive.json) | Cross-wave MetaX C550 experiment metrics ledger and archived Pareto frontier |

```bash
# Re-verify both SHA-256 ledgers offline (710 chained events total)
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records/v54_live_pro6000
PYTHONPATH=. python3 -B -m infinievo verify-chain --run-dir records
```
