"""Strict Multi-Device Edge VRAM Budget Conformance Suite (24GB / 16GB / 12GB).

Evaluates measured inference profiles against real edge hardware tiers:
  - 24GB Workstation / Edge Server (24,576 MiB)
  - 16GB Compact Edge GPU (16,384 MiB)
  - 12GB Constrained Edge GPU (12,288 MiB)

Checks VRAM headroom (with safety margin), minimum KV-cache token capacity,
accuracy/parity status, and optional zero-Torch deployment compliance.
"""
from __future__ import annotations

import json
import math
import pathlib
from dataclasses import asdict, dataclass
from typing import Any

EDGE_VRAM_TIERS_MIB: dict[str, int] = {
    "24GB": 24576,
    "16GB": 16384,
    "12GB": 12288,
}


@dataclass(frozen=True)
class EdgeProfileSpec:
    name: str
    device: str
    precision: str
    cache_type: str
    peak_vram_mib: float
    kv_capacity_tokens: int
    decode_tok_s: float
    batch4_tok_s: float
    parity_ok: bool
    ldd_zero_torch: bool


@dataclass(frozen=True)
class ConformanceCheck:
    profile: str
    tier: str
    budget_mib: int
    effective_limit_mib: float
    measured_vram_mib: float
    headroom_mib: float
    vram_fits: bool
    kv_capacity_ok: bool
    parity_ok: bool
    zero_torch_ok: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_edge_conformance(
    profiles: list[EdgeProfileSpec],
    *,
    tiers: dict[str, int] | None = None,
    safety_margin_pct: float = 5.0,
    min_kv_tokens: int = 2048,
    require_zero_torch: bool = False,
) -> dict[str, Any]:
    """Evaluate every profile against every edge VRAM tier (24GB / 16GB / 12GB)."""
    tier_map = dict(tiers or EDGE_VRAM_TIERS_MIB)
    margin = max(0.0, min(float(safety_margin_pct), 40.0)) / 100.0
    clamped_margin_pct = round(margin * 100.0, 2)
    checks: list[ConformanceCheck] = []

    for prof in profiles:
        for tier_name, budget_mib in tier_map.items():
            eff_limit = round(budget_mib * (1.0 - margin), 1)
            finite_vram = math.isfinite(prof.peak_vram_mib)
            is_cpu = prof.device.lower() == "cpu"
            vram_fits = finite_vram and (is_cpu or (0.0 < prof.peak_vram_mib <= eff_limit))
            kv_ok = prof.kv_capacity_tokens >= min_kv_tokens
            zt_ok = (not require_zero_torch) or prof.ldd_zero_torch
            passed = vram_fits and kv_ok and prof.parity_ok and zt_ok
            measured_val = round(prof.peak_vram_mib, 1) if finite_vram else -1.0
            headroom_val = round(eff_limit - prof.peak_vram_mib, 1) if finite_vram else -1.0
            checks.append(
                ConformanceCheck(
                    profile=prof.name,
                    tier=tier_name,
                    budget_mib=budget_mib,
                    effective_limit_mib=eff_limit,
                    measured_vram_mib=measured_val,
                    headroom_mib=headroom_val,
                    vram_fits=vram_fits,
                    kv_capacity_ok=kv_ok,
                    parity_ok=prof.parity_ok,
                    zero_torch_ok=zt_ok,
                    passed=passed,
                )
            )

    tier_summary: dict[str, dict[str, Any]] = {}
    for tier_name in tier_map:
        sub = [c for c in checks if c.tier == tier_name]
        tier_summary[tier_name] = {
            "budget_mib": tier_map[tier_name],
            "passing_profiles": [c.profile for c in sub if c.passed],
            "failing_profiles": [c.profile for c in sub if not c.passed],
            "any_pass": any(c.passed for c in sub),
        }

    return {
        "schema_version": "5.1",
        "safety_margin_pct": clamped_margin_pct,
        "min_kv_tokens": min_kv_tokens,
        "require_zero_torch": require_zero_torch,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c.passed),
        "tier_summary": tier_summary,
        "checks": [c.to_dict() for c in checks],
    }


def render_conformance_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Multi-Device Edge VRAM Budget Conformance Suite (`24GB / 16GB / 12GB`)",
        "",
        f"- **Safety Margin**: `{report['safety_margin_pct']}%` | **Min KV Capacity**: `{report['min_kv_tokens']}` tokens | **Zero-Torch Required**: `{report['require_zero_torch']}`",
        "",
        "| Profile | Tier | Budget (MiB) | Safe Limit (MiB) | Measured VRAM (MiB) | Headroom (MiB) | KV Cap | Parity | Zero-Torch | Verdict |",
        "| :--- | :-: | ---: | ---: | ---: | ---: | :-: | :-: | :-: | :-: |",
    ]
    for c in report.get("checks") or []:
        verdict = "PASS" if c["passed"] else "FAIL"
        lines.append(
            f"| `{c['profile']}` | `{c['tier']}` | {c['budget_mib']} | {c['effective_limit_mib']:.1f} | "
            f"{c['measured_vram_mib']:.1f} | {c['headroom_mib']:+.1f} | "
            f"{'OK' if c['kv_capacity_ok'] else 'LOW'} | {'OK' if c['parity_ok'] else 'FAIL'} | "
            f"{'OK' if c['zero_torch_ok'] else 'TORCH'} | **{verdict}** |"
        )
    return "\n".join(lines) + "\n"


def default_repo_conformance_profiles(repo_root: str | pathlib.Path) -> list[EdgeProfileSpec]:
    """Load real measured profiles directly from repository verified JSON artifacts."""
    root = pathlib.Path(repo_root)
    edge_sum = json.loads((root / "edge" / "edge_verification_summary.json").read_text(encoding="utf-8"))
    w4_sum = json.loads((root / "records" / "w4_qwen35_readiness.json").read_text(encoding="utf-8"))
    nv = edge_sum["platforms"]["nvidia_rtx_pro6000_cuda"]
    c550 = edge_sum["platforms"]["metax_c550_lowvram"]
    awq8 = w4_sum["marlin_w4a16_evolved_benchmark"]

    return [
        EdgeProfileSpec(
            name="nvidia_bf16_baseline_512blk",
            device="cuda",
            precision="bfloat16",
            cache_type="paged",
            peak_vram_mib=float(nv["paged_bf16_inherit_defaults"]["baseline"]["peak_vram_polled_mib"]),
            kv_capacity_tokens=512 * 256,
            decode_tok_s=float(nv["paged_bf16_inherit_defaults"]["baseline"]["decode_tok_s"][0]),
            batch4_tok_s=float(nv["paged_bf16_inherit_defaults"]["baseline"]["batch4_tok_s"]),
            parity_ok=True,
            ldd_zero_torch=True,
        ),
        EdgeProfileSpec(
            name="nvidia_bf16_evolved_64blk",
            device="cuda",
            precision="bfloat16",
            cache_type="paged",
            peak_vram_mib=float(nv["paged_bf16_inherit_defaults"]["evolved"]["peak_vram_polled_mib"]),
            kv_capacity_tokens=64 * 256,
            decode_tok_s=float(nv["paged_bf16_inherit_defaults"]["evolved"]["decode_tok_s"][0]),
            batch4_tok_s=float(nv["paged_bf16_inherit_defaults"]["evolved"]["batch4_tok_s"]),
            parity_ok=bool(nv["paged_bf16_inherit_defaults"]["parity"]["exact_greedy_parity"]),
            ldd_zero_torch=True,
        ),
        EdgeProfileSpec(
            name="metax_c550_evolved_64blk",
            device="metax",
            precision="bfloat16",
            cache_type="paged",
            peak_vram_mib=float(c550["paged_bf16_inherit_defaults"]["evolved"]["peak_vram_polled_mib"]),
            kv_capacity_tokens=64 * 256,
            decode_tok_s=float(c550["paged_bf16_inherit_defaults"]["evolved"]["decode_tok_s"][0]),
            batch4_tok_s=float(c550["paged_bf16_inherit_defaults"]["evolved"]["batch4_tok_s"]),
            parity_ok=bool(c550["paged_bf16_inherit_defaults"]["parity"]["exact_greedy_parity"]),
            ldd_zero_torch=False,
        ),
        EdgeProfileSpec(
            name="nvidia_marlin_w4a16_evolved_64blk",
            device="cuda",
            precision="w4a16",
            cache_type="paged",
            peak_vram_mib=float(awq8["vram_mib"]),
            kv_capacity_tokens=64 * 256,
            decode_tok_s=float(awq8["bs1_tok_s"]),
            batch4_tok_s=float(awq8["batch4_tok_s"]),
            parity_ok=bool(awq8["coherent_output_ok"]),
            ldd_zero_torch=bool(w4_sum["stack"]["ldd_zero_torch"]),
        ),
    ]
