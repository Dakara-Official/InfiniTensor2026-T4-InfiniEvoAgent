"""Plan-Comprehension Pre-Flight Gate (Humanize Judgement Engineering).

Prevents blind mutations ("wishful coding"): before Builder edits are unlocked
for a round, the agent must prove it has read:
  1. The frozen PlanContract (matching its SHA-256 prefix and device/layers),
  2. The current baseline profiler telemetry (identifying the actual top hotspot
     or memory consumer),
  3. At least one target source file inside the allowed RSIBench-Infra scope,
  4. A concrete falsifiable optimization hypothesis and rollback safety check.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import posixpath
from typing import Any

from .contract import PlanContract


@dataclass
class PreFlightRecord:
    contract_sha_ack: str
    target_device_ack: str
    allowed_layers_ack: list[str]
    inspected_files: list[str]
    baseline_hotspot_ack: str
    hypothesis: str
    selected_layer: str
    wiki_cards_consulted: list[str] = field(default_factory=list)


@dataclass
class PreFlightResult:
    passed: bool
    checks: dict[str, bool]
    failures: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "checks": dict(self.checks), "failures": list(self.failures)}


def run_preflight_gate(
    contract: PlanContract,
    baseline_profile: dict[str, Any],
    record: PreFlightRecord,
) -> PreFlightResult:
    """Mechanically grade the Builder's pre-flight plan comprehension."""
    expected_sha = contract.sha256()
    checks: dict[str, bool] = {}
    failures: list[str] = []

    # 1. Contract SHA acknowledgment (at least 8 hex chars matching prefix)
    ack = (record.contract_sha_ack or "").strip().lower()
    checks["contract_sha_ack"] = len(ack) >= 8 and expected_sha.startswith(ack)
    if not checks["contract_sha_ack"]:
        failures.append(f"contract_sha_ack={ack!r} does not match frozen contract prefix {expected_sha[:12]}")

    # 2. Target device & allowed layer comprehension
    checks["target_device_ack"] = (record.target_device_ack or "").strip().lower() == contract.target_device
    if not checks["target_device_ack"]:
        failures.append(f"target_device_ack={record.target_device_ack!r} != {contract.target_device!r}")

    ack_layers = set(record.allowed_layers_ack or [])
    checks["allowed_layers_ack"] = bool(ack_layers) and ack_layers.issubset(set(contract.allowed_layers))
    if not checks["allowed_layers_ack"]:
        failures.append(f"allowed_layers_ack={sorted(ack_layers)} outside {list(contract.allowed_layers)}")

    checks["selected_layer_valid"] = record.selected_layer in contract.allowed_layers
    if not checks["selected_layer_valid"]:
        failures.append(f"selected_layer={record.selected_layer!r} not in {list(contract.allowed_layers)}")

    # 3. Inspected at least one real canonical target file inside allowed scope (reject traversal/.. segments)
    valid_files: list[str] = []
    for raw_f in (record.inspected_files or []):
        raw_s = str(raw_f or "").replace("\\", "/").lstrip("/")
        if not raw_s or ".." in raw_s.split("/"):
            continue
        norm = posixpath.normpath(raw_s)
        if norm in ("", ".", ".git") or norm.startswith(".git/") or norm.startswith("../"):
            continue
        if any(norm.startswith(p) for p in contract.allowed_prefixes) and not any(
            norm.startswith(bad) for bad in contract.forbidden_prefixes
        ):
            valid_files.append(norm)
    checks["inspected_target_files"] = len(valid_files) >= 1
    if not checks["inspected_target_files"]:
        failures.append("Builder must inspect >= 1 target file within frozen allowed_prefixes before editing")

    # 4. Baseline profile grounding (must reference an observed metric/bottleneck from baseline_profile)
    hotspot_ack = (record.baseline_hotspot_ack or "").strip().lower()
    profile_tokens: set[str] = set()
    for key in ("bottleneck", "top_op", "primary_metric", "device"):
        val = baseline_profile.get(key)
        if isinstance(val, str) and val.strip():
            profile_tokens.add(val.strip().lower())
    for key in (
        "peak_vram_mib",
        "load_s",
        "batch4_tok_s",
        "decode_tok_s",
        "decode_short_tok_s",
        "decode_long_tok_s",
        "seq4_tok_s",
        "tpot_short_ms",
        "tpot_long_ms",
        "ttft_short_ms",
        "ttft_long_ms",
        "prefill_long_tok_s",
        "peak_rss_mib",
    ):
        if key in baseline_profile and baseline_profile[key] is not None:
            profile_tokens.add(key.split("_")[0])
            profile_tokens.add(key)
            if "vram" in key:
                profile_tokens.add("vram")
            if "rss" in key:
                profile_tokens.add("rss")
    checks["baseline_profile_grounded"] = len(hotspot_ack) >= 12 and (
        not profile_tokens or any(tok in hotspot_ack for tok in profile_tokens)
    )
    if not checks["baseline_profile_grounded"]:
        failures.append("baseline_hotspot_ack must ground in actual baseline profile signals (>=12 chars)")

    # 5. Concrete falsifiable hypothesis
    hyp = (record.hypothesis or "").strip()
    checks["falsifiable_hypothesis"] = len(hyp) >= 20
    if not checks["falsifiable_hypothesis"]:
        failures.append("hypothesis too vague (<20 chars); must state expected effect and verification signal")

    return PreFlightResult(passed=all(checks.values()), checks=checks, failures=failures)
