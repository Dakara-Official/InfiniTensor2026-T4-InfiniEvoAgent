"""24 Deterministic Mechanical Gates across 5 Categories (Humanize Judgement Engineering).

Every round transition in the RLCR loop is governed programmatically by these 24
unskippable gates — ZERO self-graded LLM exits are permitted:

  - G-STATE (5): Frozen contract immutability, whitelist edit scope, clean round
                 start, round-dir isolation, zero binary/cache litter.
  - G-BUILD (4): Clean build / AST / bash -n, zero unauthorized external API
                 imports, zero libtorch injection (when required), clean diff hygiene.
  - G-QUAL  (5): Multi-prompt anti-reward-hacking greedy/logit parity oracle,
                 dynamic sequence length check, batch-1 + batch-4 parity, zero
                 NaN/crash/OOM, baseline non-regression.
  - G-PERF  (5): Exclusive-GPU preflight idle check, warmup + paired/interleaved
                 benchmark, VRAM peak tracking, latency/throughput non-regression
                 guard, Pareto/composite gain threshold.
  - G-AUDIT (5): Unbroken SHA-256 EventLedger hash chain, local-only endpoint
                 proof, Builder<->Reviewer round isolation proof, reproducible
                 patch round-trip (git apply --check), OCI/edge readiness check.
"""
from __future__ import annotations

import ast
import pathlib
import posixpath
import re
from dataclasses import dataclass, field
from typing import Any

from ..backend import validate_loopback_url
from .contract import PlanContract, verify_contract_integrity

ALL_GATE_IDS: tuple[str, ...] = (
    # G-STATE (5)
    "G-STATE-01",
    "G-STATE-02",
    "G-STATE-03",
    "G-STATE-04",
    "G-STATE-05",
    # G-BUILD (4)
    "G-BUILD-01",
    "G-BUILD-02",
    "G-BUILD-03",
    "G-BUILD-04",
    # G-QUAL (5)
    "G-QUAL-01",
    "G-QUAL-02",
    "G-QUAL-03",
    "G-QUAL-04",
    "G-QUAL-05",
    # G-PERF (5)
    "G-PERF-01",
    "G-PERF-02",
    "G-PERF-03",
    "G-PERF-04",
    "G-PERF-05",
    # G-AUDIT (5)
    "G-AUDIT-01",
    "G-AUDIT-02",
    "G-AUDIT-03",
    "G-AUDIT-04",
    "G-AUDIT-05",
)

FORBIDDEN_CLOUD_IMPORTS_RE = re.compile(
    r"(?:^\s*(?:import|from)\s+(?:openai|anthropic|google\.genai|vertexai|litellm|boto3)\b|"
    r"https://api\.(?:openai|anthropic|deepseek)\.com)",
    re.MULTILINE,
)

LITTER_EXTENSIONS = (".pyc", ".pyo", ".tmp", ".swp", ".gcda", ".gcno")


@dataclass(frozen=True)
class GateResult:
    gate_id: str
    category: str
    name: str
    passed: bool
    detail: str
    blocking: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "category": self.category,
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
            "blocking": self.blocking,
        }


@dataclass
class GateContext:
    """Structured mechanical observations supplied to the 24-gate evaluator."""

    contract: PlanContract
    contract_expected_sha256: str
    workspace_dir: pathlib.Path
    round_dir: pathlib.Path
    target_repo_dir: pathlib.Path
    changed_files: list[str]
    diff_text: str
    clean_round_start: bool
    build_ok: bool
    build_detail: str = ""
    ldd_has_torch: bool = False
    # G-QUAL observations
    oracle_prompts_passed: int = 0
    oracle_prompts_total: int = 0
    oracle_bit_exact: bool = False
    dynamic_seq_len_passed: bool = False
    batch1_and_batch4_parity: bool = False
    zero_nan_crash_oom: bool = False
    baseline_quality_non_regression: bool = False
    # G-PERF observations
    gpu_preflight_idle: bool = False
    paired_ab_completed: bool = False
    paired_ab_pairs: int = 0
    vram_peak_tracked: bool = False
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    candidate_metrics: dict[str, float] = field(default_factory=dict)
    gains: dict[str, float] = field(default_factory=dict)
    # G-AUDIT observations
    ledger_chain_ok: bool = False
    ledger_events: int = 0
    llm_endpoint: str = "http://127.0.0.1:8120"
    builder_session_id: str = ""
    reviewer_session_id: str = ""
    reviewer_saw_builder_cot: bool = False
    patch_apply_check_ok: bool = False
    edge_oci_ready: bool = False


@dataclass
class GateReport:
    results: list[GateResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed_gates(self) -> list[GateResult]:
        return [r for r in self.results if not r.passed]

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    def by_category(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for r in self.results:
            slot = out.setdefault(r.category, {"passed": 0, "total": 0})
            slot["total"] += 1
            if r.passed:
                slot["passed"] += 1
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "passed": self.passed_count,
            "total": self.total,
            "by_category": self.by_category(),
            "failed_ids": [r.gate_id for r in self.failed_gates],
            "gates": [r.to_dict() for r in self.results],
        }


def _check_python_ast_and_cloud_imports(repo_dir: pathlib.Path, changed_files: list[str]) -> tuple[bool, str, bool, str]:
    ast_errors: list[str] = []
    cloud_hits: list[str] = []
    for rel in changed_files:
        fp = repo_dir / rel
        if not fp.is_file():
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        if fp.suffix == ".py":
            try:
                ast.parse(txt, filename=rel)
            except SyntaxError as exc:
                ast_errors.append(f"{rel}:{exc.lineno}:{exc.msg}")
        if FORBIDDEN_CLOUD_IMPORTS_RE.search(txt):
            cloud_hits.append(rel)
    ast_ok = not ast_errors
    ast_detail = "Python AST clean" if ast_ok else "; ".join(ast_errors)
    cloud_ok = not cloud_hits
    cloud_detail = "Zero unauthorized external-API imports" if cloud_ok else f"Blocked cloud refs in {cloud_hits}"
    return ast_ok, ast_detail, cloud_ok, cloud_detail


def evaluate_all_24_gates(ctx: GateContext) -> GateReport:
    """Evaluate all 24 deterministic mechanical gates across 5 categories."""
    res: list[GateResult] = []
    c = ctx.contract

    # ===================== G-STATE (5) =====================
    c_ok, c_msg = verify_contract_integrity(ctx.workspace_dir, ctx.contract_expected_sha256)
    res.append(GateResult("G-STATE-01", "G-STATE", "Frozen contract SHA-256 intact", c_ok, c_msg))

    bad_scope: list[str] = []
    for raw_f in ctx.changed_files:
        raw_s = str(raw_f or "").replace("\\", "/").lstrip("/")
        norm = posixpath.normpath(raw_s) if raw_s else ""
        if (
            not norm
            or norm in (".", ".git")
            or ".." in raw_s.split("/")
            or norm.startswith(".git/")
            or norm.startswith("../")
            or any(norm.startswith(bad) for bad in c.forbidden_prefixes)
            or not any(norm.startswith(ok) for ok in c.allowed_prefixes)
        ):
            bad_scope.append(raw_f)
    scope_ok = bool(ctx.changed_files) and not bad_scope
    scope_msg = (
        f"All {len(ctx.changed_files)} changed files inside allowed scope"
        if scope_ok
        else (f"Out-of-scope or protected files: {bad_scope}" if bad_scope else "Zero files changed")
    )
    res.append(GateResult("G-STATE-02", "G-STATE", "Whitelist edit scope enforced", scope_ok, scope_msg))

    res.append(
        GateResult(
            "G-STATE-03",
            "G-STATE",
            "Clean git round start",
            ctx.clean_round_start,
            "Target worktree verified clean before round" if ctx.clean_round_start else "Dirty worktree at round start",
        )
    )

    try:
        ctx.round_dir.resolve().relative_to(ctx.workspace_dir.resolve())
        iso_ok = ctx.round_dir.is_dir()
        iso_msg = f"Round artifacts isolated in {ctx.round_dir.name}" if iso_ok else "Round dir missing"
    except ValueError:
        iso_ok = False
        iso_msg = f"round_dir {ctx.round_dir} escapes workspace_dir {ctx.workspace_dir}"
    res.append(GateResult("G-STATE-04", "G-STATE", "Round-dir write isolation", iso_ok, iso_msg))

    litter = [
        f for f in ctx.changed_files
        if f.endswith(LITTER_EXTENSIONS) or "__pycache__" in f.split("/")
    ]
    res.append(
        GateResult(
            "G-STATE-05",
            "G-STATE",
            "Zero binary/cache litter",
            not litter,
            "No __pycache__ or temp binary litter" if not litter else f"Litter detected: {litter}",
        )
    )

    # ===================== G-BUILD (4) =====================
    ast_ok, ast_msg, cloud_ok, cloud_msg = _check_python_ast_and_cloud_imports(ctx.target_repo_dir, ctx.changed_files)
    build_pass = ctx.build_ok and ast_ok
    res.append(
        GateResult(
            "G-BUILD-01",
            "G-BUILD",
            "Clean build / C++ compile & Python AST",
            build_pass,
            f"{ctx.build_detail or 'build ok'}; {ast_msg}" if build_pass else f"build_ok={ctx.build_ok} ({ctx.build_detail}); {ast_msg}",
        )
    )
    res.append(GateResult("G-BUILD-02", "G-BUILD", "Zero unauthorized external-API imports", cloud_ok, cloud_msg))

    torch_ok = (not c.require_zero_torch) or (not ctx.ldd_has_torch)
    res.append(
        GateResult(
            "G-BUILD-03",
            "G-BUILD",
            "Zero libtorch injection check",
            torch_ok,
            "Zero-Torch requirement satisfied" if torch_ok else "Unauthorized libtorch linkage detected",
        )
    )

    diff_has_conflicts = any(marker in ctx.diff_text for marker in ("<<<<<<<", "=======", ">>>>>>>"))
    diff_ok = bool(ctx.diff_text.strip()) and not diff_has_conflicts
    res.append(
        GateResult(
            "G-BUILD-04",
            "G-BUILD",
            "Clean diff hygiene",
            diff_ok,
            f"Valid unified diff ({len(ctx.diff_text)} B)" if diff_ok else "Empty or conflict-marked diff",
        )
    )

    # ===================== G-QUAL (5) =====================
    q1 = (
        ctx.oracle_prompts_total >= c.oracle_prompts
        and ctx.oracle_prompts_passed == ctx.oracle_prompts_total
        and ((not c.oracle_require_bit_exact) or ctx.oracle_bit_exact)
    )
    res.append(
        GateResult(
            "G-QUAL-01",
            "G-QUAL",
            "Multi-prompt greedy/logit parity oracle",
            q1,
            f"{ctx.oracle_prompts_passed}/{ctx.oracle_prompts_total} passed (bit_exact={ctx.oracle_bit_exact})",
        )
    )
    res.append(
        GateResult(
            "G-QUAL-02",
            "G-QUAL",
            "Dynamic sequence length capacity check",
            ctx.dynamic_seq_len_passed,
            "Short + long context capacity verified" if ctx.dynamic_seq_len_passed else "Long-context capacity guard failed",
        )
    )
    res.append(
        GateResult(
            "G-QUAL-03",
            "G-QUAL",
            "Batch-1 + Batch-4 parity",
            ctx.batch1_and_batch4_parity,
            "BS=1 and BS=4 parity verified" if ctx.batch1_and_batch4_parity else "Batch parity failed",
        )
    )
    res.append(
        GateResult(
            "G-QUAL-04",
            "G-QUAL",
            "Zero NaN / crash / OOM",
            ctx.zero_nan_crash_oom,
            "Zero NaN/crash/OOM across timed trials" if ctx.zero_nan_crash_oom else "Runtime NaN/crash/OOM observed",
        )
    )
    res.append(
        GateResult(
            "G-QUAL-05",
            "G-QUAL",
            "Baseline quality non-regression",
            ctx.baseline_quality_non_regression,
            "Zero quality degradation vs baseline" if ctx.baseline_quality_non_regression else "Quality regressed vs baseline",
        )
    )

    # ===================== G-PERF (5) =====================
    res.append(
        GateResult(
            "G-PERF-01",
            "G-PERF",
            "Exclusive-GPU preflight idle check",
            ctx.gpu_preflight_idle,
            "Target device confirmed idle pre-run" if ctx.gpu_preflight_idle else "Target device not idle before benchmark",
        )
    )
    p2 = ctx.paired_ab_completed and ctx.paired_ab_pairs >= 1
    res.append(
        GateResult(
            "G-PERF-02",
            "G-PERF",
            "Warmup + paired/interleaved benchmark",
            p2,
            f"Paired interleaved A/B completed ({ctx.paired_ab_pairs} pairs)" if p2 else "Paired benchmark incomplete",
        )
    )
    p3 = ctx.vram_peak_tracked and (
        c.target_vram_budget_mib is None
        or ctx.candidate_metrics.get("peak_vram_mib", 0.0) <= float(c.target_vram_budget_mib)
    )
    res.append(
        GateResult(
            "G-PERF-03",
            "G-PERF",
            "VRAM peak tracking & budget",
            p3,
            f"Peak VRAM tracked ({ctx.candidate_metrics.get('peak_vram_mib', 'n/a')} MiB)" if p3 else "VRAM untracked or over budget",
        )
    )

    l_gain = float(ctx.gains.get("L", 0.0))
    t_gain = float(ctx.gains.get("T", 0.0))
    m_gain = float(ctx.gains.get("M", 0.0))
    g_gain = float(ctx.gains.get("G", 0.0))
    min_l = 1.0 - (c.max_latency_regression_pct / 100.0)
    min_t = 1.0 - (c.max_throughput_regression_pct / 100.0)
    p4 = l_gain >= min_l and t_gain >= min_t
    res.append(
        GateResult(
            "G-PERF-04",
            "G-PERF",
            "Latency & throughput non-regression guard",
            p4,
            f"L={l_gain:.4f} (min {min_l:.4f}), T={t_gain:.4f} (min {min_t:.4f})",
        )
    )
    p5 = (g_gain >= c.min_composite_gain) or (m_gain >= c.min_memory_gain and p4)
    res.append(
        GateResult(
            "G-PERF-05",
            "G-PERF",
            "Pareto / composite gain threshold",
            p5,
            f"G={g_gain:.4f} (req>={c.min_composite_gain:.4f}), M={m_gain:.4f} (req>={c.min_memory_gain:.4f})",
        )
    )

    # ===================== G-AUDIT (5) =====================
    a1 = ctx.ledger_chain_ok and ctx.ledger_events >= 1
    res.append(
        GateResult(
            "G-AUDIT-01",
            "G-AUDIT",
            "Unbroken SHA-256 EventLedger hash chain",
            a1,
            f"EventLedger verified ({ctx.ledger_events} chained events)" if a1 else "EventLedger chain missing or broken",
        )
    )
    try:
        validate_loopback_url(ctx.llm_endpoint)
        a2, a2_msg = True, f"Local loopback endpoint verified ({ctx.llm_endpoint})"
    except Exception as exc:
        a2, a2_msg = False, str(exc)
    res.append(GateResult("G-AUDIT-02", "G-AUDIT", "Local-only endpoint proof", a2, a2_msg))

    a3 = (
        bool(ctx.builder_session_id)
        and bool(ctx.reviewer_session_id)
        and ctx.builder_session_id != ctx.reviewer_session_id
        and not ctx.reviewer_saw_builder_cot
    )
    res.append(
        GateResult(
            "G-AUDIT-03",
            "G-AUDIT",
            "Builder<->Reviewer round isolation proof",
            a3,
            f"Isolated sessions ({ctx.builder_session_id} != {ctx.reviewer_session_id}, zero CoT leak)"
            if a3
            else "Builder/Reviewer context isolation violated",
        )
    )
    res.append(
        GateResult(
            "G-AUDIT-04",
            "G-AUDIT",
            "Reproducible patch round-trip (git apply --check)",
            ctx.patch_apply_check_ok,
            "Patch passes git apply --check on clean baseline" if ctx.patch_apply_check_ok else "Patch apply check failed",
        )
    )
    res.append(
        GateResult(
            "G-AUDIT-05",
            "G-AUDIT",
            "OCI / edge deployment readiness",
            ctx.edge_oci_ready,
            "Edge deployment & OCI packaging manifest ready" if ctx.edge_oci_ready else "Edge/OCI manifest missing",
        )
    )

    assert len(res) == 24, f"Expected exactly 24 gates, got {len(res)}"
    return GateReport(results=res)
