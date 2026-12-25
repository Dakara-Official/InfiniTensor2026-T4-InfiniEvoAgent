"""Immutable frozen PlanContract (`workspace/docs/plan.json` + `docs/draft.md`).

Inspired by PolyArch/humanize Judgement Engineering: before any Builder edit is
unlocked, the evolution objective, RSIBench-Infra 3-layer scope, correctness
oracle specification, promotion criteria, and budgets are frozen and pinned by
canonical SHA-256 digest. Mechanical gate G-STATE-01 verifies immutability on
every round.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any

VALID_DEVICES = frozenset({"cuda", "metax", "ascend", "cpu"})
VALID_RSIBENCH_LAYERS = frozenset({"engine", "kernel", "build_runtime"})

LAYER_ALLOWED_PREFIXES: dict[str, tuple[str, ...]] = {
    "engine": ("python/", "csrc/config/", "csrc/engine/", "csrc/weights/", "csrc/quantization/", "csrc/runtime/", "src/"),
    "kernel": ("csrc/ops/", "csrc/kernels/", "csrc/cache/", "csrc/execution/", "csrc/layers/", "csrc/models/", "src/native/", "src/ninetoothed/", "src/linked/", "python/ninetoothed/"),
    "build_runtime": ("xmake.lua", "CMakeLists.txt", "cmake/", "edge/", "configs/", "docker/"),
}


@dataclass(frozen=True)
class PlanContract:
    contract_version: str
    run_id: str
    created_utc: str
    objective: str
    target_device: str
    target_model: str
    baseline_commit: str
    allowed_layers: tuple[str, ...]
    allowed_prefixes: tuple[str, ...]
    forbidden_prefixes: tuple[str, ...]
    oracle_prompts: int
    oracle_require_bit_exact: bool
    min_composite_gain: float
    min_memory_gain: float
    max_latency_regression_pct: float
    max_throughput_regression_pct: float
    max_rounds: int
    max_tokens_budget: int
    require_zero_torch: bool = False
    target_vram_budget_mib: int | None = None
    notes: str = ""

    def canonical_payload(self) -> dict[str, Any]:
        d = asdict(self)
        d["allowed_layers"] = list(self.allowed_layers)
        d["allowed_prefixes"] = list(self.allowed_prefixes)
        d["forbidden_prefixes"] = list(self.forbidden_prefixes)
        return d

    def canonical_json(self) -> str:
        return json.dumps(self.canonical_payload(), sort_keys=True, ensure_ascii=False, indent=2) + "\n"

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def validate(self) -> None:
        if not self.objective.strip():
            raise ValueError("PlanContract.objective must not be empty")
        if self.target_device not in VALID_DEVICES:
            raise ValueError(f"Unsupported target_device={self.target_device!r}; expected one of {sorted(VALID_DEVICES)}")
        if not self.allowed_layers:
            raise ValueError("PlanContract.allowed_layers must include at least one RSIBench-Infra layer")
        bad_layers = set(self.allowed_layers) - VALID_RSIBENCH_LAYERS
        if bad_layers:
            raise ValueError(f"Invalid RSIBench-Infra layers: {sorted(bad_layers)}")
        if self.oracle_prompts < 1:
            raise ValueError("PlanContract.oracle_prompts must be >= 1")
        if self.max_rounds < 1:
            raise ValueError("PlanContract.max_rounds must be >= 1")
        if self.max_tokens_budget < 1000:
            raise ValueError("PlanContract.max_tokens_budget must be >= 1000")

    def render_draft_md(self) -> str:
        layers_str = ", ".join(self.allowed_layers)
        prefixes_str = ", ".join(f"`{p}`" for p in self.allowed_prefixes)
        return (
            f"# Frozen Plan Contract — `{self.run_id}`\n\n"
            f"- **Contract SHA-256**: `{self.sha256()}`\n"
            f"- **Created (UTC)**: `{self.created_utc}`\n"
            f"- **Objective**: {self.objective}\n"
            f"- **Target Device / Model**: `{self.target_device}` / `{self.target_model}`\n"
            f"- **Baseline Commit**: `{self.baseline_commit}`\n"
            f"- **RSIBench-Infra Layers**: `{layers_str}`\n"
            f"- **Allowed Path Prefixes**: {prefixes_str}\n"
            f"- **Forbidden Prefixes**: {', '.join(f'`{p}`' for p in self.forbidden_prefixes)}\n"
            f"- **Quality Oracle**: `{self.oracle_prompts}` prompts, `bit_exact={self.oracle_require_bit_exact}`\n"
            f"- **Promotion Criteria**: `G >= {self.min_composite_gain:.4f}` (or `M >= {self.min_memory_gain:.4f}`), "
            f"latency regression `<= {self.max_latency_regression_pct:.2f}%`, "
            f"throughput regression `<= {self.max_throughput_regression_pct:.2f}%`\n"
            f"- **Budgets**: `max_rounds={self.max_rounds}`, `max_tokens={self.max_tokens_budget}`\n"
        )


def default_prefixes_for_layers(layers: tuple[str, ...]) -> tuple[str, ...]:
    merged: list[str] = []
    for layer in layers:
        for pref in LAYER_ALLOWED_PREFIXES.get(layer, ()):
            if pref not in merged:
                merged.append(pref)
    return tuple(merged)


def create_plan_contract(
    *,
    run_id: str,
    objective: str,
    target_device: str,
    target_model: str,
    baseline_commit: str,
    allowed_layers: tuple[str, ...] = ("engine", "kernel", "build_runtime"),
    allowed_prefixes: tuple[str, ...] | None = None,
    forbidden_prefixes: tuple[str, ...] = (".git/", "tests/", "scripts/verify", "HONOR_CODE.md"),
    oracle_prompts: int = 9,
    oracle_require_bit_exact: bool = True,
    min_composite_gain: float = 1.015,
    min_memory_gain: float = 1.05,
    max_latency_regression_pct: float = 1.5,
    max_throughput_regression_pct: float = 1.5,
    max_rounds: int = 6,
    max_tokens_budget: int = 250_000,
    require_zero_torch: bool = False,
    target_vram_budget_mib: int | None = None,
    notes: str = "",
) -> PlanContract:
    prefixes = allowed_prefixes if allowed_prefixes is not None else default_prefixes_for_layers(allowed_layers)
    contract = PlanContract(
        contract_version="5.0",
        run_id=run_id,
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        objective=objective,
        target_device=target_device,
        target_model=target_model,
        baseline_commit=baseline_commit,
        allowed_layers=tuple(allowed_layers),
        allowed_prefixes=tuple(prefixes),
        forbidden_prefixes=tuple(forbidden_prefixes),
        oracle_prompts=oracle_prompts,
        oracle_require_bit_exact=oracle_require_bit_exact,
        min_composite_gain=min_composite_gain,
        min_memory_gain=min_memory_gain,
        max_latency_regression_pct=max_latency_regression_pct,
        max_throughput_regression_pct=max_throughput_regression_pct,
        max_rounds=max_rounds,
        max_tokens_budget=max_tokens_budget,
        require_zero_torch=require_zero_torch,
        target_vram_budget_mib=target_vram_budget_mib,
        notes=notes,
    )
    contract.validate()
    return contract


def freeze_contract(workspace_dir: str | pathlib.Path, contract: PlanContract) -> dict[str, str]:
    """Write immutable `docs/plan.json`, `docs/draft.md`, and `docs/plan.sha256`."""
    contract.validate()
    docs_dir = pathlib.Path(workspace_dir) / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    plan_path = docs_dir / "plan.json"
    draft_path = docs_dir / "draft.md"
    sha_path = docs_dir / "plan.sha256"

    digest = contract.sha256()
    plan_path.write_text(contract.canonical_json(), encoding="utf-8", newline="\n")
    draft_path.write_text(contract.render_draft_md(), encoding="utf-8", newline="\n")
    sha_path.write_text(f"{digest}  plan.json\n", encoding="utf-8", newline="\n")
    return {
        "plan_path": str(plan_path),
        "draft_path": str(draft_path),
        "sha_path": str(sha_path),
        "sha256": digest,
    }


def load_contract(plan_path: str | pathlib.Path) -> PlanContract:
    data = json.loads(pathlib.Path(plan_path).read_text(encoding="utf-8"))
    contract = PlanContract(
        contract_version=str(data["contract_version"]),
        run_id=str(data["run_id"]),
        created_utc=str(data["created_utc"]),
        objective=str(data["objective"]),
        target_device=str(data["target_device"]),
        target_model=str(data["target_model"]),
        baseline_commit=str(data["baseline_commit"]),
        allowed_layers=tuple(data["allowed_layers"]),
        allowed_prefixes=tuple(data["allowed_prefixes"]),
        forbidden_prefixes=tuple(data["forbidden_prefixes"]),
        oracle_prompts=int(data["oracle_prompts"]),
        oracle_require_bit_exact=bool(data["oracle_require_bit_exact"]),
        min_composite_gain=float(data["min_composite_gain"]),
        min_memory_gain=float(data["min_memory_gain"]),
        max_latency_regression_pct=float(data["max_latency_regression_pct"]),
        max_throughput_regression_pct=float(data["max_throughput_regression_pct"]),
        max_rounds=int(data["max_rounds"]),
        max_tokens_budget=int(data["max_tokens_budget"]),
        require_zero_torch=bool(data.get("require_zero_torch", False)),
        target_vram_budget_mib=data.get("target_vram_budget_mib"),
        notes=str(data.get("notes", "")),
    )
    contract.validate()
    return contract


def verify_contract_integrity(workspace_dir: str | pathlib.Path, expected_sha256: str) -> tuple[bool, str]:
    """Check that frozen `docs/plan.json` and `docs/plan.sha256` have not drifted."""
    docs_dir = pathlib.Path(workspace_dir) / "docs"
    plan_path = docs_dir / "plan.json"
    sha_path = docs_dir / "plan.sha256"
    if not plan_path.is_file() or not sha_path.is_file():
        return False, "Missing frozen plan.json or plan.sha256"
    actual_bytes_sha = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    pinned_line = sha_path.read_text(encoding="utf-8").strip().split()[0]
    try:
        loaded = load_contract(plan_path)
    except Exception as exc:
        return False, f"Invalid plan.json schema: {exc}"
    if actual_bytes_sha != expected_sha256 or pinned_line != expected_sha256 or loaded.sha256() != expected_sha256:
        return (
            False,
            f"Contract SHA mismatch: expected={expected_sha256[:12]} file={actual_bytes_sha[:12]} pin={pinned_line[:12]}",
        )
    return True, f"Frozen contract intact ({expected_sha256[:12]})"
