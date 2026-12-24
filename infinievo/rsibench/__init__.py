"""RSIBench-Infra Full-Stack Optimization Protocol (3-Layer Action Space + Clean-Room A/B)."""
from .action_space import BuildResult, classify_rsibench_layer, run_incremental_build
from .cleanroom import (
    DEFAULT_ORACLE_PROMPTS,
    check_gpu_preflight_idle,
    compute_composite_gains,
    exact_sign_test_pvalues,
    restore_native_snapshot,
    snapshot_native_binaries,
    verify_patch_roundtrip,
)
from .pareto_archive import ArchiveEntry, ParetoArchive, RSIBENCH_LAYERS, dominates

__all__ = [
    "ArchiveEntry",
    "BuildResult",
    "DEFAULT_ORACLE_PROMPTS",
    "ParetoArchive",
    "RSIBENCH_LAYERS",
    "check_gpu_preflight_idle",
    "classify_rsibench_layer",
    "compute_composite_gains",
    "dominates",
    "exact_sign_test_pvalues",
    "restore_native_snapshot",
    "run_incremental_build",
    "snapshot_native_binaries",
    "verify_patch_roundtrip",
]
