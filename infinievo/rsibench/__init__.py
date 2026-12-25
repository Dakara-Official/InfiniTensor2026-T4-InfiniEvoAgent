"""RSIBench-Infra Full-Stack Optimization Protocol (3-Layer Action Space + Clean-Room A/B)."""
from .action_space import (
    LAYER_ALLOWED_PREFIXES,
    VALID_RSIBENCH_LAYERS,
    BuildResult,
    classify_rsibench_layer,
    run_incremental_build,
)
from .cleanroom import (
    DEFAULT_ORACLE_PROMPTS,
    check_gpu_preflight_idle,
    compute_composite_gains,
    exact_sign_test_pvalues,
    restore_native_snapshot,
    run_interleaved_verify_ab,
    snapshot_native_binaries,
    verify_patch_roundtrip,
)
from .pareto_archive import ArchiveEntry, ParetoArchive, RSIBENCH_LAYERS, dominates

__all__ = [
    "ArchiveEntry",
    "BuildResult",
    "DEFAULT_ORACLE_PROMPTS",
    "LAYER_ALLOWED_PREFIXES",
    "ParetoArchive",
    "RSIBENCH_LAYERS",
    "VALID_RSIBENCH_LAYERS",
    "check_gpu_preflight_idle",
    "classify_rsibench_layer",
    "compute_composite_gains",
    "dominates",
    "exact_sign_test_pvalues",
    "restore_native_snapshot",
    "run_incremental_build",
    "run_interleaved_verify_ab",
    "snapshot_native_binaries",
    "verify_patch_roundtrip",
]
