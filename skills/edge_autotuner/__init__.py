"""Stage-3 Edge Autotuner & Multi-Device VRAM Conformance modular skill package."""
from .autotuner import recommend_edge_dispatch, run_autotuner_cli, synthesize_edge_profiles
from .conformance import (
    EDGE_VRAM_TIERS_MIB,
    ConformanceCheck,
    EdgeProfileSpec,
    default_repo_conformance_profiles,
    evaluate_edge_conformance,
    render_conformance_markdown,
)

__all__ = [
    "ConformanceCheck",
    "EDGE_VRAM_TIERS_MIB",
    "EdgeProfileSpec",
    "default_repo_conformance_profiles",
    "evaluate_edge_conformance",
    "recommend_edge_dispatch",
    "render_conformance_markdown",
    "run_autotuner_cli",
    "synthesize_edge_profiles",
]
