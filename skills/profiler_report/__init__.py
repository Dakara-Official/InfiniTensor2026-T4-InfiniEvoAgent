"""Chip-agnostic Profiler Report skill package (modeled on NVlabs/kda ncu-report-skill)."""
from .adapters import (
    ADAPTER_REGISTRY,
    ProfileSnapshot,
    detect_best_adapter,
    parse_infini_ops_trace,
    profile_with_adapter,
)
from .report import (
    auto_link_wiki_cards,
    generate_profiler_report,
    render_compare_series,
    run_profiler_cli,
)

__all__ = [
    "ADAPTER_REGISTRY",
    "ProfileSnapshot",
    "auto_link_wiki_cards",
    "detect_best_adapter",
    "generate_profiler_report",
    "parse_infini_ops_trace",
    "profile_with_adapter",
    "render_compare_series",
    "run_profiler_cli",
]
