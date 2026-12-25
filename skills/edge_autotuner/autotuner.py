"""Stage-3 automated shape/batch/VRAM-budget dispatcher & edge profile synthesizer."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

VRAM_TIERS_MIB = (12288, 16384, 24576, 49152, 65536, 98304)


def recommend_edge_dispatch(
    measured_metrics: dict[str, Any],
    device: str,
    vram_budget_mib: int,
) -> dict[str, Any]:
    """Compute a safe cache type, max_cache_len, dtype, and attention backend for a VRAM budget."""
    peak_vram = float(measured_metrics.get("peak_vram_mib") or 0.0)
    dev = device.lower()
    if dev == "cpu":
        return {
            "device": "cpu",
            "dtype": "float32",
            "cache_type": "static",
            "attn_backend": "default",
            "max_cache_len": 1024,
            "max_batch_size": 1,
            "enable_graph": 0,
            "vram_budget_mib": 0,
            "fits_budget": True,
        }

    attn = "flash-attn" if dev in ("cuda", "metax") else "default"
    if vram_budget_mib <= 12288:
        cache_type, max_cache, max_bs, dtype = "paged", 1024, 1, "w4a16"
    elif vram_budget_mib <= 16384:
        cache_type, max_cache, max_bs, dtype = "static", 1024, 2, "float16"
    elif vram_budget_mib <= 24576:
        cache_type, max_cache, max_bs, dtype = "paged", 2048, 4, "bfloat16"
    else:
        cache_type, max_cache, max_bs, dtype = "paged", 4096, 16, "bfloat16"

    return {
        "device": dev,
        "dtype": dtype,
        "cache_type": cache_type,
        "attn_backend": attn,
        "max_cache_len": max_cache,
        "max_batch_size": max_bs,
        "enable_graph": 1 if dev in ("cuda", "metax") else 0,
        "vram_budget_mib": vram_budget_mib,
        "measured_peak_vram_mib": peak_vram,
        "fits_budget": (peak_vram <= float(vram_budget_mib)) if peak_vram > 0 else True,
    }


def synthesize_edge_profiles(
    measured_metrics: dict[str, Any],
    device: str,
    out_dir: str | pathlib.Path,
) -> dict[str, Any]:
    """Emit `dispatch_plan.json` and deployable `.env` profiles into `out_dir`."""
    dst = pathlib.Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    dev = device.lower()
    tiers = (0,) if dev == "cpu" else (12288, 16384, 24576, 65536)
    plans: dict[str, dict[str, Any]] = {}
    emitted_files: list[str] = []

    for tier in tiers:
        label = "cpu_lowmem" if dev == "cpu" else f"{dev}_{tier // 1024}gb"
        rec = recommend_edge_dispatch(measured_metrics, dev, tier)
        plans[label] = rec
        env_path = dst / f"edge_{label}.env"
        env_txt = (
            f"# Synthesized by InfiniEvoAgent v5.3 Stage-3 Edge Autotuner ({label})\n"
            f"EDGE_DEVICE={rec['device']}\n"
            f"EDGE_DTYPE={rec['dtype']}\n"
            f"EDGE_CACHE_TYPE={rec['cache_type']}\n"
            f"EDGE_ATTN_BACKEND={rec['attn_backend']}\n"
            f"EDGE_MAX_CACHE_LEN={rec['max_cache_len']}\n"
            f"EDGE_MAX_TOKENS=64\n"
            f"EDGE_ENABLE_GRAPH={rec['enable_graph']}\n"
            f"EDGE_OMP_THREADS=8\n"
        )
        env_path.write_text(env_txt, encoding="utf-8", newline="\n")
        emitted_files.append(env_path.name)

    plan_path = dst / "dispatch_plan.json"
    summary = {"device": dev, "plans": plans, "emitted_profiles": emitted_files}
    plan_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return summary


def run_autotuner_cli(argv: list[str] | None = None) -> int:
    eff_argv = list(sys.argv[1:]) if argv is None else list(argv)
    if eff_argv and eff_argv[0] == "conformance":
        from .conformance import (
            default_repo_conformance_profiles,
            evaluate_edge_conformance,
            render_conformance_markdown,
        )

        pc = argparse.ArgumentParser(prog="edge-autotuner conformance")
        pc.add_argument("--repo-root", default=str(pathlib.Path(__file__).resolve().parent.parent.parent))
        pc.add_argument("--out-dir", default="")
        pc.add_argument("--margin-pct", type=float, default=5.0)
        pc.add_argument("--min-kv-tokens", type=int, default=2048)
        pc.add_argument("--require-zero-torch", action="store_true")
        cargs = pc.parse_args(eff_argv[1:])
        rep = evaluate_edge_conformance(
            default_repo_conformance_profiles(cargs.repo_root),
            safety_margin_pct=cargs.margin_pct,
            min_kv_tokens=cargs.min_kv_tokens,
            require_zero_torch=cargs.require_zero_torch,
        )
        if cargs.out_dir:
            od = pathlib.Path(cargs.out_dir)
            od.mkdir(parents=True, exist_ok=True)
            (od / "conformance_report.json").write_text(
                json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
            )
            (od / "conformance_report.md").write_text(
                render_conformance_markdown(rep), encoding="utf-8", newline="\n"
            )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    p = argparse.ArgumentParser(prog="edge-autotuner", description="Stage-3 Edge Autotuner CLI")
    p.add_argument("--metrics", required=True, help="JSON file containing measured metrics")
    p.add_argument("--device", default="cuda", choices=("cuda", "metax", "ascend", "cpu"))
    p.add_argument("--out-dir", required=True, help="Directory for synthesized .env profiles and dispatch_plan.json")
    args = p.parse_args(eff_argv)
    raw = json.loads(pathlib.Path(args.metrics).read_text(encoding="utf-8"))
    metrics = raw.get("evolved_median") or raw.get("metrics") or raw
    res = synthesize_edge_profiles(metrics, args.device, args.out_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    return run_autotuner_cli()


if __name__ == "__main__":
    raise SystemExit(main())
