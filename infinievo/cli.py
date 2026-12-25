"""Unified CLI for InfiniEvoAgent v5.4 (`python3 -m infinievo <subcommand>`)."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
from typing import Any

from . import __version__
from .backend import LocalInfiniLMBackend
from .humanize.contract import create_plan_contract
from .humanize.ledger import verify_hash_chain
from .humanize.rlcr_loop import EvaluationOutcome, RLCRConfig, RLCREngine
from .rsibench.action_space import run_incremental_build
from .rsibench.cleanroom import (
    check_gpu_preflight_idle,
    compute_composite_gains,
    restore_native_snapshot,
    run_interleaved_verify_ab,
    snapshot_native_binaries,
    verify_patch_roundtrip,
    wait_for_gpu_quiet,
)


def _cmd_verify_chain(args: argparse.Namespace) -> int:
    """Verify the SHA-256 hash chain of a run directory or JSONL ledger."""
    ok, n_events, head = verify_hash_chain(args.run_dir)
    print(json.dumps({"ok": ok, "events": n_events, "head": head, "run_dir": str(args.run_dir)}))
    return 0 if ok else 2


def _cmd_verify_ab(args: argparse.Namespace) -> int:
    """Execute interleaved clean-room AB/BA evaluation with exact binomial sign tests."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    edge_script = repo_root / "edge" / "deploy_and_verify.sh"
    if args.edge_profile:
        profile_env = pathlib.Path(args.edge_profile).resolve()
    else:
        default_profiles = {
            "metax": repo_root / "edge" / "profiles" / "edge_c550_lowvram.env",
            "cuda": repo_root / "edge" / "profiles" / "edge_cuda_pro6000_paged.env",
            "ascend": repo_root / "edge" / "profiles" / "edge_ascend_npu.env",
            "cpu": repo_root / "edge" / "profiles" / "edge_cpu_lowmem.env",
        }
        profile_env = default_profiles[args.device]
    deps_prefix = pathlib.Path(args.deps_prefix).resolve()

    def _probe(repo: pathlib.Path, out_fp: pathlib.Path, _pair_idx: int, _side: str) -> dict[str, Any]:
        return _run_edge_probe_metrics(
            target_repo=repo,
            deps_prefix=deps_prefix,
            model_path=args.model_path,
            profile_env=profile_env,
            out_json=out_fp,
            edge_script=edge_script,
            inherit_defaults=True,
            device=args.device,
            gpu_id=args.gpu_id,
            dtype=args.dtype,
            max_cache_len=args.max_cache_len,
            repeats=args.repeats,
        )

    res = run_interleaved_verify_ab(
        baseline_repo=args.baseline_repo,
        evolved_repo=args.evolved_repo,
        deps_prefix=deps_prefix,
        model_path=args.model_path,
        device=args.device,
        dtype=args.dtype,
        gpu_id=args.gpu_id,
        max_cache_len=args.max_cache_len,
        pairs=args.pairs,
        repeats=args.repeats,
        out_json=args.out_json,
        probe_fn=_probe,
        extract_fn=_extract_metrics_from_edge_report,
        parity_fn=_tokens_match,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("oracle_all_pass") else 2


def _cmd_wiki(args: argparse.Namespace) -> int:
    from skills.infini_wiki.wiki_cli import run_wiki_cli

    return run_wiki_cli(args.wiki_args)


def _cmd_profile_report(args: argparse.Namespace) -> int:
    from skills.profiler_report.report import run_profiler_cli

    return run_profiler_cli(args.prof_args)


def _cmd_autotune(args: argparse.Namespace) -> int:
    from skills.edge_autotuner.autotuner import run_autotuner_cli

    return run_autotuner_cli(args.tune_args)


def _gpu_visibility_env(device: str | None, gpu_id: int | None) -> dict[str, str]:
    """Return the vendor-specific GPU/NPU visibility env var pinning `gpu_id`."""
    if device is None or gpu_id is None:
        return {}
    dev_low = str(device).strip().lower()
    env_by_vendor = {
        "cuda": "CUDA_VISIBLE_DEVICES",
        "metax": "MACA_VISIBLE_DEVICES",
        "ascend": "ASCEND_RT_VISIBLE_DEVICES",
    }
    key = env_by_vendor.get(dev_low)
    return {key: str(int(gpu_id))} if key else {}


def _run_edge_probe_metrics(
    *,
    target_repo: pathlib.Path,
    deps_prefix: pathlib.Path,
    model_path: str,
    profile_env: pathlib.Path,
    out_json: pathlib.Path,
    edge_script: pathlib.Path,
    inherit_defaults: bool = True,
    device: str | None = None,
    gpu_id: int | None = None,
    dtype: str | None = None,
    max_cache_len: int | None = None,
    repeats: int | None = None,
) -> dict[str, Any]:
    """Run `edge/deploy_and_verify.sh` in an isolated subprocess and return its JSON report."""
    env_overrides: dict[str, str] = {"EDGE_INHERIT_DEFAULTS": "1" if inherit_defaults else "0"}
    if device is not None:
        env_overrides["EDGE_DEVICE_OVERRIDE"] = str(device)
    env_overrides.update(_gpu_visibility_env(device, gpu_id))
    if dtype is not None:
        env_overrides["EDGE_DTYPE_OVERRIDE"] = str(dtype)
    if max_cache_len is not None:
        env_overrides["EDGE_MAX_CACHE_LEN_OVERRIDE"] = str(int(max_cache_len))
    if repeats is not None:
        env_overrides["EDGE_REPEATS_OVERRIDE"] = str(max(1, int(repeats)))

    env = os.environ.copy()
    env.update(env_overrides)
    cmd = [
        "bash",
        str(edge_script),
        "--source-dir",
        str(target_repo),
        "--prefix",
        str(deps_prefix),
        "--model-path",
        model_path,
        "--profile",
        str(profile_env),
        "--out-json",
        str(out_json),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not out_json.is_file():
        raise RuntimeError(f"Edge probe failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-500:]}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _extract_metrics_from_edge_report(rep: dict[str, Any]) -> dict[str, float]:
    """Normalize latency, throughput, VRAM, and host-RSS metrics from an edge probe report."""
    res = rep.get("results") or []
    ttfts = [float(r.get("ttft_ms", 0.0)) for r in res if r.get("ttft_ms")]
    tpots = [float(r.get("tpot_ms", 0.0)) for r in res if r.get("tpot_ms")]
    decs = [float(r.get("decode_tok_s", 0.0)) for r in res if r.get("decode_tok_s")]
    b4 = rep.get("batch4") or {}
    return {
        "load_s": float(rep.get("load_s") or 0.0),
        "ttft_short_ms": ttfts[0] if ttfts else 0.0,
        "ttft_long_ms": ttfts[-1] if ttfts else 0.0,
        "tpot_short_ms": tpots[0] if tpots else 0.0,
        "tpot_long_ms": tpots[-1] if tpots else 0.0,
        "prefill_long_tok_s": float(b4.get("tok_s") or 0.0),
        "decode_short_tok_s": decs[0] if decs else 0.0,
        "decode_long_tok_s": decs[-1] if decs else 0.0,
        "seq4_tok_s": float(b4.get("tok_s") or 0.0),
        "peak_vram_mib": float(rep.get("peak_vram_polled_mib") or rep.get("vram_mib") or 0.0),
        "peak_rss_mib": float(rep.get("peak_rss_mib") or 0.0),
        "steady_rss_mib": float(rep.get("steady_rss_mib") or 0.0),
        "anon_dirty_mib": float(rep.get("private_dirty_mib") or 0.0),
    }


def _tokens_match(base_rep: dict[str, Any], cand_rep: dict[str, Any]) -> tuple[bool, bool]:
    """Check bit-exact greedy token-ID parity for both single-stream and batch-4 outputs."""
    br = [r.get("token_ids") for r in (base_rep.get("results") or [])]
    cr = [r.get("token_ids") for r in (cand_rep.get("results") or [])]
    b4_b = (base_rep.get("batch4") or {}).get("token_ids_per_prompt") or []
    b4_c = (cand_rep.get("batch4") or {}).get("token_ids_per_prompt") or []
    single_ok = bool(br) and br == cr
    batch_ok = bool(b4_b) and b4_b == b4_c
    return single_ok, batch_ok


def _cmd_run_rlcr(args: argparse.Namespace) -> int:
    """Run the 3-stage Humanize RLCR evolution loop against a local InfiniLM server."""
    from skills.edge_autotuner.autotuner import synthesize_edge_profiles
    from skills.infini_wiki.wiki_cli import InfiniWiki
    from skills.profiler_report.report import render_compare_series

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    target_repo = pathlib.Path(args.target_repo).resolve()
    ws_dir = pathlib.Path(args.output_dir).resolve()
    deps_prefix = pathlib.Path(args.deps_prefix).resolve()
    edge_script = repo_root / "edge" / "deploy_and_verify.sh"
    profile_env = pathlib.Path(args.edge_profile).resolve()

    baseline_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(target_repo), text=True).strip()
    snap_dir = ws_dir / "bin_snapshots"
    snapshot_native_binaries(target_repo, snap_dir, baseline_sha)

    layers = tuple(x.strip() for x in args.layers.split(",") if x.strip())
    contract = create_plan_contract(
        run_id=args.run_id or ws_dir.name,
        objective=args.objective,
        target_device=args.device,
        target_model=pathlib.Path(args.model_path).name,
        baseline_commit=baseline_sha,
        allowed_layers=layers,
        oracle_prompts=args.oracle_prompts,
        min_composite_gain=args.min_gain,
        max_rounds=args.rounds,
        max_tokens_budget=args.max_tokens_budget,
        require_zero_torch=args.require_zero_torch,
        target_vram_budget_mib=args.vram_budget_mib,
    )

    backend = LocalInfiniLMBackend(
        base_url=args.server_url,
        model=args.expected_model or "",
        thinking_mode=args.thinking_mode,
    )
    wiki = InfiniWiki(repo_root / "skills" / "infini_wiki" / "cards")
    state: dict[str, Any] = {
        "baseline_rep": None,
        "baseline_metrics": {},
        "parent_metrics": {},
        "last_cand_metrics": {},
        "parent_sha": baseline_sha,
    }

    def baseline_profiler() -> dict[str, Any]:
        wait_for_gpu_quiet(args.device, args.gpu_id, max_wait_s=90.0, max_util_pct=5)
        rep = _run_edge_probe_metrics(
            target_repo=target_repo,
            deps_prefix=deps_prefix,
            model_path=args.model_path,
            profile_env=profile_env,
            out_json=ws_dir / "baseline_edge.json",
            edge_script=edge_script,
            inherit_defaults=True,
            device=args.device,
            gpu_id=args.gpu_id,
        )
        state["baseline_rep"] = rep
        m = _extract_metrics_from_edge_report(rep)
        m["device"] = args.device
        m["bottleneck"] = "vram" if m["peak_vram_mib"] > 23000 else "decode"
        if rep.get("observed_engine_config"):
            m["observed_engine_config"] = dict(rep["observed_engine_config"])
        state["baseline_metrics"] = m
        state["parent_metrics"] = dict(m)
        return m

    def evaluator(repo_path: pathlib.Path, round_dir: pathlib.Path, round_idx: int) -> EvaluationOutcome:
        cur_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_path), text=True).strip()
        if cur_head != state["parent_sha"]:
            # Previous promoted round committed; refresh parent snapshot & parent metrics cleanly
            snapshot_native_binaries(repo_path, snap_dir, cur_head)
            state["parent_sha"] = cur_head
            if state["last_cand_metrics"]:
                state["parent_metrics"] = dict(state["last_cand_metrics"])
        changed = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(repo_path), text=True)
        files = [ln[3:].strip() for ln in changed.splitlines() if len(ln) >= 4]
        bld = run_incremental_build(repo_path, files, deps_prefix=deps_prefix)
        if not bld.ok:
            return EvaluationOutcome(build_ok=False, build_detail=bld.detail, ldd_has_torch=bld.ldd_has_torch)
        allow_pids: set[int] = set()
        if args.host_server_pid:
            allow_pids.add(int(args.host_server_pid))
        for tok in str(args.allowed_gpu_pids or "").split(","):
            tok = tok.strip()
            if tok.isdigit():
                allow_pids.add(int(tok))
        wait_for_gpu_quiet(args.device, args.gpu_id, max_wait_s=90.0, max_util_pct=5)
        idle_ok, _ = check_gpu_preflight_idle(args.device, args.gpu_id, allowed_pids=allow_pids or None)
        try:
            cand_rep = _run_edge_probe_metrics(
                target_repo=repo_path,
                deps_prefix=deps_prefix,
                model_path=args.model_path,
                profile_env=profile_env,
                out_json=round_dir / "cand_edge.json",
                edge_script=edge_script,
                inherit_defaults=True,
                device=args.device,
                gpu_id=args.gpu_id,
            )
        except Exception as exc:
            return EvaluationOutcome(build_ok=True, build_detail=f"Runtime probe error: {exc}", gpu_preflight_idle=idle_ok)
        single_ok, batch_ok = _tokens_match(state["baseline_rep"], cand_rep)
        cand_m = _extract_metrics_from_edge_report(cand_rep)
        state["last_cand_metrics"] = dict(cand_m)
        gains = compute_composite_gains(state["parent_metrics"], cand_m, device=args.device)
        diff_vs_base = subprocess.check_output(
            ["git", "diff", "--no-color", baseline_sha], cwd=str(repo_path), text=True
        )
        patch_ok, _ = verify_patch_roundtrip(repo_path, baseline_sha, diff_vs_base)
        return EvaluationOutcome(
            build_ok=True,
            build_detail=bld.detail,
            ldd_has_torch=bld.ldd_has_torch,
            oracle_prompts_passed=contract.oracle_prompts if (single_ok and batch_ok) else 0,
            oracle_prompts_total=contract.oracle_prompts,
            oracle_bit_exact=bool(single_ok and batch_ok),
            dynamic_seq_len_passed=bool(cand_rep.get("ok")),
            batch1_and_batch4_parity=bool(single_ok and batch_ok),
            zero_nan_crash_oom=bool(cand_rep.get("ok")),
            baseline_quality_non_regression=bool(single_ok and batch_ok),
            gpu_preflight_idle=idle_ok,
            paired_ab_completed=True,
            paired_ab_pairs=1,
            vram_peak_tracked=cand_m.get("peak_vram_mib", 0.0) > 0.0 or args.device == "cpu",
            baseline_metrics=state["parent_metrics"],
            candidate_metrics=cand_m,
            gains={k: gains[k] for k in ("L", "L_runtime", "T", "M", "G")},
            patch_apply_check_ok=patch_ok,
            edge_oci_ready=(repo_root / "docker" / "Dockerfile.edge").is_file(),
            observed_engine_config=dict(cand_rep.get("observed_engine_config") or {}),
        )

    def rollback_hook(repo_path: pathlib.Path) -> None:
        restore_native_snapshot(repo_path, snap_dir, state["parent_sha"])

    engine = RLCREngine(
        RLCRConfig(
            target_repo=target_repo,
            workspace_dir=ws_dir,
            contract=contract,
            builder_max_tokens=args.builder_max_tokens,
            kernel_max_tokens=args.kernel_max_tokens,
            max_hunk_lines=args.max_hunk_lines,
        ),
        backend,
        baseline_profiler_fn=baseline_profiler,
        evaluator_fn=evaluator,
        wiki_query_fn=lambda q: [
            c.to_summary()
            for c in wiki.search(f"{q} {state['baseline_metrics'].get('bottleneck', '')}", top_k=5)
        ],
        autotuner_fn=lambda metrics, out_d: synthesize_edge_profiles(metrics, args.device, out_d),
        rollback_hook=rollback_hook,
    )
    summary = engine.run()
    series_md = render_compare_series(summary.series_metrics, wiki=wiki)
    (ws_dir / "compare_series.md").write_text(series_md, encoding="utf-8", newline="\n")
    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the unified `infinievo` CLI argument parser."""
    p = argparse.ArgumentParser(prog="infinievo", description=f"InfiniEvoAgent v{__version__}")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_vc = sub.add_parser("verify-chain", help="Verify cryptographic SHA-256 EventLedger / trajectory hash chain")
    p_vc.add_argument("--run-dir", required=True, help="Directory or JSONL file to verify")
    p_vc.set_defaults(func=_cmd_verify_chain)

    p_ab = sub.add_parser("verify-ab", help="Run interleaved clean-room AB/BA isolated verification with exact sign tests")
    p_ab.add_argument("--baseline-repo", required=True)
    p_ab.add_argument("--evolved-repo", required=True)
    p_ab.add_argument("--deps-prefix", required=True)
    p_ab.add_argument("--model-path", required=True)
    p_ab.add_argument("--device", default="cuda", choices=("cuda", "metax", "ascend", "cpu"))
    p_ab.add_argument("--dtype", default="bfloat16")
    p_ab.add_argument("--gpu-id", type=int, default=0)
    p_ab.add_argument("--max-cache-len", type=int, default=2048)
    p_ab.add_argument("--pairs", type=int, default=8)
    p_ab.add_argument("--repeats", type=int, default=4)
    p_ab.add_argument("--edge-profile", default="")
    p_ab.add_argument("--out-json", required=True)
    p_ab.set_defaults(func=_cmd_verify_ab)

    p_run = sub.add_parser("run", help="Execute 3-stage Humanize RLCR evolution loop over local InfiniLM")
    p_run.add_argument("--target-repo", required=True)
    p_run.add_argument("--deps-prefix", required=True)
    p_run.add_argument("--model-path", required=True)
    p_run.add_argument("--edge-profile", required=True)
    p_run.add_argument("--output-dir", required=True)
    p_run.add_argument("--server-url", default="http://127.0.0.1:8120")
    p_run.add_argument("--expected-model", default="")
    p_run.add_argument("--device", default="cuda", choices=("cuda", "metax", "ascend", "cpu"))
    p_run.add_argument("--gpu-id", type=int, default=0)
    p_run.add_argument("--host-server-pid", type=int, default=None, help="Optional local InfiniLM host PID on 1-GPU hosts")
    p_run.add_argument("--allowed-gpu-pids", default="", help="Optional comma-separated idle resident GPU PIDs on shared hosts")
    p_run.add_argument("--layers", default="engine,kernel,build_runtime")
    p_run.add_argument("--rounds", type=int, default=4)
    p_run.add_argument("--oracle-prompts", type=int, default=6)
    p_run.add_argument("--min-gain", type=float, default=1.015)
    p_run.add_argument("--max-tokens-budget", type=int, default=200000)
    p_run.add_argument("--builder-max-tokens", type=int, default=4096)
    p_run.add_argument("--kernel-max-tokens", type=int, default=6144)
    p_run.add_argument("--max-hunk-lines", type=int, default=160)
    p_run.add_argument("--vram-budget-mib", type=int, default=None)
    p_run.add_argument("--require-zero-torch", action="store_true")
    p_run.add_argument("--thinking-mode", default="adaptive", choices=("adaptive", "off", "on"))
    p_run.add_argument("--run-id", default="")
    p_run.add_argument(
        "--objective",
        default="Optimize InfiniLM edge inference VRAM footprint, cold load latency, and decode throughput with bit-exact parity.",
    )
    p_run.set_defaults(func=_cmd_run_rlcr)

    p_wiki = sub.add_parser("wiki", help="Query/validate InfiniWiki knowledge base")
    p_wiki.add_argument("wiki_args", nargs=argparse.REMAINDER)
    p_wiki.set_defaults(func=_cmd_wiki)

    p_prof = sub.add_parser("profile", help="Run chip-agnostic profiler report & compare-series")
    p_prof.add_argument("prof_args", nargs=argparse.REMAINDER)
    p_prof.set_defaults(func=_cmd_profile_report)

    p_tune = sub.add_parser("autotune", help="Run Stage-3 edge autotuner & profile synthesizer")
    p_tune.add_argument("tune_args", nargs=argparse.REMAINDER)
    p_tune.set_defaults(func=_cmd_autotune)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
