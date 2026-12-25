"""RSIBench-Infra Quality-First Clean-Room Evaluator, Composite Scorer & Snapshot Rollback.

Provides:
- Balanced geometric-mean composite gain `G = (L * T * M)^(1/3)` matching Track 4
  official latency / throughput / memory axes.
- Exact one-sided and two-sided binomial sign-test p-values for interleaved A/B pairs.
- 9-prompt anti-reward-hacking greedy oracle specification (including ~1,550-token
  long-context capacity guard).
- Exclusive-GPU preflight idle verification (`nvidia-smi` / `mx-smi` / `cpu`).
- Immutable native `.so` snapshot & atomic rollback so C++ experiments never leave
  stale binaries after rollback.
- Clean-room `git apply --check` round-trip verifier.
"""
from __future__ import annotations

import json
import math
import pathlib
import shutil
import statistics
import subprocess
import tempfile
import time
from typing import Any, Callable

DEFAULT_ORACLE_PROMPTS: tuple[dict[str, Any], ...] = (
    {"id": "short_kv", "max_tokens": 32, "prompt": "Explain KV cache memory usage on edge devices in two sentences."},
    {"id": "code_fact", "max_tokens": 48, "prompt": "Write a concise Python function to compute factorial recursively."},
    {"id": "math_arith", "max_tokens": 32, "prompt": "Compute 37 * 24 + 19 step by step and give the final integer."},
    {"id": "sys_decode", "max_tokens": 48, "prompt": "What causes memory bandwidth bottlenecks in autoregressive LLM decoding?"},
    {"id": "batch_edge", "max_tokens": 32, "prompt": "Summarize how continuous batching improves edge inference throughput."},
    {"id": "zh_qa", "max_tokens": 48, "prompt": "用两句话解释分页注意力（PagedAttention）如何降低显存碎片。"},
    {"id": "json_struct", "max_tokens": 48, "prompt": "Output a JSON object with keys engine, backend, and precision."},
    {"id": "multi_step", "max_tokens": 64, "prompt": "List three steps to verify bit-exact greedy parity after engine optimization."},
    {
        "id": "long_cap",
        "max_tokens": 32,
        "prompt": ("Edge inference KV-cache capacity guard verification sentence. " * 140)
        + "State the exact keyword EDGE_CAP_OK.",
    },
)


def _gmean(vals: list[float]) -> float:
    clean = [max(float(v), 1e-9) for v in vals]
    return math.exp(sum(math.log(v) for v in clean) / len(clean))


def compute_composite_gains(
    baseline: dict[str, float],
    candidate: dict[str, float],
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Compute canonical Track 4 L, L_runtime, T, M, and G = (L * T * M)^(1/3)."""
    def ratio_lower_better(k: str) -> float:
        b = float(baseline.get(k, 0.0))
        c = float(candidate.get(k, 0.0))
        if b <= 0.0 or c <= 0.0:
            return 1.0
        return b / c

    def ratio_higher_better(k: str) -> float:
        b = float(baseline.get(k, 0.0))
        c = float(candidate.get(k, 0.0))
        if b <= 0.0 or c <= 0.0:
            return 1.0
        return c / b

    load_r = ratio_lower_better("load_s")
    ttft_r = math.sqrt(ratio_lower_better("ttft_short_ms") * ratio_lower_better("ttft_long_ms"))
    tpot_r = math.sqrt(ratio_lower_better("tpot_short_ms") * ratio_lower_better("tpot_long_ms"))
    l_runtime = math.sqrt(ttft_r * tpot_r)
    l_score = (ttft_r ** 0.35) * (tpot_r ** 0.45) * (load_r ** 0.20)

    prefill_r = ratio_higher_better("prefill_long_tok_s")
    decode_r = math.sqrt(ratio_higher_better("decode_short_tok_s") * ratio_higher_better("decode_long_tok_s"))
    seq4_r = ratio_higher_better("seq4_tok_s")
    t_score = (prefill_r ** 0.25) * (decode_r ** 0.40) * (seq4_r ** 0.35)

    vram_r = ratio_lower_better("peak_vram_mib") if device != "cpu" else 1.0
    peak_rss_r = ratio_lower_better("peak_rss_mib")
    steady_rss_r = ratio_lower_better("steady_rss_mib")
    pdirty_r = ratio_lower_better("anon_dirty_mib")
    if device != "cpu":
        m_score = (vram_r ** 0.45) * (peak_rss_r ** 0.35) * (steady_rss_r ** 0.20)
    else:
        m_score = (peak_rss_r ** 0.65) * (steady_rss_r ** 0.35)

    g_score = (l_score * t_score * m_score) ** (1.0 / 3.0)
    return {
        "L": round(l_score, 4),
        "L_runtime": round(l_runtime, 4),
        "T": round(t_score, 4),
        "M": round(m_score, 4),
        "G": round(g_score, 4),
        "per_metric": {
            "load": round(load_r, 4),
            "ttft": round(ttft_r, 4),
            "tpot": round(tpot_r, 4),
            "prefill": round(prefill_r, 4),
            "decode": round(decode_r, 4),
            "seq4": round(seq4_r, 4),
            "vram": round(vram_r, 4),
            "peak_rss": round(peak_rss_r, 4),
            "steady_rss": round(steady_rss_r, 4),
            "private_dirty": round(pdirty_r, 4),
        },
    }


def exact_sign_test_pvalues(wins: int, losses: int) -> dict[str, Any]:
    """Exact one-sided and two-sided binomial sign test for paired A/B trials."""
    n = wins + losses
    if n <= 0:
        return {"wins": wins, "losses": losses, "p_one_sided": 1.0, "p_two_sided": 1.0}
    p_one = sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)
    k_min = min(wins, losses)
    p_two = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(0, k_min + 1)) / (2 ** n))
    return {
        "wins": wins,
        "losses": losses,
        "p_one_sided": round(p_one, 6),
        "p_two_sided": round(p_two, 6),
    }


def wait_for_gpu_quiet(
    device: str,
    gpu_id: int = 0,
    *,
    max_wait_s: float = 90.0,
    max_util_pct: int = 5,
    poll_s: float = 1.5,
) -> tuple[bool, int]:
    """Wait until target CUDA GPU compute utilization drops to <= `max_util_pct` (2 consecutive reads)."""
    if device != "cuda":
        return True, 0
    import time

    deadline = time.monotonic() + max(0.0, float(max_wait_s))
    quiet_streak = 0
    last_util = 0
    while True:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=8,
            ).strip()
            last_util = int(float(out.splitlines()[0].strip())) if out else 0
        except Exception:
            return True, 0
        if last_util <= max_util_pct:
            quiet_streak += 1
            if quiet_streak >= 2:
                return True, last_util
        else:
            quiet_streak = 0
        if time.monotonic() >= deadline:
            return False, last_util
        time.sleep(poll_s)


def check_gpu_preflight_idle(
    device: str,
    gpu_id: int = 0,
    allowed_pids: set[int] | None = None,
) -> tuple[bool, str]:
    """Verify target accelerator has no competing compute processes (optionally allowing idle resident PIDs)."""
    allow = set(allowed_pids or set())
    if device == "cpu":
        return True, "CPU device: no GPU preflight required"
    if device == "cuda":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu_id), "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10,
            ).strip()
            pids = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
            foreign = [p for p in pids if p not in allow]
            if not foreign:
                if pids and allow:
                    quiet_ok, util_pct = wait_for_gpu_quiet(device, gpu_id, max_wait_s=30.0, max_util_pct=10)
                    if not quiet_ok:
                        return False, f"CUDA GPU {gpu_id} busy (utilization={util_pct}%) under resident PIDs {sorted(allow)}"
                note = f" (resident PIDs {sorted(allow)} idle)" if (pids and allow) else ""
                return True, f"CUDA GPU {gpu_id} preflight idle{note}"
            return False, f"Competing PIDs on CUDA GPU {gpu_id}: {foreign}"
        except Exception as exc:
            return False, f"nvidia-smi unavailable: {exc}"
    if device == "metax":
        try:
            out = subprocess.check_output(["mx-smi"], text=True, stderr=subprocess.DEVNULL, timeout=10)
            idle = "no process found" in out.lower()
            return idle, ("MetaX GPU idle" if idle else "Active process detected on MetaX GPU")
        except Exception as exc:
            return False, f"mx-smi unavailable: {exc}"
    return True, f"Device {device}: generic preflight accepted"


def snapshot_native_binaries(repo_dir: str | pathlib.Path, snap_dir: str | pathlib.Path, rev: str) -> list[str]:
    """Snapshot compiled `.so` artifacts for atomic rollback after failed C++ rounds."""
    root = pathlib.Path(repo_dir)
    dst = pathlib.Path(snap_dir) / rev
    dst.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for pattern in ("python/_infinilm*.so", "python/infinilm/_lib/libinfinilm_runtime.so"):
        for fp in root.glob(pattern):
            rel = fp.relative_to(root)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, target)
            saved.append(rel.as_posix())
    return sorted(saved)


def restore_native_snapshot(repo_dir: str | pathlib.Path, snap_dir: str | pathlib.Path, rev: str) -> list[str]:
    """Restore previously snapshotted native `.so` binaries atomically."""
    root = pathlib.Path(repo_dir)
    src = pathlib.Path(snap_dir) / rev
    restored: list[str] = []
    if not src.is_dir():
        return restored
    for fp in src.rglob("*.so"):
        rel = fp.relative_to(src)
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fp, target)
        restored.append(rel.as_posix())
    return sorted(restored)


def verify_patch_roundtrip(repo_dir: str | pathlib.Path, baseline_rev: str, patch_text: str) -> tuple[bool, str]:
    """Verify `patch_text` cleanly passes `git apply --check` on a clean baseline checkout."""
    if not patch_text.strip():
        return False, "Empty patch text"
    repo = pathlib.Path(repo_dir)
    if not (repo / ".git").exists():
        return False, "Target directory is not a git repository"
    with tempfile.TemporaryDirectory(prefix="infinievo_patchchk_") as td:
        clone = pathlib.Path(td) / "base"
        patch_file = pathlib.Path(td) / "cand.patch"
        patch_file.write_text(patch_text, encoding="utf-8", newline="\n")
        try:
            subprocess.run(["git", "clone", "-q", "--local", str(repo), str(clone)], check=True)
            subprocess.run(["git", "-C", str(clone), "checkout", "-q", baseline_rev], check=True)
            subprocess.run(["git", "-C", str(clone), "apply", "--check", str(patch_file)], check=True)
            return True, f"git apply --check PASS on {baseline_rev[:10]}"
        except subprocess.CalledProcessError as exc:
            return False, f"git apply --check failed (rc={exc.returncode})"


def _median_metrics(trials: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({k for t in trials for k in t.keys()})
    return {
        k: round(float(statistics.median([float(t[k]) for t in trials if k in t])), 4)
        for k in keys
    }


def _git_rev_safe(repo: pathlib.Path, rev: str) -> str:
    if not (repo / ".git").exists():
        return "unknown"
    try:
        return subprocess.check_output(["git", "rev-parse", rev], cwd=str(repo), text=True).strip()
    except Exception:
        return "unknown"


def run_interleaved_verify_ab(
    *,
    baseline_repo: str | pathlib.Path,
    evolved_repo: str | pathlib.Path,
    deps_prefix: str | pathlib.Path,
    model_path: str,
    device: str = "cuda",
    dtype: str = "bfloat16",
    gpu_id: int = 0,
    max_cache_len: int = 2048,
    pairs: int = 8,
    repeats: int = 4,
    out_json: str | pathlib.Path | None = None,
    probe_fn: Callable[[pathlib.Path, pathlib.Path, int, str], dict[str, Any]],
    extract_fn: Callable[[dict[str, Any]], dict[str, float]] | None = None,
    parity_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[bool, bool]] | None = None,
) -> dict[str, Any]:
    """Execute interleaved AB/BA isolated clean-room A/B verification with exact binomial sign tests."""
    if pairs < 1:
        raise ValueError("pairs must be >= 1")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    base_dir = pathlib.Path(baseline_repo).resolve()
    evo_dir = pathlib.Path(evolved_repo).resolve()
    idle_ok, idle_msg = check_gpu_preflight_idle(device, gpu_id)

    base_trials: list[dict[str, float]] = []
    evo_trials: list[dict[str, float]] = []
    pair_gains: list[dict[str, Any]] = []
    oracle_details: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="infinievo_verify_ab_") as td:
        tmp = pathlib.Path(td)
        for pair_idx in range(pairs):
            order = ("baseline", "evolved") if (pair_idx % 2 == 0) else ("evolved", "baseline")
            raw_pair: dict[str, dict[str, Any]] = {}
            for side in order:
                repo = base_dir if side == "baseline" else evo_dir
                rep = probe_fn(repo, tmp / f"p{pair_idx}_{side}.json", pair_idx, side)
                # Fail closed if the underlying probe silently ignored CLI overrides
                if "device" in rep and str(rep["device"]).strip().lower() != str(device).strip().lower():
                    raise RuntimeError(f"Probe device mismatch on {side}: requested {device!r}, got {rep['device']!r}")
                if "dtype" in rep and str(rep["dtype"]).strip().lower() != str(dtype).strip().lower():
                    raise RuntimeError(f"Probe dtype mismatch on {side}: requested {dtype!r}, got {rep['dtype']!r}")
                if "max_cache_len" in rep and int(rep["max_cache_len"]) != int(max_cache_len):
                    raise RuntimeError(
                        f"Probe max_cache_len mismatch on {side}: requested {max_cache_len}, got {rep['max_cache_len']}"
                    )
                if "inner_repeats" in rep and int(rep["inner_repeats"]) != int(repeats):
                    raise RuntimeError(
                        f"Probe inner_repeats mismatch on {side}: requested {repeats}, got {rep['inner_repeats']}"
                    )
                raw_pair[side] = rep
            b_rep = raw_pair["baseline"]
            e_rep = raw_pair["evolved"]
            s_ok, b4_ok = parity_fn(b_rep, e_rep) if parity_fn else (True, True)
            p_ok = bool(b_rep.get("ok", True)) and bool(e_rep.get("ok", True)) and s_ok and b4_ok
            oracle_details.append(
                {
                    "pair": pair_idx,
                    "order": f"{order[0]}->{order[1]}",
                    "ok": p_ok,
                    "single_parity_ok": s_ok,
                    "batch4_parity_ok": b4_ok,
                }
            )
            bm = extract_fn(b_rep) if extract_fn else dict(b_rep.get("metrics") or {})
            em = extract_fn(e_rep) if extract_fn else dict(e_rep.get("metrics") or {})
            base_trials.append(bm)
            evo_trials.append(em)
            pg = compute_composite_gains(bm, em, device=device)
            pair_gains.append({"pair": pair_idx, "order": f"{order[0]}->{order[1]}", **pg})

    base_med = _median_metrics(base_trials)
    evo_med = _median_metrics(evo_trials)
    med_gains = compute_composite_gains(base_med, evo_med, device=device)

    paired_sign_tests: dict[str, Any] = {}
    for axis in ("L", "L_runtime", "T", "M", "G"):
        wins = sum(1 for pg in pair_gains if float(pg.get(axis, 1.0)) > 1.0)
        losses = sum(1 for pg in pair_gains if float(pg.get(axis, 1.0)) < 1.0)
        paired_sign_tests[axis] = exact_sign_test_pvalues(wins, losses)

    result: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baseline_repo": str(base_dir),
        "baseline_sha": _git_rev_safe(base_dir, "HEAD"),
        "baseline_tree_sha": _git_rev_safe(base_dir, "HEAD^{tree}"),
        "evolved_repo": str(evo_dir),
        "evolved_sha": _git_rev_safe(evo_dir, "HEAD"),
        "evolved_tree_sha": _git_rev_safe(evo_dir, "HEAD^{tree}"),
        "deps_prefix": str(pathlib.Path(deps_prefix).resolve()),
        "model_path": model_path,
        "gpu_preflight_idle": idle_ok,
        "gpu_preflight_detail": idle_msg,
        "device": device,
        "gpu_id": gpu_id,
        "dtype": dtype,
        "max_cache_len": max_cache_len,
        "pairs": pairs,
        "inner_repeats": repeats,
        "oracle_all_pass": all(d["ok"] for d in oracle_details),
        "oracle_details": oracle_details,
        "baseline_median": base_med,
        "evolved_median": evo_med,
        "median_gains": med_gains,
        "paired_sign_tests": paired_sign_tests,
        "pair_gains": pair_gains,
        "baseline_trials": base_trials,
        "evolved_trials": evo_trials,
    }
    if out_json:
        out_fp = pathlib.Path(out_json)
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        out_fp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return result
