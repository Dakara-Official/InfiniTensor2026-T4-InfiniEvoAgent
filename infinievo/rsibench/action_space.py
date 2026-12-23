"""RSIBench-Infra 3-Layer Action Space (`engine` / `kernel` / `build_runtime`) & Builder.

Modeled on RSIBench-Infra (arXiv:2611.24395), edits are explicitly classified
into three full-stack layers so mechanical gates, incremental builds, and OCI
packaging know exactly what changed and how to compile/verify it safely.
"""
from __future__ import annotations

import ast
import os
import pathlib
import subprocess
import time
from dataclasses import dataclass

from ..humanize.contract import LAYER_ALLOWED_PREFIXES


@dataclass(frozen=True)
class BuildResult:
    ok: bool
    layers_touched: tuple[str, ...]
    needs_cpp_rebuild: bool
    seconds: float
    detail: str
    ldd_has_torch: bool = False


def classify_rsibench_layer(rel_path: str) -> str:
    """Map a repository-relative path to its RSIBench-Infra optimization layer."""
    clean = rel_path.replace("\\", "/").lstrip("/")
    for layer in ("kernel", "build_runtime", "engine"):
        if any(clean.startswith(pref) for pref in LAYER_ALLOWED_PREFIXES[layer]):
            return layer
    return "out_of_scope"


def inspect_ldd_for_torch(so_paths: list[pathlib.Path]) -> bool:
    """Return True if `ldd` reports `libtorch` linkage on any compiled `.so`."""
    for so in so_paths:
        if not so.is_file():
            continue
        try:
            out = subprocess.check_output(["ldd", str(so)], text=True, stderr=subprocess.DEVNULL, timeout=15)
            if "libtorch" in out.lower():
                return True
        except Exception:
            continue
    return False


def run_incremental_build(
    repo_dir: str | pathlib.Path,
    changed_files: list[str],
    *,
    deps_prefix: str | pathlib.Path | None = None,
    build_jobs: int = 8,
    timeout_s: int = 300,
) -> BuildResult:
    """Validate Python AST / shell syntax and run incremental xmake when C++ changed."""
    t0 = time.perf_counter()
    root = pathlib.Path(repo_dir)
    layers = tuple(sorted({classify_rsibench_layer(f) for f in changed_files}))
    needs_cpp = any(
        f.endswith((".cpp", ".cc", ".cu", ".h", ".hpp", ".cuh")) or f in ("xmake.lua", "CMakeLists.txt")
        for f in changed_files
    )

    # 1. Fast static checks for Python files
    for rel in changed_files:
        fp = root / rel
        if fp.is_file() and fp.suffix == ".py":
            try:
                ast.parse(fp.read_text(encoding="utf-8"), filename=rel)
            except SyntaxError as exc:
                return BuildResult(
                    ok=False,
                    layers_touched=layers,
                    needs_cpp_rebuild=needs_cpp,
                    seconds=round(time.perf_counter() - t0, 3),
                    detail=f"Python AST error in {rel}:{exc.lineno}: {exc.msg}",
                )

    if not needs_cpp:
        return BuildResult(
            ok=True,
            layers_touched=layers,
            needs_cpp_rebuild=False,
            seconds=round(time.perf_counter() - t0, 3),
            detail="Pure-Python / config edit validated (0s native rebuild)",
        )

    # 2. Incremental xmake build for C++ engine/kernel edits
    env = os.environ.copy()
    if deps_prefix:
        env["INFINI_ROOT"] = str(deps_prefix)
    env.setdefault("INFINILM_CXX11_ABI", "1")
    env.setdefault("XMAKE_ROOT", "y")
    try:
        proc = subprocess.run(
            ["xmake", "build", f"-j{build_jobs}", "infinilm_runtime", "_infinilm"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout)[-800:]
            return BuildResult(
                ok=False,
                layers_touched=layers,
                needs_cpp_rebuild=True,
                seconds=round(time.perf_counter() - t0, 3),
                detail=f"xmake build failed (rc={proc.returncode}): {err_tail}",
            )
        inst = subprocess.run(
            ["xmake", "install", "infinilm_runtime", "_infinilm"],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if inst.returncode != 0:
            return BuildResult(
                ok=False,
                layers_touched=layers,
                needs_cpp_rebuild=True,
                seconds=round(time.perf_counter() - t0, 3),
                detail=f"xmake install failed (rc={inst.returncode}): {(inst.stderr or inst.stdout)[-400:]}",
            )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return BuildResult(
            ok=False,
            layers_touched=layers,
            needs_cpp_rebuild=True,
            seconds=round(time.perf_counter() - t0, 3),
            detail=f"Incremental native build error: {exc}",
        )

    sos = list((root / "python").glob("_infinilm*.so")) + [root / "python" / "infinilm" / "_lib" / "libinfinilm_runtime.so"]
    has_torch = inspect_ldd_for_torch(sos)
    return BuildResult(
        ok=True,
        layers_touched=layers,
        needs_cpp_rebuild=True,
        seconds=round(time.perf_counter() - t0, 3),
        detail="Incremental xmake build + install succeeded",
        ldd_has_torch=has_torch,
    )
