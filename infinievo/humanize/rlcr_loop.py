"""Strict Dual-Role Builder <-> Independent Reviewer RLCR Markov State Machine.

Architecture (Humanize Judgement Engineering x KDA 3-Stage Pipeline x RSIBench-Infra):
  Stage 1 — RESEARCH:
    - Baseline profiling via chip-agnostic profiler adapters + InfiniWiki query.
    - Freeze immutable PlanContract (`workspace/docs/plan.json` + `draft.md`).
  Stage 2 — RLCR_ITERATE (up to `contract.max_rounds` rounds):
    - PLAN & PREFLIGHT: Builder reads frozen contract, baseline profile, Wiki cards,
      and target files; must pass `run_preflight_gate()` before edits unlock.
    - BUILDER (fresh isolated session): proposes scoped AST-validated hunks in
      RSIBench-Infra layers (`engine` / `kernel` / `build_runtime`).
    - MECHANICAL GATES: incremental build + quality-first parity oracle +
      interleaved A/B benchmark + evaluation of all 24 deterministic gates.
    - INDEPENDENT REVIEWER (strictly fresh isolated session, ZERO Builder CoT):
      inspects ONLY `git diff`, 24-gate JSON report, parity oracle summary, and
      profiler deltas, returning verdict in `{COMPLETE, REVISE, REJECT, BLOCK}`.
      CRITICAL INVARIANT: Reviewer CANNOT promote (`COMPLETE`) if any blocking
      mechanical gate failed — deterministic gates always override LLM optimism!
    - PROMOTE or ATOMIC ROLLBACK: on `COMPLETE` + `24/24` gates PASS, commit
      evolved patch & export cumulative diff; otherwise atomically restore git
      HEAD + immutable `.so` snapshot and feed structured critique into next round.
  Stage 3 — AUTOTUNE_AND_EXPORT:
    - Run `skills/edge_autotuner` to synthesize edge deployment profiles from
      measured metrics, write `compare-series` trajectory report, and finalize
      the cryptographic SHA-256 `EventLedger`.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from ..backend import JSONTruncationError, LocalInfiniLMBackend
from ..edit import (
    CPP_EXTENSIONS,
    apply_edit_hunks,
    git_changed_files,
    git_diff_text,
    git_reset_hard_clean,
    infer_edit_mode,
    parse_edit_hunks_from_raw,
)
from ..rsibench.action_space import classify_rsibench_layer
from ..rsibench.pareto_archive import ArchiveEntry, ParetoArchive
from .contract import LAYER_ALLOWED_PREFIXES, PlanContract, freeze_contract
from .gates import GateContext, GateReport, evaluate_all_24_gates
from .ledger import EventLedger
from .preflight import PreFlightRecord, run_preflight_gate


class ReviewerVerdict(str, Enum):
    COMPLETE = "COMPLETE"
    REVISE = "REVISE"
    REJECT = "REJECT"
    BLOCK = "BLOCK"


@dataclass
class EvaluationOutcome:
    """Result returned by the RSIBench clean-room build + oracle + A/B harness."""

    build_ok: bool
    build_detail: str = "ok"
    ldd_has_torch: bool = False
    oracle_prompts_passed: int = 0
    oracle_prompts_total: int = 0
    oracle_bit_exact: bool = False
    dynamic_seq_len_passed: bool = False
    batch1_and_batch4_parity: bool = False
    zero_nan_crash_oom: bool = False
    baseline_quality_non_regression: bool = False
    gpu_preflight_idle: bool = False
    paired_ab_completed: bool = False
    paired_ab_pairs: int = 0
    vram_peak_tracked: bool = False
    baseline_metrics: dict[str, float] = field(default_factory=dict)
    candidate_metrics: dict[str, float] = field(default_factory=dict)
    gains: dict[str, float] = field(default_factory=dict)
    patch_apply_check_ok: bool = False
    edge_oci_ready: bool = True
    observed_engine_config: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "build_ok": self.build_ok,
            "build_detail": self.build_detail,
            "oracle": f"{self.oracle_prompts_passed}/{self.oracle_prompts_total} bit_exact={self.oracle_bit_exact}",
            "baseline_metrics": dict(self.baseline_metrics),
            "candidate_metrics": dict(self.candidate_metrics),
            "gains": dict(self.gains),
        }


@dataclass
class RLCRConfig:
    target_repo: pathlib.Path
    workspace_dir: pathlib.Path
    contract: PlanContract
    repo_files_snippet_limit: int = 16000
    enable_git_commits: bool = True
    commit_author_name: str = "InfiniEvoAgent"
    commit_author_email: str = "infinievo@local"
    builder_max_tokens: int = 4096
    kernel_max_tokens: int = 6144
    max_hunk_lines: int = 160


@dataclass
class RLCRRunSummary:
    run_id: str
    contract_sha256: str
    rounds_executed: int
    accepted_commits: list[str]
    final_state: str
    cumulative_patch_path: str
    ledger_head: str
    ledger_events: int
    series_metrics: list[dict[str, Any]]
    total_tokens: int
    total_llm_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "contract_sha256": self.contract_sha256,
            "rounds_executed": self.rounds_executed,
            "accepted_commits": list(self.accepted_commits),
            "final_state": self.final_state,
            "cumulative_patch_path": self.cumulative_patch_path,
            "ledger_head": self.ledger_head,
            "ledger_events": self.ledger_events,
            "series_metrics": list(self.series_metrics),
            "total_tokens": self.total_tokens,
            "total_llm_s": self.total_llm_s,
        }


BUILDER_SYSTEM_PROMPT = (
    "You are the Builder agent inside InfiniEvoAgent v5.4 (Humanize Judgement Engineering). "
    "You optimize an edge inference engine strictly inside the frozen PlanContract allowed scope. "
    "You MUST ground every proposal in observed profiler telemetry and target source files. "
    "For C++/CUDA kernel edits, prefer compact mode='line_range' (start_line, end_line, expected_anchor, new_text) "
    "or mode='unified_diff' touching only the modified lines (<=40 lines per hunk) — never regenerate whole files. "
    "Never modify tests, verification harnesses, or honor-code compliance files. "
    "Always reply ONLY with valid JSON matching the requested schema."
)

REVIEWER_SYSTEM_PROMPT = (
    "You are an Independent Reviewer agent inside InfiniEvoAgent v5.4. "
    "You run in a completely isolated context window and NEVER trust Builder narratives. "
    "Evaluate ONLY the unified git diff, the 24 deterministic mechanical gate results, "
    "the quality parity oracle, and measured profiler deltas. "
    "Reply ONLY with valid JSON: {\"verdict\": \"COMPLETE|REVISE|REJECT|BLOCK\", "
    "\"critique\": \"concise technical feedback\", \"risk_flags\": [\"...\"]}. "
    "You MUST NOT emit COMPLETE if any blocking mechanical gate failed. "
    "Use REVISE or REJECT (NEVER BLOCK) for routine build errors (G-BUILD-01), quality regressions, "
    "or insufficient speedups so evolution rolls back cleanly and continues; reserve BLOCK strictly "
    "for safety, security, anti-cheat, or contract-tampering violations."
)


class RLCREngine:
    """Executes the 3-Stage Humanize RLCR loop over local InfiniLM."""

    def __init__(
        self,
        config: RLCRConfig,
        backend: LocalInfiniLMBackend,
        *,
        baseline_profiler_fn: Callable[[], dict[str, Any]],
        evaluator_fn: Callable[[pathlib.Path, pathlib.Path, int], EvaluationOutcome],
        wiki_query_fn: Callable[[str], list[dict[str, Any]]] | None = None,
        autotuner_fn: Callable[[dict[str, Any], pathlib.Path], dict[str, Any]] | None = None,
        rollback_hook: Callable[[pathlib.Path], None] | None = None,
    ) -> None:
        self.cfg = config
        self.backend = backend
        self.baseline_profiler_fn = baseline_profiler_fn
        self.evaluator_fn = evaluator_fn
        self.wiki_query_fn = wiki_query_fn
        self.autotuner_fn = autotuner_fn
        self.rollback_hook = rollback_hook
        self.ledger = EventLedger(config.workspace_dir, filename="events.jsonl")

    def _build_repo_index(self, max_entries: int = 500) -> list[str]:
        """List candidate source file paths inside frozen allowed_prefixes (zero hints)."""
        repo = self.cfg.target_repo.resolve()
        rels: list[str] = []
        seen: set[str] = set()
        for prefix in self.cfg.contract.allowed_prefixes:
            base = repo / prefix
            candidates = [base] if base.is_file() else (
                sorted(
                    p for p in base.rglob("*")
                    if p.is_file() and p.suffix in (".py", ".cpp", ".hpp", ".cc", ".h", ".cu", ".lua", ".json")
                ) if base.is_dir() else []
            )
            for fp in candidates:
                try:
                    resolved = fp.resolve()
                    rel = resolved.relative_to(repo).as_posix()
                except ValueError:
                    continue
                if rel in seen or rel == ".git" or rel.startswith(".git/"):
                    continue
                if not any(rel.startswith(p) for p in self.cfg.contract.allowed_prefixes):
                    continue
                if any(rel.startswith(bad) for bad in self.cfg.contract.forbidden_prefixes):
                    continue
                seen.add(rel)
                rels.append(rel)
                if len(rels) >= max_entries:
                    return rels
        return rels

    def _resolve_allowed_file(self, raw_rel: str) -> tuple[str, pathlib.Path | None, str | None]:
        """Resolve `raw_rel` canonically BEFORE checking .git, forbidden_prefixes, and allowed_prefixes."""
        repo = self.cfg.target_repo.resolve()
        clean = str(raw_rel or "").replace("\\", "/").lstrip("/")
        if not clean or "\x00" in clean:
            return clean, None, "<BLOCKED: invalid path>"
        fp = (repo / clean).resolve()
        try:
            rel = fp.relative_to(repo).as_posix()
        except ValueError:
            return clean, None, "<BLOCKED: path traversal>"
        if rel == ".git" or rel.startswith(".git/"):
            return rel, None, "<BLOCKED: protected .git path>"
        if any(rel.startswith(bad) for bad in self.cfg.contract.forbidden_prefixes):
            return rel, None, "<BLOCKED: forbidden prefix>"
        if not any(rel.startswith(p) for p in self.cfg.contract.allowed_prefixes):
            return rel, None, "<BLOCKED: outside frozen PlanContract allowed_prefixes>"
        return rel, fp, None

    def _grep_allowed_files(
        self,
        pattern: str,
        *,
        path_prefix: str = "",
        max_matches: int = 100,
        max_per_file: int = 10,
    ) -> list[str]:
        """Read-only scoped grep strictly inside frozen allowed_prefixes (zero hardcoded paths)."""
        pat = (pattern or "").strip()
        if not pat:
            return []
        try:
            rx = re.compile(pat)
        except re.error:
            rx = re.compile(re.escape(pat))
        repo = self.cfg.target_repo.resolve()
        clean_pref = (path_prefix or "").replace("\\", "/").lstrip("/")
        matches: list[str] = []
        for rel in self._build_repo_index(max_entries=500):
            if clean_pref and not rel.startswith(clean_pref):
                continue
            fp = repo / rel
            if not fp.is_file():
                continue
            try:
                lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            file_hits = 0
            for idx, ln in enumerate(lines, start=1):
                if rx.search(ln):
                    matches.append(f"{rel}:{idx}: {ln[:180]}")
                    file_hits += 1
                    if len(matches) >= max_matches:
                        return matches
                    if file_hits >= max_per_file:
                        break
        return matches

    def _read_requested_files_with_meta(
        self,
        rel_paths: list[str],
        *,
        start_line: int = 1,
        max_lines: int = 400,
    ) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
        """Safely read whole-line verbatim slices + exact line-range metadata after canonical resolution."""
        out, meta, _ = self._read_requested_files_detailed(rel_paths, start_line=start_line, max_lines=max_lines)
        return out, meta

    def _read_requested_files_detailed(
        self,
        rel_paths: list[str],
        *,
        start_line: int = 1,
        max_lines: int = 400,
    ) -> tuple[dict[str, str], dict[str, dict[str, int]], dict[str, str]]:
        """Return `(verbatim_slices, exact_file_meta, exact_line_numbered)` with zero line-number drift.

        When a window exceeds `repo_files_snippet_limit`, slices whole lines strictly by byte
        budget so every line in `exact_line_numbered` carries its true 1-indexed file line number
        (even across a middle omission gap) and `file_meta[rel]['end_line']` is exact.
        """
        out: dict[str, str] = {}
        meta: dict[str, dict[str, int]] = {}
        numbered: dict[str, str] = {}
        limit = max(256, int(self.cfg.repo_files_snippet_limit))
        for raw_rel in rel_paths[:4]:
            rel, fp, err = self._resolve_allowed_file(raw_rel)
            if err is not None or fp is None:
                out[str(raw_rel).replace("\\", "/").lstrip("/")] = err or "<BLOCKED>"
                continue
            if not fp.is_file():
                out[rel] = "<NOT_FOUND>"
                continue
            text = fp.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            total_lines = len(lines)
            s = max(1, int(start_line))
            window = lines[s - 1 : s - 1 + max_lines]
            full_slice = "\n".join(window)

            if len(full_slice) <= limit or not window:
                out[rel] = full_slice
                end_ln = min(total_lines, s + len(window) - 1) if window else s
                meta[rel] = {"start_line": s, "end_line": end_ln, "total_lines": total_lines}
                numbered[rel] = "\n".join(f"{s + i:4d} | {ln}" for i, ln in enumerate(window))
            elif s > 1:
                kept: list[str] = []
                used = 0
                for ln in window:
                    add = len(ln) + (1 if kept else 0)
                    if kept and used + add > limit:
                        break
                    kept.append(ln)
                    used += add
                out[rel] = "\n".join(kept)
                end_ln = s + len(kept) - 1
                meta[rel] = {"start_line": s, "end_line": end_ln, "total_lines": total_lines}
                numbered[rel] = "\n".join(f"{s + i:4d} | {ln}" for i, ln in enumerate(kept))
            else:
                half = max(128, (limit - 120) // 2)
                head_lines: list[tuple[int, str]] = []
                used_h = 0
                for i, ln in enumerate(window):
                    add = len(ln) + (1 if head_lines else 0)
                    if head_lines and used_h + add > half:
                        break
                    head_lines.append((s + i, ln))
                    used_h += add
                head_end_idx = len(head_lines)
                tail_lines: list[tuple[int, str]] = []
                used_t = 0
                for j in range(len(window) - 1, head_end_idx - 1, -1):
                    ln = window[j]
                    add = len(ln) + (1 if tail_lines else 0)
                    if tail_lines and used_t + add > half:
                        break
                    tail_lines.append((s + j, ln))
                    used_t += add
                tail_lines.reverse()
                if tail_lines and tail_lines[0][0] > head_lines[-1][0] + 1:
                    omit_start = head_lines[-1][0] + 1
                    omit_end = tail_lines[0][0] - 1
                    marker = (
                        f"# ... [lines {omit_start}..{omit_end} omitted; "
                        f"call read_files with start_line={omit_start} or grep] ..."
                    )
                    out[rel] = "\n".join(
                        [ln for _, ln in head_lines] + [marker] + [ln for _, ln in tail_lines]
                    )
                    numbered[rel] = "\n".join(
                        [f"{ln_no:4d} | {ln}" for ln_no, ln in head_lines]
                        + [f"     | {marker}"]
                        + [f"{ln_no:4d} | {ln}" for ln_no, ln in tail_lines]
                    )
                    meta[rel] = {
                        "start_line": s,
                        "end_line": head_lines[-1][0],
                        "tail_start_line": tail_lines[0][0],
                        "tail_end_line": tail_lines[-1][0],
                        "total_lines": total_lines,
                    }
                else:
                    merged = head_lines + tail_lines
                    out[rel] = "\n".join(ln for _, ln in merged)
                    numbered[rel] = "\n".join(f"{ln_no:4d} | {ln}" for ln_no, ln in merged)
                    meta[rel] = {
                        "start_line": s,
                        "end_line": merged[-1][0] if merged else s,
                        "total_lines": total_lines,
                    }
        return out, meta, numbered

    def _collect_target_snippets(
        self,
        max_files: int = 4,
        *,
        preferred_layer: str | None = None,
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Read compact initial snippets prioritizing implementation files (`.cpp/.cc/.cu/.py`) in `preferred_layer`."""
        all_paths = self._build_repo_index(max_entries=500)
        impl_rank = lambda rel: (0 if pathlib.Path(rel).suffix.lower() in (".cpp", ".cc", ".cu", ".py") else 1, rel)
        chosen: list[str] = []
        if preferred_layer and preferred_layer in LAYER_ALLOWED_PREFIXES:
            prefs = LAYER_ALLOWED_PREFIXES[preferred_layer]
            layer_matches = sorted(
                (rel for rel in all_paths if any(rel.startswith(p) for p in prefs)),
                key=impl_rank,
            )
            for rel in layer_matches:
                chosen.append(rel)
                if len(chosen) >= max(2, max_files - 1):
                    break
        for rel in all_paths:
            if rel not in chosen:
                chosen.append(rel)
                if len(chosen) >= max_files:
                    break
        fetched, _fmeta, numbered = self._read_requested_files_detailed(chosen[:max_files], max_lines=140)
        raw_out: dict[str, str] = {}
        num_out: dict[str, str] = {}
        for k, v in fetched.items():
            if k in numbered and pathlib.Path(k).suffix.lower() in CPP_EXTENSIONS:
                num_out[k] = numbered[k][:4000]
            else:
                raw_out[k] = v[:4000]
        return raw_out, num_out

    @staticmethod
    def _infer_edit_mode(item: dict[str, Any]) -> str:
        """Delegate edit mode inference to shared `infinievo.edit.infer_edit_mode`."""
        return infer_edit_mode(item)

    @staticmethod
    def _edit_signature(raw_edits: list[Any]) -> str:
        norm = sorted(
            (
                str(e.get("path", "")).replace("\\", "/").lstrip("/"),
                RLCREngine._infer_edit_mode(e),
                str(e.get("old_text", "")),
                str(e.get("new_text", "")),
                str(e.get("start_line", "")),
                str(e.get("end_line", "")),
                str(e.get("expected_anchor", "")),
                str(e.get("patch") or e.get("diff") or ""),
            )
            for e in raw_edits
            if isinstance(e, dict)
        )
        return hashlib.sha256(json.dumps(norm, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    def _unverified_edit_paths(self, raw_edits: list[Any], seen_files: set[str]) -> list[tuple[str, int]]:
        """Return `(canonical_rel, suggested_start_line)` for unread files or mismatched anchors/snippets."""
        need_read: list[tuple[str, int]] = []
        seen_out: set[str] = set()
        for item in raw_edits:
            if not isinstance(item, dict):
                continue
            rel, fp, err = self._resolve_allowed_file(str(item.get("path", "")))
            if err is not None or fp is None or not rel or rel in seen_out:
                continue
            if not fp.is_file():
                continue
            mode = self._infer_edit_mode(item)
            txt = fp.read_text(encoding="utf-8", errors="replace")
            if mode == "line_range":
                sl = item.get("start_line")
                el = item.get("end_line")
                anchor = str(item.get("expected_anchor") or "")
                lines = txt.splitlines()
                valid_bounds = (
                    isinstance(sl, int)
                    and not isinstance(sl, bool)
                    and isinstance(el, int)
                    and not isinstance(el, bool)
                    and 1 <= sl <= el <= len(lines)
                )
                anchor_ok = (not anchor) or (valid_bounds and anchor in "\n".join(lines[sl - 1 : el]))
                if rel not in seen_files or not valid_bounds or not anchor_ok:
                    max_hint = max(1, len(lines) - 80)
                    raw_hint = (sl - 20) if isinstance(sl, int) and not isinstance(sl, bool) and sl > 0 else 1
                    hint_start = min(max(1, raw_hint), max_hint)
                    need_read.append((rel, hint_start))
                    seen_out.add(rel)
            elif mode == "unified_diff":
                if rel not in seen_files:
                    need_read.append((rel, 1))
                    seen_out.add(rel)
            else:
                old_text = str(item.get("old_text", ""))
                if rel not in seen_files or not old_text or old_text not in txt:
                    need_read.append((rel, 1))
                    seen_out.add(rel)
        return need_read

    @staticmethod
    def _strip_comments_ws(text: str) -> str:
        """Strip C/C++/Python/Lua comments and whitespace to detect comment-only no-op edits."""
        cleaned = re.sub(r"/\*.*?\*/", "", str(text or ""), flags=re.S)
        out_lines: list[str] = []
        for raw_ln in cleaned.splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith(("//", "#", "--")):
                continue
            if "//" in ln and '"' not in ln and "'" not in ln and "://" not in ln:
                ln = ln.split("//", 1)[0].strip()
            if ln:
                out_lines.append(ln)
        return "".join("".join(out_lines).split())

    def _is_noop_or_comment_only_edit(self, item: dict[str, Any]) -> bool:
        """Return True if an edit hunk changes zero executable code (identical or comment/ws-only)."""
        mode = self._infer_edit_mode(item)
        if mode == "search_replace":
            old_t = str(item.get("old_text", ""))
            new_t = str(item.get("new_text", ""))
            if not old_t:
                return False
            return old_t == new_t or self._strip_comments_ws(old_t) == self._strip_comments_ws(new_t)
        if mode == "line_range":
            rel, fp, err = self._resolve_allowed_file(str(item.get("path", "")))
            sl = item.get("start_line")
            el = item.get("end_line")
            if (
                err is not None
                or fp is None
                or not fp.is_file()
                or not isinstance(sl, int)
                or isinstance(sl, bool)
                or not isinstance(el, int)
                or isinstance(el, bool)
            ):
                return False
            lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            if not (1 <= sl <= el <= len(lines)):
                return False
            old_slice = "\n".join(lines[sl - 1 : el])
            new_t = str(item.get("new_text", ""))
            return old_slice == new_t or self._strip_comments_ws(old_slice) == self._strip_comments_ws(new_t)
        return False

    def _ambiguous_edit_details(self, raw_edits: list[Any]) -> list[str]:
        """Return diagnostic strings for search_replace edits matching >1 occurrence when replace_all is false."""
        ambig: list[str] = []
        for item in raw_edits:
            if not isinstance(item, dict) or bool(item.get("replace_all", False)):
                continue
            if self._infer_edit_mode(item) != "search_replace":
                continue
            rel, fp, err = self._resolve_allowed_file(str(item.get("path", "")))
            old_text = str(item.get("old_text", ""))
            if err is not None or fp is None or not rel or not old_text:
                continue
            if fp.is_file():
                cnt = fp.read_text(encoding="utf-8", errors="replace").count(old_text)
                if cnt > 1:
                    ambig.append(f"{rel} (matched {cnt} times)")
        return ambig

    def _rollback(self) -> None:
        if (self.cfg.target_repo / ".git").exists():
            git_reset_hard_clean(self.cfg.target_repo, "HEAD")
        if self.rollback_hook is not None:
            self.rollback_hook(self.cfg.target_repo)

    def _git_is_clean(self) -> bool:
        if not (self.cfg.target_repo / ".git").exists():
            return True
        return len(git_changed_files(self.cfg.target_repo)) == 0

    def _git_commit_round(self, round_idx: int, hypothesis: str, gains: dict[str, float]) -> str:
        if not (self.cfg.target_repo / ".git").exists() or not self.cfg.enable_git_commits:
            return f"sim-commit-r{round_idx:02d}"
        repo = str(self.cfg.target_repo)
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        msg = (
            f"rlcr(round-{round_idx:02d}): {hypothesis[:72]}\n\n"
            f"Humanize 24/24 gates PASS | G={gains.get('G', 0.0):.4f} "
            f"L={gains.get('L', 0.0):.4f} T={gains.get('T', 0.0):.4f} M={gains.get('M', 0.0):.4f}"
        )
        subprocess.run(
            [
                "git",
                "-c",
                f"user.name={self.cfg.commit_author_name}",
                "-c",
                f"user.email={self.cfg.commit_author_email}",
                "commit",
                "-q",
                "-m",
                msg,
            ],
            cwd=repo,
            check=True,
        )
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        subprocess.run(["git", "tag", "-f", f"rlcr/round-{round_idx:02d}", sha], cwd=repo, check=True)
        return sha

    def _export_cumulative_patch(self) -> pathlib.Path:
        out = self.cfg.workspace_dir / "cumulative.patch"
        if (self.cfg.target_repo / ".git").exists():
            diff = subprocess.check_output(
                ["git", "diff", self.cfg.contract.baseline_commit, "HEAD"],
                cwd=str(self.cfg.target_repo),
                text=True,
            )
            out.write_text(diff, encoding="utf-8", newline="\n")
        else:
            out.write_text("", encoding="utf-8", newline="\n")
        return out

    def _build_builder_initial_payload(
        self,
        *,
        contract_sha: str,
        baseline_profile: dict[str, Any],
        wiki_cards: list[dict[str, Any]],
        ucb_guidance: dict[str, Any],
        rec_layer: str,
        prior_critique: str,
        attempt_history: list[dict[str, Any]],
        repo_index: list[str],
        snippets: dict[str, str],
        numbered_snippets: dict[str, str],
    ) -> dict[str, Any]:
        """Assemble the structured Builder initial prompt payload for one RLCR round."""
        contract = self.cfg.contract
        layer_focus_note = (
            f"RSIBench Pareto UCB1 recommends exploring layer='{rec_layer}' this round "
            f"(allowed prefixes for '{rec_layer}': {list(LAYER_ALLOWED_PREFIXES.get(rec_layer, ()))}). "
            "Explore a genuinely different optimization lever rather than repeating prior no-op/rolled-back edits. "
        )
        payload: dict[str, Any] = {
            "task": (
                layer_focus_note
                + "Before proposing edits, you may run read-only inspection turns (up to 4 turns): "
                '{"action":"grep","pattern":"<symbol_or_regex>","path_prefix":"optional/dir"} to locate where '
                "defaults/symbols are defined or overridden across files, and "
                '{"action":"read_files","files":["rel/path"],"start_line":1,"numbered":true} to read verbatim + '
                "line-numbered source windows (check file_meta.total_lines for large files!). "
                "Keep edits COMPACT and TARGETED (<=40 lines per hunk; NEVER regenerate whole files!): "
                "you may use mode='search_replace' (old_text/new_text), mode='line_range' "
                "(start_line, end_line, expected_anchor, new_text — ideal for C++/CUDA kernel edits!), "
                "or mode='unified_diff' (standard @@ unified patch). "
                "When ready, reply with preflight+edits matching required_json_schema."
            ),
            "frozen_contract": contract.canonical_payload(),
            "contract_sha256": contract_sha,
            "baseline_profile": baseline_profile,
            "wiki_cards": wiki_cards[:4],
            "pareto_ucb_guidance": ucb_guidance,
            "prior_reviewer_critique": prior_critique,
            "attempt_history": attempt_history[-6:],
            "repo_file_index": repo_index,
            "target_files": snippets,
            "required_json_schema": {
                "preflight": {
                    "contract_sha_ack": "first 12+ hex chars of contract_sha256",
                    "target_device_ack": contract.target_device,
                    "allowed_layers_ack": list(contract.allowed_layers),
                    "inspected_files": ["relative/path"],
                    "baseline_hotspot_ack": "measured bottleneck and numeric metric value from baseline_profile (>=12 chars, e.g. 'vram peak_vram_mib=<val>')",
                    "hypothesis": "concrete falsifiable optimization claim (>=20 chars)",
                    "selected_layer": "engine|kernel|build_runtime",
                    "wiki_cards_consulted": ["card_id"],
                },
                "edits": [
                    {
                        "mode": "search_replace|line_range|unified_diff",
                        "path": "relative/path",
                        "old_text": "exact existing snippet (for search_replace)",
                        "new_text": "replacement snippet (for search_replace or line_range)",
                        "replace_all": False,
                        "start_line": "1-indexed int (for line_range)",
                        "end_line": "1-indexed inclusive int (for line_range)",
                        "expected_anchor": "short verbatim anchor substring inside [start_line..end_line] (for line_range)",
                        "patch": "unified diff string with @@ headers (for unified_diff)",
                    }
                ],
            },
        }
        if numbered_snippets:
            payload["line_numbered_target_files"] = numbered_snippets
        return payload

    def _run_builder_turn_loop(
        self,
        *,
        round_idx: int,
        builder_sid: str,
        rec_layer: str,
        round_temp: float,
        round_max_tokens: int,
        init_payload: dict[str, Any],
        seen_files: set[str],
        rejected_edit_sigs: set[str],
    ) -> tuple[dict[str, Any], Any]:
        """Run up to 5 interactive Builder turns with read-only inspection and in-turn guards."""
        builder_messages: list[dict[str, str]] = [
            {"role": "system", "content": BUILDER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(init_payload, ensure_ascii=False)},
        ]
        proposal: dict[str, Any] = {}
        b_rec = None
        for inspect_turn in range(5):
            proposal, b_rec = self.backend.chat_json(
                builder_messages,
                role="builder",
                session_id=builder_sid,
                temperature=round_temp,
                max_tokens=round_max_tokens,
            )
            if b_rec.truncated_retry:
                self.ledger.append(
                    "builder_truncation_recovery",
                    round=round_idx,
                    turn=inspect_turn + 1,
                    recovered=True,
                    completion_tokens=b_rec.completion_tokens,
                )
            act = str(proposal.get("action", "")).lower()
            if act == "grep" and inspect_turn < 4:
                pat = str(proposal.get("pattern", ""))
                ppref = str(proposal.get("path_prefix", ""))
                hits = self._grep_allowed_files(pat, path_prefix=ppref)
                self.ledger.append(
                    "builder_grep",
                    round=round_idx,
                    turn=inspect_turn + 1,
                    pattern=pat,
                    path_prefix=ppref,
                    match_count=len(hits),
                )
                remaining_inspect = 3 - inspect_turn
                grep_instr = (
                    "FINAL TURN (0 inspection turns left): do NOT call grep/read_files again; "
                    "emit your complete preflight+edits JSON matching required_json_schema now."
                    if remaining_inspect == 0
                    else "Use read_files with start_line near a match to inspect verbatim + line-numbered code, or emit your compact preflight+edits JSON."
                )
                builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                builder_messages.append(
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "grep_matches": hits,
                                "remaining_inspection_turns": remaining_inspect,
                                "instruction": grep_instr,
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
                continue
            if act == "read_files" and inspect_turn < 4:
                raw_req = proposal.get("files") or []
                req_files = [raw_req] if isinstance(raw_req, str) else list(raw_req)
                try:
                    start_ln = max(1, int(proposal.get("start_line") or 1))
                except (TypeError, ValueError):
                    start_ln = 1
                want_num = bool(proposal.get("numbered", False))
                fetched, fmeta, exact_numbered = self._read_requested_files_detailed(req_files, start_line=start_ln, max_lines=220)
                seen_files.update(fetched.keys())
                self.ledger.append("builder_inspect", round=round_idx, turn=inspect_turn + 1, files=list(fetched.keys()), start_line=start_ln)
                numbered_out = {
                    k: exact_numbered[k]
                    for k in fetched
                    if k in exact_numbered and (want_num or pathlib.Path(k).suffix.lower() in CPP_EXTENSIONS)
                }
                # Never duplicate the exact same file text in both fetched_files and line_numbered_files
                raw_out = {k: v for k, v in fetched.items() if k not in numbered_out}
                remaining_inspect = 3 - inspect_turn
                read_instr = (
                    "FINAL TURN (0 inspection turns left): do NOT call grep/read_files again; "
                    "emit your complete preflight+edits JSON matching required_json_schema now "
                    "(prefer mode='line_range' with start_line/end_line/expected_anchor for line_numbered_files, "
                    "or verbatim old_text for fetched_files)."
                    if remaining_inspect == 0
                    else (
                        "Emit either another grep/read_files request or a compact preflight+edits JSON "
                        "(prefer mode='line_range' with start_line/end_line/expected_anchor for line_numbered_files, "
                        "or verbatim old_text for fetched_files)."
                    )
                )
                payload_reply: dict[str, Any] = {
                    "file_meta": fmeta,
                    "remaining_inspection_turns": remaining_inspect,
                    "instruction": read_instr,
                }
                if raw_out:
                    payload_reply["fetched_files"] = raw_out
                if numbered_out:
                    payload_reply["line_numbered_files"] = numbered_out
                builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                builder_messages.append({"role": "user", "content": json.dumps(payload_reply, ensure_ascii=False)})
                continue

            raw_edits_preview = proposal.get("edits") or []
            if (not isinstance(raw_edits_preview, list) or not raw_edits_preview) and inspect_turn < 4:
                self.ledger.append("builder_empty_edits_redirect", round=round_idx, turn=inspect_turn + 1)
                builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                builder_messages.append(
                    {
                        "role": "user",
                        "content": (
                            'Your JSON had empty edits=[]. If you need to investigate why a prior edit had no '
                            'metric effect or locate callers/overrides across files, reply ONLY with '
                            '{"action":"grep","pattern":"<symbol>"} or '
                            '{"action":"read_files","files":["rel/path"],"start_line":1,"numbered":true}; '
                            "otherwise emit >=1 compact edit hunk."
                        ),
                    }
                )
                continue
            if isinstance(raw_edits_preview, list) and raw_edits_preview and inspect_turn < 4:
                all_noop = all(
                    isinstance(e, dict) and self._is_noop_or_comment_only_edit(e)
                    for e in raw_edits_preview
                )
                has_identical = any(
                    isinstance(e, dict)
                    and self._infer_edit_mode(e) == "search_replace"
                    and str(e.get("old_text", "")) == str(e.get("new_text", ""))
                    and str(e.get("old_text", "")) != ""
                    for e in raw_edits_preview
                )
                if all_noop or has_identical:
                    self.ledger.append("builder_noop_edit_redirect", round=round_idx, turn=inspect_turn + 1)
                    builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                    builder_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "No-op / comment-only edit guard: your proposed hunk(s) did not change any "
                                "executable code (identical text or comment/whitespace-only change). "
                                "Propose a genuine executable optimization (memory allocation, runtime config/dispatch, "
                                f"or kernel execution — use grep/read_files to inspect another file in layer='{rec_layer}') "
                                "and re-emit your compact preflight+edits JSON."
                            ),
                        }
                    )
                    continue
                cand_sig = self._edit_signature(raw_edits_preview)
                if cand_sig in rejected_edit_sigs:
                    self.ledger.append(
                        "builder_duplicate_diff_redirect",
                        round=round_idx,
                        turn=inspect_turn + 1,
                        edit_sig=cand_sig,
                    )
                    builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                    builder_messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Duplicate-diff guard: this exact edit ({cand_sig}) already rolled back in a "
                                "prior round (see attempt_history). Do NOT re-submit an identical rejected edit; "
                                "consult wiki_cards or use grep/read_files to inspect downstream callers/constructors "
                                "and propose a genuinely different edit."
                            ),
                        }
                    )
                    continue
                missing_grounding = self._unverified_edit_paths(raw_edits_preview, seen_files)
                if missing_grounding:
                    fetched_all: dict[str, str] = {}
                    fmeta_all: dict[str, dict[str, int]] = {}
                    numbered_all: dict[str, str] = {}
                    for rel_need, hint_start in missing_grounding[:3]:
                        f_one, m_one, n_one = self._read_requested_files_detailed([rel_need], start_line=hint_start, max_lines=160)
                        fmeta_all.update(m_one)
                        for k, v in f_one.items():
                            if k in n_one and pathlib.Path(k).suffix.lower() in CPP_EXTENSIONS:
                                numbered_all[k] = n_one[k]
                            else:
                                fetched_all[k] = v
                    seen_files.update(fetched_all.keys())
                    seen_files.update(numbered_all.keys())
                    self.ledger.append(
                        "builder_auto_read",
                        round=round_idx,
                        turn=inspect_turn + 1,
                        files=sorted(set(fetched_all.keys()) | set(numbered_all.keys())),
                    )
                    builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                    auto_payload: dict[str, Any] = {
                        "file_meta": fmeta_all,
                        "instruction": (
                            "Read-before-edit guard: one or more target files were unread or snippet/anchor "
                            "did not match verbatim. Use line_numbered_files with mode='line_range' "
                            "(start_line, end_line, expected_anchor, new_text) or copy old_text verbatim "
                            "from fetched_files, and re-emit your compact preflight+edits JSON."
                        ),
                    }
                    if fetched_all:
                        auto_payload["fetched_files"] = fetched_all
                    if numbered_all:
                        auto_payload["line_numbered_files"] = numbered_all
                    builder_messages.append({"role": "user", "content": json.dumps(auto_payload, ensure_ascii=False)})
                    continue
                ambig = self._ambiguous_edit_details(raw_edits_preview)
                if ambig:
                    self.ledger.append("builder_ambiguous_edit_redirect", round=round_idx, turn=inspect_turn + 1, matches=ambig)
                    builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                    builder_messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Ambiguous snippet in {', '.join(ambig)}; set \"replace_all\": true on the edit "
                                "object to update all identical occurrences consistently, or use mode='line_range' "
                                "with exact start_line/end_line, and re-emit your preflight+edits JSON."
                            ),
                        }
                    )
                    continue
            break
        return proposal, b_rec

    def _evaluate_gates_and_review(
        self,
        *,
        round_idx: int,
        round_dir: pathlib.Path,
        contract_sha: str,
        clean_start: bool,
        changed_files: list[str],
        diff_text: str,
        builder_sid: str,
        outcome: EvaluationOutcome,
    ) -> tuple[GateReport, ReviewerVerdict, str, list[str]]:
        """Run all 24 deterministic gates, invoke an isolated Reviewer, and enforce mechanical overrides."""
        contract = self.cfg.contract
        ws = self.cfg.workspace_dir
        reviewer_sid = self.backend.new_isolated_session_id(f"reviewer-r{round_idx:02d}")
        live_ok, live_events, _ = self.ledger.verify_live()

        pre_review_ctx = GateContext(
            contract=contract,
            contract_expected_sha256=contract_sha,
            workspace_dir=ws,
            round_dir=round_dir,
            target_repo_dir=self.cfg.target_repo,
            changed_files=changed_files,
            diff_text=diff_text,
            clean_round_start=clean_start,
            build_ok=outcome.build_ok,
            build_detail=outcome.build_detail,
            ldd_has_torch=outcome.ldd_has_torch,
            oracle_prompts_passed=outcome.oracle_prompts_passed,
            oracle_prompts_total=outcome.oracle_prompts_total,
            oracle_bit_exact=outcome.oracle_bit_exact,
            dynamic_seq_len_passed=outcome.dynamic_seq_len_passed,
            batch1_and_batch4_parity=outcome.batch1_and_batch4_parity,
            zero_nan_crash_oom=outcome.zero_nan_crash_oom,
            baseline_quality_non_regression=outcome.baseline_quality_non_regression,
            gpu_preflight_idle=outcome.gpu_preflight_idle,
            paired_ab_completed=outcome.paired_ab_completed,
            paired_ab_pairs=outcome.paired_ab_pairs,
            vram_peak_tracked=outcome.vram_peak_tracked,
            baseline_metrics=outcome.baseline_metrics,
            candidate_metrics=outcome.candidate_metrics,
            gains=outcome.gains,
            ledger_chain_ok=live_ok,
            ledger_events=live_events,
            llm_endpoint=self.backend.base_url,
            builder_session_id=builder_sid,
            reviewer_session_id=reviewer_sid,
            reviewer_saw_builder_cot=False,
            patch_apply_check_ok=outcome.patch_apply_check_ok,
            edge_oci_ready=outcome.edge_oci_ready,
        )
        gate_report: GateReport = evaluate_all_24_gates(pre_review_ctx)
        (round_dir / "gates_24.json").write_text(
            json.dumps(gate_report.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        self.ledger.append("gates_24_evaluated", round=round_idx, **gate_report.to_dict())

        # Reviewer receives ONLY diff + 24-gate report + oracle/profiler deltas (NO Builder CoT!)
        reviewer_payload = {
            "round": round_idx,
            "git_diff": diff_text[:6000],
            "gates_24_report": gate_report.to_dict(),
            "evaluation_summary": outcome.to_summary_dict(),
            "contract_promotion_criteria": {
                "min_composite_gain": contract.min_composite_gain,
                "min_memory_gain": contract.min_memory_gain,
                "oracle_require_bit_exact": contract.oracle_require_bit_exact,
            },
        }
        try:
            rev_obj, r_rec = self.backend.chat_json(
                [
                    {"role": "system", "content": REVIEWER_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(reviewer_payload, ensure_ascii=False)},
                ],
                role="reviewer",
                session_id=reviewer_sid,
                temperature=0.0,
            )
            raw_verdict = str(rev_obj.get("verdict", "REJECT")).strip().upper()
            verdict = ReviewerVerdict(raw_verdict) if raw_verdict in ReviewerVerdict._value2member_map_ else ReviewerVerdict.REJECT
            critique = str(rev_obj.get("critique", ""))
            risk_flags = list(rev_obj.get("risk_flags") or [])
        except Exception as exc:
            verdict = ReviewerVerdict.REJECT
            critique = f"Reviewer parse error: {exc}"
            risk_flags = ["REVIEWER_PARSE_ERROR"]
            r_rec = None

        # HARD HUMANIZE INVARIANT: Mechanical 24 gates ALWAYS override LLM optimism!
        overridden = False
        if verdict == ReviewerVerdict.COMPLETE and not gate_report.all_passed:
            verdict = ReviewerVerdict.REVISE
            overridden = True
            critique = (
                f"Mechanical gate override: cannot COMPLETE while failed_gates="
                f"{[g.gate_id for g in gate_report.failed_gates]}. {critique}"
            )
        security_block_gates = frozenset({"G-STATE-01", "G-STATE-02", "G-AUDIT-01", "G-AUDIT-02", "G-AUDIT-03"})
        failed_gate_ids = {g.gate_id for g in gate_report.failed_gates}
        if (
            verdict == ReviewerVerdict.BLOCK
            and not outcome.build_ok
            and not (failed_gate_ids & security_block_gates)
        ):
            verdict = ReviewerVerdict.REJECT
            overridden = True
            critique = (
                "Mechanical verdict guard: downgraded BLOCK->REJECT on routine build error "
                "(zero security/contract/audit violations); rolling back cleanly to continue evolution. "
                f"{critique}"
            )

        self.ledger.append(
            "reviewer_verdict",
            round=round_idx,
            reviewer_session_id=reviewer_sid,
            verdict=verdict.value,
            mechanical_override=overridden,
            critique=critique,
            risk_flags=risk_flags,
            tokens=r_rec.total_tokens if r_rec else 0,
        )
        return gate_report, verdict, critique, risk_flags

    def _compute_cumulative_gains(
        self,
        v0_baseline: dict[str, Any],
        parent_cum_gains: dict[str, float],
        outcome: EvaluationOutcome,
    ) -> dict[str, Any]:
        """Compute cumulative gains vs v0_baseline (directly from metrics when available, else compounded)."""
        contract = self.cfg.contract
        req_keys = (
            ("tpot_short_ms", "decode_short_tok_s", "peak_rss_mib")
            if contract.target_device == "cpu"
            else ("tpot_short_ms", "decode_short_tok_s", "peak_vram_mib")
        )
        has_canonical_metrics = all(
            (float(v0_baseline.get(k) or 0.0) > 0.0 and float(outcome.candidate_metrics.get(k) or 0.0) > 0.0)
            for k in req_keys
        )
        if has_canonical_metrics:
            from ..rsibench.cleanroom import compute_composite_gains

            return compute_composite_gains(v0_baseline, outcome.candidate_metrics, device=contract.target_device)
        return {
            "L": round(parent_cum_gains["L"] * float(outcome.gains.get("L", 1.0)), 4),
            "T": round(parent_cum_gains["T"] * float(outcome.gains.get("T", 1.0)), 4),
            "M": round(parent_cum_gains["M"] * float(outcome.gains.get("M", 1.0)), 4),
            "G": round(parent_cum_gains["G"] * float(outcome.gains.get("G", 1.0)), 4),
        }

    def _attribute_effective_layer(self, changed_files: list[str], fallback_layer: str) -> tuple[str, set[str]]:
        """Mechanically attribute the RSIBench layer strictly from actual edited file paths."""
        allowed = self.cfg.contract.allowed_layers
        touched_layers = {classify_rsibench_layer(f) for f in changed_files}
        for candidate in ("kernel", "build_runtime", "engine"):
            if candidate in touched_layers and candidate in allowed:
                return candidate, touched_layers
        return (fallback_layer or allowed[0]), touched_layers

    def _finalize_stage3(
        self,
        *,
        contract_sha: str,
        rounds_executed: int,
        accepted_commits: list[str],
        final_state: str,
        series_metrics: list[dict[str, Any]],
        baseline_profile: dict[str, Any],
        archive: ParetoArchive,
    ) -> RLCRRunSummary:
        """Stage 3: save Pareto archive, export cumulative patch, synthesize edge profiles, and seal ledger."""
        ws = self.cfg.workspace_dir
        contract = self.cfg.contract
        archive.save(ws / "pareto_archive.json")
        patch_path = self._export_cumulative_patch()
        autotune_out: dict[str, Any] = {}
        if self.autotuner_fn is not None:
            autotune_out = self.autotuner_fn(baseline_profile, ws / "edge_autotuned")
        self.ledger.append(
            "stage3_autotune_export",
            accepted_commits=accepted_commits,
            cumulative_patch=str(patch_path),
            autotune=autotune_out,
        )
        fin = self.ledger.finalize(
            run_id=contract.run_id,
            final_state=final_state,
            accepted_commits=accepted_commits,
            total_tokens=self.backend.total_tokens,
            total_llm_s=self.backend.total_latency_s,
        )
        summary = RLCRRunSummary(
            run_id=contract.run_id,
            contract_sha256=contract_sha,
            rounds_executed=rounds_executed,
            accepted_commits=accepted_commits,
            final_state=final_state,
            cumulative_patch_path=str(patch_path),
            ledger_head=fin["head"],
            ledger_events=fin["events"],
            series_metrics=series_metrics,
            total_tokens=self.backend.total_tokens,
            total_llm_s=self.backend.total_latency_s,
        )
        (ws / "run_summary.json").write_text(
            json.dumps(summary.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return summary

    def run(self) -> RLCRRunSummary:
        """Execute Stage 1 (Research) -> Stage 2 (RLCR Iterate) -> Stage 3 (Autotune & Export)."""
        ws = self.cfg.workspace_dir
        ws.mkdir(parents=True, exist_ok=True)
        contract = self.cfg.contract

        # ================= STAGE 1: RESEARCH & FREEZE CONTRACT =================
        probe = self.backend.probe_server()
        self.ledger.append("stage1_server_probe", **probe)

        frozen = freeze_contract(ws, contract)
        contract_sha = frozen["sha256"]
        self.ledger.append(
            "stage1_contract_frozen",
            run_id=contract.run_id,
            contract_sha256=contract_sha,
            target_device=contract.target_device,
            allowed_layers=list(contract.allowed_layers),
        )

        baseline_profile = self.baseline_profiler_fn()
        (ws / "baseline_profile.json").write_text(
            json.dumps(baseline_profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        wiki_cards = self.wiki_query_fn(contract.target_device) if self.wiki_query_fn else []
        self.ledger.append(
            "stage1_research_complete",
            baseline_metrics=baseline_profile,
            wiki_cards=[c.get("id", "") for c in wiki_cards],
        )

        v0_baseline = dict(baseline_profile)
        parent_cum_gains: dict[str, float] = {"L": 1.0, "T": 1.0, "M": 1.0, "G": 1.0}
        series_metrics: list[dict[str, Any]] = [
            {"version": "v0_baseline", "round": 0, "metrics": dict(v0_baseline), "gains": {"L": 1.0, "T": 1.0, "M": 1.0, "G": 1.0}}
        ]
        archive = ParetoArchive(allowed_layers=contract.allowed_layers)
        archive.add(
            ArchiveEntry(
                entry_id="v0_baseline",
                parent_id=None,
                round_idx=0,
                commit_sha=contract.baseline_commit,
                layer=contract.allowed_layers[0],
                speedup=1.0,
                vram_mib=float(baseline_profile.get("peak_vram_mib") or 0.0),
                vram_efficiency=1.0,
                accuracy_score=1.0,
                composite_g=1.0,
                gates_passed=24,
                promoted=True,
                notes="Pinned upstream baseline",
            )
        )
        current_parent_id = "v0_baseline"
        accepted_commits: list[str] = []
        attempt_history: list[dict[str, Any]] = []
        rejected_edit_sigs: set[str] = set()
        prior_critique = ""
        consecutive_builder_errors = 0
        final_state = "BUDGET_EXHAUSTED"
        rounds_executed = 0

        # ================= STAGE 2: RLCR ITERATION LOOP =================
        for round_idx in range(1, contract.max_rounds + 1):
            if self.backend.total_tokens >= contract.max_tokens_budget:
                self.ledger.append("stage2_token_budget_reached", total_tokens=self.backend.total_tokens)
                break
            rounds_executed = round_idx
            round_dir = ws / f"round_{round_idx:02d}"
            round_dir.mkdir(parents=True, exist_ok=True)
            clean_start = self._git_is_clean()
            if not clean_start:
                self._rollback()
                clean_start = self._git_is_clean()

            ucb_guidance = archive.select_next_parent_and_layer()
            rec_layer = str(ucb_guidance.get("recommended_layer") or contract.allowed_layers[0])
            round_max_tokens = (
                self.cfg.kernel_max_tokens if rec_layer == "kernel" else self.cfg.builder_max_tokens
            )
            round_temp = round(min(0.15 + 0.1 * consecutive_builder_errors, 0.45), 2)

            repo_index = self._build_repo_index()
            snippets, numbered_snippets = self._collect_target_snippets(preferred_layer=rec_layer)
            builder_sid = self.backend.new_isolated_session_id(f"builder-r{round_idx:02d}")
            self.ledger.append(
                "round_start",
                round=round_idx,
                builder_session_id=builder_sid,
                clean_start=clean_start,
                recommended_layer=rec_layer,
                max_tokens=round_max_tokens,
            )

            # 2A. Builder Multi-Turn Inspection + Proposal
            init_payload = self._build_builder_initial_payload(
                contract_sha=contract_sha,
                baseline_profile=baseline_profile,
                wiki_cards=wiki_cards,
                ucb_guidance=ucb_guidance,
                rec_layer=rec_layer,
                prior_critique=prior_critique,
                attempt_history=attempt_history,
                repo_index=repo_index,
                snippets=snippets,
                numbered_snippets=numbered_snippets,
            )
            seen_files: set[str] = set(snippets.keys()) | set(numbered_snippets.keys())
            try:
                proposal, b_rec = self._run_builder_turn_loop(
                    round_idx=round_idx,
                    builder_sid=builder_sid,
                    rec_layer=rec_layer,
                    round_temp=round_temp,
                    round_max_tokens=round_max_tokens,
                    init_payload=init_payload,
                    seen_files=seen_files,
                    rejected_edit_sigs=rejected_edit_sigs,
                )
                consecutive_builder_errors = 0
            except JSONTruncationError as exc:
                consecutive_builder_errors += 1
                self.ledger.append(
                    "builder_truncation_recovery",
                    round=round_idx,
                    recovered=False,
                    finish_reason=exc.finish_reason,
                    completion_tokens=exc.completion_tokens,
                    max_tokens=exc.max_tokens,
                )
                self.ledger.append("builder_error", round=round_idx, session_id=builder_sid, error=str(exc))
                attempt_history.append({"round": round_idx, "status": "builder_truncated", "error": str(exc)[:240]})
                prior_critique = (
                    "Previous Builder JSON was truncated mid-output. Do NOT emit whole files or long old_text strings; "
                    "first call grep/read_files on ONE focused hotspot, then emit a compact mode='line_range' "
                    "(start_line, end_line, expected_anchor, new_text) or mode='unified_diff' edit touching <=30 lines."
                )
                continue
            except Exception as exc:
                consecutive_builder_errors += 1
                self.ledger.append("builder_error", round=round_idx, session_id=builder_sid, error=str(exc))
                attempt_history.append({"round": round_idx, "status": "builder_error", "error": str(exc)[:240]})
                prior_critique = (
                    f"Previous round failed JSON parsing ({str(exc)[:140]}). Keep preflight concise and use "
                    "compact mode='line_range' or mode='search_replace' edits on a single verified target."
                )
                continue

            self.ledger.append(
                "builder_proposal",
                round=round_idx,
                session_id=b_rec.session_id,
                tokens=b_rec.total_tokens,
                latency_s=b_rec.latency_s,
            )

            pf_raw = proposal.get("preflight") or {}
            pf_rec = PreFlightRecord(
                contract_sha_ack=str(pf_raw.get("contract_sha_ack", "")),
                target_device_ack=str(pf_raw.get("target_device_ack", "")),
                allowed_layers_ack=list(pf_raw.get("allowed_layers_ack") or []),
                inspected_files=list(pf_raw.get("inspected_files") or []),
                baseline_hotspot_ack=str(pf_raw.get("baseline_hotspot_ack", "")),
                hypothesis=str(pf_raw.get("hypothesis", "")),
                selected_layer=str(pf_raw.get("selected_layer", "")),
                wiki_cards_consulted=list(pf_raw.get("wiki_cards_consulted") or []),
            )
            pf_res = run_preflight_gate(contract, baseline_profile, pf_rec)
            (round_dir / "preflight.json").write_text(
                json.dumps(pf_res.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            self.ledger.append("preflight_result", round=round_idx, **pf_res.to_dict())
            if not pf_res.passed:
                attempt_history.append({"round": round_idx, "status": "preflight_failed", "failures": pf_res.failures})
                prior_critique = f"Round {round_idx} PreFlight failed: {'; '.join(pf_res.failures)}"
                continue

            # 2B. Apply AST-/Delimiter- & Scope-Guarded Multi-Mode Hunks
            raw_edits = proposal.get("edits") or []
            try:
                hunks = parse_edit_hunks_from_raw(raw_edits)
                applied = apply_edit_hunks(
                    self.cfg.target_repo,
                    hunks,
                    allowed_prefixes=contract.allowed_prefixes,
                    forbidden_prefixes=contract.forbidden_prefixes,
                    max_hunk_lines=self.cfg.max_hunk_lines,
                )
            except Exception as exc:
                self._rollback()
                self.ledger.append("edit_rejected", round=round_idx, error=str(exc))
                attempt_history.append({"round": round_idx, "status": "edit_rejected", "error": str(exc)[:240]})
                prior_critique = f"Round {round_idx} edit rejected: {str(exc)[:240]}"
                continue

            changed_files = [a.path for a in applied]
            diff_text = git_diff_text(self.cfg.target_repo) if (self.cfg.target_repo / ".git").exists() else "\n".join(
                f"--- a/{h.path}\n+++ b/{h.path}\n{h.patch or ('-' + h.old_text + '\n+' + h.new_text)}" for h in hunks
            )
            (round_dir / "candidate.diff").write_text(diff_text, encoding="utf-8", newline="\n")
            self.ledger.append(
                "edit_applied",
                round=round_idx,
                files=changed_files,
                modes=sorted({a.mode for a in applied}),
                provenance=[
                    {"path": a.path, "mode": a.mode, "before_sha256": a.before_sha256, "after_sha256": a.after_sha256}
                    for a in applied
                ],
            )

            # 2C. RSIBench Build + Quality Oracle + Paired A/B Evaluation
            outcome = self.evaluator_fn(self.cfg.target_repo, round_dir, round_idx)
            (round_dir / "eval_outcome.json").write_text(
                json.dumps(outcome.to_summary_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            # 2D. 24 Deterministic Mechanical Gates + Independent Reviewer
            gate_report, verdict, critique, _risk_flags = self._evaluate_gates_and_review(
                round_idx=round_idx,
                round_dir=round_dir,
                contract_sha=contract_sha,
                clean_start=clean_start,
                changed_files=changed_files,
                diff_text=diff_text,
                builder_sid=builder_sid,
                outcome=outcome,
            )
            attempt_history.append(
                {
                    "round": round_idx,
                    "files_edited": changed_files,
                    "gates_passed": f"{gate_report.passed_count}/{gate_report.total}",
                    "failed_gates": [g.gate_id for g in gate_report.failed_gates],
                    "candidate_vram_mib": outcome.candidate_metrics.get("peak_vram_mib"),
                    "gains": dict(outcome.gains),
                    "reviewer_verdict": verdict.value,
                    "critique": critique[:300],
                }
            )

            # 2E. Promote or Rollback + Update RSIBench Pareto UCB Archive
            promoted_flag = bool(verdict == ReviewerVerdict.COMPLETE and gate_report.all_passed)
            acc_score = (
                float(outcome.oracle_prompts_passed) / float(max(1, outcome.oracle_prompts_total))
                if outcome.oracle_prompts_total > 0
                else 0.0
            )
            inc_g = float(outcome.gains.get("G", 1.0))
            inc_m = float(outcome.gains.get("M", 1.0))
            cum_gains = self._compute_cumulative_gains(v0_baseline, parent_cum_gains, outcome)
            effective_layer, touched_layers = self._attribute_effective_layer(changed_files, pf_rec.selected_layer)

            entry_commit = ""
            if promoted_flag:
                commit_sha = self._git_commit_round(round_idx, pf_rec.hypothesis, outcome.gains)
                entry_commit = commit_sha
                accepted_commits.append(commit_sha)
                series_metrics.append(
                    {
                        "version": f"v{len(accepted_commits)}_round{round_idx:02d}",
                        "round": round_idx,
                        "commit": commit_sha,
                        "layer": effective_layer,
                        "layers_touched": sorted(touched_layers),
                        "files": list(changed_files),
                        "edit_modes": sorted({a.mode for a in applied}),
                        "hypothesis": pf_rec.hypothesis[:160],
                        "metrics": dict(outcome.candidate_metrics),
                        "gains": dict(cum_gains),
                    }
                )
                vram_now = float(outcome.candidate_metrics.get("peak_vram_mib") or 0.0)
                baseline_profile = {
                    **outcome.candidate_metrics,
                    "device": contract.target_device,
                    "bottleneck": "vram" if vram_now > 23000.0 else "decode",
                }
                if outcome.observed_engine_config:
                    baseline_profile["observed_engine_config"] = dict(outcome.observed_engine_config)
                prior_critique = f"Round {round_idx} promoted ({commit_sha[:10]}). Look for next orthogonal gain."
                self.ledger.append(
                    "round_promoted",
                    round=round_idx,
                    commit=commit_sha,
                    layer=effective_layer,
                    layers_touched=sorted(touched_layers),
                    gains=outcome.gains,
                    cumulative_gains=cum_gains,
                )
                final_state = "PROMOTED"
            elif verdict == ReviewerVerdict.BLOCK:
                self._rollback()
                self.ledger.append("round_blocked", round=round_idx, critique=critique)
                final_state = "BLOCKED"
                break
            else:
                self._rollback()
                rejected_edit_sigs.add(self._edit_signature(raw_edits))
                zero_delta_diag = ""
                if outcome.build_ok and abs(inc_g - 1.0) < 0.005 and abs(inc_m - 1.0) < 0.005:
                    zero_delta_diag = (
                        " [Zero-delta diagnostic: the previous edit compiled and passed parity but changed "
                        "neither VRAM nor latency (G≈1.0, M≈1.0), which usually means the edited default or "
                        "parameter is overridden at another call site or sits on an inactive path. Run "
                        '{"action":"grep","pattern":"<symbol>"} to locate ALL definitions/callers across files before editing.]'
                    )
                prior_critique = critique + zero_delta_diag
                self.ledger.append("round_rolled_back", round=round_idx, verdict=verdict.value, critique=prior_critique)

            entry_id = f"round_{round_idx:02d}"
            archive.add(
                ArchiveEntry(
                    entry_id=entry_id,
                    parent_id=current_parent_id,
                    round_idx=round_idx,
                    commit_sha=entry_commit or contract.baseline_commit,
                    layer=effective_layer,
                    speedup=float(cum_gains.get("T", 1.0)),
                    vram_mib=float(outcome.candidate_metrics.get("peak_vram_mib") or 0.0),
                    vram_efficiency=float(cum_gains.get("M", 1.0)),
                    accuracy_score=acc_score,
                    composite_g=float(cum_gains.get("G", 1.0)),
                    gates_passed=gate_report.passed_count,
                    gates_total=gate_report.total,
                    promoted=promoted_flag,
                    notes=pf_rec.hypothesis[:160],
                ),
                marginal_reward=max(0.0, inc_g - 1.0),
            )
            if promoted_flag:
                current_parent_id = entry_id
                parent_cum_gains = {
                    "L": float(cum_gains.get("L", 1.0)),
                    "T": float(cum_gains.get("T", 1.0)),
                    "M": float(cum_gains.get("M", 1.0)),
                    "G": float(cum_gains.get("G", 1.0)),
                }
            archive.save(ws / "pareto_archive.json")
            self.ledger.append("pareto_archive_updated", round=round_idx, **archive.select_next_parent_and_layer())

        # ================= STAGE 3: AUTOTUNE & EXPORT =================
        return self._finalize_stage3(
            contract_sha=contract_sha,
            rounds_executed=rounds_executed,
            accepted_commits=accepted_commits,
            final_state=final_state,
            series_metrics=series_metrics,
            baseline_profile=baseline_profile,
            archive=archive,
        )
