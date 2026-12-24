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

from ..backend import LocalInfiniLMBackend
from ..edit import EditHunk, apply_edit_hunks, git_changed_files, git_diff_text, git_reset_hard_clean
from ..rsibench.pareto_archive import ArchiveEntry, ParetoArchive
from .contract import PlanContract, freeze_contract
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
    "You are the Builder agent inside InfiniEvoAgent v5.1 (Humanize Judgement Engineering). "
    "You optimize an edge inference engine strictly inside the frozen PlanContract allowed scope. "
    "You MUST ground every proposal in observed profiler telemetry and target source files. "
    "Never modify tests, verification harnesses, or honor-code compliance files. "
    "Always reply ONLY with valid JSON matching the requested schema."
)

REVIEWER_SYSTEM_PROMPT = (
    "You are an Independent Reviewer agent inside InfiniEvoAgent v5.1. "
    "You run in a completely isolated context window and NEVER trust Builder narratives. "
    "Evaluate ONLY the unified git diff, the 24 deterministic mechanical gate results, "
    "the quality parity oracle, and measured profiler deltas. "
    "Reply ONLY with valid JSON: {\"verdict\": \"COMPLETE|REVISE|REJECT|BLOCK\", "
    "\"critique\": \"concise technical feedback\", \"risk_flags\": [\"...\"]}. "
    "You MUST NOT emit COMPLETE if any blocking mechanical gate failed."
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

    def _build_repo_index(self, max_entries: int = 240) -> list[str]:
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
        """Safely read raw verbatim slices + line-range metadata strictly after canonical path resolution."""
        out: dict[str, str] = {}
        meta: dict[str, dict[str, int]] = {}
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
            slice_text = "\n".join(window)
            if len(slice_text) > self.cfg.repo_files_snippet_limit:
                if s > 1:
                    slice_text = slice_text[: self.cfg.repo_files_snippet_limit]
                else:
                    half = self.cfg.repo_files_snippet_limit // 2
                    slice_text = (
                        slice_text[:half]
                        + "\n# ... [middle truncated; call read_files with start_line=N or grep] ...\n"
                        + slice_text[-half:]
                    )
            out[rel] = slice_text
            meta[rel] = {
                "start_line": s,
                "end_line": min(total_lines, s + len(window) - 1) if window else s,
                "total_lines": total_lines,
            }
        return out, meta

    def _read_requested_files(
        self,
        rel_paths: list[str],
        *,
        start_line: int = 1,
        max_lines: int = 400,
    ) -> dict[str, str]:
        out, _ = self._read_requested_files_with_meta(rel_paths, start_line=start_line, max_lines=max_lines)
        return out

    def _collect_target_snippets(self, max_files: int = 4) -> dict[str, str]:
        """Read compact verbatim snippets of initial candidate files inside allowed_prefixes."""
        raw = self._read_requested_files(self._build_repo_index(max_entries=max_files), max_lines=160)
        return {k: v[:4000] for k, v in raw.items()}

    @staticmethod
    def _edit_signature(raw_edits: list[Any]) -> str:
        norm = sorted(
            (
                str(e.get("path", "")).replace("\\", "/").lstrip("/"),
                str(e.get("old_text", "")),
                str(e.get("new_text", "")),
            )
            for e in raw_edits
            if isinstance(e, dict)
        )
        return hashlib.sha256(json.dumps(norm, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]

    def _unverified_edit_paths(self, raw_edits: list[Any], seen_files: set[str]) -> list[str]:
        """Return canonical allowed target paths whose file was unread or whose old_text is not found verbatim."""
        need_read: list[str] = []
        for item in raw_edits:
            if not isinstance(item, dict):
                continue
            rel, fp, err = self._resolve_allowed_file(str(item.get("path", "")))
            if err is not None or fp is None or not rel or rel in need_read:
                continue
            if not fp.is_file():
                continue
            old_text = str(item.get("old_text", ""))
            txt = fp.read_text(encoding="utf-8", errors="replace")
            if rel not in seen_files or not old_text or old_text not in txt:
                need_read.append(rel)
        return need_read

    def _ambiguous_edit_details(self, raw_edits: list[Any]) -> list[str]:
        """Return diagnostic strings for canonical allowed edits matching >1 occurrence when replace_all is false."""
        ambig: list[str] = []
        for item in raw_edits:
            if not isinstance(item, dict) or bool(item.get("replace_all", False)):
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

            repo_index = self._build_repo_index()
            snippets = self._collect_target_snippets()
            builder_sid = self.backend.new_isolated_session_id(f"builder-r{round_idx:02d}")
            self.ledger.append("round_start", round=round_idx, builder_session_id=builder_sid, clean_start=clean_start)

            # 2A. Builder Multi-Turn Read-Only Inspection + Plan-Comprehension PreFlight + Proposal
            builder_messages: list[dict[str, str]] = [
                {"role": "system", "content": BUILDER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "task": (
                                "Before proposing edits, you may run read-only inspection turns (up to 4 turns): "
                                '{"action":"grep","pattern":"<symbol_or_regex>","path_prefix":"optional/dir"} to locate where '
                                "defaults/symbols are defined or overridden across files, and "
                                '{"action":"read_files","files":["rel/path"],"start_line":1} to read verbatim source windows '
                                "(check file_meta.total_lines for large files!). Especially if a prior edit had no metric effect, "
                                "grep across files to check whether a caller/constructor overrides the default. "
                                "When ready, reply with preflight+edits matching required_json_schema."
                            ),
                            "frozen_contract": contract.canonical_payload(),
                            "contract_sha256": contract_sha,
                            "baseline_profile": baseline_profile,
                            "wiki_cards": wiki_cards[:4],
                            "pareto_ucb_guidance": archive.select_next_parent_and_layer(),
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
                                        "path": "relative/path",
                                        "old_text": "exact existing snippet",
                                        "new_text": "replacement snippet",
                                        "replace_all": False,
                                    }
                                ],
                            },
                        },
                        ensure_ascii=False,
                    ),
                },
            ]
            proposal: dict[str, Any] = {}
            b_rec = None
            seen_files: set[str] = set(snippets.keys())
            try:
                for inspect_turn in range(5):
                    proposal, b_rec = self.backend.chat_json(
                        builder_messages,
                        role="builder",
                        session_id=builder_sid,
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
                        builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                        builder_messages.append(
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "grep_matches": hits,
                                        "instruction": "Use read_files with start_line near a match to inspect verbatim code, or emit your final preflight+edits JSON.",
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        )
                        continue
                    if act == "read_files" and inspect_turn < 4:
                        req_files = list(proposal.get("files") or [])
                        start_ln = int(proposal.get("start_line") or 1)
                        fetched, fmeta = self._read_requested_files_with_meta(req_files, start_line=start_ln)
                        seen_files.update(fetched.keys())
                        self.ledger.append("builder_inspect", round=round_idx, turn=inspect_turn + 1, files=list(fetched.keys()), start_line=start_ln)
                        builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                        builder_messages.append(
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "fetched_files": fetched,
                                        "file_meta": fmeta,
                                        "instruction": "Copy old_text verbatim from fetched_files and emit either another grep/read_files request or the final preflight+edits JSON.",
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        )
                        continue
                    # Humanize empty-edit in-turn redirect: guide Builder to grep/read_files instead of burning round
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
                                    '{"action":"read_files","files":["rel/path"],"start_line":1}; '
                                    "otherwise emit >=1 concrete edit hunk."
                                ),
                            }
                        )
                        continue
                    # Humanize duplicate-rejected-diff guard: block identical retries in-turn
                    if isinstance(raw_edits_preview, list) and raw_edits_preview and inspect_turn < 4:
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
                    # Humanize read-before-edit safeguard: auto-supply verbatim file text if Builder guessed old_text
                    if isinstance(raw_edits_preview, list) and raw_edits_preview and inspect_turn < 4:
                        missing_grounding = self._unverified_edit_paths(raw_edits_preview, seen_files)
                        if missing_grounding:
                            fetched, fmeta = self._read_requested_files_with_meta(missing_grounding, start_line=1)
                            seen_files.update(fetched.keys())
                            self.ledger.append(
                                "builder_auto_read",
                                round=round_idx,
                                turn=inspect_turn + 1,
                                files=list(fetched.keys()),
                            )
                            builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                            builder_messages.append(
                                {
                                    "role": "user",
                                    "content": json.dumps(
                                        {
                                            "fetched_files": fetched,
                                            "file_meta": fmeta,
                                            "instruction": (
                                                "Read-before-edit guard: one or more target files were unread or old_text "
                                                "did not match verbatim. Copy old_text verbatim from fetched_files (or call "
                                                "read_files with start_line / grep if the target line is in the middle of a large file) "
                                                "and re-emit your preflight+edits JSON."
                                            ),
                                        },
                                        ensure_ascii=False,
                                    ),
                                }
                            )
                            continue
                    # Humanize ambiguous-snippet in-turn redirect: offer replace_all=true or more context
                    if isinstance(raw_edits_preview, list) and raw_edits_preview and inspect_turn < 4:
                        ambig = self._ambiguous_edit_details(raw_edits_preview)
                        if ambig:
                            self.ledger.append("builder_ambiguous_edit_redirect", round=round_idx, turn=inspect_turn + 1, matches=ambig)
                            builder_messages.append({"role": "assistant", "content": json.dumps(proposal, ensure_ascii=False)})
                            builder_messages.append(
                                {
                                    "role": "user",
                                    "content": (
                                        f"Ambiguous snippet in {', '.join(ambig)}; set \"replace_all\": true on the edit "
                                        "object to update all identical occurrences consistently, or include surrounding "
                                        "class/def lines to target one occurrence, and re-emit your preflight+edits JSON."
                                    ),
                                }
                            )
                            continue
                    break
            except Exception as exc:
                self.ledger.append("builder_error", round=round_idx, session_id=builder_sid, error=str(exc))
                attempt_history.append({"round": round_idx, "status": "builder_error", "error": str(exc)[:240]})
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
                continue

            # 2B. Apply AST- & Scope-Guarded Hunks
            raw_edits = proposal.get("edits") or []
            try:
                hunks = [
                    EditHunk(
                        path=str(e["path"]),
                        old_text=str(e["old_text"]),
                        new_text=str(e["new_text"]),
                        replace_all=bool(e.get("replace_all", False)),
                    )
                    for e in raw_edits
                ]
                applied = apply_edit_hunks(
                    self.cfg.target_repo,
                    hunks,
                    allowed_prefixes=contract.allowed_prefixes,
                    forbidden_prefixes=contract.forbidden_prefixes,
                )
            except Exception as exc:
                self._rollback()
                self.ledger.append("edit_rejected", round=round_idx, error=str(exc))
                attempt_history.append({"round": round_idx, "status": "edit_rejected", "error": str(exc)[:240]})
                continue

            changed_files = [a.path for a in applied]
            diff_text = git_diff_text(self.cfg.target_repo) if (self.cfg.target_repo / ".git").exists() else "\n".join(
                f"--- a/{h.path}\n+++ b/{h.path}\n-{h.old_text}\n+{h.new_text}" for h in hunks
            )
            (round_dir / "candidate.diff").write_text(diff_text, encoding="utf-8", newline="\n")
            self.ledger.append(
                "edit_applied",
                round=round_idx,
                files=changed_files,
                provenance=[
                    {"path": a.path, "before_sha256": a.before_sha256, "after_sha256": a.after_sha256}
                    for a in applied
                ],
            )

            # 2C. RSIBench Build + Quality Oracle + Paired A/B Evaluation
            outcome = self.evaluator_fn(self.cfg.target_repo, round_dir, round_idx)
            (round_dir / "eval_outcome.json").write_text(
                json.dumps(outcome.to_summary_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            # 2D. Independent Reviewer (STRICTLY FRESH SESSION — ZERO BUILDER CoT!)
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
            inc_l = float(outcome.gains.get("L", 1.0))
            inc_t = float(outcome.gains.get("T", 1.0))
            inc_m = float(outcome.gains.get("M", 1.0))
            inc_g = float(outcome.gains.get("G", 1.0))
            req_keys = ("tpot_short_ms", "decode_short_tok_s", "peak_rss_mib") if contract.target_device == "cpu" else ("tpot_short_ms", "decode_short_tok_s", "peak_vram_mib")
            has_canonical_metrics = all(
                (float(v0_baseline.get(k) or 0.0) > 0.0 and float(outcome.candidate_metrics.get(k) or 0.0) > 0.0)
                for k in req_keys
            )
            if has_canonical_metrics:
                from ..rsibench.cleanroom import compute_composite_gains

                cum_gains = compute_composite_gains(v0_baseline, outcome.candidate_metrics, device=contract.target_device)
            else:
                cum_gains = {
                    "L": round(parent_cum_gains["L"] * inc_l, 4),
                    "T": round(parent_cum_gains["T"] * inc_t, 4),
                    "M": round(parent_cum_gains["M"] * inc_m, 4),
                    "G": round(parent_cum_gains["G"] * inc_g, 4),
                }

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
                        "metrics": dict(outcome.candidate_metrics),
                        "gains": dict(cum_gains),
                    }
                )
                baseline_profile = dict(outcome.candidate_metrics)
                prior_critique = f"Round {round_idx} promoted ({commit_sha[:10]}). Look for next orthogonal gain."
                self.ledger.append("round_promoted", round=round_idx, commit=commit_sha, gains=outcome.gains, cumulative_gains=cum_gains)
                final_state = "PROMOTED"
            elif verdict == ReviewerVerdict.BLOCK:
                self._rollback()
                self.ledger.append("round_blocked", round=round_idx, critique=critique)
                final_state = "BLOCKED"
                break
            else:
                self._rollback()
                rejected_edit_sigs.add(self._edit_signature(raw_edits))
                prior_critique = critique
                self.ledger.append("round_rolled_back", round=round_idx, verdict=verdict.value, critique=critique)

            entry_id = f"round_{round_idx:02d}"
            archive.add(
                ArchiveEntry(
                    entry_id=entry_id,
                    parent_id=current_parent_id,
                    round_idx=round_idx,
                    commit_sha=entry_commit or contract.baseline_commit,
                    layer=pf_rec.selected_layer or contract.allowed_layers[0],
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
