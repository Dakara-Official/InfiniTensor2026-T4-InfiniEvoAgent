"""Automatic InfiniWiki L3 Empirical Card Distillation from Cryptographically Verified RLCR Runs.

Security & Rule-1 invariants:
- REFUSES to distill from any run whose SHA-256 EventLedger fails `verify_hash_chain()`.
- Emits strictly generalizable empirical lessons (observed gate outcomes, hardware
  efficiency deltas, rollback root causes, diminishing-returns signals) — NEVER
  copies raw patch diffs or hardcoded magic target parameter assignments.
- Validates every emitted L3 card against `InfiniWiki.validate()` to guarantee
  valid YAML frontmatter, `confidence: L3`, and ZERO dead `related_cards` / `wiki://` links.
"""
from __future__ import annotations

import json
import pathlib
import re
from typing import Any

from infinievo.humanize.ledger import resolve_ledger_file, verify_hash_chain
from .wiki_cli import InfiniWiki


_DEVICE_HW_CARDS: dict[str, str] = {
    "cuda": "hw_nvidia_blackwell_pro6000",
    "metax": "hw_metax_c550",
    "ascend": "hw_ascend_910_9382",
    "cpu": "hw_edge_arm64_cpu",
}


def _sanitize_card_id(run_id: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", (run_id or "run").lower()).strip("_")
    return f"emp_{slug or 'rlcr'}"


def _sanitize_fm(val: str) -> str:
    return re.sub(r"[\r\n\t]+", " ", str(val or "")).strip()


def distill_l3_card_from_run(
    run_dir: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    *,
    base_wiki: InfiniWiki | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 chain on `run_dir` and distill a schema-valid L3 empirical card into `out_dir`."""
    rdir = pathlib.Path(run_dir).resolve()
    ok, n_events, head = verify_hash_chain(rdir)
    if not ok:
        raise ValueError(f"Refusing L3 distillation: SHA-256 hash chain verification failed for {rdir}")

    wiki = base_wiki or InfiniWiki()
    ledger_fp = resolve_ledger_file(rdir)
    events = [json.loads(ln) for ln in ledger_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    run_id = _sanitize_fm(rdir.name)
    device = "cuda"
    promoted_rounds: list[dict[str, Any]] = []
    rolled_back_rounds: list[dict[str, Any]] = []
    failed_gates_by_round: dict[Any, list[str]] = {}
    preflight_blocks = 0
    ambiguous_redirects = 0
    truncation_recoveries = 0
    total_tokens = 0

    for ev in events:
        kind = ev.get("kind", "")
        data = ev.get("data") or {}
        if kind == "stage1_contract_frozen":
            run_id = _sanitize_fm(str(data.get("run_id") or run_id))
            device = _sanitize_fm(str(data.get("target_device") or device)).lower()
        elif kind == "gates_24_evaluated":
            rnd = data.get("round")
            fg = [str(g) for g in (data.get("failed_gates") or []) if g]
            if not fg and isinstance(data.get("gates"), list):
                fg = [str(g.get("gate_id")) for g in data["gates"] if isinstance(g, dict) and not g.get("passed", True) and g.get("gate_id")]
            if fg:
                failed_gates_by_round[rnd] = fg
        elif kind == "round_promoted":
            promoted_rounds.append({"round": data.get("round"), "layer": _sanitize_fm(str(data.get("layer") or "")), "gains": data.get("gains") or {}})
        elif kind == "round_rolled_back":
            rnd = data.get("round")
            rolled_back_rounds.append(
                {
                    "round": rnd,
                    "verdict": _sanitize_fm(str(data.get("verdict") or "REJECT")),
                    "critique": _sanitize_fm(str(data.get("critique") or ""))[:180],
                    "failed_gates": list(failed_gates_by_round.get(rnd, [])),
                }
            )
        elif kind == "preflight_result" and not data.get("passed", True):
            preflight_blocks += 1
        elif kind == "builder_ambiguous_edit_redirect":
            ambiguous_redirects += 1
        elif kind == "builder_truncation_recovery" and data.get("recovered"):
            truncation_recoveries += 1
        elif kind == "final":
            total_tokens = int(data.get("total_tokens") or total_tokens)

    # Pick ONLY verified existing cards from base_wiki so zero dead links can ever occur
    hw_card = _DEVICE_HW_CARDS.get(device, "hw_metax_c550")
    candidate_related = [
        "opt_edge_memory_and_quantization",
        "arch_paged_kv_cache",
        hw_card,
    ]
    related_cards = [cid for cid in candidate_related if cid in wiki.cards]
    card_id = _sanitize_card_id(run_id)

    summary_path = rdir / "run_summary.json"
    vram_series_note = "Verified via chained EventLedger."
    throughput_note = ""
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        series = summary.get("series_metrics") or []
        if len(series) >= 2:
            m0 = series[0].get("metrics") or {}
            mn = series[-1].get("metrics") or {}
            v0 = float(m0.get("peak_vram_mib") or 0.0)
            vn = float(mn.get("peak_vram_mib") or 0.0)
            gn = float((series[-1].get("gains") or {}).get("G") or 1.0)
            if v0 > 0 and vn > 0:
                pct = (1.0 - vn / v0) * 100.0
                if vn < v0:
                    delta_str = f"dropped from {v0:.1f} MiB to {vn:.1f} MiB (-{pct:.2f}%)"
                elif vn > v0:
                    delta_str = f"increased from {v0:.1f} MiB to {vn:.1f} MiB (+{abs(pct):.2f}%)"
                else:
                    delta_str = f"remained steady at {vn:.1f} MiB (0.00%)"
                vram_series_note = (
                    f"Measured peak VRAM {delta_str} "
                    f"with composite G={gn:.4f} across {len(promoted_rounds)} promoted round(s)."
                )
            d0 = float(m0.get("decode_short_tok_s") or m0.get("decode_tok_s") or 0.0)
            dn = float(mn.get("decode_short_tok_s") or mn.get("decode_tok_s") or 0.0)
            b0 = float(m0.get("seq4_tok_s") or m0.get("batch4_tok_s") or 0.0)
            bn = float(mn.get("seq4_tok_s") or mn.get("batch4_tok_s") or 0.0)
            t_bits = []
            if d0 > 0 and dn > 0:
                t_bits.append(f"BS=1 decode {d0:.2f} to {dn:.2f} tok/s ({((dn / d0) - 1.0) * 100.0:+.2f}%)")
            if b0 > 0 and bn > 0:
                t_bits.append(f"Batch-4 {b0:.2f} to {bn:.2f} tok/s ({((bn / b0) - 1.0) * 100.0:+.2f}%)")
            if t_bits:
                throughput_note = "; ".join(t_bits) + "."

    pareto_note = ""
    promoted_layers: list[str] = []
    visited_layers: list[str] = []
    pa_path = rdir / "pareto_archive.json"
    if pa_path.is_file():
        pa = json.loads(pa_path.read_text(encoding="utf-8"))
        hv = float(pa.get("hypervolume_proxy") or 0.0)
        lv = pa.get("layer_visits") or {}
        visited_layers = [f"{_sanitize_fm(k)}={int(v)}" for k, v in lv.items() if int(v) > 0]
        promoted_layers = sorted(
            {
                _sanitize_fm(str(e.get("layer") or ""))
                for e in (pa.get("entries") or [])
                if int(e.get("round_idx") or 0) > 0 and bool(e.get("promoted", False)) and e.get("layer")
            }
        )
        front_ids = [_sanitize_fm(str(x)) for x in (pa.get("frontier_ids") or [])]
        if visited_layers or promoted_layers:
            pareto_note = (
                f"RSIBench-Infra archive evaluated `{', '.join(visited_layers) or 'n/a'}` "
                f"(promoted `{', '.join(promoted_layers) or 'none'}`), achieving exact 3D Pareto "
                f"`hypervolume={hv:.6f}` (frontier=`{', '.join(front_ids)}`)."
            )

    lines = [
        "---",
        f"id: {card_id}",
        f"title: Empirical RLCR Lessons from Verified Run ({run_id})",
        "category: optimization",
        "confidence: L3",
        f"hardware: [{device or 'cuda'}]",
        "metrics: [vram, decode, batch4, load]",
        f"related_cards: [{', '.join(related_cards)}]",
        f"source: Distilled from SHA-256 verified EventLedger ({n_events} events, head={head[:12]})",
        "---",
        "",
        f"# Distilled Empirical Lessons (`L3`) — `{run_id}`",
        "",
        f"- **Cryptographic Provenance**: Verified `{n_events}` chained events (`head={head[:16]}...`, local tokens=`{total_tokens}`).",
        f"- **Measured Trajectory Outcome**: {vram_series_note}",
    ]
    if throughput_note:
        lines.append(f"- **Throughput Trajectory**: {throughput_note}")
    if pareto_note:
        lines.append(f"- **Multi-Layer Pareto Frontier**: {pareto_note}")
    lines.append(
        f"- **Humanize Gate Discipline**: `{len(promoted_rounds)}` round(s) cleared all 24 mechanical gates + isolated Reviewer `COMPLETE`; "
        f"`{preflight_blocks}` exploratory round(s) halted safely at PreFlight before mutating source files; "
        f"`{len(rolled_back_rounds)}` round(s) rolled back atomically on gate/Reviewer rejection."
    )
    if truncation_recoveries > 0:
        lines.append(
            f"- **Compact Kernel-Edit Recovery**: `{truncation_recoveries}` truncated C++/CUDA proposal(s) recovered automatically "
            "via compact line-range/unified-diff retry budgets."
        )
    if ambiguous_redirects > 0:
        arch_ref = " (see `wiki://arch_paged_kv_cache`)" if "arch_paged_kv_cache" in wiki.cards else ""
        lines.append(
            "- **Multi-Constructor Consistency Signal**: Ambiguous-snippet redirects confirmed that synchronized edits across "
            f"duplicate constructor parameter lists prevent partial overrides{arch_ref}."
        )
    if rolled_back_rounds:
        all_failed = sorted({g for rb in rolled_back_rounds for g in (rb.get("failed_gates") or [])})
        verdicts = sorted({str(rb.get("verdict") or "REJECT") for rb in rolled_back_rounds})
        opt_ref = " (`wiki://opt_edge_memory_and_quantization`)" if "opt_edge_memory_and_quantization" in wiki.cards else ""
        if all_failed:
            gate_desc = f"Mechanical gate(s) `{', '.join(all_failed)}`"
        else:
            gate_desc = f"Independent Reviewer verdict(s) `{', '.join(verdicts)}`"
        lines.append(
            f"- **Rollback Root-Cause Guard**: {gate_desc} atomically rejected and rolled back "
            f"`{len(rolled_back_rounds)}` candidate round(s) that failed acceptance criteria{opt_ref}."
        )
    body_text = "\n".join(lines) + "\n"

    dst_dir = pathlib.Path(out_dir)
    card_path = dst_dir / f"{card_id}.md"

    # Validate distilled card in memory BEFORE writing to disk (zero orphan files on error)
    merged = InfiniWiki(wiki.cards_dir)
    from .wiki_cli import WikiCard, _parse_frontmatter

    meta, body = _parse_frontmatter(body_text, card_path)
    merged.cards[card_id] = WikiCard(
        id=card_id,
        title=str(meta["title"]),
        category=str(meta["category"]),
        confidence=str(meta["confidence"]),
        hardware=tuple(meta["hardware"]),
        metrics=tuple(meta["metrics"]),
        related_cards=tuple(meta["related_cards"]),
        source=str(meta["source"]),
        body=body,
        path=card_path,
    )
    valid_ok, valid_errs = merged.validate()
    if not valid_ok:
        raise ValueError(f"Distilled L3 card failed InfiniWiki validation: {valid_errs}")

    dst_dir.mkdir(parents=True, exist_ok=True)
    card_path.write_text(body_text, encoding="utf-8", newline="\n")

    return {
        "ok": True,
        "card_id": card_id,
        "confidence": "L3",
        "card_path": str(card_path),
        "verified_events": n_events,
        "ledger_head": head,
        "promoted_rounds": len(promoted_rounds),
        "promoted_layers": promoted_layers,
        "visited_layers": visited_layers,
        "rolled_back_rounds": len(rolled_back_rounds),
        "related_cards": related_cards,
    }
