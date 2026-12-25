"""Profiler <-> InfiniWiki bidirectional auto-linker & compare-series renderer."""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from skills.infini_wiki.wiki_cli import InfiniWiki, WikiCard
from .adapters import ProfileSnapshot, profile_with_adapter


def auto_link_wiki_cards(snapshot: ProfileSnapshot, wiki: InfiniWiki) -> list[dict[str, Any]]:
    """Bidirectionally link profiler signals & device to verified InfiniWiki cards (0 dead links)."""
    linked: dict[str, dict[str, Any]] = {}
    for sig in snapshot.signals:
        for card in wiki.cards_for_signal(sig, device=snapshot.device):
            if card.id not in linked:
                linked[card.id] = {
                    "id": card.id,
                    "title": card.title,
                    "confidence": card.confidence,
                    "matched_signals": [],
                    "wiki_uri": f"wiki://{card.id}",
                    "card_relpath": f"skills/infini_wiki/cards/{card.id}.md",
                }
            if sig not in linked[card.id]["matched_signals"]:
                linked[card.id]["matched_signals"].append(sig)
    # Guarantee every returned card_id exists in wiki.cards (zero dead links invariant)
    verified = [entry for cid, entry in linked.items() if cid in wiki.cards]
    verified.sort(key=lambda x: (-len(x["matched_signals"]), x["id"]))
    return verified


def generate_profiler_report(
    snapshot: ProfileSnapshot,
    wiki: InfiniWiki,
) -> dict[str, Any]:
    """Produce a structured profiler report + Markdown summary with verified Wiki links."""
    links = auto_link_wiki_cards(snapshot, wiki)
    md_lines = [
        f"# Profiler Report — `{snapshot.hardware_name}` (`{snapshot.adapter}`)",
        "",
        f"- **Device**: `{snapshot.device}`",
        f"- **Peak VRAM**: `{snapshot.peak_vram_mib:.1f} MiB` (Total: `{snapshot.total_vram_mib:.1f} MiB`)",
        f"- **Peak Host RSS**: `{snapshot.peak_rss_mib:.1f} MiB`",
        f"- **Cold Load**: `{snapshot.load_s:.3f} s` | **Decode**: `{snapshot.decode_tok_s:.2f} tok/s` | **Batch-4**: `{snapshot.batch4_tok_s:.2f} tok/s`",
        f"- **Active Diagnostic Signals**: {', '.join(f'`{s}`' for s in snapshot.signals)}",
        "",
        "## Auto-Linked InfiniWiki Guidance (`0` Dead Links)",
        "",
    ]
    for item in links:
        sigs = ", ".join(item["matched_signals"])
        md_lines.append(
            f"- [`{item['id']}` ({item['confidence']})]({item['card_relpath']}) — {item['title']} *(signals: {sigs})*"
        )
    return {
        "snapshot": snapshot.to_dict(),
        "linked_wiki_cards": links,
        "markdown": "\n".join(md_lines) + "\n",
    }


def render_compare_series(
    series: list[dict[str, Any]],
    *,
    wiki: InfiniWiki | None = None,
) -> str:
    """Render a multi-round trajectory table (`v0 -> v1 -> ...`) across RLCR iterations."""
    has_layer = any(bool(entry.get("layer")) for entry in series)
    if has_layer:
        lines = [
            "# Evolution Trajectory (`compare-series`)",
            "",
            "| Version | Round | Layer | Peak VRAM (MiB) | Cold Load (s) | Decode (tok/s) | Batch-4 (tok/s) | `L` | `T` | `M` | Composite `G` |",
            "| :--- | :-: | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    else:
        lines = [
            "# Evolution Trajectory (`compare-series`)",
            "",
            "| Version | Round | Peak VRAM (MiB) | Cold Load (s) | Decode (tok/s) | Batch-4 (tok/s) | `L` | `T` | `M` | Composite `G` |",
            "| :--- | :-: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    for entry in series:
        m = entry.get("metrics") or {}
        g = entry.get("gains") or {}
        vram = float(m.get("peak_vram_mib") or 0.0)
        load_s = float(m.get("load_s") or 0.0)
        dec = float(m.get("decode_short_tok_s") or m.get("decode_tok_s") or 0.0)
        b4 = float(m.get("seq4_tok_s") or m.get("batch4_tok_s") or 0.0)
        if has_layer:
            rnd = int(entry.get("round", 0))
            lyr = "baseline" if rnd == 0 else str(entry.get("layer") or "engine")
            lines.append(
                f"| `{entry.get('version', 'v?')}` | {rnd} | `{lyr}` | {vram:.1f} | {load_s:.3f} | "
                f"{dec:.2f} | {b4:.2f} | {float(g.get('L', 1.0)):.4f} | {float(g.get('T', 1.0)):.4f} | "
                f"{float(g.get('M', 1.0)):.4f} | **{float(g.get('G', 1.0)):.4f}** |"
            )
        else:
            lines.append(
                f"| `{entry.get('version', 'v?')}` | {entry.get('round', 0)} | {vram:.1f} | {load_s:.3f} | "
                f"{dec:.2f} | {b4:.2f} | {float(g.get('L', 1.0)):.4f} | {float(g.get('T', 1.0)):.4f} | "
                f"{float(g.get('M', 1.0)):.4f} | **{float(g.get('G', 1.0)):.4f}** |"
            )
    if wiki is not None and series:
        last_m = series[-1].get("metrics") or {}
        dev = str(last_m.get("device") or "cuda")
        snap = profile_with_adapter(dev, metrics=last_m)
        links = auto_link_wiki_cards(snap, wiki)[:4]
        if links:
            lines.extend(["", "## Related InfiniWiki References", ""])
            for item in links:
                lines.append(f"- `{item['id']}` (`{item['confidence']}`): {item['title']} (`{item['wiki_uri']}`)")
    return "\n".join(lines) + "\n"


def run_profiler_cli(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="infini-prof", description="Chip-agnostic Profiler Report CLI")
    sub = p.add_subparsers(dest="action", required=True)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--input", required=True, help="JSON file with metrics or A/B summary")
    p_an.add_argument("--device", default="cuda")
    p_an.add_argument("--format", choices=("json", "markdown"), default="json")

    p_cs = sub.add_parser("compare-series")
    p_cs.add_argument("--input", required=True, help="JSON file with series_metrics list")

    args = p.parse_args(argv)
    wiki = InfiniWiki()

    if args.action == "analyze":
        raw = json.loads(pathlib.Path(args.input).read_text(encoding="utf-8"))
        metrics = raw.get("evolved_median") or raw.get("metrics") or raw
        snap = profile_with_adapter(args.device, metrics=metrics)
        rep = generate_profiler_report(snap, wiki)
        print(rep["markdown"] if args.format == "markdown" else json.dumps(rep, indent=2, ensure_ascii=False))
        return 0
    if args.action == "compare-series":
        raw = json.loads(pathlib.Path(args.input).read_text(encoding="utf-8"))
        series = raw.get("series_metrics") if isinstance(raw, dict) else raw
        print(render_compare_series(series or [], wiki=wiki))
        return 0
    return 2


def main() -> int:
    return run_profiler_cli()


if __name__ == "__main__":
    raise SystemExit(main())
