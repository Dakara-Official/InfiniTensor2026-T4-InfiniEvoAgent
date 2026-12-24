"""Schema-validated, queryable InfiniWiki knowledge base CLI (KDA KernelWiki style).

Supports:
- Parsing YAML-frontmatter Markdown cards (`id`, `title`, `category`, `confidence` in {L1, L2, L3},
  `hardware`, `metrics`, `related_cards`, `source`).
- Strict schema & cross-card link integrity validation (`0` dead `related_cards` or `wiki://` links).
- Deterministic keyword & metric-signal search for Builder Research and Profiler auto-linking.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any

REQUIRED_FIELDS = ("id", "title", "category", "confidence", "hardware", "metrics", "related_cards", "source")
VALID_CONFIDENCE = frozenset({"L1", "L2", "L3"})
VALID_CATEGORIES = frozenset({"hardware", "architecture", "optimization"})
WIKI_LINK_RE = re.compile(r"wiki://([a-z0-9_]+)")


@dataclass(frozen=True)
class WikiCard:
    id: str
    title: str
    category: str
    confidence: str
    hardware: tuple[str, ...]
    metrics: tuple[str, ...]
    related_cards: tuple[str, ...]
    source: str
    body: str
    path: pathlib.Path

    def to_summary(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "category": self.category,
            "confidence": self.confidence,
            "hardware": list(self.hardware),
            "metrics": list(self.metrics),
            "related_cards": list(self.related_cards),
            "source": self.source,
            "excerpt": self.body.strip()[:1200],
        }


def _parse_frontmatter(raw: str, path: pathlib.Path) -> tuple[dict[str, Any], str]:
    if not raw.startswith("---\n"):
        raise ValueError(f"{path.name}: missing YAML frontmatter header '---'")
    end = raw.find("\n---\n", 4)
    if end == -1:
        raise ValueError(f"{path.name}: unterminated YAML frontmatter")
    header = raw[4:end]
    body = raw[end + 5 :].strip()
    meta: dict[str, Any] = {}
    for ln in header.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ":" not in ln:
            raise ValueError(f"{path.name}: malformed frontmatter line {ln!r}")
        k, v = ln.split(":", 1)
        key = k.strip()
        val = v.strip()
        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            items = [x.strip().strip('"').strip("'") for x in inner.split(",") if x.strip()]
            meta[key] = items
        else:
            meta[key] = val.strip('"').strip("'")
    return meta, body


class InfiniWiki:
    """In-memory index over `skills/infini_wiki/cards/*.md`."""

    def __init__(self, cards_dir: str | pathlib.Path | None = None) -> None:
        self.cards_dir = pathlib.Path(cards_dir) if cards_dir else (pathlib.Path(__file__).resolve().parent / "cards")
        self.cards: dict[str, WikiCard] = {}
        self.load_all()

    def load_all(self) -> None:
        self.cards.clear()
        if not self.cards_dir.is_dir():
            return
        for fp in sorted(self.cards_dir.glob("*.md")):
            meta, body = _parse_frontmatter(fp.read_text(encoding="utf-8"), fp)
            for req in REQUIRED_FIELDS:
                if req not in meta:
                    raise ValueError(f"{fp.name}: missing required field {req!r}")
            card_id = str(meta["id"]).strip()
            if card_id in self.cards:
                raise ValueError(f"Duplicate Wiki card id: {card_id!r}")
            card = WikiCard(
                id=card_id,
                title=str(meta["title"]),
                category=str(meta["category"]),
                confidence=str(meta["confidence"]),
                hardware=tuple(meta["hardware"]) if isinstance(meta["hardware"], list) else (str(meta["hardware"]),),
                metrics=tuple(meta["metrics"]) if isinstance(meta["metrics"], list) else (str(meta["metrics"]),),
                related_cards=tuple(meta["related_cards"]) if isinstance(meta["related_cards"], list) else (),
                source=str(meta["source"]),
                body=body,
                path=fp,
            )
            self.cards[card.id] = card

    def validate(self) -> tuple[bool, list[str]]:
        """Validate schema constraints, L1/L2/L3 confidence levels, and zero dead links."""
        errors: list[str] = []
        if not self.cards:
            errors.append("No InfiniWiki cards loaded")
            return False, errors
        for cid, card in self.cards.items():
            if card.path.stem != cid:
                errors.append(f"{card.path.name}: filename stem must match card id {cid!r}")
            if card.confidence not in VALID_CONFIDENCE:
                errors.append(f"{cid}: invalid confidence {card.confidence!r}; expected L1, L2, or L3")
            if card.category not in VALID_CATEGORIES:
                errors.append(f"{cid}: invalid category {card.category!r}")
            if not card.body.strip():
                errors.append(f"{cid}: empty card body")
            for rel_id in card.related_cards:
                if rel_id not in self.cards:
                    errors.append(f"{cid}: dead related_cards link -> {rel_id!r}")
                if rel_id == cid:
                    errors.append(f"{cid}: self-referential related_cards link")
            for m in WIKI_LINK_RE.finditer(card.body):
                target = m.group(1)
                if target not in self.cards:
                    errors.append(f"{cid}: dead inline link wiki://{target}")
        return (len(errors) == 0), errors

    def get(self, card_id: str) -> WikiCard | None:
        return self.cards.get(card_id)

    def search(self, query: str, *, top_k: int = 5, confidence: str | None = None) -> list[WikiCard]:
        tokens = [t.lower() for t in re.findall(r"[a-z0-9_]+", query or "") if len(t) >= 2]
        scored: list[tuple[int, str, WikiCard]] = []
        for cid, card in self.cards.items():
            if confidence and card.confidence != confidence:
                continue
            hay = " ".join(
                [
                    card.id,
                    card.title,
                    card.category,
                    " ".join(card.hardware),
                    " ".join(card.metrics),
                    card.body,
                ]
            ).lower()
            score = sum(
                3 if (tok in card.id or tok in card.hardware or tok in card.metrics) else (1 if tok in hay else 0)
                for tok in tokens
            ) if tokens else 1
            if score > 0:
                scored.append((score, cid, card))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [c for _, _, c in scored[:top_k]]

    def cards_for_signal(self, signal_name: str, device: str = "") -> list[WikiCard]:
        """Map a profiler metric/signal (e.g. `vram`, `decode`, `w4`) to valid Wiki cards."""
        sig = signal_name.strip().lower()
        dev = device.strip().lower()
        hits: list[tuple[int, str, WikiCard]] = []
        for cid, card in self.cards.items():
            score = 0
            if sig in [m.lower() for m in card.metrics]:
                score += 4
            if dev and any(dev in h.lower() for h in card.hardware):
                score += 2
            if sig in card.body.lower():
                score += 1
            if score > 0:
                hits.append((score, cid, card))
        hits.sort(key=lambda x: (-x[0], x[1]))
        return [c for _, _, c in hits]


def run_wiki_cli(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="infini-wiki", description="InfiniWiki Knowledge Base CLI")
    p.add_argument("--cards-dir", default=None)
    sub = p.add_subparsers(dest="action", required=True)

    p_s = sub.add_parser("search")
    p_s.add_argument("--query", required=True)
    p_s.add_argument("--top-k", type=int, default=5)
    p_s.add_argument("--confidence", choices=("L1", "L2", "L3"), default=None)

    p_g = sub.add_parser("get")
    p_g.add_argument("--id", required=True)

    p_d = sub.add_parser("distill")
    p_d.add_argument("--run-dir", required=True)
    p_d.add_argument("--out-dir", required=True)

    sub.add_parser("validate")
    sub.add_parser("list")

    args = p.parse_args(argv)
    wiki = InfiniWiki(args.cards_dir)

    if args.action == "validate":
        ok, errs = wiki.validate()
        print(json.dumps({"ok": ok, "cards": len(wiki.cards), "errors": errs}, indent=2))
        return 0 if ok else 2
    if args.action == "list":
        print(json.dumps([c.to_summary() for c in wiki.cards.values()], indent=2, ensure_ascii=False))
        return 0
    if args.action == "get":
        card = wiki.get(args.id)
        if not card:
            print(json.dumps({"ok": False, "error": f"Unknown card id: {args.id}"}))
            return 2
        out = card.to_summary()
        out["body"] = card.body
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0
    if args.action == "search":
        hits = wiki.search(args.query, top_k=args.top_k, confidence=args.confidence)
        print(json.dumps([c.to_summary() for c in hits], indent=2, ensure_ascii=False))
        return 0
    if args.action == "distill":
        from .distill import distill_l3_card_from_run

        try:
            res = distill_l3_card_from_run(args.run_dir, args.out_dir, base_wiki=wiki)
        except (ValueError, FileNotFoundError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2, ensure_ascii=False))
            return 2
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    return 2


def main() -> int:
    return run_wiki_cli()


if __name__ == "__main__":
    raise SystemExit(main())
