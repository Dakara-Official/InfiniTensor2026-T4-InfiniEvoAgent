#!/usr/bin/env python3
"""One-command offline verification for InfiniEvoAgent v5.3 repository.

Checks:
  1. SHA256SUMS.txt 100% file integrity (UTF-8 no-BOM LF, zero missing/untracked)
  2. Zero exact duplicate files across repository
  3. Signed HONOR_CODE.md integrity (verbatim official Sections 1-4 + team signature)
  4. Python AST syntax check across all .py files
  5. InfiniWiki YAML schema & zero dead cross-card links
  6. Full v5.3 Humanize x KDA x RSIBench-Infra test suite under -W error::ResourceWarning
  7. Cryptographic SHA-256 hash chain verification on records/ (and v5 live ledger if present)
  8. Relative markdown link integrity & public-repo secret/local-path safety
"""
import ast
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OFFICIAL_HONOR_PREFIX_SHA256 = "b65229cca2f96c413fb7a832352133c37f6663795872a6202ab196f416085c63"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_repo_files() -> list[pathlib.Path]:
    out = []
    for p in ROOT.rglob("*"):
        if ".git" in p.parts or "__pycache__" in p.parts:
            continue
        if p.is_file():
            out.append(p)
    return sorted(out, key=lambda x: x.relative_to(ROOT).as_posix())


def main() -> int:
    errors: list[str] = []

    # 1. SHA256SUMS.txt
    sums_path = ROOT / "SHA256SUMS.txt"
    raw_sums = sums_path.read_bytes()
    if raw_sums.startswith(b"\xef\xbb\xbf") or b"\r" in raw_sums:
        errors.append("SHA256SUMS.txt must be UTF-8 no-BOM LF")
    entries = []
    for ln in raw_sums.decode("utf-8").splitlines():
        m = re.match(r"^([0-9a-f]{64})  (.+)$", ln)
        if not m:
            errors.append(f"Malformed SHA256SUMS line: {ln}")
            continue
        entries.append((m.group(1), m.group(2)))
    repo_files = [p for p in iter_repo_files() if p.name != "SHA256SUMS.txt"]
    repo_rels = [p.relative_to(ROOT).as_posix() for p in repo_files]
    entry_rels = [r for _, r in entries]
    if sorted(entry_rels) != sorted(repo_rels):
        errors.append(f"SHA256SUMS coverage mismatch: manifest={len(entry_rels)} disk={len(repo_rels)}")
    by_hash: dict[str, list[str]] = {}
    for expected, rel in entries:
        fp = ROOT / rel
        if not fp.is_file():
            errors.append(f"Missing file listed in SHA256SUMS.txt: {rel}")
            continue
        actual = sha256_file(fp)
        if actual != expected:
            errors.append(f"SHA-256 mismatch: {rel}")
        by_hash.setdefault(actual, []).append(rel)

    # 2. Zero exact duplicates
    dups = {h: paths for h, paths in by_hash.items() if len(paths) > 1}
    if dups:
        errors.append(f"Exact duplicate file groups found: {list(dups.values())}")

    # 3. Signed HONOR_CODE.md verbatim official prefix check
    honor_bytes = (ROOT / "HONOR_CODE.md").read_bytes()
    honor_txt = honor_bytes.decode("utf-8-sig")
    if hashlib.sha256(honor_bytes[:4155]).hexdigest() != OFFICIAL_HONOR_PREFIX_SHA256:
        errors.append("HONOR_CODE.md official preamble SHA-256 mismatch")
    if "河豚姥爷（费肖禹、李昆洋、张宏宇）" not in honor_txt or "2026年12月23日" not in honor_txt:
        errors.append("HONOR_CODE.md missing confirmed team signature/date")

    # 4. Python AST check
    py_files = [p for p in repo_files if p.suffix == ".py"]
    for pf in py_files:
        ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(ROOT)

    # 5. InfiniWiki validation (0 dead links)
    w = subprocess.run(
        [sys.executable, "-B", "-m", "skills.infini_wiki.wiki_cli", "validate"],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    if w.returncode != 0:
        errors.append(f"InfiniWiki validate failed: {w.stderr or w.stdout}")
    else:
        wj = json.loads(w.stdout)
        if not wj.get("ok") or wj.get("cards", 0) < 8:
            errors.append(f"Unexpected InfiniWiki validate output: {wj}")

    # 6. Full v5.3 unit & integration tests under -B -W error::ResourceWarning
    u = subprocess.run(
        [sys.executable, "-B", "-W", "error::ResourceWarning", "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    m_tests = re.search(r"Ran (\d+) tests", u.stderr)
    n_tests = int(m_tests.group(1)) if m_tests else 0
    if u.returncode != 0 or n_tests < 158 or "\nOK" not in u.stderr:
        errors.append(f"Unit tests failed (rc={u.returncode}, ran={n_tests}): {u.stderr[-500:]}")

    # 7. Live cryptographic SHA-256 chain check on records/ (+ v5 live run if present)
    c = subprocess.run(
        [sys.executable, "-B", "-m", "infinievo", "verify-chain", "--run-dir", "records"],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    if c.returncode != 0:
        errors.append(f"verify-chain records/ failed: {c.stderr or c.stdout}")
    else:
        cj = json.loads(c.stdout)
        if not cj.get("ok") or cj.get("events") != 597:
            errors.append(f"Unexpected verify-chain records/ output: {cj}")

    v5_events_note = ""
    for rel_dir, expected_n in (
        ("records/v5_live_pro6000", 42),
        ("records/v52_live_pro6000", 27),
        ("records/v53_live_pro6000", 76),
        ("records/v54_live_pro6000", 113),
    ):
        live_dir = ROOT / rel_dir
        if not (live_dir / "events.jsonl").is_file():
            errors.append(f"Missing required live RLCR ledger: {rel_dir}/events.jsonl")
        else:
            cx = subprocess.run(
                [sys.executable, "-B", "-m", "infinievo", "verify-chain", "--run-dir", str(live_dir)],
                cwd=str(ROOT), env=env, capture_output=True, text=True,
            )
            if cx.returncode != 0:
                errors.append(f"verify-chain {rel_dir} failed: {cx.stderr or cx.stdout}")
            else:
                cxj = json.loads(cx.stdout)
                if not cxj.get("ok") or cxj.get("events") != expected_n:
                    errors.append(f"Unexpected verify-chain {rel_dir} output: {cxj}")
                else:
                    v5_events_note += f" + {live_dir.name} {cxj['events']} events ok=true"

    # 8. Markdown relative links & basic public-repo safety check
    secret_re = re.compile(r"(?:BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{20}|[A-Za-z]:\\Users\\)")
    for p in repo_files:
        rel = p.relative_to(ROOT).as_posix()
        txt = p.read_text(encoding="utf-8", errors="replace")
        if p.name != "verify_repo.py" and secret_re.search(txt):
            errors.append(f"Potential secret/local-path leak in {rel}")
        if p.suffix == ".md":
            for m in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", txt):
                href = m.group(1).strip()
                if re.match(r"^(https?:|mailto:|#|wiki:)", href, re.I):
                    continue
                target = href.split("#")[0]
                if target and not (p.parent / target).resolve().exists():
                    errors.append(f"Broken markdown link: {rel} -> {href}")

    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 2
    print(f"[PASS] SHA256SUMS.txt: {len(entries)}/{len(repo_files)} exact, 0 duplicates")
    print(f"[PASS] Python AST: {len(py_files)} files | InfiniWiki: {wj['cards']} cards 0 dead links | Unit tests: {n_tests}/{n_tests} OK")
    print(f"[PASS] Hash chain: records/ 597 events ok=true{v5_events_note} | HONOR_CODE.md signed verbatim | Links & safety: ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
