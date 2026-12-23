"""Cryptographic SHA-256 hash-chained EventLedger (Humanize Audit Backbone).

Every stage transition, frozen PlanContract pin, PreFlight evaluation, Builder
proposal, 24-gate result, Independent Reviewer verdict, and promotion/rollback
decision is chained via:
    hash = sha256(prev_hash + canonical_json(event_without_hash))
with GENESIS = "0" * 64 and a sidecar `.sha256` manifest (`chain_head`,
`events`, `<file_sha256>  <filename>`).

Compatible with both v5.0 `events.jsonl` / `events.sha256` and v4.x
`trajectory.jsonl` / `trajectory.sha256` logs.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import threading
import time
from typing import Any

GENESIS = "0" * 64


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class EventLedger:
    """Append-only, fsync-backed SHA-256 hash-chained event ledger."""

    def __init__(self, out_dir: str | pathlib.Path, *, filename: str = "events.jsonl") -> None:
        self.out_dir = pathlib.Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.filename = filename
        self.sidecar_name = pathlib.Path(filename).with_suffix(".sha256").name
        self.events_path = self.out_dir / self.filename
        self.sidecar_path = self.out_dir / self.sidecar_name
        self._lock = threading.Lock()
        self.seq = 0
        self.head = GENESIS
        self.t0 = time.monotonic()
        self._closed = False
        self.events_path.write_bytes(b"")

    def elapsed(self) -> float:
        return round(time.monotonic() - self.t0, 3)

    def append(self, kind: str, **data: Any) -> str:
        """Append a chained event and return its SHA-256 digest."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot append to finalized EventLedger")
            self.seq += 1
            ev: dict[str, Any] = {
                "seq": self.seq,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
                "t_rel": self.elapsed(),
                "kind": kind,
                "data": data,
                "prev_hash": self.head,
            }
            digest = hashlib.sha256((self.head + _canon(ev)).encode("utf-8")).hexdigest()
            ev["hash"] = digest
            self.head = digest
            with self.events_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(_canon(ev) + "\n")
                f.flush()
                os.fsync(f.fileno())
            return digest

    def finalize(self, **summary_data: Any) -> dict[str, Any]:
        """Append terminal `final` event and write `.sha256` sidecar manifest."""
        if not self._closed:
            self.append("final", **summary_data)
        with self._lock:
            if self._closed:
                return {"events": self.seq, "head": self.head}
            self._closed = True
            file_sha = hashlib.sha256(self.events_path.read_bytes()).hexdigest()
            sidecar_txt = (
                f"chain_head {self.head}\n"
                f"events {self.seq}\n"
                f"{file_sha}  {self.filename}\n"
            )
            self.sidecar_path.write_text(sidecar_txt, encoding="utf-8", newline="\n")
            return {
                "events": self.seq,
                "head": self.head,
                "file_sha256": file_sha,
                "events_path": str(self.events_path),
                "sidecar_path": str(self.sidecar_path),
            }

    def verify_live(self) -> tuple[bool, int, str]:
        """Verify the in-progress chain prior to finalization."""
        return verify_hash_chain(self.events_path, require_final=False, require_sidecar=False)


def resolve_ledger_file(run_dir_or_file: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(run_dir_or_file)
    if p.is_file():
        return p
    for cand in ("events.jsonl", "trajectory.jsonl"):
        fp = p / cand
        if fp.is_file():
            return fp
    raise FileNotFoundError(f"No events.jsonl or trajectory.jsonl found in {p}")


def verify_hash_chain(
    path_or_dir: str | pathlib.Path,
    *,
    sidecar: str | pathlib.Path | None = None,
    require_final: bool = True,
    require_sidecar: bool = True,
) -> tuple[bool, int, str]:
    """Independently verify hash chain monotonicity, digests, terminal event, and sidecar."""
    fp = resolve_ledger_file(path_or_dir)
    prev = GENESIS
    n = 0
    last_kind: str | None = None
    raw_bytes = fp.read_bytes()
    if not raw_bytes.strip():
        return False, 0, prev
    for line in raw_bytes.decode("utf-8").splitlines():
        if not line.strip():
            return False, n, prev
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            return False, n, prev
        if not isinstance(ev, dict) or "hash" not in ev:
            return False, n, prev
        h = ev.pop("hash")
        n += 1
        if ev.get("seq") != n or ev.get("prev_hash") != prev:
            return False, n - 1, prev
        recomputed = hashlib.sha256((prev + _canon(ev)).encode("utf-8")).hexdigest()
        if recomputed != h:
            return False, n - 1, prev
        prev = h
        last_kind = ev.get("kind")

    if require_final and last_kind != "final":
        return False, n, prev

    sc_path = pathlib.Path(sidecar) if sidecar is not None else fp.with_suffix(".sha256")
    if not sc_path.is_file():
        if require_sidecar:
            return False, n, prev
    else:
        file_sha = hashlib.sha256(raw_bytes).hexdigest()
        sc_head: str | None = None
        sc_events: int | None = None
        sc_sha: str | None = None
        for ln in sc_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) == 2 and parts[0] == "chain_head":
                sc_head = parts[1]
            elif len(parts) == 2 and parts[0] == "events":
                try:
                    sc_events = int(parts[1])
                except ValueError:
                    return False, n, prev
            elif len(parts) >= 2 and parts[1].endswith(fp.name):
                sc_sha = parts[0]
        if sc_head != prev or sc_events != n or sc_sha != file_sha:
            return False, n, prev
    return True, n, prev
