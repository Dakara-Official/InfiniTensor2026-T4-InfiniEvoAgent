"""AST-guarded, scope-enforced file editor with cryptographic provenance."""
from __future__ import annotations

import ast
import hashlib
import os
import pathlib
import subprocess
from dataclasses import dataclass
from typing import Iterable


class EditPolicyError(ValueError):
    """Raised when an edit violates repository path boundaries or syntax safety."""


@dataclass(frozen=True)
class EditHunk:
    path: str
    old_text: str
    new_text: str
    replace_all: bool = False


@dataclass(frozen=True)
class AppliedEdit:
    path: str
    before_sha256: str
    after_sha256: str
    bytes_delta: int


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve_safe_path(repo_root: str | pathlib.Path, rel_path: str) -> pathlib.Path:
    """Resolve `rel_path` strictly inside `repo_root`, rejecting path traversal."""
    root = pathlib.Path(repo_root).resolve()
    clean = rel_path.replace("\\", "/").lstrip("/")
    if not clean or clean.startswith(".git/") or clean == ".git":
        raise EditPolicyError(f"Refusing to edit protected path: {rel_path!r}")
    candidate = (root / clean).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise EditPolicyError(f"Path traversal blocked: {rel_path!r}") from exc
    return candidate


def validate_python_ast(source: str, filename: str) -> None:
    try:
        ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise EditPolicyError(f"Python syntax error in {filename} line {exc.lineno}: {exc.msg}") from exc


def apply_edit_hunks(
    repo_root: str | pathlib.Path,
    hunks: Iterable[EditHunk],
    *,
    allowed_prefixes: tuple[str, ...] | None = None,
    forbidden_prefixes: tuple[str, ...] = ("tests/", "scripts/verify", ".git/"),
) -> list[AppliedEdit]:
    """Atomically validate and apply exact search-and-replace hunks."""
    hunk_list = list(hunks)
    if not hunk_list:
        raise EditPolicyError("Empty edit list; at least one hunk is required.")

    staged: dict[pathlib.Path, tuple[str, bytes, bytes]] = {}
    root = pathlib.Path(repo_root).resolve()

    for hunk in hunk_list:
        fp = resolve_safe_path(root, hunk.path)
        rel = fp.relative_to(root).as_posix()
        for bad in forbidden_prefixes:
            if rel.startswith(bad):
                raise EditPolicyError(f"Forbidden edit target {rel!r} (matches protected prefix {bad!r})")
        if allowed_prefixes is not None and not any(rel.startswith(p) for p in allowed_prefixes):
            raise EditPolicyError(
                f"Edit target {rel!r} is outside frozen PlanContract allowed scope {allowed_prefixes}"
            )
        if not fp.is_file():
            raise EditPolicyError(f"Target file does not exist: {rel}")

        if fp in staged:
            _, orig_bytes, cur_bytes = staged[fp]
        else:
            orig_bytes = fp.read_bytes()
            cur_bytes = orig_bytes

        text = cur_bytes.decode("utf-8")
        if hunk.old_text not in text:
            raise EditPolicyError(f"Exact target snippet not found in {rel}")
        count = text.count(hunk.old_text)
        if count != 1 and not hunk.replace_all:
            raise EditPolicyError(
                f"Ambiguous snippet in {rel}: matched {count} times; set replace_all=True or provide more surrounding context."
            )
        if hunk.old_text == hunk.new_text:
            raise EditPolicyError(f"No-op edit rejected for {rel}")
        updated = text.replace(hunk.old_text, hunk.new_text) if hunk.replace_all else text.replace(hunk.old_text, hunk.new_text, 1)
        if fp.suffix == ".py":
            validate_python_ast(updated, rel)
        staged[fp] = (rel, orig_bytes, updated.encode("utf-8"))

    # Commit all validated files atomically
    applied: list[AppliedEdit] = []
    for fp, (rel, orig_bytes, new_bytes) in staged.items():
        fp.write_bytes(new_bytes)
        applied.append(
            AppliedEdit(
                path=rel,
                before_sha256=sha256_bytes(orig_bytes),
                after_sha256=sha256_bytes(new_bytes),
                bytes_delta=len(new_bytes) - len(orig_bytes),
            )
        )
    return applied


def git_diff_text(repo_root: str | pathlib.Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--no-color"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def git_changed_files(repo_root: str | pathlib.Path) -> list[str]:
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    out: list[str] = []
    for ln in proc.stdout.splitlines():
        if len(ln) >= 4:
            rel = ln[3:].strip()
            if " -> " in rel:
                rel = rel.split(" -> ", 1)[1]
            out.append(rel.replace("\\", "/"))
    return sorted(set(out))


def git_reset_hard_clean(repo_root: str | pathlib.Path, rev: str = "HEAD") -> None:
    subprocess.run(["git", "reset", "--hard", "-q", rev], cwd=str(repo_root), check=True)
    subprocess.run(["git", "clean", "-fdq"], cwd=str(repo_root), check=True)
