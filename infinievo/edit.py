"""AST- & delimiter-guarded, multi-mode scope-enforced file editor with cryptographic provenance.

Supports three atomic edit modes (all verified before writing any file to disk):
  1. `search_replace`: exact verbatim snippet replacement (`old_text` -> `new_text`, optional `replace_all`).
  2. `line_range`: compact 1-indexed inclusive `[start_line..end_line]` replacement with optional
     `expected_anchor` guard and `max_hunk_lines` safety cap (cuts C++/CUDA edit tokens 50-80%).
  3. `unified_diff`: pure-stdlib strict unified diff (`@@ -a,b +c,d @@`) with verbatim context checks.
"""
from __future__ import annotations

import ast
import hashlib
import pathlib
import re
import subprocess
from dataclasses import dataclass
from typing import Any, Iterable

VALID_EDIT_MODES = frozenset({"search_replace", "line_range", "unified_diff"})
CPP_EXTENSIONS = frozenset({".cpp", ".cc", ".cxx", ".cu", ".h", ".hpp", ".cuh"})
_HUNK_HEADER_RE = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")


class EditPolicyError(ValueError):
    """Raised when an edit violates repository path boundaries, hunk limits, or syntax safety."""


@dataclass(frozen=True)
class EditHunk:
    path: str
    old_text: str = ""
    new_text: str = ""
    replace_all: bool = False
    mode: str = "search_replace"
    start_line: int | None = None
    end_line: int | None = None
    expected_anchor: str = ""
    patch: str = ""


@dataclass(frozen=True)
class AppliedEdit:
    path: str
    before_sha256: str
    after_sha256: str
    bytes_delta: int
    mode: str = "search_replace"


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def resolve_safe_path(repo_root: str | pathlib.Path, rel_path: str) -> pathlib.Path:
    """Resolve `rel_path` strictly inside `repo_root`, rejecting path traversal."""
    root = pathlib.Path(repo_root).resolve()
    clean = rel_path.replace("\\", "/").lstrip("/")
    if not clean or "\x00" in clean or clean.startswith(".git/") or clean == ".git":
        raise EditPolicyError(f"Refusing to edit protected path: {rel_path!r}")
    candidate = (root / clean).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise EditPolicyError(f"Path traversal blocked: {rel_path!r}") from exc
    return candidate


def validate_python_ast(source: str, filename: str) -> None:
    """Parse Python source strictly and raise EditPolicyError on syntax errors."""
    try:
        ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise EditPolicyError(f"Python syntax error in {filename} line {exc.lineno}: {exc.msg}") from exc


def _is_cpp_raw_string_start(source: str, idx: int) -> bool:
    """Return True if `source[idx:idx+2] == 'R\"'` starts a C++11 raw string (with optional L/u/U/u8 prefix)."""
    if idx + 1 >= len(source) or source[idx] != "R" or source[idx + 1] != '"':
        return False
    if idx == 0:
        return True
    prev = source[idx - 1]
    if not (prev.isalnum() or prev == "_"):
        return True
    # Allow standard prefixes L, u, U (1 char) or u8 (2 chars) preceded by a non-identifier char
    if prev in ("L", "u", "U"):
        before = source[idx - 2] if idx >= 2 else " "
        return not (before.isalnum() or before == "_")
    if idx >= 2 and source[idx - 2 : idx] == "u8":
        before = source[idx - 3] if idx >= 3 else " "
        return not (before.isalnum() or before == "_")
    return False


def _is_cpp_digit_separator(source: str, idx: int) -> bool:
    """Return True iff `source[idx] == \"'\"` is a C++14 numeric digit separator (NOT a char literal like u8'{')."""
    n = len(source)
    if idx <= 0 or idx + 1 >= n or source[idx] != "'":
        return False
    if source[idx + 1] not in "0123456789abcdefABCDEF":
        return False
    # Walk backwards to token start and verify the token begins with an ASCII digit (e.g. 1'000, 0xFF'AA, 0b10'01)
    k = idx - 1
    while k >= 0 and (source[k].isalnum() or source[k] in ("_", "'")):
        k -= 1
    tok_start = k + 1
    return tok_start < idx and source[tok_start].isdigit()


def validate_cpp_balanced_delimiters(source: str, filename: str) -> None:
    """Lexer-aware C++/CUDA balanced delimiter & unterminated-literal sanity validator.

    Catches truncated or malformed C++/CUDA edits in <1 ms before invoking xmake:
    ignores line comments, block comments, string/char literals (including C++14 digit
    separators like `1'000` and UTF-8 char literals like `u8'{'`), and C++11 raw string
    literals (`R\"...\"`, `LR\"...\"`, `u8R\"...\"`, `uR\"...\"`, `UR\"...\"`).
    """
    n = len(source)
    i = 0
    line = 1
    stack: list[tuple[str, int]] = []
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {"}": "{", ")": "(", "]": "["}

    while i < n:
        ch = source[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        # Line comment //
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            nl = source.find("\n", i + 2)
            if nl == -1:
                break
            i = nl + 1
            line += 1
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            end_c = source.find("*/", i + 2)
            if end_c == -1:
                raise EditPolicyError(f"C++/CUDA syntax error in {filename} line {line}: unterminated block comment")
            line += source.count("\n", i + 2, end_c + 2)
            i = end_c + 2
            continue
        # C++11 raw string literal [L|u|U|u8]R"delim(...)delim"
        if _is_cpp_raw_string_start(source, i):
            open_paren = source.find("(", i + 2)
            if open_paren != -1 and open_paren - (i + 2) <= 16:
                delim = source[i + 2 : open_paren]
                if "\n" not in delim and " " not in delim and ")" not in delim and "\\" not in delim:
                    end_seq = f"){delim}\""
                    end_r = source.find(end_seq, open_paren + 1)
                    if end_r == -1:
                        raise EditPolicyError(
                            f"C++/CUDA syntax error in {filename} line {line}: unterminated raw string literal"
                        )
                    line += source.count("\n", open_paren + 1, end_r + len(end_seq))
                    i = end_r + len(end_seq)
                    continue
        # Standard string literal "..."
        if ch == '"':
            j = i + 1
            closed = False
            while j < n:
                cj = source[j]
                if cj == "\\":
                    if j + 1 < n and source[j + 1] == "\n":
                        line += 1
                    j += 2
                    continue
                if cj == "\n":
                    raise EditPolicyError(
                        f"C++/CUDA syntax error in {filename} line {line}: unterminated string literal"
                    )
                if cj == '"':
                    closed = True
                    i = j + 1
                    break
                j += 1
            if not closed:
                raise EditPolicyError(
                    f"C++/CUDA syntax error in {filename} line {line}: unterminated string literal"
                )
            continue
        # Char literal '...' (distinguish from C++14 digit separators such as 1'000 / 0xFF'FF)
        if ch == "'":
            if _is_cpp_digit_separator(source, i):
                i += 1
                continue
            j = i + 1
            closed = False
            while j < n:
                cj = source[j]
                if cj == "\\":
                    j += 2
                    continue
                if cj == "\n":
                    raise EditPolicyError(
                        f"C++/CUDA syntax error in {filename} line {line}: unterminated char literal"
                    )
                if cj == "'":
                    closed = True
                    i = j + 1
                    break
                j += 1
            if not closed:
                raise EditPolicyError(
                    f"C++/CUDA syntax error in {filename} line {line}: unterminated char literal"
                )
            continue
        if ch in pairs:
            stack.append((ch, line))
        elif ch in closing:
            if not stack or stack[-1][0] != closing[ch]:
                raise EditPolicyError(
                    f"C++/CUDA syntax error in {filename} line {line}: unmatched closing delimiter {ch!r}"
                )
            stack.pop()
        i += 1

    if stack:
        opener, open_line = stack[-1]
        raise EditPolicyError(
            f"C++/CUDA syntax error in {filename} line {open_line}: unclosed delimiter {opener!r}"
        )


def infer_edit_mode(item: dict[str, Any], *, strict: bool = False) -> str:
    """Infer edit mode (`search_replace` | `line_range` | `unified_diff`) from a raw edit dict."""
    raw_mode = str(item.get("mode") or "").strip().lower()
    if raw_mode:
        if strict or raw_mode in VALID_EDIT_MODES:
            return raw_mode
    if item.get("patch") or item.get("diff"):
        return "unified_diff"
    if item.get("start_line") is not None or item.get("end_line") is not None:
        return "line_range"
    return "search_replace"


def parse_edit_hunks_from_raw(raw_edits: Iterable[Any]) -> list[EditHunk]:
    """Parse raw JSON edit dicts into validated `EditHunk` objects across all 3 edit modes."""
    hunks: list[EditHunk] = []
    for idx, item in enumerate(raw_edits):
        if not isinstance(item, dict):
            raise EditPolicyError(f"Edit entry #{idx} must be a JSON object")
        rel_path = str(item.get("path") or "").strip()
        if not rel_path:
            raise EditPolicyError(f"Edit entry #{idx} missing required 'path'")
        raw_patch = str(item.get("patch") or item.get("diff") or "")
        raw_start = item.get("start_line")
        raw_end = item.get("end_line")
        raw_mode = infer_edit_mode(item, strict=True)
        if raw_mode not in VALID_EDIT_MODES:
            raise EditPolicyError(f"Unsupported edit mode {raw_mode!r}; expected one of {sorted(VALID_EDIT_MODES)}")

        if raw_mode == "line_range":
            if (
                isinstance(raw_start, bool)
                or isinstance(raw_end, bool)
                or not isinstance(raw_start, int)
                or not isinstance(raw_end, int)
            ):
                raise EditPolicyError(
                    f"line_range edit for {rel_path!r} requires integer start_line and end_line"
                )
            if raw_start < 1 or raw_end < raw_start:
                raise EditPolicyError(
                    f"Invalid line_range [{raw_start}..{raw_end}] for {rel_path!r}: require 1 <= start_line <= end_line"
                )
            hunks.append(
                EditHunk(
                    path=rel_path,
                    new_text=str(item.get("new_text", "")),
                    mode="line_range",
                    start_line=raw_start,
                    end_line=raw_end,
                    expected_anchor=str(item.get("expected_anchor") or ""),
                )
            )
        elif raw_mode == "unified_diff":
            if not raw_patch.strip():
                raise EditPolicyError(f"unified_diff edit for {rel_path!r} requires non-empty 'patch'")
            hunks.append(EditHunk(path=rel_path, mode="unified_diff", patch=raw_patch))
        else:
            hunks.append(
                EditHunk(
                    path=rel_path,
                    old_text=str(item.get("old_text", "")),
                    new_text=str(item.get("new_text", "")),
                    replace_all=bool(item.get("replace_all", False)),
                    mode="search_replace",
                )
            )
    return hunks


def apply_line_range_edit(
    text: str,
    rel: str,
    start_line: int,
    end_line: int,
    new_text: str,
    *,
    expected_anchor: str = "",
    max_changed_lines: int = 160,
) -> str:
    """Replace 1-indexed inclusive `[start_line..end_line]` with optional anchor & size guards."""
    had_trailing_nl = text.endswith("\n")
    lines = text.splitlines()
    total = len(lines)
    if start_line < 1 or end_line < start_line or end_line > total:
        raise EditPolicyError(
            f"line_range [{start_line}..{end_line}] out of bounds for {rel} (total_lines={total})"
        )
    span = end_line - start_line + 1
    new_lines = new_text.splitlines() if new_text != "" else []
    if max_changed_lines > 0 and (span > max_changed_lines or len(new_lines) > max_changed_lines):
        raise EditPolicyError(
            f"line_range edit in {rel} exceeds max_changed_lines={max_changed_lines} "
            f"(old_span={span}, new_lines={len(new_lines)}); keep edits compact and targeted."
        )
    target_slice = "\n".join(lines[start_line - 1 : end_line])
    if expected_anchor and expected_anchor not in target_slice:
        raise EditPolicyError(
            f"line_range expected_anchor {expected_anchor!r} not found in {rel}:{start_line}-{end_line}"
        )
    updated_lines = lines[: start_line - 1] + new_lines + lines[end_line:]
    updated = "\n".join(updated_lines) + ("\n" if had_trailing_nl and updated_lines else "")
    if updated == text:
        raise EditPolicyError(f"No-op line_range edit rejected for {rel}")
    return updated


def apply_unified_diff_text(
    text: str,
    rel: str,
    patch: str,
    *,
    max_changed_lines: int = 160,
) -> str:
    """Strictly parse and apply a single-file unified diff (`@@ -a,b +c,d @@`) with verbatim context checks."""
    had_trailing_nl = text.endswith("\n")
    lines = text.splitlines()
    patch_lines = patch.replace("\r\n", "\n").splitlines()

    # Verify optional file headers don't point outside `rel`
    hunks: list[tuple[int, int, int, int, list[str]]] = []
    idx = 0
    while idx < len(patch_lines):
        ln = patch_lines[idx]
        if ln.startswith(("diff --git ", "index ")):
            idx += 1
            continue
        if ln.startswith("--- "):
            hdr = ln[4:].strip().split("\t", 1)[0]
            clean_hdr = hdr[2:] if hdr.startswith("a/") else hdr
            if clean_hdr not in ("/dev/null", rel):
                raise EditPolicyError(f"unified_diff header {hdr!r} does not match target path {rel!r}")
            idx += 1
            continue
        if ln.startswith("+++ "):
            hdr = ln[4:].strip().split("\t", 1)[0]
            clean_hdr = hdr[2:] if hdr.startswith("b/") else hdr
            if clean_hdr not in ("/dev/null", rel):
                raise EditPolicyError(f"unified_diff header {hdr!r} does not match target path {rel!r}")
            idx += 1
            continue
        m = _HUNK_HEADER_RE.match(ln)
        if m:
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            idx += 1
            body: list[str] = []
            cur_old = 0
            cur_new = 0
            while idx < len(patch_lines):
                bln = patch_lines[idx]
                if bln.startswith("@@ ") or bln.startswith("diff --git "):
                    break
                if bln.startswith("\\ No newline at end of file"):
                    idx += 1
                    continue
                if bln == "":
                    # Treat bare blank line as an empty context line ONLY while hunk still expects old & new lines
                    if cur_old < old_count and cur_new < new_count:
                        body.append(" ")
                        cur_old += 1
                        cur_new += 1
                    idx += 1
                    continue
                if bln[0] == " ":
                    body.append(bln)
                    cur_old += 1
                    cur_new += 1
                elif bln[0] == "-":
                    body.append(bln)
                    cur_old += 1
                elif bln[0] == "+":
                    body.append(bln)
                    cur_new += 1
                else:
                    raise EditPolicyError(f"Malformed unified_diff line in {rel}: {bln!r}")
                idx += 1
            hunks.append((old_start, old_count, new_start, new_count, body))
            continue
        if not ln.strip():
            idx += 1
            continue
        raise EditPolicyError(f"Unexpected line outside unified_diff hunk for {rel}: {ln!r}")

    if not hunks:
        raise EditPolicyError(f"No valid @@ unified_diff hunks found for {rel}")

    total_removed = 0
    total_added = 0
    result = list(lines)
    delta_offset = 0

    for old_start, old_count, _new_start, new_count, body in hunks:
        # 0-indexed start position (for pure insertion old_count==0, unified diff inserts AFTER old_start)
        if old_count == 0:
            pos = max(0, old_start + delta_offset)
        else:
            pos = (old_start - 1 + delta_offset) if old_start > 0 else 0
        if pos < 0 or pos > len(result):
            raise EditPolicyError(
                f"unified_diff hunk start line {old_start} out of bounds for {rel} (len={len(result)})"
            )
        cur = pos
        replacement: list[str] = []
        seen_old = 0
        seen_new = 0
        for bln in body:
            tag = bln[0]
            content = bln[1:]
            if tag == " ":
                if cur >= len(result) or result[cur] != content:
                    actual = result[cur] if cur < len(result) else "<EOF>"
                    raise EditPolicyError(
                        f"unified_diff context mismatch in {rel} at line {cur + 1}: "
                        f"expected {content!r}, got {actual!r}"
                    )
                replacement.append(result[cur])
                cur += 1
                seen_old += 1
                seen_new += 1
            elif tag == "-":
                if cur >= len(result) or result[cur] != content:
                    actual = result[cur] if cur < len(result) else "<EOF>"
                    raise EditPolicyError(
                        f"unified_diff deletion mismatch in {rel} at line {cur + 1}: "
                        f"expected {content!r}, got {actual!r}"
                    )
                cur += 1
                seen_old += 1
                total_removed += 1
            elif tag == "+":
                replacement.append(content)
                seen_new += 1
                total_added += 1

        if seen_old != old_count:
            raise EditPolicyError(
                f"unified_diff hunk line count mismatch in {rel}: header expected {old_count} old lines, parsed {seen_old}"
            )
        if seen_new != new_count:
            raise EditPolicyError(
                f"unified_diff hunk line count mismatch in {rel}: header expected {new_count} new lines, parsed {seen_new}"
            )
        result[pos:cur] = replacement
        delta_offset += len(replacement) - (cur - pos)

    if max_changed_lines > 0 and (total_removed > max_changed_lines or total_added > max_changed_lines):
        raise EditPolicyError(
            f"unified_diff edit in {rel} exceeds max_changed_lines={max_changed_lines} "
            f"(removed={total_removed}, added={total_added}); keep edits compact and targeted."
        )
    updated = "\n".join(result) + ("\n" if had_trailing_nl and result else "")
    if updated == text:
        raise EditPolicyError(f"No-op unified_diff edit rejected for {rel}")
    return updated


def apply_edit_hunks(
    repo_root: str | pathlib.Path,
    hunks: Iterable[EditHunk],
    *,
    allowed_prefixes: tuple[str, ...] | None = None,
    forbidden_prefixes: tuple[str, ...] = ("tests/", "scripts/verify", ".git/"),
    max_hunk_lines: int = 160,
) -> list[AppliedEdit]:
    """Atomically validate and apply multi-mode hunks (`search_replace`, `line_range`, `unified_diff`)."""
    hunk_list = list(hunks)
    if not hunk_list:
        raise EditPolicyError("Empty edit list; at least one hunk is required.")

    staged: dict[pathlib.Path, tuple[str, bytes, bytes, str]] = {}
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
            _, orig_bytes, cur_bytes, _ = staged[fp]
        else:
            orig_bytes = fp.read_bytes()
            cur_bytes = orig_bytes

        text = cur_bytes.decode("utf-8")
        mode = (hunk.mode or "search_replace").lower()
        if mode not in VALID_EDIT_MODES:
            raise EditPolicyError(f"Unsupported edit mode {mode!r} for {rel}")

        if mode == "line_range":
            if hunk.start_line is None or hunk.end_line is None:
                raise EditPolicyError(f"line_range edit for {rel} missing start_line/end_line")
            updated = apply_line_range_edit(
                text,
                rel,
                hunk.start_line,
                hunk.end_line,
                hunk.new_text,
                expected_anchor=hunk.expected_anchor,
                max_changed_lines=max_hunk_lines,
            )
        elif mode == "unified_diff":
            updated = apply_unified_diff_text(
                text,
                rel,
                hunk.patch,
                max_changed_lines=max_hunk_lines,
            )
        else:
            if not hunk.old_text or hunk.old_text not in text:
                raise EditPolicyError(f"Exact target snippet not found in {rel}")
            count = text.count(hunk.old_text)
            if count != 1 and not hunk.replace_all:
                raise EditPolicyError(
                    f"Ambiguous snippet in {rel}: matched {count} times; set replace_all=True or provide more surrounding context."
                )
            if hunk.old_text == hunk.new_text:
                raise EditPolicyError(f"No-op edit rejected for {rel}")
            if max_hunk_lines > 0 and len(hunk.new_text.splitlines()) > max_hunk_lines:
                raise EditPolicyError(
                    f"search_replace edit in {rel} exceeds max_hunk_lines={max_hunk_lines}; use a targeted edit."
                )
            updated = (
                text.replace(hunk.old_text, hunk.new_text)
                if hunk.replace_all
                else text.replace(hunk.old_text, hunk.new_text, 1)
            )

        staged[fp] = (rel, orig_bytes, updated.encode("utf-8"), mode)

    # Validate final staged file contents once per file AFTER all hunks are applied (100% atomic)
    for fp, (rel, _orig_bytes, new_bytes, _mode) in staged.items():
        final_text = new_bytes.decode("utf-8")
        if fp.suffix == ".py":
            validate_python_ast(final_text, rel)
        elif fp.suffix.lower() in CPP_EXTENSIONS:
            validate_cpp_balanced_delimiters(final_text, rel)

    # Commit all validated files atomically
    applied: list[AppliedEdit] = []
    for fp, (rel, orig_bytes, new_bytes, mode) in staged.items():
        fp.write_bytes(new_bytes)
        applied.append(
            AppliedEdit(
                path=rel,
                before_sha256=sha256_bytes(orig_bytes),
                after_sha256=sha256_bytes(new_bytes),
                bytes_delta=len(new_bytes) - len(orig_bytes),
                mode=mode,
            )
        )
    return applied


def git_diff_text(repo_root: str | pathlib.Path) -> str:
    """Return the unstaged unified `git diff` output for `repo_root`."""
    proc = subprocess.run(
        ["git", "diff", "--no-color"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


def git_changed_files(repo_root: str | pathlib.Path) -> list[str]:
    """Return sorted POSIX paths of modified or untracked files via `git status --porcelain`."""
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
    """Atomically restore `repo_root` to `rev` and purge untracked files."""
    subprocess.run(["git", "reset", "--hard", "-q", rev], cwd=str(repo_root), check=True)
    subprocess.run(["git", "clean", "-fdq"], cwd=str(repo_root), check=True)
