"""Loopback-only local InfiniLM OpenAI-compatible backend client (Rule-1 enforced).

Key security & anti-cheat invariants:
- ONLY accepts loopback endpoints (`127.0.0.1`, `localhost`, `::1`) over `http`.
- Strips proxy environment variables and installs a non-redirecting urllib opener.
- Provides strictly isolated fresh-context sessions for Builder and Reviewer roles
  so Reviewer evaluation is never contaminated by Builder chain-of-thought.
- Records full call telemetry (role, session_id, token usage, latency, endpoint)
  for cryptographic EventLedger binding.
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class LoopbackPolicyError(ValueError):
    """Raised when a non-loopback URL or prohibited network redirect is attempted."""


class JSONTruncationError(ValueError):
    """Raised when a local model completion hits output truncation before completing valid JSON."""

    def __init__(
        self,
        message: str,
        *,
        finish_reason: str = "length",
        completion_tokens: int = 0,
        max_tokens: int = 0,
        raw_preview: str = "",
    ) -> None:
        super().__init__(message)
        self.finish_reason = finish_reason
        self.completion_tokens = completion_tokens
        self.max_tokens = max_tokens
        self.raw_preview = raw_preview


def validate_loopback_url(url: str) -> str:
    """Validate that `url` strictly targets a local loopback HTTP endpoint."""
    raw = (url or "").strip()
    if not raw:
        raise LoopbackPolicyError("Server URL must not be empty.")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme != "http":
        raise LoopbackPolicyError(
            f"Only local http:// loopback endpoints are allowed; got scheme={parsed.scheme!r}"
        )
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise LoopbackPolicyError(f"Missing hostname in server URL: {raw!r}")
    if host not in ALLOWED_LOOPBACK_HOSTS:
        try:
            ip = ipaddress.ip_address(host)
            if not ip.is_loopback:
                raise LoopbackPolicyError(f"Non-loopback host rejected: {host!r}")
        except ValueError as exc:
            raise LoopbackPolicyError(f"Non-loopback host rejected: {host!r}") from exc
    if parsed.username or parsed.password:
        raise LoopbackPolicyError("Credentials in loopback URL are prohibited.")
    return raw.rstrip("/")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise LoopbackPolicyError(
            f"HTTP redirect ({code}) to {newurl!r} is strictly blocked under Rule-1 policy."
        )


def _build_local_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )


def strip_thinking_blocks(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks emitted by local reasoning models."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()
    return cleaned


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from a local model response."""
    cleaned = strip_thinking_blocks(text)
    if not cleaned:
        raise ValueError("Empty LLM response; expected JSON object.")
    # 1. Direct JSON parse
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 2. Fenced ```json ... ``` block
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # 3. Balanced outer brace scan
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = cleaned[start : idx + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
        start = cleaned.find("{", start + 1)
    raise ValueError(f"Could not extract valid JSON object from response: {cleaned[:240]!r}")


@dataclass
class LLMCallRecord:
    role: str
    session_id: str
    model: str
    endpoint: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_s: float
    raw_text: str
    cleaned_text: str
    finish_reason: str = "stop"
    truncated_retry: bool = False


@dataclass
class LocalInfiniLMBackend:
    """Strictly local OpenAI-compatible client talking ONLY to local InfiniLM."""

    base_url: str = "http://127.0.0.1:8120"
    model: str = ""
    timeout_s: float = 300.0
    max_retries: int = 2
    thinking_mode: str = "adaptive"
    transport: Callable[[str, dict[str, Any], float], dict[str, Any]] | None = None
    call_history: list[LLMCallRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.base_url = validate_loopback_url(self.base_url)
        self._opener = _build_local_opener()

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.call_history)

    @property
    def total_latency_s(self) -> float:
        return round(sum(r.latency_s for r in self.call_history), 3)

    def new_isolated_session_id(self, role: str) -> str:
        """Create a fresh, unshared session token for Builder or Reviewer isolation."""
        return f"{role}-{uuid.uuid4().hex[:12]}"

    def _http_json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = validate_loopback_url(self.base_url) + path
        if self.transport is not None:
            return self.transport(url, payload or {}, self.timeout_s)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
        with self._opener.open(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)

    def probe_server(self, expected_model: str = "") -> dict[str, Any]:
        """Verify local InfiniLM server health & model identity on loopback."""
        t0 = time.perf_counter()
        models_resp = self._http_json("/v1/models", None)
        data = models_resp.get("data", [])
        ids = [item.get("id", "") for item in data if isinstance(item, dict) and item.get("id")]
        resolved = self.model or (ids[0] if ids else "")
        if expected_model and resolved and expected_model.lower() not in resolved.lower():
            if not any(expected_model.lower() in mid.lower() for mid in ids):
                raise RuntimeError(
                    f"Expected local model {expected_model!r} not served at {self.base_url}; got {ids}"
                )
            resolved = next(mid for mid in ids if expected_model.lower() in mid.lower())
        if not resolved:
            raise RuntimeError(f"No models reported by local InfiniLM server at {self.base_url}")
        self.model = resolved
        return {
            "ok": True,
            "endpoint": self.base_url,
            "loopback_verified": True,
            "served_models": ids,
            "resolved_model": resolved,
            "hostname": socket.gethostname(),
            "probe_s": round(time.perf_counter() - t0, 3),
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        session_id: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        enable_thinking: bool | None = None,
    ) -> LLMCallRecord:
        """Send a fresh chat completion request to local InfiniLM."""
        sid = session_id or self.new_isolated_session_id(role)
        if not self.model:
            self.probe_server()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if enable_thinking is False or (enable_thinking is None and self.thinking_mode == "off"):
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._http_json("/v1/chat/completions", payload)
                dt = round(time.perf_counter() - t0, 3)
                choices = resp.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Local InfiniLM returned empty choices: {resp}")
                msg = choices[0].get("message") or {}
                raw_text = msg.get("content") or ""
                if not raw_text and msg.get("reasoning_content"):
                    raw_text = str(msg.get("reasoning_content"))
                usage = resp.get("usage") or {}
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))
                tt = int(usage.get("total_tokens", pt + ct))
                rec = LLMCallRecord(
                    role=role,
                    session_id=sid,
                    model=self.model,
                    endpoint=self.base_url,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    total_tokens=tt,
                    latency_s=dt,
                    raw_text=raw_text,
                    cleaned_text=strip_thinking_blocks(raw_text),
                    finish_reason=str(choices[0].get("finish_reason", "stop")),
                )
                self.call_history.append(rec)
                return rec
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, RuntimeError) as exc:
                last_err = exc
                if isinstance(exc, LoopbackPolicyError):
                    raise
                if attempt < self.max_retries:
                    time.sleep(min(2.0 * (attempt + 1), 5.0))
        raise RuntimeError(f"Local InfiniLM call failed after retries: {last_err}") from last_err

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        session_id: str | None = None,
        temperature: float = 0.15,
        max_tokens: int = 4096,
        enable_thinking: bool | None = None,
    ) -> tuple[dict[str, Any], LLMCallRecord]:
        """Request and parse a structured JSON object with truncation-aware automatic recovery."""
        rec = self.chat(
            messages,
            role=role,
            session_id=session_id,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )
        try:
            return extract_json_object(rec.raw_text), rec
        except ValueError as first_err:
            was_truncated = rec.finish_reason == "length" or (
                max_tokens > 0 and rec.completion_tokens >= max_tokens - 8
            )
            if was_truncated:
                retry_max_tokens = min(max(int(max_tokens * 1.5), 4096), 8192)
                retry_temp = max(0.15, float(temperature))
                if role == "builder":
                    repair_instruction = (
                        f"Your previous output was truncated before finishing JSON (finish_reason={rec.finish_reason}, "
                        f"completion_tokens={rec.completion_tokens}/{max_tokens}). "
                        "Do NOT regenerate whole files or repeat long old_text blocks. "
                        'Emit ONLY a compact valid JSON object using mode="line_range" '
                        "(path, start_line, end_line, expected_anchor, new_text) or compact unified_diff "
                        "touching <= 40 lines per hunk, with concise preflight fields and no prose."
                    )
                else:
                    repair_instruction = (
                        f"Your previous output was truncated before finishing JSON (finish_reason={rec.finish_reason}, "
                        f"completion_tokens={rec.completion_tokens}/{max_tokens}). "
                        "Reply ONLY with a concise valid JSON object matching the requested schema, with no prose."
                    )
            else:
                retry_max_tokens = max_tokens
                retry_temp = 0.0
                repair_instruction = (
                    f"Your previous output could not be parsed as JSON ({first_err}). "
                    "Reply ONLY with a single valid JSON object matching the requested schema, with no prose."
                )
            repair_msgs = list(messages) + [
                {"role": "assistant", "content": rec.cleaned_text[:1200] or rec.raw_text[:1200]},
                {"role": "user", "content": repair_instruction},
            ]
            rec2 = self.chat(
                repair_msgs,
                role=role,
                session_id=rec.session_id,
                temperature=retry_temp,
                max_tokens=retry_max_tokens,
                enable_thinking=False,
            )
            rec2.truncated_retry = was_truncated
            try:
                return extract_json_object(rec2.raw_text), rec2
            except ValueError as second_err:
                if was_truncated or rec2.finish_reason == "length" or (
                    retry_max_tokens > 0 and rec2.completion_tokens >= retry_max_tokens - 8
                ):
                    raise JSONTruncationError(
                        f"Output truncated before completing valid JSON ({second_err})",
                        finish_reason=rec2.finish_reason,
                        completion_tokens=rec2.completion_tokens,
                        max_tokens=retry_max_tokens,
                        raw_preview=(rec2.cleaned_text or rec2.raw_text)[:240],
                    ) from second_err
                raise

    def build_guard_env(self) -> dict[str, str]:
        """Return subprocess env enabling sitecustomize socket guard and stripping proxies."""
        guard_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_guard")
        env = os.environ.copy()
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env.pop(k, None)
        env["NO_PROXY"] = "127.0.0.1,localhost,::1"
        env["INFINIEVO_LOCAL_ONLY"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{guard_dir}{os.pathsep}{prev_pp}" if prev_pp else guard_dir
        return env
