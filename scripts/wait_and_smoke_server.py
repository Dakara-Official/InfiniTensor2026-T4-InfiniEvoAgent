#!/usr/bin/env python3
"""Wait for the InfiniLM server: loopback-validated /health, /v1/models, and 1-token smoke test."""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect blocked: {newurl}", headers, fp)


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def validate_loopback_url(url):
    p = urllib.parse.urlparse(url)
    if p.scheme != "http" or p.hostname not in _LOOPBACK_HOSTS:
        raise ValueError(f"Refusing non-loopback server URL: {url!r}")
    return url.rstrip("/")


def http(method, url, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except Exception as e:  # noqa
        return None, str(e)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out-probe", required=True)
    a = ap.parse_args()
    base_url = validate_loopback_url(a.url)
    t0 = time.monotonic()
    probe = {"url": base_url, "pid": a.pid}
    while True:
        if not alive(a.pid):
            probe["error"] = "server process exited before becoming healthy"
            break
        st, _ = http("GET", base_url + "/health", timeout=5)
        if st == 200:
            probe["health_seconds"] = round(time.monotonic() - t0, 2)
            break
        if time.monotonic() - t0 > a.timeout:
            probe["error"] = "health timeout after %ss" % a.timeout
            break
        time.sleep(2)
    if "error" not in probe:
        st, body = http("GET", base_url + "/v1/models")
        probe["models_status"] = st
        try:
            probe["models"] = [m["id"] for m in json.loads(body)["data"]]
        except Exception:
            probe["error"] = "bad /v1/models: %s" % body[:200]
    if "error" not in probe:
        t1 = time.monotonic()
        st, body = http("POST", base_url + "/v1/chat/completions", {
            "model": probe["models"][0], "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 1, "temperature": 0, "top_k": 1, "top_p": 1.0, "stream": False}, timeout=300)
        probe["smoke_status"] = st
        probe["smoke_seconds"] = round(time.monotonic() - t1, 3)
        try:
            j = json.loads(body)
            probe["smoke_usage"] = j.get("usage")
            probe["smoke_finish_reason"] = j["choices"][0].get("finish_reason")
            probe["smoke_text"] = j["choices"][0]["message"].get("content")
            if st != 200 or j["usage"]["completion_tokens"] < 1:
                probe["error"] = "1-token smoke failed"
        except Exception:
            probe["error"] = "bad smoke response: %s" % body[:300]
    probe["ok"] = "error" not in probe
    probe["total_seconds"] = round(time.monotonic() - t0, 2)
    with open(a.out_probe, "w", encoding="utf-8") as f:
        json.dump(probe, f, indent=1)
    sys.stderr.write(json.dumps(probe) + "\n")
    sys.exit(0 if probe["ok"] else 1)


if __name__ == "__main__":
    main()
