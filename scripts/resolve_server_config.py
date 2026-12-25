#!/usr/bin/env python3
"""Strict pre-launch resolver for the InfiniLM server.

Guarantees (exit 2 on any violation, BEFORE python BaseConfig ever sees a flag,
because BaseConfig.parse_known_args() only *warns* on unknown flags):
  * no literal "auto" survives: device / ctx-len / parser are resolved to concrete values
  * RESOLVED_DEVICE in {metax, nvidia, cpu}; RESOLVED_PORT valid int
  * RESOLVED_CTX_LEN is a positive int that satisfies the STATIC cold-cache VRAM bound
      weights + KV(C) + (H+1)*P*C*bytes (static_attn weights + mask, P = C - G) + margin <= usable VRAM
  * RESOLVED_PARSER in the InfiniLM allowlist
  * RESOLVED_ATTN in {default, paged-attn, flash-attn}; paged/flash only if INFINIEVO_PAGED_VERIFIED=1 (or REPOPILOT_PAGED_VERIFIED=1)
  * EXTRA_FLAGS: every token must be a known BaseConfig server flag (allowlist) - unknown => reject
Prints `export RESOLVED_*=...` lines (shell-quoted) and writes a JSON manifest.
"""
import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys

PARSERS = ["none", "hermes", "qwen3_coder", "llama3_json", "mistral", "minicpm5", "glm5", "deepseek_v4", "kimi_k3"]
ATTNS = ["default", "paged-attn", "flash-attn"]
DTYPES = ["bfloat16", "float16", "float32"]
# allowlisted extra flags: name -> takes_value
EXTRA_ALLOW = {"--enable-graph": False, "--disable-prefix-caching": False, "--enable-paged-attn": False,
               "--num-blocks": True, "--block-size": True, "--weight-load-mode": True, "--log-level": True,
               "--pre-transpose": False}
PARSER_BY_TYPE = {"qwen2": "hermes", "qwen3": "hermes", "qwen3_moe": "hermes", "llama": "llama3_json",
                  "mistral": "mistral", "minicpm": "minicpm5", "glm4": "glm5"}
CTX_LADDER = [32768, 24576, 16384, 12288, 8192, 6144, 4096]
GiB = 1024 ** 3


def die(msg):
    sys.stderr.write("resolve_server_config: ERROR: %s\n" % msg)
    sys.exit(2)


def detect_device():
    if shutil.which("mx-smi"):
        return "metax"
    if shutil.which("nvidia-smi"):
        return "nvidia"
    die("device=auto but neither mx-smi nor nvidia-smi found; set DEVICE explicitly")


def vram_total_bytes(device, phys):
    try:
        if device == "metax":
            out = subprocess.run(["mx-smi"], stdout=subprocess.PIPE, timeout=15).stdout.decode()
            lines = out.splitlines()
            for i, ln in enumerate(lines):
                m = re.match(r"^\|\s*(\d+)\s+MetaX", ln)
                if m and int(m.group(1)) == phys and i + 1 < len(lines):
                    mm = re.search(r"(\d+)/(\d+)\s*MiB", lines[i + 1])
                    if mm:
                        return int(mm.group(2)) * 1024 ** 2, int(mm.group(1)) * 1024 ** 2
        elif device == "nvidia":
            out = subprocess.run(["nvidia-smi", "-i", str(phys), "--query-gpu=memory.total,memory.used",
                                  "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, timeout=15).stdout.decode()
            t, u = [int(x) for x in out.strip().split(",")]
            return t * 1024 ** 2, u * 1024 ** 2
    except Exception:
        pass
    return None, None


def model_facts(path):
    cfgp = os.path.join(path, "config.json")
    if not os.path.isfile(cfgp):
        die("MODEL_PATH has no config.json: %s" % path)
    with open(cfgp, "r", encoding="utf-8") as _f:
        c = json.load(_f)
    H = c.get("num_attention_heads")
    KVH = c.get("num_key_value_heads", H)
    L = c.get("num_hidden_layers")
    hd = c.get("head_dim") or (c.get("hidden_size", 0) // max(H or 1, 1))
    if not all(isinstance(x, int) and x > 0 for x in (H, KVH, L, hd)):
        die("cannot read attention geometry from config.json")
    wbytes = sum(os.path.getsize(p) for p in glob.glob(os.path.join(path, "*.safetensors")))
    if wbytes == 0:
        die("no *.safetensors weights under MODEL_PATH")
    return {"model_type": c.get("model_type"), "heads": H, "kv_heads": KVH, "layers": L, "head_dim": hd,
            "max_position_embeddings": c.get("max_position_embeddings"), "weights_bytes": wbytes,
            "torch_dtype": c.get("torch_dtype")}


def static_need(f, C, G, dtype_bytes=2, margin=6 * GiB):
    w_eff = f["weights_bytes"]
    if dtype_bytes == 4 and f.get("torch_dtype") in ("bfloat16", "float16"):
        w_eff = f["weights_bytes"] * 2
    kv = 2 * f["layers"] * f["kv_heads"] * f["head_dim"] * dtype_bytes * C
    P = max(C - G, 1)
    attn_ws = (f["heads"] + 1) * P * C * dtype_bytes
    return w_eff + kv + attn_ws + margin, {"weights": w_eff, "kv": kv,
                                           "static_attn_cold": attn_ws, "margin": margin}


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--port", required=True)
    ap.add_argument("--ctx-len", required=True)
    ap.add_argument("--parser", required=True)
    ap.add_argument("--attn", default="default")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-new-tokens", default="2048")
    ap.add_argument("--physical-gpu", default="0")
    ap.add_argument("--extra-flags", default="")
    ap.add_argument("--out-manifest", required=True)
    a, unknown = ap.parse_known_args()
    if unknown:
        die("unknown resolver arguments: %s" % unknown)

    mp = os.path.realpath(a.model_path)
    if not os.path.isdir(mp):
        die("MODEL_PATH is not a directory: %s" % a.model_path)
    f = model_facts(mp)

    dev = a.device.strip().lower()
    if dev == "auto":
        dev = detect_device()
    if dev not in ("metax", "nvidia", "cpu"):
        die("unsupported DEVICE %r (allowed: auto, metax, nvidia, cpu)" % a.device)

    if not re.fullmatch(r"\d{2,5}", a.port) or not (1024 <= int(a.port) <= 65535):
        die("PORT must be an integer in [1024, 65535], got %r" % a.port)
    if not re.fullmatch(r"\d+", a.physical_gpu):
        die("physical gpu index must be an int")
    phys = int(a.physical_gpu)

    if a.dtype not in DTYPES:
        die("DTYPE %r not in %s" % (a.dtype, DTYPES))
    if not re.fullmatch(r"\d+", a.max_new_tokens) or not (16 <= int(a.max_new_tokens) <= 8192):
        die("MAX_NEW_TOKENS must be int in [16, 8192]")
    G = int(a.max_new_tokens)

    attn = a.attn.strip()
    if attn not in ATTNS:
        die("ATTN %r not in %s" % (attn, ATTNS))
    paged_ok = (os.environ.get("INFINIEVO_PAGED_VERIFIED") == "1") or (os.environ.get("REPOPILOT_PAGED_VERIFIED") == "1")
    if attn != "default" and not paged_ok:
        die("ATTN=%s requested but paged/flash is not verified on this platform (set INFINIEVO_PAGED_VERIFIED=1 "
            "only after a passing diagnostic run)" % attn)

    parser = a.parser.strip()
    if parser == "auto":
        parser = PARSER_BY_TYPE.get(f["model_type"])
        if not parser:
            die("PARSER=auto cannot map model_type %r; set PARSER explicitly" % f["model_type"])
    if parser not in PARSERS:
        die("PARSER %r not in InfiniLM allowlist %s" % (parser, PARSERS))

    dtype_bytes = 4 if a.dtype == "float32" else 2
    total, used = vram_total_bytes(dev, phys) if dev != "cpu" else (None, None)
    usable = int(total * 0.92) - (used or 0) if total else None
    max_pos = f.get("max_position_embeddings")
    ctx = a.ctx_len.strip()
    budget = None

    def _check_ctx_fit(C):
        if C < 1024 or C <= G + 256:
            return False, None, "CTX_LEN=%d too small for MAX_NEW_TOKENS=%d (need C > G + 256)" % (C, G)
        if max_pos and C > max_pos:
            return False, None, "CTX_LEN=%d exceeds model max_position_embeddings=%d" % (C, max_pos)
        if dev == "cpu":
            return True, None, None
        if usable is None:
            if C > 4096:
                return False, None, "CTX_LEN=%d rejected: VRAM telemetry unavailable on %s (fail-closed ceiling 4096)" % (C, dev)
            return True, None, None
        need, b = static_need(f, C, G, dtype_bytes=dtype_bytes)
        if attn != "default":
            need -= b["static_attn_cold"]
            b = dict(b, static_attn_cold=0)
        if need > usable:
            return False, b, "CTX_LEN=%d violates %s cold-cache VRAM bound: need %.2f GiB > usable %.2f GiB" % (
                C, attn, need / GiB, usable / GiB)
        return True, b, None

    if ctx == "auto":
        if usable is None and dev != "cpu":
            die("CTX_LEN=auto requires VRAM telemetry; set CTX_LEN explicitly")
        chosen = None
        for C in CTX_LADDER:
            ok, b, _ = _check_ctx_fit(C)
            if ok:
                chosen, budget = C, b
                break
        if not chosen:
            die("no context length in %s fits usable VRAM (%.2f GiB) and MAX_NEW_TOKENS=%d" % (
                CTX_LADDER, (usable or 0) / GiB, G))
        ctx = chosen
    else:
        if not re.fullmatch(r"\d+", ctx):
            die("CTX_LEN must be 'auto' or a positive integer, got %r" % ctx)
        ctx = int(ctx)
        ok, budget, err = _check_ctx_fit(ctx)
        if not ok:
            die(err)

    toks = shlex.split(a.extra_flags) if a.extra_flags.strip() else []
    EXTRA_VALS = {"--log-level": {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"},
                  "--weight-load-mode": {"async", "sync"}}
    EXTRA_INT = {"--num-blocks", "--block-size"}
    i, extra = 0, []
    while i < len(toks):
        t = toks[i]
        if t not in EXTRA_ALLOW:
            die("EXTRA_FLAGS contains unknown/forbidden flag %r (allowlist: %s)" % (t, sorted(EXTRA_ALLOW)))
        if t == "--enable-paged-attn" and not paged_ok:
            die("--enable-paged-attn requires INFINIEVO_PAGED_VERIFIED=1")
        extra.append(t)
        if EXTRA_ALLOW[t]:
            if i + 1 >= len(toks):
                die("flag %s requires a value" % t)
            val = toks[i + 1]
            if not val or val.startswith("-") or val.lower() == "auto":
                die("invalid value for %s: %r" % (t, val))
            if t in EXTRA_VALS and val not in EXTRA_VALS[t]:
                die("invalid value for %s: %r (allowed: %s)" % (t, val, sorted(EXTRA_VALS[t])))
            if t in EXTRA_INT and (not re.fullmatch(r"\d+", val) or int(val) < 1):
                die("invalid integer value for %s: %r" % (t, val))
            extra.append(val)
            i += 1
        i += 1

    resolved = {"RESOLVED_DEVICE": dev, "RESOLVED_PORT": str(int(a.port)), "RESOLVED_CTX_LEN": str(ctx),
                "RESOLVED_PARSER": parser, "RESOLVED_ATTN": attn, "RESOLVED_DTYPE": a.dtype,
                "RESOLVED_MAX_NEW_TOKENS": str(G), "RESOLVED_EXTRA_FLAGS": " ".join(shlex.quote(x) for x in extra)}
    for k, v in resolved.items():
        if k != "RESOLVED_EXTRA_FLAGS" and (v == "" or "auto" in v.lower().split()):
            die("internal: %s unresolved (%r)" % (k, v))
        if re.search(r"(?<![\w-])auto(?![\w-])", v):
            die("literal 'auto' survived in %s" % k)
    manifest = {"model_path": mp, "model_facts": f, "device": dev, "physical_gpu": phys, "port": int(a.port),
                "max_cache_len": ctx, "parser": parser, "attn": attn, "dtype": a.dtype, "max_new_tokens": G,
                "extra_flags": extra, "vram_total_bytes": total, "vram_used_bytes_at_resolve": used,
                "vram_usable_bytes": usable, "static_budget_at_ctx": budget,
                "sampling": {"temperature": 0, "top_k": 1, "top_p": 1.0}, "max_batch_size": 1,
                "weights_manifest": os.environ.get("WEIGHTS_MANIFEST")}
    os.makedirs(os.path.dirname(os.path.realpath(a.out_manifest)), exist_ok=True)
    with open(a.out_manifest, "w", encoding="utf-8") as _f:
        json.dump(manifest, _f, indent=1)
    for k, v in resolved.items():
        print("export %s=%s" % (k, shlex.quote(v)))


if __name__ == "__main__":
    main()
