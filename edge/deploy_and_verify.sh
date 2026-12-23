#!/usr/bin/env bash
# Automated Edge Deployment & Verification Harness (v4.1 — honors all profile flags, supports EDGE_INHERIT_DEFAULTS=1, strict checks)
# Usage:
#   ./deploy_and_verify.sh --source-dir <evolved_infinilm> --prefix <install_prefix> \
#                          --model-path <model_dir> --profile <profiles/edge_*.env> [--out-json <file>]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR=""
PREFIX=""
MODEL_PATH=""
PROFILE=""
OUT_JSON=""
TIMEOUT_SEC="${EDGE_TIMEOUT_SEC:-600}"

need_val() { [ $# -ge 2 ] || { echo "Missing value for $1" >&2; exit 2; }; }

while [ $# -gt 0 ]; do
  case "$1" in
    --source-dir) need_val "$@"; SOURCE_DIR="$2"; shift 2 ;;
    --prefix) need_val "$@"; PREFIX="$2"; shift 2 ;;
    --model-path) need_val "$@"; MODEL_PATH="$2"; shift 2 ;;
    --profile) need_val "$@"; PROFILE="$2"; shift 2 ;;
    --out-json) need_val "$@"; OUT_JSON="$2"; shift 2 ;;
    --timeout) need_val "$@"; TIMEOUT_SEC="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

SOURCE_DIR="${SOURCE_DIR:?--source-dir required}"
PREFIX="${PREFIX:?--prefix required}"
MODEL_PATH="${MODEL_PATH:?--model-path required}"
PROFILE="${PROFILE:?--profile required}"
[ -f "$PROFILE" ] || { echo "[deploy_and_verify] ERROR: profile not found: $PROFILE" >&2; exit 2; }
source "$PROFILE"

PY="${EDGE_PYTHON:-python3}"
export OMP_NUM_THREADS="${EDGE_OMP_THREADS:-8}"
export INFINI_ROOT="$PREFIX"
export INFINILM_CXX11_ABI=1
export PYTHONPATH="$SOURCE_DIR/python"
TL="$("$PY" -c 'import torch,os;print(os.path.dirname(torch.__file__)+"/lib")' 2>/dev/null || true)"
export LD_LIBRARY_PATH="$SOURCE_DIR/python/infinilm/_lib:$PREFIX/lib${TL:+:$TL}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ "$EDGE_DEVICE" = "cpu" ] && export MACA_VISIBLE_DEVICES="" && export CUDA_VISIBLE_DEVICES=""

timeout "${TIMEOUT_SEC}" "$PY" - "$SOURCE_DIR" "$MODEL_PATH" "$EDGE_DEVICE" "$EDGE_DTYPE" \
  "${EDGE_CACHE_TYPE:-static}" "$EDGE_MAX_CACHE_LEN" "$EDGE_MAX_TOKENS" \
  "${EDGE_ATTN_BACKEND:-default}" "${EDGE_ENABLE_GRAPH:-0}" "${EDGE_INHERIT_DEFAULTS:-0}" "${OUT_JSON:-}" <<'PY'
import hashlib, json, os, re, subprocess, sys, threading, time
(source_dir, model_path, device, dtype, cache_type, max_cache, max_toks,
 attn_backend, enable_graph_s, inherit_defaults_s, out_json) = sys.argv[1:12]
max_cache, max_toks = int(max_cache), int(max_toks)
enable_graph = str(enable_graph_s).strip().lower() in ("1", "true", "yes", "on")
inherit_defaults = str(inherit_defaults_s).strip().lower() in ("1", "true", "yes", "on")
pid = os.getpid()

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

def rss_hwm():
    rss = hwm = None
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("VmRSS:"): rss = round(int(ln.split()[1]) / 1024.0, 1)
            elif ln.startswith("VmHWM:"): hwm = round(int(ln.split()[1]) / 1024.0, 1)
    return rss, hwm

def pid_vram():
    if device == "cpu":
        return None
    for cmd_kind in ("mx-smi", "nvidia-smi"):
        try:
            if cmd_kind == "mx-smi":
                out = subprocess.check_output(["mx-smi"], text=True, stderr=subprocess.DEVNULL, timeout=10)
                for ln in out.splitlines():
                    m = re.match(r"^\|\s*\d+\s+(\d+)\s+\S+\s+(\d+)\s*\|", ln)
                    if m and int(m.group(1)) == pid:
                        return int(m.group(2))
            else:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    text=True, stderr=subprocess.DEVNULL, timeout=10,
                )
                for ln in out.splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                        return int(float(parts[1]))
        except Exception:
            pass
    return None

class PeakPoller(threading.Thread):
    def __init__(self, interval=0.15):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = None
        self._stop_ev = threading.Event()
    def run(self):
        while not self._stop_ev.is_set():
            v = pid_vram()
            if v is not None and (self.peak is None or v > self.peak):
                self.peak = v
            self._stop_ev.wait(self.interval)
    def stop(self):
        self._stop_ev.set()
        self.join(timeout=2.0)

def private_dirty_mib():
    try:
        with open("/proc/self/smaps_rollup", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("Private_Dirty:"):
                    return round(int(ln.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return None

if device != "cpu":
    try:
        import torch  # noqa: F401
    except ImportError:
        pass
import infinilm, _infinilm
from infinilm.llm.llm import LLM
from infinilm.llm.request import InferenceRequest, RequestStatus
from infinilm.llm.sampling_params import SamplingParams

src_real = os.path.realpath(source_dir)
pkg_real = os.path.realpath(infinilm.__file__)
ext_real = os.path.realpath(_infinilm.__file__)
rt_real = os.path.join(src_real, "python", "infinilm", "_lib", "libinfinilm_runtime.so")
if not pkg_real.startswith(src_real + os.sep) or not ext_real.startswith(src_real + os.sep):
    raise RuntimeError(f"Import isolation failure: pkg={pkg_real}, ext={ext_real}, expected under {src_real}")
if not os.path.isfile(rt_real):
    raise RuntimeError(f"Missing target runtime shared library: {rt_real}")

poller = PeakPoller(0.15) if device != "cpu" else None
if poller:
    poller.start()

try:
    llm_kwargs = {
        "model_path": model_path,
        "device": device,
        "dtype": dtype,
        "tensor_parallel_size": 1,
        "attn_backend": attn_backend,
        "max_cache_len": max_cache,
        "max_tokens": max_toks,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "enable_prefix_caching": False,
    }
    # Explicitly honor profile cache_type & EDGE_ENABLE_GRAPH unless EDGE_INHERIT_DEFAULTS=1
    if not inherit_defaults:
        llm_kwargs["cache_type"] = cache_type
        llm_kwargs["enable_graph"] = enable_graph

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = round(time.perf_counter() - t0, 3)

    prompts = [
        "Explain KV cache memory usage on edge devices in two sentences.",
        "Write a concise Python function to compute factorial recursively.",
        "What causes memory bandwidth bottlenecks in autoregressive decoding?",
        "Summarize how batching improves edge inference throughput in two lines.",
    ]
    sp = SamplingParams(temperature=0.0, top_k=1, top_p=1.0, max_tokens=max_toks)
    _ = llm.generate([prompts[0]], sampling_params=SamplingParams(temperature=0.0, top_k=1, top_p=1.0, max_tokens=4), use_tqdm=False)

    results = []
    all_finished = True
    for idx, p in enumerate(prompts[:2]):
        eng = llm.engine
        toks = list(eng.tokenize(p))
        req = InferenceRequest(
            request_id=f"edge-{idx}", prompt=p, prompt_token_ids=toks,
            processed_inputs=None, mm_token_index_mappings=None, has_multimodal_inputs=False,
            sampling_params=sp, eos_token_ids=eng.eos_token_ids,
        )
        eng.add_request(req)
        ts = time.perf_counter()
        tf = None
        while not req.is_finished():
            eng.step()
            if tf is None and req.get_num_generated_tokens() > 0:
                tf = time.perf_counter()
        te = time.perf_counter()
        c0 = req.to_request_output().outputs[0]
        st_name = req.status.name if isinstance(req.status, RequestStatus) else str(req.status)
        if st_name != "FINISHED" or not c0.token_ids:
            all_finished = False
        ttft = (tf - ts) * 1000.0 if tf else 0.0
        dec_ms = (te - tf) * 1000.0 if tf else 0.0
        n_out = len(c0.token_ids)
        tpot = dec_ms / max(n_out - 1, 1) if n_out > 1 else 0.0
        results.append({
            "prompt_idx": idx,
            "status": st_name,
            "in_toks": len(toks),
            "out_toks": n_out,
            "ttft_ms": round(ttft, 2),
            "tpot_ms": round(tpot, 2),
            "decode_tok_s": round(1000.0 / max(tpot, 1e-6), 2) if tpot > 0 else 0.0,
            "token_ids": list(c0.token_ids),
            "text_head": c0.text[:100],
        })

    tb0 = time.perf_counter()
    batch_outs = llm.generate(prompts, sampling_params=sp, use_tqdm=False)
    tb1 = time.perf_counter()
    batch_ids = [list(o.outputs[0].token_ids) if o.outputs else [] for o in batch_outs]
    if len(batch_ids) != len(prompts) or any(len(x) < 1 for x in batch_ids):
        all_finished = False
    batch_toks = sum(len(x) for x in batch_ids)
    batch4 = {
        "n_prompts": len(prompts),
        "out_toks": batch_toks,
        "total_s": round(tb1 - tb0, 4),
        "tok_s": round(batch_toks / max(tb1 - tb0, 1e-6), 2),
        "token_ids_per_prompt": batch_ids,
    }

    rss, hwm = rss_hwm()
    pdirty = private_dirty_mib()
    vram_post = pid_vram()
    obs_cfg = {}
    try:
        ec = llm.engine.config
        for attr in ("enable_graph", "max_batch_size", "static_cache_capacity", "cache_type", "num_blocks", "block_size", "enable_mixed_batching", "max_cache_len", "attn_backend", "weight_load_mode"):
            if hasattr(ec, attr):
                obs_cfg[attr] = getattr(ec, attr)
    except Exception:
        pass
    llm.close()
finally:
    if poller:
        poller.stop()

report = {
    "ok": bool(all_finished and len(results) == 2 and batch4["out_toks"] > 0),
    "device": device,
    "dtype": dtype,
    "cache_type": cache_type,
    "max_cache_len": max_cache,
    "inherit_defaults": inherit_defaults,
    "observed_engine_config": obs_cfg,
    "load_s": load_s,
    "steady_rss_mib": rss,
    "peak_rss_mib": hwm,
    "private_dirty_mib": pdirty,
    "vram_mib": vram_post,
    "peak_vram_polled_mib": poller.peak if poller else None,
    "infinilm_file": pkg_real,
    "ext_file": ext_real,
    "ext_sha256": sha256_file(ext_real),
    "rt_sha256": sha256_file(rt_real),
    "results": results,
    "batch4": batch4,
}
print(json.dumps(report, indent=2, ensure_ascii=False))
if out_json:
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
if not report["ok"]:
    raise SystemExit(2)
PY
