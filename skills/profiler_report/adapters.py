"""Chip-agnostic profiler adapters for NVIDIA, MetaX, Ascend, and Edge CPU."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Any

OPS_TRACE_LINE_RE = re.compile(r"(?:device|backend)\s*[:=]\s*([a-z0-9_]+).*?(?:op|name)\s*[:=]\s*([A-Za-z0-9_]+)", re.I)
OPS_COLON_RE = re.compile(r"\b(nvidia|metax|ascend|cpu):([A-Za-z0-9_]+)\b")


@dataclass
class ProfileSnapshot:
    adapter: str
    device: str
    hardware_name: str
    peak_vram_mib: float
    total_vram_mib: float
    peak_rss_mib: float
    load_s: float = 0.0
    decode_tok_s: float = 0.0
    batch4_tok_s: float = 0.0
    ops_by_device: dict[str, int] = field(default_factory=dict)
    top_ops: dict[str, int] = field(default_factory=dict)
    signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "device": self.device,
            "hardware_name": self.hardware_name,
            "peak_vram_mib": self.peak_vram_mib,
            "total_vram_mib": self.total_vram_mib,
            "peak_rss_mib": self.peak_rss_mib,
            "load_s": self.load_s,
            "decode_tok_s": self.decode_tok_s,
            "batch4_tok_s": self.batch4_tok_s,
            "ops_by_device": dict(self.ops_by_device),
            "top_ops": dict(self.top_ops),
            "signals": list(self.signals),
        }


def parse_infini_ops_trace(trace_text: str) -> tuple[dict[str, int], dict[str, int]]:
    """Parse `INFINI_OPS_TRACE_CALLS=1` stdout into per-device and per-op counts."""
    by_dev: dict[str, int] = {}
    by_op: dict[str, int] = {}
    for ln in (trace_text or "").splitlines():
        m = OPS_COLON_RE.search(ln)
        if not m:
            m = OPS_TRACE_LINE_RE.search(ln)
        if m:
            dev = m.group(1).lower()
            op = m.group(2)
            by_dev[dev] = by_dev.get(dev, 0) + 1
            by_op[op] = by_op.get(op, 0) + 1
    return by_dev, dict(sorted(by_op.items(), key=lambda kv: (-kv[1], kv[0])))


def _infer_signals(metrics: dict[str, Any], ops_by_dev: dict[str, int], top_ops: dict[str, int]) -> list[str]:
    signals: list[str] = []
    peak_vram = float(metrics.get("peak_vram_mib") or 0.0)
    if peak_vram >= 18000.0:
        signals.append("vram")
    if float(metrics.get("load_s") or 0.0) >= 4.0:
        signals.append("load")
    if float(metrics.get("decode_tok_s") or metrics.get("decode_short_tok_s") or 0.0) > 0:
        signals.append("decode")
    if float(metrics.get("batch4_tok_s") or metrics.get("seq4_tok_s") or 0.0) > 0:
        signals.append("batch4")
    if float(metrics.get("peak_rss_mib") or 0.0) >= 2048.0:
        signals.append("rss")
    if any("Marlin" in op for op in top_ops):
        signals.append("marlin_w4")
    if any("Delta" in op or "CausalConv" in op for op in top_ops):
        signals.append("deltanet")
    if ops_by_dev.get("ascend", 0) > 0:
        signals.append("npu_ops")
    return sorted(set(signals)) or ["vram", "decode"]


def adapter_nvidia_nvml_trace(metrics: dict[str, Any] | None = None, trace_text: str = "") -> ProfileSnapshot:
    m = dict(metrics or {})
    hw = str(m.get("hardware_name") or "NVIDIA CUDA GPU")
    total_vram = float(m.get("total_vram_mib") or 0.0)
    if not m and shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=8,
            ).splitlines()[0]
            parts = [x.strip() for x in out.split(",")]
            if len(parts) >= 3:
                hw = parts[0]
                m["peak_vram_mib"] = float(parts[1])
                total_vram = float(parts[2])
        except Exception:
            pass
    by_dev, top_ops = parse_infini_ops_trace(trace_text)
    return ProfileSnapshot(
        adapter="nvidia_nvml_trace",
        device="cuda",
        hardware_name=hw,
        peak_vram_mib=float(m.get("peak_vram_mib") or 0.0),
        total_vram_mib=total_vram,
        peak_rss_mib=float(m.get("peak_rss_mib") or 0.0),
        load_s=float(m.get("load_s") or 0.0),
        decode_tok_s=float(m.get("decode_tok_s") or m.get("decode_short_tok_s") or 0.0),
        batch4_tok_s=float(m.get("batch4_tok_s") or m.get("seq4_tok_s") or 0.0),
        ops_by_device=by_dev,
        top_ops=top_ops,
        signals=_infer_signals(m, by_dev, top_ops),
    )


def adapter_metax_mxsmi_trace(metrics: dict[str, Any] | None = None, trace_text: str = "") -> ProfileSnapshot:
    m = dict(metrics or {})
    by_dev, top_ops = parse_infini_ops_trace(trace_text)
    return ProfileSnapshot(
        adapter="metax_mxsmi_trace",
        device="metax",
        hardware_name=str(m.get("hardware_name") or "MetaX C550"),
        peak_vram_mib=float(m.get("peak_vram_mib") or 0.0),
        total_vram_mib=float(m.get("total_vram_mib") or 65536.0),
        peak_rss_mib=float(m.get("peak_rss_mib") or 0.0),
        load_s=float(m.get("load_s") or 0.0),
        decode_tok_s=float(m.get("decode_tok_s") or m.get("decode_short_tok_s") or 0.0),
        batch4_tok_s=float(m.get("batch4_tok_s") or m.get("seq4_tok_s") or 0.0),
        ops_by_device=by_dev,
        top_ops=top_ops,
        signals=_infer_signals(m, by_dev, top_ops),
    )


def adapter_ascend_msprof(metrics: dict[str, Any] | None = None, trace_text: str = "") -> ProfileSnapshot:
    m = dict(metrics or {})
    by_dev, top_ops = parse_infini_ops_trace(trace_text)
    return ProfileSnapshot(
        adapter="ascend_msprof",
        device="ascend",
        hardware_name=str(m.get("hardware_name") or "Huawei Ascend 910_9382"),
        peak_vram_mib=float(m.get("peak_vram_mib") or 0.0),
        total_vram_mib=float(m.get("total_vram_mib") or 65536.0),
        peak_rss_mib=float(m.get("peak_rss_mib") or 0.0),
        load_s=float(m.get("load_s") or 0.0),
        decode_tok_s=float(m.get("decode_tok_s") or m.get("decode_short_tok_s") or 0.0),
        batch4_tok_s=float(m.get("batch4_tok_s") or m.get("seq4_tok_s") or 0.0),
        ops_by_device=by_dev,
        top_ops=top_ops,
        signals=_infer_signals(m, by_dev, top_ops),
    )


def adapter_cpu_edge_proc(metrics: dict[str, Any] | None = None, trace_text: str = "") -> ProfileSnapshot:
    m = dict(metrics or {})
    peak_rss = float(m.get("peak_rss_mib") or 0.0)
    if peak_rss == 0.0 and os.path.isfile("/proc/self/status"):
        try:
            with open("/proc/self/status", encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith("VmHWM:"):
                        peak_rss = round(int(ln.split()[1]) / 1024.0, 1)
                        break
        except OSError:
            pass
    by_dev, top_ops = parse_infini_ops_trace(trace_text)
    sigs = sorted(set(_infer_signals(m, by_dev, top_ops) + ["rss", "zero_torch", "edge_footprint"]))
    return ProfileSnapshot(
        adapter="cpu_edge_proc",
        device="cpu",
        hardware_name=str(m.get("hardware_name") or "Pure-CPU Edge Node"),
        peak_vram_mib=0.0,
        total_vram_mib=0.0,
        peak_rss_mib=peak_rss,
        load_s=float(m.get("load_s") or 0.0),
        decode_tok_s=float(m.get("decode_tok_s") or m.get("decode_short_tok_s") or 0.0),
        batch4_tok_s=float(m.get("batch4_tok_s") or m.get("seq4_tok_s") or 0.0),
        ops_by_device=by_dev,
        top_ops=top_ops,
        signals=sigs,
    )


ADAPTER_REGISTRY = {
    "nvidia_nvml_trace": adapter_nvidia_nvml_trace,
    "metax_mxsmi_trace": adapter_metax_mxsmi_trace,
    "ascend_msprof": adapter_ascend_msprof,
    "cpu_edge_proc": adapter_cpu_edge_proc,
}

DEVICE_TO_ADAPTER = {
    "cuda": "nvidia_nvml_trace",
    "nvidia": "nvidia_nvml_trace",
    "metax": "metax_mxsmi_trace",
    "ascend": "ascend_msprof",
    "cpu": "cpu_edge_proc",
}


def detect_best_adapter(device: str = "") -> str:
    if device and device.lower() in DEVICE_TO_ADAPTER:
        return DEVICE_TO_ADAPTER[device.lower()]
    if shutil.which("nvidia-smi"):
        return "nvidia_nvml_trace"
    if shutil.which("mx-smi"):
        return "metax_mxsmi_trace"
    if shutil.which("npu-smi"):
        return "ascend_msprof"
    return "cpu_edge_proc"


def profile_with_adapter(
    device: str,
    metrics: dict[str, Any] | None = None,
    trace_text: str = "",
) -> ProfileSnapshot:
    name = detect_best_adapter(device)
    return ADAPTER_REGISTRY[name](metrics=metrics, trace_text=trace_text)
