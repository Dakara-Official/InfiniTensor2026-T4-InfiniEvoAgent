"""RSIBench-Infra Multi-Objective Evolutionary Archive & 3D Pareto UCB1 Selector.

Tracks candidate optimization states across the 3D objective space:
    (speedup_composite_G, vram_efficiency_M, accuracy_pass_rate)
Computes exact non-dominated Pareto frontiers, 3D hypervolume proxy, and UCB1
parent + RSIBench-Infra layer (`engine` | `kernel` | `build_runtime`) selection
for multi-round RLCR search.
"""
from __future__ import annotations

import json
import math
import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any

RSIBENCH_LAYERS: tuple[str, ...] = ("engine", "kernel", "build_runtime")


@dataclass
class ArchiveEntry:
    entry_id: str
    parent_id: str | None
    round_idx: int
    commit_sha: str
    layer: str
    speedup: float
    vram_mib: float
    vram_efficiency: float
    accuracy_score: float
    composite_g: float
    gates_passed: int
    gates_total: int = 24
    promoted: bool = False
    visits: int = 1
    reward_sum: float = 0.0
    notes: str = ""

    def objective_vector(self) -> tuple[float, float, float]:
        """Higher-is-better 3D objective vector: (speedup, vram_efficiency, accuracy_score)."""
        return (float(self.speedup), float(self.vram_efficiency), float(self.accuracy_score))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ArchiveEntry:
        return cls(
            entry_id=str(d["entry_id"]),
            parent_id=d.get("parent_id"),
            round_idx=int(d["round_idx"]),
            commit_sha=str(d["commit_sha"]),
            layer=str(d["layer"]),
            speedup=float(d["speedup"]),
            vram_mib=float(d["vram_mib"]),
            vram_efficiency=float(d["vram_efficiency"]),
            accuracy_score=float(d["accuracy_score"]),
            composite_g=float(d["composite_g"]),
            gates_passed=int(d["gates_passed"]),
            gates_total=int(d.get("gates_total", 24)),
            promoted=bool(d.get("promoted", False)),
            visits=int(d.get("visits", 1)),
            reward_sum=float(d.get("reward_sum", 0.0)),
            notes=str(d.get("notes", "")),
        )


def _is_finite_entry(e: ArchiveEntry) -> bool:
    return all(math.isfinite(x) for x in e.objective_vector()) and math.isfinite(float(e.composite_g))


def dominates(a: ArchiveEntry, b: ArchiveEntry, *, eps: float = 1e-9) -> bool:
    """Return True iff finite entry `a` Pareto-dominates finite `b` across (speedup, vram_efficiency, accuracy)."""
    if not (_is_finite_entry(a) and _is_finite_entry(b)):
        return False
    va = a.objective_vector()
    vb = b.objective_vector()
    ge_all = all(x >= y - eps for x, y in zip(va, vb))
    gt_any = any(x > y + eps for x, y in zip(va, vb))
    return ge_all and gt_any


class ParetoArchive:
    """Evolutionary multi-objective archive with UCB1 parent & RSIBench layer selection."""

    def __init__(self, allowed_layers: tuple[str, ...] = RSIBENCH_LAYERS) -> None:
        self.allowed_layers: tuple[str, ...] = tuple(allowed_layers) or RSIBENCH_LAYERS
        self.entries: list[ArchiveEntry] = []
        self.layer_visits: dict[str, int] = {layer: 0 for layer in self.allowed_layers}
        self.layer_rewards: dict[str, float] = {layer: 0.0 for layer in self.allowed_layers}

    def add(self, entry: ArchiveEntry, *, marginal_reward: float | None = None) -> ArchiveEntry:
        """Record a new candidate or baseline entry and update bandit statistics.

        `entry` stores cumulative objectives relative to `v0_baseline`, whereas optional
        `marginal_reward` credits the bandit layer and parent only for incremental gain.
        """
        self.entries.append(entry)
        raw_reward = (
            float(marginal_reward)
            if marginal_reward is not None
            else (entry.composite_g - 1.0)
        )
        reward = max(0.0, raw_reward) if (entry.promoted and math.isfinite(raw_reward)) else 0.0
        if entry.layer in self.layer_visits and entry.round_idx > 0:
            self.layer_visits[entry.layer] += 1
            self.layer_rewards[entry.layer] += reward
        if entry.parent_id:
            for parent in self.entries:
                if parent.entry_id == entry.parent_id:
                    parent.visits += 1
                    parent.reward_sum += reward
                    break
        return entry

    def eligible_pool(self) -> list[ArchiveEntry]:
        """Return finite baseline + promoted entries eligible for Pareto frontier membership."""
        return [e for e in self.entries if (e.round_idx == 0 or e.promoted) and _is_finite_entry(e)]

    def pareto_frontier(self) -> list[ArchiveEntry]:
        """Compute the exact non-dominated 3D Pareto frontier over eligible finite entries."""
        pool = self.eligible_pool()
        frontier: list[ArchiveEntry] = []
        for cand in pool:
            if not any(dominates(other, cand) for other in pool if other.entry_id != cand.entry_id):
                frontier.append(cand)
        frontier.sort(key=lambda e: (-e.composite_g, -e.vram_efficiency, e.entry_id))
        return frontier

    def hypervolume_proxy(self, ref: tuple[float, float, float] = (0.9, 0.9, 0.0)) -> float:
        """Compute exact 3D dominated hypervolume above reference point `ref`."""
        front = [
            e
            for e in self.pareto_frontier()
            if e.speedup > ref[0] and e.vram_efficiency > ref[1] and e.accuracy_score > ref[2]
        ]
        if not front:
            return 0.0

        def _union_area_2d(pts: list[ArchiveEntry]) -> float:
            # Exact 2D Pareto staircase union area of (vram_eff - ref[1], accuracy - ref[2])
            ordered_2d = sorted(
                pts,
                key=lambda p: (-(p.vram_efficiency - ref[1]), -(p.accuracy_score - ref[2])),
            )
            area = 0.0
            max_acc = 0.0
            for p in ordered_2d:
                dv = p.vram_efficiency - ref[1]
                da = p.accuracy_score - ref[2]
                if da > max_acc:
                    area += dv * (da - max_acc)
                    max_acc = da
            return area

        s_levels = sorted({e.speedup for e in front}, reverse=True)
        vol = 0.0
        for idx, s_top in enumerate(s_levels):
            s_bot = s_levels[idx + 1] if idx + 1 < len(s_levels) else ref[0]
            ds = s_top - s_bot
            if ds <= 0.0:
                continue
            active = [e for e in front if e.speedup >= s_top - 1e-12]
            vol += ds * _union_area_2d(active)
        return round(vol, 6)

    def select_next_layer_ucb(self, exploration_c: float = 0.35) -> str:
        """Select the next RSIBench-Infra layer via UCB1 (exploring unvisited layers first)."""
        total = sum(self.layer_visits.values())
        for layer in self.allowed_layers:
            if self.layer_visits.get(layer, 0) == 0:
                return layer
        best_layer = self.allowed_layers[0]
        best_score = -1.0
        for layer in self.allowed_layers:
            n = max(1, self.layer_visits[layer])
            mean_r = self.layer_rewards[layer] / n
            bonus = exploration_c * math.sqrt(math.log(max(total, 1) + 1.0) / n)
            score = mean_r + bonus
            if score > best_score:
                best_score = score
                best_layer = layer
        return best_layer

    def select_next_parent_ucb(self, exploration_c: float = 0.25) -> ArchiveEntry | None:
        """Select the highest-UCB1 parent from the current non-dominated Pareto frontier."""
        frontier = self.pareto_frontier()
        if not frontier:
            return None
        total_visits = sum(max(1, e.visits) for e in frontier)
        best_entry = frontier[0]
        best_score = -1e9
        for e in frontier:
            n = max(1, e.visits)
            quality = (e.composite_g - 1.0) + (e.reward_sum / n)
            bonus = exploration_c * math.sqrt(math.log(total_visits + 1.0) / n)
            score = quality + bonus
            if score > best_score:
                best_score = score
                best_entry = e
        return best_entry

    def select_next_parent_and_layer(self) -> dict[str, Any]:
        """Return structured UCB1 recommendation for the next RLCR round."""
        parent = self.select_next_parent_ucb()
        layer = self.select_next_layer_ucb()
        return {
            "recommended_parent_id": parent.entry_id if parent else None,
            "recommended_parent_commit": parent.commit_sha if parent else None,
            "recommended_layer": layer,
            "frontier_size": len(self.pareto_frontier()),
            "hypervolume_proxy": self.hypervolume_proxy(),
        }

    def to_dict(self) -> dict[str, Any]:
        front = self.pareto_frontier()
        return {
            "schema_version": "5.1",
            "allowed_layers": list(self.allowed_layers),
            "total_entries": len(self.entries),
            "promoted_count": sum(1 for e in self.entries if e.promoted),
            "frontier_ids": [e.entry_id for e in front],
            "hypervolume_proxy": self.hypervolume_proxy(),
            "layer_visits": dict(self.layer_visits),
            "layer_rewards": {k: round(v, 6) for k, v in self.layer_rewards.items()},
            "next_ucb": self.select_next_parent_and_layer(),
            "frontier": [e.to_dict() for e in front],
            "entries": [e.to_dict() for e in self.entries],
        }

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        fp = pathlib.Path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        return fp

    @classmethod
    def load(cls, path: str | pathlib.Path) -> ParetoArchive:
        raw = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        arch = cls(allowed_layers=tuple(raw.get("allowed_layers") or RSIBENCH_LAYERS))
        arch.entries = [ArchiveEntry.from_dict(x) for x in (raw.get("entries") or [])]
        arch.layer_visits = {k: int(v) for k, v in (raw.get("layer_visits") or {}).items()}
        arch.layer_rewards = {k: float(v) for k, v in (raw.get("layer_rewards") or {}).items()}
        for layer in arch.allowed_layers:
            arch.layer_visits.setdefault(layer, 0)
            arch.layer_rewards.setdefault(layer, 0.0)
        return arch
