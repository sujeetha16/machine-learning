"""Backward-compatible dynamic scenario configuration for CIRCUIT-MAS V3-B."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def clip_prob(value: float, lo: float = 0.01, hi: float = 0.95) -> float:
    """Clamp a probability strictly inside valid simulation bounds."""
    return float(min(hi, max(lo, value)))


@dataclass(frozen=True)
class DynamicReliabilitySchedule:
    """Agent reliability dynamics: drift, sudden shifts, and verification recovery."""

    gradual_drift_per_step: float = 0.0
    agent_specific_drift: dict[str, float] = field(default_factory=dict)
    shift_step: int | None = None
    shift_delta: float = 0.0
    shift_target_agents: tuple[str, ...] = ()
    verify_recovery_factor: float = 1.0  # < 1.0 reduces agent error prob after verified event

    def shift_delta_for(self, agent_id: str, step: int) -> float:
        if self.shift_step is None or step < self.shift_step:
            return 0.0
        if self.shift_target_agents and agent_id not in self.shift_target_agents:
            return 0.0
        return float(self.shift_delta)

    def drift_for(self, agent_id: str) -> float:
        return float(self.agent_specific_drift.get(agent_id, self.gradual_drift_per_step))


@dataclass(frozen=True)
class DynamicSourceConfig:
    """Evidence-source reliability shifts and time-varying shared-source dependence."""

    shared_source_prob_start: float = 0.50
    shared_source_prob_end: float = 0.50
    source_shift_step: int | None = None
    source_shift_overrides: dict[str, float] = field(default_factory=dict)
    shared_source_strength_shift_step: int | None = None
    shared_source_strength_after: float | None = None

    def shared_source_prob_at_step(self, step: int, num_steps: int) -> float:
        """Linearly interpolate probability that agents share the same evidence source."""
        denom = max(1, num_steps - 1)
        frac = min(1.0, max(0.0, float(step) / float(denom)))
        val = self.shared_source_prob_start + frac * (
            self.shared_source_prob_end - self.shared_source_prob_start
        )
        return clip_prob(val, lo=0.0, hi=1.0)

    def source_error_prob_at_step(
        self,
        family_id: str,
        base_error_prob: float,
        step: int,
    ) -> float:
        if self.source_shift_step is not None and step >= self.source_shift_step:
            if family_id in self.source_shift_overrides:
                return clip_prob(float(self.source_shift_overrides[family_id]))
        return clip_prob(float(base_error_prob))

    def shared_source_strength_at_step(self, base_strength: float, step: int) -> float:
        if (
            self.shared_source_strength_shift_step is not None
            and step >= self.shared_source_strength_shift_step
            and self.shared_source_strength_after is not None
        ):
            return clip_prob(float(self.shared_source_strength_after), lo=0.0, hi=1.0)
        return clip_prob(float(base_strength), lo=0.0, hi=1.0)


@dataclass(frozen=True)
class DynamicTopologyConfig:
    """Dynamic graph transitions: outages, edge add/remove, corruption, and cost multipliers."""

    outage_agent: str | None = None
    outage_steps: tuple[int, ...] = ()
    extra_edges_at_step: dict[int, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    remove_edges_at_step: dict[int, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    edge_corruption_probs: dict[tuple[str, str], float] = field(default_factory=dict)
    edge_cost_multipliers: dict[tuple[str, str], float] = field(default_factory=dict)
    step_cost_multiplier_per_step: float = 0.0

    def is_agent_unavailable(self, agent_id: str, step: int) -> bool:
        return self.outage_agent == agent_id and step in self.outage_steps

    def corruption_prob_for(self, sender: str, receiver: str) -> float:
        return clip_prob(float(self.edge_corruption_probs.get((sender, receiver), 0.0)), lo=0.0, hi=0.95)

    def cost_multiplier_for(self, sender: str, receiver: str, step: int) -> float:
        edge_mult = float(self.edge_cost_multipliers.get((sender, receiver), 1.0))
        step_mult = 1.0 + self.step_cost_multiplier_per_step * float(max(0, step))
        return max(0.1, edge_mult * step_mult)


@dataclass(frozen=True)
class DynamicScenarioConfig:
    """Master configuration for V3-B dynamic environments (disabled by default for V2 compat)."""

    enabled: bool = False
    scenario_name: str = "in_distribution"
    reliability: DynamicReliabilitySchedule = field(default_factory=DynamicReliabilitySchedule)
    sources: DynamicSourceConfig = field(default_factory=DynamicSourceConfig)
    topology: DynamicTopologyConfig = field(default_factory=DynamicTopologyConfig)


def _parse_edge_map(raw: dict[str, Any] | None) -> dict[tuple[str, str], float]:
    if not raw:
        return {}
    out: dict[tuple[str, str], float] = {}
    for k, v in raw.items():
        if "->" in str(k):
            u, r = str(k).split("->", 1)
            out[(u.strip(), r.strip())] = float(v)
    return out


def _parse_step_edges(raw: dict[Any, Any] | None) -> dict[int, tuple[tuple[str, str], ...]]:
    if not raw:
        return {}
    out: dict[int, tuple[tuple[str, str], ...]] = {}
    for step_key, edges in raw.items():
        pairs = tuple((str(e[0]), str(e[1])) for e in edges)
        out[int(step_key)] = pairs
    return out


def parse_dynamic_scenario_config(cfg: dict[str, Any]) -> DynamicScenarioConfig:
    """Parse optional `dynamic_scenario` YAML block; defaults to disabled (exact V2 mode)."""
    raw = cfg.get("dynamic_scenario")
    if not raw or not bool(raw.get("enabled", False)):
        return DynamicScenarioConfig(enabled=False)

    rel_raw = raw.get("reliability", {}) or {}
    reliability = DynamicReliabilitySchedule(
        gradual_drift_per_step=float(rel_raw.get("gradual_drift_per_step", 0.0)),
        agent_specific_drift={
            str(k): float(v) for k, v in (rel_raw.get("agent_specific_drift", {}) or {}).items()
        },
        shift_step=int(rel_raw["shift_step"]) if rel_raw.get("shift_step") is not None else None,
        shift_delta=float(rel_raw.get("shift_delta", 0.0)),
        shift_target_agents=tuple(str(a) for a in (rel_raw.get("shift_target_agents", []) or [])),
        verify_recovery_factor=clip_prob(
            float(rel_raw.get("verify_recovery_factor", 1.0)), lo=0.1, hi=1.0
        ),
    )

    src_raw = raw.get("sources", {}) or {}
    sources = DynamicSourceConfig(
        shared_source_prob_start=clip_prob(float(src_raw.get("shared_source_prob_start", 0.50)), 0.0, 1.0),
        shared_source_prob_end=clip_prob(float(src_raw.get("shared_source_prob_end", 0.50)), 0.0, 1.0),
        source_shift_step=(
            int(src_raw["source_shift_step"]) if src_raw.get("source_shift_step") is not None else None
        ),
        source_shift_overrides={
            str(k): float(v) for k, v in (src_raw.get("source_shift_overrides", {}) or {}).items()
        },
        shared_source_strength_shift_step=(
            int(src_raw["shared_source_strength_shift_step"])
            if src_raw.get("shared_source_strength_shift_step") is not None
            else None
        ),
        shared_source_strength_after=(
            float(src_raw["shared_source_strength_after"])
            if src_raw.get("shared_source_strength_after") is not None
            else None
        ),
    )

    topo_raw = raw.get("topology", {}) or {}
    topology = DynamicTopologyConfig(
        outage_agent=str(topo_raw["outage_agent"]) if topo_raw.get("outage_agent") else None,
        outage_steps=tuple(int(s) for s in (topo_raw.get("outage_steps", []) or [])),
        extra_edges_at_step=_parse_step_edges(topo_raw.get("extra_edges_at_step")),
        remove_edges_at_step=_parse_step_edges(topo_raw.get("remove_edges_at_step")),
        edge_corruption_probs=_parse_edge_map(topo_raw.get("edge_corruption_probs")),
        edge_cost_multipliers=_parse_edge_map(topo_raw.get("edge_cost_multipliers")),
        step_cost_multiplier_per_step=float(topo_raw.get("step_cost_multiplier_per_step", 0.0)),
    )

    return DynamicScenarioConfig(
        enabled=True,
        scenario_name=str(raw.get("scenario_name", "custom_dynamic")),
        reliability=reliability,
        sources=sources,
        topology=topology,
    )
