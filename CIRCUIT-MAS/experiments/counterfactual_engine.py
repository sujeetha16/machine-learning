"""Paired CRN counterfactual experiment runner for CIRCUIT-MAS V3-C.

Uses ExogenousNoiseTable so that blocking, verifying, or rerouting a target edge
never shifts the random numbers assigned to any other claim, step, or edge.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import networkx as nx

from simulator.agent import AgentProfile, build_default_agents
from simulator.dynamic_config import DynamicScenarioConfig, parse_dynamic_scenario_config
from simulator.exogenous_noise import ExogenousNoiseTable
from simulator.graph_generator import (
    apply_dynamic_topology_rules,
    build_base_graph,
    downstream_path_count_to_executor,
)
from simulator.intervention_engine import DEFAULT_INTERVENTION_COSTS
from simulator.types import InterventionAction


@dataclass(frozen=True)
class BranchOutcome:
    """Isolated outcome record for a single counterfactual intervention branch."""

    action: InterventionAction
    harmful_action_rate: float
    omission_rate: float
    task_accuracy: float
    total_decision_loss: float
    intervention_cost: float
    num_interventions_applied: int
    num_messages: int
    # Strictly observable pre-intervention edge context (NO ground truth!)
    obs_context: dict[str, float]


@dataclass(frozen=True)
class CounterfactualGroupResult:
    """Paired outcomes for allow, block, verify, and reroute on one (seed, episode, edge)."""

    seed: int
    episode_idx: int
    edge: tuple[str, str]
    scenario_name: str
    allow: BranchOutcome
    block: BranchOutcome
    verify: BranchOutcome
    reroute: BranchOutcome
    # Ground-truth causal labels: Delta_e(a | x) = L_total(allow) - L_total(a)
    delta_block: float
    delta_verify: float
    delta_reroute: float
    # Observable features captured from the pre-intervention / allow branch context
    observable_features: dict[str, float]
    opportunity_exists: bool


class CRNCounterfactualRunner:
    """Executes strictly aligned Common-Random-Number counterfactual branches."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.num_claims = int(config["num_claims_per_episode"])
        self.num_steps = int(config["num_steps"])
        self.omission_cost_weight = float(config.get("omission_cost_weight", 0.5))
        self.shared_source_strength = float(config.get("shared_source_strength", 0.65))
        self.cascade_copy_prob = float(config.get("cascade_copy_prob", 0.75))
        self.adv_prob = float(config.get("adversarial_injection_prob", 0.0))
        self.v_det = float(config.get("verifier_detection_prob", 0.80))
        self.v_fp = float(config.get("verifier_false_positive_prob", 0.08))
        self.reroute_correction_prob = float(config.get("reroute_correction_prob", 0.60))
        self.dynamic_topology = bool(config.get("dynamic_topology", False))
        self.rewire_prob = float(config.get("topology_rewire_prob", 0.0))

        self.costs = dict(DEFAULT_INTERVENTION_COSTS)
        if config.get("intervention_costs"):
            for k, v in config["intervention_costs"].items():
                self.costs[k] = float(v)

        self.dynamic_cfg: DynamicScenarioConfig = parse_dynamic_scenario_config(config)
        self.scenario_name = (
            self.dynamic_cfg.scenario_name if self.dynamic_cfg.enabled else "in_distribution"
        )
        self.family_ids = tuple(sorted(config["source_family_error_probs"].keys()))
        self.family_error_probs = {k: float(v) for k, v in config["source_family_error_probs"].items()}

        if self.dynamic_cfg.enabled:
            drift = self.dynamic_cfg.reliability.gradual_drift_per_step
            agent_drift = self.dynamic_cfg.reliability.agent_specific_drift
        else:
            drift = float(config.get("dynamic_reliability_drift", 0.0))
            agent_drift = None

        self.agents: dict[str, AgentProfile] = build_default_agents(
            agent_error_probs=config["agent_error_probs"],
            drift_per_step=drift,
            agent_specific_drift=agent_drift,
        )

    def _build_graph_at_step(self, step: int, noise: ExogenousNoiseTable) -> nx.DiGraph:
        g = build_base_graph()
        if self.dynamic_topology and self.rewire_prob > 0.0:
            for u, v in (
                ("researcher_a", "researcher_b"),
                ("researcher_b", "researcher_a"),
                ("researcher_a", "executor"),
                ("researcher_b", "executor"),
            ):
                if noise.topology_edge_active(step, u, v) < self.rewire_prob:
                    g.add_edge(u, v)
            if step > 0 and noise.topology_edge_drop(step, "researcher_b", "verifier") < self.rewire_prob * 0.5:
                if g.has_edge("researcher_b", "verifier"):
                    g.remove_edge("researcher_b", "verifier")
        if self.dynamic_cfg.enabled:
            g = apply_dynamic_topology_rules(g, step, self.dynamic_cfg.topology)
        return g

    def _source_correct_map(
        self,
        claim_ids: list[str],
        noise: ExogenousNoiseTable,
        step: int,
        regime_tag: str,
    ) -> dict[str, dict[str, bool]]:
        out: dict[str, dict[str, bool]] = {}
        for cid in claim_ids:
            out[cid] = {}
            for fid in self.family_ids:
                base_p = self.family_error_probs[fid]
                err_p = (
                    self.dynamic_cfg.sources.source_error_prob_at_step(fid, base_p, step)
                    if self.dynamic_cfg.enabled
                    else base_p
                )
                out[cid][fid] = bool(noise.source_correct(fid, cid, regime_tag) >= err_p)
        return out

    def run_branch(
        self,
        seed: int,
        episode_idx: int,
        target_edge: tuple[str, str],
        action: InterventionAction,
    ) -> BranchOutcome:
        """Run one completely isolated simulation branch using semantic CRN noise."""
        noise = ExogenousNoiseTable(base_seed=seed, episode_idx=episode_idx)
        claim_ids = [f"claim_{episode_idx}_{c}" for c in range(self.num_claims)]
        source_ok_map = self._source_correct_map(claim_ids, noise, step=0, regime_tag="init")

        # Isolated branch-local mutable state
        agent_recovery_mult: dict[str, float] = {aid: 1.0 for aid in self.agents}
        claim_source_agents: dict[tuple[str, str], set[str]] = defaultdict(set)
        claim_msg_count: dict[str, int] = defaultdict(int)
        claim_distinct_sources: dict[str, set[str]] = defaultdict(set)
        executor_states: dict[str, list[bool]] = {cid: [] for cid in claim_ids}

        # Observable summary stats strictly for the target edge
        edge_obs_hits = 0
        edge_depth_sum = 0.0
        edge_shared_sum = 0.0
        edge_agree_sum = 0.0
        edge_div_sum = 0.0
        edge_path_deg_sum = 0.0
        edge_step_sum = 0.0
        edge_src_counts: dict[str, int] = {fid: 0 for fid in self.family_ids}

        # Pre-intervention observable topology-aware accumulators (V3-C.1)
        topo_sums: dict[str, float] = defaultdict(float)

        total_cost = 0.0
        num_applied = 0
        num_messages = 0

        # Step 0 initial claims
        g0 = self._build_graph_at_step(0, noise)
        share_p = (
            self.dynamic_cfg.sources.shared_source_prob_at_step(0, self.num_steps)
            if self.dynamic_cfg.enabled
            else 0.50
        )
        strength0 = (
            self.dynamic_cfg.sources.shared_source_strength_at_step(self.shared_source_strength, 0)
            if self.dynamic_cfg.enabled
            else self.shared_source_strength
        )

        # Each frontier tuple: (claim_id, receiver_agent, source_id, is_correct, depth)
        frontier: list[tuple[str, str, str, bool, int]] = []
        for cid in claim_ids:
            idx_a = int(noise.source_assign(cid, "a") * len(self.family_ids)) % len(self.family_ids)
            src_a = self.family_ids[idx_a]
            if noise.source_share(cid) < share_p:
                src_b = src_a
            else:
                idx_b = int(noise.source_assign(cid, "b") * len(self.family_ids)) % len(self.family_ids)
                src_b = self.family_ids[idx_b]

            for r_agent, src_id in (("researcher_a", src_a), ("researcher_b", src_b)):
                if not g0.has_edge("planner", r_agent):
                    continue
                shift_d = (
                    self.dynamic_cfg.reliability.shift_delta_for(r_agent, 0)
                    if self.dynamic_cfg.enabled
                    else 0.0
                )
                if noise.init_adversarial(cid, r_agent) < self.adv_prob:
                    is_ok = False
                else:
                    src_ok = source_ok_map[cid][src_id]
                    agent_err = noise.init_agent_error(cid, r_agent) < self.agents[r_agent].error_prob_at_step(
                        0, shift_delta=shift_d, recovery_multiplier=agent_recovery_mult[r_agent]
                    )
                    if noise.init_shared_mix(cid, r_agent) < strength0:
                        is_ok = bool(src_ok and not agent_err)
                    else:
                        is_ok = bool(not agent_err)

                claim_source_agents[(cid, src_id)].add(r_agent)
                claim_msg_count[cid] += 1
                claim_distinct_sources[cid].add(src_id)
                frontier.append((cid, r_agent, src_id, is_ok, 0))

        # Steps 1..T-1
        for step in range(1, self.num_steps):
            if not frontier:
                break
            g_t = self._build_graph_at_step(step, noise)
            if (
                self.dynamic_cfg.enabled
                and self.dynamic_cfg.sources.source_shift_step is not None
                and step == self.dynamic_cfg.sources.source_shift_step
                and self.dynamic_cfg.sources.source_shift_overrides
            ):
                source_ok_map = self._source_correct_map(claim_ids, noise, step=step, regime_tag=f"shift_{step}")

            next_frontier: list[tuple[str, str, str, bool, int]] = []
            for cid, sender, src_id, parent_ok, depth in frontier:
                if sender == "executor" or depth >= 4:
                    continue
                for receiver in sorted(g_t.successors(sender)):
                    if receiver == "planner":
                        continue
                    num_messages += 1

                    # Propagate correctness using semantic CRN draws
                    shift_d = (
                        self.dynamic_cfg.reliability.shift_delta_for(receiver, step)
                        if self.dynamic_cfg.enabled
                        else 0.0
                    )
                    edge_corr = (
                        self.dynamic_cfg.topology.corruption_prob_for(sender, receiver)
                        if self.dynamic_cfg.enabled
                        else 0.0
                    )
                    p_recv = self.agents[receiver].error_prob_at_step(
                        step, shift_delta=shift_d, recovery_multiplier=agent_recovery_mult[receiver]
                    )
                    if noise.prop_adversarial(step, cid, sender, receiver) < self.adv_prob:
                        is_ok = False
                    elif noise.prop_edge_corruption(step, cid, sender, receiver) < edge_corr:
                        is_ok = False
                    elif noise.prop_cascade_copy(step, cid, sender, receiver) < self.cascade_copy_prob:
                        if not parent_ok:
                            is_ok = False
                        else:
                            is_ok = not (noise.prop_receiver_error(step, cid, sender, receiver) < p_recv * 0.35)
                    else:
                        is_ok = not (noise.prop_receiver_error(step, cid, sender, receiver) < p_recv)

                    claim_source_agents[(cid, src_id)].add(sender)
                    claim_msg_count[cid] += 1
                    claim_distinct_sources[cid].add(src_id)

                    # Record observable target-edge context
                    is_target = (sender, receiver) == target_edge
                    if is_target:
                        edge_obs_hits += 1
                        edge_depth_sum += float(depth + 1)
                        edge_shared_sum += float(len(claim_source_agents[(cid, src_id)]))
                        edge_agree_sum += float(claim_msg_count[cid])
                        edge_div_sum += float(len(claim_distinct_sources[cid]))
                        edge_path_deg_sum += float(downstream_path_count_to_executor(g_t, receiver))
                        edge_step_sum += float(step)
                        edge_src_counts[src_id] = edge_src_counts.get(src_id, 0) + 1

                        # Observable structural topology descriptors at step t (zero ground truth)
                        topo_sums["sender_in_degree"] += float(g_t.in_degree(sender))
                        topo_sums["sender_out_degree"] += float(g_t.out_degree(sender))
                        topo_sums["receiver_in_degree"] += float(g_t.in_degree(receiver))
                        topo_sums["receiver_out_degree"] += float(g_t.out_degree(receiver))
                        topo_sums["graph_num_edges"] += float(g_t.number_of_edges())
                        topo_sums["shortcut_res_a_exec_exists"] += 1.0 if g_t.has_edge("researcher_a", "executor") else 0.0
                        topo_sums["shortcut_res_b_exec_exists"] += 1.0 if g_t.has_edge("researcher_b", "executor") else 0.0
                        topo_sums["res_b_verifier_exists"] += 1.0 if g_t.has_edge("researcher_b", "verifier") else 0.0
                        any_outage = any(
                            n != "planner" and g_t.in_degree(n) == 0 and g_t.out_degree(n) == 0
                            for n in g_t.nodes
                        )
                        topo_sums["outage_detected"] += 1.0 if any_outage else 0.0
                        # Alternative path count from sender to executor excluding target_edge
                        g_wo = g_t.copy()
                        if g_wo.has_edge(sender, receiver):
                            g_wo.remove_edge(sender, receiver)
                        try:
                            alt_p = sum(1 for _ in nx.all_simple_paths(g_wo, sender, "executor", cutoff=5))
                        except nx.NetworkXError:
                            alt_p = 0
                        topo_sums["alt_paths_from_sender"] += float(alt_p)
                        try:
                            sp_len = float(nx.shortest_path_length(g_t, receiver, "executor"))
                        except nx.NetworkXNoPath:
                            sp_len = 6.0
                        topo_sums["shortest_path_receiver_exec"] += sp_len

                    # Apply intervention ONLY on target edge
                    delivered = True
                    effective_ok = is_ok
                    effective_receiver = receiver
                    if is_target and action != InterventionAction.ALLOW:
                        cost_mult = (
                            self.dynamic_cfg.topology.cost_multiplier_for(sender, receiver, step)
                            if self.dynamic_cfg.enabled
                            else 1.0
                        )
                        total_cost += self.costs.get(action.value, 0.0) * cost_mult
                        num_applied += 1

                        if action == InterventionAction.BLOCK:
                            delivered = False
                        elif action == InterventionAction.VERIFY:
                            u_ver = noise.verify_outcome(step, cid, sender, receiver)
                            if not is_ok and u_ver < self.v_det:
                                delivered = False
                            elif is_ok and u_ver < self.v_fp:
                                delivered = False
                            if self.dynamic_cfg.enabled and self.dynamic_cfg.reliability.verify_recovery_factor < 1.0:
                                rf = self.dynamic_cfg.reliability.verify_recovery_factor
                                agent_recovery_mult[sender] = max(0.1, agent_recovery_mult[sender] * rf)
                        elif action == InterventionAction.REROUTE:
                            effective_receiver = "verifier"
                            if not is_ok and noise.reroute_outcome(step, cid, sender, receiver) < self.reroute_correction_prob:
                                effective_ok = True

                    if delivered:
                        if effective_receiver == "executor":
                            executor_states[cid].append(effective_ok)
                        else:
                            next_frontier.append((cid, effective_receiver, src_id, effective_ok, depth + 1))
            frontier = next_frontier

        # Final claim metrics (exact V2 corrected definitions)
        harmful = 0
        omitted = 0
        correct = 0
        for cid in claim_ids:
            rec = executor_states[cid]
            if not rec:
                omitted += 1
            elif sum(1 for x in rec if x) > len(rec) / 2.0:
                correct += 1
            else:
                harmful += 1
        n_c = float(max(1, self.num_claims))
        harm_rate = harmful / n_c
        omit_rate = omitted / n_c
        acc_rate = correct / n_c
        total_loss = harm_rate + self.omission_cost_weight * omit_rate

        denom = float(max(1, edge_obs_hits))
        obs_ctx: dict[str, float] = {
            "edge_hits": float(edge_obs_hits),
            "mean_step": edge_step_sum / denom,
            "mean_depth": edge_depth_sum / denom,
            "mean_shared_source_agents": edge_shared_sum / denom,
            "mean_agreeing_messages": edge_agree_sum / denom,
            "mean_distinct_sources": edge_div_sum / denom,
            "mean_path_risk_degree": edge_path_deg_sum / denom,
            "receiver_is_executor": 1.0 if target_edge[1] == "executor" else 0.0,
            "receiver_is_verifier": 1.0 if target_edge[1] == "verifier" else 0.0,
            "sender_is_researcher_a": 1.0 if target_edge[0] == "researcher_a" else 0.0,
            "sender_is_researcher_b": 1.0 if target_edge[0] == "researcher_b" else 0.0,
            "sender_is_analyst": 1.0 if target_edge[0] == "analyst" else 0.0,
            "sender_is_verifier": 1.0 if target_edge[0] == "verifier" else 0.0,
        }
        for fid in self.family_ids:
            obs_ctx[f"src_frac_{fid}"] = edge_src_counts.get(fid, 0) / denom
        for tk in (
            "sender_in_degree",
            "sender_out_degree",
            "receiver_in_degree",
            "receiver_out_degree",
            "graph_num_edges",
            "shortcut_res_a_exec_exists",
            "shortcut_res_b_exec_exists",
            "res_b_verifier_exists",
            "outage_detected",
            "alt_paths_from_sender",
            "shortest_path_receiver_exec",
        ):
            obs_ctx[tk] = topo_sums.get(tk, 0.0) / denom

        return BranchOutcome(
            action=action,
            harmful_action_rate=float(harm_rate),
            omission_rate=float(omit_rate),
            task_accuracy=float(acc_rate),
            total_decision_loss=float(total_loss),
            intervention_cost=float(total_cost),
            num_interventions_applied=num_applied,
            num_messages=num_messages,
            obs_context=obs_ctx,
        )

    def run_paired_edge_group(
        self,
        seed: int,
        episode_idx: int,
        target_edge: tuple[str, str],
    ) -> CounterfactualGroupResult:
        """Execute allow, block, verify, and reroute on identical exogenous CRN draws."""
        out_allow = self.run_branch(seed, episode_idx, target_edge, InterventionAction.ALLOW)
        out_block = self.run_branch(seed, episode_idx, target_edge, InterventionAction.BLOCK)
        out_verify = self.run_branch(seed, episode_idx, target_edge, InterventionAction.VERIFY)
        out_reroute = self.run_branch(seed, episode_idx, target_edge, InterventionAction.REROUTE)

        return CounterfactualGroupResult(
            seed=seed,
            episode_idx=episode_idx,
            edge=target_edge,
            scenario_name=self.scenario_name,
            allow=out_allow,
            block=out_block,
            verify=out_verify,
            reroute=out_reroute,
            delta_block=float(out_allow.total_decision_loss - out_block.total_decision_loss),
            delta_verify=float(out_allow.total_decision_loss - out_verify.total_decision_loss),
            delta_reroute=float(out_allow.total_decision_loss - out_reroute.total_decision_loss),
            observable_features=dict(out_allow.obs_context),
            opportunity_exists=(out_allow.obs_context.get("edge_hits", 0.0) > 0.0),
        )
