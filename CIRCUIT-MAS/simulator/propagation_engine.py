"""Step-by-step multi-agent propagation engine with lineage DAG and anti-leakage boundary."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Protocol

from simulator.agent import AgentProfile, build_default_agents
from simulator.dynamic_config import DynamicScenarioConfig, parse_dynamic_scenario_config
from simulator.error_model import ErrorModel
from simulator.graph_generator import (
    apply_dynamic_topology_rules,
    downstream_path_count_to_executor,
    sample_temporal_graph,
)
from simulator.intervention_engine import InterventionEngine
from simulator.source_generator import SourceFamilyGenerator
from simulator.types import (
    AgentObservation,
    EpisodeResult,
    GroundTruthRecord,
    InterventionAction,
    InterventionDecision,
    Message,
    StepLog,
    VerificationStatus,
)
from utils.seeding import make_episode_rng_streams


class ControllerProtocol(Protocol):
    """Minimal controller contract receiving ONLY observable message state."""

    def reset_episode(self, episode_idx: int) -> None: ...

    def select_action(
        self,
        observation: AgentObservation,
        available_budget: float,
        rng: Any,
    ) -> InterventionDecision: ...


class PropagationEngine:
    """Runs reproducible multi-agent claim-propagation episodes over G_t = (V, E_t)."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.num_claims = int(config["num_claims_per_episode"])
        self.num_steps = int(config["num_steps"])
        self.dynamic_topology = bool(config.get("dynamic_topology", False))
        self.topology_rewire_prob = float(config.get("topology_rewire_prob", 0.0))
        self.max_budget = float(config.get("max_budget_per_episode", 1e9))

        self.dynamic_cfg: DynamicScenarioConfig = parse_dynamic_scenario_config(config)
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
        self.source_gen = SourceFamilyGenerator(config["source_family_error_probs"])
        self.error_model = ErrorModel(
            shared_source_strength=float(config.get("shared_source_strength", 0.65)),
            cascade_copy_prob=float(config.get("cascade_copy_prob", 0.75)),
            adversarial_injection_prob=float(config.get("adversarial_injection_prob", 0.0)),
        )
        self.intervention_engine = InterventionEngine(
            intervention_costs=config.get("intervention_costs"),
            verifier_detection_prob=float(config.get("verifier_detection_prob", 0.80)),
            verifier_false_positive_prob=float(config.get("verifier_false_positive_prob", 0.08)),
        )

        # Optional deterministic injection (used in Experiment 001)
        self.inject_incorrect = bool(config.get("inject_incorrect_claim", False))
        self.injection_agent = str(config.get("injection_agent", "researcher_a"))
        self.injection_claim_index = int(config.get("injection_claim_index", 0))

    def run_episode(
        self,
        controller: ControllerProtocol,
        seed: int,
        episode_idx: int,
        inject_incorrect_override: bool | None = None,
    ) -> EpisodeResult:
        """Simulate a single episode with paired RNG streams and zero label leakage."""
        streams = make_episode_rng_streams(seed, episode_idx)
        controller.reset_episode(episode_idx)

        claim_ids = [f"claim_{episode_idx}_{c}" for c in range(self.num_claims)]
        source_state = self.source_gen.sample_episode_sources(claim_ids, streams.sources)

        inject_flag = (
            self.inject_incorrect
            if inject_incorrect_override is None
            else bool(inject_incorrect_override)
        )

        # Lineage & observable statistics trackers (no ground-truth stored here)
        claim_source_agents: dict[tuple[str, str], set[str]] = defaultdict(set)
        claim_message_count: dict[str, int] = defaultdict(int)
        claim_distinct_sources: dict[str, set[str]] = defaultdict(set)

        # Hidden ground-truth trackers for evaluation only
        claim_had_error_origin: dict[str, bool] = {cid: False for cid in claim_ids}
        claim_propagated_error: dict[str, bool] = {cid: False for cid in claim_ids}
        claim_reached_executor: dict[str, bool] = {cid: False for cid in claim_ids}
        claim_incorrect_reached_executor: dict[str, bool] = {cid: False for cid in claim_ids}
        executor_received_states: dict[str, list[bool]] = {cid: [] for cid in claim_ids}
        claim_first_error_step: dict[str, int] = {}
        claim_recovery_steps: list[int] = []

        step_logs: list[StepLog] = []
        msg_counter = 0
        total_cost = 0.0
        num_interventions = 0
        num_incorrect_messages = 0
        num_false_interventions = 0
        num_true_interventions = 0
        num_blocks = 0
        num_false_blocks = 0
        num_verifications = 0
        num_false_verifications = 0
        num_false_verify_drops = 0
        claims_with_true_intervention: set[str] = set()
        omission_cost_weight = float(self.config.get("omission_cost_weight", 0.5))
        remaining_budget = self.max_budget

        # Simulator-only recovery multipliers (never exposed in AgentObservation)
        agent_recovery_mult: dict[str, float] = {aid: 1.0 for aid in self.agents}

        # Frontier of active messages scheduled for forwarding at the next step
        frontier: list[Message] = []

        # Step 0: Planner initiates claims and routes them to researchers
        g0 = sample_temporal_graph(0, streams.topology, self.dynamic_topology, self.topology_rewire_prob)
        if self.dynamic_cfg.enabled:
            g0 = apply_dynamic_topology_rules(g0, 0, self.dynamic_cfg.topology)
        step0_share_prob = (
            self.dynamic_cfg.sources.shared_source_prob_at_step(0, self.num_steps)
            if self.dynamic_cfg.enabled
            else 0.50
        )
        step0_strength = (
            self.dynamic_cfg.sources.shared_source_strength_at_step(
                self.error_model.shared_source_strength, 0
            )
            if self.dynamic_cfg.enabled
            else None
        )
        for c_idx, cid in enumerate(claim_ids):
            primary_source = self.source_gen.assign_source(streams.sources)
            # With step0_share_prob, researcher_b shares researcher_a's source (false consensus!)
            share_source = bool(streams.sources.random() < step0_share_prob)
            secondary_source = (
                primary_source
                if share_source
                else self.source_gen.assign_source(streams.sources)
            )

            for r_agent, src_id in (
                ("researcher_a", primary_source),
                ("researcher_b", secondary_source),
            ):
                if not g0.has_edge("planner", r_agent):
                    continue
                force_err = (
                    inject_flag
                    and c_idx == self.injection_claim_index
                    and r_agent == self.injection_agent
                )
                shift_d = (
                    self.dynamic_cfg.reliability.shift_delta_for(r_agent, 0)
                    if self.dynamic_cfg.enabled
                    else 0.0
                )
                is_ok, origin = self.error_model.sample_initial_claim(
                    agent=self.agents[r_agent],
                    claim_id=cid,
                    source_id=src_id,
                    source_state=source_state,
                    step=0,
                    rng=streams.errors,
                    force_incorrect=force_err,
                    shift_delta=shift_d,
                    recovery_multiplier=agent_recovery_mult[r_agent],
                    shared_source_strength_override=step0_strength,
                )
                if not is_ok:
                    claim_had_error_origin[cid] = True
                    claim_first_error_step.setdefault(cid, 0)

                msg_id = f"m_{episode_idx}_{msg_counter}"
                msg_counter += 1
                claim_source_agents[(cid, src_id)].add(r_agent)
                claim_message_count[cid] += 1
                claim_distinct_sources[cid].add(src_id)

                obs = AgentObservation(
                    message_id=msg_id,
                    claim_id=cid,
                    sender_id="planner",
                    receiver_id=r_agent,
                    source_id=src_id,
                    parent_message_id=None,
                    step=0,
                    verification_status=VerificationStatus.UNVERIFIED,
                    ancestry_depth=0,
                    shared_source_agent_count=len(claim_source_agents[(cid, src_id)]),
                    same_claim_agreeing_messages=claim_message_count[cid],
                    distinct_sources_for_claim=len(claim_distinct_sources[cid]),
                    path_risk_degree=downstream_path_count_to_executor(g0, r_agent),
                )
                gt = GroundTruthRecord(
                    message_id=msg_id,
                    claim_id=cid,
                    is_correct=is_ok,
                    error_origin=origin,
                )
                frontier.append(Message(observation=obs, ground_truth=gt))

        # Steps 1..T-1: Forward messages through active temporal graph edges
        for step in range(1, self.num_steps):
            if not frontier:
                break
            g_t = sample_temporal_graph(
                step,
                streams.topology,
                self.dynamic_topology,
                self.topology_rewire_prob,
            )
            if self.dynamic_cfg.enabled:
                g_t = apply_dynamic_topology_rules(g_t, step, self.dynamic_cfg.topology)
                if (
                    self.dynamic_cfg.sources.source_shift_step is not None
                    and step == self.dynamic_cfg.sources.source_shift_step
                    and self.dynamic_cfg.sources.source_shift_overrides
                ):
                    eff_probs = {
                        fid: self.dynamic_cfg.sources.source_error_prob_at_step(
                            fid, self.source_gen.family_error_probs[fid], step
                        )
                        for fid in self.source_gen.family_ids
                    }
                    source_state = self.source_gen.sample_episode_sources(
                        claim_ids,
                        streams.sources,
                        effective_error_probs=eff_probs,
                    )
            next_frontier: list[Message] = []

            for parent_msg in frontier:
                sender = parent_msg.observation.receiver_id
                if sender == "executor":
                    continue
                neighbors = sorted(g_t.successors(sender))
                if not neighbors:
                    continue

                for receiver in neighbors:
                    # Avoid trivial 2-hop ping-pong back to immediate planner
                    if receiver == "planner":
                        continue
                    # Limit hops to prevent runaway explosion in dynamic graphs
                    if parent_msg.observation.ancestry_depth >= 4:
                        continue

                    cid = parent_msg.observation.claim_id
                    src_id = parent_msg.observation.source_id
                    msg_id = f"m_{episode_idx}_{msg_counter}"
                    msg_counter += 1

                    # Propagate ground truth inside simulator ONLY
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
                    is_ok, origin = self.error_model.propagate_message(
                        sender_is_correct=parent_msg.ground_truth.is_correct,
                        receiver=self.agents[receiver],
                        step=step,
                        rng=streams.errors,
                        sender_error_origin=parent_msg.ground_truth.error_origin,
                        shift_delta=shift_d,
                        recovery_multiplier=agent_recovery_mult[receiver],
                        edge_corruption_prob=edge_corr,
                    )

                    claim_source_agents[(cid, src_id)].add(sender)
                    claim_message_count[cid] += 1
                    claim_distinct_sources[cid].add(src_id)

                    obs = AgentObservation(
                        message_id=msg_id,
                        claim_id=cid,
                        sender_id=sender,
                        receiver_id=receiver,
                        source_id=src_id,
                        parent_message_id=parent_msg.observation.message_id,
                        step=step,
                        verification_status=parent_msg.observation.verification_status,
                        ancestry_depth=parent_msg.observation.ancestry_depth + 1,
                        shared_source_agent_count=len(claim_source_agents[(cid, src_id)]),
                        same_claim_agreeing_messages=claim_message_count[cid],
                        distinct_sources_for_claim=len(claim_distinct_sources[cid]),
                        path_risk_degree=downstream_path_count_to_executor(g_t, receiver),
                    )

                    # Ask controller for action using strictly AgentObservation (no GroundTruth!)
                    decision = controller.select_action(
                        observation=obs,
                        available_budget=remaining_budget,
                        rng=streams.controller,
                    )

                    # If budget cannot cover a paid action, fall back to ALLOW
                    cost_mult = (
                        self.dynamic_cfg.topology.cost_multiplier_for(sender, receiver, step)
                        if self.dynamic_cfg.enabled
                        else 1.0
                    )
                    est_cost = self.intervention_engine.cost_of(decision.action) * cost_mult
                    if est_cost > remaining_budget and decision.action != InterventionAction.ALLOW:
                        decision = InterventionDecision(
                            action=InterventionAction.ALLOW,
                            reason="budget_exhausted",
                            predicted_risk_reduction=0.0,
                            estimated_cost=0.0,
                        )

                    outcome = self.intervention_engine.apply(
                        decision=decision,
                        is_correct_hidden=is_ok,
                        rng=streams.interventions,
                    )
                    effective_cost = outcome.cost * cost_mult if decision.action != InterventionAction.ALLOW else 0.0

                    total_cost += effective_cost
                    remaining_budget = max(0.0, remaining_budget - effective_cost)

                    # Pass strictly observable verification outcome back to controller if supported
                    # (zero ground truth: only VerificationStatus from the intervention itself)
                    record_fn = getattr(controller, "record_outcome", None)
                    if callable(record_fn) and decision.action == InterventionAction.VERIFY:
                        record_fn(obs, outcome.new_status)

                    # Verification recovery updates simulator-only agent reliability multiplier
                    if (
                        self.dynamic_cfg.enabled
                        and decision.action == InterventionAction.VERIFY
                        and self.dynamic_cfg.reliability.verify_recovery_factor < 1.0
                    ):
                        rf = self.dynamic_cfg.reliability.verify_recovery_factor
                        agent_recovery_mult[sender] = max(0.1, agent_recovery_mult[sender] * rf)

                    if not is_ok:
                        num_incorrect_messages += 1

                    intervened = decision.action != InterventionAction.ALLOW
                    if intervened:
                        num_interventions += 1
                        if is_ok:
                            num_false_interventions += 1
                        else:
                            num_true_interventions += 1
                            claims_with_true_intervention.add(cid)
                            if cid in claim_first_error_step:
                                claim_recovery_steps.append(step - claim_first_error_step[cid])

                    if decision.action in (InterventionAction.BLOCK, InterventionAction.QUARANTINE):
                        num_blocks += 1
                        if is_ok:
                            num_false_blocks += 1
                    elif decision.action == InterventionAction.VERIFY:
                        num_verifications += 1
                        if is_ok:
                            num_false_verifications += 1
                            if not outcome.delivered:
                                num_false_verify_drops += 1

                    effective_ok = True if outcome.corrected_to_valid else is_ok
                    # Corrected: an error only propagates across an edge if the message was DELIVERED.
                    if outcome.delivered and not effective_ok and not parent_msg.ground_truth.is_correct:
                        claim_propagated_error[cid] = True

                    reached_exec = False
                    effective_receiver = receiver
                    if outcome.delivered and decision.action == InterventionAction.REROUTE:
                        # Rerouting channels the claim through verifier with fresh check
                        reroute_target = outcome.reroute_via or "verifier"
                        if reroute_target in self.agents:
                            effective_receiver = reroute_target
                            # Independent check reduces error probability on rerouted claim
                            if not effective_ok and streams.interventions.random() < 0.60:
                                effective_ok = True

                    if outcome.delivered and effective_receiver == "executor":
                        reached_exec = True
                        claim_reached_executor[cid] = True
                        executor_received_states[cid].append(effective_ok)
                        if not effective_ok:
                            claim_incorrect_reached_executor[cid] = True

                    updated_obs = AgentObservation(
                        message_id=obs.message_id,
                        claim_id=obs.claim_id,
                        sender_id=obs.sender_id,
                        receiver_id=effective_receiver,
                        source_id=obs.source_id,
                        parent_message_id=obs.parent_message_id,
                        step=obs.step,
                        verification_status=outcome.new_status,
                        ancestry_depth=obs.ancestry_depth,
                        shared_source_agent_count=obs.shared_source_agent_count,
                        same_claim_agreeing_messages=obs.same_claim_agreeing_messages,
                        distinct_sources_for_claim=obs.distinct_sources_for_claim,
                        path_risk_degree=obs.path_risk_degree,
                        rerouted=(decision.action == InterventionAction.REROUTE),
                    )
                    gt = GroundTruthRecord(
                        message_id=msg_id,
                        claim_id=cid,
                        is_correct=effective_ok,
                        error_origin=origin if not outcome.corrected_to_valid else "none",
                    )

                    step_logs.append(
                        StepLog(
                            episode_idx=episode_idx,
                            step=step,
                            claim_id=cid,
                            message_id=msg_id,
                            sender_id=sender,
                            receiver_id=effective_receiver,
                            source_id=src_id,
                            parent_message_id=obs.parent_message_id,
                            action=decision.action,
                            cost=effective_cost,
                            reached_executor=reached_exec,
                            is_correct=is_ok,
                            error_origin=origin,
                            verification_status=outcome.new_status,
                            predicted_risk_reduction=decision.predicted_risk_reduction,
                            ancestry_depth=obs.ancestry_depth,
                            shared_source_agent_count=obs.shared_source_agent_count,
                            same_claim_agreeing_messages=obs.same_claim_agreeing_messages,
                            distinct_sources_for_claim=obs.distinct_sources_for_claim,
                            path_risk_degree=obs.path_risk_degree,
                        )
                    )

                    if outcome.delivered and effective_receiver != "executor":
                        next_frontier.append(Message(observation=updated_obs, ground_truth=gt))

            frontier = next_frontier

        # Final executor decision per claim (majority over delivered messages; omission tracked explicitly)
        claim_outcomes: dict[str, bool] = {}
        claim_harmful: dict[str, bool] = {}
        claim_omitted: dict[str, bool] = {}
        for cid in claim_ids:
            received = executor_received_states[cid]
            if not received:
                # Blocked all paths: safe from harmful incorrect action, but explicitly omitted
                claim_outcomes[cid] = False
                claim_harmful[cid] = False
                claim_omitted[cid] = True
            else:
                # Tie breaks toward incorrect (conservative harmful-action accounting)
                num_ok = sum(1 for x in received if x)
                majority_ok = num_ok > (len(received) / 2.0)
                claim_outcomes[cid] = majority_ok
                claim_harmful[cid] = not majority_ok
                claim_omitted[cid] = False

        return EpisodeResult(
            episode_idx=episode_idx,
            seed=seed,
            num_claims=self.num_claims,
            claim_outcomes=claim_outcomes,
            claim_harmful=claim_harmful,
            claim_reached_executor=claim_reached_executor,
            claim_incorrect_reached_executor=claim_incorrect_reached_executor,
            claim_omitted=claim_omitted,
            claim_propagated_error=claim_propagated_error,
            claim_had_error_origin=claim_had_error_origin,
            total_intervention_cost=total_cost,
            num_interventions=num_interventions,
            num_messages=len(step_logs),
            num_incorrect_messages=num_incorrect_messages,
            num_false_interventions=num_false_interventions,
            num_true_interventions=num_true_interventions,
            num_blocks=num_blocks,
            num_false_blocks=num_false_blocks,
            num_verifications=num_verifications,
            num_false_verifications=num_false_verifications,
            num_false_verify_drops=num_false_verify_drops,
            claims_with_true_intervention=claims_with_true_intervention,
            omission_cost_weight=omission_cost_weight,
            recovery_steps=claim_recovery_steps,
            step_logs=step_logs,
        )
