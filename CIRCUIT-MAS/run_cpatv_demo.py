"""Runnable end-to-end demonstration of CIRCUIT-MAS CPATV v0.1 + v0.2.

Exercises real AgentRegistry, HMAC signing, replay protection, MockAgentAdapter,
ProvenanceGraph, EvidenceDependencyGraph, CorrelatedEvidenceAnalyzer,
PropagationAwareVerificationAllocator, CPATVController, and EventLogger.
Uses deterministic mock data only (zero external APIs or paid calls).
"""

from __future__ import annotations

from cpatv import (
    AgentCapability,
    AgentRegistry,
    CPATVController,
    ClaimRecord,
    CorrelatedEvidenceAnalyzer,
    DependencyRelationType,
    EdgeType,
    EvidenceDependencyEdge,
    EvidenceDependencyGraph,
    EvidenceRecord,
    MessageEnvelope,
    PropagationAwareVerificationAllocator,
    ProvenanceEdge,
    ProvenanceGraph,
    VerifierProfile,
)
from cpatv.adapters import AgentTurnRequest, AgentTurnResponse, MockAgentAdapter


def _hr(title: str = "") -> None:
    if title:
        print(f"\n{'=' * 78}\n  {title}\n{'=' * 78}")
    else:
        print("-" * 78)


def main() -> None:
    _hr("CIRCUIT-MAS | CPATV v0.1 + v0.2 LIVE SYSTEM DEMONSTRATION")

    # 1. Register agents with explicit capabilities and HMAC secrets
    registry = AgentRegistry()
    registry.register_agent(
        "agent_alpha",
        "mock_local",
        frozenset({AgentCapability.SUBMIT_CLAIM, AgentCapability.ATTACH_EVIDENCE}),
        "secret-alpha-01",
    )
    registry.register_agent(
        "agent_beta",
        "mock_local",
        frozenset({AgentCapability.SUBMIT_CLAIM, AgentCapability.ATTACH_EVIDENCE}),
        "secret-beta-02",
    )
    registry.register_agent(
        "agent_gamma",
        "mock_local",
        frozenset({AgentCapability.SUBMIT_CLAIM, AgentCapability.ATTACH_EVIDENCE}),
        "secret-gamma-03",
    )
    registry.register_agent(
        "agent_exec",
        "mock_local",
        frozenset({AgentCapability.EXECUTE_DECISION}),
        "secret-exec-04",
    )

    print("[1] REGISTERED AGENTS (HMAC-authenticated, capability-scoped)")
    for aid in ("agent_alpha", "agent_beta", "agent_gamma", "agent_exec"):
        ident = registry.get_agent(aid)
        caps = ", ".join(sorted(c.value for c in ident.capabilities))
        print(f"  - {ident.agent_id:<12} provider={ident.provider:<10} caps=[{caps}]")

    # 2. Initialize ProvenanceGraph, EvidenceDependencyGraph, and Verifier Pool
    pg = ProvenanceGraph()
    dg = EvidenceDependencyGraph()

    # Pre-register root wire evidence & unknown-origin evidence in G_E
    ev_root = EvidenceRecord(
        "ev_root_reuters",
        "reuters_wire",
        "Primary Reuters wire release on Phase-3 readout",
        0.85,
    )
    ev_news_a = EvidenceRecord(
        "ev_news_a",
        "news_site_a",
        "News Site A article summarizing wire release",
        0.72,
    )
    ev_blog_b = EvidenceRecord(
        "ev_blog_b",
        "market_blog_b",
        "Market Blog B post reproducing wire figures",
        0.65,
    )
    ev_unk = EvidenceRecord(
        "ev_unk_tip",
        "unknown",
        "Unattributed social media forward",
        0.40,
    )
    ev_partial = EvidenceRecord(
        "ev_partial_memo",
        "internal_memo",
        "Internal analyst memo referencing unattributed tip",
        0.60,
    )
    ev_rct = EvidenceRecord(
        "ev_rct_pubmed",
        "pubmed_api",
        "Peer-reviewed RCT publication (PMID 998877)",
        0.92,
    )

    for ev in (ev_root, ev_news_a, ev_blog_b, ev_unk, ev_partial, ev_rct):
        pg.add_evidence(ev)
        dg.add_evidence(ev)

    # Record explicit direct & indirect evidence dependencies in G_E
    dep_edges = (
        EvidenceDependencyEdge(
            "ev_root_reuters",
            "ev_news_a",
            DependencyRelationType.SUMMARIZED_FROM,
            "url_citation_log_A",
            "evt-101",
        ),
        EvidenceDependencyEdge(
            "ev_root_reuters",
            "ev_blog_b",
            DependencyRelationType.REPRODUCED_FROM,
            "text_mirror_log_B",
            "evt-102",
        ),
        EvidenceDependencyEdge(
            "ev_unk_tip",
            "ev_partial_memo",
            DependencyRelationType.UNKNOWN_DEPENDENCY,
            "unverified_forward",
            "evt-103",
        ),
    )
    for de in dep_edges:
        dg.add_dependency(de)

    verifiers = (
        VerifierProfile("v_reuters_wire", "reuters_wire", 0.90, 0.05, 0.10),
        VerifierProfile(
            "v_blog_mirror",
            "market_blog_b",
            0.88,
            0.06,
            0.12,
            evidence_ids=("ev_blog_b",),
        ),
        VerifierProfile(
            "v_unknown_src",
            "unknown",
            0.92,
            0.04,
            0.08,
            provenance_known=False,
        ),
        VerifierProfile("v_sec_edgar", "sec_edgar", 0.91, 0.04, 0.15),
        VerifierProfile("v_fda_registry", "fda_registry", 0.89, 0.05, 0.18),
    )
    allocator = PropagationAwareVerificationAllocator(verifiers=verifiers)
    controller = CPATVController(
        registry=registry,
        graph=pg,
        allocator=allocator,
        total_budget=1.0,
        omega_eff=0.65,
        dependency_graph=dg,
    )

    # 3. Deterministic MockAgentAdapter turns
    adapter = MockAgentAdapter(
        scripted_responses={
            "agent_gamma": AgentTurnResponse(
                agent_id="agent_gamma",
                raw_text="Both News Site A and Market Blog B report the Phase-3 endpoint passed.",
                claims=(
                    ClaimRecord(
                        claim_id="c_shared_indirect",
                        author_agent_id="agent_gamma",
                        statement="Drug X met primary Phase-3 endpoint.",
                        prior_belief=0.48,
                        downstream_impact=2.2,
                        evidence_ids=("ev_news_a", "ev_blog_b"),
                    ),
                ),
                evidence=(),
                provider_name="mock_local",
                model_id="mock-deterministic-v0",
            ),
            "agent_beta": AgentTurnResponse(
                agent_id="agent_beta",
                raw_text="Analyst memo cites an unattributed tip about supply delays.",
                claims=(
                    ClaimRecord(
                        claim_id="c_unknown_prov",
                        author_agent_id="agent_beta",
                        statement="Supplier Y faces a 6-month halt.",
                        prior_belief=0.50,
                        downstream_impact=1.5,
                        evidence_ids=("ev_partial_memo",),
                    ),
                    ClaimRecord(
                        claim_id="c_missing_ev",
                        author_agent_id="agent_beta",
                        statement="Competitor Z withdrew filing.",
                        prior_belief=0.45,
                        downstream_impact=1.2,
                        evidence_ids=(),
                    ),
                ),
                evidence=(),
                provider_name="mock_local",
                model_id="mock-deterministic-v0",
            ),
            "agent_alpha": AgentTurnResponse(
                agent_id="agent_alpha",
                raw_text="Peer-reviewed RCT confirms baseline safety.",
                claims=(
                    ClaimRecord(
                        claim_id="c_low_risk",
                        author_agent_id="agent_alpha",
                        statement="Baseline adverse event rate < 1%.",
                        prior_belief=0.92,
                        downstream_impact=1.0,
                        evidence_ids=("ev_rct_pubmed",),
                    ),
                ),
                evidence=(),
                provider_name="mock_local",
                model_id="mock-deterministic-v0",
            ),
        }
    )

    _hr("[2] AGENT SUBMISSIONS & SIGNED MESSAGE ENVELOPES")
    all_decisions = []
    seq_map = {"agent_gamma": 1, "agent_beta": 1, "agent_alpha": 1}
    for agent_id, task_id, prompt in (
        ("agent_gamma", "task-1", "Synthesize news and blog reports on Drug X"),
        ("agent_beta", "task-2", "Report supply chain memo and competitor rumor"),
        ("agent_alpha", "task-3", "Report peer-reviewed RCT safety baseline"),
    ):
        turn = adapter.generate_turn(AgentTurnRequest(agent_id=agent_id, task_id=task_id, prompt=prompt))
        env = registry.sign_envelope(
            MessageEnvelope(
                message_id=f"msg-{task_id}",
                sender_id=agent_id,
                recipient_id="agent_exec",
                sequence_num=seq_map[agent_id],
                nonce=f"nonce-{task_id}",
                claims=turn.claims,
                evidence=turn.evidence,
                edges=(
                    (ProvenanceEdge("c_shared_indirect", "c_low_risk", EdgeType.DERIVED_FROM),)
                    if False
                    else ()
                ),
            )
        )
        print(f"  > {agent_id} submitted {len(turn.claims)} claim(s) via {env.message_id} [HMAC OK]")
        for cl in turn.claims:
            print(
                f"      claim_id={cl.claim_id} | prior={cl.prior_belief:.2f} | "
                f"impact={cl.downstream_impact:.1f} | evidence={list(cl.evidence_ids)}"
            )
        decisions = controller.process_message(env)
        all_decisions.extend(decisions)

    _hr("[3] PROVENANCE & CORRELATED EVIDENCE ANALYSIS")
    analyzer = CorrelatedEvidenceAnalyzer()
    for dec in all_decisions:
        rep = analyzer.analyze_claim(dec.claim_id, pg, dg)
        print(f"  Claim: {rep.claim_id}")
        print(f"    Classification : {rep.classification.value}")
        print(f"    Direct Origins : {list(rep.direct_origins)}")
        print(f"    All Ancestors  : {list(rep.all_ancestor_evidence_ids)}")
        if rep.dependency_paths:
            print(f"    Dep Paths      : {[' <- '.join(p) for p in rep.dependency_paths]}")
        if rep.warnings:
            for w in rep.warnings:
                print(f"    [WARNING:{w.severity}] {w.warning_code}: {w.message}")
        print(f"    Reasons        : {list(rep.reasons)}")
        _hr()

    _hr("[4] VERIFIER EVALUATION & ALLOCATION DECISIONS")
    for dec in all_decisions:
        plan = allocator.allocate(
            claim_id=dec.claim_id,
            graph=pg,
            available_budget=1.0,
            omega_eff=controller.omega_eff,
            dependency_graph=dg,
        )
        print(f"  Claim: {dec.claim_id} -> CONTROLLER ACTION: {dec.action.value} ({dec.reason})")
        print(
            f"    Selected Verifiers: {list(dec.selected_verifier_ids)} | "
            f"Cost: {dec.allocated_cost:.2f} | Effective Origins: {dec.effective_independent_origins} | "
            f"Insufficient Independence: {plan.insufficient_independence}"
        )
        for ev in plan.verifier_evaluations:
            mark = "SELECTED" if ev.selected else "EXCLUDED"
            print(
                f"      - {ev.verifier_id:<15} [{ev.status.value:<21}] {mark:<8} ({ev.reason})"
            )

    _hr("[5] FINAL SYSTEM REPORT & REMAINING UNCERTAINTY")
    print(f"  Total claims processed : {len(all_decisions)}")
    print(f"  Audit events logged    : {len(controller.logger.events)}")
    print(f"  Remaining budget       : {controller.remaining_budget:.2f} / 1.00")
    print("  Actual Decision Summary & Remaining Uncertainty:")
    for dec in all_decisions:
        print(f"    - {dec.claim_id:<18}: action={dec.action.value:<8} reason={dec.reason}")
    print("    - Epistemic caveat  : NO_SHARED_ORIGIN_OBSERVED / PROVENANCE_DISTINCT")
    print("      reflects only recorded graph provenance and does NOT prove statistical independence.")
    _hr()


if __name__ == "__main__":
    main()
