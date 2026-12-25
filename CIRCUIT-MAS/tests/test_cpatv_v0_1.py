"""Unit and integration tests for CPATV v0.1 vertical slice."""

from __future__ import annotations

import dataclasses
import pytest

from cpatv import (
    AgentCapability,
    AgentRegistry,
    CPATVController,
    CapabilityError,
    ClaimRecord,
    EdgeType,
    EvidenceRecord,
    IdentityError,
    InterventionAction,
    InterventionError,
    MessageEnvelope,
    PropagationAwareVerificationAllocator,
    ProvenanceEdge,
    ProvenanceError,
    ProvenanceGraph,
    ReplayError,
    ValidationError,
    VerifierProfile,
)
from cpatv.adapters import (
    AgentTurnRequest,
    AgentTurnResponse,
    MockAgentAdapter,
    OptInExternalProviderStub,
)


def _build_registry() -> AgentRegistry:
    registry = AgentRegistry()
    registry.register_agent(
        agent_id="researcher_1",
        provider="mock",
        capabilities=(
            AgentCapability.SUBMIT_CLAIM,
            AgentCapability.ATTACH_EVIDENCE,
        ),
        shared_secret="secret-researcher-1",
    )
    registry.register_agent(
        agent_id="analyst_2",
        provider="mock",
        capabilities=(
            AgentCapability.SUBMIT_CLAIM,
            AgentCapability.ATTACH_EVIDENCE,
            AgentCapability.VERIFY_CLAIM,
        ),
        shared_secret="secret-analyst-2",
    )
    registry.register_agent(
        agent_id="executor_3",
        provider="mock",
        capabilities=(AgentCapability.EXECUTE_DECISION,),
        shared_secret="secret-executor-3",
    )
    return registry


def test_agent_registration_and_duplicate_identity_conflict() -> None:
    registry = _build_registry()
    agent = registry.get_agent("researcher_1")
    assert agent.agent_id == "researcher_1"
    assert AgentCapability.SUBMIT_CLAIM in agent.capabilities

    with pytest.raises(IdentityError):
        registry.register_agent(
            agent_id="researcher_1",
            provider="mock",
            capabilities=(AgentCapability.SUBMIT_CLAIM,),
            shared_secret="different-secret",
        )


def test_hmac_tampering_and_impersonation_rejected() -> None:
    registry = _build_registry()
    env = MessageEnvelope(
        message_id="msg-1",
        sender_id="researcher_1",
        recipient_id="analyst_2",
        sequence_num=1,
        nonce="nonce-1",
        claims=(
            ClaimRecord(
                claim_id="c1",
                author_agent_id="researcher_1",
                statement="Dataset A shows effect.",
                prior_belief=0.7,
            ),
        ),
    )
    signed = registry.sign_envelope(env)
    tampered = dataclasses.replace(
        signed,
        claims=(
            ClaimRecord(
                claim_id="c1",
                author_agent_id="researcher_1",
                statement="Tampered statement.",
                prior_belief=0.99,
            ),
        ),
    )
    with pytest.raises(IdentityError):
        registry.verify_and_record_message(tampered)

    impersonated = MessageEnvelope(
        message_id="msg-2",
        sender_id="unknown_agent",
        recipient_id="analyst_2",
        sequence_num=1,
        nonce="nonce-2",
        hmac_signature="deadbeef",
    )
    with pytest.raises(IdentityError):
        registry.verify_and_record_message(impersonated)


def test_replay_duplicate_message_nonce_and_sequence_protection() -> None:
    registry = _build_registry()
    env1 = registry.sign_envelope(
        MessageEnvelope(
            message_id="msg-seq-1",
            sender_id="researcher_1",
            recipient_id="analyst_2",
            sequence_num=1,
            nonce="nonce-a",
        )
    )
    registry.verify_and_record_message(env1)

    # Exact replay (duplicate message_id)
    with pytest.raises(ReplayError):
        registry.verify_and_record_message(env1)

    # Reused nonce with fresh message_id and sequence
    env_dup_nonce = registry.sign_envelope(
        MessageEnvelope(
            message_id="msg-seq-2",
            sender_id="researcher_1",
            recipient_id="analyst_2",
            sequence_num=2,
            nonce="nonce-a",
        )
    )
    with pytest.raises(ReplayError):
        registry.verify_and_record_message(env_dup_nonce)

    # Non-monotonic sequence number
    env_stale_seq = registry.sign_envelope(
        MessageEnvelope(
            message_id="msg-seq-3",
            sender_id="researcher_1",
            recipient_id="analyst_2",
            sequence_num=1,
            nonce="nonce-b",
        )
    )
    with pytest.raises(ReplayError):
        registry.verify_and_record_message(env_stale_seq)


def test_capability_and_message_validation_errors() -> None:
    registry = _build_registry()
    controller = CPATVController(registry=registry)

    # executor_3 lacks SUBMIT_CLAIM capability
    unauth_env = registry.sign_envelope(
        MessageEnvelope(
            message_id="msg-cap-1",
            sender_id="executor_3",
            recipient_id="analyst_2",
            sequence_num=1,
            nonce="nonce-cap-1",
            claims=(
                ClaimRecord(
                    claim_id="c-unauth",
                    author_agent_id="executor_3",
                    statement="Unauthorized claim",
                    prior_belief=0.8,
                ),
            ),
        )
    )
    with pytest.raises(CapabilityError):
        controller.process_message(unauth_env)

    # Invalid prior_belief should fail ValidationError
    with pytest.raises(ValidationError):
        ClaimRecord(
            claim_id="c-bad",
            author_agent_id="researcher_1",
            statement="Out of bounds prior",
            prior_belief=1.5,
        )

    # Empty message_id should fail ValidationError in controller
    bad_env = registry.sign_envelope(
        MessageEnvelope(
            message_id="   ",
            sender_id="researcher_1",
            recipient_id="analyst_2",
            sequence_num=1,
            nonce="nonce-val-1",
        )
    )
    with pytest.raises(ValidationError):
        controller.process_message(bad_env)


def test_provenance_integrity_cycle_and_circular_verification_detection() -> None:
    graph = ProvenanceGraph()
    ev = EvidenceRecord(
        evidence_id="ev-1",
        origin_id="pubmed_api",
        content_summary="Primary trial report",
        reliability_prior=0.85,
    )
    c1 = ClaimRecord("c1", "researcher_1", "Claim 1", 0.7, evidence_ids=("ev-1",))
    c2 = ClaimRecord("c2", "analyst_2", "Claim 2", 0.75)
    graph.add_evidence(ev)
    graph.add_claim(c1)
    graph.add_claim(c2)
    graph.add_edge(ProvenanceEdge("ev-1", "c1", EdgeType.SUPPORTS))
    graph.add_edge(ProvenanceEdge("c1", "c2", EdgeType.DERIVED_FROM))

    # Cycle in DERIVED_FROM / INHERITED_FROM must raise ProvenanceError
    with pytest.raises(ProvenanceError):
        graph.add_edge(ProvenanceEdge("c2", "c1", EdgeType.DERIVED_FROM))

    # Self-verification / circular verification must raise ProvenanceError
    with pytest.raises(ProvenanceError):
        graph.add_edge(ProvenanceEdge("c1", "c1", EdgeType.VERIFIES))


def test_upstream_downstream_tracing_and_shared_source_detection() -> None:
    graph = ProvenanceGraph()
    ev_shared = EvidenceRecord(
        evidence_id="ev-shared",
        origin_id="shared_blog",
        content_summary="Single unverified blog post",
        reliability_prior=0.4,
    )
    c1 = ClaimRecord("c1", "researcher_1", "Claim A", 0.65, evidence_ids=("ev-shared",))
    c2 = ClaimRecord("c2", "analyst_2", "Claim B", 0.68, evidence_ids=("ev-shared",))
    c3 = ClaimRecord("c3", "analyst_2", "Derived Claim C", 0.70)

    graph.add_evidence(ev_shared)
    graph.add_claim(c1)
    graph.add_claim(c2)
    graph.add_claim(c3)
    graph.add_edge(ProvenanceEdge("ev-shared", "c1", EdgeType.SUPPORTS))
    graph.add_edge(ProvenanceEdge("ev-shared", "c2", EdgeType.SUPPORTS))
    graph.add_edge(ProvenanceEdge("c1", "c3", EdgeType.DERIVED_FROM))

    upstream = graph.trace_upstream("c3")
    assert "c1" in upstream
    assert "ev-shared" in upstream

    downstream = graph.trace_downstream("ev-shared")
    assert {"c1", "c2", "c3"}.issubset(downstream)

    assert graph.get_origin_families("c1") == {"shared_blog"}
    shared_peers = graph.find_shared_origin_claims("c1")
    assert "c2" in shared_peers


def test_contradictory_claims_trigger_abstention_or_quarantine() -> None:
    registry = _build_registry()
    controller = CPATVController(registry=registry)

    ev1 = EvidenceRecord("ev-a", "origin_alpha", "Supports X", 0.8)
    ev2 = EvidenceRecord("ev-b", "origin_beta", "Refutes X", 0.8)
    c1 = ClaimRecord("c-pos", "researcher_1", "X is true", 0.7, evidence_ids=("ev-a",))
    c2 = ClaimRecord("c-neg", "analyst_2", "X is false", 0.7, evidence_ids=("ev-b",))

    env1 = registry.sign_envelope(
        MessageEnvelope(
            message_id="m-contra-1",
            sender_id="researcher_1",
            recipient_id="analyst_2",
            sequence_num=1,
            nonce="nc-1",
            claims=(c1,),
            evidence=(ev1,),
            edges=(ProvenanceEdge("ev-a", "c-pos", EdgeType.SUPPORTS),),
        )
    )
    controller.process_message(env1)

    env2 = registry.sign_envelope(
        MessageEnvelope(
            message_id="m-contra-2",
            sender_id="analyst_2",
            recipient_id="executor_3",
            sequence_num=1,
            nonce="nc-2",
            claims=(c2,),
            evidence=(ev2,),
            edges=(
                ProvenanceEdge("ev-b", "c-neg", EdgeType.SUPPORTS),
                ProvenanceEdge("c-neg", "c-pos", EdgeType.CONTRADICTS),
            ),
        )
    )
    decisions = controller.process_message(env2)
    assert len(decisions) == 1
    assert decisions[0].action in (
        InterventionAction.ABSTAIN,
        InterventionAction.QUARANTINE,
    )


def test_missing_evidence_triggers_request_evidence_and_manual_validation() -> None:
    registry = _build_registry()
    controller = CPATVController(registry=registry)

    env = registry.sign_envelope(
        MessageEnvelope(
            message_id="m-no-ev",
            sender_id="researcher_1",
            recipient_id="analyst_2",
            sequence_num=1,
            nonce="n-no-ev",
            claims=(
                ClaimRecord(
                    claim_id="c-no-ev",
                    author_agent_id="researcher_1",
                    statement="Unsupported assertion",
                    prior_belief=0.75,
                    evidence_ids=(),
                ),
            ),
        )
    )
    decisions = controller.process_message(env)
    assert len(decisions) == 1
    assert decisions[0].action == InterventionAction.REQUEST_EVIDENCE

    # Valid manual intervention on known claim
    assert (
        controller.validate_manual_intervention("c-no-ev", InterventionAction.BLOCK)
        == InterventionAction.BLOCK
    )
    # Unknown claim_id must raise InterventionError
    with pytest.raises(InterventionError):
        controller.validate_manual_intervention("nonexistent", InterventionAction.ALLOW)


def test_opt_in_external_provider_stub_guard() -> None:
    stub_disabled = OptInExternalProviderStub(
        provider="openai", model_id="gpt-4o", opt_in_enabled=False
    )
    req = AgentTurnRequest(
        agent_id="researcher_1", task_id="t1", prompt="Analyze claim"
    )
    with pytest.raises(NotImplementedError):
        stub_disabled.generate_turn(req)

    stub_enabled = OptInExternalProviderStub(
        provider="openai", model_id="gpt-4o", opt_in_enabled=True
    )
    with pytest.raises(NotImplementedError):
        stub_enabled.generate_turn(req)


def test_end_to_end_mock_agent_adapter_workflow() -> None:
    registry = _build_registry()
    verifiers = (
        VerifierProfile(
            verifier_id="v_pubmed",
            origin_family="pubmed_api",
            sensitivity=0.90,
            fpr=0.05,
            cost=0.15,
        ),
        VerifierProfile(
            verifier_id="v_sec",
            origin_family="sec_filings",
            sensitivity=0.88,
            fpr=0.06,
            cost=0.15,
        ),
    )
    allocator = PropagationAwareVerificationAllocator(verifiers=verifiers)
    controller = CPATVController(
        registry=registry,
        allocator=allocator,
        total_budget=1.0,
        omega_eff=0.65,
    )

    mock_adapter = MockAgentAdapter(
        scripted_responses={
            "researcher_1": AgentTurnResponse(
                agent_id="researcher_1",
                raw_text="Primary clinical endpoint met.",
                claims=(
                    ClaimRecord(
                        claim_id="c-e2e-1",
                        author_agent_id="researcher_1",
                        statement="Clinical endpoint met with p < 0.01.",
                        prior_belief=0.45,
                        downstream_impact=2.0,
                        evidence_ids=("ev-e2e-1",),
                    ),
                ),
                evidence=(
                    EvidenceRecord(
                        evidence_id="ev-e2e-1",
                        origin_id="pubmed_api",
                        content_summary="Randomized controlled trial abstract",
                        reliability_prior=0.85,
                    ),
                ),
                provider_name="mock_local",
                model_id="mock-deterministic-v0",
            )
        },
    )

    turn = mock_adapter.generate_turn(
        AgentTurnRequest(
            agent_id="researcher_1",
            task_id="t-e2e",
            prompt="Summarize trial evidence",
        )
    )
    assert turn.provider_name == "mock_local"
    assert len(turn.claims) == 1
    assert len(turn.evidence) == 1

    env = registry.sign_envelope(
        MessageEnvelope(
            message_id="msg-e2e-1",
            sender_id="researcher_1",
            recipient_id="analyst_2",
            sequence_num=1,
            nonce="nonce-e2e-1",
            claims=turn.claims,
            evidence=turn.evidence,
            edges=(
                ProvenanceEdge("ev-e2e-1", "c-e2e-1", EdgeType.SUPPORTS),
            ),
        )
    )
    decisions = controller.process_message(env)
    assert len(decisions) == 1
    decision = decisions[0]
    assert decision.claim_id == "c-e2e-1"
    # Independent verifier should exclude same-origin "v_pubmed" and pick "v_sec"
    assert "v_sec" in decision.selected_verifier_ids
    assert "v_pubmed" not in decision.selected_verifier_ids
    assert len(controller.logger.events) >= 1
