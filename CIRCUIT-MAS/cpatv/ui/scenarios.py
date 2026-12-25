"""Deterministic demonstration scenario using MockAgentAdapter and real CPATV backend."""

from __future__ import annotations

from typing import Any, Dict

from cpatv import AgentCapability, ClaimRecord, DependencyRelationType, EvidenceRecord
from cpatv.adapters import AgentTurnRequest, AgentTurnResponse, MockAgentAdapter

from .services import (
    add_evidence_dependency,
    register_evidence_item,
    register_mock_agent,
    submit_claim_through_controller,
)
from .state import CPATVWorkspaceState


def load_deterministic_demo_scenario(state: CPATVWorkspaceState) -> Dict[str, Any]:
    """Populate workspace with the deterministic 4-agent scenario via real CPATV calls."""
    if state.demo_loaded:
        return {"loaded": False, "reason": "demo_already_loaded"}

    # Register 4 submission agents + 1 execution agent
    for agent_id, secret in (
        ("agent_alpha", "secret-alpha"),
        ("agent_beta", "secret-beta"),
        ("agent_gamma", "secret-gamma"),
        ("agent_delta", "secret-delta"),
    ):
        register_mock_agent(
            state,
            agent_id=agent_id,
            provider="mock_local",
            capabilities=(AgentCapability.SUBMIT_CLAIM, AgentCapability.ATTACH_EVIDENCE),
            shared_secret=secret,
        )
    register_mock_agent(
        state,
        agent_id="agent_exec",
        provider="mock_local",
        capabilities=(AgentCapability.EXECUTE_DECISION,),
        shared_secret="secret-exec",
    )

    # Register evidence records
    register_evidence_item(
        state,
        evidence_id="e_root_wire",
        origin_id="reuters_wire",
        content_summary="Primary Reuters wire release on clinical milestone",
        reliability_prior=0.85,
        source_description="Primary wire source",
    )
    register_evidence_item(
        state,
        evidence_id="E1",
        origin_id="news_portal_a",
        content_summary="News Portal A report summarizing Reuters wire",
        reliability_prior=0.72,
        source_description="Secondary news article",
    )
    register_evidence_item(
        state,
        evidence_id="E2",
        origin_id="blog_mirror_b",
        content_summary="Blog Mirror B post reproducing Reuters wire figures",
        reliability_prior=0.68,
        source_description="Secondary blog mirror",
    )
    register_evidence_item(
        state,
        evidence_id="e_unk_tip",
        origin_id="unknown",
        content_summary="Unattributed social media forward",
        reliability_prior=0.40,
        is_independent_source=False,
        source_description="Unknown upstream origin",
    )
    register_evidence_item(
        state,
        evidence_id="E3",
        origin_id="internal_note_c",
        content_summary="Internal note citing unattributed forward",
        reliability_prior=0.55,
        source_description="Incomplete provenance note",
    )
    register_evidence_item(
        state,
        evidence_id="E4",
        origin_id="fda_registry",
        content_summary="Official FDA ClinicalTrials registry record",
        reliability_prior=0.93,
        source_description="Documented regulatory registry",
    )

    # Explicit evidence dependency relationships
    add_evidence_dependency(
        state,
        "e_root_wire",
        "E1",
        DependencyRelationType.DIRECTLY_DERIVED_FROM,
        "citation_log_alpha",
        "demo-evt-1",
    )
    add_evidence_dependency(
        state,
        "e_root_wire",
        "E2",
        DependencyRelationType.REPRODUCED_FROM,
        "mirror_log_beta",
        "demo-evt-2",
    )
    add_evidence_dependency(
        state,
        "e_unk_tip",
        "E3",
        DependencyRelationType.UNKNOWN_DEPENDENCY,
        "incomplete_chain_gamma",
        "demo-evt-3",
    )

    # MockAgentAdapter deterministic turns
    adapter = MockAgentAdapter(
        scripted_responses={
            "agent_alpha": AgentTurnResponse(
                agent_id="agent_alpha",
                raw_text="Claim supported by E1.",
                claims=(
                    ClaimRecord(
                        claim_id="claim_alpha",
                        author_agent_id="agent_alpha",
                        statement="Treatment cohort met primary endpoint (Report A).",
                        prior_belief=0.48,
                        downstream_impact=2.0,
                        evidence_ids=("E1",),
                    ),
                ),
                evidence=(),
                provider_name="mock_local",
                model_id="mock-deterministic-v0",
            ),
            "agent_beta": AgentTurnResponse(
                agent_id="agent_beta",
                raw_text="Supporting claim with E2.",
                claims=(
                    ClaimRecord(
                        claim_id="claim_beta",
                        author_agent_id="agent_beta",
                        statement="Independent blog confirms endpoint (Report B).",
                        prior_belief=0.48,
                        downstream_impact=2.0,
                        evidence_ids=("E2",),
                    ),
                ),
                evidence=(),
                provider_name="mock_local",
                model_id="mock-deterministic-v0",
            ),
            "agent_gamma": AgentTurnResponse(
                agent_id="agent_gamma",
                raw_text="Claim with incomplete provenance E3.",
                claims=(
                    ClaimRecord(
                        claim_id="claim_gamma",
                        author_agent_id="agent_gamma",
                        statement="Supply chain delay rumored in secondary note.",
                        prior_belief=0.50,
                        downstream_impact=1.4,
                        evidence_ids=("E3",),
                    ),
                ),
                evidence=(),
                provider_name="mock_local",
                model_id="mock-deterministic-v0",
            ),
            "agent_delta": AgentTurnResponse(
                agent_id="agent_delta",
                raw_text="Separate claim backed by documented E4.",
                claims=(
                    ClaimRecord(
                        claim_id="claim_delta",
                        author_agent_id="agent_delta",
                        statement="Regulatory registry lists Phase-3 completion.",
                        prior_belief=0.90,
                        downstream_impact=1.0,
                        evidence_ids=("E4",),
                    ),
                ),
                evidence=(),
                provider_name="mock_local",
                model_id="mock-deterministic-v0",
            ),
        }
    )

    submitted_claims = []
    for aid in ("agent_alpha", "agent_beta", "agent_gamma", "agent_delta"):
        turn = adapter.generate_turn(AgentTurnRequest(agent_id=aid, task_id=f"demo-{aid}", prompt="Demo turn"))
        for cl in turn.claims:
            submit_claim_through_controller(
                state,
                claim_id=cl.claim_id,
                author_agent_id=cl.author_agent_id,
                statement=cl.statement,
                prior_belief=cl.prior_belief,
                downstream_impact=cl.downstream_impact,
                evidence_ids=cl.evidence_ids,
            )
            submitted_claims.append(cl.claim_id)

    state.demo_loaded = True
    state.data_origin = "Deterministic Demo Scenario + Live Session"
    return {"loaded": True, "claims": submitted_claims}
