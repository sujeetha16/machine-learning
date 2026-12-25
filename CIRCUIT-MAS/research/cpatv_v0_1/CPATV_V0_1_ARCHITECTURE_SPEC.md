# CPATV v0.1 — Architecture Specification

**Project:** CIRCUIT-MAS (Causal Information-Flow Risk Control for Multi-Agent AI Systems)  
**Subsystem:** CPATV v0.1 (Causal Provenance-Aware Adaptive Trust and Verification)  
**Package Path:** `cpatv/`  
**Status:** First Engineering Sprint Vertical Slice Implemented & Unit-Tested

---

## 1. Architectural Purpose and Isolation Boundary

CPATV v0.1 transforms the mathematical and Bayesian verification foundations of CIRCUIT-MAS into a modular, model-agnostic multi-agent trust and control vertical slice.

To preserve the historical research record completely:
- **Zero edits** were made to `research/circuit_mas_final_closure/`, `claim_level_mode_a/`, `claim_level_mode_a_multi_action/`, `simulator/`, or historical `tests/test_claim_level_*`.
- `cpatv/` operates as an isolated package that imports only read-only Bayesian likelihood-ratio and posterior-propagation primitives (`compute_likelihood_ratio`, `propagate_posterior`, `VerificationOutcome`) from `claim_level_mode_a_multi_action`.

---

## 2. Module Decomposition

| Module | Responsibility | Key Public Symbols |
|---|---|---|
| `cpatv/errors.py` | Typed fail-closed exception hierarchy | `CPATVError`, `IdentityError`, `CapabilityError`, `ReplayError`, `ProvenanceError`, `ValidationError`, `InterventionError` |
| `cpatv/models.py` | Immutable domain records, capability/edge/action enums, canonical payload serialization | `AgentCapability`, `EdgeType`, `InterventionAction`, `EvidenceRecord`, `ClaimRecord`, `ProvenanceEdge`, `MessageEnvelope`, `VerifierProfile`, `AuditEvent` |
| `cpatv/identity.py` | Agent registration, capability enforcement, HMAC-SHA256 envelope signing/verification, replay & monotonic sequence protection | `AgentIdentity`, `AgentRegistry` |
| `cpatv/provenance.py` | Claim-evidence DAG with cycle/circular-verification guards, upstream/downstream tracing, shared-origin & contradiction detection | `ProvenanceGraph` |
| `cpatv/verification.py` | Propagation-aware independent verification allocator reusing `bayesian_verification.py` | `PropagationAwareVerificationAllocator`, `VerificationPlan` |
| `cpatv/control.py` | End-to-end message processing, policy enforcement, manual intervention validation, structured audit logging | `CPATVController`, `EventLogger`, `InterventionDecision`, `SUPPORTED_INTERVENTIONS` |
| `cpatv/adapters/` | Model-agnostic provider interface, deterministic local mock adapter, and opt-in external provider stub | `AgentTurnRequest`, `AgentTurnResponse`, `ProviderAdapter`, `MockAgentAdapter`, `OptInExternalProviderStub` |

---

## 3. End-to-End Control Flow

1. **Identity & Integrity Verification (`AgentRegistry.verify_and_record_message`)**:
   - Validates non-empty `message_id`, `nonce`, and positive `sequence_num`.
   - Verifies sender registration and active status.
   - Recomputes HMAC-SHA256 over `MessageEnvelope.canonical_payload()` (covering metadata, claims, evidence, and edges) and compares in constant time (`hmac.compare_digest`).
   - Enforces replay protection via seen `message_id`s, seen `nonce`s, and strictly monotonic per-sender `sequence_num`.
2. **Capability Enforcement (`AgentRegistry.require_capability`)**:
   - Attaching evidence requires `AgentCapability.ATTACH_EVIDENCE`.
   - Submitting claims requires `AgentCapability.SUBMIT_CLAIM`.
3. **Provenance Graph Update (`ProvenanceGraph`)**:
   - Records evidence and claims, validates endpoints, rejects cycles in `DERIVED_FROM`/`INHERITED_FROM` edges, and rejects self-loops or circular `VERIFIES` edges.
4. **Propagation-Aware Verification Allocation (`PropagationAwareVerificationAllocator.allocate`)**:
   - Extracts claim origin families, downstream impact, and contradictions.
   - Excludes any verifier sharing an `origin_family` with the claim's existing evidence (`independent_pool`).
   - Scores independent verifiers by expected VOI per unit cost weighted by downstream impact (`claim.downstream_impact * (1 + 0.25 * downstream_count)`), reusing `compute_likelihood_ratio` and `propagate_posterior`.
   - Selects independent verifiers greedily within `available_budget` while enforcing distinct `origin_family` across selected verifiers.
5. **Intervention Decision & Audit Logging (`CPATVController.process_message`)**:
   - Emits an `InterventionDecision` (`ALLOW`, `REQUEST_EVIDENCE`, `VERIFY`, `QUARANTINE`, `ABSTAIN`, etc.) and appends structured `AuditEvent` entries to `EventLogger`.

---

## 4. Security Invariants

- **Authentication != Truthfulness**: Valid HMAC authentication proves sender identity and message integrity; it never exempts a claim from provenance checks, shared-source discounting, or independent verification.
- **No Silent External Calls**: `OptInExternalProviderStub` raises `NotImplementedError` whenever `opt_in_enabled=False` (and until Sprint 2 SDK transport is explicitly implemented).
- **Fail-Closed Validation**: Out-of-bounds priors, unknown agents, tampered payloads, capability violations, provenance cycles, and unknown manual intervention targets raise typed `CPATVError` subclasses immediately.
