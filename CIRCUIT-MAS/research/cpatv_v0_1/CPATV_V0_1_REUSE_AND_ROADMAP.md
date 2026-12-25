# CPATV v0.1 — Reuse Inventory and Multi-Sprint Roadmap

**Project:** CIRCUIT-MAS  
**Subsystem:** CPATV v0.1

---

## 1. Reused Historical Components

| Historical File / Symbol | How Reused in CPATV v0.1 | Modification Status |
|---|---|---|
| `claim_level_mode_a_multi_action/bayesian_verification.py` (`compute_likelihood_ratio`, `propagate_posterior`) | Imported read-only by `cpatv/verification.py` for exact Bayesian likelihood-ratio and posterior propagation | **Unmodified** |
| `claim_level_mode_a_multi_action/types.py` (`VerificationOutcome`) | Imported read-only by `cpatv/verification.py` | **Unmodified** |
| `research/circuit_mas_final_closure/` & MP54-V2 lessons | Informed `omega_eff=0.65` omission-threshold framing, shared-origin exclusion, and strict separation of identity vs. truthfulness | **Unmodified** |

---

## 2. Newly Created Artifacts (Sprint 1)

- **Package (`cpatv/`)**:
  - `cpatv/__init__.py`
  - `cpatv/errors.py`
  - `cpatv/models.py`
  - `cpatv/identity.py`
  - `cpatv/provenance.py`
  - `cpatv/verification.py`
  - `cpatv/control.py`
  - `cpatv/adapters/__init__.py`
  - `cpatv/adapters/base.py`
  - `cpatv/adapters/mock.py`
- **Tests**:
  - `tests/test_cpatv_v0_1.py` (10 unit and integration tests covering identity, HMAC, replay, capabilities, provenance cycles, shared-source detection, contradictions, missing evidence, opt-in stub guard, and end-to-end `MockAgentAdapter` workflow)
- **Documentation (`research/cpatv_v0_1/`)**:
  - `CPATV_V0_1_ARCHITECTURE_SPEC.md`
  - `CPATV_V0_1_RESEARCH_SPEC.md`
  - `CPATV_V0_1_REUSE_AND_ROADMAP.md`

---

## 3. Forward Roadmap (Sprint 2+)

1. **Sprint 2 — Opt-In External Provider Adapters & Tool Verifiers**:
   - Implement concrete opt-in adapters (OpenAI, Anthropic, Google) behind `OptInExternalProviderStub` with explicit API-key and budget guards.
   - Add real independent tool verifiers (e.g., structured retrieval, schema/code checkers) plugged into `PropagationAwareVerificationAllocator`.
2. **Sprint 3 — Online Source Reliability & Persistent Audit Store**:
   - Connect `ProvenanceGraph` origin families to Beta-Binomial / Rogan-Gladen reliability estimators from `claim_level_mode_a_multi_action/source_reliability.py` (read-only reuse or clean adaptation).
   - Persist `EventLogger` audit trails and provenance snapshots to SQLite/JSONL.
3. **Sprint 4 — Controlled Multi-Agent Benchmark Evaluation**:
   - Evaluate CPATV against unguarded multi-agent baselines on adversarial shared-source, impersonation, and contradiction benchmarks with preregistered metrics.
