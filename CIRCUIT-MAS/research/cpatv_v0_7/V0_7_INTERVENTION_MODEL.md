# CIRCUIT-MAS v0.7 — Intervention & Counterfactual Model

The Counterfactual Intervention Workbench (`build_counterfactual_strategies`) strictly separates:
- **Actual Observed System Result**: `state.controller.decisions[claim_id]`.
- **Model-Derived Estimates**: Computed directly by `PropagationAwareVerificationAllocator.allocate(..., min_independent_verifiers=1|2)` and `risk > omega_eff` thresholding (`NO_VERIFICATION`).
- **Hypothetical / Unavailable Outcomes**: `REQUEST_EVIDENCE` and `ABSTAIN` strategies, plus post-verification outcomes (external verifier execution is not implemented in v0.7, so outcome probabilities are never fabricated).
