# Novelty & Hypothesis Assessment — CIRCUIT-MAS

> **Public Repository Notice:** This repository (`sujeetha16/machine-learning`) is **public**. Do **not** publish potentially patent-sensitive proprietary implementation details, claims drafts, or confidential disclosures here prior to formal intellectual-property review.

## Current Status

- **Novelty status:** **Unverified.** No claims of originality or patentability are made at this stage.
- **Validation status:** Controlled simulation framework implemented; real multi-agent LLM integration and full prior-art search remain pending.

## Established Components (Not Claimed as Novel)

- Representing agent communication as directed graphs $G_t = (V, E_t)$.
- Tracking message IDs and parent IDs for lineage.
- Standard calibration metrics (Brier score, ECE), logistic regression risk models, greedy cost-aware selection, and paired statistical tests (McNemar, bootstrap CIs, Holm-Bonferroni).

## Candidate Research Hypothesis to Evaluate

> **H1 (Unverified):** Conditioning communication interventions on **provenance-aware, dependence-adjusted downstream risk** and **estimated edge-level causal risk reduction** ($\hat{\Delta}_e$) yields lower harmful-action rates at equal intervention budgets than:
> - node-level static trust thresholds,
> - majority voting (which fails under shared-source correlation),
> - random blocking, and
> - indiscriminate verification.

## Threats to Validity

1. Simulator misspecification / "inverse crime" if estimator assumptions match the generator too closely.
2. SUTVA violations under redundant pathways in the multi-agent graph.
3. Delayed or noisy feedback in realistic deployments.
4. Overlap with prior work in Byzantine-resilient consensus, truth discovery with correlated sources, and selective verification.
