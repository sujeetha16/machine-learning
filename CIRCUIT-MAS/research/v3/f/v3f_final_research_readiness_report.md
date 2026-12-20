# V3-F Final Research Readiness Report — CIRCUIT-MAS

- **Frozen V3 Commit:** `5ae357ff4f72d7453944d585b4d550d75b55c0bc` (`research/v3-dynamic-causal-validation`)
- **Protected V2 Commit:** `e232aff` (`main`)
- **Test Baseline:** `57 passed in 49.72s`

## Answers to the 13 Core Questions
1. **What has CIRCUIT-MAS genuinely demonstrated?** Zero-leakage simulator architecture, exact BLAKE2b-64 CRN alignment, omission-aware decision loss (`omission: 0.2822 → 0.0000`), `170.6×` scalar-folded inference, genuine topology-driven causal sign reversal (`res_a->ver: +0.085 → −0.085`), and significant ranking recovery from `edge × topology` interactions (`topology_shift` $\rho$: `+0.025 → +0.321`, `p=1.39e-09`; unseen `combined_shift`: `−0.133 → +0.191`, `p=1.49e-23`).
2. **What has it NOT demonstrated?** Overall mean-loss superiority of V3-E over V2 `circuit_mas_full` (`0.2279` vs `0.2266`), EWMA benefit (`p = 0.5640`), 90% coverage under severe combined shift (`0.79–0.87`), real LLM agent generalization, or patentability.
3. **Statistically supported findings:** V2 omission-aware vs. `no_intervention` (`p = 1.17e-16`), `interaction_ridge` vs. additive `ridge` on `topology_shift` (`p = 1.39e-09`) and `combined_shift` (`p = 1.49e-23`), V3-E cost calibration vs. `no_cost_aware` (`−0.0134` loss, `−71.9 pp` false-block rate).
4. **Simulation-specific findings:** All causal sign reversals, `Delta_e` numbers, CRN alignments, and controller comparisons rely on a 6-agent stochastic simulator with complete provenance tags.
5. **Most serious scientific weaknesses:** (a) EWMA single-event false-alarm bug worsening `CVaR 0.90` by `+0.086`, (b) underpowered controller comparison (`n=150` vs. `448–796` needed for `delta=0.015–0.020`), (c) no real LLM agent traces, (d) `false_block_rate = 0.0` reported numerically when `blocks == 0`, and (e) incomplete prior-art search.
6. **Is the causal estimation framework defensible?** **Yes** inside the simulator — CRN alignment, branch isolation, action-specific estimands, and leak-free splits are verified.
7. **Is the controller genuinely adaptive?** **Partially** — it adapts across `VERIFY`/`REROUTE` via topology-interaction predictions and structural shortcut flags, but its EWMA reliability loop is over-sensitive and not yet validated.
8. **What prevents stronger performance than V2?** EWMA false-alarm noise, insufficient `n` for small effect sizes, and `v2_circuit_mas_full` already operating at `0` blocks with strong calibrated probabilities (`ECE = 0.0079`).
9. **Strongest potential research contribution:** Context-dependent `edge × topology` causal-effect estimation validated via semantic-keyed CRN counterfactuals in dynamic multi-agent networks (especially where structural shifts reverse edge-intervention signs).
10. **Essential additional experiments:** (1) Disable/recalibrate EWMA and re-run at **`n = 500–800` paired episodes/scenario across 5 seeds**, (2) bootstrap CIs for `CVaR 0.90`/`0.95`, (3) real multi-agent LLM trace validation with noisy/missing provenance, and (4) full OpenAlex/arXiv literature & prior-art matrix.
11. **Evidence needed before publication claims:** Adequate statistical power (`n ≥ 500`), real-world or realistic LLM multi-agent benchmark evaluation, verified prior-art comparison, and explicit negative-finding reporting.
12. **Evidence needed before patent-focused development:** Formal prior-art/patent search, counsel review (noting repository is public), and demonstrated non-obvious technical superiority over strong baselines.
13. **Proceed to V4 or validate V3 further first?** **Validate V3 first** (powered multi-seed evaluation with recalibrated/disabled EWMA + real LLM trace prototype) before adding new V4 architecture.

---

## Explicit Final Recommendation

# **CONDITIONALLY RESEARCH READY**

The codebase, causal CRN engine, V2/V3 historical archive, and 57-test suite form a rigorous, reproducible **simulation research baseline**. It is ready for **independent evaluation and targeted literature/power-up follow-ups**, but **not yet** ready for publication superiority claims, real-world deployment claims, or patentability claims until the powered multi-seed benchmark, EWMA fix, prior-art review, and real LLM validation are completed.
