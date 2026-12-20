# Problem Statement — CIRCUIT-MAS

## Background

Multi-agent AI systems coordinate specialized agents (planners, researchers, analysts, verifiers, executors) by passing claims, evidence references, and intermediate conclusions over directed communication channels. In practice, agent errors are **not statistically independent**:

1. Agents may query the same unreliable evidence source (**shared-source correlation**).
2. Downstream agents may copy or paraphrase upstream errors (**cascading propagation**).
3. Verifiers may misinterpret agreement between correlated agents as independent confirmation (**false consensus**).

## Central Research Question

> Can a learning-based controller identify and intervene on high-risk information pathways in a changing multi-agent communication network, reducing downstream decision errors while respecting communication, verification, computational, and latency budgets?

## Research Hypothesis (Unverified)

We hypothesize that a controller which:
1. tracks claim-level **information provenance**,
2. estimates **dependence-aware error probabilities** (accounting for shared sources and influence history),
3. predicts the **downstream risk** of candidate communication edges, and
4. selects targeted **causal interventions** ($e^* = \arg\max_e [\hat{\Delta}_e - \lambda \cdot \text{Cost}(e)]$)

will achieve a better reliability–cost trade-off than static thresholds, majority voting, random blocking, or indiscriminate verification.

## Scope & Non-Claims

- Initial validation uses a controlled stochastic simulator with six agents before integrating LLM agents.
- Ground-truth correctness labels are strictly hidden from controllers during execution.
- This document does **not** assert that the proposed mechanism is proven novel or patentable; empirical testing and formal prior-art analysis are required.
