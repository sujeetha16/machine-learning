# CIRCUIT-MAS

**Causal Information-Flow Risk Control for Multi-Agent AI Systems**

*A Dynamic, Dependence-Aware Framework for Preventing Error Propagation Through Adaptive Communication and Verification Control.*

## Overview

CIRCUIT-MAS is a modular, reproducible Python research framework for studying how incorrect information propagates through communicating AI agents and how targeted, dependence-aware communication interventions can reduce downstream decision errors under resource constraints.

## Key Design Principles

1. **Strict Ground-Truth Isolation (No Data Leakage):** Controllers receive only `AgentObservation` records containing observable message metadata (message/claim/source-family IDs, sender/receiver, step, verification status, parent lineage). `ground_truth_correct` is stored separately in `GroundTruthRecord` and accessible only to the simulator and evaluation module.
2. **Paired Counterfactual Seeding:** Independent `numpy.random.SeedSequence` streams (`sources`, `errors`, `topology`, `interventions`) ensure Scenario A (allow) and Scenario B (intervene) share identical initial conditions and exogenous randomness.
3. **Dependence-Aware Modelling:** Supports independent, shared-source, cascading, dynamic-reliability, and adversarial error mechanisms.
4. **Reproducible Experiments:** All simulations and baselines are configured via YAML files in `configs/`.

## Project Structure

```text
CIRCUIT-MAS/
├── README.md
├── requirements.txt
├── DEVELOPMENT_LOG.md
├── configs/
│   ├── default_sim.yaml
│   ├── exp001_single_injection.yaml
│   └── baselines.yaml
├── research/
│   ├── problem_statement.md
│   ├── literature_review.md
│   ├── novelty_analysis.md
│   └── mathematical_formulation.md
├── utils/
│   ├── __init__.py
│   ├── config.py
│   └── seeding.py
├── simulator/
│   ├── __init__.py
│   ├── types.py
│   ├── agent.py
│   ├── graph_generator.py
│   ├── source_generator.py
│   ├── error_model.py
│   ├── propagation_engine.py
│   └── intervention_engine.py
├── models/
│   ├── __init__.py
│   ├── calibration.py
│   ├── risk_estimator.py
│   └── graph_model.py
├── controller/
│   ├── __init__.py
│   ├── base.py
│   ├── baselines.py
│   ├── greedy_controller.py
│   └── optimization_controller.py
├── experiments/
│   ├── __init__.py
│   ├── evaluate.py
│   ├── run_simulation.py
│   ├── run_baselines.py
│   └── run_ablation.py
├── datasets/
├── results/
└── tests/
    ├── test_provenance.py
    ├── test_leakage_isolation.py
    ├── test_interventions.py
    ├── test_models_and_controllers.py
    └── test_exp001_reproducibility.py
```

## Quick Start

From inside `CIRCUIT-MAS/`:

```bash
pip install -r requirements.txt
pytest
python -m experiments.run_simulation --config configs/exp001_single_injection.yaml
python -m experiments.run_baselines --config configs/baselines.yaml
python -m experiments.run_ablation --config configs/baselines.yaml
```

## Status & Research Integrity

This implementation establishes the controlled simulation environment, paired-seed counterfactual intervention engine, Experiment 001 baseline, dependence-aware probabilistic risk estimator, graph-feature risk model, adaptive greedy controller, resource-constrained optimizer, baseline comparisons, and ablation runner. All research hypotheses remain subject to empirical validation and prior-art review before any novelty or patentability claims are made.
