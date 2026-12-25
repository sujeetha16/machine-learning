# CPATV v0.2 — Limitations and Non-Claims

**Subsystem:** CPATV v0.2 — Correlated Evidence Intelligence

---

## 1. Epistemic and Statistical Limitations
1. **Not a Proof of Statistical Independence**: `NO_SHARED_ORIGIN_OBSERVED` and `PROVENANCE_DISTINCT` reflect only the absence of recorded shared ancestors in $G_E$ and `ProvenanceGraph`. Unrecorded common causes (e.g., shared LLM pretraining data or undisclosed news syndication) cannot be ruled out.
2. **Not a Truth or Hallucination Detector**: Shared provenance does not imply a claim is false, and provenance-distinct verification does not guarantee factual truth.
3. **No Uncalibrated Correlation Probabilities**: v0.2 intentionally avoids emitting uncalibrated numerical correlation probabilities; it outputs discrete conservative classifications and explicit dependency paths.

## 2. Engineering & Operational Limitations
1. **Explicit Dependency Graph Input**: Indirect dependencies beyond `origin_id` and normalized `content_summary` matching require explicit `EvidenceDependencyEdge` records; v0.2 does not run NLP/embedding similarity or live web crawling to infer hidden syndication automatically.
2. **Single-Process In-Memory State**: `EvidenceDependencyGraph` and `ProvenanceGraph` are in-memory and not thread-safe under concurrent mutation without external locking.
3. **No Live External LLM Calls**: External provider adapters remain gated behind `OptInExternalProviderStub`.
4. **No Empirical Simulation Claims**: Only unit and integration software tests were executed in this sprint; no multi-agent simulation benchmark or superiority claim is made.
