# CPATV v0.2 — Mathematical Model

**Subsystem:** CPATV v0.2 — Correlated Evidence Intelligence

---

## 1. Evidence Dependency Graph

Define the directed acyclic evidence dependency graph:
$$G_E = (V_E, E_D)$$
where:
- $V_E$ is the set of registered `EvidenceRecord` nodes.
- $E_D$ is the set of documented `EvidenceDependencyEdge` relationships $(e_{\text{src}}, e_{\text{dst}}, \tau)$.

### Graph Invariants
- **Acyclicity**: For any $(e_{\text{src}}, e_{\text{dst}}, \tau) \in E_D$, $e_{\text{src}} \neq e_{\text{dst}}$ and $e_{\text{src}}$ is not reachable from $e_{\text{dst}}$ in $G_E$.
- **Referential Integrity**: Both $e_{\text{src}}$ and $e_{\text{dst}}$ must exist in $V_E$.
- **Idempotent Deduplication**: Duplicate edges with identical `(source_evidence_id, target_evidence_id, relation_type, provenance_record, timestamp_or_event_id)` are ignored deterministically.

---

## 2. Dependency Ancestry and Common Ancestry

Let $\mathcal{T}_{\text{dep}} = \{\text{DIRECTLY\_DERIVED\_FROM}, \text{REPRODUCED\_FROM}, \text{SUMMARIZED\_FROM}, \text{INHERITED\_FROM}\}$.

For any evidence item $e \in V_E$, the **documented dependency ancestry** $\operatorname{Anc}(e)$ is the reflexive transitive closure of $e$ along incoming edges in $\mathcal{T}_{\text{dep}}$:
$$\operatorname{Anc}(e) = \{e\} \cup \{ a \in V_E \mid a \rightsquigarrow_{\mathcal{T}_{\text{dep}}} e \}$$

For two evidence items $e_i, e_j \in V_E$, their **common ancestry** is:
$$C(e_i, e_j) = \operatorname{Anc}(e_i) \cap \operatorname{Anc}(e_j)$$
- If $C(e_i, e_j) \neq \emptyset$, then $e_i$ and $e_j$ have a documented shared dependency under $G_E$.
- Edges of type `INDEPENDENTLY_OBTAINED_FROM` (allowed only with explicit `provenance_record`) do not propagate ancestry.
- Edges of type `UNKNOWN_DEPENDENCY` are tracked separately in `unknown_dependency_ancestors(e)` and force a conservative `POSSIBLE_SHARED_ORIGIN` classification rather than independence.

---

## 3. Verifier Provenance Exclusion Rule

Let $\mathcal{A}_{\text{claim}}(c) = \bigcup_{e \in E(c)} \operatorname{Anc}(e)$ and $\mathcal{O}_{\text{claim}}(c) = \{ \text{origin\_id}(a) \mid a \in \mathcal{A}_{\text{claim}}(c) \}$.

For a candidate verifier $v$ with `origin_family` $o_v$ and optional evidence set $E(v)$:
1. If `not v.provenance_known`, $o_v$ is unknown, or any $e \in E(v)$ is unknown $\implies$ `PROVENANCE_UNKNOWN` (excluded).
2. Let $\mathcal{A}_v = \bigcup_{e \in E(v)} \operatorname{Anc}(e)$ and $\mathcal{O}_v = \{o_v\} \cup \{\text{origin\_id}(a) \mid a \in \mathcal{A}_v\}$.
   If $\mathcal{O}_v \cap \mathcal{O}_{\text{claim}}(c) \neq \emptyset$ or $\mathcal{A}_v \cap \mathcal{A}_{\text{claim}}(c) \neq \emptyset$ $\implies$ `PROVENANCE_OVERLAPPING` (excluded).
3. Otherwise $\implies$ `PROVENANCE_DISTINCT` (eligible for impact-weighted VOI scoring).

---

## 4. Explicit Mathematical Epistemic Caveats

1. $C(e_i, e_j) = \emptyset$ does **not** prove statistical independence.
2. Missing provenance does **not** prove independence.
3. Graph connectivity does **not** prove causal influence.
4. Shared evidence does **not** prove that the associated claims are false.
5. No uncalibrated probability is emitted for correlation strength.
