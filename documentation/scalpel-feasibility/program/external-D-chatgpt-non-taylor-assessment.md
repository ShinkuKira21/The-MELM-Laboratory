# External Lane D — ChatGPT Independent Non-Taylor Scalpel Assessment (record)

**Provenance:** supplied by the owner to the Experiment Lead on 16 Nov 2026 after Lead reviews 01 and 02 were committed. Stored verbatim as a record; the Lead did not edit the content. Its own integrity statement says: no new experimental results, no verification of Worker B's artifacts, no authorization; the original ranking (§1–§5, §7–§8) was formed before Worker B's findings were supplied; §6 is post-review commentary written after seeing the Lead's summary of B.

**Lead note on independence:** §1–§5 are treated as independent of Workers A, B and C. §6 is not independent of B and is not counted as agreement with B. Nothing in this document is experimental evidence.

---

Status: Complete — independent preliminary feasibility assessment
Experimental baseline: 2936ced
Programme baseline: 0146291
Scope: Literature-informed analysis, no experiments performed.

The following assessment was developed independently of Worker B's findings. Its original candidate ranking was established before B's report became available.

## 1. Executive verdict
Recommendation: Continue non-Taylor research selectively, but prioritize executable structural decomposition over increasingly sophisticated neuron-importance scoring.

The three strongest directions identified were:
1. Causal circuit discovery: strongest for identifying connected functional pathways, but potentially computationally expensive and structurally inseparable.
2. Structured domain-conditioned pruning: strongest for producing physically executable subnetworks with measurable memory reductions.
3. Activation-based feature discovery with causal validation: strongest for inexpensive exploratory discovery, but insufficient by itself to establish independent execution.

Direct causal ablation was identified as a necessary validation instrument, not automatically the best discovery algorithm.

Central conclusion: Discovering domain-relevant components, proving their causal importance, extracting executable modules, and demonstrating VRAM savings are four separate scientific requirements. No existing evidence establishes that MELM can achieve all four.

## 2. Scientific comparison
| Approach | Scientific advantage | Primary limitation | MELM compatibility |
|---|---|---|---|
| Causal circuit discovery | Identifies causally relevant pathways | Shared residual-stream dependencies | Partial |
| Structured pruning | Produces compatible, smaller computation graphs | May discover generic redundancy rather than domain specialization | Strongest |
| Activation discovery | Identifies domain-associated representations relatively cheaply | Activation selectivity is not causal necessity | Partial |
| Direct ablation | Measures intervention effects rather than Taylor approximations | High cost and conditional interactions | Useful validation |
| Learned routing / MoE | Supports conditional computation | Typically requires training or architectural redesign | Architectural pivot |

Established: Published research supports circuit discovery, structured compression, and activation-based feature analysis as legitimate research methods.
Interpretation: None independently demonstrates that a pretrained dense transformer contains compact, self-sufficient subject modules.

## 3. Recommended experimental directions
These were prospective protocol sketches, not authorized experiments.

| Direction | Suggested provisional gate | Main falsifier |
|---|---|---|
| Causal circuits | Compact pathway retains ≥90% of baseline task metric | Requires most surrounding computation |
| Structured pruning | ≥95% baseline domain quality with ≥25% lower peak GPU memory | No advantage over generic pruning |
| Activation discovery | Domain features predict held-out causal effects better than matched controls | Selectivity fails causal validation |

These numerical gates were illustrative and not statistically powered or registered. They should not be adopted unchanged. No GPU-hour budget was assigned because the hardware, model, intervention schedule, and evaluation workload were not sufficiently specified. The reserved sequences 152–255 were explicitly excluded from exploratory work.

## 4. Compatibility with the original MELM hypothesis
Established: Structured pruning can remove computational structures from pretrained models. However, conventional compression does not demonstrate domain-specific extraction.
Interpretation: The strongest original-MELM candidate is domain-conditioned structured decomposition, provided it is compared against an equally compressed generic baseline.
Hypothesis: If different domains genuinely rely on sufficiently distinct, removable weight structures, domain-conditioned subnetworks could offer an advantage over generic compression.
Critical falsifier: If domain-specific subnetworks retain nearly all shared weights, or their union approaches the full model, the proposed modular memory advantage may disappear.
A smaller shared backbone with adapters or trained specialists could remain scientifically valuable, but should be identified as a different architectural proposition rather than evidence for pretrained-weight extraction.

## 5. Relevant scientific literature
| Research | Publication status | Relevance |
|---|---|---|
| Elhage et al., A Mathematical Framework for Transformer Circuits (2021) | Research publication, not peer-reviewed conference paper | Distributed transformer circuits |
| Conmy et al., Towards Automated Circuit Discovery for Mechanistic Interpretability (2023) | NeurIPS 2023 | Automated causal circuit discovery |
| Ashkboos et al., SliceGPT (2024) | ICLR 2024 | Structurally compatible model compression |
| Men et al., ShortGPT (2024/2025) | Findings of ACL 2025 | Transformer layer redundancy |
| Bricken et al., Towards Monosemanticity (2023) | Research report | Interpretable activation features |
| Gao et al., Scaling and Evaluating Sparse Autoencoders (2024) | Preprint | Sparse feature discovery |

These references support the feasibility of individual techniques, not the full MELM architecture.

## 6. Independent assessment in light of the Lead's new summary (post-review commentary)
Worker B's reported finding that stable domain-exclusive MLP material occupies roughly 1% of neurons is especially relevant. If prospectively replicated, it would strengthen the possibility that subject-specific computation consists of small modifications to a predominantly shared network. However, neuron counts do not directly establish byte savings, causal necessity, or the total memory required to execute the relevant computation.
Worker B's B3 layer-drop direction also aligns with my original preference for structural executability. Its value is that removing complete layers gives an unambiguous structural memory reduction, although domain-specific performance retention remains unproven.
I would therefore favor a low-cost structural feasibility test before a large measured-effect search, subject to the Lead's approval and a registered protocol.
This is not a retrospective claim that my assessment independently predicted B's numerical findings.

## 7. Fresh-data and architectural policy recommendations
| Open decision | Recommendation |
|---|---|
| Fresh-data policy | Prefer a new, disjoint document draw from pinned dataset revisions. Keep reserved sequences 152–255 sealed until a separately approved final validation protocol. |
| GGUF runtime patches | Permit in principle as a separately measured engineering condition, while retaining an unmodified-runtime baseline. No custom kernels remains the default. |
| Adapter/student training | Permit in principle for a clearly separated architectural fallback track, not as evidence of extraction from frozen pretrained weights. |
| Small-backbone hybrid | Count as a MELM-family architectural pivot only if the research definition is explicitly expanded. Do not count it as success of original Scalpel extraction. |

## 8. Final recommendation to the Experiment Lead
Decision recommended: CONDITIONAL CONTINUATION — STRUCTURAL FEASIBILITY FIRST.
The evidence does not currently justify a claim that MELM's original extraction hypothesis succeeds. It also does not justify declaring every non-Taylor extraction method impossible.
The defensible next milestone is a preregistered, budget-limited structural feasibility protocol that can distinguish: generic compression from genuine domain specialization; causal importance from executable separation; parameter reduction from measured peak VRAM savings; a shared-backbone architecture from the original independent-module objective.
A negative result should be accepted as a meaningful research outcome and may justify pivoting to the shared-foundation architecture.

Handoff integrity statement: This assessment contains no new experimental results, no independent verification of Worker B's artifacts, and no authorization to run experiments. Its original ranking was established before Worker B's findings were supplied. Section 6 is explicitly post-review commentary.
