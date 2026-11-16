# Cross-Lane Synthesis 01 — Workers A, B, C and External Lane D

**Date:** 16 Nov 2026. **Author:** Experiment Lead. **Inputs:** findings-A (`research/taylor-analysis` @ `81696e2`), findings-B (`research/scalpel-alternatives` @ `5d8c75c`), findings-C (`research/architectural-fallbacks` @ `1c459d1`), external lane D (`external-D-chatgpt-non-taylor-assessment.md`), Lead reviews 01 and 02, and the frozen Step 0 record (`04`–`09`, baseline `2936ced`).

**What this document is.** An integration of four assessments and three experiments into one statement of what is established, what is interpretation, and what decision follows. It authorizes nothing. It changes no frozen record, threshold or stopping condition.

**How agreement is counted.** A, B and C were run with no access to each other. D's §1–§5 were written before D saw B; D's §6 was written after seeing the Lead's summary of B and is **not** counted as agreement. Agreement among lanes is convergence of reasoning on shared inputs (the same frozen record and literature), not independent experimental replication. The only experimental evidence in the programme is Step 0 v1–v3; everything else is analysis of those artifacts or literature.

## 1. What is established by experiment (Step 0 v1–v3, frozen)
| Claim | Status | Source |
|---|---|---|
| Taylor-scored per-layer top-fraction MLP sets differ across far domains (DSI 0.51–0.63) and are near-identical for the near pair (0.13) | measured, v1 | `05` |
| Score-selected sets beat random sets of equal size by 4–7 nats on every corpus | measured, v1 | `05`, `07` V3 |
| Domain-selected sets beat wiki-selected sets on their own domain at 25–50% (gains 0.08–0.24), but both are several nats above the unmasked baseline | measured, v1 | `05` |
| The Taylor scorer fails per-unit ordering of strong units (v1), signed group prediction (v2), and the unsigned group gate on wiki by 0.0013 (v3); the family is closed for this model | measured, three pre-registered gates | `05`, `07`, `09` |
| The unsigned score separates 64-unit MLP groups across rank bands by three orders of magnitude on all three corpora tested, prospectively on fresh groups and held-out sequences | measured, v3 (registered diagnostics) | `09` |
| The functional vocabulary control (C2) has never run; the only vocabulary evidence is set-membership (C1: real-vs-shuffled overlap 0.40–0.51 of ceiling) and layer spread (C3) | absence | `07` |
| Nothing has been measured about executable modularity, load/evict, or VRAM | absence | all lanes agree |

## 2. Where the four lanes converge (reasoning, not replication)
1. **Four separate requirements.** B names them Q1–Q4 (discovery, causal validity, executable modularity, VRAM savings); D states the same four independently in its §1; C's goal grid (G1–G4) maps onto them; A's "what this does not show" lists the same gaps. Step 0 reached only Q1 and the gating of one scorer. *Lead: accepted as the programme's frame from here on.*
2. **Importance ranking does not establish feasibility.** A (the score resolves only large ratios), B (ranking is a Q1 property), D (direct ablation is a validation instrument, not a discovery algorithm). *Lead: accepted.*
3. **Structural, executable granularity first.** D's independent ranking puts structured domain-conditioned pruning first; B's ordering puts the layer-drop map (B3) first as the cheap falsifier and the only granularity with guaranteed byte savings; C's residency arithmetic says a dense model has no residency benefit below whole-layer granularity unless separable components exist. Three lanes reach this from different directions. *Lead: this is the strongest convergence and the basis of the proposed next milestone.*
4. **A generic-compression control is mandatory.** D's critical falsifier ("domain subnetworks retain nearly all shared weights, or their union approaches the full model") and B's random-set and shuffled-text controls and D's "compare against an equally compressed generic baseline" all require that domain selection be shown to beat domain-agnostic selection at equal size. *Lead: accepted as a required control in any protocol.*
5. **Any gate must test decisions at the boundary with a powered sample.** A's finding (chance ordering below a 1.1× score ratio, selection boundary sits below 2×), B's pilot-then-fix-n design, and v3's own lesson (threshold at the resolution limit). *Lead: accepted as a protocol rule.*
6. **A shared-backbone hybrid is a different proposition from extraction.** C (§4.5 and its third owner question), D (§4 and §7), B (§2.3: "a hybrid shared-foundation design, not extraction"). *Lead: accepted; the owner decides whether it is within MELM's intent.*

## 3. Where the lanes diverge or add something the others lack
- **A vs the Lead's own records.** A shows true 64-unit group effects are near-additive within wide intervals and that the v2 "interaction ratio" was mostly per-unit first-order error. The Lead's wording in `07`/`09` ("strongly non-additive") and C's citation of it are corrected in review 01. Additivity itself is a hypothesis, not established (A says so; B treats it as such).
- **B's exclusivity finding (post hoc).** Stably domain-exclusive MLP neurons at 0.8B are about 0.1–0.9% (4–5 MiB bf16) and no layer belongs to a domain (per-layer score mass max/min ≤ 1.10). No other lane had this. D's §6 reads it as pointing to "small modifications of a predominantly shared network", which is also B's reading, but D saw B first, so this is one observation with two readings, not two observations. *Lead: the single most consequential number in the programme and the cheapest to make confirmatory; it must be re-measured on fresh data before it is cited.*
- **B's equivalence argument.** Mean-ablation of MLP neurons equals physical removal plus a per-layer constant (verified by the Lead from the Masker code; a numerical CPU check is still owed). This reframes Q3 for MLP sets as engineering and moves the burden to Q4 (the resident trunk: tied embedding 34% of the model, attention, norms). No other lane had this.
- **C's arithmetic on residency.** Per-token weight streaming is ruled out for decode on this machine; a fixed layer split is the control any modular scheme must beat at equal VRAM. D's §3 structured-pruning gate ("≥25% lower peak GPU memory") is the same requirement stated as a gate. B's protocols give VRAM only arithmetically; C says it must be measured. *Lead: any Q4 claim requires a measured peak-VRAM comparison against a fixed-split control, not arithmetic.*
- **Cost.** B is the only lane that costed its protocols (B3 ≈ 9 GPU-h, B2 ≈ 13, B1 ≈ 45). D assigned no budget. C costed its own fallbacks (R1 ≈ 2–3, X1 ≈ 1.5–2, D1a ≈ 2–3). The Lead's review 02 challenges B1 as disproportionate; D's preference for a low-cost structural test first agrees.
- **Circuit discovery.** D ranks causal circuit discovery first for identifying pathways but flags structural inseparability; B excludes ACDC-style edge discovery for domain-scale work on cost and because edges are not loadable weights. *Lead: sides with B for this programme's objective (loadable modules), while noting D's point that circuits are the right tool if the question were "what computes X", which it is not.*

## 4. What is interpretation and must stay labelled
- That the ~1% exclusivity figure transfers to causal effect, bytes, or 27B.
- That near-additivity holds at the scales a module would use.
- That layer-level domain structure does not exist (B's post-hoc prior; untested).
- That co-activation clusters are session-stable (B2's central question; untested).
- Every literature claim in A, B, C and D: abstract-level or from memory unless the lane says otherwise; nothing replicated on a hybrid gated-linear-attention model.
- Every cost figure: estimates from measured 0.8B rates; v2 and v3 ran 10–15% over estimate.

## 5. Proposed next research decision (for the owner; nothing authorized here)
**Milestone: a pre-registered, budget-limited structural feasibility protocol at 0.8B ("Step 0.5"), structural first, before any measured-effect search.** Composition, in order, each with its own stop rule:

| Part | What | Why it is first | Cost (est.) | Needs |
|---|---|---|---|---|
| S0 | CPU numerical check that masked = removed-plus-bias (B §3.1) on a few sets from v1 | zero GPU; if it fails, Q3 reframing is void | 0 GPU-h | nothing |
| S1 | Confirmatory re-measurement of domain exclusivity and per-layer mass with the `act` score on **fresh** sequences, with pre-set thresholds | makes the programme's most consequential number confirmatory instead of post hoc | ≈ 0.5 GPU-h (forwards only) | fresh-data decision |
| S2 | Layer and sub-layer drop map with domain-conditioned greedy elimination (B3), gates: double dissociation, random-set, shuffled-text, boundary replication, **plus** an equal-byte generic-pruning control (D's falsifier) and a **measured peak-VRAM** comparison against a fixed layer split (C's control) | only granularity with guaranteed savings; cheapest falsifier; three lanes converge on it | ≈ 9–11 GPU-h | fresh-data decision; owner approval |
| S3 (conditional) | Co-activation partition with session-stability gate (B2), only if S2 does not close the layer level and S1 confirms exclusive material exists | the only test of session stability, which C's arithmetic makes decisive for residency | ≈ 13 GPU-h | separate approval after S2 |
| — | B1 (measured-effect block selection, ≈ 45 GPU-h) | not proposed at this stage | — | — |

Stop rules carry across parts: S1 failing to replicate (exclusive material above the pre-set bound) changes S2's interpretation but does not stop it; S2 failing all gates closes the layer level for this model and routes the programme to the shared-foundation question; S2 passing on quality but failing the VRAM control is reported as "parameter reduction without memory benefit", a distinct negative.

A negative outcome at every part is a meaningful result (D §8; the owner's standing instruction): it would mean that at 0.8B no domain-conditioned structure exists at any granularity cheap enough to matter, and the defensible MELM path is the shared-foundation architecture, which is then a separate research definition.

The protocol document itself (gates with power estimates, controls, sequence plan, freeze, stopping conditions) would be written as `10-step0.5-structural-protocol.md` only after the decisions below, and would need the owner's approval before any GPU time, as every protocol so far has.

## 6. Decisions requested from the owner
1. **Fresh-data policy.** The Lead recommends D's and B's option: a new, disjoint document draw from the pinned dataset revisions (excluding every document in the existing manifests), as a CPU data-preparation step under its own freeze; keep `eval[152:256]` sealed for a final confirmatory protocol. This is a data change and needs approval.
2. **Approve writing the Step 0.5 protocol** (document only, no GPU) along the lines of §5.
3. **Worker C's three questions** (D's recommendations in its §7 are reasonable and the Lead would adopt them unless the owner rules otherwise): runtime patches permitted as a separately measured condition with an unmodified baseline; adapter/student training permitted in principle only on a clearly separated fallback track; a small-backbone hybrid counts as MELM only if the research definition is explicitly expanded, never as success of extraction.
4. **Worker sessions.** A, B and C are complete and idle. The Lead proposes archiving none yet (their context may be needed for follow-up questions during protocol writing) and starting no new lane.

## 7. Branch state at synthesis
| Branch | Commit | Frozen-record diffs vs `2936ced` |
|---|---|---|
| `wf-1-fable-scapel` (Lead) | this commit | 0 |
| `research/taylor-analysis` | `81696e2` | 0 |
| `research/scalpel-alternatives` | `5d8c75c` | 0 |
| `research/architectural-fallbacks` | `1c459d1` | 0 |

Nothing merged. Worker findings remain on their branches; the Lead's reviews and this synthesis are the integration artifacts.
