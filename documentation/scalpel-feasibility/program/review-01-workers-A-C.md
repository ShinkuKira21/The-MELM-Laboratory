# Lead Review 01 — Worker A (Taylor analysis) and Worker C (architectural fallbacks)

**Date:** 16 Nov 2026. **Reviewed:** `research/taylor-analysis` @ `81696e2` (findings-A), `research/architectural-fallbacks` @ `1c459d1` (findings-C). Neither branch is merged; this review is the Lead's own commit on the coordination branch. Worker B remains idle and has not been shown either report.

## Worker A — verdict: accepted, with limitations as stated
**Scope check.** Stayed in scope: CPU only, no scorer variants, no re-gating, no reserved sequences, no Worker B material. Four files added, nothing frozen touched.

**Verification.** The Lead independently recomputed four load-bearing numbers from the raw artifacts and all four match exactly: v3 groups with negative signed first-order sum 66 of 144 and negative true effect 4 of 144; wiki per-unit misordered pairs 4,829 (vs signed truth) → 1,319 (vs |truth|), 64 negative-effect units; wiki top-band additivity 64 × mean single 0.178 vs mean group 0.213. Worker A's script also reproduces every registered v2/v3 statistic before analysing.

**Conclusions the Lead accepts as supported by the artifacts** (all post hoc, as labelled):
1. The first-order term is wrong about individual strong units in a corpus-specific way: on python/biomed the top band is last-layer neurons whose first-order sign flips across sequences and averages near zero while the true effect is consistently positive; on wiki the term is accurate but ~40% of the strongest units *reduce* loss when ablated.
2. Signed first-order sums cancel within groups (80–99% of mass), while true group effects are positive in 140/144 (v3) and 77/80 (v2). True single-unit effects add up to within sampling error at 64 units; the v2 "interaction ratio" was mostly per-unit first-order error, not unit interaction. **This corrects the Lead's own wording in `07`/`09` ("strongly non-additive"), which should be read as "the first-order sum is far from the true group effect".**
3. The unsigned score resolves only large score ratios (chance below ~1.1×, reliable above 2×); the v3 within-band design therefore measured mostly band separation, and the method's actual selection boundary (top 25% per layer) sits where score ratios are below 2×, so 80% of a kept set is chosen in the unresolved regime.

**Challenges and caveats the Lead adds.**
- Within-band Spearman has SE ≈ 0.38 at n = 8; A says so. The "chance below 1.1×" statement is the robust version and the Lead relies on that, not on per-band values.
- The additivity claim is "not rejected within wide intervals", not "shown"; A is explicit, and the Lead will not cite it as established additivity.
- The curvature explanation for last-layer units and the pooled-reference-mean explanation for wiki's loss-reducing units are untested hypotheses and stay so.
- Literature: two foundational papers read in text; the rest abstract-level or from memory. Good enough for context, not for citation in a protocol without checking.
- Nothing in A reopens Taylor. A's finding 3 does, however, bear on **any** scorer validated by band-stratified group tests: a v4 gate must test ordering at the score ratios the selection actually decides on, or it will measure band separation again.

## Worker C — verdict: accepted as a design-space map; experiments are proposals only
**Scope check.** Stayed in scope: literature and arithmetic, no runs, no discovery design (three places explicitly stop at the Worker B boundary), no reserved sequences, no other worker material.

**Verification.** The Lead checked labelling discipline, the boundary with Worker B, and the arithmetic structure of the residency argument (per-token streaming cost ∝ fraction offloaded × model size per decode step; fixed split dominates unless transfer > ~40 GB/s). The Lead did not verify the `Qwen3.8-27B` shapes (C flags them as from mirrors), the 2026 sources, or figures marked "from memory".

**One cross-lane correction.** C cites `07`/`09` for "effects are strongly non-additive" (§3.1 table). Per Worker A's accepted finding 2, true effects are near-additive at 64 units; it is the first-order prediction that is off. This does not change C's conclusions (which never depend on additivity) but the sentence should not propagate.

**Conclusions the Lead accepts.**
1. No fallback keeps 27B-level capability (G3) resident in less VRAM for free; every pathway trades VRAM for throughput, breadth, or training.
2. Dense-model module caching (the delivery mechanism closest to MELM's original picture) depends entirely on separable components existing — Worker B's question. Without them, residency gains below whole-layer granularity do not exist in a dense model.
3. The small-backbone + loadable adapters + escalation hybrid meets the module-size (128 MB–2 GB) and selective-loading goals by established means but abandons extraction from the 27B model; whether that is "MELM" is the owner's decision.
4. Per-token streaming for decode is ruled out by arithmetic on this machine; a fixed layer split is the control any modular scheme must beat at equal VRAM.

**Challenges.** C's proposed thresholds (0.10 nats, 80% union, 25% of gap, 3 tok/s) are unpowered; C says so. X1 and H1 would use already-consumed sequences and cannot be gates as written. C's three owner questions (runtime patches vs "no custom kernels"; training in principle; hybrid within MELM's intent) are the real blockers and the Lead forwards them unchanged.

## Integration status
- Nothing merged. Findings remain on their branches; this review is the only integration artifact.
- `07` and `09` are frozen records and are not edited; the non-additivity wording is corrected here and will be corrected in any future protocol that cites it.
- Worker B is not activated and has seen nothing from A or C. If activated, the Lead proposes giving B only A's finding 3 (gate design must test the decision-relevant score ratios) and C's §4.4 residency arithmetic (what a discovered component must deliver), both as short Lead-written notes, not the reports.

## Owner decisions requested before any next action
1. Does "no custom kernels" also forbid patches to the GGUF runtime (hot/cold engines, adapter application on Gated DeltaNet layers)?
2. Is adapter or student training permitted in principle, pending per-experiment approval?
3. Is a small-backbone hybrid (no extraction from the 27B model) within MELM's intent, or is extraction the point?
4. Activate Worker B now, with the two Lead-written notes above, or wait?

No experiment is proposed in this review. The cheapest no-training measurements C identifies (R1 residency baseline ~2–3 GPU-h; X1 per-token FFN sparsity ~1.5–2 GPU-h) would each need a pre-registered protocol document and the owner's approval before any GPU time.
