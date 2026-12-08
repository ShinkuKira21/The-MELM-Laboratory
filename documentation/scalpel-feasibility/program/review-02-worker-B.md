# Lead Review 02 — Worker B (non-Taylor Scalpel alternatives)

**Date:** 16 Nov 2026. **Reviewed:** `research/scalpel-alternatives` @ `5d8c75c` (findings-B; post-hoc script at `a51abce`). Not merged. Worker B saw only its handoff with the two labelled post-hoc Lead notes; it did not see Worker A's or C's reports or the external assessment (which the Lead has also not yet seen).

## Scope and integrity check
- In scope: research and feasibility only; no GPU, training or pruning; frozen paths show zero diffs against `2936ced`; reserved `eval[152:256]` not read (B's script reads score tensors and validation JSONs only, no token data); no other branches read.
- Independence preserved: B's branch contains its handoff and the A/B task briefs, not A's or C's findings or review 01.
- Four-question discipline (discovery / causal validity / executable modularity / VRAM) is kept throughout, with each protocol stating which questions a pass does and does not answer. B states plainly that ranking quality is a Q1 property and that no result in the record touches Q3 or Q4.

## Verification by the Lead
- Recomputed from the raw artifacts: `act`-score DSI python–biomed 0.514 (B: 0.51), python–javascript 0.217 (B: 0.22), within-python split-half Jaccard 0.905 (B: 0.91–0.97); biomed exclusive units 808 (B: 808). All match.
- The "mean-ablation ≡ physical removal plus a per-layer constant" claim: confirmed by reading `common.Masker`. The forward pre-hook on `down_proj` replaces masked inputs with a fixed mean vector, so the masked columns contribute `W_down[:, M]·μ_M`, a constant. Deleting the masked gate/up rows and down columns and adding that constant as a bias is numerically equivalent. B correctly asks for a CPU equivalence test before any claim is made on it.
- Not verified: literature (abstract level, as B states); the 1.2 GB co-occurrence storage figure; cost estimates beyond checking they use the recorded rates.

## Conclusions the Lead accepts
1. The record answers only discovery (Q1) and the gating of one scorer. Nothing in v1–v3 bears on executable modularity or VRAM.
2. **The strongest single caution in the programme so far** (post hoc, descriptive): with the non-Taylor `act` score, stably domain-exclusive MLP material at 0.8B is about 0.1–0.9% of neurons, 4–5 MiB bf16, against a module target of 128 MB–2 GB; per-layer score mass is nearly identical across corpora (max/min ≤ 1.10). Domains choose different units *within* layers; no layer belongs to a domain. If this survives a confirmatory test on fresh data it means a "domain module" can only be "a small exclusive part plus a large shared core", which is hypothesis C of `02` (shared foundation), not extraction.
3. Executable modularity for MLP-neuron sets is an engineering matter once the equivalence is confirmed; the burden moves to Q4 (the trunk: tied embedding 34% of the model, attention, norms, residual stream stay resident) and to session stability of membership.
4. The three candidates are genuinely non-Taylor, and their gates test paired decisions on fresh sequences with a pilot-fixed n and a cap, which answers A's finding 3 and v3's resolution-limit lesson.

## Challenges the Lead raises
- **B1 cost (~45 GPU-h) is out of proportion** to what a pass would establish (Q1/Q2 at 0.8B, still "between two broken models" as B says of v1). It should not be run before B3 and B2, and probably not at all unless B2 shows session-stable structure. B's own ordering agrees.
- **B2's stability thresholds (≤ 20% out-of-set mass, Jaccard ≤ 0.6) are judgement values** with no data behind them; B says so. They need a justification or a pilot before pre-registration, not just a label.
- **B3 is pre-expected to fail by B's own post-hoc prior**, which is fine for a falsifier, but a failure at 0.8B says little about 27B layer structure; the report acknowledges this.
- **The `act` proposer is unvalidated.** B uses it only to fix partitions, which is acceptable, but a partition fixed by an unvalidated score can bias what greedy construction can find. B1's G4 boundary test partly controls for this; B2 does not depend on it.
- **Fresh-data requirement.** Every gate needs sequences no method has seen. B proposes a new document draw (a data change needing approval) or release of the reserved pool. This is an owner decision and gates nothing until made.
- A cross-lane point B could not know: Worker C's residency arithmetic and B's exclusivity finding together imply that even a perfect Q1/Q2 pass at 0.8B leaves Q4 answered only by whole-layer drops (B3) or by a hybrid shared-foundation design. The synthesis will carry this.

## Integration status
Nothing merged. Worker B's three protocols are proposals; none is authorized. The Lead now holds reviews of A, B and C and will write the cross-lane synthesis once the owner shares the external non-Taylor assessment.

## Owner inputs needed for the synthesis and after
1. The external non-Taylor assessment (not yet seen by the Lead).
2. Fresh-data policy: new document draw from the pinned dataset revisions, or release of `eval[152:256]`, or both (B suggests keeping the reserved pool as a final confirmatory set).
3. Worker C's three architectural questions, still open: runtime patches vs "no custom kernels"; adapter/student training in principle; whether a small-backbone hybrid counts as MELM.
