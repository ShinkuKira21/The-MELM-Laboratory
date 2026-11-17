# 11 — Step 0.5 Structural Feasibility Protocol (revision 2)

**Status:** protocol document, revised 17 Nov 2026 under the owner's documentation-revision-only authorization. **Nothing here has been executed. Gates are not frozen. No fresh data has been drawn, no confirmation sequence read, no GPU time allocated.** Execution of any part needs separate written approval. Acceptance criteria may not be adjusted after any part has read `f_conf`.

**Revision 2 change log** (owner review of 16 Nov, items 1–7 and policy decisions): S0 now checks intermediate tensors and separates MLP from mixer claims (§3 S0); the greedy refresh is specified and validated against an exhaustive control (S2.2, new S2.2v); a primary hypothesis family with Holm correction, group-level (document) bootstrap and a design-effect power rule replace the per-gate rules (§2); the S2.1 stop now needs both rank and magnitude agreement (S2.1); memory reporting lists allocated, reserved, resident weights, cache/state, latency and throughput (S2.4); the unpowered-gate rules are reconciled (§2); G4's bound directions are stated and a practical-quality and memory-savings assessment is added (S2.3, S2.5). Policy decisions recorded in §0.1. Budget recalculated in §4 (10% budget dropped; validation control added).

**Basis:** cross-lane synthesis `program/synthesis-01-lanes-A-B-C-D.md` (commit `147feef`), the frozen Step 0 record (`04`–`09`, baseline `2936ced`), Worker B's protocol sketches, Worker C's residency arithmetic, Worker A's gate-design finding, external lane D's generic-compression falsifier.

**Model and scale:** `Qwen/Qwen3.5-0.8B` at the pinned revision, fp32 weights, 24 layers (6 full-attention at layers 3, 7, 11, 15, 19, 23; 18 gated linear-attention), 3,584 MLP neurons per layer. Byte accounting is bf16 (deployable storage); fp32 is double. Nothing here is evidence about `Qwen3.8-27B`.

---

## 0. The four requirements and what each part can answer
| | Q1 Discovery | Q2 Causal validity | Q3 Executable modularity | Q4 Measured VRAM / throughput |
|---|---|---|---|---|
| S0 equivalence check | — | — | **yes** (MLP: masked = removed; mixers: separate, descriptive) | — |
| S1 exclusivity confirmation | yes (confirmatory) | — | — | arithmetic only |
| S2 layer-drop map | yes | yes (with controls) | yes (sub-block removal) | **yes, measured on the pruned model** |
| S3 co-activation stability (conditional) | yes | yes | stability half | arithmetic only |

**Extraction vs shared foundation.** Every result is reported in one of two columns and never moved: *extraction evidence* (a domain-conditioned structure from the frozen weights, without training, beats an equal-size generic structure on its own domain on fresh data, with the saving measured) or *shared-foundation evidence* (domain material exists but is small relative to a shared core, or savings exist only for generic compression; supports hypothesis C of `02`, a different research definition, never represented as extraction success).

### 0.1 Owner policy decisions recorded (16 Nov 2026)
- In-memory pruned copies are permitted in principle; the original pretrained weights are neither modified nor saved; fingerprint checked before and after every stage.
- Next-token loss is the primary quality metric for Step 0.5; it is not proof of downstream capability.
- The 2% scientific margin is provisional and is accompanied by an independent practical-quality assessment (S2.5).
- S1 keeps its provisional bounds; S3 stability thresholds are pilot-fixed on `f_dev` before `f_conf` is read.
- Byte budgets are 20% and 30% of non-embedding bytes; the 10% budget is dropped.
- Q4 is measured on the actually executed pruned model, not inferred from masking.
- The deduplication window and stream window in `10` need justification before data-draw approval (given in `10` rev 2: window justified; stream extension withdrawn as unnecessary).

---

## 1. Primary hypotheses and falsifiers
| | Hypothesis | Falsifier (on `f_conf`, fresh) |
|---|---|---|
| H0 (S0) | Mean-ablating MLP neurons equals deleting their weights plus a per-layer bias, at the sub-block output, the residual stream and the logits. | Any checked tensor exceeds its tolerance. |
| H1 (S1) | Domain-exclusive MLP material is small (below bound for every domain) and no layer's score mass belongs to one domain. | Any domain exceeds the bound or any layer exceeds the mass-ratio bound. Both directions reported. |
| **H2 (S2, primary family)** | At equal byte budget, the drop set chosen on domain d harms d less than the drop set chosen on mixed generic data. | No domain's Holm-adjusted G1 test is significant at either budget. |
| H3 (S2, secondary) | Domain drop sets double-dissociate across far pairs and beat random and shuffled-text sets. | As in S2.3. |
| H4 (S2, Q4) | The pruned domain model reduces measured resident and peak memory and beats a fixed layer split at equal resident memory on throughput. | As in S2.4. |
| H5 (S3, conditional) | Domain cluster sets are session-stable and domain-different. | Pilot-fixed bounds in S3. |

---

## 2. Common rules (all parts)

**Data.** Discovery, pilots and every choice use `f_dev` (and `f_shuf`). Gates use `f_conf` only, read once, after `gates.frozen.json` (thresholds, n, contrasts, set identities, hypothesis families, correction procedure) is hashed into `freeze.json`. `eval[152:256]` stays sealed. The only original data used is `score_0[:4]` for the zero-GPU S0.

**Metrics.** Primary: per-sequence mean next-token cross-entropy (nats). Secondary (reported): top-1 next-token accuracy; perplexity ratio to the full model.

**Dependence structure.** Sequences within a partition come from document groups (a repository, article, abstract or problem); `10` rev 2 records a group id per sequence. All resampling is a **cluster bootstrap by document group** (10,000 resamples, seeded), so sequences from one group are never treated as independent. The pilot estimates the intra-group correlation ρ of the paired difference and the mean group size m̄ on `f_dev`; the design effect DE = 1 + (m̄ − 1)ρ enters the power rule.

**Gate statistic.** For every gate, the paired per-sequence difference between two configurations on the same sequences, summarised by its mean and a one-sided 95% **cluster-bootstrap** lower bound (upper bound where the direction is reversed, stated per gate). Ratio gates use the ratio of means with its cluster-bootstrap bound.

**Hypothesis families and multiplicity.**
- *Primary family (decides extraction):* G1 across 3 domains × 2 budgets = 6 one-sided tests. Holm–Bonferroni at family α = 0.05. **H2 holds if, at the same budget, at least two domains have Holm-adjusted significant G1 with lower bound > δ_d.** Significance is read from the bootstrap p-value of the paired difference against δ_d.
- *Secondary families, each Holm-corrected within itself, none decides extraction alone:* G2 (6 ordered far-pair contrasts per budget), G3 (one test per domain and budget, the minimum over the 5 random sets, which is conservative), G4 (one ratio per domain and budget).
- *Boundary replication G5:* decisions are correlated (adjacent greedy steps share context and sequences), so no binomial test. Statistic: the number of agreeing pairs out of 16 per domain, with a cluster-bootstrap 95% lower bound on the agreement **rate** obtained by resampling document groups and recomputing all 16 paired signs. Pass when the lower bound exceeds 0.5. Reported per domain, not Holm-corrected (descriptive of selection reliability, not an extraction claim).
- Descriptive quantities (G6, S2.5, S2.4 tables) carry intervals, no tests.

**Power and sample size (pilot-fixed, with design effect).** On `f_dev`, each gate's contrast is measured on 64 sequences to estimate σ (SD of the paired difference), ρ and m̄. Minimum detectable difference at α = 0.05 one-sided (Holm's smallest adjusted level α/6 for the primary family, i.e. z ≈ 2.39 + 0.84 for 80% power → 3.23 σ √DE / √n; secondary families use their own family size) must be ≤ δ. n is the smallest of {96, 128, 192} that satisfies it; the same n is used for all gates on `f_conf` (the largest required). **Unpowered rule (reconciled):** if a primary-family test (G1) for a domain is unpowered at n = 192, that domain's G1 is marked *not tested* and S2 continues for the others; if G1 is unpowered for all three domains, S2 stops before `f_conf` is read. A secondary or descriptive gate that is unpowered is reported as *unpowered*, draws no decision, and does not stop anything. `f_conf` is read exactly once, for every powered gate together.

**Margins δ.** δ_d = 0.02 × domain d's unmasked baseline loss on `f_dev` (provisional; S2.5 assesses practical meaning separately). Ratio gate margins: 0.90 and 0.98 (from `06` C2). Memory: 20% of accounted bytes.

**Controls, always at equal byte budget and equal component-type counts:** (a) generic set from a mixed stream (equal quarters python/biomed/maths/wiki of `f_dev`); (b) 5 random sets; (c) shuffled-text set from `f_shuf` of the domain, same greedy procedure; (d) for Q4, a fixed layer split of the full model with the same resident weight bytes on the GPU.

**Precision.** fp32 for any contrast whose pilot mean or σ is below 0.05 nats; bf16 autocast otherwise.

**Integrity.** As v1–v3: frozen config/code hashes, weight fingerprint before and after every stage, atomic per-measurement checkpoints, host driver with resume, `progress.jsonl`. Stored weights never modified or saved. Pruned copies built in memory only; their construction is an S0-checked artifact; the pruned component list is hashed.

**Budgets and stopping.** Each part has a cap; exceeding it by more than 25% stops the part for review.

---

## 3. Parts

### S0 — Numerical equivalence check (zero GPU)
**S0a, MLP (gated claim).** CPU, fp32, layers 0, 11, 23, 4 sequences from `score_0[:4]`, a fixed random 50% of the layer's neurons. Condition M: `Masker` mean-ablation. Condition R: in-memory copy of that layer with the masked gate/up rows and down columns deleted and bias `W_down[:, M]·μ_M` added. Compared tensors, each with its own tolerance (max relative error, denominators floored at 1e-6):
| Tensor | Tolerance |
|---|---|
| MLP sub-block output (`down_proj` output) at the modified layer | 1e-5 |
| residual stream after the modified layer | 1e-5 |
| residual stream at the final layer | 1e-4 |
| logits | 1e-4 |
| per-sequence loss | 1e-5 nats |
Also run with two layers modified at once (0 and 23) to check composition. **Pass:** all tolerances met in all configurations. **Fail:** the Q3 reframing is void; Q4 must use hook-based skipping (throughput only) and the protocol returns for approval.

**S0b, mixers (separate, descriptive, not a gate in Step 0.5).** Same comparison at `o_proj` (one full-attention layer) and `out_proj` (one linear-attention layer) input, removing one head's projection columns plus bias. For linear attention the state-producing path (q/k/v, conv, gates) is **not** removed in S0b, so S0b establishes only that the output-projection step is equivalent; removing the whole mixer (as S2 does) is a stronger operation whose equivalence is asserted structurally (the sub-block's contribution to the residual is replaced by a constant) and verified in S2.4 by comparing the pruned model's loss with the masked model's loss on `f_dev` (tolerance 1e-4 nats). Mixer claims are reported separately from MLP claims everywhere.

**Cost.** 0 GPU-h.

### S1 — Fresh-data confirmation of domain exclusivity (forward only)
Unchanged from rev 1: `act` score on `f_dev`, five corpora, existing `ref_means.pt`; per-layer top-25% sets; exclusive units; split-half reliability; per-layer mass ratio. **Provisional bounds retained:** H1 holds if exclusive material < 2% of MLP neurons for every domain and per-layer mass max/min ≤ 1.25 in every layer. Neither outcome stops S2. Bytes reported. Cost ≈ 0.1 GPU-h, cap 0.5.

### S2 — Domain-conditioned layer and sub-layer drop map
**Components (48):** per layer, the MLP sub-block (22.0 MB bf16) and the mixer sub-block (sizes read from the model; attention total ≈ 468 MB bf16). Dropping = mean-ablating every unit of the sub-block at its projection input (masking during discovery); the deployable form is the pruned copy (S2.4). **Non-droppable shared core:** tied embedding 508 MB bf16 (34%), norms, residual stream.

**S2.1 Single-drop profile (`f_dev`).** 48 single drops × 5 corpora × 128 seqs. Output: 48 × 5 effect matrix with cluster-bootstrap intervals.
- *Stop rule (revised):* S2 stops before greedy **only if both** hold for every far pair: (i) Spearman between the two profiles ≥ 0.9, **and** (ii) for every component, the cluster-bootstrap 95% upper bound of |effect_a − effect_b| ≤ δ (i.e. no component differs between the two domains by a meaningful magnitude). Rank agreement alone no longer stops; a profile pair with similar ranks but a few components of materially different effect proceeds to greedy, which is exactly where boundary differences would show.

**S2.2 Greedy domain-conditioned elimination (`f_dev`), refresh procedure specified.** For each stream (3 domains, 1 generic, 3 shuffled) and budgets 20% and 30% of non-embedding bytes (≈ 200 / 300 MB bf16 of 996 MB), starting from the full model:
1. Measure all 48 single-drop effects in the current context (round 0 = S2.1 for the domain streams).
2. Each round: drop the component with the smallest measured own-stream loss increase (ties by fewer bytes). Then **refresh**: re-measure, in the new context, the K = 12 not-yet-dropped components with the smallest last-measured effect, **plus** every component whose last measurement is more than 3 rounds old (staleness refresh), on 64 seqs (fp32 if the effect is < 0.05 nats).
3. Stop at the budget; record the full path so budgets nest.
- *Stop rule:* if the domain and generic paths coincide at both budgets for every domain, H2 is falsified at discovery; S2.3 still runs at 20% only, to put the equality on `f_conf` with intervals.

**S2.2v Validation of the refresh against an exhaustive control (new, required).** For one domain stream (python, chosen now) to the 30% budget: run the **exhaustive** procedure (re-measure all remaining components every round) and compare with the K = 12 refresh path from the same start: (a) Jaccard of the final sets at 20% and 30%; (b) own-domain loss of the two final sets on `f_dev`, paired, with cluster-bootstrap interval. **Pre-set rule:** the refresh is accepted if Jaccard ≥ 0.8 at both budgets **and** the refresh set's loss does not exceed the exhaustive set's loss by more than δ_python/2 (lower bound of the difference ≤ δ/2). Otherwise K is raised to 24 and the check repeated once; if it fails again, all streams use the exhaustive procedure and the budget in §4 rises accordingly (stated there). The validation is on `f_dev` only and precedes any gate.

**S2.3 Gates on `f_conf` (n fixed by pilot; sets frozen).** For each domain d and budget B ∈ {20%, 30%}: losses on `f_conf` of d, the other two far domains and wiki, for: full model, S_d, S_gen, 5 random sets, S_shuf.
| Gate | Contrast and bound direction | Passes when | Family |
|---|---|---|---|
| G1 extraction | L_d(S_gen) − L_d(S_d); **lower** bound | lower bound > δ_d and Holm-adjusted p < 0.05 | primary |
| G2 dissociation | per far pair (a,b): [L_a(S_b) − L_a(S_a)] and [L_b(S_a) − L_b(S_b)]; **lower** bounds | both > δ, for ≥ 2 of 3 pairs, Holm within G2 | secondary |
| G3 random | min over 5 random R of L_d(R) − L_d(S_d); **lower** bound | > 0 | secondary |
| G4 vocabulary | ratio r = L_d(S_d) / L_d(S_shuf) on real text; **upper** bound for the pass, **lower** bound for vocabulary-only | *sequence computation:* upper 95% bound of r ≤ 0.90 for ≥ 2 domains at some budget; *vocabulary-only:* lower 95% bound of r ≥ 0.98 for all domains at both budgets; otherwise *indeterminate* | secondary |
| G5 boundary replication | 16 (last-dropped, first-kept) pairs per domain; cluster-bootstrap lower bound of the agreement rate | > 0.5 | descriptive |
| G6 quality (descriptive) | L_d(S_d) − L_d(full); L_d(S_gen) − L_d(full); intervals | — | feeds S2.5 |

**S2.4 Measured execution of the pruned model (Q4).** For each (d, B) whose S_d passes G1 and G3, and in every case for S_gen at 20% (compression reference) and for the full model: build the pruned copy in memory (component list hashed; original weights untouched) and measure on `f_conf` sequences, 10 repeated runs each, intervals reported:
| Quantity | How measured |
|---|---|
| loss vs masked model (equivalence check for mixers, S0b) | same sequences; tolerance 1e-4 nats |
| resident weight bytes | sum of parameter tensor bytes on the GPU |
| cache/state bytes | allocated delta during a 512-token prefill and a 128-token decode attributable to KV cache (full-attention layers) and recurrent state (linear layers); reported separately |
| peak **allocated** memory | `torch.cuda.max_memory_allocated`, reset per condition |
| peak **reserved** memory | `torch.cuda.max_memory_reserved`, reset per condition |
| device VRAM in use | `rocm-smi` reading at peak, cross-check |
| prefill latency | 512 tokens, batch 1, ms |
| decode throughput | 128 greedy tokens, batch 1, tokens/s |
| batch-4 scoring throughput | sequences/s at the Step 0 shape |
Controls at equal **resident weight bytes**: the fixed layer split (full model, the same number of weight bytes on the CPU via standard layer offload) and, for context, the full model resident.
- *H4 gate:* measured peak-allocated reduction ≥ 0.8 × accounted dropped bytes **and** decode tokens/s of the pruned model > the fixed-split control's. Prefill latency and batch throughput reported, not gated.
- *Residency accounting table (per d, B):* resident core bytes; dropped bytes; module-specific bytes (components kept by d but dropped by the generic set, and the reverse); union of kept components over the three domains (D's falsifier: a union near the full model means no multi-domain memory advantage).

**S2.5 Practical-quality and memory-savings assessment (independent of the 2% gate; descriptive, pre-set bands).** For each (d, B) and for S_gen:
- *Quality:* ΔL = L_d(S_d) − L_d(full) with interval; perplexity ratio exp(ΔL). Bands, fixed now: ≤ 0.05 nats "negligible", 0.05–0.20 "minor", 0.20–0.50 "material", > 0.50 "severe". Also: ΔL relative to the generic set's ΔL at the same budget (how much of the compression cost domain conditioning recovers, in nats and as a fraction).
- *Memory:* absolute bytes saved (resident weights, measured) and as a fraction of the full model's resident bytes; whether the saving exceeds the measured cache/state cost of an 8,192-token context on the full model (a practical "frees one long context" line); throughput change relative to full and to fixed split.
- *Joint reading:* a domain set is "practically useful at 0.8B" only if its quality band is at most "minor" **and** its measured saving exceeds the 8k-context line; this is reported, never gated, and never substitutes for the extraction test.

### S3 — Conditional co-activation session-stability test
As rev 1 (Worker B's B2) with stability thresholds **pilot-fixed on `f_dev`**: the out-of-set activation mass and between-domain cluster-set Jaccard are measured on `f_dev` sessions and their noise estimated by group bootstrap; the bounds are set at the pilot's point estimate plus two standard errors in the unfavourable direction, written to `gates.frozen.json` before `f_conf` is read. Stop if clusters are not reproducible across halves of `f_dev` (adjusted Rand < 0.5). Cost ≈ 13 GPU-h, cap 16. Needs its own approval after S2.

**Not included:** the measured-effect block-selection search (B1, ≈ 45 GPU-h).

---

## 4. Compute budget (recalculated) and stopping summary
Rates: bf16 forward 0.42 s/seq, fp32 0.93 s/seq (batch 4 × 512). Where a contrast is below 0.05 nats fp32 is used; estimates assume one third of discovery measurements need fp32.

| Part | Work | Estimate | Cap | Stops if |
|---|---|---|---|---|
| S0 | CPU | 0 | — | equivalence fails → revise (approval) |
| S1 | 5 × 128 forwards | 0.1 | 0.5 | never stops S2 |
| S2.1 | 48 × 5 × 128 | 3.6 (bf16) + ~1.2 fp32 share = 4.8 | 6 | both rank and magnitude agreement across all far pairs |
| S2.2 | 7 streams × (48 + ~15 rounds × ~16 refreshed) × 64 seqs ≈ 7 × 290 × 64 × 0.42 s | 15.1 (+ fp32 share ≈ 19) | 24 | domain = generic everywhere → S2.3 at 20% only |
| S2.2v | exhaustive python stream: ~48+47+…+34 ≈ 600 × 64 × 0.42 s | 4.5 (+ fp32 share ≈ 5.5) | 7 | refresh rejected twice → all streams exhaustive: S2.2 becomes ≈ 7 × 600 × 64 × 0.42 s ≈ 30 h |
| S2.3 | 3 × 2 budgets × 8 sets × 4 eval corpora × n = 192 × 0.42 s | 6.4 (+ fp32 share ≈ 8) | 10 | G1 unpowered for all domains → stop before `f_conf` |
| S2.4 | pruned copies, controls, 10 runs each | 2 | 3 | — |
| S2.5 | CPU on S2.3/S2.4 outputs | 0 | — | — |
| **S0–S2 total** | | **≈ 39 GPU-h** (bf16 floor ≈ 32; exhaustive fallback ≈ 65) | **48** | |
| S3 (conditional) | | 13 | 16 | decision table only |

The estimate rose from rev 1's 24 h because the refresh validation (S2.2v) and the staleness refresh are new, the S2.3 count uses n = 192 and fp32 shares are now included; dropping the 10% budget saved ≈ 3 h in S2.3. The owner may prefer to approve S0–S2.2v first (≈ 29 h) and S2.3–S2.5 (≈ 10 h) after seeing the pilot's power table; the protocol supports that split without changing any gate.

---

## 5. Decision table (fixed before execution)
Evaluated on `f_conf` gates only. "H2 holds" means the primary-family rule of §2 (≥ 2 domains, same budget, Holm-adjusted).

| Outcome | S1 | H2 (G1, primary) | G2–G4 (secondary) | H4 (measured Q4) | Decision |
|---|---|---|---|---|---|
| A | any | holds | G2 and G3 pass; G4 sequence computation | pass | **Continue extraction research** at layer granularity; propose Step 1 (module runs alone; multi-domain union accounting; transfer plan). Extraction column. |
| A′ | any | holds | G2 and G3 pass; G4 indeterminate | pass | Continue extraction research **with the vocabulary question open**; one further approved control before Step 1. |
| B | any | holds | pass | fail | Parameter reduction without memory/speed benefit on this stack; continue only on an approved separate runtime-engineering track. |
| C | any | holds | G2 or G3 fail | any | Domain conditioning helps the domain but sets are not specific or not better than random: generic-compression effect; **pivot toward shared-foundation MELM**; no S3. |
| D | any | holds | G4 vocabulary-only | any | Layer-level structure is vocabulary-level: negative for strong Scalpel at this granularity; shared-foundation column; S3 not justified. |
| E | H1 holds | fails | — | — | No domain-conditioned advantage at layer granularity and exclusive material confirmed small: **pivot toward shared-foundation MELM**; S3 not justified. |
| F | H1 fails | fails | — | — | Layer level closed but sub-layer exclusive material exists: **proceed to conditional S3**. |
| G | any | S2.1 stop (rank and magnitude agreement) | — | — | Layer level closed at discovery; route as E or F by S1. |
| H | any | G1 not tested for ≥ 2 domains (unpowered) | — | — | No decision; owner decides whether a larger fresh draw is justified. |

Every outcome is reportable. C, D, E and G are negative for original Scalpel extraction and are written up as such; they make the shared-foundation architecture the defensible MELM path, which then needs an explicitly expanded research definition.

---

## 6. Remaining owner decisions
1. **Approve the revised gate structure** (primary family G1 with Holm; secondary families; cluster bootstrap by document group; design-effect power rule; reconciled unpowered rule) as the basis for freezing `gates.frozen.json` at execution time.
2. **Budget split.** Approve S0–S2 as one block (≈ 39 GPU-h, cap 48), or approve S0–S2.2v first (≈ 29 h) with S2.3–S2.5 (≈ 10 h) released after the pilot's power table is reported.
3. **S2.2v fallback.** If the refresh is rejected twice, the exhaustive procedure raises S2.2 to ≈ 30 h (S0–S2 ≈ 65 h). Pre-approve that fallback, or require a return for approval at that point (the Lead recommends the return).
4. **Practical bands (S2.5).** The quality bands (0.05 / 0.20 / 0.50 nats) and the "frees one 8k context" memory line are the Lead's proposals; confirm or amend. They are descriptive and never gate.
5. **Fresh-data draw.** `10` rev 2 justifies the 50-token window and withdraws the stream-window extension; approve the draw protocol for freezing (the draw itself still needs execution approval).
6. **S0 execution.** Zero-GPU; the Lead requests approval to run S0 (and only S0) before anything else, since an S0 failure changes the protocol.

## 7. What Step 0.5 cannot establish
Unchanged: nothing about `Qwen3.8-27B`, attention-head modularity below sub-block level, recovery after pruning, sufficiency for any task beyond in-domain next-token loss, or that a shared-foundation architecture works. Mixer removal equivalence rests on S0b plus the S2.4 loss check, not on a gated tensor-level test.
