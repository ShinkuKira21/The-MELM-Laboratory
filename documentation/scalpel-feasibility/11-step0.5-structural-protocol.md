# 11 — Step 0.5 Structural Feasibility Protocol

**Status:** protocol document, written under the owner's documentation-only authorization of 16 Nov 2026. **Nothing here has been executed.** Execution of any part, the fresh-data draw (`10`), and any GPU time need separate written approval. Acceptance criteria in this document may not be adjusted after any part has read `f_conf`.

**Basis:** cross-lane synthesis `program/synthesis-01-lanes-A-B-C-D.md` (commit `147feef`), itself built on the frozen Step 0 record (`04`–`09`, baseline `2936ced`) and on Worker B's protocol sketches (B3, B2), Worker C's residency arithmetic, Worker A's gate-design finding, and external lane D's generic-compression falsifier.

**Model and scale:** `Qwen/Qwen3.5-0.8B` at the pinned revision, fp32 weights, 24 layers (6 full-attention, 18 gated linear-attention), 3,584 MLP neurons per layer. Byte accounting below is bf16 (what a deployed module would be stored as); fp32 numbers are double. Nothing in this protocol is evidence about `Qwen3.8-27B`.

---

## 0. The four requirements and what each part can answer
| | Q1 Discovery | Q2 Causal validity | Q3 Executable modularity | Q4 Measured VRAM / throughput |
|---|---|---|---|---|
| S0 equivalence check | — | — | **yes** (masked = removed) | — |
| S1 exclusivity confirmation | yes (descriptive, confirmatory) | — | — | arithmetic only |
| S2 layer-drop map | yes | yes (with controls) | yes (layer skipping) | **yes, measured** |
| S3 co-activation stability (conditional) | yes | yes | stability half | arithmetic only |

**Extraction vs shared foundation.** Every result is reported in one of two columns and never moved between them:
- *Extraction evidence:* a domain-conditioned structure, built from the frozen pretrained weights without training, beats an equal-size generic structure on its own domain on fresh data, and the saving is measured.
- *Shared-foundation evidence:* domain-specific material exists but is small relative to a shared core, or a saving exists only for generic compression. This supports MELM's hypothesis C of `02`, which is a different research definition, and it is never represented as successful extraction.

---

## 1. Primary hypotheses and falsifiers
| | Hypothesis | Falsifier (on `f_conf`, fresh) |
|---|---|---|
| H0 (S0) | Mean-ablating MLP neurons is numerically the same as deleting their weights and adding a per-layer bias. | Relative logit difference > 1e-4 on any checked sequence. |
| H1 (S1) | Domain-exclusive MLP material in this model is small: under the pre-set bound for every domain, and no layer's score mass belongs to one domain. | Any domain exceeds the exclusivity bound, or any layer's mass ratio exceeds the bound. (This would *weaken* the shared-foundation reading and *strengthen* extraction prospects; both directions are reported.) |
| H2 (S2, extraction) | At equal byte budget, the drop set chosen on domain d's data harms d **less** than the drop set chosen on mixed generic data. | Lower 95% bound of the paired difference ≤ δ for every domain at every budget. |
| H3 (S2, specificity) | Domain drop sets double-dissociate across far pairs and beat random and shuffled-text sets. | Fewer than 2 of 3 far pairs dissociate at every budget; or random/shuffled controls not beaten. |
| H4 (S2, Q4) | A domain drop set, physically applied, reduces measured peak VRAM and raises throughput relative to the full model, and beats a fixed layer split at equal VRAM. | Measured peak VRAM reduction below the byte accounting by more than 20%, or tokens/s not above the fixed-split control at equal VRAM. |
| H5 (S3, conditional) | Co-activation clusters chosen per domain are session-stable and domain-different. | Out-of-set activation mass above bound, or between-domain cluster-set Jaccard above bound. |

---

## 2. Common rules (all parts)
- **Data.** Discovery, pilots and all choices use `f_dev` (and `f_shuf` for controls). Gates use `f_conf` only, read for the first time after `gates.frozen.json` (every threshold, n, contrast and set identity) is hashed into `freeze.json`. `eval[152:256]` stays sealed. Original subsets are not used except `score_0[:4]` for the zero-GPU S0 check.
- **Metrics.** Primary: per-sequence mean next-token cross-entropy (nats). Secondary (reported, not gated): top-1 next-token accuracy per sequence. Task benchmarks are not used at 0.8B (open question 3).
- **Gate statistic.** For every gate, the paired per-sequence difference between two configurations on the same `f_conf` sequences, summarised by its mean and a **one-sided 95% lower confidence bound** from a 10,000-resample sequence bootstrap (seeded). A gate passes when the lower bound exceeds its margin.
- **Power and sample size (pilot-fixed).** On `f_dev`, each gate's contrast is measured on 64 sequences to estimate σ, the SD of the paired per-sequence difference. The minimum detectable mean difference at α = 0.05 one-sided and 80% power is 2.49 σ/√n. n is then fixed as the smallest of {96, 128, 192} with 2.49 σ/√n ≤ δ for that gate; if none satisfies it, **the gate is declared unpowered and the part stops before reading `f_conf`**. n and σ are written to `gates.frozen.json`.
- **Margins δ.** The minimal effect of interest for loss contrasts is δ = 0.02 × the domain's unmasked baseline loss on `f_dev` (the v1 2% noise margin; wiki ≈ 0.06 nats, python ≈ 0.03 nats at v1 baselines). For ratio gates (shuffled control) the margin is the 0.90 ratio of `06` C2. For VRAM, 20% of accounted bytes. These are fixed now; whether 2% is the right minimal effect is open question 1.
- **Controls, always at equal byte budget and equal component composition (same count of MLP sub-blocks and mixer sub-blocks):** (a) generic set, chosen by the same greedy procedure on a mixed stream (equal quarters python/biomed/maths/wiki from `f_dev`); (b) 5 random sets; (c) shuffled-text set, chosen by the same greedy procedure on `f_shuf` of the domain; (d) for Q4, a fixed layer split of the *full* model with the same number of bytes resident on the CPU.
- **Precision.** fp32 for any contrast whose pilot σ or mean is below 0.05 nats; bf16 autocast otherwise (v1 showed effects ≥ 1 nat stable in bf16).
- **Integrity.** Same regime as v1–v3: frozen config and code hashes, weight fingerprint before and after every stage, atomic checkpoints per measurement, host driver with resume, `progress.jsonl`. Runtime masking only; the stored weights are never modified. The in-memory pruned copy used for Q4 (S2.5) is built from the frozen weights, never saved, and its construction is itself a checked artifact (open question 2).
- **Budgets and stopping.** Each part has a GPU-hour cap; exceeding the cap by more than 25% stops the part for review (v2/v3 overran by 10–15%).

---

## 3. Parts

### S0 — Numerical equivalence check (zero GPU)
- **What.** On CPU, for 3 layers (0, 11, 23) and 4 sequences from `score_0[:4]`: run the frozen model with the `Masker` ablating a fixed random 50% of the layer's MLP neurons; then build an in-memory copy of that layer with those gate/up rows and down columns deleted and the constant `W_down[:, M]·μ_M` added as a bias, and run again. Compare logits.
- **Gate.** Max relative difference ≤ 1e-4 (fp32). Also checked for one full-attention head and one linear-attention value head at `o_proj`/`out_proj` input (descriptive; attention is not gated anywhere in Step 0.5).
- **Fails →** the Q3 reframing from Worker B is void; S2's Q4 measurement must use hook-based skipping only, and the protocol is revised (needs approval).
- **Cost.** 0 GPU-h; minutes of CPU.

### S1 — Fresh-data confirmation of domain exclusivity (forward only)
- **What.** The gradient-free `act` score (mean |a − ā| × column norm, exactly `common.score_batch`'s `act` output, no backward pass) on `f_dev` for all five corpora, using the existing `ref_means.pt`. Compute: per-layer top-25% sets; exclusive units (in corpus c's top 25% within its layer and below median for every other corpus); split-half reliability (f_dev[:64] vs [64:]); per-layer score-mass ratio across corpora.
- **Pre-set bounds (confirmatory of B's post-hoc observation, which was 0.1–0.9% exclusive and ≤ 1.10 mass ratio):** H1 holds if exclusive material is **< 2% of MLP neurons for every domain** and per-layer mass max/min across corpora is **≤ 1.25 in every layer**. Both bounds are set at roughly twice the post-hoc values so that confirmation is not a near-miss; they are judgement values (open question 4).
- **Outcome use.** H1 holds → the "small exclusive part on a shared core" picture is confirmed on fresh data; carried into the decision table as shared-foundation evidence. H1 fails → exclusive or layer-level domain material is larger than thought; S2 is interpreted with that in mind. **Neither outcome stops S2.**
- **Reported bytes.** Exclusive neurons × 3 × 1,024 × 2 bytes (gate row, up row, down column) per domain.
- **Cost.** 5 corpora × 128 seqs × 0.42 s ≈ 0.1 GPU-h; cap 0.5.

### S2 — Domain-conditioned layer and sub-layer drop map
**Components (48).** For each of 24 layers: the MLP sub-block (3,584 neurons; 11.0 M params; **22.0 MB bf16**) and the mixer sub-block (full attention in layers 3, 7, 11, 15, 19, 23; gated linear attention elsewhere; mixer sizes differ and are read from the model; total attention 234 M params ≈ 468 MB bf16, average ≈ 19.5 MB per layer). Dropping = mean-ablating every unit of the sub-block at its projection input (`Masker` with all-False keep), which by S0 equals removal plus bias. Dropping a mixer also removes its KV cache (full attention) or recurrent state (linear attention).

**Non-droppable shared core.** Tied embedding/unembedding 254 M params (**508 MB bf16, 34% of the model**), all norms, the residual stream. Reported as the resident core in every accounting line.

**S2.1 Single-drop profile (`f_dev`).** Loss change for each of the 48 single drops on python, biomed, maths, wiki, javascript, 128 seqs, bf16 (fp32 re-measurement for any drop with |effect| < 0.05 nats). Output: a 48 × 5 effect matrix; Spearman between far-domain profiles.
- *Stop rule:* if all three far-pair profile correlations are ≥ 0.9, domain-specific layer structure is absent at single-drop resolution; S2 stops before greedy and reports (H2/H3 not testable, closed at this granularity). Threshold pre-set; matches B3.

**S2.2 Greedy domain-conditioned elimination (`f_dev`).** For each domain d ∈ {python, biomed, maths} and each byte budget B ∈ {10%, 20%, 30% of non-embedding bytes ≈ 100 / 200 / 300 MB bf16 of the 996 MB non-embedding model}: starting from the full model, repeatedly drop the component with the smallest measured own-domain loss increase (re-measured after every drop on 64 seqs, bf16, fp32 if small) until the budget is reached. Record the full greedy path, so budgets are nested. Same procedure for: the **generic** set (mixed stream), and the **shuffled** set per domain (`f_shuf`). Random sets: 5 per (d, B) with matching component-type counts.
- *Stop rule:* if the domain path and the generic path are identical at every budget for every domain, H2 is falsified at discovery level; S2.3 still runs at B = 20% only, to put the equality on `f_conf` with intervals.

**S2.3 Gates on `f_conf` (n fixed by pilot; sets frozen).** For each domain d and budget B, losses on `f_conf` of d and of the other two far domains and wiki, for: full model, S_d, S_gen, 5 random, S_shuf. Gates, each a paired lower bound:
| Gate | Contrast | Passes when (per d, B) | Answers |
|---|---|---|---|
| G1 extraction | L_d(S_gen) − L_d(S_d) | lower bound > δ_d | H2: domain conditioning beats generic compression |
| G2 dissociation | for far pair (a,b): [L_a(S_b) − L_a(S_a)] and [L_b(S_a) − L_b(S_b)] | both lower bounds > δ, for ≥ 2 of 3 pairs | H3 |
| G3 random | min over 5 random sets of L_d(R) − L_d(S_d) | lower bound > 0 | H3 |
| G4 vocabulary | L_d(S_d) / L_d(S_shuf) | upper 95% bound ≤ 0.90 (ratio ≥ 0.98 for all d at all B = vocabulary-only) | H3; the C2 question of `06`, finally functional |
| G5 boundary replication | 16 (last-dropped, first-kept) pairs per d: sign of the paired `f_conf` difference agrees with the greedy decision | ≥ 12 of 16 (binomial: P(≥12 \| p=0.5) = 0.038) | A's finding: decisions at the boundary are not noise |
| G6 quality floor (descriptive, not gated) | L_d(S_d) − L_d(full) | reported with interval, and as a fraction of the loss gap to the next smaller stock model if available | whether the module is usable at all |

**S2.4 Accuracy, latency, throughput, peak VRAM (Q4, measured).** For each (d, B) whose S_d passes G1 and G3 (and, if none passes, for the generic set at B = 20% as the compression reference): build the in-memory pruned copy (S0 construction, never saved) and measure on the same `f_conf` sequences: top-1 accuracy (equals the masked model's by S0; reported as a check), prefill latency for 512 tokens at batch 1, decode throughput (tokens/s, 128 generated tokens, greedy), and **peak allocated VRAM** (`torch.cuda.max_memory_allocated`, reset per condition). Compare with: the full model; and the **fixed-split control**, the full model with the same number of bytes placed on the CPU (`device_map` by layer, standard transformers offload), at the same batch and context.
- *H4 gate:* measured peak-VRAM reduction ≥ 0.8 × accounted bytes **and** decode tokens/s of the pruned model > tokens/s of the fixed-split control. Latency and throughput intervals from 10 repeated runs.
- *Residency accounting table (per d, B):* resident core bytes (embedding + norms + kept components), dropped bytes, module-specific bytes (components in S_gen but not in S_d, i.e. what d keeps that the generic model drops, and vice versa), union over the three domains of kept components (D's falsifier: if the union approaches the full model, no multi-domain memory advantage exists).

**Cost (S2 total, bf16 rates 0.42 s/seq; fp32 where required adds ~2×).** S2.1: 48 × 5 × 128 × 0.42 s ≈ 3.6 h. S2.2: per stream about 15 drops to reach 30% with re-measurement of the remaining components (≈ 48+47+…≈ 600 measurements × 64 seqs × 0.42 s ≈ 4.5 h) for 3 domains + 1 generic + 3 shuffled = 7 streams ≈ 31 h at bf16 if done naively; **reduced** by re-measuring only the 12 currently-cheapest components after each drop (≈ 180 measurements per stream ≈ 1.3 h) → ≈ 9.5 h. S2.3: 3 domains × 3 budgets × 8 sets × 4 eval corpora × 192 × 0.42 s ≈ 9.3 h (fp32 contrasts would add). S2.4: ≈ 1.5 h. **S2 estimate ≈ 24 GPU-h; cap 30.** This is larger than Worker B's B3 estimate (9 h) because it adds the generic and shuffled streams, three budgets, and the Q4 measurements the owner required. Open question 5 offers two reductions.

**Peak VRAM.** ≤ 8.7 GiB for masking; the pruned-copy and fixed-split measurements are smaller by construction.

### S3 — Conditional co-activation session-stability test
Runs only if the decision table (§5) routes to it. Protocol as Worker B's B2 with these fixings: k = 16 clusters of 224 neurons per layer by balanced k-means on co-activation profiles from `f_dev` (fixed seed); cluster ablation effects per domain on `f_dev[:64]`; domain cluster sets at m retaining 50% of neurons; gates on `f_conf` as S2.3 G1–G4 with clusters as components, plus the stability gate: median out-of-set activation mass ≤ 20% and between-domain cluster-set Jaccard ≤ 0.6 (judgement values, open question 4). Stop if clusters are not reproducible across halves of `f_dev` (adjusted Rand < 0.5). **Cost ≈ 13 GPU-h; cap 16.** Needs its own approval after S2.

**Not included:** the measured-effect block-selection search (B1, ≈ 45 GPU-h).

---

## 4. Compute budget and stopping summary
| Part | Estimate | Cap | Stops if |
|---|---|---|---|
| S0 | 0 GPU-h | — | equivalence fails → revise (approval) |
| S1 | 0.1 | 0.5 | never stops S2; reports |
| S2.1 | 3.6 | 5 | far-pair profile Spearman ≥ 0.9 → layer level closed |
| S2.2 | 9.5 | 12 | domain = generic at all budgets → S2.3 at 20% only |
| S2.3 | 9.3 | 11 | any gate unpowered at n = 192 → that gate reported as unpowered, not failed |
| S2.4 | 1.5 | 2 | — |
| S3 | 13 | 16 | only by decision table |
| **Initial proposal (S0–S2)** | **≈ 24** | **30** | |

---

## 5. Decision table (fixed before execution)
Outcomes are evaluated on `f_conf` gates only. "Pass" means every listed gate passes for at least one budget B and at least two of the three domains, unless stated.

| Outcome | S1 | S2 G1 (extraction) | S2 G2–G4 (specificity) | S2 H4 (VRAM/throughput) | Decision |
|---|---|---|---|---|---|
| A | any | pass | pass | pass | **Continue extraction research** at layer granularity: propose Step 1 (module runs alone; multi-domain union accounting; transfer plan). Extraction-evidence column. |
| B | any | pass | pass | fail | Parameter reduction without memory or speed benefit on this stack: report as such; continue only if a runtime condition (owner policy §3 of the decision) is approved as a separate engineering track. |
| C | any | pass | fail (G2/G3) | any | Domain conditioning helps the domain but sets are not specific or not better than random: report as generic-compression effect; **pivot toward shared-foundation MELM**; no S3. |
| D | any | pass | G4 vocabulary-only (ratio ≥ 0.98) | any | Layer-level structure is vocabulary-level: negative for strong Scalpel at this granularity; shared-foundation column; S3 **not** justified (vocabulary structure would not become session-stable computation). |
| E | H1 holds | fail | — | — | No domain-conditioned advantage at layer granularity **and** exclusive material confirmed small: **pivot toward shared-foundation MELM**; S3 not justified. |
| F | H1 fails (exclusive material > 2% or layer ownership) | fail | — | — | Layer level closed but sub-layer exclusive material exists: **proceed to conditional S3** (session stability is then the decisive unknown). |
| G | any | S2.1 stop (profiles identical) | — | — | Layer level closed at discovery; same as E or F by S1. |
| H | any | any gate unpowered at n = 192 | | | Report as unpowered; no decision from that gate; owner decides whether a larger fresh draw is worth it. |

Every outcome is a reportable result. Outcomes C–E and G are negative for original Scalpel extraction and are to be written up as such; they would make the shared-foundation architecture the defensible MELM path, which then needs an explicitly expanded research definition (owner's policy decision of 16 Nov).

---

## 6. Unresolved methodological questions for the owner
1. **Minimal effect of interest.** δ = 2% of baseline loss is inherited from v1's noise margin, not from a usability argument. A domain module that is 2% better than generic compression may be scientifically real and practically irrelevant. The Lead has no principled alternative at 0.8B; recommend keeping 2% for the gate and reporting G6 (absolute quality) alongside.
2. **In-memory pruned copy for Q4.** S2.4 constructs a smaller model in memory from the frozen weights (never saved; original fingerprint unchanged). Does this fall within "do not modify model weights"? If not, Q4 can only be measured with hook-based skipping, which gives throughput but not VRAM.
3. **Accuracy metric.** Only next-token loss and top-1 accuracy are proposed; no downstream benchmark exists in the frozen data and the 0.8B model's benchmark scores would be near floor on maths. Accept loss as the quality metric at this step?
4. **Judgement thresholds without pilots:** S1's 2% / 1.25 bounds; S3's 20% / 0.6 stability bounds. They are set at roughly twice the post-hoc values (S1) or by analogy (S3). Alternative: run S1 and the S3 stability metric on `f_dev` as pilots and fix bounds from the pilot's noise before reading `f_conf` (the same pilot-fixed rule as the loss gates). The Lead recommends the pilot route for S3 and the fixed bounds for S1.
5. **S2 budget (≈ 24 GPU-h).** Two reductions, each a scope cut: (a) drop the 10% budget (−25%); (b) run shuffled-text streams for one domain only and treat G4 as a single-domain check (−15%). The Lead recommends (a) only.
6. **Mixer drops in linear-attention layers.** Mean-ablating all 16 value heads at `out_proj` input removes the layer's contribution but the recurrent-state computation still runs under masking; the pruned copy removes it. S2.4 timings therefore differ from masked timings for mixer drops; the protocol measures the pruned copy, which is the deployable form. Confirm this is the intended quantity.
7. **Near-duplicate window (50 tokens) and stream-window extension** in `10` are choices without precedent in this programme; confirm or amend before the draw.

## 7. What Step 0.5 cannot establish
- Anything about `Qwen3.8-27B`, attention-head modularity below sub-block level, or recovery after pruning (no training).
- Sufficiency of a module for any task beyond next-token loss on in-domain text.
- Whether session-stable modules exist (S3 only, and only if reached).
- That a shared-foundation architecture works; it would show only that the extraction route lacks support at this granularity and scale.
