# 06 — Step 0 v2 Proposal: Revised Validation and Vocabulary Control

**Status: approved and executed 16 Nov 2026 (commit `f90f77c`); outcome in `07-step0-v2-results.md` (stop condition 2: scorer rejected; C2 not run).** Original wording follows. The v1 protocol (`04`) and its verdict (`05`, inconclusive) are unchanged; this is a separate version. The diagnostics below ran on CPU over existing artifacts only; they are post-hoc and are used to design v2, not to re-score v1.

Goal: decide, with about 3 GPU-hours and no training, whether the Taylor scorer can be trusted for unit-set selection and whether the domain structure it finds is computation or vocabulary.

## 1. Why the v1 validation gate failed (diagnosis)

The hypothesis was that the 100 random units, with near-zero true effects, contributed noise to the rank correlation. The saved `validation.json` (200 units per corpus: 100 top-scored, 100 random; predicted vs true single-unit mean-ablation loss change on 16 sequences, fp32) says the opposite:

| | wiki | python |
|---|---|---|
| Spearman, all 200 | 0.783 | 0.550 |
| Spearman, 100 random units only | **0.935** | **0.991** |
| Spearman, 100 top units only | 0.714 | **0.486** |
| Sign agreement, random / top | 96% / 88% | 95% / **73%** |
| Scorer top-100 that are in the true top-100 | 97 | 96 |
| Median true / predicted magnitude, top units | 1.07 | **1.87** |
| Spearman after dropping units with true effect < 0.01 | 0.667 (66 units) | 0.206 (31 units) |

Findings:
- Random units are ranked almost perfectly. Their effects are tiny (median 4e-5 to 7e-5 nats) but still resolved: measurements are deterministic and fp32 resolution on a 16-sequence mean is about 1e-7.
- The failure is in the **large-effect units**: the first-order estimate misorders them, underestimates their size (1.9x on python), and gets the sign wrong for 27% of python's top units. This is the expected failure mode of a linear approximation when a unit's removal has non-linear or interacting effects.
- Excluding "difficult" (small-effect) units would lower the correlation, not raise it. There is no exclusion-based repair, and none is proposed.
- The scorer does identify **which** units matter: 96–97 of its top 100 are in the true top 100. What it cannot do is order them.
- Python's top units cluster in the last layer (30 of 100 in layer 23, 11 in layer 0); wiki's are spread through layers 0–4 and 23. The large-effect, badly-predicted units sit where the model reads and writes vocabulary.

Conclusion: the v1 gate tested per-unit ordering among the strongest units, which the Taylor score cannot deliver and which the method never uses. The method uses the score only to select top-fraction sets per layer. v2 validates that use directly.

## 2. Revised validation

Principle: validate the quantity that is consumed (set membership and group effect), report per-unit ordering without gating on it, and **exclude no units**. Every sampled unit enters every statistic.

### V1 — Stratified per-unit test with a reliability ceiling
- Corpora: wiki and python (as v1), `score_0` sequences 0–23 (24 sequences, fp32, forward batch 4).
- Units: 150 per corpus, 25 from each of six scorer-rank bands of the **MLP** population (top 0.1%, 0.1–1%, 1–5%, 5–25%, 25–50%, 50–100%), sampled with the run seed. Bands are ranked by the production score (mean Taylor score over the five v1 subsets) and fixed before any ablation. The *prediction* correlated with the true effect is the signed first-order estimate computed on the same 24 sequences that are ablated.
- For each unit, save the per-sequence loss change (not only the mean).
- Statistics, all on the full 150: Spearman(predicted, true); split-half reliability of the true effect (sequences 0–11 vs 12–23, Spearman-Brown corrected), which is the ceiling any predictor can reach on this sample; disattenuated Spearman = r / sqrt(reliability). Per-band Spearman reported as diagnostics only.
- The old top-100 vs random-100 statistic is also recomputed on the overlapping units for continuity, not for gating.

### V2 — Group-effect test (what set selection relies on)
- Same corpora and sequences. 40 groups per corpus of 64 MLP units each; group *j* is drawn from band *j* mod 6 of the pooled MLP population (so groups span bands and predicted effects range over orders of magnitude; a group may span layers, since the top band holds only 86 units in total). *Changed from "within single layers" before execution, for that reason.* Predicted group effect = sum of signed first-order estimates; true = measured loss change when the whole group is mean-ablated together.
- Statistics: Spearman(predicted, true) over 40 groups; monotonicity check: every top-band group must have a larger true effect than every bottom-band group; interaction ratio = true / predicted per group (reported; it measures how non-additive units are).

### V3 — Set-selection test (CPU only, reuses the 0b grid)
Already measured in v1: at 50% of all units, score-selected sets beat random sets by 4–5 nats on every corpus, and at MLP-only 25% by 5–6 nats. v2 records this as the selection check; no new computation.

### Criteria (fixed before execution)
| Outcome | Criterion |
|---|---|
| Validation design unfit; stop and report | V1 reliability < 0.60 on either corpus (24 sequences do not resolve the effects; a redesign needs approval, not a silent increase) |
| Scorer rejected for set selection; stop | V2 Spearman < 0.80 on either corpus, or the monotonicity check fails |
| Scorer accepted for set selection | V2 Spearman >= 0.80 on both corpora and monotonicity holds, **and** V1 disattenuated Spearman >= 0.70 on both |
| Scorer accepted with caveat | V2 passes but V1 disattenuated Spearman in [0.50, 0.70): sets are usable, per-unit ranks are not; every later use must be set-level |

If the scorer is rejected, the Taylor path is closed. The alternative (direct group ablation as the scorer) is a new protocol and needs approval; its cost would be about 2.5 s per candidate group per 8 sequences.

## 3. Vocabulary control, addressed separately

### Why the v1 downgrade criterion is not informative
The v1 criterion compared DSI computed on shuffled corpora with DSI on real corpora (ratio 0.84–0.91, downgrade triggered). CPU analysis of the existing score tensors shows this compared the wrong thing:

| python, top-25% MLP sets, subset 0 | Jaccard |
|---|---|
| real vs real (another subset; noise ceiling) | 0.744 |
| **real vs shuffled, same corpus** | **0.375** |
| real python vs shuffled biomed | 0.307 |

The sets selected on shuffled text are mostly **different units** from those selected on real text (0.32–0.38 for every corpus, barely above cross-domain). Shuffled corpora have strong domain structure of their own, which is why their DSI is high; that does not show the real-text structure is vocabulary. Further, the order-sensitivity score (real minus shuffled Taylor score per unit) has far-pair DSI of 0.57–0.66, at or above the real DSI, so the order-dependent component is itself domain-specific. The v1 downgrade remains on the record as triggered by its own definition, but v2 replaces the criterion.

### C1 — Same-units criterion (CPU only, no GPU)
Vocabulary-driven if Jaccard(real top-k, shuffled top-k, same corpus) >= 0.8 x J_within(real), at 25%, MLP. Computed from the existing tensors for all five corpora. (Current values would give 0.40–0.50 of the ceiling; stated here so the threshold is not chosen to fit, but recorded as pre-registered for v2 nonetheless.)

### C2 — Functional vocabulary test (GPU, the decisive one)
Reuse `mask_eval.py` with new keep-by rows: sets selected by each corpus's **shuffled** scores (mean over its two shuffled subsets). Evaluate on the corpus's own real `eval` sequences (128, as v1) and on wiki, bf16 forward. Rows: 5 corpora x {all@25%, all@50%, mlp@25%, mlp@50%} = 20 rows.

Question: on real text, do units chosen from bag-of-tokens input work as well as units chosen from real text? If yes, the selection captures vocabulary; if real-selected sets are clearly better, the extra units carry order-dependent (sequence) computation.

| Outcome | Criterion (own domain, MLP-only 25% and 50%, far-pair domains) |
|---|---|
| Vocabulary-level structure only; strong Scalpel hypothesis not supported at this granularity | real-selected loss >= 0.98 x shuffled-selected loss for all three domains at both fractions |
| Sequence-level domain computation present | real-selected loss <= 0.90 x shuffled-selected loss for at least two of three domains at 25% or 50% |
| Indeterminate | anything between; report, do not proceed without a further approved test |

The 2% margin is the v1 noise margin; 10% matches the v1 functional pass level.

### C3 — Layer localisation (CPU only)
For units in the real top-25% set but not the shuffled set, report the layer histogram. If they sit in layers 0–1 and 22–23 only, the order-dependent component is embedding/unembedding machinery. Existing data for python: these units are spread across all layers (278–497 per layer, fewest in layers 0 and 23), so the current indication is against that, but it is reported descriptively, not gated.

## 4. Artifacts reused without GPU
| Artifact | Used by |
|---|---|
| `artifacts/run/scores/*.pt` (35 files: 25 real, 10 shuffled) | band assignment for V1/V2 units; C1; C3; shuffled mean scores for C2 |
| `artifacts/run/ref_means.pt` | all masking (no recomputation, 0.3 h saved) |
| `artifacts/run/validation.json` | diagnosis in section 1; continuity statistic in V1 |
| `artifacts/run/mask_eval.json` | V3 and the baselines C2 compares against |
| `artifacts/data/*.pt` | sequences; no download or rebuild |
| `freeze.json` | v2 extends it with its own config and code hashes |

## 5. Incremental GPU budget
Rates from preflight: fp32 forward 0.93 s/seq at batch 4 (7.7 GiB); bf16 forward 0.42 s/seq (8.7 GiB).

| Test | Work | GPU time | Peak VRAM |
|---|---|---|---|
| V1 | 300 units x 24 seq, fp32 | 1.9 h | 7.7 GiB |
| V2 | 80 groups x 24 seq, fp32 | 0.5 h | 7.7 GiB |
| C2 | 20 rows x 2 corpora x 128 seq, bf16 | 0.6 h | 8.7 GiB |
| C1, C3, V3, baselines | CPU | 0 | — |
| **Total** | | **about 3 h** | **<= 8.7 GiB** (cap 10) |

Ordering: V1 and V2 first (they decide whether C2 is worth running); C2 only if the scorer is accepted, with or without caveat. Everything checkpoints per unit, group and row as in v1.

## 6. Stopping conditions and what each outcome means for feasibility
1. **V1 reliability < 0.60:** stop; the validation design cannot resolve single-unit effects at this budget. Report; no silent extension.
2. **Scorer rejected (V2):** stop. Taylor-based selection is unreliable for this model; Step 0 cannot be passed with this scorer. Any replacement scorer is a new protocol.
3. **Scorer accepted, C2 says vocabulary-only:** stop. The domain structure at neuron/head granularity is explained by token statistics; the Scalpel hypothesis in its strong form (separable domain computation) is not supported at this granularity in this model. Report as a negative result.
4. **Scorer accepted, C2 indeterminate:** stop and report; propose one further control for approval.
5. **Scorer accepted, C2 shows sequence-level computation:** Step 0 passed under v2. The v1 pass conditions (DSI, near-pair, functional gain), which were met but could not be claimed, become claimable. Step 1 design (what a domain module would contain, and whether it can run alone) is then proposed for separate approval. No pruning or training follows from this document.

## Not changed
- v1 definitions, thresholds and verdict.
- Datasets, seeds, model revision, scoring formula, reference means.
- No kernels installed, no weights modified, no training.
