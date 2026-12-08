# 05 — Step 0 Results: Domain-Overlap Measurement (run of 10–11 Nov 2026)

**Formal outcome under the pre-registered criteria (04-step0-protocol.md): INCONCLUSIVE.**
The scorer-validation gate failed on one of the two corpora (python Spearman 0.55 < 0.70), which the protocol defines as "fix the scorer; no conclusion". Every other criterion is reported below for completeness, but none of them can be claimed while the gate is failed. Separately, the vocabulary control triggered the pre-registered downgrade: most of the measured specificity survives token shuffling.

No weight was modified (fingerprint `7d850216…` identical before and after every stage). No training was done. Nothing beyond the approved measurement was run.

Raw outputs: `experiment/Scalpel-Method/step0-overlap/results/step0-run-2026-11-10/` (tracked copies of `analysis.json`, `validation.json`, `mask_eval.json`, `freeze.json`, `progress.jsonl`, run metadata, preflight files). Score tensors stay in the git-ignored `artifacts/run/`.

## Run record
| | |
|---|---|
| Commit executed | `480553b` (protocol `fdc8435` plus checkpointing; no scientific change) |
| Freeze | `freeze.json` written at start; every stage re-verified it (code, config, five token tensors, model manifest, weights, package list) |
| Wall clock | scoring 16:50–18:57 and 20:50–03:12 (stopped on request, resumed from checkpoints); rerun 03:13–04:21; validation 04:21–06:00; masking 06:00–08:06 |
| GPU time | about 13.4 h (estimate was 12 h) |
| Peak allocated | 7.68 GiB scoring/validation, 8.70 GiB masking (cap 10 GiB) |
| Container restarts / stage retries | 0 |
| Same-seed rerun (`score_0`, all corpora, top-25% MLP sets) | Jaccard 1.000 (criterion >= 0.99) |

## Scorer validation (gate)
200 units per corpus (100 top-scored + 100 random), each mean-ablated alone at runtime (fp32), true loss change on 16 sequences versus the first-order estimate.

| Corpus | Base loss | Spearman | Pearson | Gate (>= 0.70) |
|---|---|---|---|---|
| wiki | 2.839 | **0.783** | 0.392 | pass |
| python | 1.750 | **0.550** | 0.252 | **fail** |

The first-order (Taylor) estimate ranks single-unit effects only moderately. The low Pearson values show the magnitudes are predicted poorly even where the ranks agree.

## 0a — Overlap (primary: Taylor score, MLP neurons)
DSI = 1 − J_cross / sqrt(J_within(a)·J_within(b)); 95% bootstrap CI over the five subsets; "shuffled" is the same statistic on token-shuffled copies (2 subsets per corpus). Random sets would give Jaccard 0.053 / 0.143 / 0.333 at 10 / 25 / 50%.

Within-corpus Jaccard at 25% (noise ceiling): python 0.754, javascript 0.765, biomed 0.802, maths 0.833, wiki 0.817.

| Pair | Type | 10% DSI [CI] | 25% DSI [CI] | 50% DSI [CI] | 25% shuffled DSI | shuffled / real at 25% |
|---|---|---|---|---|---|---|
| python–biomed | far | 0.720 [0.713, 0.728] | **0.608** [0.600, 0.614] | 0.425 [0.418, 0.430] | 0.554 | 0.91 |
| python–maths | far | 0.657 [0.645, 0.671] | **0.514** [0.501, 0.528] | 0.345 [0.336, 0.357] | 0.443 | 0.86 |
| biomed–maths | far | 0.727 [0.725, 0.730] | **0.625** [0.622, 0.627] | 0.454 [0.452, 0.455] | 0.524 | 0.84 |
| python–javascript | near | 0.175 [0.164, 0.187] | **0.131** [0.121, 0.140] | 0.098 [0.090, 0.106] | 0.206 | — |
| python–wiki | | 0.720 | 0.615 | 0.440 | 0.539 | |
| biomed–wiki | | 0.671 | 0.571 | 0.400 | 0.383 | |
| maths–wiki | | 0.731 | 0.634 | 0.457 | 0.504 | |

Spearman correlation of the full mean MLP score vectors: python–javascript 0.948; far pairs 0.55–0.73.

Robustness scores at 25%, MLP, far pairs (DSI): Fisher 0.611 / 0.515 / 0.629; gradient-free activation score 0.511 / 0.445 / 0.522. Same ordering, same near-pair contrast (python–javascript 0.109 and 0.212).

Attention heads (descriptive only): linear-attention value heads show the same pattern with wider intervals (far pairs 0.47–0.55 at 25%, python–javascript 0.16). The 48 full-attention heads are too few for stable intervals (CIs span 0.2–0.5 at 25%).

## 0b — Functional check (runtime masking, bf16 forward, 128 held-out sequences per corpus)
Baseline losses (nats): python 1.694, javascript 1.673, biomed 2.342, maths 1.237, wiki 3.178.

Loss on each corpus when the top fraction of **all** unit types is kept by one corpus's score and the rest mean-ablated:

| Keep by \ eval on | python | javascript | biomed | maths | wiki |
|---|---|---|---|---|---|
| **50%** python | **4.51** | 4.48 | 5.69 | 4.09 | 6.60 |
| 50% javascript | 5.15 | 5.11 | 6.43 | 4.53 | 7.32 |
| 50% biomed | 6.65 | 6.95 | **5.38** | 5.60 | 6.81 |
| 50% maths | 5.66 | 5.40 | 6.43 | **3.89** | 6.98 |
| 50% wiki | 5.92 | 5.91 | 5.87 | 4.62 | 6.57 |
| 50% random | 9.82 | 9.66 | 9.39 | 8.23 | 9.94 |
| 25% python | 8.04 | 8.15 | 7.90 | 6.51 | 8.46 |
| 25% biomed | 9.29 | 9.53 | 8.19 | 7.72 | 8.73 |
| 25% maths | 8.39 | 8.36 | 8.05 | 6.13 | 8.78 |
| 25% wiki | 8.28 | 8.36 | 8.33 | 6.85 | 8.76 |
| 25% random | 14.27 | 14.19 | 13.87 | 12.86 | 14.28 |

Functional gain, gain(c, f) = (L_wiki − L_c) / L_wiki on corpus c:

| | 10% | 25% | 50% |
|---|---|---|---|
| python | 0.013 | 0.030 | **0.238** |
| biomed | 0.050 | 0.018 | 0.084 |
| maths | −0.049 | **0.105** | **0.158** |

MLP-only masking at 25% (descriptive; all heads untouched): keeping python-scored neurons gives python loss 2.71 vs 3.54 with wiki-scored neurons (baseline 1.69); maths 2.28 vs 3.23 (baseline 1.24); biomed 3.76 vs 4.38 (baseline 2.34); random 25% gives 8.0–9.1 everywhere.

## Pre-registered criteria
| Outcome | Criterion | Measured | Result |
|---|---|---|---|
| Inconclusive | Scorer Spearman < 0.70 on either corpus | python 0.55 | **triggered** |
| Falsified | DSI upper CI < 0.10 for every far pair at every fraction | min upper CI 0.357 | not triggered |
| Falsified | all nine functional gains <= 0.02 | max 0.238 | not triggered |
| Downgraded | shuffled DSI >= 80% of real DSI for any far pair at 25% | max ratio 0.91 (all three pairs) | **triggered** |
| Pass 1 | DSI >= 0.20 for two of three far pairs at 25% | 0.608, 0.514, 0.625 | would pass |
| Pass 2 | DSI(python, javascript) < DSI(python, biomed) at 25% | 0.131 < 0.608 | would pass |
| Pass 3 | gain >= 0.10 at 25% or 50% for some domain | python 0.238, maths 0.158, maths 0.105 | would pass |

By the protocol's own rules the inconclusive gate takes precedence: the pass conditions are not claimed.

## What can and cannot be said
**Verified by this run**
- The measurement is reproducible on this ROCm stack (same-seed rerun identical; freeze intact; no retries).
- Top-k MLP sets chosen by the Taylor score differ far more across domains than between subsets of one domain, and python–javascript is much closer than any far pair. The intervals are narrow because the noise ceiling is well above the cross-domain overlap.
- Keeping units by a domain's own score is functionally better than keeping by wiki's score, and much better than random, at 50% of units (python 24%, maths 16% lower loss) and for maths at 25%.
- The single-unit first-order estimate is only a moderate predictor of true ablation effects (Spearman 0.55–0.78), below the pre-set gate on python.

**Inference (not established)**
- The token-shuffle control shows that 84–91% of the DSI at 25% is reproduced by bag-of-tokens input. The unit sets the scorer selects are therefore largely those that handle each domain's vocabulary and surface statistics; how much is sequence- or reasoning-specific cannot be read from this run.
- All masked configurations are severely degraded (loss 4–10 nats against baselines of 1.2–3.2), so the functional gains compare two broken models. They show the score carries domain information; they do not show that a domain subset can function on its own.

**Speculation**
- The validation gate may be failing partly through design rather than the scorer: 100 of the 200 units are random, with true effects near zero on 16 sequences, so rank agreement among them is dominated by measurement noise. Testing that would be a change to the protocol and needs approval.
- Head units may carry domain information too (linear-attention DSI 0.47–0.55), but with 8–16 heads per layer the measurement is too coarse to say.

## Deviations from the protocol
None in the scientific definitions. The run was stopped once on request and resumed from checkpoints; the resumed outputs were produced by the same frozen code and inputs (rerun Jaccard 1.0 across the stop).

## Not done, pending approval
- Any change to the scorer or the validation design (needed to lift the inconclusive gate).
- Structured pruning, recovery training, or any Step 1 work.
