# 09 — Step 0 v3 Results: Group-Level Gate Failed on wiki; Taylor Family Closed

**Status:** v3 run 16 Nov 2026 (21:35–22:54 UTC) under commit `9ed1491`, protocol `08-step0-v3-proposal.md` with the frozen clarifications of its §2a. **Formal outcome: stop condition 1 — V2′ failed; the Taylor scorer family (Taylor, Fisher, signed variants) is closed for this model, as pre-registered.** C2 did not run. v1 and v2 artifacts, thresholds and verdicts are unchanged.

## Run record
| | |
|---|---|
| Stages run | `design_v3.py` (CPU), `validate_v3.py` (V2′ primary + 512-unit diagnostic), `analyze_v3.py --stage scorer` (exit 10) |
| Not run | `mask_eval_v3.py` (C2), final `analyze_v3.py` |
| GPU time | 1 h 19 min (budget 1.2 h) |
| Retries | 0 |
| Peak VRAM | 8.59 GiB (cap 10) |
| Weights | fingerprint `7d850216…` before and after; identical to v1/v2 |
| Freeze | v1 config/code, v3 config/code, 37 v1 inputs, `design_v3.json` (exact group identities, sequence indices 128–151, token hash); no mismatch |
| Design | 48 primary groups of 64 and 12 secondary groups of 512 per corpus; 80 v2 groups excluded; sequence rows re-hashed before measurement |
| Outputs | `experiment/Scalpel-Method/step0-overlap/results/step0-v3-run-2026-11-16/` |

Smoke run and kill-resume checks (group stage killed after 3 groups, C2 stage after 2 rows) produced outputs byte-identical to a clean run before the real run.

## Verdict against the registered criteria
Gate: Spearman(sum of unsigned production score, true group loss change) ≥ 0.80 on all three corpora **and** strict top-vs-bottom separation per corpus, primary 64-unit groups only.

| Corpus | Spearman, 48 groups | ≥ 0.80 | Separation (ties fail) | Groups with true effect < 0 |
|---|---|---|---|---|
| wiki | **0.7987** | **no** | yes (top 0.161–0.311 vs bottom −0.0001–0.0009) | 3 |
| python | 0.8976 | yes | yes (0.283–0.408 vs 0.0001–0.0010) | 1 |
| biomed | 0.9523 | yes | yes (0.230–0.339 vs 0.0002–0.0008) | 0 |

`scorer_accepted = false`. wiki misses the threshold by 0.0013. The rule was fixed before the run and is applied as written; the proposal's §2a.9 forbids any post-hoc adjustment, and none is made.

### Diagnostics (registered as diagnostics, not gates)
| Corpus | Band-rank Spearman (baseline) | 512-unit groups Spearman (12) | 512-unit top window median / bottom |
|---|---|---|---|
| wiki | 0.790 | 0.972 | 0.517 / 0.0046 |
| python | 0.904 | 0.944 | 0.760 / 0.0031 |
| biomed | 0.949 | 0.986 | 0.593 / 0.0036 |

Per-band median true effect is monotone on all three corpora (wiki 0.253 → 0.044 → 0.0078 → 0.0023 → 0.0013 → 0.0004 nats from top to bottom band; python 0.332 → 0.0003; biomed 0.265 → 0.0006).

**Group overlap (§2a.5).** Per corpus: about 2,470 distinct units across the 48 primary groups; 235–243 units appear in more than one group, with maximum multiplicity 8, all in the 86-unit top band (8 groups of 64 drawn from 86 units; pairwise Jaccard up to 0.66 within that band, mean 0.016 overall; 87–91 of 1,128 pairs share any unit). The eight top-band groups are therefore near-replicates of one set, not eight independent observations; their tight true-effect range (e.g. wiki 0.16–0.31) partly reflects that. The 512-unit groups share units in 6 pairs per corpus (the top-1% window has 860 units for 2 groups of 512).

## Post-hoc diagnostics (CPU, after the verdict; not part of it)
| | wiki | python | biomed |
|---|---|---|---|
| Bootstrap 95% CI of Spearman (2,000 resamples of groups) | [0.575, 0.931] | [0.776, 0.949] | [0.900, 0.970] |
| Bootstrap fraction below 0.80 | 0.49 | 0.05 | 0.00 |
| Within-band Spearman (8 groups each), range | −0.29 to 0.31 | −0.69 to 0.26 | −0.33 to 0.38 |
| Cross-band inversions (higher band, lower true), of 960 pairs | 108 | 61 | 23 |
| Pearson of log predicted vs log true | 0.76 | 0.93 | 0.98 |

Reading: the production score orders groups **between** bands (effects spanning three orders of magnitude) and carries essentially no ordering **within** a band on any corpus. The rank correlation over 48 groups is therefore dominated by band structure, which is why it tracks the band-rank baseline (0.79 vs 0.80 on wiki). On wiki, 11% of cross-band pairs are inverted, mostly among the middle and lower bands where true effects are 0.0004–0.008 nats and groups from adjacent bands overlap in effect. The 48-group estimate on wiki is imprecise (bootstrap width 0.36); the registered test was not powered to resolve 0.80 from 0.79, and that was not known when the threshold was set.

## What this establishes and what it does not
- **Established (registered):** V2′ fails under its own rule. The Taylor scorer family is closed for this model. The method as written in `03`/`04` (Taylor-scored per-layer top-fraction sets) cannot be carried into Step 1 on the strength of any validation performed in v1–v3.
- **Established (descriptive, all three versions):** the unsigned production score separates high-effect from low-effect MLP groups by orders of magnitude on every corpus tested, and this replicated prospectively on fresh groups, held-out sequences and a new corpus (biomed, the strongest). It does not order groups of similar score. Per-unit ranking fails for large-effect units (v1, v2). Signed first-order group prediction fails (v2).
- **Not established:** whether coarse band-level selection is sufficient for a domain module (that is a Step 1 question that this protocol was never designed to answer); anything about attention heads (MLP only throughout); anything about 896-unit per-layer sets (the 512-unit diagnostic is strong, 0.94–0.99, but was pre-registered as diagnostic and its status does not change); whether domain structure is vocabulary (C2 did not run; C1/C3 from `07` remain the only evidence, and they point against pure vocabulary).
- **Prospective replication, not independent validation (§2a.4):** the predictor was chosen after v2; v3 was its first fresh test, and it did not pass.

## Options (for decision; none started)
1. **Accept the closure.** Feasibility of the Scalpel Method with a Taylor-family scorer is not demonstrated in this model; record as the Step 0 result.
2. **A non-Taylor scorer under a new protocol (v4, separate approval).** The one thing that has replicated is that *measured* group ablation effects are informative and cheap (0.55 s per group-sequence). A scorer that is itself an ablation measurement (e.g. per-layer block ablation at the granularity the method would actually use) is not a Taylor variant and is not excluded by §2a.9, but it is a different method and a different cost model (0.3–0.5 GPU-h per corpus per fraction at 24 sequences), and it would need its own pre-registered gate and a power analysis so that a threshold is not set at the resolution limit again.
3. **Stop Scalpel work here** and return to the other MELM hypotheses in `02`.

## Not done, pending approval
- C2, any v4 protocol, Step 1 design, pruning, training.
