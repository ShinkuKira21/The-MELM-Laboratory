# 08 — Step 0 v3 Proposal: Group-Level Validation of the Production Score

**Status: approved and executed 16 Nov 2026 (commit `9ed1491`); outcome in `09-step0-v3-results.md` (stop condition 1: V2′ failed on wiki, 0.799 < 0.80; Taylor family closed; C2 not run).** Clarifications in §2a were frozen before execution. v1 (`04`/`05`) and v2 (`06`/`07`) are unchanged. v3 is a separate version with its own config, scripts and output directory.

Purpose: v2 rejected the *signed 24-sequence first-order sum* as a group predictor (stop condition 2). The score the method actually consumes for set selection is different: the unsigned production score (mean |Taylor| over 1,280 sequences), used only through per-layer top-fraction membership. v3 tests that predictor, fixed in advance, on groups and sequences that no previous version has touched. If it passes, C2 (the functional vocabulary test, unchanged from `06`) runs. If it fails, the Taylor family is closed for this model.

## 1. Why a v3 is justified and what it may not claim

Post-hoc CPU analysis of the v2 groups (`07` §"Post-hoc diagnostic", extended here with the stored Fisher and signed scores) gives Spearman with the measured group effect:

| Pooled predictor, summed over the 64 units of each group | wiki | python |
|---|---|---|
| signed 24-seq first-order sum (v2, registered) | 0.398 | 0.875 |
| **production score: mean \|Taylor\|, 5 subsets** | **0.891** | **0.916** |
| mean Fisher (s²), 5 subsets | 0.894 | 0.922 |
| signed mean Taylor, 5 subsets | 0.487 | 0.829 |
| band rank only | 0.888 | 0.921 |

Two things follow. (a) The sign is what breaks group prediction: unsigned pooled scores work, signed ones do not, on both corpora. (b) Unsigned scores are blind to units whose *removal helps* (on wiki, 11 of 25 top-band units lower the loss when mean-ablated; per-unit Spearman of the production score with the signed true effect is only 0.17 on wiki). That blindness is a known cost of the method and is left in; v3 measures whether it matters at the set level, not whether it exists.

These numbers were obtained after seeing the v2 data, so they justify the choice of predictor and nothing else. v3's claim rests only on fresh groups and held-out sequences.

## 2. Design

### V2′ — Group test of the production score (GPU)
- **Predictor (fixed now):** for a group G, P(G) = Σ_{u∈G} production_score(u), where production_score is the mean Taylor score over the five `score_*` subsets, exactly as `validate_v2.production_score()` computes it from the existing tensors. No sign, no re-scoring.
- **Corpora:** wiki, python, **biomed** (adds one far-pair domain with a different vocabulary profile; v2 used two).
- **Sequences:** `eval` subset, sequences 128–151 (24 sequences). These were used by no scoring run (scores come from `score_*`) and by no masking run (`mask_eval` uses `eval[:128]`), so prediction and measurement share no data. fp32, forward batch 4, as v1/v2.
- **Groups:** 48 per corpus of 64 MLP units, 8 per band from the same six production-score bands as v2, drawn with a **new seed** (`seed + 1`) and rejected if identical to any v2 group. Bands are a property of the predictor's rank and are not a second predictor; the gate is the Spearman over all 48 groups.
- **Measured:** mean loss change over the 24 sequences when the group is mean-ablated together, as v2.
- **Secondary (diagnostic only, not gated):** 12 groups per corpus of 512 units, 2 per band, to check that the ordering holds at a size closer to the fractions actually used (896 units per layer at 25%). Same sequences.

### V1 — not repeated
Per-unit ordering was characterised twice (v1, v2) and is not what the method uses. v3 declares the scorer **set-level only** by construction; any later use that depends on per-unit ranks is out of scope.

### C2 — Functional vocabulary test
Unchanged from `06` §3 and `mask_eval_v2.py`: 20 rows (5 corpora × {all, mlp} × {25%, 50%}) with keep sets chosen from the token-shuffled scores, evaluated on own `eval[:128]` and wiki, bf16. Runs only if V2′ accepts. C1 and C3 already computed (`07`); they stand.

### Criteria (fixed before execution)
| Outcome | Criterion |
|---|---|
| Scorer accepted for set selection (group-level, see §2a.1) | V2′ Spearman ≥ 0.80 on all three corpora **and**, per corpus, every top-band primary group's true effect strictly exceeds every bottom-band primary group's (ties fail) |
| Scorer rejected; Taylor family closed | otherwise |
| C2 outcomes | as `06`: vocabulary-only if all own-domain MLP ratios ≥ 0.98; sequence computation if ≥ 2 of 3 far-pair domains ≤ 0.90 at 25% or 50%; indeterminate between |

The 0.80 threshold is kept from v2 rather than tuned to the post-hoc 0.89–0.92. A third corpus is added so that passing requires generalising beyond the two corpora on which the predictor was chosen.

## 2a. Clarifications frozen before execution (approval conditions)
1. **Scope of a pass.** A passing V2′ establishes *aggregate group-level predictive validity* of the unsigned production score for 64-unit MLP groups on the three corpora. It does **not** establish optimal per-unit ranking, optimal 25%/50% set selection, or the behaviour of 896-unit (25%-per-layer) selection. These claims are kept separate in every report; `analyze_v3.py` writes this scope statement into the verdict.
2. **Frozen identities.** `design_v3.py` (CPU, run first) writes the exact unit identities of every group (global MLP index and (site, unit) pairs), the predicted effect per group, the explicit evaluation-sequence indices and a SHA-256 of those token rows into `design_v3.json`. Every later stage hashes that file into `freeze.json`, so identities are frozen as data, not only as seeds. `validate_v3.py` re-hashes the sequence rows before measuring.
3. **Held-out check (done).** `eval` sequences 128–151 are read by no previous stage: `mask_eval.py` and `mask_eval_v2.py` read `eval[:128]`; scoring reads `score_*`; preflight and the perf probe read `ref`; the v2 validation read `score_0[:24]`; the CPU diagnostics in `07`/`08` read only saved JSON and score tensors. Verified by inspection of every script on 16 Nov 2026.
4. **Prospective replication, not fully independent validation.** The predictor was chosen after seeing the v2 groups (§1). V2′ is therefore a *prospective replication on fresh groups, held-out sequences and one new corpus* of an effect first seen post hoc, not a scorer validation designed before any data. A fully independent validation would require a predictor fixed before any ablation data existed; v1's did not survive. This distinction is carried into the results document.
5. **Group overlap.** Groups are drawn independently within a band, so a unit can appear in several groups, especially in the 86-unit top band (8 groups of 64 drawn from 86 units necessarily overlap heavily). `analyze_v3.py` records per corpus: distinct units, units in more than one group, maximum multiplicity, pairwise Jaccard (max, mean) and the number of overlapping pairs, for primary and secondary groups. Interpretation: overlapping groups are not independent observations; the Spearman over 48 groups is reported as is (the gate), and the band-level medians and the number of effectively distinct top-band groups are reported alongside so correlated groups are not read as independent replication.
6. **Separation criterion.** The top-versus-bottom requirement applies to the primary 64-unit groups only, per corpus: every top-band group's true effect must be strictly greater than every bottom-band group's. Ties fail (strict inequality in code). The 512-unit groups are diagnostic only.
7. **Band-rank baseline.** Spearman(band rank, true effect) is reported per corpus as a diagnostic baseline, since post hoc it matched the production score (0.888/0.921 vs 0.891/0.916). It is not an acceptance gate; no gate is added.
8. **512-unit diagnostic.** Preregistered as diagnostic; its status will not change after results are seen. Window composition changed from the draft ("2 per band") because bands 0 and 1 hold 86 and 774 units, fewer than 512: the 12 groups per corpus are drawn 2 each from six rank windows (top 1%, 1–5%, 5–25%, 25–50%, 50–75%, 75–100%). Fixed before execution.
9. **No rescue.** If V2′ fails, the Taylor scorer family (Taylor, Fisher, signed variants) is closed for this model; no post-hoc scorer is introduced.

## 3. Stopping conditions
1. **V2′ fails on any corpus:** stop. Report as negative; no further scorer variants will be proposed from this data (Fisher is numerically equivalent here and would not be an independent test).
2. **V2′ passes, C2 vocabulary-only:** stop; negative result for the strong Scalpel hypothesis at this granularity, as `06` §6.3.
3. **V2′ passes, C2 indeterminate:** stop and report; one further control proposed for approval.
4. **V2′ passes, C2 shows sequence computation:** Step 0 passed under v3. v1's measured DSI, near-pair and functional-gain conditions become claimable **with the set-level-only caveat**. Step 1 design proposed for separate approval. No pruning or training follows.

## 4. Reuse and budget
| Artifact | Use |
|---|---|
| `artifacts/run/scores/*.pt` | production score and bands; shuffled scores for C2 |
| `artifacts/run/ref_means.pt`, `mask_eval.json` | masking means; C2 baselines |
| `artifacts/data/*.pt` | `eval[128:152]` for V2′, `eval[:128]` for C2 |
| `artifacts/run_v2/validation_v2.json` | group-identity exclusion; sign-blindness caveat |

Rates from preflight and v2 (0.93 s/seq fp32 forward; 0.42 s/seq bf16). v2 ran 10% over its estimate; a 15% margin is applied.

| Test | Work | GPU time | Peak VRAM |
|---|---|---|---|
| V2′ primary | 144 groups × 24 seq | 0.9 h | 7.7 GiB |
| V2′ secondary (512-unit groups) | 36 × 24 seq | 0.3 h | 7.7 GiB |
| C2 (if accepted) | 20 rows × 2 targets × 128 seq | 0.7 h | 8.7 GiB |
| **Total** | | **1.2 h, or 1.9 h with C2** | ≤ 8.7 GiB |

## 5. Implementation (on approval)
- `config_v3.json` (predictor, corpora, sequence range, seeds, group sizes, criteria), `validate_v3.py` (a copy of `validate_v2.py` with the per-unit stage removed and the predictor replaced), `analyze_v3.py`, `run_step0_v3.sh`; outputs in `artifacts/run_v3/`. `mask_eval_v2.py` reused unchanged, pointed at `run_v3`.
- Freeze record extends v2's: v3 config/code, the v1 inputs, and the weight fingerprint. Per-group checkpoints; the smoke and kill-resume tests are repeated on `artifacts/smoke_v3` before the real run.
- No kernels installed, no weights modified, no training, no container changes.

## 6. What this cannot settle
- Whether sign-blind selection hurts in practice is answered only indirectly, through C2 and the v1 functional gains; a signed selection rule would be a new scorer and a new version.
- Attention heads are not validated: v1–v3 validate MLP units only. Head selection enters the `all`-scope rows of C2 unvalidated; the MLP-only rows are the gated ones, as in `06`.
- Nothing here bears on Step 1 (whether a selected set can run alone), only on whether the sets are worth building.
