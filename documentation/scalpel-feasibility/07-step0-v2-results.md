# 07 — Step 0 v2 Results: Scorer Rejected at Group Level

**Status:** v2 validation run 16 Nov 2026 (01:19–04:00 UTC) under commit `f90f77c`, protocol `06-step0-v2-proposal.md`. **Formal outcome: stop condition 2 — scorer rejected for set selection.** C2 (the functional vocabulary test) did not run, as pre-registered. v1 definitions and the v1 verdict (`05`, inconclusive) are unchanged.

Everything below the "Verdict" section that is labelled *post-hoc* was computed on CPU from the saved outputs after the verdict and is diagnostic only. It does not alter the verdict.

## Run record
| | |
|---|---|
| Stages run | `validate_v2.py` (V1 + V2), `analyze_v2.py --stage scorer` (exit 10, stop) |
| Stages not run | `mask_eval_v2.py` (C2), final `analyze_v2.py` |
| GPU time | 2 h 41 min (V1 + V2 incl. design pass), vs 2.4 h budgeted |
| Driver retries | 0; container stayed up |
| Peak VRAM | 8.70 GiB (cap 10) |
| Weights | fingerprint `7d850216…05df4d` before and after, identical to v1 |
| Freeze | `freeze.json` covers v1 config/code, v2 config/code, 37 v1 input artifacts, data; no mismatch |
| Kernels installed / weights modified / training | none |
| Outputs | `experiment/Scalpel-Method/step0-overlap/results/step0-v2-run-2026-11-16/` (tracked copy of `artifacts/run_v2/`) |

Side note: before this run the container could not start because the user's other container `rocm-AgentIShip` held port 8000; it was stopped with the user's approval and has not been restarted.

## Verdict against the pre-registered criteria (`config_v2.json`)
| Test | wiki | python | Criterion | Result |
|---|---|---|---|---|
| V1 split-half reliability of true effect | 0.894 | 0.748 | ≥ 0.60 on both, else design unfit | **passes** (design fit) |
| V1 Spearman(signed first-order, true), 150 units | 0.976 | 0.563 | reported | — |
| V1 disattenuated Spearman | 1.03 | 0.651 | ≥ 0.70 accept / ≥ 0.50 caveat | python in caveat range |
| V1 sign agreement | 93% | 79% | reported | — |
| V2 Spearman(predicted, true), 40 groups | **0.398** | 0.875 | ≥ 0.80 on both | **fails on wiki** |
| V2 monotonic (every top-band group > every bottom-band group) | true | true | must hold | passes |
| V2 interaction ratio, median true/predicted | 1.84 | 5.16 | reported | strongly non-additive |

`scorer_rejected = true` → stop condition 2. No `scorer_accepted`, no caveat path, no C2.

CPU-only tests that ran regardless (from the v1 score tensors):
- **C1** (same-units criterion, 25% MLP): Jaccard(real, shuffled) / J_within = 0.51 python, 0.50 javascript, 0.40 biomed, 0.42 maths, 0.44 wiki; threshold 0.80. **Not vocabulary-driven on any corpus** by this criterion. (Values were pre-stated in `06` §3 as 0.40–0.50.)
- **C3** (layer histogram of real-only units, python): 209–497 per layer, spread across all 24 layers, fewest in layers 0 and 23. Not localised to embedding/unembedding layers.
- **V3** (selection vs random, nats, from the v1 0b grid): all-units 10% 4.9–6.2; 25% 5.5–6.7; 50% 3.4–5.3; MLP-only 25% 4.3–5.9. Score-selected sets beat random sets on every corpus.

## What the measurements show
1. **The validation design resolves the effects.** Split-half reliability 0.89 / 0.75 means 24 sequences are enough; the failure is not measurement noise. V1 includes every sampled unit; nothing was excluded.
2. **Per-unit prediction is corpus-dependent.** On wiki the signed first-order estimate orders 150 units from six bands almost perfectly (0.976); on python it is 0.563, and the damage is concentrated in the top 0.1% band (per-band Spearman 0.42; every other band 0.90–0.995). This confirms the v1 diagnosis: the first-order estimate fails for large-effect units, where the python top band has a median true effect of 2.7e-3 nats but a median predicted effect of about zero.
3. **Group effects are far from additive.** Ablating 64 units together raises loss by a median 1.8× (wiki) to 5.2× (python) the sum of the single-unit estimates; in the top band the ratio is 4–16× on python and up to 48× on wiki. Several groups whose predicted sum is negative (first-order says loss should fall) raise loss by 0.1–0.19 nats. The signed sum of first-order terms is therefore not a usable group predictor, and on wiki this breaks the ranking (0.398).
4. **Band-level ordering is intact.** Per-band median true group effect is monotone on both corpora (wiki 0.194 → 0.0011; python 0.309 → 0.0003 nats from top to bottom band), and the top-vs-bottom monotonicity check passes.

## Post-hoc diagnostic (CPU, not part of the verdict)
Spearman with the true group effect, same 40 groups per corpus, for alternative predictors that were *not* pre-registered:

| Predictor | wiki | python |
|---|---|---|
| signed sum of first-order estimates (the registered one) | 0.398 | 0.875 |
| absolute value of that sum | 0.782 | 0.740 |
| sum of the production score (mean \|Taylor\| over 5 subsets) | 0.891 | 0.916 |
| band rank alone | 0.888 | 0.921 |

Interpretation (inference, not verified by a pre-registered test): the production score, which is unsigned and averaged over 1,280 sequences, orders groups about as well as the band they came from, and both would have cleared 0.80. The registered V2 predictor was the signed 24-sequence estimate, chosen so prediction and measurement used identical inputs; its sign is what fails. Whether an unsigned, pooled predictor passes a *fresh* group test on new groups is an open question that needs a new protocol version; it cannot be claimed from this run, because the predictor was chosen after seeing the data.

Also post-hoc: on wiki, 11 of the 25 top-band single units *reduce* loss when mean-ablated (true effect < 0), and the signed estimate predicts this correctly (that is why V1 wiki is 0.976). The production score ranks by magnitude and so cannot distinguish harmful from helpful units; at 25% MLP keep this means the kept set includes units whose removal would help.

## Implications for feasibility (as of this run)
- Under the v2 protocol as registered, the Taylor path is closed: stop condition 2 says "Taylor-based selection is unreliable for this model; Step 0 cannot be passed with this scorer. Any replacement scorer is a new protocol."
- The v1 pass conditions (DSI, near-pair, functional gain) remain measured but unclaimable.
- The vocabulary question is still open: C1 and C3 point against a pure-vocabulary explanation, but the decisive C2 test did not run and should not be run under a rejected scorer.
- The evidence does not say the hypothesis is false. It says the first-order scorer's sign and additivity assumptions fail for this hybrid model, while rank-band membership is informative. A v3 protocol would need, at minimum: an unsigned or group-level predictor fixed before measurement, fresh groups, and the same stop rules. Budget for a V2-only re-test is about 0.5 GPU-h per corpus pair. This needs separate approval.

## Not done, pending approval
- Any v3 protocol (replacement scorer or predictor).
- C2 functional vocabulary test.
- Structured pruning, recovery training, Step 1.
