# Findings A — Why the Taylor Scorer Failed Step 0 (v1–v3)

**Lane:** Worker A, branch `research/taylor-analysis`, baseline `0146291`. **Scope:** explanatory only. The Taylor family stays closed for `Qwen3.5-0.8B`; the v1–v3 verdicts are not re-gated or reinterpreted, and no scorer, threshold or gate is proposed here.

**Labels.** Every claim carries one of three labels: **[Confirmed observation]** (reproducible from the artifacts with the script below), **[Post-hoc interpretation]** (my reading of confirmed numbers; all of it was formed after seeing the data), **[Untested hypothesis]**. Literature statements additionally say how far the source was checked.

## 1. Question
Why did the first-order (Taylor) importance scorer fail its validation gate in v1 (per-unit ordering, python 0.55), v2 (signed group sum, wiki 0.398) and v3 (unsigned group sum, wiki 0.799)?

## 2. Data and methods
One CPU script, `experiment/Scalpel-Method/analysis/taylor/analyze_taylor.py`; its full output is `…/analysis/taylor/output/analysis_output.txt` (tables cited below as *out §n*). It reads only the stored score fields (`taylor` = mean |s|, `signed` = mean s, `fisher` = mean s², five subsets × 256 sequences per corpus), `validation_v2.json` (150 single units and 40 groups of 64 per corpus, wiki and python, on `score_0[:24]`; per-sequence deltas for singles), `design_v3.json` + `validation_v3.json` (48 groups of 64 and 12 of 512 per corpus, wiki/python/biomed, on `eval[128:152]`) and the v1 `mask_eval.json`. No model, no GPU, no token data; `eval` 152–255 was not read; Worker B material was not read. The script first recomputes the registered statistics (0.799/0.898/0.952; 0.976/0.563; 0.398/0.875) and matches the record (*out §0*).

Notation: s = Σ_t (a − ā)·∂L/∂a per sequence, so the first-order predicted loss change is −s. **U** = sum of `taylor` over a group (the v3 predictor). **S** = sum of −`signed` (first-order predicted change, 1,280 sequences). "True" = measured loss change under mean-ablation. Bands are the six production-score rank bands of v2/v3.

## 3. Findings

### 3.1 Within-band versus between-band predictive power
**[Confirmed observation]** Inside a band the v3 predictor barely varies, while the measured effect varies widely. Groups are random 64-unit draws from one band, so their score sums concentrate: predicted max/min within a band is 1.03–1.15, whereas true max/min among positive-effect groups is 1.4–230. (*out §1*)

| v3, 64-unit groups | sd log10 predicted, within band | sd log10 true, within band | within-band Spearman (range over 6 bands) |
|---|---|---|---|
| wiki | 0.006–0.020 | 0.09–0.78 | −0.29 to 0.31 |
| python | 0.005–0.012 | 0.06–0.51 | −0.69 to 0.26 |
| biomed | 0.004–0.014 | 0.05–0.31 | −0.33 to 0.38 |

**[Confirmed observation]** Rank agreement rises steadily with the predicted spread of the compared set. Pairs of groups ordered correctly, by ratio of predicted scores: below 1.12× 0.42–0.59 (chance); 1.26–2× 0.75 / 0.79 / 0.90 (wiki / python / biomed); 2–10× 0.89 / 0.97 / 1.00; above 10× 0.97 / 1.00 / 1.00. Spearman over windows of adjacent bands: one band ≈ 0 (−0.10 to 0.05 mean), two bands 0.46 / 0.47 / 0.64, three 0.60 / 0.71 / 0.82, all six 0.80 / 0.90 / 0.95.

**[Confirmed observation]** Across bands, log true is roughly linear in log predicted with slope 1.7 / 2.3 / 2.0 (64-unit groups) and residual scatter of a factor 2.8 / 2.4 / 1.6. For 512-unit groups the scatter is a factor 1.34 / 1.35 / 1.14. The slope above 1 means the score compresses the real range: true/U falls from 0.5–1.5 in the top band to 0.04–0.11 in the bottom bands.

**[Confirmed observation]** The predictor's own within-band ordering is mostly reproducible across the five scoring subsets (mean pairwise Spearman 0.39–0.99, median about 0.8), so the predictor is not simply noisy there.

**[Confirmed observation]** For single units (v2, per-sequence data), the measured effect is well resolved in the top two bands (split-half reliability 0.96 / 0.93 wiki, 0.81 / 0.60 python; 92–96% of top-band units differ from zero by more than 2 SE) and poorly resolved below the top 25% (reliability 0.45 and 0.005 on wiki; 0–20% of units beyond 2 SE). In the resolved top band, the production score's Spearman with the signed true effect is 0.22 (wiki) and 0.48 (python); with the absolute true effect it is 0.76 and 0.52.

**[Post-hoc interpretation]** The within-band result is mainly a restriction-of-range effect created by the design, not evidence about noise: with slope ≈ 2 and a within-band predicted spread of 0.01 log10, the predictable part of the within-band variation is about 0.02 log10 against 0.05–0.8 of scatter. What the result does establish is that equal-score groups differ in true effect by a factor of 1.6–2.8 (1 sd), i.e. the group effect is not a function of the score sum at that resolution. The wiki gate statistic then equals the band-rank baseline because bands are all the predictor resolves.

**[Post-hoc interpretation]** "Noise or systematic" has a split answer. Top bands: systematic (truth is reliable, the predictor is stable, and they disagree; sign is the main reason, §3.2). Lower bands at the single-unit level: not decidable, because the truth is not resolved on 24 sequences. Group level: not decidable from stored data, because v2/v3 saved only the 24-sequence mean per group.

### 3.2 Sign blindness
**[Confirmed observation]** Loss-reducing units are common on wiki and rare on python among resolved units (*out §2*):

| v2 single units (150 per corpus) | wiki | python |
|---|---|---|
| true effect < 0 (all / beyond 2 SE) | 64 / 36 | 52 / 7 |
| true effect > 0 beyond 2 SE | 44 | 42 |
| top-0.1% band: negative of 25 (beyond 2 SE) | 11 (10) | 3 (2) |
| Spearman(production score, signed true) | 0.168 | 0.625 |
| Spearman(production score, \|true\|) | 0.908 | 0.833 |
| misordered pairs vs signed true, of 11,175 | 4,829 | 2,945 |
| … of which involve a negative-effect unit | 4,349 (90%) | 2,270 (77%) |
| misordered pairs vs \|true\| | 1,319 | 1,958 |
| misordered among pairs with both effects positive | 480 of 3,655 (13%) | 675 of 4,753 (14%) |

So at the unit level, ignoring sign accounts for 73% of the production score's pair misorderings on wiki (4,829 → 1,319) and 34% on python (2,945 → 1,958). A residual 13–14% misordering remains among purely positive pairs on both corpora.

**[Confirmed observation]** The first-order sign is sequence-consistent on wiki and not on python/biomed. Median |signed|/taylor (1 = same sign on every sequence) over all units of the top band: wiki 0.98, python 0.34, biomed 0.32; in the bottom half 0.08–0.15 on every corpus. For python's 25 sampled top-band units the *true* effect is consistent across sequences (median |mean δ|/mean|δ| 0.87, 17% of sequences negative) while the first-order term is not (0.33); the 24-sequence signed prediction gets the sign right for 60% of them, against 100% on wiki.

**[Confirmed observation]** At group level the signed first-order mass almost entirely cancels: median |S|/U is 0.01–0.20 in every band and corpus, and 44–55% of units in a group have a first-order prediction that ablation *lowers* loss (23–38% in the top two python/biomed bands). S is negative for 66 of the 144 v3 groups, yet the true effect is negative for 4. In v2, 27 of 80 groups had a negative registered 24-sequence prediction and 24 of those raised the loss.

**[Confirmed observation]** v3 misordered group pairs under U (of 1,128): wiki 193, of which 66 involve one of the three negative-effect groups; python 153 (14); biomed 104 (0). Same-band pairs account for 85 / 92 / 81 of them; different-band pairs for 108 / 61 / 23.

**[Post-hoc interpretation]** Sign plays two different roles. (a) Per unit on wiki it is real information the unsigned score discards: about 40% of wiki's strongest units help when removed, and the signed estimate sees this (v2 0.976). (b) Per group the signed sum is a small difference of two large cancelling masses (1–20% of U), so its sign is fragile, while the true group effect is almost always positive. That is why the signed sum failed in v2 and why taking magnitudes "fixed" the group ranking post hoc. On wiki, a third of the v3 misorderings trace to three negative-effect groups that an unsigned predictor cannot place.

**[Post-hoc interpretation]** In the lower bands `taylor` = mean|s| measures the per-sequence fluctuation of a term whose mean is near zero (|signed|/taylor ≈ 0.1). It therefore overstates low-band units relative to top-band ones, which is the slope > 1 of §3.1.

### 3.3 Group interactions and additivity
**[Confirmed observation]** v2 lets *true* single-unit effects be compared with *true* 64-unit group effects on the same 24 sequences, band by band (25 random singles per band give an estimate of the band mean; *out §3*):

| band | wiki: 64 × mean true single [bootstrap 95% CI] | wiki: mean true group | python: 64 × mean true single [CI] | python: mean true group | 64 × mean first-order single (wiki / python) |
|---|---|---|---|---|---|
| top 0.1% | 0.178 [−0.045, 0.408] | 0.213 | 0.282 [0.149, 0.471] | 0.302 | 0.076 / −0.019 |
| 0.1–1% | 0.028 [−0.023, 0.079] | 0.026 | 0.047 [0.025, 0.072] | 0.034 | 0.018 / 0.017 |
| 1–5% | 0.032 [−0.004, 0.088] | 0.006 | 0.010 [0.005, 0.015] | 0.007 | 0.007 / 0.004 |
| 5–25% | 0.00004 [−0.007, 0.007] | 0.005 | 0.001 [−0.002, 0.005] | 0.001 | −0.003 / −0.0007 |
| 25–50% | 0.0008 [−0.002, 0.004] | 0.002 | −0.0007 [−0.002, 0.0004] | 0.0006 | −0.0006 / −0.002 |
| 50–100% | −0.0004 [−0.002, 0.0008] | 0.0009 | −0.00007 [−0.001, 0.001] | 0.0004 | −0.001 / −0.0005 |

In ten of twelve cells the measured group effect lies inside the interval expected from adding true single-unit effects; the two exceptions (wiki 50–100%, python 25–50%) are just outside it, with the group above the additive expectation. The first-order sum, by contrast, is 11–14× too small in the top band (mean group prediction 0.015 / 0.027 against 0.213 / 0.302) and has the wrong sign in several lower bands.

**[Confirmed observation]** 64 → 512 units, v3, same sequences, same rank window: the per-unit true effect in 512-unit groups divided by that in 64-unit groups is 1.12 / 1.36 / 1.25 in the top 1% (wiki / python / biomed) and 0.76–1.08 in the 1–5%, 5–25% and 25–50% windows, except python 5–25% (2.8) and 25–50% (1.7). Each ratio rests on two 512-unit groups and eight 64-unit groups whose members differ several-fold, so ±50% is within sampling error.

**[Confirmed observation]** 64 → 64,512 units (the per-layer keep-25% drop set, measured in v1 0b; different sequences, bf16): adding v3 per-unit true effects by band over the dropped set gives 1.27 / 0.52 / 0.96 nats against a measured 1.66 / 1.02 / 1.42, a ratio of 1.3 / 1.9 / 1.5. The unsigned score sum of that set is 15.5 / 10.4 / 11.6, i.e. true/U ≈ 0.10–0.12.

**[Confirmed observation]** Layer composition. The top 0.1% band sits 78% (python) and 84% (biomed) in layer 23; on wiki 31% in layer 23 with layers 2 and 4 next. Lower bands spread over 13–20 effective layers. Within bands, the prediction error log(true/U) has no consistent relation to layer make-up: Spearman with units in layers 22–23 is 0.40 / 0.14 / 0.02 and with same-layer pair count −0.02 / 0.01 / 0.24 (12 uncorrected tests; only the wiki 0.40 stands out).

**[Post-hoc interpretation]** The v2 "interaction ratio" (true / first-order sum, median 1.8–5×) mixes two things. On this evidence most of it is the first-order estimate being wrong about *each unit's own* effect, in size and sign; the true effects themselves add up to within sampling error at 64 units, to within about ±35% at 512 in most windows, and to within a factor of 1.3–1.9 at 64,512. Interaction between co-ablated units exists (mild super-additivity in the top 1% and at full scale) but is the smaller term. The first-order approximation breaks at the single unit, for a finite mean-ablation step, not at the grouping step.

**[Post-hoc interpretation]** It breaks differently by corpus. On wiki the first-order term has the right sign and roughly the right size per unit (median |true|/production ≈ 1.0 in the top band) but half the strong units are loss-reducing, so sums cancel. On python and biomed the top band is essentially "last-layer neurons" whose first-order term flips sign between sequences and averages to about zero, while the real effect is consistently positive.

**[Untested hypothesis]** The python/biomed pattern is what a curvature-dominated effect would look like: last-layer MLP neurons write almost directly to the logits, cross-entropy is convex in the logits, so the second-order term of a finite ablation is non-negative whatever the gradient's sign. No Hessian or direct-effect quantity is stored, so this is not checked.

**[Untested hypothesis]** Wiki's loss-reducing top units could reflect units tuned to other distributions that are miscalibrated on wikitext, or the use of a five-corpus pooled reference mean. Nothing in the artifacts separates these.

### 3.4 Scalability
**[Confirmed observation]** At the granularity the method uses (top 25% per layer, 896 of 3,584), the decision boundary lies where the score is nearly flat: the score ratio between within-layer ranks 20% and 30% is 1.17 / 1.13 / 1.14 (median over layers; range 1.08–1.47), and the median kept unit scores only 1.9 / 1.7 / 1.7× the median dropped unit. All 4,301 units of the global top 5% are kept on every corpus; the remaining 17,203 kept units (80% of the set) come from the 5–25%, 25–50% and 50–100% global bands, and the 8,592 units within ±5% of the boundary come only from those bands. Between two 256-sequence scoring subsets the kept set has Jaccard 0.82 / 0.75 / 0.80. First-order predictions say ablation would lower loss for 47–49% of kept units (a prediction, with unreliable sign in these bands, not a measurement). (*out §4*)

**[Post-hoc interpretation]** Set next to §3.1–3.2: the selection is supported by evidence only for its top-5% core, where bands differ by 10× or more. The other 80% of the kept set is chosen among units whose scores differ by less than 2×, a regime where (i) group pairs at that score ratio are ordered at 0.42–0.90, (ii) single-unit truth is mostly unresolved at 24 sequences, and (iii) the score partly measures fluctuation rather than mean effect. The strong 512-unit diagnostic (0.94–0.99) does not bear on this, because larger random groups only make the *between-band* comparison cleaner (scatter shrinks from ×1.6–2.8 to ×1.14–1.35, about the 1/√8 expected from averaging); they add no within-band information.

**[Post-hoc interpretation]** Whole-layer or multi-layer groups: the calibration of U drifts with size and band (true/U from about 1.0 for top single units to 0.10 for the keep-25% drop set), so U sums are not comparable across groups of different size or band mix; nothing stored tests whole-layer groups directly.

**[Untested hypothesis]** For `Qwen3.8-27B` (architecture unverified in the evidence register) nothing here is evidence. Theoretical expectations only: (a) the failure modes found are properties of a first-order expansion at a finite ablation step (sign cancellation, curvature at the output end, fluctuation-versus-mean), and none has an obvious reason to shrink with width or depth; (b) wider layers make per-layer top-fraction sets larger, so score sums concentrate further, which sharpens band-level separation and leaves the boundary region just as flat; (c) scoring cost grows linearly with model and tokens, but the validation that exposed these failures is ablation-based and costs one forward pass per group per sequence batch, so the number of affordable validation groups falls as the number of units to adjudicate rises; (d) whether true effects stay near-additive at larger scale is unknown.

### 3.5 Literature
Source-check levels: **(T)** relevant passage read in the paper's text via an HTML mirror (partial reads; tables were garbled, so no table numbers are quoted from them); **(A)** bibliographic details and abstract-level claim confirmed by web search only; **(N)** cited from memory, not verified in this session.

| Source | What it says that bears on this question | Check |
|---|---|---|
| Molchanov, Tyree, Karras, Aila, Kautz, "Pruning CNNs for Resource Efficient Inference", ICLR 2017, arXiv:1611.06440 | Defines the criterion as the absolute first-order term \|∂C/∂h · h\|; takes the absolute value because the signed term's expectation tends to zero and E\|y\| tracks its variance; derived "assuming independence of parameters"; oracle = removing one feature map at a time, with a signed and an absolute variant; prunes one feature map per iteration with fine-tuning and re-evaluation "to account for dependency between parameters" | T |
| Molchanov, Mallya, Tyree, Frosio, Kautz, "Importance Estimation for Neural Network Pruning", CVPR 2019, arXiv:1906.10771 | Importance = *squared* loss change; first-order form (g·w)²; two group forms, (Σ g·w)² and Σ(g·w)², and the first "exhibits very low correlation" for large sets; oracle removes single filters; removes about 2% of filters per step and stresses re-estimating the criterion after each step | T |
| Kwon, Kim, Mahoney, Hassoun, Keutzer, Gholami, "A Fast Post-Training Pruning Framework for Transformers", NeurIPS 2022, arXiv:2204.09656 | Diagonal-Fisher mask search explicitly "does not take into account the interactions between different mask variables"; adds a block-diagonal rearrangement stage and a mask-tuning stage; ablation shows the diagonal mask alone is clearly worse | T |
| Ma, Fang, Wang, "LLM-Pruner", NeurIPS 2023, arXiv:2305.11627 | First-order term is non-zero because calibration data differ from training data; four ways to aggregate group importance with no single winner; recommends leaving the first three and the last layer unpruned; at about 50% pruning without recovery, perplexity is roughly 9× baseline | T |
| Kramár, Lieberum, Shah, Nanda, "AtP*", arXiv:2403.00745 | Attribution patching is a first-order Taylor estimate of an activation intervention; two classes of false negatives: saturation, and cancellation between direct and indirect effects; proposes verifying by patching random subsets of nodes. Its setting is resample patching; it excludes mean- and zero-ablation | T (first third), rest A |
| Nanda, "Attribution Patching: Activation Patching At Industrial Scale", 2023 (blog) | The linear approximation is decent for "small" activations such as head outputs and bad for "big" ones such as the residual stream | A |
| Laurent, Ballas, George, Vincent et al., "Revisiting Loss Modelling for Unstructured Pruning", arXiv:2006.12279 | Linear and quadratic loss models are local; pruning steps must stay local for them to hold; better loss preservation does not imply better networks after fine-tuning | A |
| Michel, Levy, Neubig, "Are Sixteen Heads Really Better than One?", NeurIPS 2019, arXiv:1905.10650 | Gradient-based head importance used greedily and iteratively; many heads removable | A |
| McGrath et al., "The Hydra Effect", arXiv:2307.15771; Rushing & Nanda, "Explorations of Self-Repair", ICML 2024, arXiv:2402.15390 | Ablating a component changes downstream components' contributions (partial compensation; late MLPs counteract), so the total effect of an ablation differs from its direct effect and varies by prompt | A |
| Singh & Alistarh, "WoodFisher", arXiv:2004.14340; Ghorbani & Zou, "Neuron Shapley", arXiv:2002.09815 | Full (non-diagonal) curvature beats diagonal estimates; Shapley values are motivated by neuron interactions | A (existence and abstract only) |
| LeCun et al., "Optimal Brain Damage" (1990); Hassibi & Stork, "Optimal Brain Surgeon" (1993) | Second-order saliency; OBD drops the first-order term at a minimum and off-diagonal terms, OBS keeps the latter | N |

**[Post-hoc interpretation]** Mapping to Step 0. (1) In the two foundational Taylor-pruning papers the criterion is validated against a *single-unit* oracle and consumed *iteratively* with re-estimation and fine-tuning; neither validates a one-shot ranking of large sets, which is how Step 0 used it. (2) Both make magnitude (absolute or squared) the target by definition, which sidesteps sign; Step 0 v1/v2 gated against the signed loss change, and the 2017 paper already separates those two oracles. (3) The 2019 paper's remark that the signed-sum group form decorrelates for large sets matches the v2 failure of the signed sum (§3.2). (4) Kwon et al. and LLM-Pruner treat a diagonal first-order/Fisher score as a starting mask that needs interaction-aware repair and recovery, and LLM-Pruner singles out first and last layers, consistent with where Step 0's top band and its worst first-order errors sit. (5) AtP*'s cancellation and saturation failure modes are the closest published analogue of §3.3's single-unit first-order errors, with the caveat that its setting is not mean-ablation.

**[Untested hypothesis]** That the literature's remedies (iterative removal with re-estimation, recovery tuning, second-order terms) would change the picture for this model is not something these artifacts can show, and all are outside this lane.

## 4. Synthesis — why Taylor failed here
**[Post-hoc interpretation] throughout; the supporting observations are in §3.**

The three gates failed for three connected reasons, all rooted in using a first-order term to stand in for a finite mean-ablation.

1. **The first-order term is wrong about individual strong units, in a corpus-specific way (v1).** On python (and by composition biomed) the highest-scored units are last-layer neurons whose first-order term changes sign from sequence to sequence and averages near zero while their true effect is steadily positive and several times larger. On wiki the term is accurate per unit, but about 40% of the strongest units lower the loss when removed. v1 asked for one signed ordering across the strongest units on both corpora; the first failure mode sank python.

2. **Signed first-order terms cancel in groups; true effects do not (v2).** Within any 64-unit group, 80–99% of the signed first-order mass cancels, leaving a small remainder of unstable sign, while the measured group effect is positive in 140 of 144 v3 groups and 77 of 80 v2 groups. True effects are close to additive; the first-order sum is not close to them. The v2 "non-additivity" is therefore mostly first-order error per unit, not interaction between units.

3. **Taking magnitudes restores coarse ordering only, and compresses it (v3).** The unsigned score separates sets whose scores differ by 2× or more and is at chance below about 1.1×. It cannot see the loss-reducing units that are frequent on wiki, and in the lower bands it measures per-sequence fluctuation rather than mean effect, so equal-score groups differ in true effect by a factor of about 2–3 on wiki and python. The v3 design drew groups within bands, so the statistic could only reflect band separation; on wiki, three negative-effect groups plus wide overlap of the middle and lower bands left it at the band-rank baseline.

A common thread: the score answers "how much does the loss's first-order term move, per sequence, when this unit moves?", whereas every gate asked "how much does the mean loss change when this unit, or set, is replaced by its mean?". These agree in rank only across large score ratios. The method's actual selection (top 25% per layer) makes four fifths of its choices inside a region where score ratios are below 2×.

## 5. Limitations
- All analyses are post hoc on data already used for the verdicts; none is a test. Many comparisons were made; none is corrected for multiplicity.
- Small n everywhere: 8 groups per band (within-band Spearman has a standard error near 0.38), 2 groups of 512 per window, 25 singles per band with heavy-tailed effects (wide bootstrap intervals; additivity is "not rejected", not "shown").
- Group measurements stored only the 24-sequence mean, so group-level sequence noise cannot be estimated. v3's eight top-band groups share most units (64 drawn from 86).
- Singles exist only for wiki and python and only on `score_0[:24]`; v3 groups are on `eval[128:152]`; the 64,512-unit comparison uses a third sequence set and bf16. Cross-size comparisons mix these.
- The band-mean additivity test assumes group members are exchangeable with the 25 sampled singles of the band (both are random draws, but not the same units).
- MLP neurons only; attention heads were never validated. One model, one reference-mean choice (pooled five-corpus mean), one ablation type.
- Literature: partial text reads through an HTML mirror via a fetch tool; several sources are abstract-level or from memory, as marked. No systematic search; the selection is mine.

## 6. What this does not show
- It does not show that any scorer, predictor, threshold or grouping would have met a gate, and it does not weaken or strengthen the v1–v3 verdicts.
- It does not show that Taylor-selected sets are bad sets. v1 0b measured score-selected sets beating random sets by 4–6 nats; nothing here contradicts that, and nothing here says whether the flat boundary region matters functionally.
- It does not show that true effects are additive in general: only that additivity is not rejected at 64 units within wide intervals, holds to about ±35% at 512 in most windows, and to a factor of 1.3–1.9 at one 64,512-unit set per corpus.
- It does not establish the curvature explanation for last-layer units or any explanation for wiki's loss-reducing units.
- It does not show anything about `Qwen3.8-27B`, about attention heads, about recovery after pruning, about whether domain structure is vocabulary, or about the feasibility of domain modules.
- It does not show that the within-band failure is noise, nor that it is systematic, for groups or for single units below the top 5%.
