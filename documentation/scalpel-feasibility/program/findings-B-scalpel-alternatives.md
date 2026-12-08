# Findings — Worker B: Non-Taylor Alternatives for the Scalpel Hypothesis

**Lane:** `research/scalpel-alternatives`, baseline `d916d69`. **Author:** Worker B (Claude Opus 5.5). **Date:** 16 Nov 2026.
**Status:** design assessment for the Experiment Lead. Nothing proposed here has been run. No GPU work, training, pruning or weight change was done. Every experiment is a proposal for the owner's approval through the Lead.

**Inputs read:** my handoff (with its two labelled post-hoc Lead notes), `00-delegation-plan.md`, `README.md`, `02`–`09`, the step0 scripts (mainly `common.py`), and the untracked artifacts `artifacts/{run,run_v2,run_v3}` (score tensors and validation JSONs only). **Not read:** Worker A's or Worker C's material beyond the two notes, other branches, any `documentation/` in the main checkout, and any token data. In particular, no `eval` sequence was read and none of the reserved `eval[152:256]` was touched.

**Evidence labels** (from `README.md`): **[Verified]** means checked in a primary source or computed directly from an artifact. **[Reported]** means stated in a source and not independently checked here. **[Inference]** is my reasoning from verified facts. **[Speculation]** is plausible but unsupported. A result computed after the data was seen is also labelled **post hoc**.

---

## 0. Summary

1. **There are four separate questions, and the step0 record only reaches the first.** They are Q1 discovery, Q2 causal validity, Q3 executable modularity and Q4 VRAM savings. v1–v3 bear only on Q1 and the gating of a scorer. No result anywhere in the record bears on Q3 or Q4. [Verified, from `05`/`07`/`09`]
2. **Non-Taylor domain structure exists in the existing artifacts but is small and mostly shared** (post hoc, §2). The gradient-free activation score (`act`, already computed in v1) gives far-pair DSI of 0.45–0.53 against 0.22 for python–javascript. By the C1 criterion it is not vocabulary-driven, with real/shuffled same-unit ratios of 0.46–0.56. However, only about 0.1–0.9% of MLP neurons are *exclusive* to one corpus (4–5 MiB of bf16 weight at 0.8B), against a module target of 128 MB–2 GB. Per-layer score mass is nearly identical across corpora (max/min ≤ 1.10). [Verified computation, post hoc]
3. **Q3 is easier than the record assumes for MLP neurons; Q4 is much harder.** Mean-ablating an MLP neuron is exactly the same as physically deleting its gate row, up row and down column and adding one constant 1024-vector per layer. Every masking result therefore already describes a physically smaller network. [Inference, from `common.Masker`] The binding constraints are the size of anything domain-specific (Q4) and the shared cost of the residual stream, attention and the 254 M-parameter tied embedding (Q4 and Q2).
4. **Three candidates are recommended, each with a protocol in §4:**
   - **B1:** measured-effect block selection, where direct ablation of fixed blocks is the scorer, followed by greedy set construction and a double-dissociation gate.
   - **B2:** a co-activation partition (MoEfication-style clustering, no router training), tested for domain alignment and for session-level stability.
   - **B3:** a whole-layer and sub-layer drop map. It is cheap and the most likely to falsify, and it is the only granularity at which a VRAM saving is mechanically guaranteed.
5. **None of the three, if passed, establishes MELM feasibility.** A pass on B1 or B2 answers Q1 and Q2 at 0.8B scale. Q3 is answered only for "masked = removed" equivalence, and Q4 only arithmetically. A physical load/evict test and a 27B transfer remain separate Step 1 questions.

---

## 1. The four questions and what the record answers

| Question | Operational meaning on this stack | What v1–v3 established |
|---|---|---|
| **Q1 Discovery** | A method returns a set of components whose membership differs by domain beyond the noise ceiling. | Taylor sets are domain-different (DSI 0.51–0.63, near pair 0.13). The Taylor scorer failed its gates and its family is closed. [Verified `05`/`09`] |
| **Q2 Causal validity** | Ablating or isolating the set changes behaviour as claimed: specific to the domain, not explained by vocabulary or surface statistics, and better than random and matched controls on fresh data. | Domain-scored keep sets beat wiki-scored ones at 50% (gains 0.08–0.24), but between two broken models (4–7 nats against a 1.2–3.2 baseline). C2 never ran. [Verified `05`/`07`] |
| **Q3 Executable modularity** | The component can run without the excluded weights loaded, and can be loaded or evicted as a unit, in a hybrid model with 18 gated linear-attention layers carrying recurrent state. | Nothing. Masking kept all weights resident. [Verified] |
| **Q4 VRAM savings** | Measured peak memory at inference with the component excluded, compared with the dense model, at fixed quality. | Nothing measured. Arithmetic only (Note C). [Verified absence] |

Ranking quality is a Q1 property. A method that ranks perfectly can still fail Q2 (vocabulary), Q3 (dependencies) and Q4 (size). This is the main conceptual risk carried over from v1–v3. [Inference]

---

## 2. Post-hoc CPU analysis of existing artifacts

Script: `experiment/Scalpel-Method/analysis/alternatives/b1_posthoc_structure.py`. Output: `b1_posthoc_structure.out.json` (same folder). It reads only `artifacts/run/scores/*.pt`, `run_v2/validation_v2.json` and `run_v3/validation_v3.json`. CPU only, via the container.

**Everything in this section is post hoc and descriptive.** It informs design choices only. No threshold below is carried into a gate without a fresh test (delegation plan, contamination control).

### 2.1 The `act` score: a non-Taylor score already in the artifacts
v1 computed a gradient-free robustness score for every unit: `act = mean |a − ref_mean| × ‖down/o_proj column‖`. It is an activation-statistics score in the Wanda family [Verified for Wanda: arXiv 2306.11695, abstract checked] and contains no gradient, so it is outside the closed Taylor family.

Top-25% MLP sets per layer, split halves (score_0+1 against score_2+3):

| | `act` | Taylor (reference only, family closed) |
|---|---|---|
| Within-corpus Jaccard | 0.91–0.97 | 0.80–0.88 |
| DSI python–biomed / python–maths / biomed–maths | 0.51 / 0.45 / 0.53 | 0.63 / 0.54 / 0.64 |
| DSI python–javascript (near pair) | 0.22 | 0.15 |
| C1 ratio: Jaccard(real, shuffled) / within | 0.46–0.56 | 0.38–0.48 (matches `07`) |

[Verified computation, post hoc] `act` is more reliable than Taylor and gives the same qualitative picture: domain-different sets, a close near pair, and different units from those chosen on shuffled text. Two cautions:
- The real/shuffled ratio is lowest in the middle layers (about 0.5) and highest in layer 0 (0.82) and layer 23 (0.67). This is consistent with vocabulary handling at the ends of the network, but C1 is a set-membership criterion. It is not the functional test C2, which has still never run. [Verified computation; interpretation is Inference]
- `act` has **not** been validated against measured ablation effects. It answers Q1 at most.

### 2.2 Where the specificity sits
Per-layer far-pair DSI (`act`, 25%) is 0.61–0.64 in layers 16–22 and 0.57 in layers 2–3, falling to 0.32–0.42 in layers 7–12 (all values in the JSON). [Verified, post hoc] Per-layer **mass** of the score, as a share of the corpus total, differs between corpora by at most 1.10× for `act` and 1.52× for Taylor (layer 0). In other words, domains choose *different units within* every layer, but no layer belongs to one domain. [Verified, post hoc] This is weak prior evidence against whole-layer domain modules (B3). It is not decisive, because score mass is not causal effect.

### 2.3 How much is exclusive
A unit counts as "exclusive" to corpus c if it is in c's top 25% within its layer and below the median for every other corpus.

| Corpus | Exclusive units (`act`) | % of MLP | MiB bf16 | Split-half Jaccard |
|---|---|---|---|---|
| python | 83 | 0.10 | 0.5 | 0.51 |
| javascript | 115 | 0.13 | 0.7 | 0.59 |
| biomed | 808 | 0.94 | 4.7 | 0.81 |
| maths | 805 | 0.94 | 4.7 | 0.80 |
| wiki | 660 | 0.77 | 3.9 | 0.74 |

Bytes are counted as 3 × 1024 × 2 per neuron (gate row, up row, down column). Python's count is low by construction, because javascript counts among the "others". Taylor gives 1.7–2.3% for biomed, maths and wiki, but with split-half stability of only 0.57–0.59. [Verified, post hoc]

**Implication [Inference]:** at 0.8B the whole MLP is 264 M params ≈ 528 MB bf16 (`04`). A 128 MB module would be about 24% of all MLP weight, but the stably domain-exclusive part is about 1%. Exclusive components, if they exist, are about 25× smaller than the smallest MELM module, unless a module is defined as "exclusive part plus a large shared core". That definition is a hybrid shared-foundation design (`02` hypothesis C), not extraction. This is the strongest single caution in this report, and it concerns Q4, not Q1.

### 2.4 Noise levels for power estimates
- v2 single units, 24 sequences: the per-sequence coefficient of variation of the true effect is about 0.7 (wiki) to 1.3 (python) in the top band and rises to 3–8 in low bands. [Verified, post hoc]
- v3 64-unit groups: within-band SD of log10 true effect is 0.05–0.09 in the top band and 0.2–0.8 in the lower bands. Within-band Spearman was about 0 (`09`). [Verified]
- **Design consequence (combined with Note A):** a gate must test *decisions*, meaning which of two candidate blocks or sets near the selection boundary is better. It must not test rank correlation across bands built to be separated. Effects near the boundary are 1e-3 to 1e-2 nats with per-sequence CV around 1 or more, so paired, per-sequence designs are needed (§4.0).

---

## 3. Design-space map

Each method is assessed against the four questions. **Cost** uses the measured rates: fp32 forward 0.93 s/seq, bf16 0.42 s/seq, batch 4 × 512, about 8.7 GiB peak. One mean-ablation of any group costs one forward pass per sequence.

| # | Method family | Taylor family? | Q1 | Q2 | Q3 | Q4 | Cost on this stack | Verdict |
|---|---|---|---|---|---|---|---|---|
| M1 | **Direct block/group ablation as the scorer** (measured effect per fixed block) | No | yes | partly: necessity only, per block | via mean-ablation ≡ removal (§3.1) | arithmetic only | blocks × corpora × seqs × 0.93 s | **Recommended (B1)** |
| M2 | Greedy or iterative set construction from measured effects (forward or backward elimination, re-measured) | No | yes | yes for the set built: measures the set, not a sum | as M1 | as M1 | M1 plus rounds × remaining blocks | **Part of B1** (bounded rounds) |
| M3 | Activation statistics (`act`, Wanda-style \|a\|·‖W‖, firing frequency, PowerInfer-style hot/cold) | No | yes (post hoc §2.1) | no; needs M1/M2 validation | — | hot/cold *does* give a residency split, but across domains | forwards only; minutes | **Use as a cheap proposer inside B1/B2, never as the validated scorer** |
| M4 | Co-activation clustering into experts (MoEfication) | No | yes, if clusters align with domains | via cluster ablation | **best of all candidates**: clusters are contiguous weight blocks | depends on session stability | co-occurrence pass in minutes; cluster ablation in hours | **Recommended (B2)** |
| M5 | Whole-layer or sub-layer drop (ShortGPT block influence; Gromov et al. layer pruning) | No | weak prior (§2.2) | yes, cleanly | trivially executable | **only granularity with guaranteed saving** | 48 configs × corpora × seqs, bf16 | **Recommended (B3)**, cheap falsifier |
| M6 | Attribution patching / gradient×activation | **Yes** (first-order) | — | — | — | — | — | **Excluded** (family closed) |
| M7 | Integrated gradients, path-integrated attribution | Gradient, not first-order; borderline | yes | no | — | — | 20–50 backward passes per unit-set at 2.83 s/seq, 1 seq/batch | **Not recommended**: too expensive here; closeness to the closed family invites contamination |
| M8 | Edge-level circuit discovery (ACDC) | No | for narrow tasks | yes, but on task metrics | edges ≠ loadable weights | none | tens of thousands of edges × forwards; infeasible at domain scope | **Not recommended** for domains; Conmy et al. demonstrate it on narrow tasks (Greater-Than, 68 of 32k edges) [Verified abstract] |
| M9 | SAEs or transcoders, then feature clustering | No | possibly strongest Q1 | via feature ablation | features are not weight-separable | none without re-parameterisation | requires training | **Out of scope** (training not permitted) |
| M10 | Steering vectors / representation directions | No | influence only (`02` level 1) | — | — | none | cheap | **Not relevant** to loadable modules |
| M11 | Contextual sparsity predictors (Deja Vu), flash offload (LLM in a flash) | No | per token, not per domain | — | needs a predictor and kernels | real, but per-token I/O | needs custom kernels or training | **Out of scope here** (no kernels); relevant to Worker C's lane |
| M12 | Sparse upcycling / MoE distillation / adapters / students | No | — | — | yes | yes | training | **Not extraction** (`02`/`03`); comparison baselines only |

Sources and how far each was checked (abstract or landing page only unless stated):
- MoEfication, Zhang et al., Findings ACL 2022, arXiv 2110.01786. Reports 10–30% of FFN parameters keep over 95% performance, with routers trained. [Reported]
- PowerInfer, arXiv 2312.12456. Power-law hot/cold neuron activation. [Reported]
- LLM in a flash, arXiv 2312.11514. [Reported]
- ACDC, arXiv 2304.14997. [Verified, abstract]
- Wanda, arXiv 2306.11695. [Verified, abstract]
- Deja Vu, ICML 2023, arXiv 2310.17157. [Reported]
- ShortGPT, arXiv 2403.03853, which itself warns that layers that look redundant for MMLU are not redundant for maths or reasoning. [Reported]
- Gromov et al., arXiv 2403.17887. Up to half of layers removable with QLoRA healing. [Reported; the healing is training and is excluded here]
- Gated DeltaNet, arXiv 2412.06464. The linear-attention family in this model. [Reported; I did not verify that Qwen3.5's `linear_attn` is exactly Gated DeltaNet]

None of these was replicated, and none was tested on a hybrid linear-attention model at 0.8B.

### 3.1 What "runs alone" means in this hybrid model [Inference, from `common.py`]
- **MLP neurons.** `Masker` replaces masked inputs of `down_proj` with a constant mean, so the output of the masked part is the constant `W_down[:, M] · μ_M`. Deleting the masked gate and up rows and down columns and adding that constant as a per-layer bias is **numerically equivalent** up to float rounding. Every keep-set loss in v1 is therefore the loss of a physically smaller MLP. Q3 for MLP-neuron sets reduces to "can the kept set be stored as its own tensors", which is ordinary engineering, and the excluded neurons need no loading. This should be confirmed by a CPU equivalence test before any claim (included in B1).
- **Full-attention heads.** The same constant argument holds at `o_proj` input. The q/k/v slices of that head can also be dropped, which removes its KV cache. Grouped-query attention with 2 KV heads for 8 query heads means a KV head can only be dropped with all 4 of its query heads.
- **Linear-attention value heads.** The constant argument holds at `out_proj` input. Removing the head also removes its recurrent state. Whether q/k, conv and gates can be removed head-wise depends on the 16-key/16-value-head layout. Not checked.
- **What can never run alone:** the residual stream, the 254 M tied embedding (about 508 MB bf16, 34% of the model), the norms, and every kept layer's attention. A "module" here is always a delta against a resident trunk. Whether that trunk is small enough is the real Q4 question (Note C and `02` hypothesis C).
- **Load and evict as a unit:** possible only if membership is **stable over a session**. Per-token routing (Deja Vu, PowerInfer) gives no module-scale residency benefit at about 0.2–1 s per 2 GB load (Note C, arithmetic, unmeasured). B2 measures this stability explicitly.

---

## 4. Candidate protocols

### 4.0 Rules common to all three
- **Data.** *Discovery* uses `score_*` subsets. These were seen by Taylor scoring but by none of these methods, so they are fine for discovery and unusable for gates. *Gates* use **fresh sequences**. The preferred source is a new draw of documents from the same pinned dataset revisions, excluding every document ID in `artifacts/data/*.manifest.json`, with the same grouping rules. The reserved `eval[152:256]` (104 per corpus) should be used only if the owner releases it, and kept as a final confirmatory set if possible. Fresh draws need a CPU data-preparation step. That is a data change, so it needs approval.
- **Corpora.** Domains: python, biomed, maths. Near control: javascript. General: wiki. **Vocabulary control:** token-shuffled copies of the gate sequences (as `shuffle_tokens`). **Second surface control (new, and the first functional test of the C2 question):** *unigram-matched* text, meaning sequences sampled from each corpus's own token unigram distribution. This differs from shuffling only in that it also breaks document-level burstiness.
- **Random-set control:** for every selected set, 5 random sets of equal size and equal per-layer composition.
- **Gate statistic.** Paired per-sequence loss differences between two configurations on the same sequences, summarised by the mean with a **one-sided 95% lower confidence bound** (sequence bootstrap, 10,000 resamples), compared with a pre-set margin. Gates compare *decisions* (set A against set B), never a rank correlation across bands built to be separated (Note A).
- **Power.** With n paired sequences and per-sequence SD σ of the difference, the minimum detectable mean difference at α = 0.05 one-sided and 80% power is about 2.49 σ/√n. For n = 96: 0.25 σ. For n = 48: 0.36 σ. σ is unknown for sets. Every protocol therefore starts with a **pilot on discovery data**, not gate data, that estimates σ and *fixes* n before any gate sequence is read. n is capped at 192, and if 192 is insufficient the protocol stops and reports. This keeps the threshold away from the sample's resolution limit, which was v3's lesson.
- **Precision.** fp32 wherever the decisive effects are below about 0.05 nats. bf16 only where v1 showed that effects of 1 nat or more are stable.
- **Integrity.** Same freeze/hash/atomic-write regime as v1–v3. The weight fingerprint is checked before and after. Runtime masking only. Unit and block identities are written to a design JSON and hashed before any gate measurement.

### B1 — Measured-effect block selection with greedy construction and double dissociation
**Idea.** Replace the scorer with the thing it estimated. Partition every MLP layer into 14 fixed blocks of 256 neurons (336 blocks, 1.5 MiB bf16 each). Partition by `act`-score order within the layer, which is a non-Taylor proposer and is fixed before any ablation. Measure each block's ablation effect directly per domain, and build per-domain keep sets by greedy backward elimination with re-measurement. Attention is kept whole throughout, since heads are unvalidated and too coarse.

| | |
|---|---|
| Answers | Q1 (does measured selection produce domain-different sets) and Q2 (necessity, specificity, vocabulary and random controls). Q3 only for the masked-to-removed equivalence (CPU check). Q4 arithmetic only. |
| Discovery | **(a)** Single-block effects: 336 blocks × 4 corpora (python, biomed, maths, wiki) × 24 discovery seqs, fp32. **(b)** Greedy backward elimination per domain to keep fractions f = 50% and 25% of MLP. Each round removes the 25% of remaining blocks with the lowest *measured* own-domain effect, then re-measures every remaining block in context of the removals. That is 4 rounds to reach 25%, so the set is built from measured effects with interactions included, not from a sum. **(c)** Additivity diagnostic: measured joint effect of the removed set against the sum of single effects (reported, not gated; Note A's near-additivity is treated as a hypothesis). |
| Gate (all on fresh seqs) | **G1 specificity, double dissociation:** for at least 2 of 3 far pairs (a, b) at f = 25% or 50%, both L_a(S_a) < L_a(S_b) and L_b(S_b) < L_b(S_a), each with lower 95% bound of the paired difference > 2% of the baseline-relative loss gap (the v1 margin), and the interaction contrast [L_a(S_b) − L_a(S_a)] + [L_b(S_a) − L_b(S_b)] > 0 with its lower bound > 0. **G2 beats random:** S_a better than all 5 matched random sets on a, lower bound > 0. **G3 vocabulary control (C2's question, functionally):** S_a^real against S_a^shuf (built by the identical greedy procedure on shuffled discovery text). Pass needs L_a(S_a^real) ≤ 0.90 × L_a(S_a^shuf) on real text for at least 2 of 3 domains, with a lower bound beyond 0. Repeat with unigram-matched sets. **G4 boundary decision test (Note A):** for 40 block pairs straddling the per-domain greedy boundary (last kept against first removed), the sign of the paired difference on fresh sequences agrees with the discovery decision in ≥ 75% of pairs, where 50% is chance (binomial: with 40 pairs, a true 85% agreement exceeds 75% with probability about 0.9). |
| Stopping | Stop after (a) if single-block effects have split-half reliability < 0.6 on discovery data. Stop after the pilot if n > 192 would be needed. Stop on G4 failure (selection is noise at the boundary). G1 failure gives a negative result for domain-specific MLP structure at block granularity. G3 failure means vocabulary-level only. |
| Cost | (a) 336 × 4 × 24 × 0.93 s ≈ 8.3 h. (b) re-measurement of remaining blocks, about 336 × (0.75 + 0.56 + 0.42) × 24 × 0.93 s per domain-corpus, repeated for shuffled sets. Restricted to own-domain measurement: about 3 domains × 2 (real, shuffled) × 3.6 h ≈ 22 h. Gate: about 3 domains × (2 own sets + 5 random + 2 controls) × 2 fractions × 4 eval corpora × 96 seqs × 0.93 s ≈ 13 h, plus G4 at 80 configs × 96 × 0.93 s ≈ 2 h. **Total about 45 GPU-h fp32**, about 8.7 GiB, using the existing masking stack and no new kernels. bf16 for the gate rows would reduce this to about 35 h if pilot effects are ≥ 0.1 nats. **This is the most expensive candidate; it should run only after B3 does not falsify (see ordering in §6).** |
| Pass establishes | Q1 and Q2 at 0.8B: measured-effect MLP sets are domain-specific beyond random and surface controls, and decisions at the boundary replicate. |
| Pass does not establish | That the set **works** (losses may still be far above baseline, as in v1), sufficiency, attention or embedding modularity, any physical load/evict behaviour, any VRAM saving (at most 25–50% of 528 MB MLP, with the trunk resident), or anything at 27B. |

### B2 — Co-activation partition (MoEfication-style, no router training) and session stability
**Idea.** Partition each MLP layer into k = 16 clusters of 224 neurons (1.3 MiB bf16 each) by co-activation. Then ask (i) whether clusters are domain-aligned and (ii) whether a domain's clusters are *stable over a session*. Only a session-stable cluster set is a loadable module (Note C). Router training is excluded; the "router" is the oracle domain label.

| | |
|---|---|
| Answers | Q1 (natural partitions aligned with domains), Q2 (cluster-ablation specificity with controls), and the **stability half of Q3**, which no other candidate measures. Q4 arithmetic only. |
| Discovery | Forward passes over 128 discovery seqs per corpus, bf16, recording per layer the binary co-activation counts (|a − μ| above the per-neuron 90th percentile). That is a 3584² matrix per layer, about 1.2 GB fp32 over 24 layers, accumulated on GPU and saved. Balanced k-means on co-activation profiles, fixed seed, on CPU. Each cluster's domain affinity is its measured ablation effect per corpus on 24 discovery seqs, fp32. |
| Stability metric | For a session, defined as one 512-token sequence and also 4 consecutive sequences from the same document group, the fraction of MLP activation mass that falls in clusters outside the domain's top-m set, as a function of m. Domain modularity requires a small m that captures ≥ 90% of mass for most sessions *and* differs across domains. |
| Gate (fresh seqs) | **G1:** keep only each domain's top-m clusters per layer (m chosen on discovery data to retain 50% of neurons), mean-ablate the rest. Double dissociation as B1-G1. **G2:** beats 5 random cluster sets of equal m. **G3:** beats clusters chosen on shuffled and unigram text (≤ 0.90 ratio). **G4 stability:** on fresh sessions, the median out-of-set activation mass at the chosen m ≤ 20%, *and* the between-domain Jaccard of chosen cluster sets ≤ 0.6, averaged over layers. Neither threshold has been seen in data. Both are pre-set judgement values. |
| Stopping | Stop if clusters are not reproducible across halves of the discovery data (adjusted Rand < 0.5). Stop if G4 fails even when G1 passes: that would mean domain-specific clusters exist but are not session-stable, so they are useless for residency. |
| Cost | Co-occurrence: 5 corpora × 128 × 0.42 s ≈ 0.08 h. Cluster effects: 384 × 4 × 24 × 0.93 s ≈ 9.5 h. Gate: about 3 × 9 configs × 2 m-values × 4 corpora × 96 × 0.42 s (bf16, large effects) ≈ 2.6 h. Stability from forward activations: about 0.3 h. **Total about 13 GPU-h**, ≤ 8.7 GiB, plus about 1.2 GB of host disk. |
| Pass establishes | Q1, Q2 and session stability at 0.8B, with a structure whose units are contiguous weight blocks, which is the shape a loader needs. |
| Pass does not establish | Physical loading speed or VRAM. Also does not establish that routers would choose clusters correctly without oracle labels, nor that k = 16 is right. MoEfication's reported 10–30% FFN usage is per-input with trained routers [Reported], which is a different claim. |

### B3 — Layer and sub-layer drop map (cheap falsifier; the only granularity with guaranteed savings)
**Idea.** Note C says residency benefits exist only at whole-layer granularity unless separable components exist. Test that granularity directly. For each of 24 layers, measure: (i) skip the MLP (output replaced by its mean over the ref subsets), and (ii) skip the attention or linear-attention mixer (same replacement). Do this per domain. Then build per-domain drop sets by greedy re-measured elimination.

| | |
|---|---|
| Answers | Q1 and Q2 at layer granularity. **Q4 directly in arithmetic:** a dropped MLP is 22 MB bf16 at 0.8B, and a dropped linear-attention layer also drops its recurrent state. Q3 trivially, since layer skipping needs no new code beyond a hook. |
| Prior (post hoc, §2.2) | Per-layer score mass is near-identical across domains, so B3 is **expected to fail G1**. ShortGPT also reports that layer redundancy is task-dependent [Reported], which leaves some room. A failure is still informative: it closes the one granularity with guaranteed savings. |
| Discovery | 48 single drops × 4 corpora × 64 discovery seqs, bf16 for drops with effects ≥ 0.1 nats, otherwise fp32 re-measurement. Greedy: drop the least-harmful component per domain, re-measure, and repeat to a domain-loss budget (+0.10 and +0.25 nats over baseline, pre-set). |
| Gate (fresh seqs) | **G1 double dissociation** of per-domain drop sets: the set chosen for a, applied to b, harms b more than b's own set of equal byte size harms b, for ≥ 2 far pairs, with a lower bound > 0. **G2:** the domain's drop set beats 5 random drop sets of equal composition (MLP or mixer counts). **G3:** sets chosen on shuffled text are no better (≤ 0.90 rule as B1). **G4 boundary:** last-kept against first-dropped decisions replicate in ≥ 75% (16 pairs; weaker power, reported with its binomial interval). |
| Stopping | If single-drop profiles correlate across far domains at Spearman ≥ 0.9 on discovery data (pre-set), stop before greedy: there is no domain-specific layer structure. |
| Cost | Singles: 48 × 4 × 64 × 0.42 s ≈ 1.4 h. Greedy: about 4 rounds × 3 domains × about 40 remaining × 64 × 0.42 s ≈ 4.5 h. Gate: about 3 h. **Total about 9 GPU-h**, ≤ 8.7 GiB. |
| Pass establishes | That some layers are domain-dispensable, with a direct byte saving at 0.8B. |
| Pass does not establish | Quality at the dropped state for real use (the loss budget is not a task metric). Also does not establish transfer to 27B, or that dropped-layer sets reach 128 MB–2 GB at 27B, which depends on unverified 27B dimensions. |

---

## 5. What this does not show

- No experiment was run. Every cost is an estimate from the measured rates and could be off by about 10–15%, as v2/v3 were.
- §2 is post hoc on artifacts already used in v1–v3. It cannot be cited as evidence for or against the hypothesis. It only informed choices: `act` as a proposer, a block size of 256, and B3 as a likely falsifier.
- Nothing here addresses attention-head or embedding modularity beyond arithmetic, and nothing is measured on Qwen3.8-27B (its specifications are unverified, `01`).
- The mean-ablation ≡ removal equivalence (§3.1) is an inference from code, not a measured result. Linear-attention head removability is unchecked.
- Literature claims were checked at abstract level at most. None was replicated on this hybrid model.
- A pass on any candidate does not make MELM feasible. The trunk (embedding, attention, norms, residual) stays resident, and at 0.8B the stably domain-exclusive MLP material is about 1% (post hoc).

## 6. Uncertainties and the main risk per candidate

| Candidate | Main uncertainty | Why it matters |
|---|---|---|
| B1 | Whether single-block effects near the boundary are reliable at 24–96 seqs; whether greedy order depends on block partition choice | G4 may fail for noise, not absence of structure; partition is fixed by a proposer that is itself unvalidated |
| B2 | Whether co-activation clusters align with domains at all, and session stability thresholds being judgement calls | A G1 pass with G4 fail is the most likely "interesting" outcome and is still negative for MELM |
| B3 | Strong prior of failure; loss-budget thresholds arbitrary | Cheap to falsify but low prior of passing |
| All | Fresh data needs a new draw (approval) or release of the reserved pool; σ of set differences unknown until pilot | Gate sizes are fixed only after the pilot, before gate data is read |

**Suggested ordering [Inference]:** B3 first (about 9 h; falsifies or confirms the only guaranteed-saving granularity), then B2 (about 13 h; the only test of session stability, which Note C makes decisive), and B1 only if B2's G1 or B3 indicates structure worth the about 45 h. Total if all run: about 67 GPU-h.

## 7. Handoff notes for the Experiment Lead

1. The `act` score in v1 artifacts is a non-Taylor, already-computed proposer with higher reliability than Taylor. It should not be gated as a scorer (unvalidated). B1/B2 use it only to fix partitions.
2. Mean-ablation of MLP neurons equals physical removal plus a constant bias. Consider a short CPU check of this before Step 1 discussion; it reframes Q3 for MLP sets as easy and moves the burden to Q4.
3. Post hoc: domain-exclusive MLP material is about 1% (4–5 MiB at 0.8B). If the Lead wants an early, cheap negative check on MELM's size target, this number, made confirmatory on fresh data, is the most direct one.
4. Fresh-data plan needs an owner decision: new document draws versus releasing `eval[152:256]`.
5. Scripts: `experiment/Scalpel-Method/analysis/alternatives/b1_posthoc_structure.py` (CPU, read-only, artifacts only). Its output JSON sits beside it.
6. I did not read Worker A or C material beyond the two notes. Note A's near-additivity is treated as a hypothesis (B1(c) reports it). Note C's arithmetic motivates B2-G4 and B3, and is not re-measured.
