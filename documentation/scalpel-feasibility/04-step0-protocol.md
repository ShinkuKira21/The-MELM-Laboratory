# 04 — Step 0 Protocol: Is There Domain Structure to Extract?

**Status:** measurement run 10–11 Nov 2026 under commit `480553b`. Results and verdict: `05-step0-results.md` (formal outcome: inconclusive, scorer-validation gate failed on python; vocabulary downgrade triggered).
Code: `experiment/Scalpel-Method/step0-overlap/`. Outputs: `artifacts/` inside that folder (git-ignored).

## Question
Do different domains rely on measurably different MLP neurons and attention heads in a small Qwen model, beyond sampling noise, and does the difference matter functionally?

A pass shows only that there is something domain-conditioned to extract. It does not show that extraction works, and it says nothing about memory savings.

## Constraints
- No weight is modified and no training is done. Every parameter has `requires_grad=False`; gradients are taken with respect to activations only; ablation is runtime masking with forward hooks. A sha256 fingerprint of all parameters is checked before and after every script.
- All thresholds below were fixed before any domain data was scored.

## Model
- `Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17` (the revision the Astra logs use), text decoder only (`Qwen3_5ForCausalLM`), fp32.
- 752,393,024 parameters: embeddings 254 M (34%, tied), attention 234 M (31%), MLP 264 M (35%).
- The decoder is hybrid: 6 full-attention layers (every 4th) and 18 gated linear-attention layers.

| Unit type | Sites | Units | Where it is read |
|---|---|---|---|
| MLP neuron | 24 layers | 86,016 (3,584 per layer) | input of `mlp.down_proj` |
| Full-attention head | 6 layers | 48 (8 per layer) | input of `self_attn.o_proj`, 256 features per head |
| Linear-attention value head | 18 layers | 288 (16 per layer) | input of `linear_attn.out_proj`, 128 features per head |

The pre-registered criteria apply to **MLP neurons**. Head results are reported descriptively: with 8 or 16 heads per layer, top-k overlap is too coarse to carry a threshold.

## Data
Five corpora, each cut into seven disjoint subsets of 256 sequences x 512 tokens (131,072 tokens): `score_0..4`, `eval`, `ref`. Documents are grouped so that no repository, article, abstract or problem spans two subsets.

| Corpus | Role | Source (pinned revision) | Grouping |
|---|---|---|---|
| python | domain | `code-search-net/code_search_net` / python (`bd0cf261`) | repository, max 20 functions each |
| javascript | near-domain control | `code-search-net/code_search_net` / javascript (`bd0cf261`) | repository, max 20 functions each |
| biomed | domain | `qiaojin/PubMedQA` / pqa_unlabeled (`9001f285`), abstract sections + conclusion | abstract |
| maths | domain | `EleutherAI/hendrycks_math`, all seven subjects (`21a56338`), problem + solution | problem |
| wiki | general reference | `Salesforce/wikitext` / wikitext-103-raw-v1 (`b08601e0`) | article, first 2,048 tokens |

Full revisions, document IDs and tensor hashes are in `config.json` and `artifacts/data/*.manifest.json`.

## Importance scoring
- **Loss:** next-token cross-entropy on plain text, mean per sequence.
- **Reference mean:** mean activation of each unit feature over the pooled `ref` subsets of all five corpora.
- **Primary score (Taylor):** for unit *i* and one sequence, s = sum over tokens of (activation - reference mean) x dLoss/dActivation. This is the first-order estimate of the loss change if the unit were mean-ablated. Score = mean over sequences of |s|.
- **Robustness scores:** Fisher-style (mean of s squared), and a gradient-free score (mean |activation - mean| x output-column norm).
- **Scorer validation:** 100 top-scored and 100 random units on two corpora (wiki, python). Each is mean-ablated alone at runtime and the true loss change on 16 sequences is compared with the estimate (fp32).

## Measurements
**0a — overlap.** Per layer, keep the top 10%, 25%, 50% of units by score. Jaccard overlap is pooled over layers.
- J_within(c): mean overlap between different subsets of the same corpus (noise ceiling; 10 pairs).
- J_cross(a,b): mean overlap across corpora (25 pairs).
- Specificity index DSI(a,b) = 1 - J_cross / sqrt(J_within(a) x J_within(b)); bootstrap 95% CI over subsets.
- Random sets of fraction f have expected Jaccard f / (2 - f), reported for reference.

**0b — functional check (runtime masking).** Keep the top fraction of units by one corpus's mean score, replace all other units by their reference mean, and measure loss on 128 held-out sequences of every corpus. Keep-by rows: the five corpora plus a random control. All unit types at 10/25/50%; MLP-only at 25%.

### Functional gain: exact definition
One number per far-pair domain *c* (python, biomed, maths) and kept fraction *f* (0.10, 0.25, 0.50), nine in total:

gain(c, f) = (L_wiki(c, f) - L_c(c, f)) / L_wiki(c, f)

- L_k(c, f) is the loss on the first 128 sequences of corpus *c*'s `eval` subset when, in every site, the top fraction *f* of units by corpus *k*'s mean Taylor score (mean over its five `score_*` subsets) is kept and all other units are replaced by their reference mean. All three unit types are masked together (scope "all").
- Loss is next-token cross-entropy in nats, averaged over the tokens of a sequence, then over sequences.
- gain = 0.10 means the domain-scored keep set gives 10% lower loss than the wiki-scored keep set of the same size. Positive favours domain scoring.
- Falsified if all nine gains are <= 0.02. The functional pass condition is any gain >= 0.10 among the six at *f* = 0.25 or 0.50.
- The MLP-only rows and the random keep set are descriptive and enter no criterion.

## Controls
| Control | Purpose |
|---|---|
| Split-half within corpus | noise ceiling for overlap |
| python vs javascript | a near pair should be less distinct than far pairs |
| Token-shuffled copies (2 subsets per corpus) | is the structure only vocabulary? |
| Random keep set (0b) | floor for functional masking |
| wiki-scored keep set (0b) | does domain scoring beat general scoring? |
| Fisher and gradient-free scores | does the result depend on the scorer? |
| Same-seed rerun of `score_0` per corpus | reproducibility on ROCm |

## Falsification criteria
Far pairs: python–biomed, python–maths, biomed–maths. Primary: Taylor score, MLP neurons.

| Outcome | Criterion | Consequence |
|---|---|---|
| Inconclusive | Scorer validation Spearman < 0.70 on either corpus | Fix the scorer; no conclusion |
| Falsified | DSI upper CI bound < 0.10 for every far pair at every fraction | No domain structure at this granularity; stop |
| Falsified | In 0b, domain-scored keep is not better than wiki-scored keep on its own domain at any fraction (better = more than 2% lower loss, the noise margin) | Stop |
| Downgraded | Shuffled-token DSI >= 80% of real DSI for any far pair | Vocabulary-driven; only check whether it sits in the first/last layers |
| Pass (all three) | DSI >= 0.20 for at least two of three far pairs at 25% | Proceed to Step 1 |
| | DSI(python, javascript) < DSI(python, biomed) at 25% | |
| | In 0b, domain-scored keep gives >= 10% lower loss than wiki-scored keep at 25% or 50% for some domain | |

The thresholds are judgment calls, set in advance to prevent post-hoc selection.

## Preflight results (10 Nov 2026)
Environment: container `rocm-MELM-Laboratory` (`rocm/dev-ubuntu-24.04:7.1.1-complete`), torch 2.13.0+rocm7.1 (HIP 7.1.52802), transformers 5.22.2, datasets 5.2.0, numpy 2.5.4, Python 3.12.3. Full `pip freeze` in `artifacts/preflight/`.

| Check | Result |
|---|---|
| Device | one device, 15.92 GiB (RX 9070 XT; reported name "AMD Radeon Graphics") |
| Model load | 2 s; 0 trainable parameters |
| GPU vs CPU loss | max difference 3.9e-5 |
| GPU vs CPU scores | Spearman 0.99999994; relative L2 error 2.4e-4; top-25% Jaccard 0.9996 |
| GPU repeat | bit-identical (max difference 0.0) |
| Runtime masking | keep-all reproduces the unmasked loss exactly; keep-none raises it from 1.48 to 11.69 |
| Weights | fingerprint unchanged |
| Blockers | none |

### Speed and memory (10 GiB cap)
The linear-attention layers run on transformers' reference PyTorch implementation because the optimised kernels (`flash-linear-attention`, `causal_conv1d`) are not installed. It is correct but slow and memory-hungry.

| Pass | Shape | Time per sequence | Peak allocated |
|---|---|---|---|
| Scoring (fp32, forward + backward) | 1 x 512 | 2.83 s | 7.67 GiB |
| Scoring | 2 x 512 | out of memory at cap | — |
| Forward only (fp32) | 4 x 512 | 0.93 s | 8.69 GiB |
| Forward only (bf16 autocast) | 4 x 512 | 0.42 s | 8.69 GiB |

bf16 scoring was tested and rejected: no speed gain, and top-25% sets differ from fp32 (Jaccard 0.975). bf16 is used only for the 0b forward passes, where effects are large.

### Estimated runtime
| Stage | Work | Estimate |
|---|---|---|
| Reference means | 1,280 sequences forward | 0.3 h |
| 0a scoring | 8,960 sequences (25 subsets + 10 shuffled) | 7.0 h |
| Rerun check | 1,280 sequences | 1.0 h |
| Scorer validation | 2 x 200 units x 16 sequences | 1.7 h |
| 0b masking | 24 rows x 5 corpora x 128 sequences | 1.8 h |
| **Total** | | **about 12 GPU-hours** |

Scoring is resumable (finished subsets are skipped).

## Deviations from the protocol as first presented
1. Scoring batch size is 1, not 4, and peak memory is 7.7 GiB, not "under 6 GiB".
2. Runtime is about 12 hours, not "under two hours".
3. Scorer validation uses 200 units on 16 sequences, not 400 units.
4. 0b evaluates on 128 sequences per corpus, and MLP-only masking only at 25%.
5. Attention units are two types (full and linear), and criteria apply to MLP neurons only.
6. Maths uses MATH only (GSM8K dropped for homogeneity).

## Known risks
- The container has exited with code 137 twice while idle; a long run can be interrupted. All stages now resume from checkpoints (see below).
- MLP neurons hold only 35% of this model's parameters, so even perfect MLP-neuron specificity bounds any later memory saving.
- Sequences are packed documents, so some sequences start mid-document.
- The pipeline was smoke-tested end to end on random tokens only.

## Crash safety and freeze (added before the measurement, 10 Nov 2026)
These are engineering changes only; no scientific definition changed from commit `fdc8435`.
- **Atomic writes:** every result file is written to a temporary name, synced, then renamed, so an existing file is always complete.
- **Scoring:** one file per subset (about 12 minutes of work); finished subsets are skipped on restart.
- **Scorer validation:** the units and their estimates are fixed and saved before any ablation; the result is saved after every unit and resumes from there.
- **0b masking:** saved after every grid row; finished rows are skipped.
- **Freeze:** the first script to run writes `artifacts/run/freeze.json` with sha256 hashes of `config.json` (datasets, seeds, thresholds), `common.py`, `score.py`, `mask_eval.py`, the five token tensors, the model manifest, the weight fingerprint and the installed package list. Every later invocation recomputes them and refuses to run on any difference.
- **Driver:** `run_step0.sh` runs the stages in order inside the container and retries a stage (restarting the container with `docker start` if it has exited). It never rebuilds or reconfigures the container.
- A kill -9 during scoring, validation and masking was tested on smoke data; the resumed outputs were compared with an uninterrupted run.

## How to run (after approval)
From the repository root (the driver calls the container itself):

```bash
bash experiment/Scalpel-Method/step0-overlap/run_step0.sh
```
