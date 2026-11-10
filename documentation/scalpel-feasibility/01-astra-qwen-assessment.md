# 01 — Qwen/Astra Feasibility Assessment

**Recommendation: INVESTIGATE FURTHER (narrow).** The edit is verified and once reproduced, but it repaired a looping failure. It did not demonstrate domain isolation, independent extraction or VRAM reduction.

## 1. Research findings
Primary sources: blog post "Sparks of Weight-Space Programming" (Takehi, Teoh, Zhang, Khattab; listed as MIT CSAIL; 2 Nov 2026) and the Hugging Face model card. See [evidence-register.md](evidence-register.md).

- **[Verified]** Model edited: Qwen3.5-0.8B. Editor: "GPT-6 Astra" (no version or settings disclosed).
- **[Verified]** Base → edited, 50 forward-pass budget, thinking on, 32,768-token cap:

| Metric | Base | Edited |
|---|---|---|
| MATH-500 | 7.9% | 48.1% |
| GSM8K | 13.8% | 67.1% |
| IFEval | 21.0% | 62.3% |
| Responses hitting token limit | 93.0% | 33.1% |

- **[Verified]** 131,072 weights changed (~0.016%), only in `down_proj.weight` of layers 15 and 19; tensor hashes published.
- **[Verified, model card]** One independent re-run (Ahsen Khaliq, Hugging Face): 51.0% MATH-500, 31.6% hitting limit. Base re-check used only 25 problems.
- **[Verified]** Budgets of 10/25 passes gave small gains (12.3%, 14.1%). On Gemma 3 270M (rarely loops): 6.8% → 7.7%. Sycophancy could not be detected from weights alone.
- **[Verified]** Authors describe results as "very early"; single or few runs; no error bars.
- **[Inference]** The gain comes from suppressing looping that masked existing ability, not from new mathematical capability.
- Secondary sources: Medium and Korben returned HTTP 403; Reddit was not fetchable. They report the same headline figures and appear to repeat one experiment rather than independently replicate it — **[Reported]**, unverified.

## 2. Technical mechanism
- **[Verified]** Direct, training-free weight edit: no gradient descent, fine-tuning or RL; forward passes on practice problems provided feedback.
- **[Verified]** Astra traced looping to one direction written by layers 15 and 19 MLPs and subtracted it from 64 output columns of `down_proj` per layer.
- **[Inference]** Effectively a rank-1 removal per edited matrix (not stated as such by the authors).
- **[Verified]** Model size and architecture unchanged.
- **Unresolved:** how the direction was found; column selection; no ablation proving causation; Astra compute cost; run variance; Gemma evaluated under different sampling settings.

## 3. Potential MELM connections

| Connection | Supporting evidence | Contradictory evidence | Confidence |
|---|---|---|---|
| Parameter attribution | Behaviour localised to one direction in two MLP layers, validated on benchmarks | Targeted a failure mode, not a domain; opaque search; one model | Medium (behaviours) / Low (domains) |
| Domain isolation | None | Fix generalised to IFEval, suggesting a cross-domain direction | Low |
| Independent weight extraction | None; full model remained resident | Authors: edits cannot add missing ability; MELM Arch-2/3 masks lost coherence | Low |
| Active VRAM reduction | None | In-place value changes keep size unchanged, as with Arch-3 full-shaped checkpoints | Low |
| Edits as tiny deltas on a shared backbone | 131k-weight change shifted behaviour substantially; smaller than typical LoRA; compatible with Arch-6 | Savings would come from a shared resident backbone, not extraction | Medium |

## 4. Remaining technical obstacles
1. **Distributed representations** — the localised direction affected several task types; consistent with Arch-2/3 failures and `llm-direction.md`.
2. **Repair ≠ extraction** — all results keep the full model; attention/MLP/residual dependencies after removal are not addressed.
3. **Structured vs unstructured change** — a low-rank, shape-preserving edit offers no route to smaller independently loadable parts.
4. **Scale gap** — only 0.8B tested; negligible effect on Gemma 270M; no evidence of transfer to Qwen3.8-27B.
5. **Memory residency** — GPU residency and CPU–GPU transfer costs untouched.

## 5. Candidate direction (weakly supported)
Sparse, low-rank targeted edits as add-ons to an Arch-6-style shared backbone, testing whether such deltas can carry **domain-specific** behaviour rather than cross-domain repair.
- **Prediction [Speculation]:** a rank-1–4 delta of ~100k–1M weights in a few MLP output projections improves one domain against the unedited backbone without harming other domains beyond ±2% (the H1 tolerance).
- **Falsified if:** the best delta for domain A changes unrelated domain B as much as or more than A, or does no better than a parameter-matched LoRA.
- Does **not** test VRAM reduction or extraction.

## 6. Recommendation rationale
- Not PURSUE: one source, one reproduction, one 0.8B model; cross-domain repair; no extraction or VRAM pathway.
- Not REJECT: verified evidence that tiny localised edits can shift behaviour substantially, relevant to attribution and backbone add-ons.
- Before committing further research capacity: inspect the experiment logs for the direction-finding procedure and check other experiments in the paper for any domain-specific edit.
