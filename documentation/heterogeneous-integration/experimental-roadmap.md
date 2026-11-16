# Heterogeneous MELM — Experimental Roadmap

**Status:** proposal only, 16 Nov 2026. Nothing here has been implemented or run. Every experiment needs separate approval before execution, as with Step 0.
**Companions:** [architecture-proposal.md](architecture-proposal.md) (candidates A1–A7, S; mechanisms M1–M4), [independent-feasibility.md](independent-feasibility.md) (literature, critique, references).
**Independence from Step 0:** this roadmap does not alter, re-score or depend on Step 0 v1–v3, except E8, which is blocked until the Step 0 track passes under its own rules.

Labels: [Verified] · [Repo] · [Reported] · [Inference] · [Assumption] as in the companion documents.

## 1. Reference hardware and explicit assumptions

| Item | Value | Basis |
|---|---|---|
| GPU | AMD Radeon RX 9070 XT, 15.92 GiB reported | [Repo] preflight |
| System RAM | 64 GB; about 50 GB available for model weights | [Assumption] |
| CPU | Ryzen 9 9950X3D | [Repo] |
| Stack | ROCm 7.1.1 container, torch 2.13 | [Repo] |
| Weight budget in VRAM, **B_w** | 12.5 GB (1.5 GB runtime/desktop, 2 GB context state and activations reserved) | [Assumption] |
| RAM-to-VRAM throughput | 2 / 6 / 12 GB/s (pessimistic / nominal / optimistic) | [Assumption]; measured in E2 |
| Prompt encoding | 500–2,000 tokens/s for 4–9B models at 4-bit | [Assumption]; measured in E0 |
| Generation | 30–80 tokens/s for 4–9B at 4-bit; 3–10 tokens/s for Qwen3.8-27B with partial CPU offload | [Assumption]; measured in E0 |
| Known constraint | Qwen3.5 linear-attention layers used a slow reference path under ROCm: 7.7 GiB for forward+backward on 0.8B at 1 × 512, fp32 | [Repo] |

### 1.1 Memory footprints (weights only)

| Model | 4-bit | 8-bit | bf16 | Basis |
|---|---|---|---|---|
| Gemma 4 E2B | 2.9 GB | 5.7 GB | 11.4 GB | [Verified] Google, includes 20% overhead |
| Gemma 4 E4B | 4.5 GB | 8.9 GB | 17.9 GB | [Verified] |
| Gemma 4 12B | 6.7 GB | 13.4 GB | 26.7 GB | [Verified] |
| Gemma 4 26B A4B | 14.4 GB | 28.8 GB | 57.7 GB | [Verified] |
| Qwen3.5-4B | about 3 GB | about 5.5 GB | about 10 GB | 4-bit [Reported]; others [Inference] |
| Qwen3.5-9B | about 6 GB | about 10 GB | about 19 GB | 4-bit [Reported]; others [Inference] |
| Qwen3.8-27B | about 16.5 GB | 30.9 GB (FP8) | 55.6 GB | 4-bit [Inference, 4.85 bits/weight]; others [Reported] |
| DeepSeek-R1-Distill-Qwen-7B | about 4.7 GB | about 8 GB | about 15 GB | [Inference] |
| DeepSeek-R1-Distill-Qwen-14B | about 9.0 GB | about 15.5 GB | about 30 GB | [Inference] |
| DeepSeek V4.x | not runnable (290B+ parameters) | — | — | [Verified] cards |

### 1.2 Configurations and where memory goes

| ID | Configuration | Peak VRAM (weights) | System RAM (weights) | Swaps | Notes |
|---|---|---|---|---|---|
| C1 | Single small model, e.g. Gemma 4 E4B 4-bit | 4.5 GB | 0 | none | single-model baseline |
| C2 | Single mid model, Qwen3.5-9B 8-bit or Gemma 4 12B 4-bit | 6.7–10 GB | 0 | none | single-model baseline |
| C3 | Strongest single model that fits B_w: Gemma 4 12B 8-bit (13.4 GB, slightly over B_w; reduced context) or 26B A4B 4-bit with partial offload | up to B_w | 0–3 GB | none | strongest-baseline candidate |
| C4 | Qwen3.8-27B 4-bit, partial CPU offload | about 12.5 GB | about 4 GB | none | strongest-baseline candidate; slow |
| C5 | Co-resident pool: E4B + Qwen3.5-4B + R1-7B at 4-bit | 12.2 GB | 0 | none | dynamic selection without loading |
| C6 | Sequential heterogeneous: pool in RAM, one model in VRAM | largest member | whole pool | every model change | A1 with swapping |
| C7 | RAM-resident library: E4B + Qwen3.5-9B + Gemma 12B + R1-14B at 4-bit | one or two members | 26.2 GB | on demand | selective GPU residency |
| C8 | Shared backbone + adapters | backbone + up to 0.25 GB per adapter | adapter library | adapters only | A4; requires training |
| C9 | Cloud-trained components | as C1 or C8 at inference | — | — | A7 and larger A4 backbones |

Reading this table correctly:

- C6 and C7 lower **peak VRAM** compared with holding the pool co-resident. They do not lower total memory (RAM holds the pool) and they add computation (weight transfers and prompt re-encoding).
- C5 shows that for small models the pool simply fits. Dynamic loading is only a live question for C7-sized libraries.
- The comparison that decides whether dynamic loading is worthwhile is C7 against C3/C4, at equal VRAM, on quality and latency together.

### 1.3 Switch-cost model (to be replaced by measurements)

Cost of changing the resident model = weight transfer + allocation/initialisation + prompt re-encoding.

| Incoming model | Transfer at 2 / 6 / 12 GB/s | Re-encode 4,000-token context at 500–2,000 tok/s | Total range |
|---|---|---|---|
| 4.5 GB | 2.3 / 0.75 / 0.4 s | 2–8 s | 2.4–10.3 s |
| 6.7 GB | 3.4 / 1.1 / 0.6 s | 2–8 s | 2.6–11.4 s |
| 9.0 GB | 4.5 / 1.5 / 0.75 s | 2–8 s | 2.8–12.5 s |

All [Assumption]-derived. At 50 tokens/s, a 5 s switch equals 250 generated tokens. Under these assumptions re-encoding, not weight transfer, is usually the larger term; that prediction is itself tested in E2.

## 2. Evaluation set and statistics (shared by all experiments)

- **Task families**, about 500 items each, pinned revisions, held fixed across experiments: mathematics (MATH-500, GSM8K subset), code generation with unit tests (HumanEval or MBPP subset), biomedical QA (PubMedQA labelled subset), instruction following (IFEval), general knowledge and reasoning (an MMLU-Pro subset), plus one long-context task. Final choice and revisions are frozen before E1. The first four overlap deliberately with domains already used in this repository.
- **Split:** each family is split once into `dev` (router and threshold fitting) and `test` (reported once). No tuning on `test`.
- **Decoding:** greedy or fixed low temperature with fixed seeds; each model's recommended chat template and thinking setting, recorded. Token cap fixed in advance; cap hits are counted as failures and reported separately (the Astra assessment showed how cap behaviour can dominate scores).
- **Statistics:** paired bootstrap 95% intervals over items; McNemar for paired accuracy. With 500 items the half-width near 50% accuracy is about ±4.4 points; pooled over six families (about 3,000 items) about ±1.8 points. Thresholds below are set with that resolution in mind.
- **Metrics recorded in every run:** task accuracy or pass rate; time to first token; end-to-end latency (p50, p95); tokens/s; peak VRAM and peak RSS; model-load and switch time; generated and processed token counts; GPU energy from the driver's power sensor where exposed and CPU package energy counters where available, otherwise wall-meter readings (stated which); accuracy per joule and per GPU-second.
- **Fair comparison:** every system-level comparison is reported twice, at equal peak VRAM and at equal total weight memory (VRAM plus RAM), because a pool in RAM is not free.
- **Capability retention** (for any adapted or distilled model): score on all families relative to the unmodified backbone; the ±2% tolerance from H1 of the MELM paper is reused as the off-domain regression limit.
- **Process rules:** thresholds frozen in a config file before execution; freeze record and weight fingerprints as in Step 0; a failed gate is reported as failed and is not rescued by post-hoc redefinition.

Threshold values below are proposals. They become binding only when frozen at approval.

## 3. Experiments

### E0 — Stack preflight (no scientific claim)
- **Purpose:** find out whether the candidate models run correctly and at usable speed on this GPU in a quantised runtime, and with hidden-state access in PyTorch.
- **Work:** load each candidate; compare logits against a CPU reference on fixed prompts; measure prompt-encoding and generation speed, peak memory, cold and warm load times.
- **Weights altered:** none. **Training:** none.
- **Budget:** 3–5 GPU-hours.
- **Gate G0:** every candidate that later experiments depend on reproduces CPU logits within a preset tolerance and generates at 10 tokens/s or more (3 tokens/s for C4). Candidates that fail are dropped and the drop is recorded; if no Qwen3.5/3.8 model passes, the pool is Gemma-plus-R1 only and that limitation is stated in every later result.
- **Output:** measured replacements for the §1 assumptions.

### E1 — Single-model baselines and complementarity (tests M1; decides A1–A3)
- **Purpose:** establish the strongest individual baseline and measure whether the models make different errors.
- **Models:** C1–C4 candidates and each pool member, each run alone on `dev` and `test`.
- **Derived quantities:**
  - best single model within B_w, and best single model within each smaller VRAM tier (5 GB, 8 GB);
  - **oracle accuracy** of a pool: an item counts as solved if any member solves it;
  - **headroom** H = oracle accuracy − best member accuracy;
  - pairwise error correlation; headroom by task family; a seed-noise control (headroom of the best model against its own re-runs with different seeds, which estimates how much "headroom" is sampling noise).
- **Weights altered:** none. **Training:** none.
- **Budget:** about 3,000 items × 8 models; 40–80 GPU-hours depending on thinking-mode token use [Inference from §1 assumptions].
- **Success criteria (proposed):**
  - S1a: pooled H for pool C5 (and C7) minus the seed-noise control ≥ 8 points.
  - S1b: pool oracle accuracy exceeds the best single model in C3/C4 by ≥ 3 points pooled, **or** matches it within 2 points while the pool's mean member latency is at most half.
- **Failure conditions:**
  - F1a: noise-corrected H < 4 points → no usable complementarity; **stop A1 and A3**, skip E3 routing among peers and E4.
  - F1b: best C3/C4 model beats the pool oracle → a single larger model dominates on quality; A1 continues only as a latency study, and that restriction is carried into every later claim.
  - Between 4 and 8 points: report as indeterminate; proceed to E3 only with approval.
- **Also yields:** per-domain teacher ranking for E5 (which model is best at which family), at no extra cost.

### E2 — Residency and transfer benchmark (tests the tiered-memory hypothesis for whole models)
- **Purpose:** measure whether dynamic loading can beat simpler alternatives. Extends the follow-up already proposed in `documentation/architecture/melm-tiered-memory-jit-hypothesis.md` (synthetic 128 MB modules) to real models.
- **Part a, synthetic:** transfer blocks of 128 MB, 512 MB, 2 GB, 4.5 GB, 9 GB from page cache, from locked RAM and from NVMe to VRAM; record throughput and variance. No model needed.
- **Part b, real models:** replay fixed request traces with controlled domain-switch rates (0%, 10%, 30%, 100%) and context lengths (500, 4,000, 16,000 tokens) through C3, C5, C6, C7.
- **Weights altered:** none. **Training:** none.
- **Budget:** 6–10 GPU-hours.
- **Success criteria (proposed):** at a 30% switch rate and 4,000-token contexts, C7 has p50 end-to-end latency no worse than 1.25 times C5 and p95 no worse than 2 times, and its latency is no worse than C3/C4 at equal or better E1 quality.
- **Failure conditions:** switch cost (transfer plus re-encode) exceeds 30% of mean request latency at a 30% switch rate; or C7 is slower than C3 at equal or lower quality. Either outcome means dynamic loading of whole models does not beat the simpler alternative on this hardware, and A1 is then recommended only in its co-resident form (C5).
- **Depends on:** E0. Independent of E1 for part a; part b uses E1 quality numbers for the comparison.

### E3 — Routing and cascade (A1, A2)
- **Runs only if** E1 did not hit F1a (routing) — the cascade arm runs regardless, since it does not need peer complementarity.
- **Arms:**
  1. best single model (from E1);
  2. smaller single models, each alone;
  3. conventional orchestration: fixed task-type rules;
  4. learned router on prompt embeddings, fitted on `dev` (small classifier, CPU; no LLM weights change);
  5. cascade: small model first, escalate to C3/C4 on a confidence or self-check signal;
  6. oracle router (upper bound) and random router (lower bound);
  7. speculative decoding with the strongest model as target, if the runtime supports a compatible drafter (latency baseline at fixed quality).
- **Ablations:** router input (prompt only vs prompt plus small-model draft); number of pool members (leave-one-out); co-resident (C5) vs swapped (C6).
- **Budget:** 15–30 GPU-hours.
- **Metrics added:** routing accuracy against the oracle label; fraction of oracle headroom realised; escalation rate; coordination failures (template errors, truncated hand-offs, timeouts).
- **Success criteria (proposed):** the learned router realises ≥ 50% of noise-corrected headroom and beats the best single model at the same VRAM tier by ≥ 3 points pooled with an interval excluding zero; or the cascade reaches the C3/C4 model's accuracy within 1 point at ≤ 60% of its mean latency or energy.
- **Failure conditions:** learned router does not beat fixed rules; or does not beat the best single model; or cascade cost exceeds running C3/C4 alone at matched accuracy.

### E4 — Output-level collaboration (A3)
- **Runs only if** E1 did not hit F1a.
- **Arms:** heterogeneous aggregate-and-synthesise with pool members as proposers; **Self-MoA control** (the best single model sampled the same number of times, same aggregator); best single model with an equal total token budget spent on longer reasoning.
- **Budget:** 15–25 GPU-hours.
- **Success criterion (proposed):** heterogeneous beats Self-MoA by ≥ 2 points pooled at equal total generated tokens.
- **Failure condition:** it does not. Then heterogeneity adds nothing at the output level, in line with Li et al. 2025, and A3 is closed.

### E5 — Teacher-sourced adapters on a shared backbone (A4, tests M2)
- **Requires training** (adapters only; backbone frozen). **Approval needed separately.**
- **Local scope:** backbone Gemma 4 E2B or Qwen3.5-0.8B/2B (subject to E0); teachers are the locally runnable models ranked in E1. A 4B-class backbone or current DeepSeek teachers require cloud GPUs or hosted APIs, and API terms must be checked first.
- **Arms:**
  1. stock backbone;
  2. stock model one size up at equal VRAM (the "just use a bigger model" baseline);
  3. per-domain adapters, each trained on data from the best teacher for that domain;
  4. per-domain adapters, all trained on data from the single best overall teacher;
  5. per-domain adapters trained on ground-truth data only, same token budget (controls for "any fine-tuning helps");
  6. one merged adapter trained on all domains, parameter count equal to the sum of arm 3;
  7. routed adapters (arm 3 with the E3 router) vs oracle adapter choice.
- **Fixed across arms:** adapter rank and placement, training tokens, steps, seeds (at least 3).
- **Budget:** local, about 10–20 GPU-hours per backbone for three domains at 0.8–2B scale [Inference]; data generation by teachers 10–20 GPU-hours; cloud for larger backbones estimated separately at approval.
- **Metrics added:** capability retention off-domain; adapter size on disk and in VRAM; adapter switch time; effect of reusing cached context across an adapter switch versus re-encoding.
- **Success criteria (proposed), all required:**
  - arm 3 beats arm 1 by ≥ 5 points in-domain, with off-domain regression ≤ 2%;
  - arm 3 beats arm 4 by ≥ 2 points (teacher heterogeneity matters);
  - arm 7 beats arm 6 by ≥ 2 points (modularity matters);
  - arm 3 with router is not worse than arm 2 by more than 2 points while using less VRAM.
- **Failure conditions:** arm 3 ≈ arm 4 → M2 falsified, the heterogeneous element is dropped (adapters may still be useful); arm 7 ≈ arm 6 → modular routing unnecessary; arm 2 wins clearly → a larger stock model is the better use of the memory.

### E6 — Cross-family latent bridge (A5, tests M3)
- **Requires training** (translator only; both models frozen). **Approval needed separately.**
- **Local scope:** one small pair with hidden-state access, e.g. Gemma 4 E2B and Qwen3.5-0.8B or 2B, both directions if feasible. Larger pairs are cloud-only.
- **Arms:** receiver alone; sender alone; text hand-off (sender writes a summary of fixed token length, receiver reads it); hidden-state bridge at a fixed layer; the same bridge with the sender evicted before decoding; a shuffled-pairing control (translator trained on mismatched inputs) to show the gain is input-specific.
- **Budget:** 15–30 GPU-hours including translator training [Inference].
- **Success criteria (proposed):** bridge beats text hand-off by ≥ 2 points at equal receiver compute, beats the better single member, and holds on one task family not used to train the translator.
- **Failure conditions:** any of the three is missed → M3 falsified at this scale. Because the scale is small, a failure closes the local line of work; a pass justifies only a larger replication, not an architecture claim.

### E7 — Distilled composite student (A7)
- **Requires training of all student weights. Cloud resources for anything above about 2B.** **Approval needed separately.**
- **Arms:** stock student-size model; student distilled from the single best teacher; student distilled from per-domain best teachers; adapters from E5 on the same backbone (modular vs monolithic at equal training tokens).
- **Budget:** not estimated here; depends on student size and cloud pricing at approval time.
- **Success criterion (proposed):** multi-teacher student beats the stock model by ≥ 3 points pooled and beats the single-teacher student by ≥ 2 points.
- **Failure condition:** it does not beat the stock model → local distillation cannot improve on vendor models; A7 closed.
- **Role:** the control that tells whether modular A4 gives up anything relative to a monolithic student.

### E8 — MELM selective activation (S, M4) — blocked
- **Precondition:** the Step 0 track passes under its own frozen criteria (v3 or an approved successor) and a sufficiency test is separately designed and approved. This roadmap does not design it and does not anticipate its outcome.
- **If Step 0 ends negative:** E8 is not run and M4 is recorded as unsupported at this granularity for this model.
- **Comparison E8 would need, for the record:** partial-residency model vs the same model fully resident, vs the same model quantised to equal VRAM, vs a smaller stock model at equal VRAM, vs input-level contextual sparsity where reproducible.

## 4. Required comparisons — coverage

| Comparison requested | Where |
|---|---|
| Strongest individual-model baseline | E1 (C3, C4), reused in E2–E7 |
| Smaller specialised individual models | E1, E3 arm 2 |
| Conventional heterogeneous orchestration | E3 arm 3, E4 |
| Dynamic routing and model selection | E3 arms 4–6 |
| Adapter-mediated cross-model collaboration | E5 (adapters), E6 (latent bridge) |
| Distilled composite models | E7 |
| MELM-inspired selective activation | E8, blocked on Step 0 |

| Measure requested | Where |
|---|---|
| Task accuracy, completion quality | all |
| Capability retention | E5, E7 |
| Latency, throughput | E0, E2, E3 onward |
| Peak VRAM, system RAM | all |
| Total computational cost | token counts and GPU-seconds, all |
| Model-loading overhead | E0, E2 |
| Energy | all, where sensors allow; method stated per run |
| Routing accuracy | E3, E5 arm 7 |
| Inter-model coordination failures | E3, E4, E6 |
| Performance per unit compute | accuracy per GPU-second and per joule, all |

## 5. Order, dependencies and decision points

```
E0 ──► E1 ──► E3 ──► (E4)
 │      │       
 │      ├────► E5 ──► E7        (training; separate approval; E7 cloud)
 │      └────► E6               (training; separate approval)
 └───► E2 (part a needs only E0; part b uses E1 results)

Step 0 track (independent) ──► E8 only on a pass
```

| Priority | Experiment | Training | Local | Why this position |
|---|---|---|---|---|
| 1 | E0 | no | yes | everything depends on the stack working |
| 2 | E1 | no | yes | cheapest experiment that can stop most of the programme |
| 3 | E2 | no | yes | settles whether dynamic loading is worth pursuing; part a is nearly free |
| 4 | E3 | router only | yes | converts headroom into a realised number |
| 5 | E5 | adapters | small backbones | lead architecture candidate |
| 6 | E4 | no | yes | cheap closure of the output level |
| 7 | E6 | translator | small pairs | bounded novelty test |
| 8 | E7 | full | cloud | control; only if E5 passes |
| — | E8 | — | — | blocked on Step 0 |

Decision points:

- **After E1.** Headroom below threshold and a larger single model on top → report that conventional single-model deployment is the efficient choice on this hardware; continue only with E2 part a, the cascade arm of E3, and E5 if approved (E5 does not depend on peer complementarity at inference, though its M2 question weakens if teachers do not differ by domain).
- **After E2.** Dynamic loading loses to co-residency and to one larger model → drop swapped pools; the tiered-memory hypothesis survives only for small modules (adapters), which E5 tests.
- **After E5.** Teacher heterogeneity does not matter → drop "heterogeneous" from the programme and describe what remains accurately: routed domain adapters on a shared backbone.
- **Programme-level stop.** If E1 hits F1a and F1b, and E5 arm 2 wins, there is no measured basis for heterogeneous MELM on this hardware. That conclusion is to be reported as the result.

## 6. Total local budget (no-training stages)

| Stage | GPU-hours |
|---|---|
| E0 | 3–5 |
| E1 | 40–80 |
| E2 | 6–10 |
| E3 | 15–30 |
| E4 | 15–25 |
| **Total without training** | **about 80–150** |

Step 0 v1 overran its estimate by about 12% and v2 by about 10% [Repo]; add a 15% margin. E5 and E6 add roughly 35–70 GPU-hours locally at small scale. E7 is cloud and unpriced.

## 7. What this roadmap cannot settle

- Results on 0.8–2B backbones and pairs (E5, E6) may not transfer to 4B and above.
- Text-only evaluation ignores the multimodal abilities of Gemma 4 and Qwen3.5/3.8.
- A pool built from today's models is a snapshot; complementarity may differ for future releases.
- Energy readings from software sensors are approximate and exclude the rest of the system unless a wall meter is used.
- None of these experiments tests whether domain-specific structure can be extracted from a model. That question stays with Step 0.
