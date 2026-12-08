# Heterogeneous MELM — Architecture Proposal (Lane A)

**Status:** design only, 16 Nov 2026. Nothing was implemented, trained or run on a GPU. No existing document, script, config or result was changed.
**Companions:** [independent-feasibility.md](independent-feasibility.md) (Lane B, critique and references), [experimental-roadmap.md](experimental-roadmap.md) (experiments E0–E8 and gates).
**Relationship to Step 0:** independent track. Step 0 v1 (inconclusive), v2 (scorer rejected, stop condition 2) and v3 (approved, not yet run) are taken as they stand; see §6.

Evidence labels follow `documentation/scalpel-feasibility/`:
**[Verified]** primary source read on 16 Nov 2026 · **[Repo]** measured in this repository · **[Reported]** secondary source, not confirmed · **[Inference]** reasoning from verified facts · **[Assumption]** number chosen for estimation, unmeasured · **[Speculation]** unsupported.

## 1. Question and short answer

Can several independently trained open-weight models contribute specialised capability to one MELM system, with a measurable gain over single models and over conventional multi-model orchestration?

Short answer from the design work:

- Integration at the **output** and **routing** levels is feasible today without training. It is also established practice, so it carries little novelty, and it raises total memory rather than lowering it.
- Integration at the **representation** and **distillation** levels is feasible only with additional training. Both have published precedents.
- Integration at the **parameter** level across model families is not defensible without retraining so extensive that the result is a new model.
- The candidate that best fits MELM's original objective (small, independently loadable modules, low VRAM residency) is **A4: capability adapters on one shared backbone, with heterogeneous models used as teachers rather than as runtime components**. It is the least "multi-model" option at inference time.
- Whether any of this beats one well-chosen single model on a 16 GB card is unknown and is the first scientific question the roadmap measures (E1, after the E0 stack preflight).

## 2. Candidate models — verified facts

| Model | Size | Decoder layout | Width / layers | Vocabulary | Licence | Source |
|---|---|---|---|---|---|---|
| `google/gemma-4-E4B-it` | 4.5B effective, 8B with embeddings | attention, 512-token sliding window, per-layer embeddings (PLE) | 2560 / 42, FFN 10240, 8 heads, 2 KV heads | 262,144 | Apache-2.0 | [Verified] model card and `config.json` |
| Gemma 4 family | E2B, E4B, 12B, 26B A4B (MoE), 31B | — | — | — | Apache-2.0 | [Verified] Google docs and card |
| `Qwen/Qwen3.5-4B` | 4B (hub widget: 5B with vision encoder) | 8 × (3 Gated DeltaNet + 1 gated attention) | 2560 / 32 | 248,320 | Apache-2.0 | [Verified] model card |
| `Qwen/Qwen3.5-0.8B` | 752M decoder parameters | 18 linear-attention + 6 full-attention layers | — / 24 | tied embeddings, 254M | Apache-2.0 | [Repo] `04-step0-protocol.md` |
| Qwen3.5-2B, 9B | 2B, 9B | same family | not checked | not checked | Apache-2.0 | [Reported] |
| `Qwen/Qwen3.8-27B` | 27B (widget: 28B) | 16 × (3 Gated DeltaNet + 1 gated attention), multi-token prediction | 5120 / 64, FFN 17408 | 248,320 | Apache-2.0 | [Verified] model card |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` / `-14B` | 7B / 14B | Qwen2.5 weights fine-tuned on 800k R1 samples | not checked | Qwen2.5 tokenizer | MIT, base Apache-2.0 | [Verified] model card |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 552B backbone + 196B "Engram" memory; 8B/16B active | MoE, 384 routed experts per layer | 40 layers | not checked | MIT | [Verified] model card |

Identification notes:

- **"Gemma 4 E4B" exists** as named. "E" means effective parameters. The gap between 4.5B and 8B is embedding tables: 262,144 × 2560 main embedding (0.67B) plus 262,144 × 256 × 42 per-layer tables (2.82B), 3.49B in total [Inference from `config.json`; matches the card's 8B − 4.5B].
- **"Qwen 3.8" exists, but its smallest open model is 27B.** The other open Qwen3.8 weights are a 125–180B MoE under a community licence and a 2.4T MoE [Reported; hub listing verified for names and sizes]. There is no small Qwen3.8. The small current-generation Qwen models are **Qwen3.5** (0.8B, 2B, 4B, 9B), the family Step 0 already uses.
- **DeepSeek has no current-generation model that fits this hardware.** Every V4 checkpoint is 290B+ parameters. The small models in the organisation are (a) the January 2025 **R1 distills**, which are Qwen2.5 and Llama 3.x weights, and (b) a "DeepSpec" collection (`dspark_*`, `dflash_*`, `eagle3_*` for Qwen3 and Gemma 4 targets) that has no model cards [Verified: no card]. The names suggest speculative-decoding draft heads; that is [Inference] and they are not used here.
- **Consequence:** a locally runnable "DeepSeek" component is a Qwen2.5 model carrying distilled R1 behaviour, two generations older than Qwen3.5. Current DeepSeek models can only act as a remote teacher or remote escalation target.
- Repo correction, recorded here and not edited in place: the evidence register estimates Qwen3.8-27B embeddings at about 0.75B parameters. With the verified dimensions the token embedding is 248,320 × 5120 = 1.27B parameters, about 2.5 GB in bf16 if tied with the output layer (tying is not confirmed on the card).

### 2.1 Architectural differences that matter

| Property | Gemma 4 E4B | Qwen3.5 / Qwen3.8 | R1-Distill-Qwen (Qwen2.5) |
|---|---|---|---|
| Sequence mixing | softmax attention, local window plus global layers | 3:1 Gated DeltaNet (linear recurrence) to gated attention | softmax attention |
| Per-token state | KV cache | recurrent state for DeltaNet layers plus KV cache for attention layers | KV cache |
| Embedding scheme | main table plus per-layer tables | one table | one table |
| Tokenizer | 262K vocabulary | 248K vocabulary | different, smaller vocabulary |
| Residual width at about 4B | 2560 | 2560 | n/a |

Three tokenizers, three state formats and two sequence-mixing mechanisms. The shared width of 2560 between Gemma 4 E4B and Qwen3.5-4B is a coincidence of design, not a shared basis: equal width makes a translation map square, it does not make the two residual spaces aligned [Inference].

## 3. The five integration levels

| Level | What crosses the boundary | Needs training | Both models resident at once | Step 0 dependence |
|---|---|---|---|---|
| Output | text | no | no | none |
| Routing | a decision (which model) | router only (small, CPU) | no | none |
| Representation | hidden states, KV or recurrent state, through a learned translator | yes (translator) | yes, during the hand-off | none |
| Parameter | weights or layers | yes, extensive, across families | n/a | high for selective reuse |
| Distillation | training signal only | yes (student or adapters) | no at inference | none |

These are different claims with different evidence. Success at one level says nothing about the next.

## 4. Architecture candidates

Shared hardware assumptions (RX 9070 XT, 16 GB VRAM, 64 GB RAM):

- Usable VRAM 15.9 GiB [Repo]. Weight budget **B_w = 12.5 GB** after reserving about 1.5 GB for runtime and desktop and about 2 GB for context state and activations [Assumption].
- Quantised sizes: Google's published figures for Gemma 4 (E2B 2.9, E4B 4.5, 12B 6.7, 26B A4B 14.4, 31B 17.5 GB at 4-bit; E4B 8.9 and 12B 13.4 GB at 8-bit; all include 20% overhead) [Verified]. Qwen3.5-4B about 3 GB and 9B about 6 GB at 4-bit [Reported]. Others estimated at 4.85 bits per weight: R1-Distill-Qwen-7B about 4.7 GB, 14B about 9.0 GB, Qwen3.8-27B about 16.5 GB [Inference].
- RAM-to-VRAM throughput: 2 / 6 / 12 GB/s for pessimistic / nominal / optimistic [Assumption; unmeasured on this machine]. The only local data point is a 2 s load of the 0.8B fp32 model [Repo], which bounds nothing tightly.
- Switching models discards the context state, because KV caches and DeltaNet states are model-specific. The prompt must be re-encoded by the incoming model. Prompt-encoding speed 500–2,000 tokens/s for 4–9B models at 4-bit [Assumption].
- Qwen3.5/3.8 linear-attention layers ran on a slow, memory-hungry reference implementation under ROCm in Step 0 (7.7 GiB for forward+backward on the 0.8B model at 1 × 512 tokens) [Repo]. Whether a quantised runtime supports these layers efficiently on this GPU is unverified and is roadmap gate E0.

### A1 — Routed heterogeneous specialists with tiered residency (routing level)

- **Mechanism.** A router assigns each request (or subtask) to one model from a pool. Models sit in system RAM; one or more are resident in VRAM; the scheduler loads and evicts. This is Arch-1/Arch-5 plus the tiered-memory hypothesis in `documentation/architecture/`, with real heterogeneous models as the specialists.
- **Compatibility.** No cross-model compatibility needed; each model keeps its own tokenizer and chat template.
- **Specialisation.** Assumed, not shown. Gemma 4 E4B, Qwen3.5 and the R1 distills are all general-purpose models. The R1 distills are tuned for step-by-step reasoning, and the 7B derives from a maths-tuned base [Verified]; that is the only documented specialisation in the pool. Complementarity must be measured (E1).
- **Routing.** Options, in increasing cost: fixed task-type rules, embedding classifier (as Arch-2 router), learned quality predictor (RouteLLM style). Multi-label routing, which `llm-direction.md` asks for, turns into sequential multi-model calls and multiplies cost.
- **State.** Text-only hand-off. A switch costs weight transfer plus full prompt re-encoding.
- **Memory.** VRAM: the largest resident model. RAM: the whole pool. Total memory goes up with every model added.
- **Cost of a switch** [Assumption-based estimate]: 4.5 GB model, 0.4–2.3 s transfer; 9 GB model, 0.75–4.5 s; plus 2–8 s to re-encode a 4,000-token context. Re-encoding can dominate.
- **Training.** Router only.
- **Failure modes.** Misrouting; thrashing under mixed workloads; specialists that are not actually better at their assigned domain; chat-template mistakes; a simpler configuration (all models co-resident, or one larger model) dominating.
- **Key structural point.** A pool of three 4-bit models (E4B 4.5 + Qwen3.5-4B 3.0 + R1-7B 4.7 = 12.2 GB) fits inside B_w with **no swapping at all**. Dynamic loading only matters when the pool exceeds VRAM, and in that regime the natural competitor is one larger model (Gemma 4 26B A4B or Qwen3.8-27B at 4-bit, Gemma 4 12B at 8-bit) [Inference].
- **Novelty.** Low. Router-plus-pool and model swapping are established (see Lane B §2.7, §2.8).

### A2 — Cascade with escalation (routing level)

- **Mechanism.** A small resident model answers first. A confidence or verification signal decides whether to escalate to a stronger model: locally Qwen3.8-27B at 4-bit with partial CPU offload, or a remote model.
- **Compatibility.** None needed.
- **Memory.** Small model in VRAM; the large model either stays in RAM and is swapped in (about 16.5 GB, exceeding VRAM, so part of it runs on CPU) or is remote.
- **Latency.** Good when escalation is rare; poor otherwise. Escalated requests pay for both models. Qwen3.8-27B with partial offload is assumed to generate at 3–10 tokens/s [Assumption].
- **Training.** None, or a small calibrator.
- **Failure modes.** Small-model confidence is poorly calibrated; escalation rate is high on the hard tasks that matter; cumulative cost exceeds running the large model alone.
- **Novelty.** Low (FrugalGPT, AutoMix, Hybrid LLM).

### A3 — Output-level ensemble (Mixture-of-Agents style)

- **Mechanism.** Several models answer; an aggregator model synthesises. On this hardware the proposers run sequentially or co-resident at 4-bit.
- **Cost.** At least (n proposers + 1 aggregator) full generations per request, plus aggregator context holding all proposals.
- **Failure modes.** Weak proposers lower aggregate quality; the published counter-evidence is that sampling the single best model several times often beats mixing different models (Lane B §2.2).
- **Role here.** A baseline that any more elaborate integration must beat, and a test of whether heterogeneity itself adds value. Not proposed as the MELM architecture.
- **Novelty.** None.

### A4 — Teacher-sourced capability adapters on a shared backbone (distillation level, modular at inference)

- **Mechanism.** One small backbone stays resident. Each capability is a low-rank adapter (LoRA or similar) trained on data generated or labelled by whichever heterogeneous teacher is best for that capability. At inference the router selects adapters; adapters are swapped or batched. Heterogeneous models never run at inference time.
- **Compatibility.** Sidesteps it. Teachers communicate with the student through text or output distributions, so tokenizers and architectures need not match. Logit-level distillation across tokenizers needs special losses (Lane B §2.6); sequence-level distillation needs nothing.
- **Module size.** An adapter of rank 64 on all linear maps of a 2560-wide, 32-layer model is about 120M parameters, about 0.24 GB in bf16; rank 16 about 60 MB [Inference; assumes FFN width 10240]. This is the one candidate that lands in MELM's 128 MB–2 GB module range with a known mechanism.
- **Memory.** Backbone in VRAM (3–6 GB at 4-bit, more if adapters require an unquantised backbone); adapter library in RAM; adapter transfer under 0.2 s at any assumed throughput. No context re-encoding on an adapter switch **if** the cached state is treated as invalid only from the switch point; strictly, a different adapter changes all hidden states, so reusing the cache is an approximation that must be tested [Inference].
- **Training.** Required for every adapter. Local training is plausible for Gemma 4 E2B and Qwen3.5-0.8B/2B backbones; 4B-class backbones are borderline on 16 GB, and Qwen3.5 backbones are further limited by the unoptimised linear-attention path under ROCm [Repo-based Inference]. Larger backbones need cloud GPUs.
- **Failure modes.** Adapters do not beat the unadapted backbone; a single adapter trained on all domains does as well as the routed set; teacher choice per domain makes no difference (then "heterogeneous" contributes nothing); interference when two adapters are active.
- **Efficiency.** This is a shared-backbone design. As `02-november-6-hypotheses.md` already notes for hypothesis C, the backbone relocates the memory cost; savings exist only relative to hosting several full models.
- **Novelty.** Components are established (LoRA, adapter serving, multi-teacher distillation). The open empirical question, per-capability teacher selection across model families, is narrow but testable.

### A5 — Cross-family latent bridge (representation level)

- **Mechanism.** A specialist model reads the input. A trained translator maps its internal state (hidden states, or KV/recurrent state) into the receiving model's space, and the receiver generates. The specialist can then be evicted, so only the receiver stays resident during decoding.
- **Compatibility.** Hardest of the feasible options. The translator must bridge different tokenisations (sequence lengths differ, so states must be aligned by position or pooled), different widths in general, and different state types (Gemma KV cache versus Qwen DeltaNet recurrent state). For the Gemma-to-Qwen direction there is no published translator for a recurrent linear-attention state; hidden-state injection at a chosen layer is the safer design [Inference].
- **Memory.** Both models must be loaded with hidden-state access during the hand-off, which rules out most quantised runtimes and points to small pairs (Gemma 4 E2B with Qwen3.5-0.8B/2B) on this hardware [Inference].
- **Training.** Translator training on paired forward passes; base weights stay frozen.
- **Failure modes.** No gain over simply passing text; gain disappears on tasks unlike the translator's training data; translator cost exceeds text cost at short contexts.
- **Novelty.** Moderate at most. KV-level and activation-level communication between different LLMs is published (Lane B §2.5). A bridge into a hybrid linear-attention receiver, and "encode with specialist, evict, decode with resident model", are not known to be covered, but novelty here is narrow.

### A6 — Cross-family parameter reuse (parameter level)

- **Mechanism as hoped for.** Take the "maths layers" of one family and the "language layers" of another and run them as one network, loading only the needed components.
- **Assessment.** Not defensible as stated. Independently trained networks do not share a residual basis; weight averaging and task arithmetic work only for models fine-tuned from a common initialisation; permutation alignment has been shown for small same-architecture networks, not for LLMs of different design (Lane B §2.4). Gemma attention blocks and Qwen DeltaNet blocks are not even the same function class.
- **What would be required.** (a) A trained stitching layer at every cross-family boundary, plus fine-tuning of downstream layers; (b) a shared tokenizer or a retrained embedding; (c) evidence that the stitched hybrid beats both parents at equal size. Meeting these amounts to training a new model, at which point A7 is the honest description.
- **Defensible narrow version.** Merging or adapter transfer **within one lineage** only: for example R1-Distill-Qwen-7B with other Qwen2.5-7B fine-tunes. That is established model merging, not heterogeneous integration, and it uses an old model generation.
- **Step 0 dependence.** Selective reuse of components would additionally need reliable functional localisation, which Step 0 has not delivered.
- **Recommendation.** Do not pursue. Keep as a recorded negative design decision.

### A7 — Unified distilled student (distillation level, monolithic at inference)

- **Mechanism.** Distil several teachers into one small student. One model at inference; no routing, no swapping.
- **Memory and latency.** Best of all candidates at inference time.
- **Training.** Highest. Meaningful runs at 2–4B are a cloud job; on local hardware only a 0.8–2B student with a short budget is realistic [Inference].
- **Failure modes.** Student does not beat an off-the-shelf model of the same size (these are already heavily distilled and tuned by their vendors); multi-teacher signal conflicts; licence or terms restrictions on teacher outputs.
- **Relation to MELM.** Achieves the efficiency objective by abandoning modularity. It is the control that tells us whether modularity buys anything.
- **Novelty.** None in mechanism.

### S — MELM selective activation inside a single model (not heterogeneous)

Loading only the functionally relevant units of one model. This is the original Scalpel hypothesis and remains gated by Step 0. It is listed for completeness because the assignment asks where selective activation is technically justified. On current evidence it is not yet justified (§6). The nearest published systems do it by activation sparsity, not by domain (Lane B §2.3).

## 5. Comparison

| | A1 routed pool | A2 cascade | A3 ensemble | A4 adapters | A5 latent bridge | A6 param reuse | A7 student |
|---|---|---|---|---|---|---|---|
| Integration level | routing | routing | output | distillation | representation | parameter | distillation |
| LLM training needed | no | no | no | adapters | translator | extensive | full student |
| Runs locally end to end | yes | yes | yes | small backbones | small pairs | no | small students |
| VRAM residency | one model | small model | one at a time | backbone + adapters | two during hand-off | n/a | one model |
| Total memory vs one model | higher | higher | higher | slightly higher | higher | n/a | equal or lower |
| Compute per request vs one model | equal, plus switches | higher on escalation | several times higher | about equal | higher | n/a | equal or lower |
| Needs weight-level localisation | no | no | no | no | no | yes | no |
| Mechanism novelty | low | low | none | low to moderate | moderate, narrow | n/a | none |
| Main risk | no complementarity | calibration | mixing hurts | no gain over one adapter | no gain over text | incompatible | no gain over stock model |

## 6. What Step 0 constrains

Facts carried over unchanged:

- v1: inconclusive (scorer gate failed on python, Spearman 0.55); vocabulary downgrade triggered [Repo].
- v2: scorer rejected at group level (wiki Spearman 0.398), stop condition 2; group effects strongly non-additive (median 1.8–5.2 times the summed single-unit estimates); C2 not run [Repo].
- v3: approved with frozen clarifications; not run as of this document. Its outcome is unknown, and nothing here presumes it [Repo].

Constraints on this proposal:

| Question | Answer |
|---|---|
| Which candidates need reliable weight-level localisation? | A6 (selective component reuse) and S. No other candidate. |
| Which remain feasible if Taylor-based localisation fails? | A1, A2, A3, A4, A5, A7. They treat every model as a whole. |
| Which can be evaluated without altering weights? | A1, A2, A3 fully. A5 trains a translator and A4 trains adapters, but base weights stay frozen. |
| Which need additional training? | A4, A5, A7; A1 only a router. |
| Can other attribution methods support S? | Possibly: direct group ablation, attribution patching with corrections, learned masks, activation-based scores. Each is a new protocol. The v2 non-additivity finding applies to any method that sums per-unit scores, so set-level measurement is the safer design (Lane B §4). |
| Does heterogeneous integration preserve the efficiency objective? | Not by itself. A1–A3 and A5 add models, so total memory and usually compute rise; only peak VRAM can be held constant. A4 and A7 preserve the objective, and they do so through a shared backbone or a single student, not through extraction. |

A negative Step 0 result therefore closes S and A6 at this granularity and leaves the rest untouched. A positive v3 result would make v1's measured conditions claimable with the set-level caveat; it would still not show that any unit set can run alone, and it would not bear on cross-model compatibility.

## 7. Candidate MELM-specific mechanisms

Stated here; novelty and falsifiability are assessed in Lane B §5 and tested in the roadmap.

- **M1 — Complementarity-gated pooling.** Admit a model to the pool only if it adds oracle headroom above a fixed threshold at a fixed VRAM budget. A decision rule, not a mechanism.
- **M2 — Teacher-per-capability adapters.** A4 with the teacher chosen per domain from different families.
- **M3 — Encode-evict-decode bridge.** A5 with the specialist evicted before decoding.
- **M4 — Domain-conditional partial residency.** S applied per model: only domain-relevant units of the resident model in VRAM. Blocked by Step 0.

## 8. Recommendation from Lane A

1. Treat A1, A2 and A3 as **baselines and measurement vehicles**, not as the contribution.
2. Treat **A4** as the lead architecture candidate, conditional on E1 showing that teachers differ by domain and on E5 showing that adapters beat the stock backbone.
3. Treat **A5** as a small, bounded side experiment.
4. Do not pursue **A6**.
5. Keep **A7** as the control that modular candidates must match.
6. Leave **S** to the Step 0 track.

Lane B reviews these recommendations and disagrees in places; see [independent-feasibility.md](independent-feasibility.md) §3.
