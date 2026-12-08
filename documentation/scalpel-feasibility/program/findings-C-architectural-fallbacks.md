# Findings — Worker C: Architectural Fallback Pathways

**Lane:** `research/architectural-fallbacks`, baseline `a4b3c0b`. **Date:** 16 Nov 2026. **Status:** literature and arithmetic only. No GPU run, no training, no weight, container or system change. Nothing in `0*.md`, `results/` or the v1–v3 scripts was edited. Reserved `eval` sequences 152–255 were not read. Worker A's and B's branches were not read. Experiments below are proposals.

## 1. Question

If no clean, loadable domain subset of weights exists inside a dense pretrained model, which architectural pathways could still deliver MELM's four goals on one RX 9070 XT (15.9 GiB, ROCm, no custom kernels)?

- **G1** reduced active VRAM;
- **G2** selective subject-specific execution;
- **G3** retained language capability;
- **G4** practical inference efficiency on the owner's stack.

## 2. Short answer

1. No pathway meets all four goals with the 27B model's capability intact. Every pathway that keeps G3 at 27B level either keeps the weights resident or pays for their absence in throughput. [Inference]
2. The pathway with the most support is the least novel: **a small resident backbone with loadable domain adapters, escalating to the 27B model when needed**. Its modules fall naturally in the 128 MB–2 GB range. It does not extract anything from the 27B model. [Inference from established parts]
3. **Per-token streaming of weights over PCIe cannot beat running the off-GPU part on the CPU** during generation; streaming only pays for prompt encoding and batch work. Residency at module granularity pays only if the needed set is stable for many tokens, and for a dense model that stability is exactly the component-discovery question (Worker B's lane). [Inference, arithmetic in §4.4]
4. The one cheap measurement that could reopen selective execution *inside* the large model without static components is **per-token (contextual) FFN sparsity** on the Qwen family. It is untested on this architecture and needs no training. [Inference]

## 3. Method, labels and limits

- **Labels.** [Verified]: confirmed this session against the primary source's abstract or listing (not the full text, unless stated). [Reported]: stated in a secondary source or recalled from memory, not confirmed here. [Inference]: my reasoning or arithmetic. [Speculation]: plausible, unsupported. [Repo]: taken from tracked files of this repository (the convention already used in `documentation/heterogeneous-integration/`).
- **Sources read in the repo.** Handoff, delegation plan, `README.md`, `01`, `02`, `03`, `05`, `07`, `09`, `evidence-register.md`, and, for alignment only, the headings and hardware sections of `documentation/heterogeneous-integration/` (roadmap experiments E0–E8). This report refers to those experiments instead of redesigning them.
- **Limit.** Literature was checked at abstract level through web search. No full text was read. Coverage of 2025–2026 work is thin (one search surfaced it).

### 3.1 Facts the analysis rests on

| Fact | Value | Label |
|---|---|---|
| Host | Ryzen 9 9950X3D, 64 GB RAM, RX 9070 XT 15.92 GiB, ROCm 7.1.1, torch 2.13 | [Repo] |
| Monolithic reference | `Qwen3.8-27B` Q4_K_M GGUF, about 15.6 GiB resident | [Repo, handoff] |
| `Qwen3.8-27B` shape | 64 layers = 16 × (3 Gated DeltaNet + 1 gated softmax attention), each followed by an FFN; hidden 5,120; FFN width 17,408; vocabulary 248,320; about 27.8B parameters; dense, not MoE | [Reported] mirrors of the model card (NVIDIA NGC, Together, haimaker); official card not opened |
| Embedding table | 248,320 × 5,120 = 1.27B parameters = 2.5 GB bf16, about 0.77 GB at 4.85 bits/weight | [Inference] |
| FFN share | 3 × 5,120 × 17,408 = 267M per layer if the FFN is a three-matrix gated unit; × 64 = 17.1B, about 62% of the model | [Inference]; the three-matrix form is assumed, it makes the total consistent with 27.8B |
| Mean layer size | about 415M parameters = 0.83 GB bf16 = 0.25 GB at 4.85 bits/weight | [Inference] |
| Whole model at 4.85 bits/weight | 16.8 GB = 15.7 GiB, consistent with the 15.6 GiB observed | [Inference] |
| RAM-to-VRAM throughput | 2 / 6 / 12 GB/s assumed in the roadmap; unmeasured on this machine | [Repo, assumption] |
| PCIe ceiling | 16 lanes of PCIe 5.0 carry about 63 GB/s, PCIe 4.0 about 31.5 GB/s, before any software overhead; the card's link generation on this board is not recorded | [Reported, from memory] |
| Step 0 static masking | keeping a score-selected 50% of units and mean-ablating the rest raises loss from 1.2–3.2 to 3.9–6.6 nats; random 50% gives 8–10 nats | [Repo, `05`] |
| Step 0 group effects | 64-unit MLP groups span about three orders of magnitude in loss effect; effects are strongly non-additive | [Repo, `07`, `09`] |

Consequence: the reference already fills the card. At 15.6 GiB resident there is roughly 0.3 GiB left for context state, so "the 27B model fits" is true only for short contexts. Any pathway that frees 3–4 GiB has practical value even with no modularity at all. [Inference]

## 4. Pathways

### 4.1 Activation-based modularisation

**Mechanism.** Leave the weights intact and decide at run time, from activations, which parts execute. Three variants: (a) group FFN neurons that fire together into "experts" and train a small router to pick experts per input (MoEfication); (b) replace each MLP by a wide, sparsely active dictionary (transcoder) whose active features are the modules; (c) gate or steer along activation directions.

**Established evidence.**
- MoEfication (Zhang et al., Findings of ACL 2022, arXiv 2110.01786): using 10–30% of FFN parameters per input keeps over 95% of original performance on GLUE, SQuAD and RACE with BERT- and T5-class models; about 2× FFN speedup at 20–25%. [Verified, abstract]
- Transcoders (Dunefsky, Chlenski, Nanda, NeurIPS 2024, arXiv 2406.11944) approximate an MLP sublayer with a wider sparse layer on models of 120M–1.4B parameters. [Verified, abstract] They are larger than the layer they replace and add loss when spliced in. [Reported, from memory]
- Step 0 v1 used a gradient-free activation score as a robustness check: top-25% MLP sets by that score differ across far domain pairs (DSI 0.45–0.52). [Repo, `05`]

**Hypothesis, not evidence.** That co-activation groups in a 27B gated-FFN model are few, stable and domain-aligned enough to be loaded as units. MoEfication was shown on ReLU/GELU encoders evaluated on fine-tuned downstream tasks, not on generative language modelling in a smooth-gated model. [Inference]

**Against the goals.** G1: none by itself; all experts must be reachable, so they stay resident unless the routing is stable over a session. Variant (b) increases memory. G2: yes per input, not per subject. G3: partial, with a measured few-percent loss in the published setting. G4: gains need gather-and-multiply on selected rows, which PyTorch can do without custom kernels, but not inside a quantised GGUF runtime. [Inference]

**Obstacles on this stack.** Router training is training. The 18-of-24 (0.8B) and 48-of-64 (27B) linear-attention layers are untouched by any of this; only the FFN is addressed. A static grouping of neurons is component discovery. **That part depends on Worker B's lane and is not designed here.**

**Trade-off.** Small compute saving in the FFN in exchange for router error, with no VRAM saving unless the groups are stable.

**Smallest falsifiable experiment.** Shares experiment X1 in §4.2 (it records the per-token FFN activations this pathway would need). The pathway-specific reading: **falsified as a residency mechanism if** the union of per-token active channels over a 512-token sequence exceeds 80% of the layer at the keep fraction that preserves loss. Then nothing is stably absent and there is nothing to unload. No additional GPU time.

### 4.2 Sparse execution (contextual and activation sparsity, conditional compute)

**Mechanism.** For each token, compute only the FFN channels (and possibly heads) that matter for that token. Optionally keep frequently used "hot" channels on the GPU and the rest in host RAM, computed on the CPU when they fire.

**Established evidence.**
- Deja Vu (Liu et al., ICML 2023, arXiv 2310.17157): input-dependent subsets of heads and MLP parameters reproduce the dense output; over 2× latency reduction on OPT-175B against FasterTransformer, no stated quality loss. [Verified, abstract] OPT uses ReLU. [Reported, from memory]
- PowerInfer (Song et al., arXiv 2312.12456): hot neurons on GPU, cold on CPU, with online predictors; up to 11.69× over llama.cpp on one RTX 4090, typical end-to-end 2.5–5.7×. The evaluated models are ReLU or ReLU-converted ("LLaMA(ReGLU)-13B", "Falcon(ReLU)-40B"). The engine is 4,200 lines of C++ and CUDA added to llama.cpp. [Verified, abstract and paper excerpts]
- ReLU Strikes Back (Mirzadeh et al., arXiv 2310.04564) and ProSparse (arXiv 2402.13516): about 89–90% activation sparsity after replacing the activation and **further training**. [Verified, abstract]
- Training-free methods for smooth gated FFNs: TEAL (ICLR 2025, arXiv 2408.14690) reports 40–50% model-wide activation sparsity with minimal degradation on Llama-2/3 and Mistral; Prox (arXiv 2607.27591, July 2026) reports up to 1.99× decoding speedup at 70% FFN sparsity on Llama-style models. [Verified, abstract-level search summary] CATS (arXiv 2404.08763). [Reported]
- Trained conditional compute: LayerSkip (ACL 2024, arXiv 2404.16710) up to 2.16× with early exit and self-speculation, after dedicated training. [Verified, abstract] Natively MoE models activate a fraction of parameters per token; Gemma 4 26B A4B is listed in the repo as such a model. [Repo] MoE experts in published models route more by syntax and position than by subject. [Reported, from memory]

**Hypothesis, not evidence.** That any of this holds for the Qwen3.5/3.8 family. No source found measures contextual sparsity on a model with Gated DeltaNet mixers, and no source applies it to those mixers at all. [Inference]

**Against the goals.** G1: only in the hot/cold form. Upper bound on the 27B model if 30% of FFN channels are hot: FFN 10.4 GB → 3.1 GB, plus 6.4 GB of non-FFN weights, about 9.5 GB resident instead of 16.8 GB. [Inference, assumes §3.1 shapes] G2: selective per token, which is stronger than per subject but is not a loadable subject module. G3: good at 40–50% sparsity in published dense models; unmeasured here. G4: the published speedups come from CUDA or C++ engines. On ROCm with stock PyTorch the saving must come from indexed matmuls, and whether that beats a dense matmul at these widths on this GPU is unknown. [Inference]

**Obstacles.** ReLU-style sparsity needs retraining of a 27B model, which is out of reach locally. Training-free sparsity gives 2× compute at best and no VRAM by itself. A hot/cold engine in the GGUF runtime is custom C++/GPU code; whether "no custom kernels" forbids it needs the owner's ruling. Step 0 showed that *static* 50% sets cost several nats; that says nothing about *per-token* sets, which is the open question. [Inference]

**Trade-off.** Up to 2× FFN compute, possibly several GiB of VRAM, against predictor error, engineering in an unsupported runtime, and CPU work for cold channels.

**Smallest falsifiable experiment — X1, per-token FFN sparsity on `Qwen3.5-0.8B`.**
- *Measures.* With runtime masking only (as in Step 0b, weights untouched): for keep fractions 70/50/30/20/10% of FFN intermediate channels chosen **per token** by the magnitude of that token's own gate activation (an oracle, the upper bound for any predictor), the loss change on already-used sequences (`eval[:128]`), five corpora, bf16. Also records, per layer, the union of selected channels over each sequence and over each corpus, and a same-fraction random-per-token control.
- *Falsifies the pathway if* the oracle at 50% keep raises loss by more than 0.10 nats on any corpus (published dense models tolerate this level), **or** the per-sequence union at the best passing fraction exceeds 80% of channels (no residency benefit; compute benefit only).
- *Supports further work if* 30% keep stays within 0.10 nats and the per-corpus union stays below 60%.
- *Cost.* About 5 corpora × 128 sequences × 7 conditions × 0.42 s ≈ 0.5 GPU-h of forwards; allow 1.5–2 GPU-h with hooks and checkpoints. Peak VRAM as Step 0b (about 8.7 GiB).
- *Must not touch.* Weights; `eval[152:]`; v1–v3 artifacts; any static per-domain channel ranking or selection rule (that is discovery, Worker B). Thresholds above are proposals for the Lead to fix before any run.

### 4.3 Knowledge distillation into domain specialists

**Mechanism.** Train small models (0.8–4B, 0.5–3 GB at 4-bit) on one domain using the 27B model's outputs. Load one specialist at a time; a router picks it.

**Established evidence.**
- Task and domain students can approach a larger teacher on the distilled distribution; a January 2026 study on domain-specific LLM distillation reports students matching or exceeding a fine-tuned teacher on several tasks and names the capacity gap as the limit (arXiv 2601.10114). [Verified, abstract-level search summary]
- Specialisation costs generality: a September 2026 preprint reports that specialists which drift from general behaviour pass the same pattern to their students (alphaXiv 2609.13770; title not confirmed). [Reported]
- Fact recall falls with model size, including for models trained from scratch (Jin et al.). [Repo, `evidence-register.md` L1, itself Reported]
- DistilBERT-class results (about 40% smaller, about 97% of GLUE) are the usual reference point. [Reported, from memory]

**Hypothesis.** That a distilled student of a given size beats the **stock** model of the same size in the same family by a useful margin on its domain. Stock Qwen3.5 models at 0.8B, 4B and 9B already exist [Repo], so the specialist competes with a free alternative. [Inference]

**Against the goals.** G1: yes, fully; the 27B model is absent at inference. G2: yes at whole-model granularity. G3: not retained; the student has a small model's general competence and knowledge. G4: best of all pathways; small quantised models are fast. By the programme's own criterion in `02`, this is a student, not extraction. [Inference]

**Obstacles.** Training is not currently permitted. Teacher generation is slow at 27B on this card. Back-propagation through the linear-attention reference path was memory-hungry in Step 0 (7.7 GiB at 1 × 512 tokens, fp32, 0.8B) [Repo], so students above about 2B may not train locally at useful sequence lengths. [Inference]

**Trade-off.** Maximum VRAM and speed gain for a permanent loss of breadth and a real training cost per domain.

**Smallest falsifiable experiment — D1, in two parts.**
- *D1a, no training (equivalent to roadmap E1 restricted to one family).* Measure the domain gap between stock small Qwen models and the 27B GGUF on two domains. *Falsifies the need for the pathway if* a stock model that fits the 2 GB module budget is already within the tolerance of the 27B model on the domain; then routing to stock models suffices. About 2–3 GPU-h. Touches no weights.
- *D1b, needs training approval.* One domain, 0.8B student, teacher text from the 27B model, against the control "same student, same token budget, ground-truth domain text, no teacher". *Falsifies the pathway if* the distilled student does not beat that control, or closes less than 25% of the D1a gap. Rough cost: 0.5M teacher tokens at an assumed 10–30 tokens/s is 5–14 GPU-h, plus 1–3 GPU-h of training; 8–17 GPU-h in total. [Assumption-based] Writes new student weights to a new file; base weights untouched.

### 4.4 Dynamic CPU/GPU weight residency

**Mechanism.** Keep all weights in host RAM (64 GB holds the 16.8 GB GGUF several times over, but not the 54 GB bf16 model with comfort) and decide what is in VRAM: (a) a fixed split, some layers on GPU and the rest executed on CPU; (b) streaming, where layers pass through VRAM in turn; (c) expert or module caching, where the needed blocks are loaded on demand; (d) whole-model swapping among a pool.

**Established evidence.**
- Fixed layer split is standard in GGUF runtimes; CPU-side layers are much slower. [Reported; repo §2.8 of `independent-feasibility.md`]
- FlexGen (Sheng et al., ICML 2023, arXiv 2303.06865): OPT-175B on one 16 GB T4 with 208 GB RAM at 1 token/s, **at an effective batch size of 144**; it is a throughput result, not an interactive one. [Verified, abstract]
- Expert offloading for a native MoE (Eliseev and Mazur, arXiv 2312.17238): Mixtral-8x7B at 2–3 tokens/s on T4, RTX 3060 and 3080 Mobile using an LRU expert cache and speculative expert loading. [Verified, abstract]
- Layer-by-layer loading from disk (AirLLM) runs very large models in a few GiB at seconds to minutes per token. [Reported, from memory]

**Budget arithmetic for this workstation.** [Inference throughout; shapes from §3.1, throughput from the roadmap's assumptions]
- One forward pass touches every weight once. A fraction *f* held outside VRAM costs *f* × 16.8 GB of transfer **per forward pass** if streamed.
- Generation is one pass per token. With *f* = 0.25 (4.2 GB, freeing about 3.9 GiB): 0.7 s per token at 6 GB/s, 0.35 s at 12 GB/s, and 0.07 s even at the PCIe 5.0 ceiling. The GPU waits during the copy.
- The alternative for the same 4.2 GB is to run those layers on the CPU, which reads them from RAM at memory bandwidth (tens of GB/s on dual-channel DDR5 [Reported, from memory]) with no copy. The roadmap assumes 3–10 tokens/s for this configuration. **Streaming during generation is therefore dominated by the fixed split** unless measured transfer exceeds roughly 40 GB/s, which is above anything assumed for this machine.
- Prompt encoding is one pass over many tokens. Streaming the whole model once costs 16.8 GB ÷ 6 GB/s ≈ 2.8 s regardless of prompt length. **Streaming pays for prefill and batch scoring, not for decoding.**
- Module caching pays when the needed set changes rarely. A 2 GB module costs 0.17–1 s to load at 12–2 GB/s; amortised over a 500-token answer that is negligible. But a dense model needs all of its weights for every token, so there is no rarely-changing set unless separable components exist. **This is the point where residency depends on component discovery (Worker B) or on a natively modular model (MoE, adapters, specialists).**
- Gated DeltaNet layers carry a fixed-size recurrent state instead of a growing key–value cache, so per-layer state is small; the 16 softmax-attention layers still carry a cache that grows with context. State is model-specific, so swapping whole models forces prompt re-encoding (the roadmap's switch-cost model). [Inference]

**Against the goals.** G1: yes, directly and by any chosen amount. G2: no; nothing is subject-specific. G3: fully retained; the model is unchanged. G4: degrades in proportion to what is moved off the GPU.

**Obstacles.** Throughput of the CPU side for Gated DeltaNet layers in the owner's GGUF runtime is unmeasured. Pinned-memory transfer rates on this ROCm stack are unmeasured. A custom streaming scheduler inside the runtime may count as custom code.

**Trade-off.** VRAM for tokens per second, at an exchange rate that one measurement would fix.

**Smallest falsifiable experiment — R1.**
- *Part a (identical to roadmap E2a).* Transfer blocks of 128 MB to 9 GB from locked RAM, page cache and NVMe to VRAM; record throughput and variance. No model. Under 1 GPU-h.
- *Part b, offload curve.* The existing 27B GGUF in the owner's existing runtime, with 64, 56, 48, 40 and 32 of 64 layers on the GPU: resident VRAM, prompt-encoding rate and generation rate on fixed prompts. About 1–2 GPU-h.
- *Falsifies "residency alone is a usable fallback" if* freeing 4 GiB (about 16 layers off the GPU) drops generation below 3 tokens/s (the roadmap's G0 floor for this model) or below one third of the fully resident rate.
- *Falsifies streaming for decode if* part a measures under 40 GB/s (expected).
- *Must not touch.* Weights (the GGUF is read-only), kernels, the container image beyond what the owner already runs, any Step 0 artifact.
- R1b is also the **control** every other pathway must beat: equal VRAM, same model, no method.

### 4.5 Hybrid specialist architectures

**Mechanism.** A general backbone stays resident. Domain capability arrives as (a) low-rank adapters loaded per subject, (b) small specialist models chosen by a router, or (c) a cascade in which a small resident model answers and a larger one is called when needed.

**Established evidence.**
- LoRA adapters (arXiv 2106.09685) are the standard way to add domain behaviour to a frozen backbone; many adapters can be served on one backbone (S-LoRA). [Reported, from memory; repo §2.10]
- Composition and routing of adapters: LoraHub (arXiv 2307.13269) composes task LoRAs and roughly matches few-shot in-context learning on Big-Bench Hard; "Towards Modular LLMs by Building and Reusing a Library of LoRAs" (arXiv 2405.11157) finds that tuning both routing and expert parameters beats tuning routing alone. [Verified, abstract-level]
- Routing between a weak and a strong model: RouteLLM (ICLR 2025, arXiv 2406.18665) reports over 2× cost reduction with "minimal impact" on quality. [Verified, abstract]
- Composition through learned cross-attention between two frozen models: CALM (arXiv 2401.02412). [Verified, abstract] Needs both models resident.
- Tiny targeted weight deltas can shift behaviour: the Astra edit, 131,072 weights. [Repo, `01`, Verified there] It repaired a failure mode; it did not add domain ability.

**Sizes.** [Inference from §3.1 shapes] A rank-16 adapter on every FFN and mixer projection of the 27B model is about 0.11B parameters, roughly 220 MB at bf16; rank 64 is about 0.9 GB. Adapter modules therefore land inside the 128 MB–2 GB target without any design effort. On a 4B backbone (about 3 GB at 4-bit [Repo, Reported]) the same ranks give tens to low hundreds of MB.

**Hypothesis.** That a small backbone plus a domain adapter closes a useful part of the gap to the 27B model on that domain, and that a cheap router sends the right queries to the right adapter or escalates correctly. Neither is shown for this family. [Inference]

**Against the goals.** G1: only if the resident backbone is small. With the 27B backbone the adapters add VRAM. With a 4B backbone, about 3 GB plus adapters stays resident and 12 GiB is free. G2: yes; the adapter is a subject module that is loaded, executed and evicted. G3: retained at the backbone's level, not the 27B model's; the cascade recovers 27B quality at 27B cost for the escalated share. G4: good for the small path; an escalation costs a model switch (roadmap §1.3: seconds, dominated by re-encoding).

**Obstacles.** Adapter training is training and is not currently permitted. Applying LoRA files to a quantised GGUF model in the owner's runtime, including on Gated DeltaNet projections, is unverified. Training through the slow linear-attention path limits backbone size (see §4.3). Speculative decoding with the 27B model is excluded because both models must be resident and the 27B model fills the card. [Inference]

**Trade-off.** Meets the module-size target and selective loading by established means, at the price of low novelty and of quality bounded by the small backbone except when escalating.

**Smallest falsifiable experiment — H1 (needs training approval; a reduced form of roadmap E5).**
- *Measures.* One rank-16 LoRA for one domain (python) on `Qwen3.5-0.8B`, trained on that corpus's `score_*` sequences, evaluated on `eval[:128]` for all five corpora: target-domain loss change, off-domain loss change with the adapter loaded, and the stock loss of the next size up in the family on the same sequences.
- *Falsifies the pathway if* the adapter closes less than 25% of the loss gap between the 0.8B model and the next stock size on the target domain, **or** a parameter-matched adapter trained on mixed-domain text does as well (then the gain is not subject-specific).
- *Cost.* About 3–6 GPU-h including the controls. [Assumption-based; backward-pass rate on this stack is taken from Step 0 scoring]
- *Must not touch.* Base weights (adapter saved as a separate file; fingerprint check as in Step 0), `eval[152:]`, v1–v3 artifacts. Note that `score_*` and `eval[:128]` are already-used sequences; results are exploratory and cannot serve as a gate.
- *No-training precursor.* D1a's gap measurement tells whether there is a gap worth closing; run it first.

## 5. Comparison

| Pathway | G1 VRAM | G2 selective | G3 capability | G4 efficiency | Training needed | Depends on weight-component discovery |
|---|---|---|---|---|---|---|
| 4.5 Small backbone + adapters + cascade | yes, if backbone small | yes (adapter) | backbone level; 27B on escalation | good; switch cost on escalation | adapters | no |
| 4.4 Residency: fixed split | yes | no | full | falls with offload | none | no |
| 4.4 Residency: module caching in a dense model | would be yes | would be yes | unknown | good if sets are stable | none | **yes** |
| 4.2 Contextual FFN sparsity | only as hot/cold | per token | likely good at 40–50% | unproven on ROCm | none for training-free form | no (per token); **yes** for static hot sets |
| 4.3 Distilled specialists | yes | yes (model) | lost outside domain | best | full student | no |
| 4.1 Activation-based modules | no by itself | per input | partial | small | router | **yes** for static groups |

All cells are [Inference] from the evidence in §4.

## 6. Ranked recommendations

1. **Measure the plain residency baseline first (R1, 2–3 GPU-h, no training).** It is the cheapest experiment, it fixes the PCIe and CPU-offload numbers that every other estimate here assumes, and it sets the bar: any modular scheme must beat "same model, fewer layers on the GPU" at equal VRAM. It overlaps roadmap E0/E2a and can be run as part of them.
2. **Run X1, per-token FFN sparsity (1.5–2 GPU-h, no training).** It is the only untested route to selective execution inside the large model that does not presuppose static components, and a negative result closes §4.1 and §4.2 together.
3. **Treat the hybrid (small backbone, domain adapters, escalation to 27B) as the working fallback architecture.** Start with the no-training gap measurement D1a (2–3 GPU-h); request training approval for H1 (3–6 GPU-h) only if D1a shows a gap worth closing.
4. **Hold distillation into full specialists (D1b) in reserve.** It meets G1, G2 and G4 by giving up G3, costs the most, and must beat stock small models that already exist.
5. **Do not pursue activation-based modularisation as a separate line.** Its training-free content is covered by X1; its static-grouping content belongs to Worker B; transcoder replacement increases memory.
6. **Do not build per-token weight streaming.** The arithmetic in §4.4 rules it out for generation on this machine at any assumed transfer rate.

Total for the no-training set (R1, X1, D1a): about 6–8 GPU-h.

## 7. Uncertainties

- **`Qwen3.8-27B` shapes** come from mirrors, not the official card. The FFN share (62%) and all per-layer sizes follow from them and from an assumed three-matrix FFN.
- **Transfer and CPU-offload rates are unmeasured.** The conclusion that streaming loses to a fixed split is robust to the assumed range, but the exchange rate between VRAM and tokens per second is unknown until R1.
- **Scope of "no custom kernels".** It is unclear whether it also forbids patches to the GGUF runtime (a hot/cold engine, adapter application on Gated DeltaNet layers). This decides whether §4.2 can ever be practical on this stack.
- **Activation function and FFN form of the Qwen3.5/3.8 family were not verified.** X1 assumes a gated FFN with a usable per-token magnitude signal.
- **No published sparsity or modularity result covers Gated DeltaNet layers.** All FFN-side evidence transfers by analogy only, and the mixers (a third or more of the weights) are untouched by §4.1 and §4.2.
- **Literature depth.** Sources were confirmed at abstract level; items marked "from memory" were not confirmed at all. The two 2026 items (arXiv 2607.27591, alphaXiv 2609.13770) were seen only in search summaries.
- **Thresholds** in X1, D1, R1 and H1 (0.10 nats, 80% union, 25% of gap, 3 tokens/s) are my proposals, chosen without data. They are not post hoc, but they are also not powered; `09` shows what happens when a threshold sits at the resolution limit.
- **GPU-hour figures** for anything involving the 27B model or back-propagation are assumption-based.
- **Whether a small-backbone hybrid is acceptable as "MELM"** is the owner's call: it meets the module-size and selective-loading goals but abandons extraction from the 27B model.

## 8. What this report does not show

- It does not show that any pathway works on the owner's hardware. Nothing was run.
- It does not show that weight-subset extraction is infeasible; that remains with the Step 0 record and Workers A and B.
- It does not evaluate natively modular pretrained models (MoE checkpoints) in depth; they are noted as an existing alternative only.
- It does not design any component-discovery method. Three places depend on one and stop there: static neuron groups (§4.1), static hot sets (§4.2), and module caching in a dense model (§4.4).

## 9. Handoff notes for the Experiment Lead

- **Overlap with the roadmap.** R1a is E2a; D1a is E1 restricted to the Qwen family; H1 is a reduced E5. Only X1 and R1b (the 27B offload curve) are new. They could be added to the roadmap as E0 extensions.
- **Sequence hygiene.** X1 and H1 use `eval[:128]` and `score_*`, which are already used. They are exploratory and must not become gate evidence. If the Lead wants X1 as a gate, it needs fresh non-reserved sequences or a release from the reserved pool.
- **Boundary with Worker B.** If B finds a discovery method that yields stable, separable sets, §4.4's module caching becomes the delivery mechanism and its budget arithmetic applies directly: a 2 GB module loads in 0.2–1 s. If B finds none, the dense 27B model has no residency benefit below whole-layer granularity.
- **Owner decisions needed before any of this is run.** (1) Does "no custom kernels" forbid runtime patches? (2) Is adapter or student training permitted in principle? (3) Is a small-backbone hybrid within MELM's intent?
- **Verification debt.** Open the official `Qwen3.8-27B` card and confirm shapes, FFN form and activation; read full texts of Deja Vu, PowerInfer, TEAL and Prox for the model families and quality metrics actually measured; confirm the title and content of alphaXiv 2609.13770.
- **Contamination.** Nothing from this report was placed in the shared notes folder, because Worker A's session can read it.

## 10. Sources

Primary, confirmed at abstract level this session:
- Liu et al., "Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time", ICML 2023 — https://arxiv.org/abs/2310.17157
- Song et al., "PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU" — https://arxiv.org/abs/2312.12456
- Mirzadeh et al., "ReLU Strikes Back: Exploiting Activation Sparsity in Large Language Models" — https://arxiv.org/abs/2310.04564
- Song et al., "ProSparse" — https://arxiv.org/abs/2402.13516
- Liu et al., "Training-Free Activation Sparsity in Large Language Models" (TEAL), ICLR 2025 — https://arxiv.org/abs/2408.14690
- "Prox: Training-Free FFN Activation Sparsity via Approximate Intermediate-Channel Salience in LLMs" — https://arxiv.org/abs/2607.27591
- Zhang et al., "MoEfication: Transformer Feed-forward Layers are Mixtures of Experts", Findings of ACL 2022 — https://arxiv.org/abs/2110.01786
- Dunefsky, Chlenski, Nanda, "Transcoders Find Interpretable LLM Feature Circuits", NeurIPS 2024 — https://arxiv.org/abs/2406.11944
- Elhoushi et al., "LayerSkip", ACL 2024 — https://arxiv.org/abs/2404.16710
- Sheng et al., "FlexGen", ICML 2023 — https://arxiv.org/abs/2303.06865
- Eliseev and Mazur, "Fast Inference of Mixture-of-Experts Language Models with Offloading" — https://arxiv.org/abs/2312.17238
- Ong et al., "RouteLLM: Learning to Route LLMs with Preference Data", ICLR 2025 — https://arxiv.org/abs/2406.18665
- Huang et al., "LoraHub" — https://arxiv.org/abs/2307.13269
- Ostapenko et al., "Towards Modular LLMs by Building and Reusing a Library of LoRAs" — https://arxiv.org/abs/2405.11157
- Bansal et al., "LLM Augmented LLMs: Expanding Capabilities through Composition" (CALM) — https://arxiv.org/abs/2401.02412
- Yang, Kautz, Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", ICLR 2025 — https://arxiv.org/abs/2412.06464
- "Following the Teacher's Footsteps: Scheduled Checkpoint Distillation for Domain-Specific LLMs" — https://arxiv.org/abs/2601.10114

Secondary or unconfirmed:
- `Qwen3.8-27B` shapes: https://catalog.ngc.nvidia.com/orgs/nim/qwen/models/qwen3.8-27b/ , https://www.together.ai/models/qwen3-8-27b , https://haimaker.ai/models/qwen/qwen3.8-27b
- https://www.alphaxiv.org/abs/2609.13770 (September 2026 preprint on specialist drift; title not confirmed)
- From memory, not checked: LoRA (arXiv 2106.09685), S-LoRA, CATS (arXiv 2404.08763), AirLLM, DistilBERT, the Mixtral routing observation, PCIe and DDR5 bandwidth figures. Author lists above for ProSparse, TEAL, LoraHub, the LoRA-library paper and CALM are also from memory.
