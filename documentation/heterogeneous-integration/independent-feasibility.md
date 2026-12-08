# Heterogeneous MELM — Independent Feasibility Review (Lane B)

**Status:** literature review and critique, 16 Nov 2026. Read-only: no code, weights, experiments or existing documents were touched.
**Companions:** [architecture-proposal.md](architecture-proposal.md) (Lane A, candidates A1–A7, S, mechanisms M1–M4), [experimental-roadmap.md](experimental-roadmap.md) (experiments E0–E8).
**Purpose:** decide which hypotheses are defensible and testable. Not to make the case for MELM.

## 1. Method and limits of verification

- Every arXiv reference in §8 was checked on 16 Nov 2026 against the arXiv API for identifier, title, first author and year (90 entries, all matched).
- Statements about what a paper found come from its abstract and from the reviewer's prior knowledge of the paper. **Full texts were not re-read for this review.** Where a specific number or scope claim rests on memory it is marked *(from memory)*.
- Model facts were checked against Hugging Face model cards and `config.json` files, and Google's Gemma documentation, on the same date. Secondary articles about Qwen3.8 and DeepSeek V4 disagree with each other on dates and sizes; only card-level facts are used.
- Evidence labels as in Lane A: [Verified], [Repo], [Reported], [Inference], [Assumption], [Speculation].

## 2. Literature review

### 2.1 Mixture-of-Experts (MoE)

- **Established.** Sparsely gated MoE layers trained jointly with a router scale parameter count at roughly constant compute per token (Shazeer 2017; Switch Transformers, Fedus 2021). Current open models use it: Gemma 4 26B A4B, DeepSeek V4, Qwen3.8-Flash-Next [Verified, cards].
- **Established limitation.** All experts must be loaded even though few are active per token. Google's documentation says this explicitly for 26B A4B [Verified]. MoE reduces compute, not memory residency.
- **Reported.** Experts in trained MoE LLMs tend not to align with human topic categories; routing follows token-level and syntactic patterns more than domains (Mixtral analysis, Jiang et al. 2024; arXiv ID not checked, *from memory*).
- **Preliminary.** Post-hoc conversion of a dense feed-forward layer into experts (MoEfication, Zhang 2021) reports retaining most performance with a minority of FFN neurons active, on ReLU-based BERT/T5-era models *(from memory)*. Branch-Train-MiX (Sukhbaatar 2024) merges separately fine-tuned experts into an MoE, **starting from one shared seed model** and followed by router fine-tuning.
- **Relevance.** MoE is the mainstream form of "functional specialisation with selective activation". It is learned jointly, it is token-level, and it does not give independently loadable domain modules. MELM's claim has to be distinguished from it, not conflated with it.

### 2.2 Mixture-of-Agents and heterogeneous collaboration

- **Preliminary positive.** Layered aggregation of several LLMs' answers improved benchmark scores over single models (MoA, Wang 2024). Multi-agent debate improved factuality and reasoning in some settings (Du 2023). LLM-Blender ranks and fuses candidate outputs (Jiang 2023).
- **Known negative.** "Rethinking Mixture-of-Agents" (Li 2025) reports that aggregating repeated samples of the single best model (Self-MoA) beats mixing different models in many settings (6.6% on AlpacaEval 2.0; 3.8% average across MMLU, CRUX, MATH), and that even on a task constructed so each model excels at a different part, mixed variants won by only 0.17–0.35% [Verified, abstract]. The stated reason: mixing lowers average proposer quality, and aggregation is sensitive to quality.
- **Cost.** Every request costs several full generations.
- **Relevance.** Directly undercuts the assumption that combining different models helps. Any heterogeneous design must beat a same-budget Self-MoA control (roadmap E4).

### 2.3 Sparse activation and conditional computation

- **Established with training.** Early exit (DeeBERT, Xin 2020; LayerSkip, Elhoushi 2024) and elastic or nested models (MatFormer, Devvrit 2023; Flextron, Cai 2024) need training for that purpose. The repo's evidence register already records that MatFormer and Flextron do not show cheap extraction from existing models.
- **Preliminary, architecture-dependent.** Contextual sparsity: for a given input, a small predicted subset of heads and MLP neurons suffices (Deja Vu, Liu 2023). PowerInfer (Song 2023) and "LLM in a flash" (Alizadeh 2023) keep frequently active "hot" neurons on the GPU or in RAM and the rest on CPU or flash. These are the closest published systems to MELM's selective-VRAM-residency idea. They select by **activation frequency per input**, with a learned predictor, and they rely on ReLU-style activation sparsity *(from memory)*. Qwen and Gemma use smooth gated activations, where exact zeros are rare [Inference].
- **Established for compression, not modularity.** One-shot unstructured pruning to about 50% works (SparseGPT, Frantar 2023; Wanda, Sun 2023). Structured pruning that actually shrinks tensors degrades sooner and needs recovery tuning (LLM-Pruner, Ma 2023) *(from memory for the thresholds)*.
- **Relevance.** Selective residency inside one model is an existing research line. MELM's distinguishing claim would be **domain-level** rather than input-level selection. Step 0 is the right first test of that claim, and it has not passed.

### 2.4 Model merging and weight-space alignment

- **Established, same lineage only.** Averaging fine-tunes of one pretrained model (Model soups, Wortsman 2022), task arithmetic (Ilharco 2022), TIES (Yadav 2023), DARE (Yu 2023, whose title says "homologous models"), evolutionary merge recipes (Akiba 2024). All require a common initialisation. Linear mode connectivity holds for networks sharing an early training trajectory (Frankle 2019).
- **Preliminary, small scale.** Permutation alignment of independently trained networks of identical architecture (Entezari 2021; Git Re-Basin, Ainsworth 2022; ZipIt, Stoica 2023). Demonstrated mostly on MLPs, ResNets and small vision models. Optimal-transport fusion of transformers (Imfeld 2023) needs fine-tuning afterwards *(from memory)*.
- **Not weight merging despite the name.** "Knowledge Fusion of LLMs" (Wan 2024) and FuseChat fuse models of different architecture by **distillation** on aligned token distributions.
- **Known negative / absence.** No verified result merges weights of LLMs from different families with different block types. Permutation symmetry cannot map a softmax-attention block onto a Gated DeltaNet block; they compute different functions [Inference].
- **Relevance.** Closes cross-family parameter-level integration (A6). Within-lineage merging remains available and is unrelated to heterogeneity.

### 2.5 Cross-model representation translation

- **Established, vision and same architecture.** Model stitching: two trained networks can be joined by a simple trained layer with modest loss (Lenc & Vedaldi 2014; Bansal 2021).
- **Preliminary.** Relative representations allow zero-shot stitching through anchor sets (Moschella 2022). The Platonic Representation Hypothesis (Huh 2024) argues that representations converge across models; it is a hypothesis supported by similarity metrics such as CKA (Kornblith 2019), not a guarantee of interchangeable activations. vec2vec (Jha 2025) translates between text **embedding** models without paired data; that is sentence-encoder space, not decoder residual streams.
- **Preliminary, directly relevant.**
  - CALM (Bansal 2024): frozen anchor and augmenting models composed through a few trained cross-attention layers. Demonstrated with models of one family at different sizes *(from memory)*.
  - Ramesh & Li 2025: merge one model's intermediate activations into another's forward pass; up to 27% over natural-language communication at under a quarter of the compute, no new parameters [Verified, abstract]. Scope of model pairs not re-checked.
  - Cache-to-Cache (Fu 2025, ICLR 2026): a trained projector fuses the source model's KV cache into the target's; 6.4–14.2% above single models, 3.1–5.4% above text communication, about 2.5 times faster [Verified, abstract].
  - BLIP-2 (Li 2023): frozen, independently trained encoders and LLMs bridged by a small trained module, across modalities.
- **Limits.** All require a trained translator and both models loaded. None targets a hybrid linear-attention receiver such as Qwen3.5 [Inference from titles and abstracts; not exhaustively searched]. Gains are measured against text hand-off between the same pair, not against one stronger model at the same memory.
- **Relevance.** A5 is defensible as an experiment. It is not novel in kind.

### 2.6 Knowledge distillation

- **Established.** Response-based distillation (Hinton 2015; DistilBERT, Sanh 2019); sequence-level distillation from generated data and rationales (Distilling step-by-step, Hsieh 2023); on-policy objectives for LLMs (MiniLLM, Gu 2023). DeepSeek's R1 distills are a production example: Qwen2.5 and Llama students fine-tuned on 800k R1-curated samples [Verified, card].
- **Preliminary.** Cross-tokenizer logit distillation needs dedicated losses (Universal Logit Distillation, Boizard 2024; Dual-Space KD, Zhang 2024). Zero-shot tokenizer transfer exists (Minixhofer 2024).
- **Caveat.** Published small open models are already vendor-distilled and tuned. A locally trained student beating the stock model of equal size on general capability is unlikely; narrow-domain gains are plausible [Inference].
- **Relevance.** Distillation is the only level at which architecture and tokenizer differences stop mattering. It supports A4 and A7.

### 2.7 Dynamic routing and cascading

- **Established.** Cascades with learned stopping (FrugalGPT, Chen 2023), quality-aware routing (Hybrid LLM, Ding 2024; RouteLLM, Ong 2024), self-verification cascades (AutoMix, Aggarwal 2023; Yue 2023), reward-guided routing (Zooter, Lu 2023).
- **What they optimise.** Mostly **cost at near-equal quality** between a weak cheap model and a strong expensive one, typically API-priced. Quality above the strongest member is not the usual claim.
- **Reported caution.** RouterBench (Hu 2024) found a large gap between learned routers and the oracle, and that simple baselines are hard to beat *(from memory)*.
- **Relevance.** A1 and A2 are established designs. On a single local GPU the "cost" being saved is latency and energy, and the cheaper model must be meaningfully faster for routing to pay. Routing among models of similar size saves nothing unless they are complementary in quality.

### 2.8 CPU/GPU memory offloading and model swapping

- **Engineering, established.** Layer-wise CPU/GPU splitting and memory-mapped weights in common runtimes; model-swap front ends; fast checkpoint loading (ServerlessLLM, Fu 2024); throughput-oriented offloading for latency-insensitive use (FlexGen, Sheng 2023); many adapters on one backbone (S-LoRA, Sheng 2023); expert-level CPU/GPU placement for MoE (Fiddler, Kamahori 2024; EdgeMoE, Yi 2023).
- **Established cost.** Layers executed on CPU are slower by a large factor; partial offload trades VRAM for throughput. Reduced VRAM use is not reduced computation and not reduced total memory.
- **Also heterogeneous, also established.** Speculative decoding (Leviathan 2022; EAGLE-3, Li 2025): a small drafter proposes tokens and the large model verifies. It preserves the large model's output distribution, needs both models resident and a shared tokenizer, and speeds up decoding without changing quality.
- **Relevance.** MELM's tiered-memory hypothesis is ordinary engineering for whole models. Its research content would lie in module granularity (128 MB–2 GB) and in scheduling policy, both of which depend on modules existing.

### 2.9 Functional localisation in transformers

- **Established for narrow behaviours.** Specific circuits for specific tasks in small models (IOI, Wang 2022; automated discovery, Conmy 2023); causal tracing of factual recall (ROME, Meng 2022); language-specific neurons (Tang 2024); tiny parameter subsets carrying a fine-tuned skill relative to the pretrained base (Panigrahi 2023).
- **Established complications.**
  - Superposition: features are not aligned with neurons (Elhage 2022).
  - Localisation does not predict where editing works (Hase 2023).
  - Self-repair: downstream components compensate for ablations, so single-component ablation misstates importance (Hydra effect, McGrath 2023; Rushing & Nanda 2024).
  - First-order attribution has known failure modes, including saturation and cancellation (AtP*, Kramár 2024).
  - Most heads can be removed individually with little loss (Michel 2019), which signals redundancy, not unimportance.
- **Method note.** The Step 0 scorer is the first-order Taylor importance of Molchanov 2019, designed for pruning. Sparse feature circuits (Marks 2024) and learned weight masks (Csordás 2020; Lepori 2023) are alternatives that work on features or on sets instead of single units.
- **Relevance.** The literature predicts what Step 0 v2 found: per-unit linear estimates break for large-effect units, and group effects are not sums of single-unit effects. No verified work shows a broad **domain** (programming, biomedicine) occupying a compact, separable unit set in a general LLM.

### 2.10 Parameter-efficient adaptation

- **Established.** Adapters (Houlsby 2019), LoRA (Hu 2021), QLoRA (Dettmers 2023); composition and routing of adapters (AdapterFusion, Pfeiffer 2020; LoraHub, Huang 2023; Mixture of LoRA Experts, Wu 2024); serving at scale (S-LoRA).
- **Established constraint.** An adapter is tied to its base model. Moving one to another base requires re-training or distillation through synthetic data (Trans-LoRA, Wang 2024).
- **Relevance.** Adapters are the existing, working form of "small independently loadable capability module on a shared backbone". Arch-5 in this repo already supports them. A4 is this, plus teacher selection.

### 2.11 Modular neural networks

- **Survey.** Modular Deep Learning (Pfeiffer 2023) organises the field into module type, routing function and aggregation function. MELM designs map onto that taxonomy without remainder.
- **Known negatives.** Modular architectures trained end to end often fail to specialise their modules as intended (Mittal 2022). Weight-mask analyses found limited functional modularity and reuse in standard networks (Csordás 2020). Lepori 2023 found some structural compositionality in controlled tasks.
- **Embarrassingly parallel experts.** Branch-Train-Merge (Li 2022) trains domain experts from one seed and averages or ensembles them; same-lineage again.

## 3. Critique of Lane A

| Candidate | Lane B assessment |
|---|---|
| A1 routed pool | Feasible, not novel. Lane A's own arithmetic is the strongest objection: a three-model 4-bit pool fits in VRAM without swapping, and a pool too large to fit competes with one 26–27B model. Lane A does not show why a pool of general-purpose 4–9B models should beat that model. The only documented specialisation in the pool is R1-style reasoning tuning on an older base. **Defensible only as a measured comparison.** |
| A2 cascade | Feasible and well supported for cost saving. Locally the strong model is slow (partial CPU offload), so escalation is expensive in latency. May still be the best practical configuration; it is conventional. |
| A3 ensemble | Lane A is right to demote it. Self-MoA is the required control. |
| A4 adapters | The most defensible candidate, with three reservations. (1) It is PEFT plus distillation; the "heterogeneous" element reduces to choosing a data source. (2) A single multi-domain adapter, or simply a larger stock model, may match it; Lane A lists this risk but its recommendation does not weigh it. (3) The claim that adapter switches avoid context re-encoding is unsafe; it should be assumed false until measured. Local training feasibility is limited to small backbones. |
| A5 latent bridge | Defensible as a bounded experiment. Lane A understates two points: the comparison that matters is against one stronger model at the same memory, which the published work does not report; and on this hardware the experiment is confined to sub-2B pairs, where results may not transfer. |
| A6 parameter reuse | Agree with rejection. Lane B would state it more strongly: there is no verified precedent, and block-type mismatch makes it ill-posed rather than merely hard. |
| A7 student | Agree it is the control. Lane A should not expect a locally distilled student to beat stock models of the same size in general capability. |
| S selective activation | Agree it stays with Step 0. Lane B adds that PowerInfer and Deja Vu are stronger prior art than Lane A's wording suggests; any future S claim must be positioned against input-level contextual sparsity. |

Additional points Lane A omits:

- **Speculative decoding** is an established heterogeneous integration that genuinely reduces latency at fixed quality. It should be a named baseline for any latency claim.
- **The fair comparator.** The MELM paper's H1 compares against a monolith "of equivalent cumulative parameter count". That comparator is favourable to MELM. The scientifically relevant comparator is the best single model that fits the same VRAM budget, and separately the same total memory budget. The roadmap uses both.
- **Quantisation as the incumbent.** 4-bit quantisation already cuts memory residency roughly fourfold against bf16 at small quality cost. Any MELM efficiency claim has to beat "quantise a bigger model", which is free.
- **Multimodality.** Gemma 4 E4B and the Qwen3.5/3.8 models are multimodal; the comparison here is text-only by scope. Vision and audio encoders add residency (about 150M and 300M parameters for E4B [Verified]) that text-only estimates ignore unless stripped.

## 4. Step 0 and heterogeneous integration

Step 0 facts are taken from `05`, `07` and `08` without reinterpretation: v1 inconclusive, v2 scorer rejected, v3 pending.

- **Requires reliable weight-level localisation:** A6 selective reuse, S, mechanism M4. Nothing else.
- **Unaffected by a Taylor failure:** A1, A2, A3, A4, A5, A7, M1, M2, M3.
- **Alternative attribution methods** that could, under a new approved protocol, test the same hypothesis:

| Method | What it avoids | Cost and caveat |
|---|---|---|
| Direct group ablation as the scorer | linear approximation, additivity | forward passes per candidate set; `06` estimates about 2.5 s per group per 8 sequences [Repo]; search space is large |
| Attribution patching with AtP*-style corrections | some saturation and cancellation errors | still first order at heart; needs validation against ablation |
| Learned binary masks over units, weights frozen | per-unit scoring altogether; optimises the set | trains mask parameters (not model weights); risk of masks "training" a new function through selection |
| Activation-statistics scores (Wanda-like, or the repo's gradient-free score) | gradients | v1 found the same ordering with a gradient-free score [Repo]; inherits the vocabulary question |
| Sparse-autoencoder feature circuits | neuron basis | needs SAEs for Qwen3.5; features are not loadable units, so the path to residency savings is indirect |

- **What the v2 non-additivity finding implies generally.** Ablating 64 units together cost 1.8–5.2 times the summed single-unit estimates [Repo]. That pattern fits redundancy and self-repair as described in §2.9 [Inference]. Any method that ranks units individually and then selects a set inherits the problem; set-level search or learned masks do not.
- **No transfer to cross-model questions.** Even a clean Step 0 pass concerns unit sets within Qwen3.5-0.8B. It says nothing about whether those units mean anything in another model.
- **Efficiency objective.** Heterogeneous integration at output, routing or representation level adds models. It can hold peak VRAM constant; it increases stored parameters, RAM use and, for A3 and A5, compute per request. It does not advance "reduce unnecessary computation and memory residency" unless the pool beats a single model that needs more VRAM than the pool's largest member.

## 5. Novelty and falsifiability of the MELM-specific mechanisms

Architectural feasibility and scientific novelty are separate columns throughout: A1–A3 are feasible and not novel; A6 is neither.

### M1 — Complementarity-gated pooling
1. **Proposes:** admit a model to the pool only if it raises oracle-router accuracy above a preset margin at fixed VRAM.
2. **Differs from prior work:** it does not; oracle headroom is a standard router-benchmark quantity. Its value is as a stop rule.
3. **Might work because:** models trained by different organisations on different data make partly different errors.
4. **Might fail because:** errors of similar-size general models are strongly correlated; headroom is mostly noise that no real router can capture.
5. **Falsified if:** pooled oracle headroom over the best single model at the same VRAM budget is below the E1 threshold, or the best larger single model matches the oracle.
6. **Justifies investment if:** headroom is large, concentrated in identifiable task types, and stable across seeds.

### M2 — Teacher-per-capability adapters
1. **Proposes:** train each domain adapter on data from the teacher that is measurably best in that domain, across model families; serve adapters on one backbone.
2. **Differs from prior work:** multi-teacher distillation and LoRA routing exist; selecting teachers per capability across families and packaging the result as swappable modules is a combination, with at most incremental novelty.
3. **Might work because:** distillation is indifferent to teacher architecture; narrow-domain adapters reliably improve small backbones.
4. **Might fail because:** teacher identity matters little once data quality is controlled; one adapter trained on everything matches the routed set; gains vanish against a stock model one size up.
5. **Falsified if:** per-domain best-teacher adapters do not beat single-best-teacher adapters, or routed adapters do not beat one merged adapter of equal total parameters, or the adapted backbone does not beat the next-larger stock model at equal VRAM (E5).
6. **Justifies investment if:** all three comparisons are won with intervals excluding zero and off-domain regression stays within tolerance.

### M3 — Encode-evict-decode latent bridge
1. **Proposes:** a specialist encodes the input, a trained translator injects its state into a resident generalist, the specialist is evicted before decoding.
2. **Differs from prior work:** C2C and activation communication keep both models active; eviction and a hybrid linear-attention receiver are the new elements. Narrow.
3. **Might work because:** latent hand-off carries more than a text summary and skips the specialist's decoding.
4. **Might fail because:** translators trained on small pairs do not generalise; text hand-off with the same token budget does as well; load and evict costs exceed the saved decoding.
5. **Falsified if:** the bridge does not beat text hand-off between the same pair at equal receiver compute, or does not beat the better member alone (E6).
6. **Justifies investment if:** it beats both on at least two task families and the advantage survives a held-out task family.

### M4 — Domain-conditional partial residency
1. **Proposes:** keep only domain-relevant units of a model in VRAM, chosen per request by domain.
2. **Differs from prior work:** PowerInfer and Deja Vu select by input-level activation sparsity; M4 selects by domain and aims at static, loadable sets.
3. **Might work because:** v1 measured domain-skewed unit sets with functional effect at 50% retention [Repo, not claimable under the protocol].
4. **Might fail because:** every masked configuration in v1 was severely degraded (loss 4–10 nats against baselines of 1.2–3.2) [Repo]; modern activations are not sparse; the residual stream is shared.
5. **Falsified if:** Step 0 closes the Taylor family and no replacement protocol passes, or sufficiency needs more than the fraction set in `03-experimental-proposal.md`.
6. **Justifies investment if:** the Step 0 track passes its own gates and a later sufficiency test shows near-baseline loss at a retention that saves meaningful VRAM.

## 6. Evidence classification

| Class | Items |
|---|---|
| Established empirical findings | Jointly trained MoE; same-lineage merging; LoRA and adapter serving; distillation including across architectures via text; routing and cascades for cost; partial offload costs throughput; speculative decoding; narrow-behaviour circuits; superposition and self-repair |
| Promising but preliminary | Latent communication between different LLMs (C2C, activation merging, CALM); cross-tokenizer logit distillation; contextual sparsity and hot/cold neuron placement; permutation alignment at small scale; MoA gains |
| Engineering possibilities | Tiered RAM/VRAM residency of whole models; co-resident quantised pools; adapter hot-swap; cascade to a partially offloaded 27B model |
| Speculative hypotheses | Domain-level separable unit sets in general LLMs; small general models being usefully complementary; teacher identity mattering per domain; encode-evict-decode bridges into hybrid models |
| Known negative results | Mixing different models often worse than Self-MoA; cross-family weight merging has no supporting result; localisation not predicting edit success; modular architectures failing to specialise; Arch-2/3 Fisher masks losing coherence [Repo]; Step 0 v2 scorer rejection [Repo] |

## 7. Feasibility conclusions

1. **Output and routing level (A1–A3):** feasible now, established, and not an efficiency gain by construction. Worth running as baselines and to measure complementarity. Prior expectation, stated as [Inference] and to be tested: one larger quantised model will match or beat a routed pool of small general models on quality, and the pool's possible advantage is latency.
2. **Representation level (A5):** scientifically defensible, experimentally testable at small scale, limited novelty, uncertain transfer to useful sizes.
3. **Parameter level across families (A6):** not defensible. No experiment is proposed.
4. **Distillation level (A4, A7):** defensible and the only route consistent with MELM's efficiency objective. It reaches that objective by established means (adapters, students), so the novelty is low.
5. **Selective activation (S, M4):** remains the only part of MELM with a distinctive scientific claim, and it remains unproven. Its status is whatever the Step 0 track says.
6. **Overall.** Heterogeneous integration is a credible engineering path to a working multi-model system and a weak path to MELM's original ambition. If E1 shows little complementarity, the accurate conclusion is that conventional single-model deployment with quantisation, optionally with a cascade and with domain adapters, meets the stated objectives more efficiently.

## 8. References

arXiv identifiers verified 16 Nov 2026 (title, first author, year).

**MoE.** Shazeer et al. 2017, 1701.06538 · Fedus et al. 2021, 2101.03961 · Zhang et al. 2021 (MoEfication), 2110.01786 · Sukhbaatar et al. 2024 (Branch-Train-MiX), 2403.07816 · Lu et al. 2024 (expert pruning), 2402.14800 · Jiang et al. 2024 (Mixtral) — ID not checked.

**Collaboration.** Wang et al. 2024 (MoA), 2406.04692 · Li et al. 2025 (Rethinking MoA), 2502.00674 · Du et al. 2023 (debate), 2305.14325 · Jiang et al. 2023 (LLM-Blender), 2306.02561.

**Routing and cascades.** Chen et al. 2023 (FrugalGPT), 2305.05176 · Ong et al. 2024 (RouteLLM), 2406.18665 · Ding et al. 2024 (Hybrid LLM), 2404.14618 · Hu et al. 2024 (RouterBench), 2403.12031 · Aggarwal et al. 2023 (AutoMix), 2310.12963 · Lu et al. 2023 (Zooter), 2311.08692 · Yue et al. 2023, 2310.03094.

**Sparse and conditional computation.** Xin et al. 2020 (DeeBERT), 2004.12993 · Elhoushi et al. 2024 (LayerSkip), 2404.16710 · Liu et al. 2023 (Deja Vu), 2310.17157 · Devvrit et al. 2023 (MatFormer), 2310.07707 · Cai et al. 2024 (Flextron), 2406.10260 · Sun et al. 2023 (Wanda), 2306.11695 · Frantar & Alistarh 2023 (SparseGPT), 2301.00774 · Ma et al. 2023 (LLM-Pruner), 2305.11627.

**Localisation.** Meng et al. 2022 (ROME), 2202.05262 · Hase et al. 2023, 2301.04213 · Wang et al. 2022 (IOI), 2211.00593 · Elhage et al. 2022, 2209.10652 · Michel et al. 2019, 1905.10650 · Molchanov et al. 2019, 1906.10771 · Syed et al. 2023, 2310.10348 · Kramár et al. 2024 (AtP*), 2403.00745 · Conmy et al. 2023 (ACDC), 2304.14997 · Marks et al. 2024, 2403.19647 · Panigrahi et al. 2023, 2302.06600 · Tang et al. 2024, 2402.16438 · Dai et al. 2021, 2104.08696 · McGrath et al. 2023 (Hydra), 2307.15771 · Rushing & Nanda 2024, 2402.15390.

**Merging and alignment.** Wortsman et al. 2022, 2203.05482 · Ilharco et al. 2022, 2212.04089 · Yadav et al. 2023 (TIES), 2306.01708 · Yu et al. 2023 (DARE), 2311.03099 · Ainsworth et al. 2022 (Git Re-Basin), 2209.04836 · Stoica et al. 2023 (ZipIt), 2305.03053 · Frankle et al. 2019, 1912.05671 · Entezari et al. 2021, 2110.06296 · Akiba et al. 2024, 2403.13187 · Imfeld et al. 2023, 2310.05719 · Wan et al. 2024 (FuseLLM), 2401.10491 · Wan et al. 2024 (FuseChat), 2402.16107 · Li et al. 2022 (Branch-Train-Merge), 2208.03306.

**Representation translation.** Lenc & Vedaldi 2014, 1411.5908 · Bansal et al. 2021, 2106.07682 · Moschella et al. 2022, 2209.15430 · Huh et al. 2024, 2405.07987 · Kornblith et al. 2019, 1905.00414 · Jha et al. 2025 (vec2vec), 2505.12540 · Bansal et al. 2024 (CALM), 2401.02412 · Fu et al. 2025 (Cache-to-Cache), 2510.03215 · Ramesh & Li 2025, 2501.14082 · Li et al. 2023 (BLIP-2), 2301.12597.

**Distillation.** Hinton et al. 2015, 1503.02531 · Sanh et al. 2019, 1910.01108 · Boizard et al. 2024 (ULD), 2402.12030 · Zhang et al. 2024 (DSKD), 2406.17328 · Gu et al. 2023 (MiniLLM), 2306.08543 · Hsieh et al. 2023, 2305.02301 · DeepSeek-AI 2025 (R1), 2501.12948 · Minixhofer et al. 2024, 2405.07883.

**Offloading and serving.** Song et al. 2023 (PowerInfer), 2312.12456 · Alizadeh et al. 2023, 2312.11514 · Sheng et al. 2023 (FlexGen), 2303.06865 · Fu et al. 2024 (ServerlessLLM), 2401.14351 · Sheng et al. 2023 (S-LoRA), 2311.03285 · Kamahori et al. 2024 (Fiddler), 2402.07033 · Yi et al. 2023 (EdgeMoE), 2308.14352 · Leviathan et al. 2022, 2211.17192 · Li et al. 2025 (EAGLE-3), 2503.01840.

**PEFT.** Hu et al. 2021 (LoRA), 2106.09685 · Houlsby et al. 2019, 1902.00751 · Dettmers et al. 2023 (QLoRA), 2305.14314 · Pfeiffer et al. 2020 (AdapterFusion), 2005.00247 · Huang et al. 2023 (LoraHub), 2307.13269 · Wu et al. 2024 (MoLE), 2404.13628 · Wang et al. 2024 (Trans-LoRA), 2405.17258.

**Modularity.** Pfeiffer et al. 2023, 2302.11529 · Mittal et al. 2022, 2206.02713 · Lepori et al. 2023, 2301.10884 · Csordás et al. 2020, 2010.02066.

**Model sources (read 16 Nov 2026).** `huggingface.co/google/gemma-4-E4B-it` (card, `config.json`) · `ai.google.dev/gemma/docs/core` · `huggingface.co/Qwen/Qwen3.8-27B` · `huggingface.co/Qwen/Qwen3.5-4B` · `huggingface.co/Qwen` (listing) · `huggingface.co/deepseek-ai` (listing) · `huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash` · `huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` · `huggingface.co/collections/deepseek-ai/deepspec` (no cards).

## 9. Unresolved and unverified

- Full texts of the cited papers were not re-read; items marked *(from memory)* need checking before they are quoted elsewhere.
- Qwen3.5-2B and 9B dimensions; Qwen2.5 (R1 distill) dimensions and vocabulary size; embedding tying in Qwen3.8-27B.
- Licence texts were read as card labels only. One third-party Gemma 4 repackage cites the Gemma Terms of Use instead of Apache-2.0 [Reported]. Terms governing use of hosted DeepSeek or other API outputs as distillation data were not reviewed.
- Purpose of DeepSeek's DeepSpec models.
- Whether any quantised runtime executes Gated DeltaNet layers efficiently on RDNA4 under ROCm or Vulkan (roadmap E0).
- All transfer rates, prompt-encoding speeds and generation speeds in Lane A are assumptions until E0 and E2 measure them.
- Literature search for bridges into linear-attention receivers was not exhaustive; absence of prior work is not established.
