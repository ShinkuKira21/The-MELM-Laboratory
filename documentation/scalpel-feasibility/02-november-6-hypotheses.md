# 02 — November 6 Hypotheses: Post-Astra Feasibility Reassessment

The five hypotheses below were formulated on 6 November 2026 as **exploratory research questions, not established results.**

**Summary.** There is a defensible reason to reopen a *narrow* question — whether a domain-sufficient, extractable structure exists — but not the original extraction hypothesis. Astra changed the *method* available (cheap, automated causal investigation), not the fundamental obstacles. Astra demonstrated only **influence**.

## Four levels of evidence (central distinction)
1. **Influence** — parameters whose change alters a capability. *(Astra demonstrated this.)*
2. **Necessity** — parameters whose removal destroys a capability.
3. **Sufficiency** — parameters that alone preserve a capability.
4. **Independent operation** — structures that run after physical extraction.

## Hypothesis assessment

### A — Task-specific neural circuits
*Question: can causal attribution identify domain-associated structures better than Fisher?*
- **Plausibility:** moderate.
- **Supporting:** published interpretability work finds task-localised circuits (e.g. copying/induction heads, which the Astra post itself rediscovered) **[Reported]**; influence is non-uniform **[Verified, Astra]**.
- **Contradictory:** the one localised direction affected maths and instruction-following **[Verified]**; Arch-2/3 Fisher masks did not yield coherent experts **[Repo]**.
- **Unknown:** whether whole domains, not narrow tasks or failure modes, have compact circuits.
- **Confidence:** Medium that domain-skewed structures exist; Low that domains map to compact sets.

### B — Post-training scalpel extraction
*Question: can causal-guided extraction succeed where Fisher masking failed?*
- **Plausibility:** low as stated.
- **Supporting:** causal ablation tests necessity, which Fisher importance does not **[Inference]**.
- **Contradictory:** necessity ≠ sufficiency. All layers read/write one residual stream; an extracted subgraph still needs upstream residual state, attention over prior tokens and full-width normalisation statistics **[Inference]**. Arch-2/3 degraded for these reasons; Astra does not address them.
- **Unknown:** how much of a "domain circuit" is shared machinery.
- **Confidence:** Low.

### C — Shared language foundation
*Question: does separating specialised computation from language formulation make small modules viable?*
- **Plausibility:** high as a design; relocates rather than removes memory cost.
- **Supporting:** Arch-6 and the independent augmentation design already use it **[Repo]**. Embedding + unembedding at ~150k vocabulary × ~5k width ≈ 0.75B parameters ≈ 1.5 GB bf16 **[Inference; dimensions unverified]** — nearly the full 2 GB budget, so a shared foundation is close to required.
- **Contradictory:** a capable foundation approaches a full resident LLM; savings then depend on a *small* foundation, which is a student design, not extraction **[Inference]**.
- **Confidence:** High that a shared foundation is necessary; Low that it preserves the intended savings.

### D — Dynamic category activation
*Question: can identified structures be packaged for genuine independent loading?*
- **Plausibility:** engineering high; scientific conditional on independent components existing.
- **Supporting:** routing and JIT loading work in Arch-5/6 and Orchestra **[Repo]**.
- **Contradictory:** extracted subgraphs depend on the full residual stream, so they cannot load alone; multi-domain queries widen dependencies **[Inference]**.
- **Confidence:** High for routing; Low for independent loading of components extracted from 27B.

### E — 128 MB–2 GB modules from Qwen3.8-27B
*Question: are these sizes plausible for extracted domain capability?*
- **Arithmetic [Inference]:** 27B bf16 ≈ 54 GB; 2 GB ≈ 3.7%, 128 MB ≈ 0.24%. 2 GB ≈ 1B params bf16 or ~4B at 4-bit.
- **Supporting:** 0.5–4B models show real single-domain competence, so the sizes are plausible for *trained* models **[Reported, general literature]**.
- **Contradictory:** embeddings consume most of 2 GB; no precedent for retaining fluent reasoning from ~3.7% of a network; structured pruning typically degrades heavily beyond ~50% removal without substantial retraining **[Reported, general literature; not cited to a specific source here]**.
- **Confidence:** Low for extracted modules; Medium for students/adapters.

## What Astra changes

| Earlier objection | Effect of Astra-style causal investigation |
|---|---|
| Distributed representations | New way to investigate (measure *how* distributed); did not show localisation; its one result was cross-domain |
| Parameter interdependence | No bearing — the network was kept intact |
| Shared language/reasoning machinery | New way to investigate; sole result leans against domain localisation |
| Loss of function after extraction | No bearing — nothing was removed |
| Full-shaped checkpoints save no VRAM | No bearing — size unchanged |

**[Inference]** The change is methodological: an AI assistant can run hypothesis-driven ablation and patching cheaply. These techniques pre-date Astra; automating them is the new element, demonstrated once on one model and one failure mode, with failures at low budgets, on Gemma and on sycophancy.

### Does familiarity with Qwen matter?
No published evidence shows Astra transfers across models; "familiarity" is not measured. Claiming it would require success across several Qwen sizes, on domain properties rather than failure modes, with variance reported.

### Can capability be preserved without the whole model?
**[Inference]** Extraction followed by substantial recovery training or distillation risks producing a new student model; it counts as extraction only if it beats a same-size student given equal recovery compute (see [03](03-experimental-proposal.md)). A shared language foundation relocates the memory cost rather than eliminating it.

## Strongest opportunity
Use causal methods to test whether any **domain-sufficient** structure exists inside Qwen — i.e. ask "is there anything to extract?" before "can we extract it?". This question precedes every extraction architecture and has been answered by neither Arch-2/3 nor Astra. It is a measurement, not a new architecture.

## Critical failure conditions
See [03-experimental-proposal.md](03-experimental-proposal.md#failure-conditions).

## Recommendation
Investigate the narrower causal-guided decomposition hypothesis; continue modular augmentation as the working path; do not reopen full weight-scalpeling or 27B extraction yet.

**Decisive obstacle (unchanged):** computation flows through a shared residual stream, so removal breaks what remains. Whether extraction is possible remains unknown — prior negative findings do not establish impossibility.
