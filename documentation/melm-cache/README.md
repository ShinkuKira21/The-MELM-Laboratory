# MELM Cache

**Status, 6 December 2026.** Separate exploratory lane. Research formalisation, read-only infrastructure inspection and planning are approved. The stage gates and budgets are proposals for review. No model, trace-capture or GPU experiment has run.

MELM Cache is a candidate third methodological path towards the original JIT intelligence objective. Keep the pretrained Qwen4 checkpoint intact and use runtime dependency observations to plan which original expert weights to prefetch, retain or evict between host RAM and GPU VRAM. The native router selects every executed expert. A predictor schedules copies and every miss obtains the original weight slice before execution.

| Question | Success would establish |
| --- | --- |
| **MC-H1 · Dynamic residency** | The intact model can use a meaningfully smaller peak GPU working set while preserving native routing and acceptable latency and throughput. Generic caching can satisfy this hypothesis. |
| **MC-H2 · N-gram-guided prediction** | A learned n-gram feature adds value beyond equally resourced raw token n-grams, native routing history, subject context and early hidden-state predictors at the same usable deadline. |
| **Secondary · Structural discovery** | Recurring native working sets nominate candidate dependency groups for a future NGS submission. Causal sufficiency and physical isolation require separate tests. |

## Relationship to MELM

- **Original MELM objective.** The paper describes JIT activation of relevant modules through surgical decomposition or independently trained specialists. This lane starts from observed requests for pretrained weights and tests runtime residency before identifying permanent modules. [Original research paper](../research-paper/The%20Bottleneck%20of%20Monolithic%20LLMs.tex)
- **Hot RAM.** The tiered-memory proposal supplies the storage–RAM–VRAM model and motivates prefetch, retention and eviction. MELM Cache starts with an existing Qwen4 expert bank and uses available demand signals to schedule it. [Tiered memory and JIT proposal](../architecture/melm-tiered-memory-jit-hypothesis.md)
- **Frozen Taylor Scalpel.** The formal dense tests used Qwen3.5-0.8B and rejected the registered v3 scorer after wiki reached 0.7987 against 0.80. A residency predictor learns what the unmodified graph requests. That prediction has a different objective from measuring the causal importance of weights. [Frozen v3 results](../scalpel-feasibility/09-step0-v3-results.md) · [Four-lane synthesis](../scalpel-feasibility/program/synthesis-01-lanes-A-B-C-D.md)
- **NGS.** NGS tests causal row–expert dependencies and physically isolated subject packages. MELM Cache retains access to the full checkpoint. Stage 4 can produce candidates and a provenance record for a future NGS review. [NGS programme](../scalpel/ngs/README.md) · [NGS Step 0 revision 2](../scalpel/ngs/02-step-0-protocol.md)

## Research identity and claim levels

[Owner decision 01](../research-direction/01-owner-decision-methodological-paths.md) places MELM Cache on **Path C · Runtime residency optimisation** and keeps MC-H1, MC-H2 and the Stage 4 handoff to NGS. Results are reported at four separate levels. A result at one level never stands in for another.

| Level | Question | Where it is tested | What a pass does not show |
| --- | --- | --- | --- |
| 1 · Generic caching and offloading | Can the intact model run with a smaller peak VRAM working set at acceptable latency? | MC-H1 (Stage 3) | Anything specific to MELM: conventional policies can pass it alone |
| 2 · Incremental value of learned n-gram features | Do learned n-gram features beat equally resourced raw n-grams, routing history, subject context and early hidden-state controls at the same deadline? | MC-H2 (Stages 2 and 3) | Causal dependency or modularity |
| 3 · Structural dependency discovery | Do recurring native expert groups survive lexical and popularity controls on held-out sessions? | Stage 4 | Causal sufficiency, permanent extraction or independent capability |
| 4 · Causal validation and physically isolated subject modules | Does a compact group recover a capability with excluded weights absent? | Not tested here. Stage 4 candidates go to a new NGS review (Path A) | — |

**Success in generic caching alone does not establish MELM-specific modularity.** CPU unit tests and static inspection in `experiment/MELM-Cache/` validate software only. They are not GPU feasibility or performance evidence.

## Review sequence

1. [Architecture and prior art](01-architecture-and-prior-art.md) explains the hypothesis, constraints and precedents.
2. [Feasibility protocol](02-feasibility-protocol.md) sets out the five stages, controls and stop rules.
3. [Pinned infrastructure assessment and resource plan](03-infrastructure-and-resources.md) records the completed read-only Stage 0 audit, implementation needs and review decision.
