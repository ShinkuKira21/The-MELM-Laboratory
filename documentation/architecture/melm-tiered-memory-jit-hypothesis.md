# MELM Research — Tiered Memory and JIT Specialist Execution

**Status:** Architectural hypothesis — untested  
**Research area:** Modular Educative Language Model (MELM)  
**Relationship to Scalpel Research:** Independent, complementary  
**Experiment status:** No implementation or benchmarks performed

## 1. Core Hypothesis

MELM may support a library of specialised neural modules substantially larger than available GPU VRAM by maintaining modules in system RAM and loading or accessing them on demand.

If specialists can be reduced to approximately 128 MB–2 GB, module transfers may become sufficiently inexpensive to support dynamic, just-in-time execution.

This architecture does not require modules to be extracted from existing models. They could also be independently trained, distilled or implemented as compatible adapters.

## 2. Proposed Memory Hierarchy

**Storage — Cold modules**
- Persistent library on SSD or HDD.
- Modules loaded into system RAM when needed.
- Sequential reads of small modules may be practical, but storage latency must be measured.

**System RAM — Warm modules**
- Stores a larger collection of specialists.
- Maintains metadata and module availability.
- Supports prefetching and eviction.

**GPU VRAM — Active modules**
- Holds the specialist weights currently required for inference.
- May retain frequently used specialists.
- Operates within a configurable VRAM budget.

**Alternative:** Investigate GPU-accessible host memory or managed memory to avoid full transfers, where ROCm and inference kernels support it.

## 3. JIT Execution

The MELM scheduler would:

1. Classify the incoming request into relevant domains.
2. Identify compatible specialist modules.
3. Check GPU residency and memory availability.
4. Load, reuse or access the required modules.
5. Schedule sequential or concurrent inference.
6. Combine specialist outputs through an aggregator.
7. Retain or evict modules according to demand.

Concurrency is optional and must be evaluated against sequential execution.

## 4. Example Scenario

Assume:

- 100 specialist modules.
- 128 MB per specialist.
- Total specialist library: approximately 12.8 GB decimal.
- Three specialists required for one request.
- Active specialist weights: approximately 384 MB.

This excludes shared model weights, inference runtime, KV caches, activations and temporary allocations.

The example demonstrates potential residency savings, not a proven inference configuration.

## 5. Research Questions

- What is the measured HDD/SSD-to-RAM and RAM-to-VRAM loading latency?
- Is full transfer faster than direct GPU access to mapped host memory?
- Can module prefetching overlap with inference?
- How much overhead does JIT scheduling introduce?
- What is the optimal number of simultaneously resident specialists?
- Does concurrency improve throughput or latency?
- Can independently trained Qwen and DeepSeek specialists share a common output interface?
- How much specialist capability can realistically fit into 128 MB?
- Does the complete MELM system outperform an equivalent monolithic model at the same memory budget?

## 6. Proposed Evaluation

Compare four execution strategies:

**A.** Monolithic baseline model resident in VRAM.

**B.** Independent specialists loaded sequentially from system RAM.

**C.** Specialists retained in VRAM using a configurable cache and eviction policy.

**D.** Specialists using compatible GPU-accessible host memory, where supported.

Measure:

- Time to first token.
- End-to-end response latency.
- Throughput under concurrent requests.
- Peak and average VRAM consumption.
- RAM usage and storage I/O.
- Cold-start versus warm-start performance.
- Accuracy and task completion quality.
- Energy consumption, if measurable.

## 7. Constraints and Risks

- A 128 MB module may not provide sufficient standalone intelligence.
- A shared language backbone could dominate total VRAM consumption.
- Cross-model neural compatibility cannot be assumed.
- PCIe access is slower than local VRAM access.
- Runtime memory allocations may exceed the weight footprint.
- Module-loading overhead may eliminate the benefit of specialisation.
- Cache eviction may cause repeated loading and poor latency.

## 8. Relationship to the Scalpel Experiment

The ongoing scalpel experiment investigates domain-specific neural importance within Qwen.

This proposal investigates how MELM could execute and manage specialist modules once available.

Neither experiment establishes the other's success.

The two research directions should remain independently evaluated until results justify integration.

## 9. Decision

**Record as a candidate MELM architecture.**

Do not alter the ongoing scalpel experiment or introduce this hypothesis into its evaluation until its current measurements and conclusions are finalised.

The first follow-up experiment should benchmark memory transfers and residency strategies using synthetic 128 MB modules, without requiring functional neural specialists.