# Owner decision 01 · Three methodological paths towards MELM

**Recorded 8 December 2026 on the owner's instruction, before PR #4 merges into `master`.** This record sets the programme's direction and how its evidence is classified. It authorises no experiment, changes no frozen record, registered threshold or historical result, and opens no approval gate.

## Objective

All MELM research serves the objective in the [original paper](../research-paper/The%20Bottleneck%20of%20Monolithic%20LLMs.tex): **just-in-time (JIT) intelligence**. Only the subject-specific modules a query needs are loaded and run, rather than one monolithic model that loads every parameter and filters later.

## Decision 1 · Three complementary paths

The programme recognises three paths towards that objective. They share the objective. They do **not** share hypotheses, controls, evidence or success criteria. A result on one path is never counted as evidence for another.

| Path | What it tries | Lanes and documents |
| --- | --- | --- |
| **A · Structural modularisation** | Make loadable subject modules out of a pretrained model: surgical weight extraction, N-Gram-Guided Scalpel (NGS), and shared-backbone designs with independently loadable subject modules. | [Scalpel feasibility, Step 0 v1–v3](../scalpel-feasibility/README.md) (frozen) · [Workers A–C and synthesis 01](../scalpel-feasibility/program/synthesis-01-lanes-A-B-C-D.md) · [Step 0.5](../scalpel-feasibility/11-step0.5-structural-protocol.md) (not executed) · [NGS](../scalpel/ngs/README.md) |
| **B · Independent specialists** | Train or select separate specialist models and combine them. This includes Architecture-3, where independent MELMs emit JSON knowledge packets to a main model, and heterogeneous integration of several open-weight models. | Architecture-3 (see Decision 4) · [Heterogeneous integration](../heterogeneous-integration/architecture-proposal.md) · early [Architecture 1](../../experiment/Scalpel-Method/README.md) (router and independent experts) |
| **C · Runtime residency optimisation** | Keep a pretrained model intact and decide at run time which weights sit in VRAM, host RAM or storage: MELM Cache, Hot RAM, predictive expert prefetching and dynamic weight residency. | [MELM Cache](../melm-cache/README.md) · [Tiered memory and JIT hypothesis](../architecture/melm-tiered-memory-jit-hypothesis.md) |

Heterogeneous integration overlaps two paths and is classified by mechanism. Output-, routing- and distillation-level candidates belong to Path B. Its candidate A4 (capability adapters on one shared backbone) is a shared-backbone design and belongs to Path A. Its residency benchmark E2 tests whole-model tiered memory and belongs to Path C.

## Decision 2 · A shared backbone is a legitimate MELM direction

A shared core with independently loadable subject modules is accepted as a MELM architecture. This settles the question that [synthesis 01 §2.6](../scalpel-feasibility/program/synthesis-01-lanes-A-B-C-D.md) left open for the owner.

**Limit.** Success of a shared-backbone design is not evidence that pure weight extraction works. Reports must state which of the two was tested: extraction (modules taken from a model with nothing resident beyond them) or a shared backbone (a resident core plus modules). They are separate claims.

## Decision 3 · MELM Cache keeps its research identity

MELM Cache keeps **MC-H1**, **MC-H2** and the **Stage 4 handoff to NGS** as registered in its [feasibility protocol](../melm-cache/02-feasibility-protocol.md). Its results are reported at four separate levels, and a result at one level does not stand in for another:

1. **Generic caching and offloading.** A smaller peak VRAM working set at acceptable latency (MC-H1). Conventional policies can meet this on their own, and a pass says nothing specific about MELM modularity.
2. **Incremental predictive value of learned n-gram features** (MC-H2). The learned feature must beat equally resourced raw n-grams, routing history, subject context and early hidden-state controls at the same deadline.
3. **Structural dependency discovery** (Stage 4). Recurring native expert groups that survive lexical and popularity controls on held-out sessions. These are nominations only.
4. **Causal validation and physically isolated subject modules.** Not tested by MELM Cache. Stage 4 candidates must pass a new NGS review (Path A) before any modularity claim.

**Success in generic caching alone does not establish MELM-specific modularity.**

## Decision 4 · Architecture-3 is retained

Architecture-3 (independent MELMs that produce structured JSON knowledge packets for a main model) is a valid parallel option under Path B. NGS and MELM Cache do not supersede it.

**Status: retained, not presently activated under this research programme.** No implementation work starts from this record. Its design notes are kept outside the public repository (`documentation/architecture-3/` is git-ignored). Publishing them is a separate owner decision.

## Decision 5 · The original paper is preserved

Hypotheses H1–H3 and their thresholds stay as written in the paper. They are programme-level hypotheses. Lane gates such as Step 0 V2′, NGS Gates 0–3, MC-H1 and MC-H2 are experimental gates with their own thresholds. A gate result is mapped onto H1–H3 only through the [hypothesis coverage matrix](02-hypothesis-coverage-matrix.md), and never by redefining a hypothesis.

## Decision 6 · Evidence rules that carry forward

- **Taylor closure is narrow.** The Taylor scorer family (Taylor, Fisher, signed variants) is closed for `Qwen/Qwen3.5-0.8B` under the Step 0 v1–v3 protocol, as pre-registered in [09](../scalpel-feasibility/09-step0-v3-results.md). The closure does not extend to other weight-extraction methods, other models or other protocols.
- **The exclusivity figure is provisional.** Worker B's finding that about 0.1–0.9% of MLP neurons are domain-exclusive is **post hoc, specific to Qwen3.5-0.8B and the Step 0 corpora, and awaits confirmation on fresh data** ([findings B §2](../scalpel-feasibility/program/findings-B-scalpel-alternatives.md)). It must not be cited without those qualifiers.
- **Reasoning convergence is not replication.** Workers A–C and external lane D agree as analyses of the same frozen record and literature. The only experimental evidence on Path A is Step 0 v1–v3 ([synthesis 01](../scalpel-feasibility/program/synthesis-01-lanes-A-B-C-D.md)).
- **CPU checks are not GPU evidence.** MELM Cache Phase A/B unit tests, the storage manifest and the CPU routing study validate software and interfaces only. They are not evidence of GPU feasibility, VRAM savings or latency.
- **Approval gates stand.** Every existing gate remains in force: Step 0.5 execution, fresh-data draws, NGS Step 0 execution, MELM Cache Phase B GPU runs (including host29 smoke-01), MELM Cache Stages 1–4, and heterogeneous E0–E8.
