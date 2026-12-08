# MELM-Laboratory

This repository contains research, experiments, and demos for the **Modular Educative Language Model (MELM)**.

> **Note:** This is a research repository and not intended for production use.

## What MELM is trying to do

A monolithic language model loads every parameter for every query, so a question about Python also loads weights for poetry, history and cooking, and pays their full cost before ignoring them. The [MELM paper](documentation/research-paper/The%20Bottleneck%20of%20Monolithic%20LLMs.tex) calls this the *"load everything, filter later"* problem. Its alternative is **just-in-time (JIT) intelligence**: split capability into smaller subject-specific modules, and load and run only the ones a query needs.

The paper states three hypotheses: H1, faster time to first token at equal domain accuracy; H2, efficient parallel orchestration of experts; and H3, fewer cross-domain errors through physical isolation. **All three are still untested.** The [hypothesis coverage matrix](documentation/research-direction/02-hypothesis-coverage-matrix.md) tracks what each experiment does and does not show about them.

## What is established and what is not

**Established by experiment (negative):**

- **Taylor importance scoring failed.** Step 0 v1–v3 tested whether a Taylor importance scorer can find domain-specific units in `Qwen/Qwen3.5-0.8B`. It failed three pre-registered gates in turn. The final v3 gate missed on wiki at 0.7987 against 0.80. The Taylor scorer family is therefore **closed for that model and protocol**. The closure does not rule out other extraction methods, models or protocols. [Step 0 v3 results](documentation/scalpel-feasibility/09-step0-v3-results.md)
- **Step 0 v1's other measurements are not claimable.** Step 0 v1 also compared domain-selected, random and wiki-selected masks. Because its scorer gate failed, its protocol does not let those numbers support a conclusion. Even so, every masked model was several nats of loss worse than the unmasked model. [Step 0 results](documentation/scalpel-feasibility/05-step0-results.md)

**Not yet measured:** no experiment has tested a loadable module, a load or evict cycle, a VRAM saving, a latency gain or a hallucination effect for MELM.

**Provisional:** a post-hoc analysis found that only about 0.1–0.9% of MLP neurons are exclusive to one domain. This is post hoc, specific to Qwen3.5-0.8B, and awaiting confirmation on fresh data. [Findings B](documentation/scalpel-feasibility/program/findings-B-scalpel-alternatives.md)

**Analysis, not replication:** the worker lanes A–D agree as analyses of the same frozen data and literature. That agreement is not independent experimental replication. [Synthesis 01](documentation/scalpel-feasibility/program/synthesis-01-lanes-A-B-C-D.md)

**Software, not evidence:** CPU unit tests and static inspections show that experiment software works. They are not evidence of GPU feasibility or performance.

## Three methodological paths

The programme pursues three complementary paths towards JIT intelligence. Each keeps its own hypotheses, controls and success criteria. [Owner decision 01](documentation/research-direction/01-owner-decision-methodological-paths.md) records the rules.

| Path | Idea | Lanes | Status |
| --- | --- | --- | --- |
| **A · Structural modularisation** | Make loadable subject modules from a pretrained model, by extraction or as modules on a shared backbone. A shared-backbone success is not proof that pure extraction works. | [Scalpel feasibility](documentation/scalpel-feasibility/README.md) · [Step 0.5](documentation/scalpel-feasibility/11-step0.5-structural-protocol.md) · [N-Gram-Guided Scalpel (NGS)](documentation/scalpel/ngs/README.md) | Step 0 frozen (Taylor closed). Step 0.5 and NGS Step 0 are protocols awaiting approval. |
| **B · Independent specialists** | Train or select separate specialist models and combine their outputs. | [Heterogeneous integration](documentation/heterogeneous-integration/architecture-proposal.md) · Architecture-3 | Design and proposals only. |
| **C · Runtime residency optimisation** | Keep the model intact and decide at run time which weights sit in VRAM, RAM or storage. | [MELM Cache](documentation/melm-cache/README.md) · [Tiered memory and JIT](documentation/architecture/melm-tiered-memory-jit-hypothesis.md) | Software foundation built and CPU-tested. No GPU run. |

## Research lanes

- **[Scalpel feasibility](documentation/scalpel-feasibility/README.md)** (Path A, frozen). The Step 0 v1–v3 protocols and results, worker findings A–C, and a cross-lane synthesis. Treat it as the historical baseline: its records, thresholds and verdicts are not edited.
- **[Heterogeneous integration](documentation/heterogeneous-integration/architecture-proposal.md)** (mainly Path B). Asks whether several open-weight models can contribute specialist capability to one system. It has a [feasibility review](documentation/heterogeneous-integration/independent-feasibility.md) and an [experimental roadmap](documentation/heterogeneous-integration/experimental-roadmap.md) (E0–E8). None of it has run.
- **[N-Gram-Guided Scalpel (NGS)](documentation/scalpel/ngs/README.md)** (Path A). Uses Qwen4's learned n-gram lookup to find rows and experts that belong together. It then tests whether a physically loadable package recovers a capability while the excluded weights are absent. Not yet executed.
- **[MELM Cache](documentation/melm-cache/README.md)** (Path C). Prefetches and evicts Qwen4's native expert weights between host RAM and VRAM. A generic caching result is reported separately from MELM-specific evidence. Code is in [`experiment/MELM-Cache/`](experiment/MELM-Cache/README.md).
- **Architecture-3** (Path B). Independent MELMs return structured JSON "knowledge packets" that a small main model uses to answer. It is a valid option that NGS and MELM Cache do not replace. It is **retained but not activated** in this programme, and its design notes are not published in this repository.

Every experiment needs separate owner approval before it runs. Protocols in this repository are not authorisations.

## Repository structure

- `documentation/` – Research paper, programme decisions and lane documentation.
- `experiment/` – Experimental code, protocols' scripts and frozen result records.
  - `experiment/ROCm_Setup/` contains container scripts for the owner's AMD workstation. They assume an RX 9070 XT, 16 CPU cores and local storage paths, and are not a general-purpose setup.
- `showcase/` – Demo outputs, visualisations, and results.
