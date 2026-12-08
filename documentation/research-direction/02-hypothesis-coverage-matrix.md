# Hypothesis coverage matrix

**Status, 8 December 2026.** This matrix maps the evidence collected so far onto the original paper's hypotheses. It does not restate or weaken them: H1–H3 below are quoted in substance from the [paper](../research-paper/The%20Bottleneck%20of%20Monolithic%20LLMs.tex) with their thresholds unchanged. Path labels follow [owner decision 01](01-owner-decision-methodological-paths.md).

**Status vocabulary.** *Untested*: no experiment has measured the hypothesis. *Partially investigated*: an experiment measured part of it or a precondition. *Supported* or *Rejected*: a pre-registered test reached a verdict. A status applies only to the model, data and protocol that produced it.

## 1. Programme-level hypotheses (paper H1–H3)

| | Original hypothesis and acceptance threshold | Relevant lanes | Current evidence | Outstanding requirements | Status |
| --- | --- | --- | --- | --- | --- |
| **H1** · Latency–specialisation | Splitting into subject-specific modules reduces **time to first token (TTFT) by at least 60%** against a monolithic architecture of equivalent cumulative parameter count, with domain-specific accuracy **statistically equivalent within ±2%**. | A: Step 0, Step 0.5, NGS. B: heterogeneous E1–E5, Architecture-3. C: MELM Cache MC-H1 (memory, not this threshold). | No experiment has measured TTFT or domain accuracy for any module. Step 0 v1–v3 tested only whether one importance scorer could discover domain units in Qwen3.5-0.8B, a precondition on Path A; the Taylor family failed and is closed for that model and protocol. | A loadable module set or specialist system; a monolithic control matched for cumulative parameters; a registered TTFT measurement; a ±2% equivalence test on domain accuracy. No lane currently registers the 60% threshold. | **Untested** |
| **H2** · Orchestration efficiency | Running subject experts in parallel (multithreaded Flask processes or concurrent requests to PHP endpoints) gives **linear throughput scaling** with available hardware threads on ROCm/AMD, and cuts end-to-end latency for **multi-domain queries by at least 35%** against sequential processing. | B: Architecture-3 orchestration, heterogeneous E3–E4. C: MELM Cache measures one versus two concurrent requests, which is a guardrail and not this test. | No registered experiment in this programme. | Parallel and sequential arms on the same experts and queries; multi-domain query set; thread-scaling curve; registered 35% latency gate. | **Untested** |
| **H3** · Entropy reduction through isolation | Physically removing non-relevant weights reduces **cross-domain entropy** (the probability of output influence from unrelated domains) and so **lowers hallucination rates in technical tasks** against dense multitask models. | A: NGS (Gate 2 exports packages with excluded weights physically absent), Step 0.5. B: independent specialists as an alternative isolation route. | No hallucination or cross-domain-influence measurement exists. Step 0 v1 compared domain-selected and wiki-selected masks, but its failed scorer gate means those comparisons support no conclusion. They concern domain-selective loss, not hallucination, and every masked model stayed several nats of loss above the unmasked baseline. | An operational definition of cross-domain entropy; a technical-task hallucination benchmark; physically isolated modules against a dense control at matched capability. | **Untested** |

## 2. Experimental gates and lane hypotheses

These are the tests the lanes registered. Each has its own threshold and does not by itself decide H1–H3.

| Gate or lane hypothesis | Path | Registered threshold or question | Result so far | Informs | Difference from the programme hypothesis |
| --- | --- | --- | --- | --- | --- |
| Step 0 v1 scorer gate ([05](../scalpel-feasibility/05-step0-results.md)) | A | Per-unit ordering by the Taylor scorer, Spearman at least 0.70 per corpus | Failed on python (0.55 < 0.70); the protocol defines this as "fix the scorer; no conclusion", so the domain-overlap measurement is inconclusive | H1, H3 preconditions | Tests discovery only |
| Step 0 v2 V1/V2 ([07](../scalpel-feasibility/07-step0-v2-results.md)) | A | Stratified and group-level scorer validation | Scorer rejected at group level (stop condition 2); C2 not run | H1, H3 preconditions | Tests discovery only |
| Step 0 v3 V2′ ([09](../scalpel-feasibility/09-step0-v3-results.md)) | A | Unsigned group sum: Spearman at least 0.80 on all three corpora, plus a per-corpus band-separation check | Failed on wiki (0.7987 < 0.80). **Rejected: Taylor family closed for Qwen3.5-0.8B under this protocol** | H1, H3 preconditions | Closure covers this scorer family, model and protocol only |
| Q1–Q4 frame ([synthesis 01](../scalpel-feasibility/program/synthesis-01-lanes-A-B-C-D.md)) | A | Q1 discovery, Q2 causal validity, Q3 executable modularity, Q4 VRAM savings | Q1 partially investigated; Q2–Q4 untested | H1, H3 | Analysis frame, not a test |
| Domain-exclusive neurons ([findings B](../scalpel-feasibility/program/findings-B-scalpel-alternatives.md)) | A | Post-hoc analysis of existing Step 0 scores | About 0.1–0.9% of MLP neurons exclusive to one corpus. **Post hoc, Qwen3.5-0.8B only, awaiting fresh-data confirmation** | Path A design | Not a registered gate |
| Step 0.5 ([11](../scalpel-feasibility/11-step0.5-structural-protocol.md)) | A | Structural feasibility with a generic-compression control | Protocol revision 2; not executed; gates not frozen | H1, H3 preconditions | — |
| NGS Step 0, Gates 0–3 ([02](../scalpel/ngs/02-step-0-protocol.md)) | A | Gate 3: package task pass rate non-inferior to full Qwen4 within 5 percentage points; peak VRAM at least 10% lower at matched quality | Protocol revision 2 ready for review; not executed | H1 (accuracy side), H3 (isolation setup) | 10% VRAM is not H1's 60% TTFT; no hallucination measure |
| Heterogeneous E0–E8 ([roadmap](../heterogeneous-integration/experimental-roadmap.md)) | B (E5: A; E2: C) | Single-model baselines, residency, routing, collaboration, adapters, bridges, distillation | Proposal only; E8 blocked on the Step 0 track | H1, H2 | Own thresholds per experiment |
| Architecture-3 (git-ignored design notes) | B | Independent MELMs emit JSON evidence to a main model | Retained, not activated; no registered gate | H1, H2 | — |
| Tiered memory and JIT ([note](../architecture/melm-tiered-memory-jit-hypothesis.md)) | C | Module library larger than VRAM served from RAM and storage | Untested architectural hypothesis | H1 (latency side) | — |
| MC-H1 ([protocol](../melm-cache/02-feasibility-protocol.md)) | C | Peak VRAM at least 15% lower at matched quality and parity; at most 10% p95 TTFT or inter-token latency regression; at most 10% throughput loss | Not run | Generic residency only | Allows a latency regression where H1 requires a 60% TTFT gain. Generic caching can pass it |
| MC-H2 ([protocol](../melm-cache/02-feasibility-protocol.md)) | C | Replay: exposed stall improves by at least 10% and 0.25 ms/token over the strongest matched non-PLE control. Runtime: p95 inter-token latency at least 10% better than the strongest generic predictor | Not run | Path C value of n-gram features | Not a modularity test |
| MELM Cache Stage 4 ([protocol](../melm-cache/02-feasibility-protocol.md)) | C → A | Held-out byte coverage over same-byte controls | Not run | Nominations for NGS | No causal or extraction claim |

## 3. Infrastructure status (not evidence)

These items show the software is ready. They are not evidence for any hypothesis or gate.

- **Step 0 runs.** Resource figures such as v3's 8.59 GiB peak VRAM describe the measurement runs, not a MELM module.
- **MELM Cache Phase A.** Provisionally accepted as software. 15 CPU tests pass (1 skipped).
- **MELM Cache Phase B.** Native observer, storage manifest and shared-desktop check pass 17 CPU tests. The CPU routing study is a conditional go for a separately approved CPU smoke. No GPU run has happened; host29 smoke-01 awaits owner approval.
- **ROCm setup.** Container scripts for the owner's workstation. Not validated on other hardware.
