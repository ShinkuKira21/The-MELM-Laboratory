# Scalpel Feasibility — Post-Astra Assessment

## Purpose
Records two read-only feasibility assessments (November 2026) of whether reported research on GPT-6 Astra editing Qwen3.5-0.8B weights bears on MELM's original weight-scalpeling hypothesis.

## Original MELM objective
Extract **independently loadable, domain-specific modules of approximately 128 MB–2 GB** from a dense pretrained model (current target: **Qwen3.8-27B**, local AMD ROCm), so that a large model need not stay resident. These sizes are research targets, not engineering constraints.

## Scope
- Read-only: no code, configurations, architectures, papers or weights were changed; no experiments or training were run.
- Based on the primary Astra blog post and model card, one secondary article (Apidog) and existing repo documentation.
- Qwen3.8-27B specifications were **not verified**; size figures for it are estimates.

## Evidence labels used throughout
- **[Verified]** — confirmed in a primary source (blog post or model card).
- **[Reported]** — stated in a source but not independently confirmed here.
- **[Inference]** — reasoning by the assessor from verified facts.
- **[Speculation]** — plausible but unsupported.

## Current status
| Item | Status |
|---|---|
| Astra/Qwen assessment | Complete — recommendation: INVESTIGATE FURTHER |
| November 6 hypotheses A–E | Reassessed — research questions, not established facts |
| Experimental proposal | Design only; not implemented |
| Overall recommendation | Investigate a narrow causal-guided decomposition hypothesis; keep modular augmentation (Arch-5/6) as the working path; do not reopen full 27B extraction yet |

## Navigation
1. [01-astra-qwen-assessment.md](01-astra-qwen-assessment.md) — what Astra did and its relevance to MELM.
2. [02-november-6-hypotheses.md](02-november-6-hypotheses.md) — hypotheses A–E reassessed.
3. [03-experimental-proposal.md](03-experimental-proposal.md) — three-stage experiment with baselines and falsification conditions.
4. [evidence-register.md](evidence-register.md) — sources, claims, uncertainties, outstanding verification.

## Notes for independent reviewers (Fable 5.2, GPT-6 Astra)
These documents preserve one assessor's reasoning. Reviewers should re-check the primary sources in the evidence register and are not expected to reach the same conclusions.
- [10-fresh-data-sampling-protocol.md](10-fresh-data-sampling-protocol.md) — frozen fresh-data draw protocol (not executed).
- [11-step0.5-structural-protocol.md](11-step0.5-structural-protocol.md) — Step 0.5 structural feasibility protocol (documentation only; not authorized for execution).
- [program/](program/00-delegation-plan.md) — Experiment Lead programme: delegation plan, worker handoffs and findings reviews, synthesis.
