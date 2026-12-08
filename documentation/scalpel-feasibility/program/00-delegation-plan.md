# Scalpel Programme — Delegation Plan (Experiment Lead)

**Role.** The Experiment Lead coordinates the Scalpel feasibility programme: preserves experimental integrity, delegates bounded investigations, reviews and challenges worker conclusions, integrates findings, and proposes future experiments with pre-registered gates. The Lead does not personally investigate every direction.

**Objective.** Determine whether MELM's original modularisation hypothesis (independently loadable domain-specific modules extracted from a dense pretrained model) is feasible. The programme defends no scoring method.

## Immutable records
Commits on `wf-1-fable-scapel` up to and including `2936ced` are the experimental record of Step 0 v1–v3. Nothing in `documentation/scalpel-feasibility/0[1-9]-*.md`, `experiment/Scalpel-Method/step0-overlap/results/**`, or the v1–v3 scripts and configs may be edited by any worker. Corrections are made by a new document that cites the record, never by editing it.

Standing constraints for everyone: no GPU runs, training, pruning, weight modification, kernel installation, container changes or Step 1 work without the owner's explicit written approval, obtained through the Lead. Taylor-family scorers (Taylor, Fisher, signed first-order and variants) are formally closed for `Qwen3.5-0.8B`.

## Branch and worktree structure
| Lane | Branch | Worktree | Model | Status |
|---|---|---|---|---|
| Experiment Lead | `wf-1-fable-scapel` | main checkout | Fable 5.1 | active (coordination only) |
| Worker A — Taylor Scoring | `research/taylor-analysis` | `../MELM-worktrees/taylor-analysis` | Fable 5.2, low effort | complete: `81696e2`, reviewed in `review-01` |
| Worker B — Scalpel Alternatives | `research/scalpel-alternatives` | `../MELM-worktrees/scalpel-alternatives` | Opus, high effort | complete: `5d8c75c`, reviewed in `review-02` |
| Worker C — Architectural Fallbacks | `research/architectural-fallbacks` | `../MELM-worktrees/architectural-fallbacks` | Fable 5.2, low effort | complete: `1c459d1`, reviewed in `review-01` |

Both worker branches are cut from the same baseline commit (recorded in the handoff documents). Rules:
- A worker commits only to its own branch and writes only inside `documentation/scalpel-feasibility/program/` (its own files) and, for CPU analysis scripts, `experiment/Scalpel-Method/analysis/<lane>/`.
- No worker modifies another worker's branch, merges or cherry-picks into the coordination branch, or rebases.
- Findings return to the Lead as a findings document on the worker's branch; the Lead reviews, challenges, and integrates by its own commit on the coordination branch. No automatic merges.
- Workers may read all tracked files and the untracked `artifacts/` of the main checkout read-only (root-owned, produced in the container). They do not write there.

## Contamination control
- Worker A explains *why* Taylor failed. Worker B designs *what else* could discover components in the weights. Worker C assesses architectural pathways that do not depend on finding such components. No worker reads another's findings until the Lead has reviewed both and decides what, if anything, to share. The Lead's handoffs give each worker only the frozen records (01–09), not the other's working notes.
- Evidence used for any future validation gate (fresh sequences, fresh groups) is reserved by the Lead and not used in exploratory analysis. Specifically: `eval` sequences 152–255 of every corpus are **reserved** and must not be read by any worker analysis. Sequences already used: `score_*` (scoring), `eval[:128]` (masking), `eval[128:152]` (v3), `ref` (means).
- Any worker observation that suggests a threshold, predictor or design choice is labelled *post hoc* in the findings document and is not carried into a gate without a fresh test.

## Deliverables and review
Each worker produces one findings document (path in its handoff) with: question, method, evidence labelled [Verified]/[Inference]/[Speculation] as in `README.md`, limitations, and explicit "what this does not show". The Lead's review checks: did the worker stay in scope; are claims traceable to artifacts or sources; are post-hoc observations labelled; does any conclusion depend on reserved or contaminated evidence.

## Sequencing
1. Worker A activated first (on authorization). Expected effort: 1–2 sessions, CPU only.
2. Worker B activated when the owner authorizes, independently of A's completion. B starts from the frozen records only.
3. The Lead integrates both into a programme assessment and, if warranted, proposes a v4 protocol with pre-registered gates, stopping conditions and a power analysis, for the owner's approval before any GPU time.

## Handoffs
- [worker-A-taylor-analysis.md](worker-A-taylor-analysis.md)
- [worker-B-scalpel-alternatives.md](worker-B-scalpel-alternatives.md)
- [worker-C-architectural-fallbacks.md](worker-C-architectural-fallbacks.md)
- [review-01-workers-A-C.md](review-01-workers-A-C.md) — Lead review of A and C
- [review-02-worker-B.md](review-02-worker-B.md) — Lead review of B
- [external-D-chatgpt-non-taylor-assessment.md](external-D-chatgpt-non-taylor-assessment.md) — external lane D, verbatim record
- [synthesis-01-lanes-A-B-C-D.md](synthesis-01-lanes-A-B-C-D.md) — cross-lane synthesis and proposed next decision
