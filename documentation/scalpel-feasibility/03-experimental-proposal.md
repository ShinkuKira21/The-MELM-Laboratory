# 03 — Experimental Proposal: Causal-Guided Decomposition

**Status:** design only. Not implemented, not run.

## Question
Does a small Qwen model contain a structure that is **sufficient** for a domain and that remains useful after **physical extraction**, beyond what a same-size student achieves?

It discriminates between structures that:
1. merely control behaviour (influence);
2. contain reusable domain-specific computation (necessity + sufficiency);
3. survive physical extraction (independent operation).

## Setup
- **Model:** one small Qwen (0.5–4B), small enough for exhaustive component analysis. Not Qwen3.8-27B.
- **Domains:** two clearly distinct (e.g. maths, history) plus a general-fluency set.
- **Units:** structured components — attention heads and MLP neuron groups — not individual weights.

## Stage 1 — Influence and necessity
- **Method:** causal ablation of each unit; rank units per domain by accuracy loss.
- **Baselines:** Fisher ranking (as in Arch-2), magnitude ranking, random ranking.
- **Prediction:** causal ranking yields a larger *domain-specific* drop (target domain loss minus off-domain loss) than every baseline.
- **Falsified if:** specificity is no better than Fisher or random.

## Stage 2 — Sufficiency
- **Method:** retain top-k units for one domain; mean-ablate the rest in place (weights still present).
- **Prediction:** a small k preserves target-domain accuracy within a fixed tolerance while general fluency collapses.
- **Falsified if:** preserving the domain within tolerance requires more than ~30–50% of the network.

## Stage 3 — Physical extraction
- **Method:** prune to a dense smaller model containing the retained units; apply a fixed, small recovery-training budget.
- **Baselines:** (a) same-size randomly selected structure, same recovery budget; (b) same-size distilled student, same compute.
- **Prediction:** the causally extracted model outperforms both baselines on the target domain.
- **Falsified if:** it does not beat both — then extraction adds nothing and the result is a student model.

Each stage is a gate: failure stops the programme. Only a Stage 3 pass would justify any work at 27B scale.

## Failure conditions
Any of the following substantially weakens the extraction hypothesis:
1. Ablating domain-A units harms domains B/C as much as A (shared circuits).
2. Sufficient subsets are not small (above ~30–50% of the network).
3. Extraction plus recovery does not beat a same-size random structure or distilled student at equal recovery compute.
4. Findings do not hold when moved to a larger Qwen size.

## Out of scope
VRAM measurement at 27B, router integration, Arch-6 changes, any training beyond the Stage 3 recovery budget.

## Open parameters (to be fixed before any run)
Tolerance thresholds, k values, recovery budget, sample sizes and number of seeds. These are not specified here and should be set before results are seen.
