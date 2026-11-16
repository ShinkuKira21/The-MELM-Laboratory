# Handoff — Worker B: Scalpel Alternatives

**Lane:** `research/scalpel-alternatives` · worktree `../MELM-worktrees/scalpel-alternatives` · model Opus, high effort · **status: idle; do nothing until the Experiment Lead activates you with the owner's authorization**.

## Question
Independently of the Taylor scorer, what methods could discover *functional, domain-specific* components of a dense pretrained model that could become independently loadable modules? Do **not** assume the Taylor failure (v1–v3) implies the Scalpel hypothesis is impossible; also do not assume it is possible. Produce a design-space assessment with candidate protocols, each with a pre-registered gate, cost estimate and stopping condition, for the Lead to review and the owner to approve.

## What you are given (read-only)
- `documentation/scalpel-feasibility/01`–`09` and `evidence-register.md`: the frozen record. In particular: v1 functional cross-evaluation grid (score-selected vs random sets at 10/25/50%, all corpora); v2 C1/C3 (shuffled-text controls; real-vs-shuffled set overlap 0.40–0.51 of ceiling); v3 group-ablation results (unsigned score separates high- from low-effect MLP groups by orders of magnitude; 512-unit groups Spearman 0.94–0.99 as diagnostic).
- Model facts: `Qwen3.5-0.8B` text decoder, 24 layers, 6 full-attention + 18 gated linear-attention, 3,584 MLP neurons per layer; weight fingerprint and pinned revisions in `config.json`. Environment: RX 9070 XT 15.9 GiB, ROCm container, slow linear-attention fallback (no kernels may be installed). Measured rates: fp32 forward 0.93 s/seq at batch 4; bf16 0.42 s/seq; mean-ablation of any group costs one forward pass per sequence.
- You are **not** given Worker A's notes or findings.

## Directions to consider (not exhaustive, not mandatory)
- Direct ablation as the scorer: per-layer block or group ablation at the granularity a module would use; greedy or iterative set construction from measured effects; cost model versus gradient scoring.
- Group-level and layer-level selection: whether domain modules are better defined as layers/sub-blocks than as neuron sets; what the v1 grid already says about this.
- Module independence: what "runs alone" would mean operationally for a hybrid attention model; what a Step 1 test would measure; whether the linear-attention state makes isolation harder.
- Alternative architectures for the same objective: routing/MoE-style upcycling, adapter extraction, distillation into small domain models, activation-steering style component selection. Compare on the MELM objective (128 MB–2 GB independently loadable modules), not on elegance.
- Controls: how each candidate would distinguish domain computation from vocabulary/surface statistics (C2 of `06` never ran).

## Permitted
Literature review with primary sources; CPU-only analysis of existing artifacts; design documents; cost estimates from the measured rates above; scripts under `experiment/Scalpel-Method/analysis/alternatives/` that run on CPU.

## Not permitted
GPU experiments, training, pruning, weight modification, container changes; any edit to 01–09, `results/`, or v1–v3 scripts/configs; reading `eval` sequences 152–255 (reserved); reading Worker A's branch; Taylor-family scorer variants for this model; merging or cherry-picking anywhere.

## Deliverable
`documentation/scalpel-feasibility/program/findings-B-scalpel-alternatives.md` on your branch: design-space map; for each of up to three recommended candidates a protocol sketch with pre-registered gate, stopping conditions, GPU-hours and VRAM, and what a pass would and would not establish; a power consideration so no gate sits at the resolution limit of its sample (v3's lesson); evidence labels throughout; "what this does not show". Report to the Experiment Lead; do not integrate yourself. Any GPU proposal goes to the owner through the Lead.
