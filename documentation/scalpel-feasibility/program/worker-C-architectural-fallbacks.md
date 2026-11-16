# Handoff — Worker C: Architectural Fallback Pathways

**Lane:** `research/architectural-fallbacks` · worktree `../MELM-worktrees/architectural-fallbacks` · model Fable 5.2, low effort · **status: activated by the owner, 16 Nov 2026**.

## Mission
If subject-specific weight extraction from a pretrained monolithic language model proves infeasible, what architectural pathways could still deliver MELM's goals? Assess, do not build.

MELM's original goals, against which every pathway is evaluated:
1. reduced **active VRAM** (a large model need not stay resident);
2. **selective subject-specific execution** (only the components a domain needs run);
3. **retained language capability** (the general model's competence is not lost);
4. **practical inference efficiency** on the owner's hardware (one AMD RX 9070 XT, 15.9 GiB, ROCm; current target model `Qwen3.8-27B`, research module size target 128 MB–2 GB).

## Focus areas
- activation-based modularisation (routing or gating on activations rather than fixed weight subsets);
- sparse execution (contextual sparsity, activation sparsity, MoE-style conditional compute in dense models);
- knowledge distillation into domain specialists (and what is lost);
- dynamic CPU/GPU weight residency (streaming, paging, offloading at layer/expert/block granularity; what the PCIe and host-memory budget allows);
- hybrid specialist architectures (small specialists plus a general backbone, adapters, routing among specialists).

## Boundaries (do not duplicate)
- **Worker A** explains why the Taylor importance scorer failed. Do not analyse Taylor scoring.
- **Worker B** (idle) will assess non-Taylor methods for *discovering* domain-specific components inside the pretrained weights (ablation-based selection, group discovery, module independence tests). Do not design component-discovery scorers or selection protocols. Where a fallback pathway *depends* on such discovery, say so and stop there.
- You are the fallback lane: pathways that would work *even if* no clean weight subset exists.

## What you are given (read-only)
- `documentation/scalpel-feasibility/01`–`09`, `evidence-register.md`, `program/00-delegation-plan.md` (frozen records and rules). Relevant facts: Step 0 v1 measured that score-selected 25–50% unit subsets lose 4–7 nats less than random subsets but still lose several nats versus the full model; v3 showed MLP-unit group effects span three orders of magnitude; the model's 18 of 24 layers are gated linear attention with a slow reference implementation (no custom kernels may be installed).
- Measured rates on the owner's GPU for `Qwen3.5-0.8B`, fp32: forward 0.93 s/seq at batch 4 (512 tokens), bf16 0.42 s/seq; ~8.7 GiB peak at these shapes. The owner also runs `Qwen3.8-27B` as a Q4_K_M GGUF on this GPU (≈15.6 GiB resident), which is the practical "monolithic" reference.
- You are **not** given Worker A's or Worker B's notes.

## Permitted
Literature review with primary sources (web search); CPU-only reading of existing tracked results; cost/feasibility estimates from the numbers above and from published figures; the report.

## Not permitted
GPU runs, training, pruning, weight changes, container or system changes; edits to 01–09, `results/`, v1–v3 scripts/configs, or registered stopping conditions; reading `eval` sequences 152–255 of any corpus (reserved); reading Worker A's or B's branches; merges or cherry-picks anywhere; commits outside your branch.

## Deliverable
`documentation/scalpel-feasibility/program/findings-C-architectural-fallbacks.md` on your branch, self-contained. For each pathway: mechanism; **established evidence** (primary sources, with what was measured on what model) vs **hypothesis**; evaluation against the four MELM goals; technical obstacles on the owner's stack (ROCm, no custom kernels, single 16 GiB GPU, hybrid linear-attention model); expected trade-offs; and the **smallest falsifiable experiment** (what it measures, what result would falsify the pathway, rough GPU-hours, what it must not touch). Finish with ranked recommendations, uncertainties, and handoff notes for the Experiment Lead. Label every claim [Verified] / [Reported] / [Inference] / [Speculation] as in `documentation/scalpel-feasibility/README.md`. Commit on your branch before the session ends and report the commit hash. Experiments are proposed, never run.
