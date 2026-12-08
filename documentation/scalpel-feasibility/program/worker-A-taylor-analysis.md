# Handoff — Worker A: Taylor Scoring Analysis

**Lane:** `research/taylor-analysis` · worktree `../MELM-worktrees/taylor-analysis` · model Fable 5.2, low effort · **status: not activated; wait for the Experiment Lead's go**.

## Question
Why did the Taylor scorer fail its validation gates in Step 0 v1, v2 and v3 on `Qwen3.5-0.8B`? This is an explanatory and theoretical investigation. It is **not** an attempt to reopen the Taylor family, which is formally closed for this model, and it proposes no scorer variant.

## What you are given (read-only)
- `documentation/scalpel-feasibility/03`–`09` (protocols, results, proposals) and `evidence-register.md`.
- `experiment/Scalpel-Method/step0-overlap/` scripts and configs (v1–v3); `results/step0-*-run-*/` tracked JSON outputs incl. `design_v3.json`.
- Untracked artifacts in the main checkout's `experiment/Scalpel-Method/step0-overlap/artifacts/run{,_v2,_v3}/` (score tensors with `taylor`, `fisher`, `signed`, `act` fields per site; `ref_means.pt`; `validation*.json` with per-sequence deltas). Read via the container or host torch on CPU; never write there.

## Sub-questions (bounded)
1. **Within-band vs between-band.** v3 showed the unsigned score orders groups across bands (effects spanning 10³) but not within a band (within-band Spearman −0.3 to 0.4). Characterise this: how does predictive power vary with the spread of true effects in the compared set? Is the within-band failure noise (true effects at 10⁻⁴ nats on 24 sequences) or systematic? Use v2's per-sequence per-unit data and v3's group data.
2. **Sign blindness.** On wiki 11/25 top-band units *reduce* loss when mean-ablated; the unsigned score cannot see this. Quantify how much of the per-unit and group misordering sign explains, using the stored `signed` field and v2 per-unit truths.
3. **Group interactions.** v2 interaction ratios (true/predicted) were 1.8× (wiki) to 5× (python) median, up to 48×. Characterise additivity as a function of group size (v2: 1 and 64; v3: 64 and 512), band, and layer composition. Where does the first-order approximation break, and does it break the same way on every corpus?
4. **Scalability.** What do the findings imply for the granularity the method actually uses (896 units per layer at 25%; whole-layer or multi-layer groups) and for a larger model (`Qwen3.8-27B`)? Theoretical argument plus any CPU evidence from the existing artifacts.
5. **Literature.** What does the pruning / attribution literature say about first-order (Taylor/Fisher) importance for *grouped* structured removal versus single-unit removal, and about non-additivity? Cite primary sources; label anything not verified.

## Permitted
CPU-only analysis of existing artifacts; new analysis scripts under `experiment/Scalpel-Method/analysis/taylor/`; literature review; the findings document.

## Not permitted
GPU runs; new scorer variants or "what if the threshold were…" re-gating; any edit to files in 01–09, `results/`, or v1–v3 scripts/configs; reading `eval` sequences 152–255 of any corpus (reserved for future gates); reading Worker B's branch or notes; merging or cherry-picking anywhere.

## Deliverable
`documentation/scalpel-feasibility/program/findings-A-taylor-analysis.md` on your branch, committed with the attribution line in use. Structure: question; data and methods; findings per sub-question with evidence labels [Verified]/[Inference]/[Speculation]; a one-page synthesis "why Taylor failed here"; limitations; "what this does not show". Keep post-hoc observations labelled as such. Target length 2–4 pages plus tables. Report to the Experiment Lead; do not integrate yourself.

## Baseline
Branch cut from the commit recorded in `00-delegation-plan.md`'s companion report (see the Lead's activation message). Verify with `git log --oneline -1` before starting.
