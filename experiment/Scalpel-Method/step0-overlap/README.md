# Step 0 — domain-overlap measurement (protocol + preflight)

Protocol, criteria and preflight results: `documentation/scalpel-feasibility/04-step0-protocol.md`.

**Nothing here modifies model weights or trains anything.** The measurement
scripts (`score.py`, `mask_eval.py`, `analyze.py`) must not be run on real data
until the protocol is approved.

| File | Purpose | Status |
|---|---|---|
| `config.json` | pinned model/dataset revisions, run settings, pre-registered criteria | — |
| `common.py` | model loading (frozen), hooks, scoring, runtime masking | exercised by preflight |
| `download_model.py` | fetch pinned snapshot into the container HF cache, write hashes | run |
| `prepare_data.py` | build disjoint token subsets + manifests | run |
| `preflight.py` | device, load, GPU/CPU gradient agreement, masking sanity, memory | run, no blockers |
| `perf_probe.py` | speed/memory for candidate run shapes | run |
| `score.py` | 0a scores, shuffled controls, scorer validation | run 10–11 Nov 2026 |
| `mask_eval.py` | 0b functional cross-evaluation with runtime masking | run 11 Nov 2026 |
| `analyze.py` | overlap metrics, bootstrap CIs, criteria verdict | run 11 Nov 2026 |
| `run_step0.sh` | host-side driver: runs the stages in the container, retries, resumes | used for the run |
| `results/step0-run-2026-11-10/` | tracked copies of the run's JSON outputs and freeze record | see `documentation/scalpel-feasibility/05-step0-results.md` |
| `config_v2.json`, `validate_v2.py`, `mask_eval_v2.py`, `analyze_v2.py`, `run_step0_v2.sh` | Step 0 v2 (`06-step0-v2-proposal.md`): stratified/group scorer validation, functional vocabulary test | V1/V2 run 16 Nov 2026; C2 not run (scorer rejected) |
| `results/step0-v2-run-2026-11-16/` | tracked copies of the v2 outputs | see `documentation/scalpel-feasibility/07-step0-v2-results.md` |
| `config_v3.json`, `design_v3.py`, `validate_v3.py`, `mask_eval_v3.py`, `analyze_v3.py`, `run_step0_v3.sh` | Step 0 v3 (`08-step0-v3-proposal.md`): group-level test of the unsigned production score on frozen fresh groups | run 16 Nov 2026; gate failed on wiki (0.799 < 0.80); C2 not run |
| `results/step0-v3-run-2026-11-16/` | tracked copies of the v3 outputs incl. frozen design | see `documentation/scalpel-feasibility/09-step0-v3-results.md` |

All outputs go to `artifacts/` (git-ignored): `data/`, `preflight/`, `smoke/`, `run/`.
Files there are written by the container as root.

Run everything inside the MELM ROCm container, from `experiment/`:

```bash
source ROCm_Setup/run-rocm.sh
```

`--smoke` on any measurement script uses small random-token data and writes to
`artifacts/smoke/`; it exercises the code path and measures nothing.
