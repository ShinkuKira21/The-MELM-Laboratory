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
| `score.py` | 0a scores, shuffled controls, scorer validation | smoke-tested on random tokens only |
| `mask_eval.py` | 0b functional cross-evaluation with runtime masking | smoke-tested on random tokens only |
| `analyze.py` | overlap metrics, bootstrap CIs, criteria verdict | smoke-tested on random tokens only |

All outputs go to `artifacts/` (git-ignored): `data/`, `preflight/`, `smoke/`, `run/`.
Files there are written by the container as root.

Run everything inside the MELM ROCm container, from `experiment/`:

```bash
source ROCm_Setup/run-rocm.sh
```

`--smoke` on any measurement script uses small random-token data and writes to
`artifacts/smoke/`; it exercises the code path and measures nothing.
