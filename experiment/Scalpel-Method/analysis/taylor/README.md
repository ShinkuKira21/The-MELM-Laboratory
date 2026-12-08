# Worker A — Taylor scoring analysis (CPU, read-only)

`analyze_taylor.py` reproduces every number in
`documentation/scalpel-feasibility/program/findings-A-taylor-analysis.md`.
It loads no model, runs nothing on a GPU, opens no token data (so `eval`
sequences 152–255 are never read) and writes nothing into `artifacts/`.

Inputs (main checkout, read-only): `artifacts/run/scores/*.pt`, `artifacts/run/ref_means.pt`,
`artifacts/run/mask_eval.json`, `artifacts/run_v2/validation_v2.json`,
`artifacts/run_v3/design_v3.json`, `artifacts/run_v3/validation_v3.json`.

Run (the script is piped in because the worktree is not mounted in the container):

```bash
docker exec -i -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -w /workspace/Scalpel-Method/step0-overlap rocm-MELM-Laboratory /opt/rocm-venv/bin/python - < analyze_taylor.py > output/analysis_output.txt
```

`output/analysis_output.txt` is the committed output of that command (deterministic; bootstrap seed 0).
Section 0 of the output recomputes the registered v2 and v3 statistics as a sanity check; it re-gates nothing.
