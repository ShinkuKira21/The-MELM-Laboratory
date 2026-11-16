#!/usr/bin/env python3
"""Step 0 v3 run of the C2 functional vocabulary test (06 section 3, unchanged; run under 08-step0-v3-proposal.md).

Keep sets selected by each corpus's token-SHUFFLED scores (mean over its two
shuffled subsets) and, for comparability, by its real scores where v1 has no
row (MLP-only at 50%). Evaluate on the corpus's own real held-out sequences and
on wiki. Same sequences, batch and bf16 autocast as v1's mask_eval.py, so v1
rows are directly comparable. Checkpoints per row. Weights never modified.
"""
import argparse
import json

import torch

import common as C
from design_v3 import V3_FILES, load_v3, v3_inputs, v3_roots

SCOPES = {"all": ("mlp", "head", "lhead"), "mlp": ("mlp",)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg, v2c = C.load_config(), load_v3()
    vo = v2c["vocab"]
    run = cfg["run"]
    C.set_determinism(run["seed"])
    C.guard_device(cfg)
    dev, bs, amp = "cuda", run["forward_batch_size"], run["forward_amp_bf16"]
    model = C.load_model(cfg, dev)
    sites = C.find_sites(model)
    fp = C.weight_fingerprint(model)
    v1, _, root = v3_roots(args.smoke)
    C.check_freeze(cfg, root, args.smoke, fp, V3_FILES, v3_inputs(cfg, v1, root))
    data = C.load_data(cfg, args.smoke)
    means = torch.load(v1 / "ref_means.pt")
    C.log_event(root, stage="mask_eval_v3", event="start")
    subs = [s for s in cfg["data"]["subsets"] if s.startswith("score_")]
    v1_grid = json.loads((v1 / "mask_eval.json").read_text())["grid"]
    have_v1 = {(r["scope"], r["frac"]) for r in v1_grid}

    scores = {}
    for c in cfg["corpora"]:
        sh = [torch.load(v1 / "scores" / f"{c}.{s}.shuf.pt") for s in subs[:2]]
        scores[("shuffled", c)] = {n: torch.stack([p[n]["taylor"] for p in sh]).mean(0) for n in sites}
        re = [torch.load(v1 / "scores" / f"{c}.{s}.pt") for s in subs]
        scores[("real", c)] = {n: torch.stack([p[n]["taylor"] for p in re]).mean(0) for n in sites}

    n_eval = vo["eval_n_seq"]
    ev = {c: d["eval"][:n_eval] for c, d in data.items()}
    part_path = root / "mask_eval_v3.partial.json"
    res = json.loads(part_path.read_text()) if part_path.exists() else {"grid": []}
    done = {(r["source"], r["keep_by"], r["scope"], r["frac"]) for r in res["grid"]}
    for scope in vo["scopes"]:
        for frac in vo["fracs"]:
            for c in cfg["corpora"]:
                for source in ("shuffled", "real"):
                    if source == "real" and (scope, frac) in have_v1:
                        continue  # v1 already has this row (on all corpora)
                    if (source, c, scope, frac) in done:
                        continue
                    sc = scores[(source, c)]
                    keep = {n: C.topk_keep(sc[n], frac) for n in sites if sites[n][1] in SCOPES[scope]}
                    targets = sorted({c if t == "own" else t for t in vo["eval_on"]})
                    m = C.Masker(sites, means, keep)
                    try:
                        row = {"source": source, "keep_by": c, "scope": scope, "frac": frac,
                               "loss": {t: C.eval_loss(model, ev[t], bs, dev, amp) for t in targets}}
                    finally:
                        m.close()
                    res["grid"].append(row)
                    C.atomic_json(res, part_path)
                    print(row, flush=True)
    assert C.weight_fingerprint(model) == fp, "weights changed"
    C.atomic_json(res, root / "mask_eval_v3.json")
    C.log_event(root, stage="mask_eval_v3", event="done")


if __name__ == "__main__":
    main()
