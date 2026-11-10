#!/usr/bin/env python3
"""Step 0b measurement: functional cross-evaluation with runtime masking.

NOT part of preflight. For each scoring corpus (plus a random control), keep
the top fraction of units per site by that corpus's mean Taylor score, replace
all other units by their reference mean with forward hooks, and measure loss on
every corpus's held-out 'eval' subset. Weights are never modified.
"""
import argparse
import json

import torch

import common as C

SCOPES = {"all": ("mlp", "head", "lhead"), "mlp": ("mlp",)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="scores")
    args = ap.parse_args()

    cfg = C.load_config()
    run = cfg["run"]
    C.set_determinism(run["seed"])
    C.guard_device(cfg)
    dev, bs, amp = "cuda", run["forward_batch_size"], run["forward_amp_bf16"]
    n_eval = run["eval_n_seq"]
    model = C.load_model(cfg, dev)
    sites = C.find_sites(model)
    fp = C.weight_fingerprint(model)
    data = C.load_data(cfg, args.smoke)
    root = C.out_root(args.smoke)
    means = torch.load(root / "ref_means.pt")
    score_subsets = [s for s in cfg["data"]["subsets"] if s.startswith("score_")]

    mean_scores = {}
    for corpus in data:
        parts = [torch.load(root / args.tag / f"{corpus}.{s}.pt") for s in score_subsets]
        mean_scores[corpus] = {n: torch.stack([p[n]["taylor"] for p in parts]).mean(0) for n in sites}
    g = torch.Generator().manual_seed(run["seed"])
    mean_scores["random"] = {n: torch.rand(sites[n][2], generator=g) for n in sites}

    ev = {c: d["eval"][:n_eval] for c, d in data.items()}
    res = {"baseline": {c: C.eval_loss(model, x, bs, dev, amp) for c, x in ev.items()}, "grid": []}
    for scope, kinds in SCOPES.items():
        for frac in (run["top_fracs"] if scope == "all" else [cfg["criteria"]["pass_dsi_frac"]]):
            for keep_by, sc in mean_scores.items():
                keep = {n: C.topk_keep(sc[n], frac) for n in sites if sites[n][1] in kinds}
                m = C.Masker(sites, means, keep)
                row = {"scope": scope, "frac": frac, "keep_by": keep_by,
                       "loss": {c: C.eval_loss(model, x, bs, dev, amp) for c, x in ev.items()}}
                m.close()
                res["grid"].append(row)
                print(row, flush=True)
    assert C.weight_fingerprint(model) == fp, "weights changed"
    (root / "mask_eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
