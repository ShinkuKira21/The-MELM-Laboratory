#!/usr/bin/env python3
"""Step 0b measurement: functional cross-evaluation with runtime masking.

NOT part of preflight. For each scoring corpus (plus a random control), keep
the top fraction of units per site by that corpus's mean Taylor score, replace
all other units by their reference mean with forward hooks, and measure loss on
every corpus's held-out 'eval' subset. Weights are never modified.

Loss is next-token cross-entropy in nats, averaged over the tokens of each
sequence and then over the first eval_n_seq sequences of the 'eval' subset.

Crash safety: the grid is persisted after every row (mask_eval.partial.json)
and finished rows are skipped on restart.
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
    root = C.out_root(args.smoke)
    C.check_freeze(cfg, root, args.smoke, fp)
    data = C.load_data(cfg, args.smoke)
    C.log_event(root, stage="mask_eval", event="start")
    means = torch.load(root / "ref_means.pt")
    score_subsets = [s for s in cfg["data"]["subsets"] if s.startswith("score_")]

    mean_scores = {}
    for corpus in data:
        parts = [torch.load(root / args.tag / f"{corpus}.{s}.pt") for s in score_subsets]
        mean_scores[corpus] = {n: torch.stack([p[n]["taylor"] for p in parts]).mean(0) for n in sites}
    g = torch.Generator().manual_seed(run["seed"])
    mean_scores["random"] = {n: torch.rand(sites[n][2], generator=g) for n in sites}

    ev = {c: d["eval"][:n_eval] for c, d in data.items()}
    part_path = root / "mask_eval.partial.json"
    if part_path.exists():
        res = json.loads(part_path.read_text())
    else:
        res = {"baseline": {c: C.eval_loss(model, x, bs, dev, amp) for c, x in ev.items()}, "grid": []}
        C.atomic_json(res, part_path)
    done = {(r["scope"], r["frac"], r["keep_by"]) for r in res["grid"]}
    for scope, kinds in SCOPES.items():
        for frac in (run["top_fracs"] if scope == "all" else [cfg["criteria"]["pass_dsi_frac"]]):
            for keep_by, sc in mean_scores.items():
                if (scope, frac, keep_by) in done:
                    continue
                keep = {n: C.topk_keep(sc[n], frac) for n in sites if sites[n][1] in kinds}
                m = C.Masker(sites, means, keep)
                try:
                    row = {"scope": scope, "frac": frac, "keep_by": keep_by,
                           "loss": {c: C.eval_loss(model, x, bs, dev, amp) for c, x in ev.items()}}
                finally:
                    m.close()
                res["grid"].append(row)
                C.atomic_json(res, part_path)
                print(row, flush=True)
    assert C.weight_fingerprint(model) == fp, "weights changed"
    C.atomic_json(res, root / "mask_eval.json")
    C.log_event(root, stage="mask_eval", event="done")


if __name__ == "__main__":
    main()
