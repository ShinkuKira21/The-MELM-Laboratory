#!/usr/bin/env python3
"""Step 0a measurement: per-unit importance scores per corpus subset.

NOT part of preflight. Run only after the protocol is approved.
  score.py            scores every corpus x score_* subset (+ token-shuffled controls)
  score.py --validate compares the first-order estimate with true runtime mean-ablation
  score.py --smoke    exercises the code path on random tokens (measures nothing)
Outputs go to artifacts/run/ (or artifacts/smoke/), git-ignored.
"""
import argparse
import json

import torch

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--tag", default="scores", help="output subfolder; use a new tag for the rerun check")
    ap.add_argument("--subsets", default="", help="comma list of score subsets (default: all)")
    ap.add_argument("--no-shuffle", action="store_true", help="skip the token-shuffled controls")
    args = ap.parse_args()

    cfg = C.load_config()
    run = cfg["run"]
    C.set_determinism(run["seed"])
    C.guard_device(cfg)
    dev, bs, fbs = "cuda", run["score_batch_size"], run["forward_batch_size"]
    model = C.load_model(cfg, dev)
    sites = C.find_sites(model)
    fp = C.weight_fingerprint(model)
    data = C.load_data(cfg, args.smoke)
    root = C.out_root(args.smoke)

    means_path = root / "ref_means.pt"
    if means_path.exists():
        means = torch.load(means_path)
    else:
        means = C.pooled_ref_means(model, sites, data, fbs, dev)
        torch.save(means, means_path)

    if args.validate:
        validate(model, sites, means, data, cfg, root, dev, bs, fbs, args.smoke)
    else:
        out = root / args.tag
        out.mkdir(exist_ok=True)
        score_subsets = [s for s in cfg["data"]["subsets"] if s.startswith("score_")]
        wanted = set(args.subsets.split(",")) if args.subsets else set(score_subsets)
        for corpus, subsets in data.items():
            for i, sub in enumerate(score_subsets):
                if sub not in wanted:
                    continue
                p = out / f"{corpus}.{sub}.pt"
                if not p.exists():  # resumable: finished subsets are skipped
                    torch.save(C.accumulate_scores(model, sites, means, subsets[sub], bs, dev), p)
                p = out / f"{corpus}.{sub}.shuf.pt"
                if i < 2 and not args.no_shuffle and not p.exists():  # vocabulary control on two subsets per corpus
                    shuf = C.shuffle_tokens(subsets[sub], run["seed"] + i)
                    torch.save(C.accumulate_scores(model, sites, means, shuf, bs, dev), p)
                print("scored", corpus, sub, flush=True)

    assert C.weight_fingerprint(model) == fp, "weights changed"
    (root / "run_meta.json").write_text(json.dumps({
        "weights_sha256": fp, "torch": torch.__version__, "config": cfg,
        "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30}, indent=1))


def validate(model, sites, means, data, cfg, root, dev, bs, fbs, smoke):
    """True loss change from mean-ablating single units vs the first-order estimate."""
    run = cfg["run"]
    n_top, n_rand = (4, 4) if smoke else (run["validation_units"]["top"], run["validation_units"]["random"])
    g = torch.Generator().manual_seed(run["seed"])
    res = {}
    for corpus in [run["general"], run["far_pairs"][0][0]]:
        sub = data[corpus]["score_0"][: (8 if smoke else run["validation_n_seq"])]
        est = {}
        for i in range(0, sub.shape[0], bs):
            s, _, _ = C.score_batch(model, sites, means, sub[i:i + bs].to(dev))
            for name, v in s.items():
                est[name] = est.get(name, 0) + v.sum(0)
        est = {k: -v / sub.shape[0] for k, v in est.items()}  # predicted loss change
        index = [(name, u) for name in sites for u in range(sites[name][2])]
        flat = torch.cat([est[name].abs() for name in sites])
        picks = set(flat.topk(n_top).indices.tolist())
        picks |= set(torch.randperm(len(index), generator=g)[:n_rand].tolist())
        base = C.eval_loss(model, sub, fbs, dev)  # fp32: single-unit effects are tiny
        pred, true = [], []
        for j in sorted(picks):
            name, u = index[j]
            keep = torch.ones(sites[name][2], dtype=torch.bool)
            keep[u] = False
            m = C.Masker(sites, means, {name: keep})
            true.append(C.eval_loss(model, sub, fbs, dev) - base)
            m.close()
            pred.append(est[name][u].item())
        p, t = torch.tensor(pred), torch.tensor(true)
        rp, rt = p.argsort().argsort().double(), t.argsort().argsort().double()
        res[corpus] = {"n_units": len(picks), "base_loss": base,
                       "spearman": torch.corrcoef(torch.stack([rp, rt]))[0, 1].item(),
                       "pearson": torch.corrcoef(torch.stack([p.double(), t.double()]))[0, 1].item(),
                       "pred": pred, "true": true}
        print("validated", corpus, res[corpus]["spearman"], flush=True)
    (root / "validation.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
