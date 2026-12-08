#!/usr/bin/env python3
"""Step 0a measurement: per-unit importance scores per corpus subset.

NOT part of preflight. Run only after the protocol is approved.
  score.py            scores every corpus x score_* subset (+ token-shuffled controls)
  score.py --validate compares the first-order estimate with true runtime mean-ablation
  score.py --smoke    exercises the code path on random tokens (measures nothing)
Outputs go to artifacts/run/ (or artifacts/smoke/), git-ignored.

Crash safety: every file is written atomically. Scoring persists one file per
subset (about 12 minutes of work) and skips finished subsets on restart.
Validation persists after every ablated unit and resumes from validation.partial.json.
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
    root = C.out_root(args.smoke)
    C.check_freeze(cfg, root, args.smoke, fp)
    data = C.load_data(cfg, args.smoke)
    stage = "validate" if args.validate else args.tag
    C.log_event(root, stage=stage, event="start")

    means_path = root / "ref_means.pt"
    if means_path.exists():
        means = torch.load(means_path)
    else:
        means = C.pooled_ref_means(model, sites, data, fbs, dev)
        C.atomic_save(means, means_path)
        C.log_event(root, stage=stage, event="ref_means_saved")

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
                    C.atomic_save(C.accumulate_scores(model, sites, means, subsets[sub], bs, dev), p)
                    C.log_event(root, stage=stage, event="saved", file=p.name)
                p = out / f"{corpus}.{sub}.shuf.pt"
                if i < 2 and not args.no_shuffle and not p.exists():  # vocabulary control on two subsets per corpus
                    shuf = C.shuffle_tokens(subsets[sub], run["seed"] + i)
                    C.atomic_save(C.accumulate_scores(model, sites, means, shuf, bs, dev), p)
                    C.log_event(root, stage=stage, event="saved", file=p.name)
                print("scored", corpus, sub, flush=True)

    assert C.weight_fingerprint(model) == fp, "weights changed"
    C.atomic_json({"weights_sha256": fp, "torch": torch.__version__, "config": cfg,
                   "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30},
                  root / f"run_meta.{stage}.json")
    C.log_event(root, stage=stage, event="done")


def validate(model, sites, means, data, cfg, root, dev, bs, fbs, smoke):
    """True loss change from mean-ablating single units vs the first-order estimate."""
    run = cfg["run"]
    n_top, n_rand = (4, 4) if smoke else (run["validation_units"]["top"], run["validation_units"]["random"])
    n_seq = 8 if smoke else run["validation_n_seq"]
    index = [(name, u) for name in sites for u in range(sites[name][2])]
    part_path = root / "validation.partial.json"

    if part_path.exists():
        part = json.loads(part_path.read_text())
    else:  # choose the units and record the estimates once, before any ablation
        g = torch.Generator().manual_seed(run["seed"])
        part = {}
        for corpus in [run["general"], run["far_pairs"][0][0]]:
            sub = data[corpus]["score_0"][:n_seq]
            est = {}
            for i in range(0, sub.shape[0], bs):
                s, _, _ = C.score_batch(model, sites, means, sub[i:i + bs].to(dev))
                for name, v in s.items():
                    est[name] = est.get(name, 0) + v.sum(0)
            est = {k: -v / sub.shape[0] for k, v in est.items()}  # predicted loss change
            flat = torch.cat([est[name].abs() for name in sites])
            picks = set(flat.topk(n_top).indices.tolist())
            picks |= set(torch.randperm(len(index), generator=g)[:n_rand].tolist())
            picks = sorted(picks)
            part[corpus] = {"picks": picks, "pred": [est[index[j][0]][index[j][1]].item() for j in picks],
                            "base_loss": C.eval_loss(model, sub, fbs, dev),  # fp32: single-unit effects are tiny
                            "true": []}
        C.atomic_json(part, part_path)

    res = {}
    for corpus, pc in part.items():
        sub = data[corpus]["score_0"][:n_seq]
        for j in pc["picks"][len(pc["true"]):]:  # resume after the last finished unit
            name, u = index[j]
            keep = torch.ones(sites[name][2], dtype=torch.bool)
            keep[u] = False
            m = C.Masker(sites, means, {name: keep})
            try:
                pc["true"].append(C.eval_loss(model, sub, fbs, dev) - pc["base_loss"])
            finally:
                m.close()
            C.atomic_json(part, part_path)
        p, t = torch.tensor(pc["pred"]), torch.tensor(pc["true"])
        rp, rt = p.argsort().argsort().double(), t.argsort().argsort().double()
        res[corpus] = {"n_units": len(pc["picks"]), "base_loss": pc["base_loss"],
                       "spearman": torch.corrcoef(torch.stack([rp, rt]))[0, 1].item(),
                       "pearson": torch.corrcoef(torch.stack([p.double(), t.double()]))[0, 1].item(),
                       "units": [list(index[j]) for j in pc["picks"]],
                       "pred": pc["pred"], "true": pc["true"]}
        print("validated", corpus, res[corpus]["spearman"], flush=True)
        C.log_event(root, stage="validate", event="corpus_done", corpus=corpus)
    C.atomic_json(res, root / "validation.json")


if __name__ == "__main__":
    main()
