#!/usr/bin/env python3
"""Step 0 v2 scorer validation (tests V1 and V2 of 06-step0-v2-proposal.md).

V1: 25 MLP units from each of six scorer-rank bands per corpus, mean-ablated one
    at a time; per-sequence loss changes are saved so a split-half reliability
    ceiling can be computed. No unit is excluded from any statistic.
V2: 40 groups of 64 MLP units per corpus, drawn from the same bands and ablated
    together; predicted effect = sum of the units' first-order estimates.

Reads v1 artifacts (ref_means.pt, scores/) and writes artifacts/run_v2/.
Checkpoints after every unit and group. Weights are never modified.
"""
import argparse
import json

import torch

import common as C

V2_FILES = ("config_v2.json", "validate_v2.py", "mask_eval_v2.py")


def load_v2():
    return json.loads((C.HERE / "config_v2.json").read_text())


def v2_roots(smoke):
    v1 = C.HERE / "artifacts" / ("smoke" if smoke else "run")
    v2 = C.HERE / "artifacts" / ("smoke_v2" if smoke else "run_v2")
    v2.mkdir(parents=True, exist_ok=True)
    return v1, v2


def v1_inputs(cfg, v1):
    subs = [s for s in cfg["data"]["subsets"] if s.startswith("score_")]
    files = [v1 / "ref_means.pt", v1 / "mask_eval.json"]
    for c in cfg["corpora"]:
        files += [v1 / "scores" / f"{c}.{s}.pt" for s in subs]
        files += [v1 / "scores" / f"{c}.{s}.shuf.pt" for s in subs[:2]]
    return files


def production_score(cfg, v1, corpus, names):
    """The score the method actually uses: mean Taylor score over the five score subsets."""
    subs = [s for s in cfg["data"]["subsets"] if s.startswith("score_")]
    parts = [torch.load(v1 / "scores" / f"{corpus}.{s}.pt") for s in subs]
    return torch.cat([torch.stack([p[n]["taylor"] for p in parts]).mean(0) for n in names])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg, v2c = C.load_config(), load_v2()
    vc = v2c["validation"]
    run = cfg["run"]
    C.set_determinism(run["seed"])
    C.guard_device(cfg)
    dev, bs, fbs = "cuda", run["score_batch_size"], run["forward_batch_size"]
    model = C.load_model(cfg, dev)
    sites = C.find_sites(model)
    fp = C.weight_fingerprint(model)
    v1, root = v2_roots(args.smoke)
    C.check_freeze(cfg, root, args.smoke, fp, V2_FILES, v1_inputs(cfg, v1))
    data = C.load_data(cfg, args.smoke)
    means = torch.load(v1 / "ref_means.pt")
    C.log_event(root, stage="validate_v2", event="start")

    names = [n for n in sites if sites[n][1] == vc["unit_kind"]]
    index = [(n, u) for n in names for u in range(sites[n][2])]
    n_seq = 8 if args.smoke else vc["n_seq"]
    per_band = 2 if args.smoke else vc["units_per_band"]
    n_groups, gsize = (4, 8) if args.smoke else (vc["n_groups"], vc["group_size"])

    part_path = root / "validation_v2.partial.json"
    if part_path.exists():
        part = json.loads(part_path.read_text())
    else:
        g = torch.Generator().manual_seed(run["seed"])
        part = {}
        for corpus in vc["corpora"]:
            sub = data[corpus][vc["subset"]][:n_seq]
            # first-order estimates on exactly the sequences used for ablation
            est = {}
            for i in range(0, sub.shape[0], bs):
                s, _, _ = C.score_batch(model, sites, means, sub[i:i + bs].to(dev))
                for n in names:
                    est[n] = est.get(n, 0) + s[n].sum(0)
            pred = torch.cat([-est[n] / sub.shape[0] for n in names])  # predicted loss change per unit
            # bands by production-score rank (descending), fixed before any ablation
            rank = production_score(cfg, v1, corpus, names).argsort(descending=True)
            N = len(index)
            edges = [int(round(b * N)) for b in vc["bands"]]
            bands = [rank[edges[k]:edges[k + 1]] for k in range(len(edges) - 1)]
            units, unit_band = [], []
            for k, b in enumerate(bands):
                pick = b[torch.randperm(len(b), generator=g)[:per_band]]
                units += pick.tolist()
                unit_band += [k] * len(pick)
            groups, group_band = [], []
            for j in range(n_groups):
                k = j % len(bands)
                b = bands[k]
                groups.append(b[torch.randperm(len(b), generator=g)[:gsize]].tolist())
                group_band.append(k)
            base = C.eval_seq_losses(model, sub, fbs, dev)
            part[corpus] = {"units": units, "unit_band": unit_band,
                            "unit_pred": [pred[j].item() for j in units], "unit_true_seq": [],
                            "groups": groups, "group_band": group_band,
                            "group_pred": [pred[gr].sum().item() for gr in groups], "group_true": [],
                            "base_seq": base.tolist(), "n_seq": n_seq, "band_sizes": [len(b) for b in bands]}
        C.atomic_json(part, part_path)
        C.log_event(root, stage="validate_v2", event="design_saved")

    for corpus, pc in part.items():
        sub = data[corpus][vc["subset"]][:pc["n_seq"]]
        base = torch.tensor(pc["base_seq"])
        for j in pc["units"][len(pc["unit_true_seq"]):]:  # resume per unit
            n, u = index[j]
            keep = torch.ones(sites[n][2], dtype=torch.bool)
            keep[u] = False
            m = C.Masker(sites, means, {n: keep})
            try:
                pc["unit_true_seq"].append((C.eval_seq_losses(model, sub, fbs, dev) - base).tolist())
            finally:
                m.close()
            C.atomic_json(part, part_path)
        for gr in pc["groups"][len(pc["group_true"]):]:  # resume per group
            keep = {}
            for j in gr:
                n, u = index[j]
                keep.setdefault(n, torch.ones(sites[n][2], dtype=torch.bool))[u] = False
            m = C.Masker(sites, means, keep)
            try:
                pc["group_true"].append((C.eval_seq_losses(model, sub, fbs, dev) - base).mean().item())
            finally:
                m.close()
            C.atomic_json(part, part_path)
        C.log_event(root, stage="validate_v2", event="corpus_done", corpus=corpus)

    assert C.weight_fingerprint(model) == fp, "weights changed"
    C.atomic_json(part, root / "validation_v2.json")
    C.atomic_json({"weights_sha256": fp, "torch": torch.__version__, "config_v2": v2c,
                   "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30}, root / "run_meta.validate_v2.json")
    C.log_event(root, stage="validate_v2", event="done")


if __name__ == "__main__":
    main()
