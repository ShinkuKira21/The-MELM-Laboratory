#!/usr/bin/env python3
"""Step 0 v3 design (08-step0-v3-proposal.md). CPU only, deterministic.

Writes artifacts/run_v3/design_v3.json: for each corpus the exact unit
identities of every group (global MLP index and (site, unit) pairs), the
predicted group effect (sum of the unsigned production score), the exact
evaluation-sequence indices and a hash of those token rows. The file is hashed
into freeze.json by every later stage, so group identities and sequence
indices are frozen as data, not only as seeds. Groups identical to any v2
group are rejected and redrawn. No GPU, no model.
"""
import argparse
import hashlib
import json

import torch

import common as C
from validate_v2 import production_score

V3_FILES = ("config_v3.json", "design_v3.py", "validate_v3.py", "mask_eval_v3.py", "analyze_v3.py")


def load_v3():
    return json.loads((C.HERE / "config_v3.json").read_text())


def v3_roots(smoke):
    v1 = C.HERE / "artifacts" / ("smoke" if smoke else "run")
    v2 = C.HERE / "artifacts" / ("smoke_v2" if smoke else "run_v2")
    v3 = C.HERE / "artifacts" / ("smoke_v3" if smoke else "run_v3")
    v3.mkdir(parents=True, exist_ok=True)
    return v1, v2, v3


def v3_inputs(cfg, v1, v3, with_design=True):
    from validate_v2 import v1_inputs
    files = v1_inputs(cfg, v1)
    if with_design:
        files.append(v3 / "design_v3.json")
    return files


def mlp_names(v1):
    return [n for n in torch.load(v1 / "ref_means.pt") if n.endswith("down_proj")]


def draw(bands_or_windows, k_per, size, g, forbidden, label):
    groups, tag = [], []
    for k, pool in enumerate(bands_or_windows):
        if len(pool) < size:
            raise SystemExit(f"{label}: window {k} has {len(pool)} units < group size {size}")
        for _ in range(k_per):
            for _try in range(100):
                pick = sorted(pool[torch.randperm(len(pool), generator=g)[:size]].tolist())
                if tuple(pick) not in forbidden:
                    break
            else:
                raise SystemExit("could not draw a fresh group")
            forbidden.add(tuple(pick))
            groups.append(pick)
            tag.append(k)
    return groups, tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg, v3c = C.load_config(), load_v3()
    gt = v3c["group_test"]
    sm = gt["smoke"] if args.smoke else None
    v1, v2, root = v3_roots(args.smoke)
    out = root / "design_v3.json"
    if out.exists():
        print("design exists; not redrawn:", out)
        return
    names = mlp_names(v1)
    sizes = {n: torch.load(v1 / "ref_means.pt")[n].numel() for n in names}
    index = [(n, u) for n in names for u in range(sizes[n])]
    N = len(index)
    v2_groups = set()
    v2_file = v2 / "validation_v2.json"
    if v2_file.exists():
        for pc in json.loads(v2_file.read_text()).values():
            v2_groups |= {tuple(sorted(gr)) for gr in pc["groups"]}
    data = C.load_data(cfg, args.smoke)
    lo, hi = sm["seq_range"] if sm else gt["seq_range"]
    g = torch.Generator().manual_seed(cfg["run"]["seed"] + gt["seed_offset"])
    D = {"version": v3c["version"], "seed": cfg["run"]["seed"] + gt["seed_offset"], "n_mlp_units": N,
         "seq_subset": gt["subset"], "seq_indices": list(range(lo, hi)), "v2_groups_excluded": len(v2_groups),
         "corpora": {}}
    for c in gt["corpora"]:
        score = production_score(cfg, v1, c, names)
        rank = score.argsort(descending=True)
        edges = [int(round(b * N)) for b in gt["bands"]]
        bands = [rank[edges[k]:edges[k + 1]] for k in range(len(edges) - 1)]
        wedges = [int(round(b * N)) for b in gt["secondary"]["windows"]]
        windows = [rank[wedges[k]:wedges[k + 1]] for k in range(len(wedges) - 1)]
        forbidden = set(v2_groups)
        gsize = sm["group_size"] if sm else gt["group_size"]
        kper = sm["groups_per_band"] if sm else gt["groups_per_band"]
        groups, band = draw(bands, kper, gsize, g, forbidden, f"{c} primary")
        ssize = sm["secondary_group_size"] if sm else gt["secondary"]["group_size"]
        skper = sm["groups_per_window"] if sm else gt["secondary"]["groups_per_window"]
        sgroups, window = draw(windows, skper, ssize, g, forbidden, f"{c} secondary")
        rows = data[c][gt["subset"]][lo:hi]
        D["corpora"][c] = {
            "band_sizes": [len(b) for b in bands], "window_sizes": [len(w) for w in windows],
            "groups": groups, "group_band": band,
            "group_units": [[list(index[j]) for j in gr] for gr in groups],
            "group_pred": [score[gr].sum().item() for gr in groups],
            "secondary_groups": sgroups, "secondary_window": window,
            "secondary_pred": [score[gr].sum().item() for gr in sgroups],
            "seq_tokens_sha256": hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest(),
            "n_seq": int(rows.shape[0]),
        }
    C.atomic_json(D, out)
    print(json.dumps({c: {"primary": len(x["groups"]), "secondary": len(x["secondary_groups"]),
                          "seq": x["n_seq"], "band_sizes": x["band_sizes"]} for c, x in D["corpora"].items()}, indent=1))


if __name__ == "__main__":
    main()
