#!/usr/bin/env python3
"""Step 0 v2 analysis and pre-registered verdict (06-step0-v2-proposal.md). CPU only.

  analyze_v2.py --stage scorer   V1/V2/V3 + C1/C3; exit 0 if the scorer is accepted
                                 (with or without caveat), 10 if rejected or the
                                 validation design is unfit (stop conditions 1-2)
  analyze_v2.py                  everything, including C2 if mask_eval_v2.json exists
"""
import argparse
import itertools
import json
import sys

import torch

import common as C
from validate_v2 import load_v2, v2_roots


def spearman(a, b):
    a, b = torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64)
    ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


def analyse_validation(V, crit):
    out = {}
    for corpus, pc in V.items():
        T = torch.tensor(pc["unit_true_seq"])  # [units, seq]
        pred, true = torch.tensor(pc["unit_pred"]), T.mean(1)
        half = T.shape[1] // 2
        r_half = spearman(T[:, :half].mean(1), T[:, half:].mean(1))
        rel = 2 * r_half / (1 + r_half) if r_half > -1 else float("nan")
        r = spearman(pred, true)
        bands = torch.tensor(pc["unit_band"])
        per_band = {}
        for k in sorted(set(pc["unit_band"])):
            idx = (bands == k).nonzero().flatten()
            per_band[str(k)] = {"n": len(idx), "spearman": spearman(pred[idx], true[idx]) if len(idx) > 2 else None,
                                "median_true": true[idx].median().item(), "median_pred": pred[idx].median().item()}
        gp, gt, gb = torch.tensor(pc["group_pred"]), torch.tensor(pc["group_true"]), torch.tensor(pc["group_band"])
        top, bot = gt[gb == 0], gt[gb == gb.max()]
        out[corpus] = {
            "V1": {"n_units": len(pred), "spearman": r, "split_half_r": r_half, "reliability": rel,
                   "disattenuated": r / rel ** 0.5 if rel > 0 else None,
                   "sign_agreement": ((pred > 0) == (true > 0)).float().mean().item(), "per_band": per_band},
            "V2": {"n_groups": len(gp), "spearman": spearman(gp, gt),
                   "monotonic_top_vs_bottom": bool(len(top) and len(bot) and top.min() > bot.max()),
                   "interaction_ratio_median": (gt / gp).median().item(),
                   "per_band_true_median": {str(k): gt[gb == k].median().item() for k in sorted(set(pc["group_band"]))}},
        }
    return out


def analyse_vocab_sets(cfg, v1, crit, names):
    """C1 (same-units criterion) and C3 (layer localisation) from the v1 score tensors."""
    f = crit["c1_frac"]
    subs = [s for s in cfg["data"]["subsets"] if s.startswith("score_")][:2]
    J = lambda a, b: sum((a[n] & b[n]).sum().item() for n in names) / max(1, sum((a[n] | b[n]).sum().item() for n in names))
    sets = lambda s: {n: C.topk_keep(s[n]["taylor"], f) for n in names}
    out = {}
    for c in cfg["corpora"]:
        real = [sets(torch.load(v1 / "scores" / f"{c}.{s}.pt")) for s in subs]
        shuf = [sets(torch.load(v1 / "scores" / f"{c}.{s}.shuf.pt")) for s in subs]
        within = J(real[0], real[1])
        rs = sum(J(real[i], shuf[j]) for i in range(2) for j in range(2)) / 4
        only = [(real[0][n] & ~shuf[0][n]).sum().item() for n in names]
        out[c] = {"J_within_real": within, "J_real_shuffled": rs, "ratio": rs / within,
                  "vocabulary_driven": rs >= crit["c1_vocab_ratio"] * within,
                  "real_only_units_per_layer": only}
    return out


def analyse_c2(cfg, v2c, v1, root, crit):
    v1_grid = json.loads((v1 / "mask_eval.json").read_text())["grid"]
    v2_grid = json.loads((root / "mask_eval_v2.json").read_text())["grid"]
    real = {(r["keep_by"], r["scope"], r["frac"]): r["loss"] for r in v1_grid if r["keep_by"] in cfg["corpora"]}
    for r in v2_grid:
        if r["source"] == "real":
            real[(r["keep_by"], r["scope"], r["frac"])] = r["loss"]
    shuf = {(r["keep_by"], r["scope"], r["frac"]): r["loss"] for r in v2_grid if r["source"] == "shuffled"}
    far = sorted({x for p in cfg["run"]["far_pairs"] for x in p})
    table = {}
    for (c, scope, frac), ls in shuf.items():
        if (c, scope, frac) not in real:
            continue
        table[f"{c}/{scope}/{frac}"] = {t: {"real_selected": real[(c, scope, frac)][t], "shuffled_selected": ls[t],
                                             "ratio": real[(c, scope, frac)][t] / ls[t]} for t in ls}
    own = {(c, frac): table[f"{c}/mlp/{frac}"][c]["ratio"] for c in far for frac in v2c["vocab"]["fracs"]
           if f"{c}/mlp/{frac}" in table}
    vocab_only = all(r >= crit["c2_vocab_only_ratio"] for r in own.values()) if own else None
    comp = {frac: sum(own[(c, frac)] <= crit["c2_computation_ratio"] for c in far if (c, frac) in own)
            for frac in v2c["vocab"]["fracs"]}
    computation = any(n >= crit["c2_domains_needed"] for n in comp.values())
    return {"table": table, "own_domain_mlp_ratio": {f"{c}@{f}": r for (c, f), r in own.items()},
            "vocabulary_only": vocab_only, "sequence_computation": computation}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", default="all", choices=["scorer", "all"])
    args = ap.parse_args()
    cfg, v2c = C.load_config(), load_v2()
    crit = v2c["criteria"]
    v1, root = v2_roots(args.smoke)
    A = {"validation": analyse_validation(json.loads((root / "validation_v2.json").read_text()), crit)}
    names = [n for n in torch.load(v1 / "ref_means.pt") if n.endswith("down_proj")]
    A["vocab_sets"] = analyse_vocab_sets(cfg, v1, crit, names)
    # V3: on its own domain, how much better is the score-selected set than the random set (nats)
    v1_grid = json.loads((v1 / "mask_eval.json").read_text())["grid"]
    rnd = {(r["scope"], r["frac"]): r["loss"] for r in v1_grid if r["keep_by"] == "random"}
    A["V3_selection_vs_random"] = {f"{r['keep_by']}/{r['scope']}@{r['frac']}":
                                   rnd[(r["scope"], r["frac"])][r["keep_by"]] - r["loss"][r["keep_by"]]
                                   for r in v1_grid if r["keep_by"] in cfg["corpora"]}
    V = {}
    val = A["validation"]
    V["design_unfit"] = any(v["V1"]["reliability"] < crit["v1_min_reliability"] for v in val.values())
    V["scorer_rejected"] = any(v["V2"]["spearman"] < crit["v2_min_spearman"] or not v["V2"]["monotonic_top_vs_bottom"]
                               for v in val.values())
    dis = [v["V1"]["disattenuated"] for v in val.values()]
    V["scorer_accepted"] = (not V["design_unfit"] and not V["scorer_rejected"]
                            and all(d is not None and d >= crit["v1_accept_disattenuated"] for d in dis))
    V["scorer_accepted_with_caveat"] = (not V["design_unfit"] and not V["scorer_rejected"] and not V["scorer_accepted"]
                                        and all(d is not None and d >= crit["v1_caveat_disattenuated"] for d in dis))
    V["C1_vocabulary_driven"] = {c: x["vocabulary_driven"] for c, x in A["vocab_sets"].items()}
    if args.stage == "all" and (root / "mask_eval_v2.json").exists():
        A["C2"] = analyse_c2(cfg, v2c, v1, root, crit)
        V["C2_vocabulary_only"] = A["C2"]["vocabulary_only"]
        V["C2_sequence_computation"] = A["C2"]["sequence_computation"]
        if V["scorer_accepted"] or V["scorer_accepted_with_caveat"]:
            V["step0_v2"] = ("passed" if V["C2_sequence_computation"] else
                             "negative: vocabulary-level structure only" if V["C2_vocabulary_only"] else "indeterminate")
    A["verdict"] = V
    C.atomic_json(A, root / "analysis_v2.json")
    print(json.dumps({k: v for k, v in V.items()}, indent=1))
    if args.stage == "scorer" and not (V["scorer_accepted"] or V["scorer_accepted_with_caveat"]):
        print("STOP: scorer not accepted; C2 will not run (stop conditions 1-2).", file=sys.stderr)
        sys.exit(10)


if __name__ == "__main__":
    main()
