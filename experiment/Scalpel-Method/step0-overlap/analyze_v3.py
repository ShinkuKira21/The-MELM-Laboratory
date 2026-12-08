#!/usr/bin/env python3
"""Step 0 v3 analysis and pre-registered verdict (08-step0-v3-proposal.md). CPU only.

  analyze_v3.py --stage scorer   V2' gate; exit 0 if accepted, 10 if rejected
  analyze_v3.py                  everything, including C2 if mask_eval_v3.json exists
"""
import argparse
import json
import sys

import torch

import common as C
from analyze_v2 import spearman
from design_v3 import load_v3, v3_roots


def overlap_stats(groups):
    """How correlated the sampled groups are: units shared between groups and pairwise Jaccard.
    Groups within one band are drawn without replacement per draw but independently across draws,
    so a unit may appear in several groups (most likely in the small top band)."""
    sets = [set(g) for g in groups]
    from collections import Counter
    cnt = Counter(u for g in sets for u in g)
    pairs = [(i, j) for i in range(len(sets)) for j in range(i + 1, len(sets))]
    jac = [len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for i, j in pairs]
    return {"n_groups": len(sets), "distinct_units": len(cnt), "units_in_more_than_one_group": sum(c > 1 for c in cnt.values()),
            "max_unit_multiplicity": max(cnt.values()) if cnt else 0,
            "pairwise_jaccard_max": max(jac) if jac else 0.0, "pairwise_jaccard_mean": sum(jac) / len(jac) if jac else 0.0,
            "pairs_sharing_units": sum(j > 0 for j in jac)}


def analyse_c2(cfg, v3c, v1, grid_file, crit):
    """Identical to analyze_v2.analyse_c2 except that the grid file is a parameter."""
    v1_grid = json.loads((v1 / "mask_eval.json").read_text())["grid"]
    v2_grid = json.loads(grid_file.read_text())["grid"]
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
    own = {(c, frac): table[f"{c}/mlp/{frac}"][c]["ratio"] for c in far for frac in v3c["vocab"]["fracs"]
           if f"{c}/mlp/{frac}" in table}
    vocab_only = all(r >= crit["c2_vocab_only_ratio"] for r in own.values()) if own else None
    comp = {frac: sum(own[(c, frac)] <= crit["c2_computation_ratio"] for c in far if (c, frac) in own)
            for frac in v3c["vocab"]["fracs"]}
    computation = any(n >= crit["c2_domains_needed"] for n in comp.values())
    return {"table": table, "own_domain_mlp_ratio": {f"{c}@{f}": r for (c, f), r in own.items()},
            "vocabulary_only": vocab_only, "sequence_computation": computation}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stage", default="all", choices=["scorer", "all"])
    args = ap.parse_args()
    cfg, v3c = C.load_config(), load_v3()
    crit = v3c["criteria"]
    v1, v2, root = v3_roots(args.smoke)
    D = json.loads((root / "design_v3.json").read_text())
    V = json.loads((root / "validation_v3.json").read_text())
    A = {"group_test": {}, "secondary_diagnostic": {}}
    for c, dc in D["corpora"].items():
        gp, gt = torch.tensor(dc["group_pred"]), torch.tensor(V[c]["group_true"])
        gb = torch.tensor(dc["group_band"])
        top, bot = gt[gb == 0], gt[gb == gb.max()]
        A["group_test"][c] = {
            "n_groups": len(gt), "spearman": spearman(gp, gt),
            "monotonic_top_vs_bottom": bool(len(top) and len(bot) and top.min() > bot.max()),
            "per_band_true_median": {str(k): gt[gb == k].median().item() for k in sorted(set(dc["group_band"]))},
            "n_true_negative": int((gt < 0).sum()),
            # diagnostic baseline, not a gate: band rank alone (higher band = lower index) vs true effect
            "band_rank_spearman_diagnostic": spearman(-gb.double(), gt),
            "group_overlap": overlap_stats(dc["groups"]),
        }
        sp, st = torch.tensor(dc["secondary_pred"]), torch.tensor(V[c]["secondary_true"])
        sw = torch.tensor(dc["secondary_window"])
        overlap_sec = overlap_stats(dc["secondary_groups"])
        A["secondary_diagnostic"][c] = {
            "n_groups": len(st), "group_size": v3c["group_test"]["secondary"]["group_size"],
            "spearman": spearman(sp, st) if len(st) > 2 else None,
            "per_window_true_median": {str(k): st[sw == k].median().item() for k in sorted(set(dc["secondary_window"]))},
            "status": v3c["group_test"]["secondary"]["status"],
            "group_overlap": overlap_sec,
        }
    verdict = {}
    g = A["group_test"]
    verdict["scorer_accepted"] = all(x["spearman"] >= crit["v2p_min_spearman"] and x["monotonic_top_vs_bottom"]
                                     for x in g.values())
    verdict["scorer_rejected"] = not verdict["scorer_accepted"]
    verdict["scope"] = ("A pass establishes aggregate group-level predictive validity of the unsigned production score "
                        "for 64-unit MLP groups on these corpora. It does not establish per-unit ranking, optimal 25%/50% "
                        "set selection, or 896-unit (25%-per-layer) selection behaviour. Separation gate: primary 64-unit "
                        "groups only, per corpus, every top-band true effect strictly greater than every bottom-band true "
                        "effect; ties fail. 512-unit groups and band-rank Spearman are diagnostics, never gates.")
    if args.stage == "all" and (root / "mask_eval_v3.json").exists():
        A["C2"] = analyse_c2(cfg, v3c, v1, root / "mask_eval_v3.json", crit)
        verdict["C2_vocabulary_only"] = A["C2"]["vocabulary_only"]
        verdict["C2_sequence_computation"] = A["C2"]["sequence_computation"]
        if verdict["scorer_accepted"]:
            verdict["step0_v3"] = ("passed (set-level-only and attention-head caveats)" if verdict["C2_sequence_computation"] else
                                   "negative: vocabulary-level structure only" if verdict["C2_vocabulary_only"] else "indeterminate")
    A["verdict"] = verdict
    C.atomic_json(A, root / "analysis_v3.json")
    print(json.dumps({"verdict": verdict, "group_test": {c: {k: v for k, v in x.items() if k != "per_band_true_median"}
                                                         for c, x in g.items()}}, indent=1))
    if args.stage == "scorer" and not verdict["scorer_accepted"]:
        print("STOP: V2' failed; Taylor scorer family closed for this model (08 stop condition 1).", file=sys.stderr)
        sys.exit(10)


if __name__ == "__main__":
    main()
