#!/usr/bin/env python3
"""Step 0 analysis: overlap metrics, controls and the pre-registered criteria.

CPU only. Reads artifacts/run/ (or artifacts/smoke/) and writes analysis.json.

Overlap: per site, keep the top fraction f of units by score; Jaccard is pooled
over sites of one kind (sum of intersections / sum of unions).
  J_within(c)  mean over pairs of different subsets of corpus c  (noise ceiling)
  J_cross(a,b) mean over all subset pairs across corpora a and b
  DSI(a,b)   = 1 - J_cross / sqrt(J_within(a) * J_within(b))
Random sets of fraction f have expected Jaccard f / (2 - f).

Functional gain (0b), one number per far-pair domain c and kept fraction f:
  gain(c, f) = (L_wiki(c, f) - L_c(c, f)) / L_wiki(c, f)
where L_k(c, f) is the loss on corpus c's held-out sequences when the top
fraction f of every unit type (scope "all") is kept by corpus k's mean Taylor
score and the rest is mean-ablated. Loss is next-token cross-entropy in nats.
gain = 0.10 means the domain-scored keep set has 10% lower loss than the
wiki-scored keep set of the same size. Positive favours domain scoring.
"""
import argparse
import itertools
import json
import random

import torch

import common as C

KINDS = ("mlp", "head", "lhead")


def keep_sets(scores, method, frac, kind_of):
    return {n: C.topk_keep(v[method], frac) for n, v in scores.items()}, kind_of


def pooled_jaccard(a, b, names):
    inter = sum((a[n] & b[n]).sum().item() for n in names)
    union = sum((a[n] | b[n]).sum().item() for n in names)
    return inter / max(1, union)


def dsi_table(sets, corpora, names, n_boot, seed):
    """sets[c] = list of keep dicts (one per subset). Returns within, cross, dsi with CIs."""
    J = {}
    for a, b in itertools.combinations_with_replacement(corpora, 2):
        J[(a, b)] = [[pooled_jaccard(x, y, names) for y in sets[b]] for x in sets[a]]

    def stat(idx):
        within = {}
        for c in corpora:
            v = [J[(c, c)][i][j] for i in idx[c] for j in idx[c] if i != j]
            within[c] = sum(v) / len(v) if v else float("nan")
        out = {}
        for a, b in itertools.combinations(corpora, 2):
            v = [J[(a, b)][i][j] for i in idx[a] for j in idx[b]]
            cross = sum(v) / len(v)
            out[f"{a}|{b}"] = (cross, 1 - cross / (within[a] * within[b]) ** 0.5)
        return within, out

    full = {c: list(range(len(sets[c]))) for c in corpora}
    within, point = stat(full)
    rng = random.Random(seed)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        idx = {c: [rng.randrange(len(sets[c])) for _ in sets[c]] for c in corpora}
        if any(len(set(v)) < 2 for v in idx.values()):
            continue
        _, o = stat(idx)
        for k, v in o.items():
            boots[k].append(v[1])
    res = {"within": within, "pairs": {}}
    for k, (cross, dsi) in point.items():
        b = sorted(boots[k])
        ci = [b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]] if len(b) > 20 else [None, None]
        res["pairs"][k] = {"cross": cross, "dsi": dsi, "ci95": ci}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="scores")
    ap.add_argument("--rerun-tag", default="")
    ap.add_argument("--boot", type=int, default=2000)
    args = ap.parse_args()
    cfg = C.load_config()
    run, crit = cfg["run"], cfg["criteria"]
    root = C.out_root(args.smoke)
    corpora = list(cfg["corpora"])
    subs = [s for s in cfg["data"]["subsets"] if s.startswith("score_")]

    load = lambda c, s, suf="", tag=args.tag: torch.load(root / tag / f"{c}.{s}{suf}.pt")
    scores = {c: [load(c, s) for s in subs] for c in corpora}
    shuf = {c: [load(c, s, ".shuf") for s in subs[:2]] for c in corpora}
    site_names = list(scores[corpora[0]][0])
    kind = lambda n: "mlp" if n.endswith("down_proj") else ("head" if n.endswith("o_proj") else "lhead")
    by_kind = {k: [n for n in site_names if kind(n) == k] for k in KINDS}

    A = {"random_jaccard": {str(f): f / (2 - f) for f in run["top_fracs"]}, "overlap": {}, "shuffled": {}}
    for method in ("taylor", "fisher", "act"):
        for f in run["top_fracs"]:
            sets = {c: [{n: C.topk_keep(s[n][method], f) for n in site_names} for s in scores[c]] for c in corpora}
            ssets = {c: [{n: C.topk_keep(s[n][method], f) for n in site_names} for s in shuf[c]] for c in corpora}
            for k, names in by_kind.items():
                if not names:
                    continue
                key = f"{method}/{f}/{k}"
                A["overlap"][key] = dsi_table(sets, corpora, names, args.boot, run["seed"])
                A["shuffled"][key] = dsi_table(ssets, corpora, names, 0, run["seed"])

    # rank correlation of full score vectors (primary method)
    vec = lambda s: torch.cat([s[n]["taylor"] for n in by_kind["mlp"]])
    rk = lambda v: v.argsort().argsort().double()
    mean_vec = {c: rk(torch.stack([vec(s) for s in scores[c]]).mean(0)) for c in corpora}
    A["spearman_mlp_taylor"] = {f"{a}|{b}": torch.corrcoef(torch.stack([mean_vec[a], mean_vec[b]]))[0, 1].item()
                                for a, b in itertools.combinations(corpora, 2)}

    if args.rerun_tag:
        f = crit["pass_dsi_frac"]
        js = [pooled_jaccard({n: C.topk_keep(load(c, s)[n]["taylor"], f) for n in site_names},
                             {n: C.topk_keep(load(c, s, tag=args.rerun_tag)[n]["taylor"], f) for n in site_names},
                             site_names) for c in corpora for s in subs[:1]]
        A["rerun_min_jaccard"] = min(js)

    for name in ("validation", "mask_eval"):
        p = root / f"{name}.json"
        if p.exists():
            A[name] = json.loads(p.read_text())

    # ---- pre-registered criteria (primary: taylor, MLP neurons) ----
    V = {}
    far = [f"{a}|{b}" if f"{a}|{b}" in A["overlap"][f"taylor/{run['top_fracs'][0]}/mlp"]["pairs"] else f"{b}|{a}"
           for a, b in run["far_pairs"]]
    near = "|".join(run["near_pair"])
    T = lambda f: A["overlap"][f"taylor/{f}/mlp"]["pairs"]
    if "validation" in A:
        V["scorer_valid"] = all(v["spearman"] >= crit["scorer_min_spearman"] for v in A["validation"].values())
    V["falsified_no_structure"] = all(
        (T(f)[p]["ci95"][1] if T(f)[p]["ci95"][1] is not None else T(f)[p]["dsi"]) < crit["falsify_dsi_below"]
        for f in run["top_fracs"] for p in far)
    pf = crit["pass_dsi_frac"]
    V["pass_dsi"] = sum(T(pf)[p]["dsi"] >= crit["pass_dsi_at_least"] for p in far) >= crit["pass_far_pairs_needed"]
    V["pass_near_less_distinct"] = T(pf)[near]["dsi"] < T(pf)["python|biomed"]["dsi"]
    S = A["shuffled"][f"taylor/{pf}/mlp"]["pairs"]
    ratios = [S[p]["dsi"] / T(pf)[p]["dsi"] for p in far if T(pf)[p]["dsi"] > 0]
    V["shuffle_ratio_max"] = max(ratios) if ratios else None
    V["downgraded_vocabulary_driven"] = bool(ratios) and max(ratios) >= crit["shuffle_downgrade_ratio"]
    if "mask_eval" in A:
        gains = {}
        for row in A["mask_eval"]["grid"]:
            if row["scope"] != "all":
                continue
            for c in {x for p in run["far_pairs"] for x in p}:
                if row["keep_by"] == c:
                    gen = next(r for r in A["mask_eval"]["grid"] if r["scope"] == "all"
                               and r["frac"] == row["frac"] and r["keep_by"] == run["general"])
                    gains[f"{c}@{row['frac']}"] = (gen["loss"][c] - row["loss"][c]) / gen["loss"][c]
        V["functional_rel_gain"] = gains
        V["falsified_functional"] = all(g <= crit["functional_noise_margin"] for g in gains.values())
        V["pass_functional"] = any(g >= crit["pass_functional_rel_gain"] for k, g in gains.items()
                                   if float(k.split("@")[1]) in (0.25, 0.5))
    A["verdict"] = V
    if "rerun_min_jaccard" in A:
        V["rerun_reproducible"] = A["rerun_min_jaccard"] >= crit["rerun_min_jaccard"]
    C.atomic_json(A, root / "analysis.json")
    print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
