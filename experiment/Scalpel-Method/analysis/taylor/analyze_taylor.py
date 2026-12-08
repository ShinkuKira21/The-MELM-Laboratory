#!/usr/bin/env python3
"""Worker A: explanatory CPU analysis of why the Taylor scorer failed Step 0 v1-v3.

Read-only over existing artifacts. No model, no GPU, no new measurement, no new
scorer: every quantity is either a stored score field (taylor, fisher, signed),
a stored prediction, or a stored measured loss change.

Run from the main checkout's step0-overlap directory (see README.md here):
    python - < analyze_taylor.py > output/analysis_output.txt

Sign convention (common.score_batch): s = sum_t (a - mean) * dL/da is the
first-order estimate of -(loss change) under mean-ablation, so the predicted
loss change of a unit is -signed, and taylor = mean_seq |s| is unsigned.

Reads: artifacts/run/scores/{corpus}.score_{0..4}.pt, artifacts/run/ref_means.pt,
artifacts/run/mask_eval.json, artifacts/run_v2/validation_v2.json,
artifacts/run_v3/{design_v3,validation_v3}.json. Token data is never opened, so
eval sequences 152-255 are not read.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

A = Path("artifacts")
SUBS = [f"score_{i}" for i in range(5)]
BANDS = ["top0.1%", "0.1-1%", "1-5%", "5-25%", "25-50%", "50-100%"]
WINDOWS = ["top1%", "1-5%", "5-25%", "25-50%", "50-75%", "75-100%"]
PER_LAYER = 3584
rng = np.random.default_rng(0)


def rank(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(len(x), dtype=float)
    for v in np.unique(x):  # average ranks for ties
        m = x == v
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    return pearson(rank(a), rank(b))


def f(x, d=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if isinstance(x, (int, np.integer)):
        return str(x)
    ax = abs(x)
    if ax != 0 and (ax < 1e-3 or ax >= 1e4):
        return f"{x:.2e}"
    return f"{x:.{d}f}"


def table(title, head, rows):
    print(f"\n### {title}")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(f(c) if not isinstance(c, str) else c for c in r) + " |")


# ---------------------------------------------------------------------------
names = [n for n in torch.load(A / "run" / "ref_means.pt") if n.endswith("down_proj")]
N = len(names) * PER_LAYER


def load_scores(corpus):
    parts = [torch.load(A / "run" / "scores" / f"{corpus}.{s}.pt") for s in SUBS]
    out = {}
    for k in ("taylor", "fisher", "signed"):
        out[k] = np.stack([torch.cat([p[n][k] for n in names]).double().numpy() for p in parts])  # [5, N]
    return out


V2 = json.loads((A / "run_v2" / "validation_v2.json").read_text())
D3 = json.loads((A / "run_v3" / "design_v3.json").read_text())
V3 = json.loads((A / "run_v3" / "validation_v3.json").read_text())
ME = json.loads((A / "run" / "mask_eval.json").read_text())
CORP3 = list(D3["corpora"])
SC = {c: load_scores(c) for c in CORP3}
PROD = {c: SC[c]["taylor"].mean(0) for c in CORP3}        # production score
SGN = {c: -SC[c]["signed"].mean(0) for c in CORP3}        # first-order predicted loss change, 1,280 seq
assert N == D3["n_mlp_units"] == PROD["wiki"].size

print("# Worker A analysis output (analyze_taylor.py)")
print(f"MLP units {N}; corpora with v3 groups {CORP3}; v2 corpora {list(V2)}")

# ===========================================================================
print("\n\n## 0. Sanity: stored predictions and verdict statistics reproduce")
rows = []
for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    p = np.array([PROD[c][g].sum() for g in dc["groups"]])
    assert np.allclose(p, dc["group_pred"], rtol=1e-4), "design predictor mismatch"
    rows.append([c, spearman(dc["group_pred"], vc["group_true"]),
                 spearman(dc["secondary_pred"], vc["secondary_true"]),
                 int((np.array(vc["group_true"]) < 0).sum())])
table("v3 registered statistics recomputed", ["corpus", "Spearman 48x64", "Spearman 12x512", "groups true<0"], rows)
rows = []
for c, pc in V2.items():
    t = np.array(pc["unit_true_seq"]).mean(1)
    rows.append([c, spearman(pc["unit_pred"], t), spearman(pc["group_pred"], pc["group_true"]),
                 spearman([PROD[c][g].sum() for g in pc["groups"]], pc["group_true"])])
table("v2 statistics recomputed", ["corpus", "V1 Spearman 150 units", "V2 Spearman signed 24-seq sum",
                                    "post-hoc Spearman production-score sum"], rows)

# ===========================================================================
print("\n\n## 1. Within-band vs between-band predictive power")


def band_table(c, pred, true, band, labels, title):
    pred, true, band = np.array(pred), np.array(true), np.array(band)
    rows = []
    for k in sorted(set(band)):
        m = band == k
        p, t = pred[m], true[m]
        pos = t > 0
        rows.append([labels[k], int(m.sum()), float(np.median(t)), float(t.min()), float(t.max()),
                     float(p.max() / p.min()), float(t[pos].max() / t[pos].min()) if pos.sum() > 1 else float("nan"),
                     float(np.std(np.log10(p))), float(np.std(np.log10(t[pos]))) if pos.sum() > 2 else float("nan"),
                     spearman(p, t)])
    table(title, ["band", "n", "median true", "min true", "max true", "pred max/min", "true max/min (true>0)",
                  "sd log10 pred", "sd log10 true", "within-band Spearman"], rows)


for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    band_table(c, dc["group_pred"], vc["group_true"], dc["group_band"], BANDS, f"v3 {c}: 64-unit groups by band")
for c, pc in V2.items():
    band_table(c, [PROD[c][g].sum() for g in pc["groups"]], pc["group_true"], pc["group_band"], BANDS,
               f"v2 {c}: 64-unit groups by band, production-score sum (post hoc predictor)")

# Spearman as a function of the number of adjacent bands compared
rows = []
for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    p, t, b = np.array(dc["group_pred"]), np.array(vc["group_true"]), np.array(dc["group_band"])
    for w in range(1, 7):
        rs, spread = [], []
        for lo in range(0, 7 - w):
            m = (b >= lo) & (b < lo + w)
            rs.append(spearman(p[m], t[m]))
            spread.append(np.log10(p[m].max() / p[m].min()))
        rows.append([c, w, len(rs), float(np.mean(rs)), float(np.min(rs)), float(np.max(rs)), float(np.mean(spread))])
table("v3: Spearman over windows of w adjacent bands (all contiguous windows)",
      ["corpus", "bands in window", "windows", "mean Spearman", "min", "max", "mean log10(pred max/min)"], rows)

# pairwise concordance as a function of the predicted ratio
EDGES = [0, 0.02, 0.05, 0.1, 0.3, 1.0, 2.0, 9]
rows = []
for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    p, t = np.log10(np.array(dc["group_pred"])), np.array(vc["group_true"])
    i, j = np.triu_indices(len(p), 1)
    gap = np.abs(p[i] - p[j])
    conc = np.sign(p[i] - p[j]) == np.sign(t[i] - t[j])
    r = [c]
    for a, bb in zip(EDGES[:-1], EDGES[1:]):
        m = (gap >= a) & (gap < bb)
        r.append(f"{conc[m].mean():.2f} ({int(m.sum())})" if m.sum() else "n/a")
    rows.append(r)
table("v3: fraction of group pairs ordered correctly, by |log10 ratio of predicted scores| (pairs in bin)",
      ["corpus"] + [f"{a}-{b}" for a, b in zip(EDGES[:-1], EDGES[1:])], rows)

# log-log fit across bands and the scatter around it
rows = []
for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    for label, pp, tt in (("64", dc["group_pred"], vc["group_true"]), ("512", dc["secondary_pred"], vc["secondary_true"])):
        p, t = np.array(pp), np.array(tt)
        m = t > 0
        lp, lt = np.log10(p[m]), np.log10(t[m])
        b1, b0 = np.polyfit(lp, lt, 1)
        res = lt - (b0 + b1 * lp)
        rows.append([c, label, int(m.sum()), float(b1), float(res.std()), float(10 ** res.std()), pearson(lp, lt)])
table("v3: log10(true) = a + b*log10(pred) over groups with true>0",
      ["corpus", "group size", "n", "slope b", "residual sd (log10)", "= factor", "Pearson log-log"], rows)

# is the predictor's own within-band ordering stable across the five scoring subsets?
rows = []
for c in CORP3:
    dc = D3["corpora"][c]
    b = np.array(dc["group_band"])
    per = np.stack([[SC[c]["taylor"][s][g].sum() for g in dc["groups"]] for s in range(5)])  # [5, 48]
    r = [c]
    for k in range(6):
        m = b == k
        r.append(float(np.mean([spearman(per[i][m], per[j][m]) for i in range(5) for j in range(i + 1, 5)])))
    rows.append(r)
table("v3: predictor reliability within band (mean Spearman of group sums between pairs of scoring subsets)",
      ["corpus"] + BANDS, rows)

# per-unit (v2): within-band reliability of the truth vs within-band predictive power
for c, pc in V2.items():
    d = np.array(pc["unit_true_seq"])  # [150, 24]
    u, b = np.array(pc["units"]), np.array(pc["unit_band"])
    t = d.mean(1)
    se = d.std(1, ddof=1) / math.sqrt(d.shape[1])
    h1, h2 = d[:, :12].mean(1), d[:, 12:].mean(1)
    rows = []
    for k in list(range(6)) + [None]:
        m = (b == k) if k is not None else np.ones(len(b), bool)
        r = spearman(h1[m], h2[m])
        rel = 2 * r / (1 + r) if r > 0 else float("nan")  # Spearman-Brown is undefined for r <= 0
        rows.append([BANDS[k] if k is not None else "all 150", int(m.sum()), float(np.median(np.abs(t[m]))),
                     float((np.abs(t[m]) > 2 * se[m]).mean()), r, rel,
                     spearman(np.array(pc["unit_pred"])[m], t[m]),
                     spearman(SGN[c][u][m], t[m]), spearman(PROD[c][u][m], t[m]),
                     spearman(PROD[c][u][m], np.abs(t[m]))])
    table(f"v2 {c}: single units, reliability of the measured effect vs predictive power, by band",
          ["band", "n", "median |true|", "frac |true|>2 SE", "half-vs-half Spearman r", "split-half reliability (SB)",
           "Spearman(24-seq signed pred, true)", "Spearman(1,280-seq signed, true)",
           "Spearman(production, true)", "Spearman(production, |true|)"], rows)

# ===========================================================================
print("\n\n## 2. Sign blindness")
for c, pc in V2.items():
    d = np.array(pc["unit_true_seq"])
    u, b = np.array(pc["units"]), np.array(pc["unit_band"])
    t = d.mean(1)
    se = d.std(1, ddof=1) / math.sqrt(d.shape[1])
    p24 = np.array(pc["unit_pred"])
    rows = []
    for k in list(range(6)) + [None]:
        m = (b == k) if k is not None else np.ones(len(b), bool)
        cons_pred = np.abs(SC[c]["signed"].mean(0)[u][m]) / PROD[c][u][m]
        cons_true = np.abs(t[m]) / np.abs(d[m]).mean(1)
        rows.append([BANDS[k] if k is not None else "all 150", int(m.sum()), int((t[m] < 0).sum()),
                     int((t[m] < -2 * se[m]).sum()), int((t[m] > 2 * se[m]).sum()),
                     float((np.sign(p24[m]) == np.sign(t[m])).mean()),
                     float((np.sign(SGN[c][u][m]) == np.sign(t[m])).mean()),
                     float(np.median(cons_pred)), float(np.median(cons_true)),
                     float(np.median((d[m] < 0).mean(1))),
                     float(np.median(np.abs(t[m]) / PROD[c][u][m]))])
    table(f"v2 {c}: sign of single-unit effects",
          ["band", "n", "true<0", "true<0 by >2 SE", "true>0 by >2 SE", "sign agreement 24-seq pred",
           "sign agreement 1,280-seq signed", "median |signed|/taylor (score, 1,280 seq)",
           "median |mean d|/mean|d| (true, 24 seq)", "median frac sequences with d<0",
           "median |true|/production"], rows)

    # pairwise misordering by the production score, split by whether a negative-true unit is involved
    i, j = np.triu_indices(len(t), 1)
    pr = PROD[c][u]
    disc = np.sign(pr[i] - pr[j]) != np.sign(t[i] - t[j])
    neg = (t[i] < 0) | (t[j] < 0)
    disc_abs = np.sign(pr[i] - pr[j]) != np.sign(np.abs(t[i]) - np.abs(t[j]))
    table(f"v2 {c}: misordered unit pairs under the production score (11,175 pairs)",
          ["target", "discordant pairs", "of which involve a true<0 unit", "discordant among pairs with both true>0",
           "pairs with both true>0"],
          [["signed true effect", int(disc.sum()), int((disc & neg).sum()), int((disc & ~neg).sum()), int((~neg).sum())],
           ["|true effect|", int(disc_abs.sum()), int((disc_abs & neg).sum()), int((disc_abs & ~neg).sum()), int((~neg).sum())]])


def group_sign_rows(c, groups, band, true, labels):
    true, band = np.array(true), np.array(band)
    U = np.array([PROD[c][g].sum() for g in groups])
    S = np.array([SGN[c][g].sum() for g in groups])
    kappa = np.abs(S) / U
    helpful = np.array([(SGN[c][g] < 0).mean() for g in groups])
    rows = []
    for k in sorted(set(band)):
        m = band == k
        rows.append([labels[k], int(m.sum()), int((true[m] < 0).sum()), int((S[m] < 0).sum()),
                     float(np.median(kappa[m])), float(np.median(helpful[m])),
                     float(np.median(true[m] / U[m])), float(np.median(true[m] / S[m]))])
    return U, S, rows


for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    U, S, rows = group_sign_rows(c, dc["groups"], dc["group_band"], vc["group_true"], BANDS)
    table(f"v3 {c}: 64-unit groups, signed (S = sum of -signed) vs unsigned (U = sum of taylor) first-order mass",
          ["band", "n", "true<0", "S<0 (first-order says loss falls)", "median |S|/U", "median frac units with -signed<0",
           "median true/U", "median true/S"], rows)
rows = []
for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    t = np.array(vc["group_true"])
    U = np.array(dc["group_pred"])
    S = np.array([SGN[c][g].sum() for g in dc["groups"]])
    F = np.array([SC[c]["fisher"].mean(0)[g].sum() for g in dc["groups"]])
    i, j = np.triu_indices(len(t), 1)
    disc = np.sign(U[i] - U[j]) != np.sign(t[i] - t[j])
    neg = (t[i] < 0) | (t[j] < 0)
    same = np.array(dc["group_band"])[i] == np.array(dc["group_band"])[j]
    rows.append([c, spearman(U, t), spearman(F, t), spearman(S, t), spearman(np.abs(S), t), int(disc.sum()),
                 int((disc & neg).sum()), int((disc & same).sum()), int((disc & ~same).sum())])
table("v3 groups (diagnostic, stored fields only): rank agreement and where the misordered pairs are (1,128 pairs)",
      ["corpus", "Spearman U", "Spearman fisher sum", "Spearman S", "Spearman |S|", "discordant pairs (U)",
       "involve a true<0 group", "same band", "different bands"], rows)
for c, pc in V2.items():
    U, S, rows = group_sign_rows(c, pc["groups"], pc["group_band"], pc["group_true"], BANDS)
    p24 = np.array(pc["group_pred"])
    t, b = np.array(pc["group_true"]), np.array(pc["group_band"])
    for r, k in zip(rows, sorted(set(b))):
        m = b == k
        r += [int((p24[m] < 0).sum()), int(((p24[m] < 0) & (t[m] > 0)).sum())]
    table(f"v2 {c}: 64-unit groups, signed vs unsigned first-order mass",
          ["band", "n", "true<0", "S<0 (1,280 seq)", "median |S|/U", "median frac units with -signed<0",
           "median true/U", "median true/S", "24-seq signed pred<0", "pred<0 but true>0"], rows)

# population: how sign-consistent is the first-order term across sequences and across units?
rows = []
for c in CORP3:
    sg = SC[c]["signed"].mean(0)
    rk = np.argsort(-PROD[c])
    edges = [0, 86, 860, 4301, 21504, 43008, N]
    r = [c]
    for a, bb in zip(edges[:-1], edges[1:]):
        idx = rk[a:bb]
        r.append(f"{np.median(np.abs(sg[idx]) / PROD[c][idx]):.2f} / {(SGN[c][idx] < 0).mean():.2f}")
    rows.append(r)
table("all 86,016 MLP units by production-score band: median |signed|/taylor / fraction with first-order predicted loss change < 0",
      ["corpus"] + BANDS, rows)

# ===========================================================================
print("\n\n## 3. Group interactions (non-additivity)")
# 3a. v2: true single-unit effects vs true 64-unit group effects, same 24 sequences, same band
for c, pc in V2.items():
    d = np.array(pc["unit_true_seq"])
    ub = np.array(pc["unit_band"])
    t = d.mean(1)
    p1 = np.array(pc["unit_pred"])
    gt, gp, gb = np.array(pc["group_true"]), np.array(pc["group_pred"]), np.array(pc["group_band"])
    rows = []
    for k in range(6):
        m, g = ub == k, gb == k
        boot = np.array([t[m][rng.integers(0, m.sum(), m.sum())].mean() for _ in range(4000)]) * 64
        lo, hi = np.percentile(boot, [2.5, 97.5])
        add = 64 * t[m].mean()
        rows.append([BANDS[k], float(t[m].mean()), add, f"[{f(float(lo))}, {f(float(hi))}]", 64 * float(p1[m].mean()),
                     int(g.sum()), float(np.mean(gt[g])), float(np.median(gt[g])), float(np.mean(gp[g])),
                     float(np.mean(gt[g]) / add), float(np.median(gt[g] / gp[g]))])
    table(f"v2 {c}: additivity of TRUE effects, singles (25 per band) vs 64-unit groups, same sequences",
          ["band", "mean true single", "additive expectation 64 x mean", "bootstrap 95% CI", "64 x mean first-order single",
           "groups", "mean true group", "median true group", "mean first-order group pred", "true group / additive expectation",
           "median true/first-order pred"], rows)

# 3b. v3: 64 -> 512 at matched rank windows, same sequences
rows = []
for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    t64, b64, p64 = np.array(vc["group_true"]), np.array(dc["group_band"]), np.array(dc["group_pred"])
    t512, w512, p512 = np.array(vc["secondary_true"]), np.array(dc["secondary_window"]), np.array(dc["secondary_pred"])
    mt = [t64[b64 == k].mean() / 64 for k in range(6)]   # per-unit true effect inside 64-groups
    mp = [p64[b64 == k].mean() / 64 for k in range(6)]
    comp = {0: {0: 86 / 860, 1: 774 / 860}, 1: {2: 1}, 2: {3: 1}, 3: {4: 1}, 4: {5: 1}, 5: {5: 1}}
    for w in range(6):
        e_t = sum(v * mt[k] for k, v in comp[w].items())
        e_p = sum(v * mp[k] for k, v in comp[w].items())
        m = w512 == w
        rows.append([c, WINDOWS[w], e_t, float(t512[m].mean() / 512), float(t512[m].mean() / 512 / e_t),
                     float(p512[m].mean() / 512 / e_p), f"{f(float(t512[m][0]))}, {f(float(t512[m][1]))}"])
table("v3: per-unit TRUE effect in 512-unit groups vs in 64-unit groups of the same rank window (additivity => ratio 1)",
      ["corpus", "window", "per-unit true, 64-groups", "per-unit true, 512-groups", "ratio 512/64 (true)",
       "ratio 512/64 (pred; control)", "the two 512-group true effects"], rows)

# 3c. calibration of the unsigned sum across group sizes, incl. the method's real granularity (v1 0b grid)
rows = []
for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    r = [c]
    if c in V2:
        d = np.array(V2[c]["unit_true_seq"]).mean(1)
        r.append(float(np.abs(d).sum() / PROD[c][np.array(V2[c]["units"])].sum()))
    else:
        r.append("n/a")
    r.append(float(np.sum(vc["group_true"]) / np.sum(dc["group_pred"])))
    r.append(float(np.sum(vc["secondary_true"]) / np.sum(dc["secondary_pred"])))
    for frac in (0.5, 0.25):
        drop_u = drop_s = 0.0
        for li in range(len(names)):
            sl = slice(li * PER_LAYER, (li + 1) * PER_LAYER)
            k = int(round(PER_LAYER * frac))
            o = np.argsort(-PROD[c][sl])[k:]
            drop_u += PROD[c][sl][o].sum()
            drop_s += SGN[c][sl][o].sum()
        row = [g for g in ME["grid"] if g["scope"] == "mlp" and abs(g["frac"] - frac) < 1e-9 and g["keep_by"] == c]
        if row:
            dl = row[0]["loss"][c] - ME["baseline"][c]
            r += [dl, drop_u, float(dl / drop_u), drop_s]
        else:
            r += ["not run", drop_u, "n/a", drop_s]
    rows.append(r)
table("ratio of TRUE loss change to the unsigned score sum U, by group size (v2 singles: sum|true|/sum U; v3 64 and 512: "
      "sum true/sum U over all groups; per-layer drop sets from the v1 0b grid, MLP-only, eval[:128], bf16)",
      ["corpus", "1 unit", "64 units", "512 units", "keep 50%/layer: true dLoss", "U of dropped set", "true/U",
       "S of dropped set", "keep 25%/layer: true dLoss", "U of dropped set", "true/U", "S of dropped set"], rows)

# 3c'. additive extrapolation of 64-unit per-unit true effects to the per-layer 25% drop set
rows = []
for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    t64, b64 = np.array(vc["group_true"]), np.array(dc["group_band"])
    per_unit = np.array([t64[b64 == k].mean() / 64 for k in range(6)])
    rk_global = np.empty(N, int)
    rk_global[np.argsort(-PROD[c])] = np.arange(N)
    gband = np.searchsorted([86, 860, 4301, 21504, 43008], rk_global, side="right")
    drop = np.ones(N, bool)
    for li in range(len(names)):
        sl = np.arange(li * PER_LAYER, (li + 1) * PER_LAYER)
        drop[sl[np.argsort(-PROD[c][sl])[:896]]] = False
    comp = np.bincount(gband[drop], minlength=6)
    add = float((comp * per_unit).sum())
    row = [g for g in ME["grid"] if g["scope"] == "mlp" and abs(g["frac"] - 0.25) < 1e-9 and g["keep_by"] == c][0]
    dl = row["loss"][c] - ME["baseline"][c]
    rows.append([c, " / ".join(str(int(x)) for x in comp), add, dl, dl / add])
table("per-layer keep-25% drop set (64,512 units): additive extrapolation from v3 64-unit per-unit true effects by band "
      "vs measured loss change (v1 0b, MLP-only; different sequences and bf16)",
      ["corpus", "dropped units by global band", "additive extrapolation (nats)", "measured dLoss (nats)", "measured / additive"], rows)

# 3d. layer composition
rows = []
for c in CORP3:
    rk = np.argsort(-PROD[c])
    edges = [0, 86, 860, 4301, 21504, 43008, N]
    for k, (a, bb) in enumerate(zip(edges[:-1], edges[1:])):
        lay = np.bincount(rk[a:bb] // PER_LAYER, minlength=24) / (bb - a)
        top = np.argsort(-lay)[:3]
        rows.append([c, BANDS[k], float(lay[0]), float(lay[23]), float(lay[[0, 1, 22, 23]].sum()),
                     float(1 / (lay ** 2).sum()), ", ".join(f"L{t}:{lay[t]:.2f}" for t in top)])
table("where each production-score band sits (fraction of the band's units per layer; uniform = 0.042, 24 effective layers)",
      ["corpus", "band", "layer 0", "layer 23", "layers 0,1,22,23", "effective number of layers", "three largest"], rows)

rows = []
for c in CORP3:
    dc, vc = D3["corpora"][c], V3[c]
    t, p, b = np.array(vc["group_true"]), np.array(dc["group_pred"]), np.array(dc["group_band"])
    lay = np.stack([np.bincount(np.array(g) // PER_LAYER, minlength=24) for g in dc["groups"]])
    feats = {"units in layers 0,1": lay[:, :2].sum(1), "units in layers 22,23": lay[:, 22:].sum(1),
             "same-layer pairs": (lay * (lay - 1) // 2).sum(1), "mean layer index": (lay * np.arange(24)).sum(1) / 64}
    ok = t > 0
    res = np.full(len(t), np.nan)
    res[ok] = np.log10(t[ok] / p[ok])
    r = [c, int(ok.sum())]
    for name, x in feats.items():
        xd, rd = [], []
        for k in range(6):  # demean within band so only within-band variation is correlated
            m = (b == k) & ok
            xd += list(x[m] - x[m].mean())
            rd += list(res[m] - res[m].mean())
        r.append(spearman(xd, rd))
    rows.append(r)
table("v3 64-unit groups: Spearman between band-demeaned layer composition and band-demeaned log10(true/pred)",
      ["corpus", "groups (true>0)", "units in layers 0,1", "units in layers 22,23", "same-layer pairs", "mean layer index"], rows)

# ===========================================================================
print("\n\n## 4. Granularity the method uses: per-layer top-25% (896 of 3,584 units)")
rows = []
for c in CORP3:
    rk_global = np.empty(N, int)
    rk_global[np.argsort(-PROD[c])] = np.arange(N)
    gband = np.searchsorted([86, 860, 4301, 21504, 43008], rk_global, side="right")
    ratios, kept, margin = [], [], []
    for li in range(len(names)):
        sl = np.arange(li * PER_LAYER, (li + 1) * PER_LAYER)
        s = np.sort(PROD[c][sl])[::-1]
        ratios.append([s[int(.20 * PER_LAYER)] / s[int(.30 * PER_LAYER)], s[int(.125 * PER_LAYER)] / s[int(.625 * PER_LAYER)],
                       s[0] / s[895]])
        o = np.argsort(-PROD[c][sl])
        kept.append(np.bincount(gband[sl][o[:896]], minlength=6))
        margin.append(np.bincount(gband[sl][o[717:1075]], minlength=6))  # within +-5% of the boundary
    ratios, kept, margin = np.array(ratios), np.array(kept).sum(0), np.array(margin).sum(0)
    rows.append([c, float(np.median(ratios[:, 0])), float(ratios[:, 0].min()), float(ratios[:, 0].max()),
                 float(np.median(ratios[:, 1])), float(np.median(ratios[:, 2])),
                 " / ".join(str(int(x)) for x in kept), " / ".join(str(int(x)) for x in margin)])
table("per-layer 25% keep boundary under the production score",
      ["corpus", "score ratio rank 20% / rank 30%, median over layers", "min", "max",
       "ratio median kept unit / median dropped unit", "ratio top unit / last kept unit (median)",
       "kept set (21,504) by global band " + "/".join(BANDS), "units within +-5% of the boundary (8,592) by global band"], rows)

rows = []
for c in CORP3:
    keep = np.zeros(N, bool)
    for li in range(len(names)):
        sl = np.arange(li * PER_LAYER, (li + 1) * PER_LAYER)
        keep[sl[np.argsort(-PROD[c][sl])[:896]]] = True
    per = []
    for s in range(5):
        k2 = np.zeros(N, bool)
        for li in range(len(names)):
            sl = np.arange(li * PER_LAYER, (li + 1) * PER_LAYER)
            k2[sl[np.argsort(-SC[c]["taylor"][s][sl])[:896]]] = True
        per.append(k2)
    jac = np.mean([(per[i] & per[j]).sum() / (per[i] | per[j]).sum() for i in range(5) for j in range(i + 1, 5)])
    rows.append([c, float((SGN[c][keep] < 0).mean()), float((SGN[c][~keep] < 0).mean()),
                 float(PROD[c][keep].sum() / PROD[c].sum()), float(jac)])
table("per-layer top-25% kept set: first-order predicted sign and score mass (predictions only; no truth exists at this size)",
      ["corpus", "frac of kept units with first-order predicted loss change < 0", "same, dropped units",
       "share of total score mass in kept set", "subset-to-subset Jaccard of kept set (256 seq each)"], rows)
