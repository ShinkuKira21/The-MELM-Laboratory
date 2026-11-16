"""Worker B, post-hoc CPU analysis of EXISTING Step 0 artifacts (no GPU, no model forward).
Reads only artifacts/run/scores/*.pt (score_* and .shuf), artifacts/run_v2/validation_v2.json,
artifacts/run_v3/validation_v3.json + design_v3.json. Reads no token data, so no eval sequence
(in particular none of the reserved eval[152:256]) is touched.
Everything here is POST HOC and descriptive; nothing is a gate.
Run via stdin in the ROCm container (CPU only) from /workspace/Scalpel-Method/step0-overlap;
prints one JSON document to stdout.
"""
import json, math, torch
from pathlib import Path
A = Path("artifacts")
C = ["python", "javascript", "biomed", "maths", "wiki"]
FAR = [("python", "biomed"), ("python", "maths"), ("biomed", "maths")]
HID, NL = 1024, 24
BYTES_PER_NEURON_BF16 = 3 * HID * 2  # gate row + up row + down column

def load(c, s):
    return torch.load(A / "run/scores" / f"{c}.{s}.pt", weights_only=False)

mlp_sites = [f"model.layers.{i}.mlp.down_proj" for i in range(NL)]
def mlp_mat(d, key):  # [24, 3584]
    return torch.stack([d[s][key].float() for s in mlp_sites])

raw = {c: {s: load(c, s) for s in [f"score_{i}" for i in range(5)] + ["score_0.shuf", "score_1.shuf"]} for c in C}
def mean_over(c, subsets, key):
    return torch.stack([mlp_mat(raw[c][s], key) for s in subsets]).mean(0)
REAL = [f"score_{i}" for i in range(5)]
out = {"label": "post hoc, descriptive, CPU only"}

def topk_mask(M, f):
    k = int(round(M.shape[1] * f)); idx = M.topk(k, dim=1).indices
    m = torch.zeros_like(M, dtype=torch.bool); m.scatter_(1, idx, True); return m
def jac(a, b): return ((a & b).sum() / (a | b).sum()).item()
def jac_layer(a, b): return ((a & b).sum(1).float() / (a | b).sum(1).float())

for key in ["act", "taylor"]:
    R = {}
    P = {c: mean_over(c, REAL, key) for c in C}
    # (1) DSI at 25% from split halves (score_0+1 vs score_2+3) -- simple, no bootstrap
    h1 = {c: topk_mask(mean_over(c, ["score_0", "score_1"], key), .25) for c in C}
    h2 = {c: topk_mask(mean_over(c, ["score_2", "score_3"], key), .25) for c in C}
    Jw = {c: jac(h1[c], h2[c]) for c in C}
    dsi = {}
    for a, b in FAR + [("python", "javascript")]:
        jx = (jac(h1[a], h2[b]) + jac(h2[a], h1[b])) / 2
        dsi[f"{a}-{b}"] = 1 - jx / math.sqrt(Jw[a] * Jw[b])
    R["J_within_halves_25"] = Jw; R["DSI_halves_25"] = dsi
    # per-layer DSI (far pairs mean) -- where does specificity sit?
    pl = []
    for a, b in FAR:
        jw_a = jac_layer(h1[a], h2[a]); jw_b = jac_layer(h1[b], h2[b])
        jx = (jac_layer(h1[a], h2[b]) + jac_layer(h2[a], h1[b])) / 2
        pl.append(1 - jx / (jw_a * jw_b).sqrt())
    R["per_layer_far_DSI_25"] = [round(x, 3) for x in torch.stack(pl).mean(0).tolist()]
    # (2) real vs shuffled same units (C1 analogue), overall and per layer
    c1, c1l = {}, {}
    for c in C:
        sh = topk_mask(mean_over(c, ["score_0.shuf", "score_1.shuf"], key), .25)
        re = topk_mask(mean_over(c, ["score_0", "score_1"], key), .25)
        c1[c] = jac(re, sh) / Jw[c]
        c1l[c] = [round(x, 2) for x in (jac_layer(re, sh) / jac_layer(h1[c], h2[c])).tolist()]
    R["C1_ratio_real_vs_shuf_over_within_25"] = c1; R["C1_ratio_per_layer"] = c1l
    # (3) domain-exclusive units: top-25% (in layer) for c, below layer median for every other corpus
    Q = {c: topk_mask(P[c], .25) for c in C}; Hm = {c: topk_mask(P[c], .5) for c in C}
    excl = {}
    for c in C:
        e = Q[c].clone()
        for o in C:
            if o != c: e &= ~Hm[o]
        # split-half stability of the exclusive set
        def ex(hs):
            QQ = {x: topk_mask(mean_over(x, hs, key), .25) for x in C}
            HH = {x: topk_mask(mean_over(x, hs, key), .5) for x in C}
            z = QQ[c].clone()
            for o in C:
                if o != c: z &= ~HH[o]
            return z
        e1, e2 = ex(["score_0", "score_1"]), ex(["score_2", "score_3"])
        n = int(e.sum())
        excl[c] = {"units": n, "frac_of_mlp": n / e.numel(), "MiB_bf16": n * BYTES_PER_NEURON_BF16 / 2**20,
                   "per_layer": e.sum(1).tolist(), "split_half_jaccard": jac(e1, e2),
                   "split_half_sizes": [int(e1.sum()), int(e2.sum())]}
    # exclusivity without javascript in the 'others' (python and javascript share code vocabulary)
    R["exclusive_top25_below_median_elsewhere"] = excl
    # (4) score mass per layer, share of corpus total; cross-corpus spread
    mass = {c: (P[c].sum(1) / P[c].sum()).tolist() for c in C}
    R["layer_mass_share"] = {c: [round(x, 4) for x in v] for c, v in mass.items()}
    M = torch.tensor([mass[c] for c in C]); R["layer_mass_max_over_min_ratio"] = [round(x, 2) for x in (M.max(0).values / M.min(0).values).tolist()]
    out[key] = R

# (5) noise for power: v2 per-unit per-sequence true effects
v2 = json.load(open(A / "run_v2/validation_v2.json"))
pw = {}
for c in ["wiki", "python"]:
    T = torch.tensor(v2[c]["unit_true_seq"], dtype=torch.float64)  # [units, seq]?
    if T.shape[0] < T.shape[1]: pass
    mu, sd = T.mean(1), T.std(1)
    band = torch.tensor(v2[c]["unit_band"])
    pw[c] = {"shape": list(T.shape), "per_band_median_mean": [], "per_band_median_cv_seq": []}
    for b in range(6):
        m = band == b
        pw[c]["per_band_median_mean"].append(mu[m].median().item())
        pw[c]["per_band_median_cv_seq"].append((sd[m] / mu[m].abs().clamp_min(1e-12)).median().item())
out["v2_unit_seq_noise"] = pw
v3 = json.load(open(A / "run_v3/validation_v3.json"))
out["v3_keys"] = {c: list(v3[c].keys()) for c in v3 if isinstance(v3[c], dict)}
# v3 within-band log-spread of true group effects (positive only)
ws = {}
for c in ["wiki", "python", "biomed"]:
    g = torch.tensor(v3[c]["group_true"], dtype=torch.float64)
    bands = []
    for b in range(6):
        x = g[b * 8:(b + 1) * 8]; xp = x[x > 0]
        bands.append({"median": x.median().item(), "sd_log10_pos": xp.log10().std().item() if len(xp) > 1 else None,
                      "n_neg": int((x <= 0).sum())})
    ws[c] = bands
out["v3_within_band"] = ws
print(json.dumps(out, indent=1))
