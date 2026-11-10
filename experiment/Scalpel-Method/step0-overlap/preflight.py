#!/usr/bin/env python3
"""Step 0 preflight. Checks the environment only; it does not measure domain overlap.

1. versions + pip freeze            5. Masker (runtime ablation) sanity
2. device identity + VRAM cap       6. memory + timing at the planned batch shape
3. model load + unit inventory      7. weights unchanged (fingerprint before/after)
4. GPU-vs-CPU gradient agreement, GPU repeat determinism

Per-unit scores computed here are compared and discarded, never saved.
Writes artifacts/preflight/preflight.json (git-ignored).
"""
import json
import platform
import subprocess
import sys
import time

import torch

import common as C


def spearman(a, b):
    ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


def flat(scores):
    return torch.cat([scores[k].flatten() for k in sorted(scores)])


def main():
    cfg = C.load_config()
    run = cfg["run"]
    out = C.HERE / "artifacts" / "preflight"
    out.mkdir(parents=True, exist_ok=True)
    R = {"blockers": []}

    # 1. versions
    import datasets, transformers, numpy, huggingface_hub
    R["versions"] = {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "datasets": datasets.__version__,
                     "numpy": numpy.__version__, "huggingface_hub": huggingface_hub.__version__,
                     "hip": getattr(torch.version, "hip", None)}
    (out / "pip_freeze.txt").write_text(subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)

    # 2. device
    C.set_determinism(run["seed"])
    total = C.guard_device(cfg)
    R["device"] = {"name": torch.cuda.get_device_name(0), "count": torch.cuda.device_count(),
                   "total_gib": round(total, 2), "cap_gib": run["vram_cap_gib"],
                   "sysfs_used_before_gib": round((C.vram_used_sysfs() or 0) / 2 ** 30, 2)}

    # 3. model
    t = time.time()
    model = C.load_model(cfg, "cpu")
    sites = C.find_sites(model)
    fp_before = C.weight_fingerprint(model)
    kinds = {}
    for name, (_m, kind, n, g) in sites.items():
        k = kinds.setdefault(kind, {"sites": 0, "units": 0, "units_per_site": n, "features_per_unit": g})
        k["sites"] += 1
        k["units"] += n
    R["model"] = {"class": type(model).__name__, "load_s": round(time.time() - t, 1),
                  "params": sum(p.numel() for p in model.parameters()),
                  "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
                  "units": kinds, "fingerprint_before": fp_before}

    # data: real token subsets if prepared, else random tokens (flagged)
    try:
        data = C.load_data(cfg)
        R["data"] = "prepared"
    except FileNotFoundError:
        data = C.load_data(cfg, smoke=True)
        R["data"] = "random-tokens"
        R["blockers"].append("prepared data not found; preflight used random tokens")
    probe = next(iter(data.values()))["ref"]

    # 4. gradient agreement CPU vs GPU on one small batch
    ids = probe[:2, :128]
    means_cpu = C.site_means(model, sites, ids, 2, "cpu")
    s_cpu, l_cpu, _ = C.score_batch(model, sites, means_cpu, ids)
    model.to("cuda")
    means_gpu = {k: v for k, v in C.site_means(model, sites, ids, 2, "cuda").items()}
    s_gpu, l_gpu, _ = C.score_batch(model, sites, means_cpu, ids.cuda())
    s_gpu2, _, _ = C.score_batch(model, sites, means_cpu, ids.cuda())
    a, b, b2 = flat(s_cpu), flat(s_gpu), flat(s_gpu2)
    keep_a = C.topk_keep(a.abs().sum(0) if a.dim() > 1 else a.abs(), 0.25)
    keep_b = C.topk_keep(b.abs(), 0.25)
    keep_b2 = C.topk_keep(b2.abs(), 0.25)
    R["gradient_agreement"] = {
        "loss_cpu": l_cpu.tolist(), "loss_gpu": l_gpu.tolist(),
        "loss_max_abs_diff": (l_cpu - l_gpu).abs().max().item(),
        "score_pearson": torch.corrcoef(torch.stack([a.double(), b.double()]))[0, 1].item(),
        "score_spearman": spearman(a, b),
        "score_rel_l2_err": ((a - b).norm() / a.norm()).item(),
        "top25_jaccard_cpu_gpu": C.jaccard(keep_a, keep_b),
        "means_max_abs_diff": max((means_cpu[k] - means_gpu[k]).abs().max().item() for k in means_cpu),
        "gpu_repeat_max_abs_diff": (b - b2).abs().max().item(),
        "gpu_repeat_top25_jaccard": C.jaccard(keep_b, keep_b2)}
    g = R["gradient_agreement"]
    if g["score_spearman"] < 0.99 or g["top25_jaccard_cpu_gpu"] < 0.95:
        R["blockers"].append("GPU and CPU gradients disagree beyond tolerance")
    if g["gpu_repeat_top25_jaccard"] < cfg["criteria"]["rerun_min_jaccard"]:
        R["blockers"].append("GPU repeat is not reproducible within tolerance")

    # 5. masker sanity (runtime only)
    small = probe[:4]
    base = C.eval_loss(model, small, 4, "cuda")
    means = C.site_means(model, sites, small, 4, "cuda")
    keep_all = {n: torch.ones(s[2], dtype=torch.bool) for n, s in sites.items()}
    keep_none = {n: torch.zeros(s[2], dtype=torch.bool) for n, s in sites.items()}
    m = C.Masker(sites, means, keep_all); l_all = C.eval_loss(model, small, 4, "cuda"); m.close()
    m = C.Masker(sites, means, keep_none); l_none = C.eval_loss(model, small, 4, "cuda"); m.close()
    R["masker"] = {"loss_unmasked": base, "loss_keep_all": l_all, "loss_keep_none": l_none}
    if abs(base - l_all) > 1e-4 or not l_none > base:
        R["blockers"].append("runtime masking sanity check failed")

    # 6. memory + timing at planned shape
    # (scores are per sequence, so batch size affects speed and memory, not results)
    R["perf"] = {}
    for bs in (1, 2, 4):
        p = {"seq_len": probe.shape[1]}
        for mode in ("score", "forward"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                torch.cuda.synchronize(); t = time.time()
                for _ in range(3):
                    if mode == "score":
                        C.score_batch(model, sites, means, probe[:bs].cuda())
                    else:
                        C.eval_loss(model, probe[:bs], bs, "cuda")
                torch.cuda.synchronize()
                p[f"{mode}_s_per_seq"] = round((time.time() - t) / 3 / bs, 3)
                p[f"{mode}_peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
                p[f"{mode}_peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
                p[f"{mode}_sysfs_used_gib"] = round((C.vram_used_sysfs() or 0) / 2 ** 30, 2)
            except torch.OutOfMemoryError:
                p[f"{mode}_oom_at_cap"] = True
        R["perf"][f"batch_{bs}"] = p
    if all("score_oom_at_cap" in p for p in R["perf"].values()):
        R["blockers"].append("scoring does not fit under the VRAM cap at any batch size")

    # 7. weights unchanged
    fp_after = C.weight_fingerprint(model)
    R["model"]["fingerprint_after"] = fp_after
    R["model"]["weights_unchanged"] = fp_after == fp_before
    if fp_after != fp_before:
        R["blockers"].append("weight fingerprint changed during preflight")

    (out / "preflight.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
