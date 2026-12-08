#!/usr/bin/env python3
"""Preflight helper: time and memory for candidate run shapes under the VRAM cap.

Measures speed/memory only. Scores are compared between precisions and then
discarded. Writes artifacts/preflight/perf_probe.json (git-ignored).
"""
import gc
import json
import time

import torch

import common as C


def spearman(a, b):
    ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


def main():
    cfg = C.load_config()
    C.set_determinism(cfg["run"]["seed"])
    C.guard_device(cfg)
    model = C.load_model(cfg, "cuda")
    sites = C.find_sites(model)
    data = C.load_data(cfg)
    probe = data["wiki"]["ref"]
    means = C.site_means(model, sites, probe[:4, :256], 4, "cuda")
    res, ref_scores = [], {}

    def trial(mode, bs, T, amp):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ids = probe[:bs, :T]
        r = {"mode": mode, "batch": bs, "seq_len": T, "amp_bf16": amp}
        try:
            torch.cuda.synchronize(); t = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                for _ in range(2):
                    if mode == "score":
                        s, _, _ = C.score_batch(model, sites, means, ids.cuda())
                    else:
                        C.eval_loss(model, ids, bs, "cuda")
            torch.cuda.synchronize()
            r["s_per_seq"] = round((time.time() - t) / 2 / bs, 3)
            r["s_per_1k_tokens"] = round((time.time() - t) / 2 / bs / T * 1000, 3)
            r["peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            if mode == "score":
                v = torch.cat([s[k][0] for k in sorted(s)])  # first sequence only
                key = T
                if not amp:
                    ref_scores.setdefault(key, v)
                elif key in ref_scores:
                    r["spearman_vs_fp32"] = round(spearman(ref_scores[key], v), 5)
                    keep_a, keep_b = C.topk_keep(ref_scores[key].abs(), 0.25), C.topk_keep(v.abs(), 0.25)
                    r["top25_jaccard_vs_fp32"] = round(C.jaccard(keep_a, keep_b), 4)
        except torch.OutOfMemoryError:
            r["oom_at_cap"] = True
        res.append(r)
        print(r, flush=True)

    for T in (512, 256):
        for amp in (False, True):
            for bs in (1, 2, 4):
                trial("score", bs, T, amp)
    for T in (512, 256):
        for amp in (False, True):
            for bs in (4, 8, 16):
                trial("forward", bs, T, amp)
    out = C.HERE / "artifacts" / "preflight"
    (out / "perf_probe.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
