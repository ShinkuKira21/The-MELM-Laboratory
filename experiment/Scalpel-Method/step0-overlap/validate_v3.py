#!/usr/bin/env python3
"""Step 0 v3 group test V2' (08-step0-v3-proposal.md).

Mean-ablates each frozen group from design_v3.json together and records the
mean loss change over the frozen held-out sequences. Primary (64-unit) and
secondary (512-unit, diagnostic) groups. Checkpoints per group. Weights are
never modified. The predictor is read from the design file; nothing is scored.
"""
import argparse
import hashlib
import json

import torch

import common as C
from design_v3 import V3_FILES, load_v3, mlp_names, v3_inputs, v3_roots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg, v3c = C.load_config(), load_v3()
    gt = v3c["group_test"]
    run = cfg["run"]
    C.set_determinism(run["seed"])
    C.guard_device(cfg)
    dev, fbs = "cuda", run["forward_batch_size"]
    model = C.load_model(cfg, dev)
    sites = C.find_sites(model)
    fp = C.weight_fingerprint(model)
    v1, v2, root = v3_roots(args.smoke)
    C.check_freeze(cfg, root, args.smoke, fp, V3_FILES, v3_inputs(cfg, v1, root))
    D = json.loads((root / "design_v3.json").read_text())
    data = C.load_data(cfg, args.smoke)
    means = torch.load(v1 / "ref_means.pt")
    names = mlp_names(v1)
    index = [(n, u) for n in names for u in range(sites[n][2])]
    assert len(index) == D["n_mlp_units"]
    C.log_event(root, stage="validate_v3", event="start")

    part_path = root / "validation_v3.partial.json"
    part = json.loads(part_path.read_text()) if part_path.exists() else {}

    def ablate(sub, base, gr):
        keep = {}
        for j in gr:
            n, u = index[j]
            keep.setdefault(n, torch.ones(sites[n][2], dtype=torch.bool))[u] = False
        m = C.Masker(sites, means, keep)
        try:
            return (C.eval_seq_losses(model, sub, fbs, dev) - base).mean().item()
        finally:
            m.close()

    idx = D["seq_indices"]
    for c, dc in D["corpora"].items():
        sub = data[c][D["seq_subset"]][idx[0]:idx[-1] + 1]
        assert hashlib.sha256(sub.contiguous().numpy().tobytes()).hexdigest() == dc["seq_tokens_sha256"], "sequence mismatch"
        pc = part.setdefault(c, {"group_true": [], "secondary_true": []})
        if "base_seq" not in pc:
            pc["base_seq"] = C.eval_seq_losses(model, sub, fbs, dev).tolist()
            C.atomic_json(part, part_path)
        base = torch.tensor(pc["base_seq"])
        for gr in dc["groups"][len(pc["group_true"]):]:
            pc["group_true"].append(ablate(sub, base, gr))
            C.atomic_json(part, part_path)
        for gr in dc["secondary_groups"][len(pc["secondary_true"]):]:
            pc["secondary_true"].append(ablate(sub, base, gr))
            C.atomic_json(part, part_path)
        C.log_event(root, stage="validate_v3", event="corpus_done", corpus=c)

    assert C.weight_fingerprint(model) == fp, "weights changed"
    C.atomic_json(part, root / "validation_v3.json")
    C.atomic_json({"weights_sha256": fp, "torch": torch.__version__, "config_v3": v3c,
                   "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30}, root / "run_meta.validate_v3.json")
    C.log_event(root, stage="validate_v3", event="done")


if __name__ == "__main__":
    main()
