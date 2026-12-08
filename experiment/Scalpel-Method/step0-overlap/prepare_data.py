#!/usr/bin/env python3
"""Step 0 data preparation: build fixed, disjoint token subsets per corpus.

Reads pinned dataset revisions from config.json, groups documents so that no
group (repository / article / abstract / problem) spans two subsets, packs each
subset into n_seq x seq_len token rows, and writes tensors + manifests under
artifacts/data/ (git-ignored). No model weights are loaded; only the tokenizer.
"""
import argparse
import hashlib
import json
import random
import re
from collections import OrderedDict
from pathlib import Path

import torch
from datasets import load_dataset

from common import HERE, load_config, load_tokenizer

MATH_CONFIGS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus"]
WIKI_HEADING = re.compile(r"^ = [^=].*[^=] = $")


def iter_docs(name, spec):
    """Yield (group_key, doc_id, text) for one corpus."""
    kind = spec["kind"]
    if kind == "code_search_net":
        ds = load_dataset(spec["repo"], spec["config"], split="train", streaming=True, revision=spec["revision"])
        for r in ds:
            yield r["repository_name"], r["func_code_url"], r["whole_func_string"]
    elif kind == "pubmedqa":
        ds = load_dataset(spec["repo"], spec["config"], split="train", streaming=True, revision=spec["revision"])
        for r in ds:
            text = " ".join(r["context"]["contexts"]) + " " + r["long_answer"]
            yield str(r["pubid"]), str(r["pubid"]), text
    elif kind == "hendrycks_math":
        for cfg in MATH_CONFIGS:
            ds = load_dataset(spec["repo"], cfg, split="train", streaming=True, revision=spec["revision"])
            for i, r in enumerate(ds):
                yield f"{cfg}/{i}", f"{cfg}/{i}", r["problem"] + "\n\n" + r["solution"]
    elif kind == "wikitext":
        ds = load_dataset(spec["repo"], spec["config"], split="train", streaming=True, revision=spec["revision"])
        title, buf, n = None, [], 0
        for r in ds:
            line = r["text"]
            if WIKI_HEADING.match(line.rstrip("\n")):
                if title and buf:
                    yield f"{n}:{title}", f"{n}:{title}", "".join(buf)
                    n += 1
                title, buf = line.strip(" =\n"), []
            elif line.strip():
                buf.append(line)
        if title and buf:
            yield f"{n}:{title}", f"{n}:{title}", "".join(buf)
    else:
        raise ValueError(kind)


def build_corpus(name, spec, tok, cfg, out_dir):
    n_seq, seq_len = cfg["n_seq"], cfg["seq_len"]
    subsets = cfg["subsets"]
    need = n_seq * seq_len
    sep = tok("\n\n", add_special_tokens=False)["input_ids"]

    groups = OrderedDict()
    for k, (g, doc_id, text) in enumerate(iter_docs(name, spec)):
        if k >= spec["max_stream_docs"]:
            break
        if len(text) < spec.get("min_chars", 200):
            continue
        docs = groups.setdefault(g, [])
        if len(docs) < spec.get("max_docs_per_group", 1):
            docs.append((doc_id, text))

    keys = list(groups)
    random.Random(cfg["seed"]).shuffle(keys)

    tensors, manifest, ki = {}, {}, 0
    for sub in subsets:
        ids, doc_ids = [], []
        while len(ids) < need:
            if ki >= len(keys):
                raise RuntimeError(f"{name}: ran out of documents while filling '{sub}' "
                                   f"({len(ids)}/{need} tokens); raise max_stream_docs")
            for doc_id, text in groups[keys[ki]]:
                t = tok(text, add_special_tokens=False)["input_ids"][: spec.get("max_doc_tokens", 2048)]
                ids.extend(t + sep)
                doc_ids.append(doc_id)
            ki += 1
        x = torch.tensor(ids[:need], dtype=torch.long).view(n_seq, seq_len)
        tensors[sub] = x
        manifest[sub] = {"sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                         "n_docs": len(doc_ids), "doc_ids": doc_ids}
    torch.save(tensors, out_dir / f"{name}.pt")
    (out_dir / f"{name}.manifest.json").write_text(json.dumps(
        {"corpus": name, "spec": spec, "n_seq": n_seq, "seq_len": seq_len, "seed": cfg["seed"],
         "groups_available": len(keys), "groups_used": ki, "subsets": manifest}, indent=1))
    print(f"{name}: {len(subsets)} subsets x {n_seq}x{seq_len} tokens; groups used {ki}/{len(keys)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    cfg = load_config()
    tok = load_tokenizer(cfg)
    out_dir = HERE / "artifacts" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in cfg["corpora"].items():
        if args.only and name not in args.only.split(","):
            continue
        build_corpus(name, spec, tok, cfg["data"], out_dir)


if __name__ == "__main__":
    main()
