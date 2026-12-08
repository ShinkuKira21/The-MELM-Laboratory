#!/usr/bin/env python3
"""Download the pinned model snapshot into the container's Hugging Face cache
and record file sizes + sha256 under artifacts/ (git-ignored). Read-only use."""
import hashlib
import json
import os

from huggingface_hub import snapshot_download

from common import HERE, load_config


def sha256(path, buf=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(buf):
            h.update(chunk)
    return h.hexdigest()


def main():
    m = load_config()["model"]
    path = snapshot_download(m["repo"], revision=m["revision"])
    files = {}
    for root, _, names in os.walk(path):
        for n in sorted(names):
            p = os.path.join(root, n)
            files[os.path.relpath(p, path)] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
    out = HERE / "artifacts" / "model_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"repo": m["repo"], "revision": m["revision"], "path": path, "files": files}, indent=1))
    print("snapshot:", path)
    for k, v in files.items():
        print(f"  {v['bytes']:>12}  {k}")
    print(open(os.path.join(path, "config.json")).read())


if __name__ == "__main__":
    main()
