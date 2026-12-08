"""Shared helpers for the Step 0 domain-overlap protocol.

Nothing here changes model weights: every parameter has requires_grad=False,
gradients are taken only with respect to activations, and ablation is done at
runtime with forward hooks.
"""
import hashlib
import json
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def load_config():
    return json.loads((HERE / "config.json").read_text())


# ----------------------------------------------------------------------------
# Crash safety and freezing. The container has been killed (exit 137) before, so
# every result file is written to a temporary name, synced, then renamed: a file
# that exists is always complete. The first measurement script to run writes
# freeze.json; every later invocation must match it or it refuses to run.
# ----------------------------------------------------------------------------
FROZEN_FILES = ("config.json", "common.py", "score.py", "mask_eval.py")
FREEZE_MISMATCH_EXIT = 3


def _replace_synced(tmp, path):
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    _replace_synced(tmp, path)


def atomic_json(obj, path):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    _replace_synced(tmp, path)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_state(cfg, smoke=False, extra_files=(), extra_inputs=()):
    """Everything the measurement depends on: code, config (datasets, seeds,
    thresholds), token tensors, model files and installed package versions.
    extra_files: more source files (relative to HERE); extra_inputs: absolute
    paths of earlier-run artifacts a later protocol version consumes."""
    from importlib import metadata
    pk = sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()})
    st = {"files": {f: _sha(HERE / f) for f in (*FROZEN_FILES, *extra_files)},
          "inputs": {str(Path(p).relative_to(HERE)): _sha(p) for p in extra_inputs},
          "packages_sha256": hashlib.sha256("\n".join(pk).encode()).hexdigest(),
          "packages": pk,
          "model_manifest_sha256": _sha(HERE / "artifacts" / "model_manifest.json")}
    if not smoke:
        st["data"] = {c: _sha(HERE / "artifacts" / "data" / f"{c}.pt") for c in cfg["corpora"]}
    return st


def check_freeze(cfg, root, smoke=False, weights_sha256=None, extra_files=(), extra_inputs=()):
    """Create freeze.json on first use; afterwards abort on any difference."""
    import sys
    now = freeze_state(cfg, smoke, extra_files, extra_inputs)
    now["weights_sha256"] = weights_sha256
    p = root / "freeze.json"
    if not p.exists():
        atomic_json(now, p)
        return now
    old = json.loads(p.read_text())
    diff = [k for k in now if k != "packages" and now[k] != old.get(k)]
    if diff:
        print(f"FREEZE MISMATCH in {diff}: inputs changed since the run started. Refusing to continue.",
              file=sys.stderr, flush=True)
        sys.exit(FREEZE_MISMATCH_EXIT)
    return old


def log_event(root, **kw):
    """Append one timestamped line to progress.jsonl (flushed and synced)."""
    import time
    kw["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with open(root / "progress.jsonl", "a") as f:
        f.write(json.dumps(kw) + "\n")
        f.flush()
        os.fsync(f.fileno())


def snapshot_path(cfg):
    from huggingface_hub import snapshot_download
    m = cfg["model"]
    return snapshot_download(m["repo"], revision=m["revision"], local_files_only=True)


def load_tokenizer(cfg):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snapshot_path(cfg))


def load_model(cfg, device, dtype=torch.float32):
    """Load the pinned checkpoint, frozen, in eval mode."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(snapshot_path(cfg), dtype=dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)


def weight_fingerprint(model):
    """sha256 over all parameters (CPU bytes); used to prove weights are unchanged."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().to("cpu", torch.float32).numpy().tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Units: MLP neurons (inputs of mlp.down_proj) and attention heads (inputs of
# self_attn.o_proj, split into n_heads equal slices).
# ----------------------------------------------------------------------------
def find_sites(model):
    """Return ordered dict name -> (module, kind, n_units, group) for text decoder layers."""
    # Qwen3.5 text decoder is hybrid: every 4th layer is full attention
    # (self_attn.o_proj, num_attention_heads heads), the rest are gated linear
    # attention (linear_attn.out_proj, linear_num_value_heads heads). In both, the
    # projection input is the per-head outputs laid out contiguously.
    c = getattr(model.config, "text_config", None) or model.config
    n_heads = c.num_attention_heads
    n_lin = getattr(c, "linear_num_value_heads", None)
    sites = {}
    for name, mod in model.named_modules():
        if "vis" in name.lower():  # skip any vision tower
            continue
        if name.endswith("mlp.down_proj"):
            sites[name] = (mod, "mlp", mod.in_features, 1)
        elif name.endswith("self_attn.o_proj"):
            sites[name] = (mod, "head", n_heads, mod.in_features // n_heads)
        elif name.endswith("linear_attn.out_proj"):
            sites[name] = (mod, "lhead", n_lin, mod.in_features // n_lin)
    if not sites:
        raise RuntimeError("no mlp.down_proj / self_attn.o_proj modules found")
    return sites


def unit_view(x, kind, n_units, group):
    """[B,T,F] -> per-unit tensor [B,T,U] summed over each unit's features."""
    if kind == "mlp":
        return x
    return x.view(*x.shape[:-1], n_units, group).sum(-1)


class Recorder:
    """Captures site inputs (activations) and keeps their gradients."""

    def __init__(self, sites, retain_grad=True):
        self.sites, self.acts, self.handles = sites, {}, []
        for name, (mod, *_r) in sites.items():
            self.handles.append(mod.register_forward_pre_hook(self._hook(name, retain_grad)))

    def _hook(self, name, retain_grad):
        def fn(_mod, args):
            x = args[0]
            if retain_grad and x.requires_grad:
                x.retain_grad()
            self.acts[name] = x
        return fn

    def close(self):
        for h in self.handles:
            h.remove()


class Masker:
    """Runtime mean-ablation: replaces masked units' activations by a fixed mean.

    keep[name] is a bool vector over units (True = keep). Weights are untouched.
    """

    def __init__(self, sites, means, keep):
        self.handles = []
        for name, (mod, kind, n_units, group) in sites.items():
            if name not in keep:
                continue
            k = keep[name].repeat_interleave(group) if group > 1 else keep[name]
            self.handles.append(mod.register_forward_pre_hook(self._hook(k, means[name])))

    @staticmethod
    def _hook(k, mean):
        def fn(_mod, args):
            x = args[0]
            return (torch.where(k.to(x.device), x, mean.to(x.device, x.dtype)),) + tuple(args[1:])
        return fn

    def close(self):
        for h in self.handles:
            h.remove()


def seq_losses(model, ids):
    """Per-sequence mean next-token cross-entropy, [B]. ids: [B,T] on model device."""
    emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    logits = model(inputs_embeds=emb).logits.float()
    ce = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none")
    return ce.view(ids.shape[0], -1).mean(1)


@torch.no_grad()
def eval_loss(model, data, batch_size, device, amp=False):
    """Mean per-sequence loss over a [N,T] token tensor (forward only).
    amp=True runs the forward in bf16 autocast (about 2x faster; used only where
    effects are large, never for single-unit ablation)."""
    tot, n = 0.0, 0
    for i in range(0, data.shape[0], batch_size):
        ids = data[i:i + batch_size].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(input_ids=ids).logits.float()
        ce = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none")
        tot += ce.view(ids.shape[0], -1).mean(1).sum().item()
        n += ids.shape[0]
    return tot / n


@torch.no_grad()
def eval_seq_losses(model, data, batch_size, device, amp=False):
    """Per-sequence loss over a [N,T] token tensor, returned as a CPU tensor [N]."""
    out = []
    for i in range(0, data.shape[0], batch_size):
        ids = data[i:i + batch_size].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(input_ids=ids).logits.float()
        ce = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="none")
        out.append(ce.view(ids.shape[0], -1).mean(1).cpu())
    return torch.cat(out)


@torch.no_grad()
def site_means(model, sites, data, batch_size, device):
    """Mean activation per site feature over all tokens of `data` ([N,T])."""
    rec = Recorder(sites, retain_grad=False)
    sums, n = {}, 0
    for i in range(0, data.shape[0], batch_size):
        ids = data[i:i + batch_size].to(device)
        model(input_ids=ids)
        for name, x in rec.acts.items():
            s = x.float().sum((0, 1)).double().cpu()
            sums[name] = sums.get(name, 0) + s
        n += ids.shape[0] * ids.shape[1]
    rec.close()
    return {k: (v / n).float() for k, v in sums.items()}


def score_batch(model, sites, means, ids):
    """One forward+backward. Returns {site: s} with s[B,U] = sum_t (a - mean) * dL/da,
    the first-order estimate of -(loss change) per sequence if the unit were
    mean-ablated, plus the per-sequence losses. No parameter receives a gradient."""
    rec = Recorder(sites)
    try:  # always remove hooks and drop the graph, even on out-of-memory
        losses = seq_losses(model, ids)
        losses.sum().backward()
        out, act = {}, {}
        for name, (mod, kind, n_units, group) in sites.items():
            x = rec.acts[name]
            dev = x.detach().float() - means[name].to(x.device)
            out[name] = unit_view(dev * x.grad.float(), kind, n_units, group).sum(1).cpu()
            colnorm = mod.weight.detach().float().norm(dim=0)
            act[name] = unit_view(dev.abs() * colnorm, kind, n_units, group).mean(1).cpu()
    finally:
        rec.close()
        rec.acts.clear()
    return out, losses.detach().cpu(), act


def accumulate_scores(model, sites, means, data, batch_size, device):
    """Aggregate per-unit scores over a [N,T] subset.
    taylor = mean_seq |s|  (primary)   fisher = mean_seq s^2   signed = mean_seq s
    act    = mean |a - mean| * ||down/o_proj column||  (gradient-free robustness score)
    """
    agg, n = {}, 0
    for i in range(0, data.shape[0], batch_size):
        s, _, act = score_batch(model, sites, means, data[i:i + batch_size].to(device))
        for name, v in s.items():
            a = agg.setdefault(name, {"taylor": 0, "fisher": 0, "signed": 0, "act": 0})
            a["taylor"] = a["taylor"] + v.abs().sum(0).double()
            a["fisher"] = a["fisher"] + (v ** 2).sum(0).double()
            a["signed"] = a["signed"] + v.sum(0).double()
            a["act"] = a["act"] + act[name].sum(0).double()
        n += min(batch_size, data.shape[0] - i)
    return {name: {k: (v / n).float() for k, v in a.items()} for name, a in agg.items()}


def load_data(cfg, smoke=False):
    """corpus -> {subset: LongTensor[N,T]}. smoke=True returns small random-token
    data (no domain content) so the pipeline can be exercised without measuring anything."""
    if smoke:
        g = torch.Generator().manual_seed(0)
        return {c: {s: torch.randint(1000, 20000, (8, 64), generator=g) for s in cfg["data"]["subsets"]}
                for c in cfg["corpora"]}
    return {c: torch.load(HERE / "artifacts" / "data" / f"{c}.pt") for c in cfg["corpora"]}


def out_root(smoke=False):
    p = HERE / "artifacts" / ("smoke" if smoke else "run")
    p.mkdir(parents=True, exist_ok=True)
    return p


def pooled_ref_means(model, sites, data, batch_size, device):
    """Mean activation over the pooled 'ref' subsets of all corpora (equal weight)."""
    ms = [site_means(model, sites, d["ref"], batch_size, device) for d in data.values()]
    return {k: torch.stack([m[k] for m in ms]).mean(0) for k in ms[0]}


def guard_device(cfg):
    """Abort unless device 0 is the >=15 GiB discrete card; apply the VRAM cap."""
    assert torch.cuda.is_available(), "no ROCm/HIP device visible"
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    assert total >= cfg["run"]["min_device_gib"], f"device 0 has {total:.1f} GiB; wrong GPU?"
    torch.cuda.set_per_process_memory_fraction(min(1.0, cfg["run"]["vram_cap_gib"] / total), 0)
    return total


def shuffle_tokens(data, seed):
    """Vocabulary control: permute token order within every row."""
    g = torch.Generator().manual_seed(seed)
    return torch.stack([row[torch.randperm(row.shape[0], generator=g)] for row in data])


def topk_keep(score, frac):
    """Bool vector keeping the top `frac` of units within one site."""
    k = max(1, int(round(score.numel() * frac)))
    keep = torch.zeros(score.numel(), dtype=torch.bool)
    keep[score.topk(k).indices] = True
    return keep


def jaccard(a, b):
    return (a & b).sum().item() / max(1, (a | b).sum().item())


def set_determinism(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)  # strict mode can error on ROCm


def vram_used_sysfs(min_total_gib=15.0):
    """Driver-level VRAM in use (bytes) for the discrete card, independent of torch."""
    for d in sorted(Path("/sys/class/drm").glob("card[0-9]/device")):
        try:
            if int((d / "mem_info_vram_total").read_text()) >= min_total_gib * 2 ** 30:
                return int((d / "mem_info_vram_used").read_text())
        except OSError:
            continue
    return None
