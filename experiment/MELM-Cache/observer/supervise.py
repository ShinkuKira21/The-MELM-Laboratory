"""Owner-scheduled supervisor. The default check performs no model or GPU work."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import selectors
import shutil
import subprocess
import sys
import time

GIB = 2**30
MIB = 2**20
HOST_FLOOR = 36 * GIB
HEADROOM = GIB // 4
GPU_CAP = {"host29": 14 * GIB, "host33": 15 * GIB + GIB // 2}
WALL_SECONDS = 15 * 60
TRACE_LIMIT = 14 * MIB
LOG_LIMIT = MIB
TOTAL_LIMIT = 16 * MIB
SCRATCH_FLOOR = 128 * MIB
SHARD_SUFFIX = "-00001-of-00002.gguf"


def gib(value):
    return round(value / GIB, 3)


def mem_available(path=Path("/proc/meminfo")):
    for line in path.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("MemAvailable missing from procfs")


def swap_counts(path=Path("/proc/vmstat")):
    counts = {}
    for line in path.read_text().splitlines():
        key, value = line.split()
        if key in {"pswpin", "pswpout"}:
            counts[key] = int(value)
    if len(counts) != 2:
        raise ValueError("swap counters missing from procfs")
    return counts


def vram(device):
    return tuple(int((device / f"mem_info_vram_{suffix}").read_text())
                 for suffix in ("used", "total"))


def check(profile, used, total, ram, scratch):
    if not 0 <= used <= total or ram < 0 or scratch < 0:
        raise ValueError("invalid preflight resource sample")
    required = GPU_CAP[profile] + HEADROOM
    failures = []
    if total - used < required:
        failures.append("insufficient free device VRAM")
    if ram < HOST_FLOOR:
        failures.append("insufficient available host RAM")
    if scratch < SCRATCH_FLOOR:
        failures.append("insufficient free scratch")
    return {
        "profile": profile,
        "free_gpu_gib": gib(total - used),
        "required_free_gpu_gib": gib(required),
        "available_host_gib": gib(ram),
        "required_host_gib": gib(HOST_FLOOR),
        "free_scratch_mib": scratch // MIB,
        "required_scratch_mib": SCRATCH_FLOOR // MIB,
        "failures": failures,
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(args):
    model = args.shard1
    if not model.name.endswith(SHARD_SUFFIX):
        raise ValueError("expected the first shard of the reviewed two-shard model")
    shard2 = model.with_name(model.name.removesuffix(SHARD_SUFFIX) + "-00002-of-00002.gguf")
    expected = dict(zip(("shard1", "shard2"), args.shard_sha256, strict=True))
    observed = {key: digest(path) for key, path in (("shard1", model), ("shard2", shard2))}
    if observed != expected:
        raise ValueError("checkpoint digests do not match the approved manifest")
    token_keys = ("short_prompt", "short_decode", "long_prompt", "long_decode")
    libs = {
        name: digest(args.lib_dir / name) for name in
        ("libllama.so", "libggml.so", "libggml-base.so", "libggml-cpu.so", "libggml-hip.so")
    }
    # Compare the runtime against the reviewed manifest before device access.
    if libs != json.loads(args.library_sha256.read_text()):
        raise ValueError("library digests do not match the approved manifest")
    return {
        "checkpoint_snapshot": "85a51187d937d87d799be9a10fa30732ee31432c",
        "runtime_revision": "8f50b1db9a53059029f35bb6ae0084c01cee7b0b",
        "context": 2048, "batch": 128, "microbatch": 64, "sampler": "teacher_forced",
        "flash_attention": True, "kv_types": ["q8_0", "q8_0"],
        "eager_host_mode": True, "expert_cache_bytes": 0,
        "shards_sha256": observed,
        "binary_sha256": digest(args.binary),
        "libraries_sha256": libs,
        "token_streams_sha256": dict(zip(token_keys, map(digest, args.tokens), strict=True)),
        "device_pci_from_sysfs": args.device.resolve().name,
        "environment": {key: args.env.get(key) for key in (
            "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GGML_HIP_DISABLE_GRAPHS",
            "LD_LIBRARY_PATH",
        )},
    }


def smoke(args):
    if not args.exclusive_slot:
        raise ValueError("require an owner-scheduled exclusive GPU slot for run mode")
    if not args.output.parent.is_dir():
        raise ValueError("output parent must exist")
    used, total = vram(args.device)
    result = check(args.profile, used, total, mem_available(), shutil.disk_usage(args.output.parent).free)
    if result["failures"]:
        raise ValueError(", ".join(result["failures"]))
    # Verify files before starting GPU time. Run inside the approved isolated ROCm environment.
    manifest = inputs(args)
    baseline, total = vram(args.device)
    result = check(args.profile, baseline, total, mem_available(), shutil.disk_usage(args.output.parent).free)
    if result["failures"]:
        raise ValueError(", ".join(result["failures"]))
    before_swap = swap_counts()
    args.output.mkdir(mode=0o700)
    trace = args.output / "observations.jsonl"
    log_path = args.output / "runtime.log"
    manifest["preflight"] = result
    manifest["gpu_cap_bytes"] = GPU_CAP[args.profile]
    manifest["headroom_bytes"] = HEADROOM
    manifest["wall_cap_seconds"] = WALL_SECONDS
    manifest["trace_and_report_cap_bytes"] = TOTAL_LIMIT
    manifest["status"] = "incomplete"
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    # Keep the shard basename and sibling layout in the actual runtime mount.
    command = [str(args.binary.resolve()), str(args.shard1.absolute())]
    command += [args.profile, "ROCm0", str(trace), *(str(path) for path in args.tokens)]
    start = time.monotonic()
    peak_increment = 0
    log_bytes = 0
    try:
        with log_path.open("wb") as log, selectors.DefaultSelector() as selector:
            proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=args.env)
            try:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    if time.monotonic() - start >= WALL_SECONDS:
                        raise ValueError("observer wall-clock cap reached")
                    used, _ = vram(args.device)
                    peak_increment = max(peak_increment, used - baseline)
                    if peak_increment > GPU_CAP[args.profile] or total - used < HEADROOM:
                        raise ValueError("observer VRAM cap or headroom breached")
                    if swap_counts() != before_swap:
                        raise ValueError("paging detected during observer run")
                    for key, _ in selector.select(timeout=0.1):
                        block = key.fileobj.read1(65536)
                        if not block:
                            selector.unregister(key.fileobj)
                            continue
                        if log_bytes + len(block) > LOG_LIMIT:
                            raise ValueError("runtime log cap reached")
                        log.write(block)
                        log_bytes += len(block)
                remaining = max(0, WALL_SECONDS - (time.monotonic() - start))
                if proc.wait(timeout=remaining) != 0:
                    raise ValueError("observer stopped; see runtime.log and partial trace")
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                proc.stdout.close()
        manifest["audit"] = audit(trace)
        manifest["status"] = "behavioral_observation_complete"
    finally:
        manifest["sampled_peak_device_increment_bytes"] = peak_increment
        manifest["elapsed_seconds"] = round(time.monotonic() - start, 3)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def audit(path):
    if path.stat().st_size > TRACE_LIMIT:
        raise ValueError("raw trace exceeds cap")
    header = None
    batches, seen, parity, cases = {}, {}, set(), set()
    complete = False
    feature_rows, router_asks = {}, {}
    with path.open() as stream:
        for line in stream:
            event = json.loads(line)
            kind = event["kind"]
            if complete or (header is None and kind != "header"):
                raise ValueError("invalid trace order")
            if kind == "header":
                if header is not None or event["schema"] != "melm-cache.observer.v1":
                    raise ValueError("invalid trace header")
                header = event
            elif kind == "batch":
                key = (event["request"], event["call"])
                if key in batches:
                    raise ValueError("duplicate batch key")
                batches[key] = event
            elif kind in {"native_ids", "mixture_weights"}:
                key = (event["request"], event["call"])
                row_key = (*key, event["layer"], event["row_index"], kind)
                if row_key in seen or key not in batches:
                    raise ValueError("duplicate or unaligned route observation")
                values = event["values"]
                if len(values) != header["top_k"]:
                    raise ValueError("route observation violates top-k")
                if kind == "native_ids" and (
                    any(type(x) is not int or not 0 <= x < header["expert_count"] for x in values)
                    or len(set(values)) != len(values)
                ):
                    raise ValueError("invalid original expert identity")
                if kind == "mixture_weights" and any(
                    type(x) not in {float, int} or not math.isfinite(x) for x in values
                ):
                    raise ValueError("invalid mixture weight")
                seen[row_key] = event["position"]
            elif kind == "node" and event["name"].startswith("ffn_moe_topk-"):
                layer = int(event["name"].removeprefix("ffn_moe_topk-"))
                router_asks[event["request"], event["call"], layer] = event["ask_ns"]
            elif kind == "feature":
                if event["transfer_deadline"] is not None or event["readback_ns"] < event["completed_ns"]:
                    raise ValueError("invalid observer feature timing")
                key = (event["request"], event["call"])
                if key not in batches or event["position"] not in {r["position"] for r in batches[key]["rows"]}:
                    raise ValueError("feature does not align to a batch row")
                feature_key = (event["request"], event["node"], event["position"])
                if feature_key in feature_rows:
                    raise ValueError("duplicate dense feature observation")
                feature_rows[feature_key] = event
            elif kind == "parity" and event.get("routes_and_weights_equal"):
                parity.add(event["prompt_tokens"])
            elif kind == "case_complete":
                cases.add(event["request"])
            elif kind == "complete":
                complete = event["scope"] == "behavioral_observation_only"
    expected = {}
    expected_cases = {f"{mode}-{length}" for length in (17, 129)
                      for mode in ("reference", "repeat", "routes", "features")}
    expected_features = {
        (f"features-{length}", node, pos)
        for length in (17, 129)
        for node in ("ple_embd", "ple_gated_value-1", "l_last-0")
        for pos in (0, *range(length - 1, length + 6))
    }
    if not complete or cases != expected_cases or parity != {17, 129} or set(feature_rows) != expected_features:
        raise ValueError("incomplete observer smoke")
    for request in expected_cases:
        length = int(request.split("-")[1])
        chunks = ([17] if length == 17 else [64, 48, 17]) + [1] * 16
        actual = {call: batch for (case, call), batch in batches.items() if case == request}
        if set(actual) != set(range(len(chunks))):
            raise ValueError("missing or extra batch from the expected smoke schedule")
        position = 0
        for call, size in enumerate(chunks):
            rows = actual[call]["rows"]
            if ([row["position"] for row in rows] != list(range(position, position + size))
                or [index for index, row in enumerate(rows) if row["output"]] != [size - 1]
                or actual[call]["last_layer_rows"] != [size - 1]
                or actual[call]["phase"] != ("prefill" if position < length else "decode")):
                raise ValueError("batch ledger differs from the explicit observer schedule")
            position += size
    for (request, call), event in batches.items():
        if not request.startswith(("routes-", "features-")):
            continue
        for layer in header["routed_layers"]:
            indices = (event["last_layer_rows"] if layer == header["trunk_layers"] - 1
                       else range(len(event["rows"])))
            for index, input_row in enumerate(indices):
                for kind in ("native_ids", "mixture_weights"):
                    expected[request, call, layer, index, kind] = event["rows"][input_row]["position"]
    if not expected or seen != expected:
        raise ValueError("route coverage or token alignment mismatch")
    timing = {}
    for (_, node, _), feature in feature_rows.items():
        target = next((layer for layer in sorted(header["routed_layers"])
                       if node == "ple_embd" or layer >= 1), None)
        ask = router_asks.get((feature["request"], feature["call"], target))
        label = "unobserved"
        if ask is not None:
            label = "before_ask" if feature["readback_ns"] < ask else "at_or_after_ask"
        counts = timing.setdefault(node, {})
        counts[label] = counts.get(label, 0) + 1
    return {
        "requests": len(cases),
        "route_rows": len(seen) // 2,
        "dense_feature_records": len(feature_rows),
        "feature_host_readback_vs_first_target_router_ask": timing,
        "production_transfer_deadlines": "unverified",
    }


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    preflight = modes.add_parser("preflight")
    run = modes.add_parser("run")
    inspect = modes.add_parser("audit")
    inspect.add_argument("trace", type=Path)
    for mode in (preflight, run):
        mode.add_argument("--profile", choices=GPU_CAP, default="host29")
        mode.add_argument("--device", type=Path, required=True, help="PCI device directory in sysfs")
    preflight.add_argument("--scratch", type=Path, required=True)
    run.add_argument("--exclusive-slot", action="store_true")
    run.add_argument("--binary", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--shard1", type=Path, required=True)
    run.add_argument("--shard-sha256", nargs=2, required=True)
    run.add_argument("--lib-dir", type=Path, required=True)
    run.add_argument("--library-sha256", type=Path, required=True)
    run.add_argument("--tokens", type=Path, nargs=4, required=True,
                     help="short prompt, short decode, long prompt and long decode token files")
    args = parser.parse_args()
    try:
        if args.mode == "audit":
            result = audit(args.trace)
        elif args.mode == "preflight":
            used, total = vram(args.device)
            result = check(args.profile, used, total, mem_available(), shutil.disk_usage(args.scratch).free)
        else:
            if os.environ.get("LD_PRELOAD"):
                raise ValueError("LD_PRELOAD is unsupported for the reviewed runtime")
            args.env = os.environ | {"LD_LIBRARY_PATH": (
                str(args.lib_dir.resolve()) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
            ).rstrip(":")}
            result = smoke(args)
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))
    if result.get("failures"):
        sys.exit(1)


if __name__ == "__main__":
    main()
