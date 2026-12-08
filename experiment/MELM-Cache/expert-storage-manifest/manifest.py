"""Derive original Qwen4 expert file ranges from pinned GGUF/GGML metadata."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

REVISION = "8f50b1db9a53059029f35bb6ae0084c01cee7b0b"
SNAPSHOT = "85a51187d937d87d799be9a10fa30732ee31432c"
PACKET_SHA = "1b0749489ef5397ba71d6a82fde0c1fb980fb897a9a1c2fb4658d517bcdedba5"
BANK = re.compile(r"blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.(weight|scale|input_scale)")
EXPERT_LIKE = re.compile(r"blk\.(\d+)\.ffn_.*_exps")
ROUTER = "ffn_gate_inp"
SHARED_EXP = ("ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")
GLOBAL = {"token_embd.weight", "per_layer_token_embd.weight", "output.weight"}
# Independent expectations from ggml-common.h block structs and ggml.c type traits.
ROUTED_QUANTS = {"iq3_xxs": (256, 98), "iq3_s": (256, 110),
                 "iq4_xs": (256, 136), "q4_K": (256, 144)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass
class Shard:
    index: int
    version: int
    size: int
    alignment: int
    data_start: int
    highest_read_end: int
    metadata_bytes_read: int
    kv: dict
    tensors: list


@dataclass(frozen=True)
class Tensor:
    shard: int
    name: str
    relative_offset: int
    length: int
    ggml_length: int
    type_id: int
    quant: str
    block_elements: int
    block_bytes: int
    contiguous: bool
    ne: tuple
    nb: tuple

    def offset(self, shards):
        return shards[self.shard].data_start + self.relative_offset

    def ref(self, shards, relative=0, length=None):
        shard = shards[self.shard]
        start = self.offset(shards) + relative
        length = self.length if length is None else length
        require(relative >= 0 and length > 0 and relative + length <= self.length,
                f"slice exceeds tensor: {self.name}")
        return {"tensor": self.name, "shard": self.shard, "offset_bytes": start,
                "length_bytes": length, "offset_mod_shard_alignment": start % shard.alignment}


def parse_inventory(payload):
    shards = []
    for line in payload.decode().splitlines():
        kind, *values = line.split("\t")
        if kind == "header":
            shards.append(Shard(len(shards), *map(int, values), {}, []))
        elif kind == "kv" and shards:
            key, value = values
            require(key not in shards[-1].kv, f"duplicate metadata key: {key}")
            shards[-1].kv[key] = value
        elif kind == "tensor" and shards:
            require(len(values) == 17, "invalid tensor metadata column count")
            name, offset, length, ggml_length, type_id, quant, block, size, dense, *layout = values
            require(dense in {"0", "1"}, "invalid contiguity marker")
            ne = tuple(map(int, layout[:4]))
            nb = tuple(map(int, layout[4:]))
            shards[-1].tensors.append(Tensor(shards[-1].index, name, int(offset), int(length),
                int(ggml_length), int(type_id), quant, int(block), int(size), dense == "1", ne, nb))
        else:
            raise ValueError(f"unexpected inventory record {kind}")
    return shards


def validate_tensors(shards):
    names = {}
    for shard in shards:
        require(shard.alignment > 0 and shard.alignment & (shard.alignment - 1) == 0,
                "invalid GGUF alignment")
        require(0 < shard.metadata_bytes_read <= shard.highest_read_end <= shard.data_start <= shard.size
                and shard.data_start % shard.alignment == 0, "metadata or file bounds violated")
        end = shard.data_start
        for t in sorted(shard.tensors, key=lambda tensor: (tensor.relative_offset, tensor.name)):
            require(t.name not in names, f"duplicate tensor: {t.name}")
            start = t.offset(shards)
            require(t.relative_offset >= 0 and start >= end and start % shard.alignment == 0
                    and t.length > 0 and start + t.length <= shard.size, f"invalid file range: {t.name}")
            require(t.block_elements > 0 and t.block_bytes > 0 and len(t.ne) == len(t.nb) == 4
                    and min(t.ne) > 0 and t.ne[0] % t.block_elements == 0, f"invalid block shape: {t.name}")
            nb0 = t.block_bytes
            nb1 = t.ne[0] // t.block_elements * nb0
            nb2 = t.ne[1] * nb1
            nb3 = t.ne[2] * nb2
            require(t.contiguous and t.nb == (nb0, nb1, nb2, nb3)
                    and t.length == t.ggml_length == t.ne[3] * nb3, f"stride/bounds mismatch: {t.name}")
            end = start + t.length
            names[t.name] = t
    return names


def shape_for(role, embedding, feedforward, experts):
    if role == "down":
        return (feedforward, embedding, experts, 1)
    return (embedding, feedforward * (2 if role == "gate_up" else 1), experts, 1)


def scale_layout(tensor, bank, experts, suffix):
    if tensor.quant != "f32" or tensor.block_elements != 1 or tensor.block_bytes != 4:
        return None
    if tensor.ne == (1, 1, 1, 1):
        return "shared_scalar", tensor.length
    if tensor.ne == (experts, 1, 1, 1):
        return "per_expert", tensor.nb[0]
    if suffix == "scale" and tensor.ne == (bank.ne[1], experts, 1, 1):
        return "per_expert", tensor.nb[1]
    return None


def layer_map(layer, named, shards, embedding, feedforward, experts, unknown=()):
    prefix = f"blk.{layer}."
    bases = {role: f"{prefix}ffn_{role}_exps" for role in ("gate_up", "gate", "up", "down")}
    roles = ("gate_up", "down") if f"{bases['gate_up']}.weight" in named else ("gate", "up", "down")
    excluded = []
    if "gate_up" in roles:
        # create_tensor_gate_up_exps selects fused weights before the separate fallback.
        excluded = sorted(t for t in named if any(
            t.startswith(f"{bases[role]}.") for role in ("gate", "up")
        ))
    banks = []
    shared = []
    unresolved = [{"tensor": name, "reason": "expert-like tensor has no reviewed runtime layout"}
                  for name in sorted(unknown)]
    for role in roles:
        key = f"{bases[role]}.weight"
        tensor = named.get(key)
        if (tensor is None or tensor.ne != shape_for(role, embedding, feedforward, experts)
            or ROUTED_QUANTS.get(tensor.quant) != (tensor.block_elements, tensor.block_bytes)):
            unresolved.append({"tensor": key, "reason": "missing or unsupported routed bank shape or quantization"})
            continue
        banks.append((role, tensor, tensor.nb[2]))
        for suffix in ("scale", "input_scale"):
            optional = named.get(f"{bases[role]}.{suffix}")
            if optional is None:
                continue
            layout = scale_layout(optional, tensor, experts, suffix)
            if layout is None:
                unresolved.append({"tensor": optional.name, "reason": "sidecar layout lacks a proven expert axis"})
            elif layout[0] == "shared_scalar":
                shared.append({"role": f"{role}.{suffix}", "range": optional.ref(shards),
                               "sharing": "scalar_shared_by_all_experts_in_layer"})
            else:
                banks.append((f"{role}.{suffix}", optional, layout[1]))
    for role in (ROUTER, *SHARED_EXP):
        key = f"{prefix}{role}.weight"
        tensor = named.get(key)
        if tensor is None or (role == ROUTER and tensor.ne != (embedding, experts, 1, 1)):
            unresolved.append({"tensor": key, "reason": "missing or unsupported shared MoE dependency"})
            continue
        sharing = "layer_router_all_scores" if role == ROUTER else "always_on_shared_expert"
        shared.append({"role": role, "range": tensor.ref(shards), "sharing": sharing})
        for suffix in ("scale", "input_scale"):
            optional = named.get(f"{prefix}{role}.{suffix}")
            if optional is not None:
                shared.append({"role": f"{role}.{suffix}", "range": optional.ref(shards), "sharing": sharing})

    mapped = []
    for expert in range(experts):
        ranges = [{"role": role, **tensor.ref(shards, expert * stride, stride)}
                  for role, tensor, stride in banks]
        mapped.append({"expert_id": expert, "ranges": ranges, "resolved_range_bytes": sum(
            entry["length_bytes"] for entry in ranges
        )})
    return {
        "layer_id": layer, "routed_bank_format": "gate_up_fused" if "gate_up" in roles else "gate_up_separate",
        "expert_ranges": mapped, "shared_dependencies": shared,
        "excluded_fallback_tensor_names": excluded, "unresolved": unresolved,
        "weight_bank_count": sum(role in roles for role, _, _ in banks),
        "expected_weight_bank_count": len(roles),
    }


def identity(shards, pinned):
    require(len(shards) == len(pinned) == 2, "expected two pinned GGUF shards")
    for i, shard in enumerate(shards):
        require(shard.version == 3 and shard.kv.get("split.no") == str(i)
                and shard.kv.get("split.count") == "2" and shard.size == pinned[i]["size_bytes"],
                f"wrong pinned GGUF shard geometry: {i}")
    named = validate_tensors(shards)
    for shard in shards:
        require(shard.kv.get("split.tensors.count") == str(len(named)), "GGUF split tensor totals differ")
    meta = shards[0].kv
    require(meta.get("general.architecture") == "qwen4exp" and meta.get("general.file_type") == "23",
            "unexpected model architecture or quantization family")
    blocks, draft, experts, top_k, width, ff = (int(meta[key]) for key in (
        "qwen4exp.block_count", "qwen4exp.nextn_predict_layers", "qwen4exp.expert_count",
        "qwen4exp.expert_used_count", "qwen4exp.embedding_length", "qwen4exp.expert_feed_forward_length",
    ))
    require((blocks, draft, experts, top_k, width, ff) == (41, 1, 256, 8, 2048, 512),
            "unexpected Qwen4 dimensions")
    # Inventory original routing layers independently of the expert tensor count.
    router = re.compile(r"blk\.(\d+)\.ffn_gate_inp\.weight")
    routed = {int(m.group(1)) for name in named if (m := router.fullmatch(name))}
    require(routed == set(range(blocks)), "router tensor inventory differs from the checkpoint graph")
    unused = blocks - draft
    unknown = defaultdict(list)
    for name in named:
        match = EXPERT_LIKE.match(name)
        if match and not BANK.fullmatch(name):
            unknown[int(match.group(1))].append(name)
    result = [layer_map(layer, named, shards, width, ff, experts, unknown[layer])
              for layer in sorted(routed) if layer < unused]
    for layer, names in sorted(unknown.items()):
        require(0 <= layer < blocks, f"unknown expert-like tensor outside graph: {names}")
    return named, result, {"trunk_layers": unused, "draft_mtp_layers": draft,
                           "experts_per_routed_layer": experts, "top_k": top_k}


def tensor_layout(t, shards):
    return {
        **t.ref(shards), "data_relative_offset_bytes": t.relative_offset,
        "ggml_type_id": t.type_id, "ggml_type_name": t.quant, "shape_ne": t.ne,
        "strides_nb_bytes": t.nb, "quant_block_elements": t.block_elements,
        "quant_block_bytes": t.block_bytes, "serialized_layout": "contiguous",
    }


def audit_ranges(data):
    """Check serialized intervals and bank partition independently of range generation."""
    catalog = {item["tensor"]: item for item in data["tensors"]}
    shards = {item["index"]: item for item in data["shards"]}
    runs = defaultdict(list)
    by_tensor = defaultdict(list)
    experts = data["scope"]["experts_per_routed_layer"]
    require([x["layer_id"] for x in data["layers"]] == list(range(data["scope"]["trunk_layers"])),
            "routed layer IDs are missing or repeated")
    for layer in data["layers"]:
        require([x["expert_id"] for x in layer["expert_ranges"]] == list(range(experts)),
                "original expert IDs are missing or repeated")
        for row in layer["expert_ranges"]:
            for interval in row["ranges"]:
                tensor = catalog[interval["tensor"]]
                shard = shards[interval["shard"]]
                offset, size = interval["offset_bytes"], interval["length_bytes"]
                require(interval["shard"] == tensor["shard"] and size > 0
                        and offset % shard["gguf_alignment_bytes"] == interval["offset_mod_shard_alignment"]
                        and tensor["offset_bytes"] <= offset < offset + size
                        <= tensor["offset_bytes"] + tensor["length_bytes"] <= shard["size_bytes"],
                        f"serialized expert range exceeds bank: {tensor['tensor']}")
                runs[interval["shard"]].append((offset, offset + size))
                by_tensor[tensor["tensor"]].append((row["expert_id"], offset, size))
    for intervals in runs.values():
        ordered = sorted(intervals)
        require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])),
                "serialized expert byte ranges overlap")
    for name, partition in by_tensor.items():
        tensor = catalog[name]
        ordered = sorted(partition)
        expected_stride = tensor["length_bytes"] // experts
        if name.endswith(".weight"):
            require(tensor["strides_nb_bytes"][2] == expected_stride,
                    f"expert partition disagrees with the runtime cache stride: {name}")
        require(len(ordered) == experts and tensor["length_bytes"] % experts == 0
                and all(expert == position and size == expected_stride
                        and offset == tensor["offset_bytes"] + position * expected_stride
                        for position, (expert, offset, size) in enumerate(ordered)),
                f"expert range partition has a gap or a duplicate: {name}")
    return len(by_tensor)


def build(payload, packet_bytes):
    require(hashlib.sha256(packet_bytes).hexdigest() == PACKET_SHA, "unexpected frozen launch packet")
    packet = json.loads(packet_bytes)
    require(packet["runtime_revision"] == REVISION and packet["checkpoint_snapshot"] == SNAPSHOT,
            "unexpected checkpoint or runtime revision")
    shards = parse_inventory(payload)
    named, layers, graph = identity(shards, packet["shards"])
    weight_types = Counter()
    for layer in layers:
        for ref in layer["expert_ranges"][0]["ranges"]:
            if "." not in ref["role"]:
                weight_types[named[ref["tensor"]].quant] += 1
    shared = [
        {"tensor": t.name, "range": t.ref(shards),
         "sharing": "token_or_feature_selected_global_table" if "embd" in t.name else "shared_output_head"}
        for t in sorted(named.values(), key=lambda tensor: tensor.name) if t.name in GLOBAL
    ]
    ple = re.compile(r"blk\.\d+\.ple_.*")
    shared.extend({"tensor": t.name, "range": t.ref(shards), "sharing": "contextual_ple_transform"}
                  for t in sorted(named.values(), key=lambda tensor: tensor.name) if ple.fullmatch(t.name))
    unresolved = [item for layer in layers for item in layer["unresolved"]]
    experts = graph["experts_per_routed_layer"]
    result = {
        "schema": "melm-cache.expert-storage-manifest.v1",
        "checkpoint": {"snapshot": SNAPSHOT, "quantization_label": "UD-IQ3_XXS",
                       "source": "previously verified local launch packet; full digests were not reread"},
        "provenance": {"llama_cpp_revision": REVISION, "launch_packet_sha256": PACKET_SHA,
                       "inventory_sha256": hashlib.sha256(payload).hexdigest(),
                       "payload_bytes_read": 0},
        "scope": graph,
        "semantics": {
            "offset_origin": "start of identified shard file",
            "range_convention": "half-open [offset_bytes, offset_bytes + length_bytes)",
            "expert_axis": 2,
            "expert_lookup": "layers[layer_id].expert_ranges[expert_id]",
            "alignment": "GGUF tensor-start alignment; not an I/O page-size promise",
            "overlap": "expert byte intervals are disjoint; OS pages may straddle expert boundaries",
            "dependency_limits": "MoE and PLE storage references only; full graph, table row selection, runtime transformations and device layout are outside scope",
        },
        "shards": [{
            "index": shard.index, "filename": pin["filename"], "size_bytes": shard.size,
            "pinned_full_file_sha256": pin["verified_sha256"],
            "gguf_version": shard.version, "gguf_alignment_bytes": shard.alignment,
            "tensor_data_start_bytes": shard.data_start, "metadata_bytes_read": shard.metadata_bytes_read,
            "highest_read_end_bytes": shard.highest_read_end, "tensor_count": len(shard.tensors),
        } for shard, pin in zip(shards, packet["shards"], strict=True)],
        "coverage": {
            "layer_expert_pairs": len(layers) * experts,
            "pairs_with_all_routed_weight_ranges": sum(
                experts for row in layers if row["weight_bank_count"] == row["expected_weight_bank_count"]
            ),
            "pairs_without_unresolved_moe_dependencies": sum(
                experts for row in layers if not row["unresolved"]
            ),
            "exclusive_range_count": sum(len(row["ranges"]) for layer in layers for row in layer["expert_ranges"]),
            "unresolved_moe_dependencies": len(unresolved),
            "trunk_weight_types_by_tensor": dict(weight_types),
        },
        "layers": layers,
        "model_shared_dependencies": shared,
        "excluded_draft_mtp": {
            "layer_ids": list(range(graph["trunk_layers"], graph["trunk_layers"] + graph["draft_mtp_layers"])),
            "routed_bank_names": sorted(n for n in named if (m := BANK.fullmatch(n))
                                        and int(m.group(1)) >= graph["trunk_layers"]),
        },
        "tensors": [tensor_layout(t, shards) for t in sorted(named.values(), key=lambda t: t.name)],
    }
    result["coverage"]["audited_exclusive_tensor_partitions"] = audit_ranges(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("packet", type=Path)
    args = parser.parse_args()
    try:
        data = build(args.inventory.read_bytes(), args.packet.read_bytes())
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"manifest rejected: {error}\n")
    print(json.dumps(data, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
