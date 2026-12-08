from dataclasses import replace
import unittest

from manifest import (Shard, Tensor, audit_ranges, layer_map, parse_inventory, shape_for,
                      tensor_layout, validate_tensors)


def make_tensor(name, offset, ne, quant="iq3_xxs", block=(256, 98), shard=0):
    elements, size = block
    row = ne[0] // elements * size
    stride = row * ne[1]
    plane = stride * ne[2]
    return Tensor(shard, name, offset, plane * ne[3], plane * ne[3], 0,
                  quant, elements, size, True, ne, (size, row, stride, plane))


class StorageFixtures(unittest.TestCase):
    def setUp(self):
        self.shards = [Shard(i, 3, 1_000_000, 32, 128, 120, 120, {}, []) for i in range(2)]
        self.embedding, self.ff, self.experts = 256, 256, 4
        f32 = {"quant": "f32", "block": (1, 4)}
        self.tensors = {
            "blk.0.ffn_gate_inp.weight": make_tensor("blk.0.ffn_gate_inp.weight", 400_000,
                (256, 4, 1, 1), **f32),
            "blk.0.ffn_gate_inp_shexp.weight": make_tensor("blk.0.ffn_gate_inp_shexp.weight", 409_600,
                (256, 1, 1, 1), **f32),
        }
        for index, role in enumerate(("gate", "up", "down")):
            name = f"blk.0.ffn_{role}_exps.weight"
            self.tensors[name] = make_tensor(name, index * 120_000,
                shape_for(role, 256, 256, 4), shard=int(role == "down"))
            name = f"blk.0.ffn_{role}_shexp.weight"
            self.tensors[name] = make_tensor(name, 450_016 + index * 30_016, (256, 256, 1, 1))

    def map(self, unknown=()):
        for shard in self.shards:
            shard.tensors = [t for t in self.tensors.values() if t.shard == shard.index]
        tensors = validate_tensors(self.shards)
        row = layer_map(0, tensors, self.shards, 256, 256, 4, unknown)
        report = {"layers": [row], "tensors": [tensor_layout(t, self.shards) for t in tensors.values()],
                  "scope": {"experts_per_routed_layer": 4, "trunk_layers": 1},
                  "shards": [{"index": s.index, "gguf_alignment_bytes": s.alignment,
                              "size_bytes": s.size} for s in self.shards]}
        audit_ranges(report)
        return row, report

    def test_multiple_ranges_and_shared_dependencies(self):
        layer, _ = self.map()
        ranges = layer["expert_ranges"][2]["ranges"]
        self.assertEqual([r["shard"] for r in ranges], [0, 0, 1])
        self.assertEqual(ranges[0]["offset_bytes"], 128 + 2 * 98 * 256)
        self.assertEqual(ranges[2]["length_bytes"], 98 * 256)
        self.assertEqual(len(layer["shared_dependencies"]), 5)
        self.assertFalse(layer["unresolved"])

    def test_fused_gate_up_is_one_range_and_fallback_is_excluded(self):
        name = "blk.0.ffn_gate_up_exps.weight"
        self.tensors[name] = make_tensor(name, 0, (256, 512, 4, 1), shard=1)
        # Put the down bank after the fused tensor in that fixture shard.
        key = "blk.0.ffn_down_exps.weight"
        self.tensors[key] = replace(self.tensors[key], relative_offset=250_000 + 16)
        layer, _ = self.map()
        self.assertEqual([r["role"] for r in layer["expert_ranges"][0]["ranges"]], ["gate_up", "down"])
        self.assertEqual(len(layer["excluded_fallback_tensor_names"]), 2)

    def test_scalar_sidecar_is_shared_and_vector_sidecar_is_sliced(self):
        key = "blk.0.ffn_gate_exps.scale"
        self.tensors[key] = make_tensor(key, 420_000, (1, 1, 1, 1), "f32", (1, 4))
        other = "blk.0.ffn_up_exps.input_scale"
        self.tensors[other] = make_tensor(other, 420_032, (4, 1, 1, 1), "f32", (1, 4))
        layer, _ = self.map()
        self.assertEqual(layer["shared_dependencies"][0]["sharing"], "scalar_shared_by_all_experts_in_layer")
        ref = next(r for r in layer["expert_ranges"][2]["ranges"] if r["tensor"] == other)
        self.assertEqual(ref["length_bytes"], 4)
        self.assertEqual(ref["offset_bytes"], 128 + 420_032 + 8)

    def test_unsupported_sidecar_and_unknown_tensor_are_not_guessed(self):
        key = "blk.0.ffn_gate_exps.input_scale"
        self.tensors[key] = make_tensor(key, 420_000, (2, 2, 1, 1), "f32", (1, 4))
        layer, _ = self.map(["blk.0.ffn_unknown_exps.something"])
        self.assertEqual(len(layer["unresolved"]), 2)
        self.assertTrue(all(r["tensor"] != key for e in layer["expert_ranges"] for r in e["ranges"]))

    def test_gaps_or_overlaps_in_serialized_partition_are_rejected(self):
        layer, report = self.map()
        sample = layer["expert_ranges"][0]["ranges"][0]
        sample["length_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit_ranges(report)

    def test_bad_header_data_read_and_file_bounds_are_rejected(self):
        self.shards[0].highest_read_end = 129
        with self.assertRaisesRegex(ValueError, "metadata or file bounds"):
            self.map()
        self.shards[0].highest_read_end = 120
        self.shards[1].size = 1024
        with self.assertRaisesRegex(ValueError, "invalid file range"):
            self.map()

    def test_invalid_stride_and_inventory_record_are_rejected(self):
        key = "blk.0.ffn_gate_exps.weight"
        self.tensors[key] = replace(self.tensors[key], nb=(0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "stride/bounds mismatch"):
            self.map()
        with self.assertRaisesRegex(ValueError, "unexpected inventory record"):
            parse_inventory(b"bogus\n")
