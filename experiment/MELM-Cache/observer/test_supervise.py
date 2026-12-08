import json
from pathlib import Path
import tempfile
import unittest

import supervise


def fixture():
    events = [{
        "kind": "header", "schema": "melm-cache.observer.v1",
        "top_k": 2, "expert_count": 8, "trunk_layers": 2, "routed_layers": [0, 1],
    }]
    for length in (17, 129):
        for mode in ("reference", "repeat", "routes", "features"):
            request = f"{mode}-{length}"
            chunks = ([17] if length == 17 else [64, 48, 17]) + [1] * 16
            position = 0
            for call, count in enumerate(chunks):
                positions = range(position, position + count)
                events.append({
                    "kind": "batch", "request": request, "call": call,
                    "phase": "prefill" if position < length else "decode",
                    "rows": [{"position": p, "token": 5, "output": p == position + count - 1}
                             for p in positions],
                    "last_layer_rows": [count - 1],
                })
                if mode in {"routes", "features"}:
                    for layer in (0, 1):
                        events.append({"kind": "node", "name": f"ffn_moe_topk-{layer}",
                                       "call": call, "request": request, "ask_ns": 300})
                        for row, pos in enumerate(positions if layer == 0 else [position + count - 1]):
                            for kind, values in (("native_ids", [2, 4]), ("mixture_weights", [0.7, 0.3])):
                                events.append({"kind": kind, "request": request, "call": call, "layer": layer,
                                               "position": pos, "row_index": row, "values": values})
                if mode == "features":
                    for pos in positions:
                        if pos == 0 or length - 1 <= pos < length + 6:
                            for node in ("ple_embd", "ple_gated_value-1", "l_last-0"):
                                events.append({"kind": "feature", "node": node, "request": request, "call": call,
                                               "position": pos, "completed_ns": 100, "readback_ns": 150,
                                               "transfer_deadline": None})
                position += count
            events.append({"kind": "case_complete", "request": request})
        events.append({"kind": "parity", "prompt_tokens": length, "routes_and_weights_equal": True})
    events.append({"kind": "complete", "scope": "behavioral_observation_only"})
    return events


class SupervisorTests(unittest.TestCase):
    def audit(self, events):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "fixture.jsonl"
            trace.write_text("".join(json.dumps(event) + "\n" for event in events))
            return supervise.audit(trace)

    def test_lower_profile_has_distinct_preflight(self):
        gib = supervise.GIB
        used = gib + gib // 2
        self.assertFalse(supervise.check("host29", used, 16 * gib, 36 * gib, 128 * supervise.MIB)["failures"])
        self.assertIn("insufficient free device VRAM",
                      supervise.check("host33", used, 16 * gib, 36 * gib, gib)["failures"])
        self.assertIn("insufficient available host RAM",
                      supervise.check("host29", 0, 16 * gib, 35 * gib, gib)["failures"])

    def test_full_aligned_fixture(self):
        report = self.audit(fixture())
        self.assertEqual(report["requests"], 8)
        self.assertEqual(report["dense_feature_records"], 48)
        self.assertEqual(report["feature_host_readback_vs_first_target_router_ask"]["ple_embd"],
                         {"before_ask": 16})
        self.assertEqual(report["production_transfer_deadlines"], "unverified")

    def test_rejects_missing_route(self):
        events = fixture()
        events.pop(next(i for i, event in enumerate(events) if event["kind"] == "native_ids"))
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.audit(events)

    def test_rejects_misalignment(self):
        events = fixture()
        route = next(event for event in events if event["kind"] == "native_ids")
        route["position"] += 1
        with self.assertRaisesRegex(ValueError, "alignment"):
            self.audit(events)

    def test_rejects_invented_deadline(self):
        events = fixture()
        feature = next(event for event in events if event["kind"] == "feature")
        feature["transfer_deadline"] = 160
        with self.assertRaisesRegex(ValueError, "feature timing"):
            self.audit(events)
