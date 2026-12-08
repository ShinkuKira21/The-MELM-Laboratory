from dataclasses import replace
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from melm_cache.__main__ import SyntheticPredictor
from melm_cache.native import NativeTuner
from melm_cache.policies import (
    FeatureScheduler, LookaheadOracle, Prefetch, RecencyFrequency, StaticPlacement, visible_features,
)
from melm_cache.replay import Link, pollution_bytes, run_replay
from melm_cache.trace import Feature, JsonTraceSource, Opportunity, Token, validate


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures" / "mixed.json"


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.trace = JsonTraceSource(FIXTURE).load()
        self.link = Link(1_000_000_000, 0)

    def test_reactive_deduplicates_batch_and_accounts_for_phases(self):
        result = run_replay(self.trace, RecencyFrequency(), self.link)
        self.assertEqual((result.prefill_tokens, result.decode_tokens), (2, 4))
        self.assertEqual(result.phases["prefill"].bypass_bytes, 100)
        self.assertEqual(result.phases["decode"].ready_bytes, 200)
        self.assertEqual(result.decode_stall_ns_per_token, 50)
        self.assertEqual(result.uploaded_bytes, 300)

    def test_static_resident_weights_still_serve_a_bypassed_batch(self):
        result = run_replay(self.trace, StaticPlacement(), self.link, initial=[(0, 0), (0, 1)])
        self.assertEqual(result.phases["prefill"].ready_bytes, 100)
        self.assertEqual(result.phases["decode"].ready_bytes, 200)
        self.assertEqual(result.uploaded_bytes, 200)

    def test_prediction_and_oracle_use_same_exact_demand(self):
        scheduler = FeatureScheduler(SyntheticPredictor(), 1)
        for actions in (scheduler.plan(self.trace), LookaheadOracle(400).plan(self.trace)):
            result = run_replay(self.trace, RecencyFrequency(), self.link, actions)
            self.assertEqual(result.decode_stall_ns_per_token, 0)
            self.assertEqual(result.prefetched_bytes, 200)
            self.assertEqual(result.unused_prefetched_bytes, 0)
            self.assertEqual(result.uploaded_bytes, 300)
            self.assertEqual(result.phases["decode"].demanded_bytes, 400)

    def test_late_prefetch_is_consumed_without_duplicate_upload(self):
        action = Prefetch(1950, (0, 1))
        result = run_replay(self.trace, RecencyFrequency(), self.link, [action])
        self.assertEqual(result.decode_stall_ns_per_token, 37.5)
        self.assertEqual(result.unused_prefetched_bytes, 0)
        self.assertEqual(result.uploaded_bytes, 300)

    def test_speculation_cannot_evict_an_inflight_slot(self):
        one_slot = replace(self.trace.groups[0], slots=1)
        trace = replace(self.trace, groups=(one_slot,))
        actions = [Prefetch(1500, (0, 1)), Prefetch(1501, (0, 2))]
        result = run_replay(trace, RecencyFrequency(), self.link, actions)
        self.assertEqual(result.rejected_prefetches, 1)
        self.assertEqual(result.prefetched_bytes, 100)

    def test_pollution_and_unused_prefetch(self):
        control = run_replay(self.trace, RecencyFrequency(), self.link)
        result = run_replay(self.trace, RecencyFrequency(), self.link, [Prefetch(3500, (0, 0))])
        self.assertEqual(result.unused_prefetched_bytes, 100)
        self.assertEqual(pollution_bytes(control, result), 100)
        self.assertEqual(result.prefetched_bytes, 100)

    def test_prefetch_budget_and_deadline_tie(self):
        action = Prefetch(1500, (0, 1))
        budget = replace(self.link, max_prefetch_bytes=0)
        result = run_replay(self.trace, RecencyFrequency(), budget, [action])
        self.assertEqual(result.rejected_prefetches, 1)
        self.assertEqual(result.prefetched_bytes, 0)
        result = run_replay(self.trace, RecencyFrequency(), self.link, [Prefetch(2000, (0, 1))])
        self.assertEqual(result.decode_stall_ns_per_token, 50)
        self.assertEqual(result.prefetched_bytes, 0)

    def test_shared_bank_respects_capacity_across_layers(self):
        group = replace(self.trace.groups[0], layers=(0, 1), slots=1)
        demands = (
            self.trace.demands[1],
            replace(self.trace.demands[2], layer=1),
            self.trace.demands[3],
        )
        trace = replace(self.trace, groups=(group,), demands=demands, features=(), opportunities=())
        result = run_replay(trace, RecencyFrequency(), self.link)
        self.assertEqual(result.uploaded_bytes, 300)
        self.assertEqual(result.modeled_slot_bytes, 128)

    def test_multiexpert_batch_cannot_evict_its_own_resident_demand(self):
        from melm_cache.trace import Route

        group = replace(self.trace.groups[0], slots=2)
        demand = replace(self.trace.demands[1], routes=(Route(Token("a", 1), (1, 2)),))
        trace = replace(self.trace, top_k=2, groups=(group,), demands=(demand,),
                        features=(), opportunities=())
        result = run_replay(trace, RecencyFrequency(), self.link, initial=[(0, 1), (0, 0)])
        self.assertEqual(result.uploaded_bytes, 100)
        self.assertEqual(result.phases["decode"].ready_bytes, 100)

    def test_lfu_retains_repeated_expert_over_recent_expert(self):
        keys = [(0, 1), (0, 2)]
        lru, lfu = RecencyFrequency(), RecencyFrequency("lfu")
        for policy in (lru, lfu):
            policy.observe([keys[0], keys[0], keys[1]])
        self.assertEqual(lru.victim(keys), keys[0])
        self.assertEqual(lfu.victim(keys), keys[1])

    def test_invalid_routes_and_post_demand_opportunities(self):
        first = self.trace.demands[0]
        repeated = replace(first, routes=(first.routes[0], first.routes[0]))
        with self.assertRaisesRegex(ValueError, "duplicate native route"):
            validate(replace(self.trace, demands=(repeated, *self.trace.demands[1:])))
        with self.assertRaisesRegex(ValueError, "invalid scheduling opportunity"):
            validate(replace(self.trace, opportunities=(Opportunity(Token("a", 1), 0, 2000),)))

    def test_feature_alignment_filters_future_cross_request_and_current_route(self):
        point = Opportunity(Token("a", 1), 2, 1800)
        visible = Feature(Token("a", 1), "ple_row", 1600, (0.2,))
        earlier_route = Feature(Token("a", 1), "route_history", 1750, (1,), 1)
        hidden = [
            replace(visible, available_ns=1801),
            replace(visible, token=Token("b", 1)),
            replace(visible, token=Token("a", 2)),
            replace(earlier_route, layer=2),
            replace(visible, kind="ple_context", layer=3),
        ]
        self.assertEqual(visible_features([visible, *hidden, earlier_route], point),
                         (visible, earlier_route))

    def test_reporting_entry_point(self):
        proc = subprocess.run([
            sys.executable, "-m", "melm_cache", "replay", str(FIXTURE),
            "--bytes-per-second", "1000000000", "--startup-ns", "0",
            "--static-placement", str(ROOT / "fixtures" / "static.json"),
            "--oracle-lead-ns", "400", "--synthetic-predictor",
        ], cwd=ROOT, check=True, capture_output=True, text=True)
        report = json.loads(proc.stdout)
        self.assertEqual(report["source"], "synthetic")
        self.assertEqual(report["scope"], "modeled_serial_timeline")
        self.assertEqual(report["results"]["synthetic_predictor"]["decode_stall_ns_per_token"], 0)


class NativeAdapterTests(unittest.TestCase):
    def test_unreviewed_tuner_is_rejected_without_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "tuner.py"
            script.write_text("raise RuntimeError('must never execute')", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "reviewed moe-cache-tune.py"):
                NativeTuner(script).replay(Path("unused.trace"), 1)

    @unittest.skipUnless(os.environ.get("MELM_CACHE_TEST_TUNER"), "set the pinned tuner path")
    def test_synthetic_mct1_through_real_upstream_replay(self):
        header = b"MCT1" + struct.pack("<3I", 1, 1, 1)
        group = struct.pack("<4I2d3QIQ", 0, 3, 1, 0, 1., 1., 300, 300, 64, 1, 100)
        records = b"".join(struct.pack("<4i", 0, 1, 1, expert) for expert in (1, 1, 2))
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "synthetic.mct1"
            trace.write_bytes(header + group + records)
            report = NativeTuner(Path(os.environ["MELM_CACHE_TEST_TUNER"])).replay(trace, 1)
            self.assertEqual(report["scope"], "native_slot_lookups_only")
            self.assertEqual(report["route_records"], 3)
            self.assertAlmostEqual(report["uploaded_gib_per_token"], 200 / 3 / 2**30)
            self.assertEqual(report["cpu_or_bypass_gib_per_token"], 0)
