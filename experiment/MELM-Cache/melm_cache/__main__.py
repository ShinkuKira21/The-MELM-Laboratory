"""Offline benchmark entry point. Writes a provenance-tagged JSON report."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from .native import NativeTuner
from .policies import FeatureScheduler, LookaheadOracle, RecencyFrequency, StaticPlacement
from .replay import Link, pollution_bytes, run_replay
from .trace import JsonTraceSource


class SyntheticPredictor:
    """Toy feature mapping for fixture tests, with no model or fitting."""

    def rank(self, context):
        for feature in reversed(context.features):
            if feature.kind == "ple_row" and feature.token == context.opportunity.token:
                expert = 1 if feature.values[0] < 0 else 2
                return [(context.opportunity.layer, expert)]
        return []


def summarize(result):
    report = asdict(result)
    del report["late_demands"]
    report["decode_stall_ns_per_token"] = result.decode_stall_ns_per_token
    for phase in report["phases"].values():
        demanded = phase["demanded_bytes"]
        phase["ready_fraction"] = phase["ready_bytes"] / demanded if demanded else None
    return report


def aligned_report(args):
    trace = JsonTraceSource(args.trace).load()
    link = Link(args.bytes_per_second, args.startup_ns, args.max_prefetch_bytes)
    reactive = run_replay(trace, RecencyFrequency("lru"), link)
    results = {
        "reactive_lru": summarize(reactive),
        "reactive_lfu": summarize(run_replay(trace, RecencyFrequency("lfu"), link)),
    }
    if args.static_placement is not None:
        initial = json.loads(args.static_placement.read_text(encoding="utf-8"))
        results["static"] = summarize(run_replay(
            trace, StaticPlacement(), link, initial=(tuple(key) for key in initial),
        ))
    if args.oracle_lead_ns is not None:
        oracle = run_replay(
            trace, RecencyFrequency(), link, LookaheadOracle(args.oracle_lead_ns).plan(trace),
        )
        results["heuristic_lookahead"] = summarize(oracle)
    if args.synthetic_predictor:
        if trace.source != "synthetic":
            raise ValueError("the toy predictor is defined only for synthetic traces")
        scheduler = FeatureScheduler(SyntheticPredictor(), max_per_opportunity=1)
        predictive = run_replay(trace, RecencyFrequency(), link, scheduler.plan(trace))
        results["synthetic_predictor"] = summarize(predictive)
        results["synthetic_predictor"]["pollution_bytes_vs_lru"] = pollution_bytes(reactive, predictive)
    return {
        "schema": "melm-cache.aligned-report.v1",
        "scope": "modeled_serial_timeline",
        "scenario": trace.scenario,
        "source": trace.source,
        "checkpoint": trace.checkpoint,
        "runtime": trace.runtime,
        "trace_sha256": sha256(args.trace.read_bytes()).hexdigest(),
        "group_geometry": [asdict(group) for group in trace.groups],
        "link_assumptions": asdict(link),
        "oracle_lead_ns": args.oracle_lead_ns,
        "static_placement_sha256": (
            sha256(args.static_placement.read_bytes()).hexdigest()
            if args.static_placement is not None else None
        ),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    aligned = commands.add_parser("replay", help="replay a v1 aligned trace")
    aligned.add_argument("trace", type=Path)
    aligned.add_argument("--bytes-per-second", type=int, required=True)
    aligned.add_argument("--startup-ns", type=int, required=True)
    aligned.add_argument("--max-prefetch-bytes", type=int)
    aligned.add_argument("--static-placement", type=Path)
    aligned.add_argument("--oracle-lead-ns", type=int)
    aligned.add_argument("--synthetic-predictor", action="store_true")
    native = commands.add_parser("mct1", help="replay existing slot-lookup records using the pinned tuner")
    native.add_argument("trace", type=Path)
    native.add_argument("--tuner", type=Path, required=True)
    native.add_argument("--capacity-mib", type=int, required=True)
    native.add_argument("--cpu-share", type=float, default=0)
    native.add_argument("--skip-tokens", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.command == "mct1":
            report = NativeTuner(args.tuner).replay(
                args.trace, args.capacity_mib, args.cpu_share, args.skip_tokens,
            )
            report["trace_sha256"] = sha256(args.trace.read_bytes()).hexdigest()
        else:
            report = aligned_report(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
