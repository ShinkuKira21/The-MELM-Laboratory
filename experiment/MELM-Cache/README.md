# MELM Cache Phase A

CPU-only research tooling for the intact Qwen4 checkpoint. A replay consumes the native router's original expert IDs as authoritative demand. Scheduling produces placement hints. An unavailable demand uses the exact original expert key on the fallback path.

## Run from this directory

```sh
python3 -m unittest discover -s tests -v

python3 -m melm_cache replay fixtures/mixed.json \
  --bytes-per-second 1000000000 --startup-ns 0 \
  --static-placement fixtures/static.json --oracle-lead-ns 400 \
  --synthetic-predictor
```

The fixture contains two requests, a bypassed prefill microbatch, four decode positions and features with different arrival times. Its rates and readiness times are synthetic. The toy predictor is fixture-only and accepts no native trace input. Static placement is an explicit, preloaded JSON set of `[layer, expert]` pairs. Use a separately chosen placement for held-out benchmarking.

For an existing `MCT1` file, supply the tuner from the pinned AgentIShip vendor checkout:

```sh
python3 -m melm_cache mct1 /path/to/existing.mct1 \
  --tuner /path/to/llama.cpp/scripts/moe-cache-tune.py --capacity-mib 512
```

Set `MELM_CACHE_TEST_TUNER` to that tuner path when running the unit suite to include the adapter integration test. The adapter checks the source hash for llama.cpp revision `8f50b1db9a53059029f35bb6ae0084c01cee7b0b` and calls its parser and replay functions. The tuner CLI launches servers when invoked directly.

## Trace and timing contract

[trace.schema.json](trace.schema.json) defines v1. [The Python validation](melm_cache/trace.py) also checks cross-record invariants. Each file describes one replay scenario, which can contain multiple requests. Checkpoint and runtime identifiers should resolve to the capture manifest for native data. That manifest should pin all shards, the tokenizer and template, build, batch geometry, placement and capture coverage.

- Each demand groups one layer's executed router rows within a microbatch. Keep request and token identity, prefill or decode, deadline, original expert IDs in native order, and cache-bypass status. Use actual graph rows, including any final-layer cropping.
- A feature records its source token, kind, availability timestamp, and graph layer when applicable. Scheduling opportunities identify eligible target tokens and layers independently of their selected experts. The predictor API receives a bounded, same-request history of already available features. Route history from the current token is usable only from earlier layers. A capture producer must establish where each feature and opportunity came from.
- Times share a monotonic origin and are expressed in integer nanoseconds. Demand order resolves timestamp ties, and equal-time demand takes priority over speculative work. A scenario's source label is provenance, not a capture-completeness guarantee.
- Group slots model shared capacity across listed layers. `slice_bytes` is the transfer cost and `slot_bytes` includes per-slot layout overhead supplied by the capture or sensitivity configuration. Native layout, staging and alignment should be calibrated with the upstream implementation.

## What the benchmark measures

Reports include trace and placement fingerprints, group and link assumptions, per-phase modeled stall and ready-byte fraction, total and speculative transfer bytes, queue delay, unused prefetch and paired late bytes attributable to speculation in the fixture comparison. The aligned simulator uses one serial, non-preemptible transfer link with explicit startup cost. An in-flight upload holds its slot, and matching demand waits on that upload. A demand stall shifts the remaining serialized timeline. Bypassed microbatches use transient transfers in dynamic arms. Static-resident slices can still serve a bypassed microbatch.

The aligned model excludes calibrated HIP overlap, per-stream routing, transfer coalescing, device staging allocations, and consumer lifetimes beyond one simulated demand. Modeled slot bytes are cache accounting. Real peak VRAM, TTFT, latency, throughput and confidence intervals require a separately qualified benchmark. The lookahead implementation is a heuristic subject to the same model constraints. A feasibility-qualified oracle and a relaxed bound are future work. An `MCT1` report covers native slot lookups only, so its token totals and upload estimates should be interpreted in that scope.

## Infrastructure reuse and the next review gate

| Scope | Phase A decision |
| --- | --- |
| Reuse directly | Existing read-only Qwen4 GGUF, tokenizer and ROCm build for future authorized use. Reuse the pinned llama.cpp `MCT1` read and replay code, and the existing expert cache for a future reactive control. |
| Adapt | Add an isolated evaluation-callback harness to join native router rows with request, sequence, position, microbatch, phase, group geometry and deadline. `MCT1` is useful as a cross-check for covered cache lookups. Its coverage and fields are insufficient as the aligned replay source. |
| New MELM functionality | Aligned trace and feature contracts, deadline-aware predictive scheduling, paired timing replay with static/LRU/LFU controls, and the future-aware planning interface. A learned predictor and a production expert-prefetch hook are separate work. |

The smallest subsequent runtime integration is a separately approved, isolated capture harness using the existing low-level llama.cpp evaluation callback. Start with pre-remap native top-k IDs and the executed-row manifest, including decode, prefill and bypass coverage. Test whether a narrow set of callbacks and host-side tags can establish parity and deadline alignment. Stage 2 can add the PLE and matched hidden-state taps only when their usable timestamps can be verified. Keep timing runs separate from synchronized callback capture. Request a scoped runtime hook only if the existing callback cannot supply the required evidence. Keep captures and GPU scheduling separate from NGS.

Phase A records no hardware result and leaves the registered acceptance protocol in the source research workspace.
