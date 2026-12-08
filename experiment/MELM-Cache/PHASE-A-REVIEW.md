# Phase A feasibility protocol review

Reviewed 6 December 2026 against MELM Cache feasibility protocol revision 1. The owner provisionally accepted Phase A as a software foundation. The protocol's experimental gates remain open.

| Protocol area | Phase A evidence | Remaining qualification |
| --- | --- | --- |
| Shared design and Stage 0 | The v1 schema and validator represent native expert IDs, request, token position, microbatch, phase, grouped cache geometry and timestamps. The predictor interface limits visibility by request, position, layer and feature arrival. | A capture producer must establish complete executed-row coverage, actual provenance and tensor identity, native repeatability, placement, usable feature timestamps and valid deadlines. Schema validation checks the supplied records. It cannot detect omitted native events without an independent manifest. |
| Stage 1 | CPU replay exercises static placement, LRU/LFU, serial transfers, cache capacity, bypass, slot readiness, speculative traffic and late-byte differences. The reviewed llama.cpp MCT1 parser and replay are exercised through a separate adapter. | The MCT1 adapter covers native slot lookups and yields upstream modeled traffic, with no request alignment or measured stall. Aligned replay needs qualified mixed workloads, real cache geometry and explicit treatment of resident and uncached expert paths. The serial model needs calibration or declared sensitivity ranges, including prefill bypass traffic and overlap. No exact feasibility-qualified oracle, relaxed bound, held-out comparison or confidence interval exists yet. |
| Stage 2 | Typed feature records and a past-only interface exercise causal scheduling in a synthetic fixture. | No real PLE features have been captured and no predictor has been fitted. Matched raw-token, route-history, subject and hidden-state controls, cost accounting and held-out splits remain open. |
| Stage 3 | The offline policy API proposes expert placement only. The replay always consumes the trace's original native demand. | No runtime intervention, native parity, HIP qualification, or peak-memory, latency or throughput comparison was performed. |
| Stage 4 | The schema preserves original layer and expert identity. | Candidate mining, held-out structure validation and NGS handoff are outside this phase. |

## CPU verification

- Python 3.14.10, 15 of 15 unit tests passed, including synthetic MCT1 replay through the pinned, digest-checked upstream tuner source at llama.cpp `8f50b1db9a53059029f35bb6ae0084c01cee7b0b`.
- The synthetic JSON benchmark emitted five arms. Fixture modeled decode stall was 50 ns/token for static, LRU and LFU, and 0 ns/token for heuristic lookahead and the toy predictor. These values verify fixture arithmetic and report wiring. Their inputs and transfer rates were synthetic.
- No real-model or GPU test ran. Phase A establishes software behavior on supplied fixtures. It establishes no oracle headroom, predictive feasibility, inference parity, or operational VRAM benefit.
