# MELM Cache feasibility protocol

**Revision 1 · 6 December 2026 · Proposed for owner review.** Only Stage 0 static inspection has been performed. Acceptance margins, cache budgets and resource caps are proposed. Every GPU stage and any runtime modification require separate approval.

## Shared design

Pin checkpoint and shard hashes, GGUF quant, tokenizer and template, runtime commit, HIP target, kernel and precision choices, PLE and shared-weight placement, context, batch and microbatch sizes, seeds and sampling. Disable speculative decoding initially. Use full native demand keyed by request, token position, phase, layer and original expert ID, before cache remapping. Distinguish prompt prefill from decode, and cold from warm cache. Record complete independent requests and interleaving, including single-subject, mixed-subject and concurrent workloads. Freeze calibration and hold-out source/template groups, execution schedules, latency summaries, decision margins and priority rules before confirmation. Use paired request or session-cluster intervals on held-out differences. For concurrent workloads the independent unit is the session or schedule, rather than individual tokens. Power and interval precision are reviewed after the pilot. If the proposed caps cannot resolve the margins, record the comparison as inconclusive and return for review.

Reference comparisons have two purposes. **Matched capacity** asks whether a predictor saves stall time under the same hardware budget. **Matched performance** asks whether intact Qwen4 can run with lower VRAM while meeting latency and throughput requirements. Compare the larger-resident reference that can be qualified on the same device and a tuned conventional cache, with the same checkpoint, host page mode, context and backend. Without a valid larger-resident reference, report the H1 VRAM comparison as unverified.

## Stage 0 · Infrastructure assessment

Inspect immutable copies of the existing sources and wheel metadata. Inventory host placement options, demand-cache interfaces, trace fields, supported execution paths, alignment/scale handling, and any prediction hook. The static assessment is recorded separately. Before later execution, verify trace completeness, aligned features, reproducible native routing and a valid HIP baseline on a short isolated smoke. If current trace hooks cannot establish alignment or the cache backend is ineligible, stop and scope the smallest evidence collection change for review. [Pinned infrastructure assessment](03-infrastructure-and-resources.md)

## Stage 1 · Oracle headroom

Replay native demand with tuned static placement, LRU, LFU and the pinned demand cache. Start with proposed **512 MiB and 1 GiB expert-cache capacities**, or review adjusted values before confirmation if the real hardware or group topology cannot accommodate them. For comparisons, fix actual allocated device bytes, group and slot constraints, batch boundaries, copy concurrency, transfer rate and latency, initialization and eviction rules. Calibrate transfer service and execution windows with existing qualified measurements if available. Otherwise use a declared sensitivity range until separate calibration is authorised.

Use two future-aware comparisons. A relaxed future-aware lower-cost bound may assume perfect knowledge and favourable placement. It is for early rejection only. A feasible oracle uses the same capacity, per-group eligibility, copy queue, bandwidth, overlap windows and deadlines as the practical policies. Use an exact small replay window to check its planner where feasible, and label a heuristic oracle as such. Native prefill bypasses and other uncached computation have a common cost across policies and remain in the totals.

The primary replay metric is **exposed expert-transfer stall per decode token**, derived from transfer completion relative to native demand, including shared queue contention. Also report total uploaded bytes and unused prefetched bytes, late required bytes and cache pollution. An unused prefetch is a slice transferred then evicted, or left at end of the run, without serving native demand. Cache pollution is an otherwise avoidable demand miss after speculative fills displace useful slots, assessed against the same demand-only replay.

- **Advance:** The feasible oracle reduces mean exposed decode stall by at least **15% and 0.5 ms/token** versus the strongest conventional control at a reviewed capacity on the held-out target workload. The lower paired bound must exclude zero improvement. Specify which capacities and workload strata benefit and retain the absolute floor to avoid large percentages on negligible stalls.
- **Reject this predictive direction:** Even the favourable bound cannot clear both limits at reviewed capacities. Stop before training a predictor. A qualified generic cache may still help MC-H1.
- **Hold:** The relaxed bound passes but feasible replay fails, or timing estimates are too uncertain. Review timing or scheduler constraints before Stage 2. Do not infer attainable speed from oracle hit rate.

## Stage 2 · N-gram feature ablation

Hold model, trace split, scheduling algorithm, cache capacity, transfer budget, feature extraction cost cap and prediction deadline fixed. Use identical training data and matching predictor parameter count and allocated bytes, including hash dictionaries, sketches and subject prototypes. Record fit time and size. Separate prefill and current-token later-layer predictions. Do not supply future tokens, current-layer routing before it actually runs, test labels unavailable at inference, or feature tensors sampled after their claimed deadline.

| Comparison | Inputs |
| --- | --- |
| Conventional | Tuned recency and frequency and the pinned demand-cache policy |
| Router history | Native routes already observed for the request and permitted historical statistics |
| Token n-grams | Raw token bigrams and trigrams on the strongest history baseline |
| Subject history | Prompt-available subject prior plus routing history, including a semantic history control where feasible |
| Bucket IDs | Qwen4 head and bucket identities, compared with the same raw-token suffix and matched predictor budget |
| Learned rows | Actual learned row features or a frozen sketch, compared with raw n-grams, bucket IDs and a matched token representation |
| Contextual PLE | Gated PLE feature at its actual availability point |
| Early hidden state | Ordinary early state available at the same point; compare state alone with state plus PLE under the same budget |

Use a common cost-aware admission and eviction policy. Publish deadline-conditioned demanded-byte recall, exposed stall, queue delay, transfer volume, unused prefetches and pollution. Assess n-gram families on the pilot and nominate one primary learned-feature arm, baseline and deadline before held-out confirmation. Where a same-deadline hidden control exists, the candidate must beat it to attribute the gain to contextual PLE.

- **Provisional MC-H2 pass:** Accepted simulator mean exposed stall improves by at least **10% and 0.25 ms/token** over the strongest matched non-PLE control, with a positive paired lower bound, at the same cache and transfer caps. Total uploads may rise by at most **5%** and the p95 exposed-stall increase on mixed requests may be at most **5%**. Report these as separate checks and confirm them in the runtime stage.
- **Reject MC-H2 at tested budgets:** With adequate precision the learned arm fails to add meaningful value over raw n-grams, routing history or a matched early hidden-state predictor. If only bucket IDs win, record a useful lexical key and leave the learned-feature claim unestablished.
- **Stop before runtime work:** Failed or inconclusive Stage 2 does not authorise Stage 3. An approval can separately address a scoped information gap or a generic-only MC-H1 comparison.

## Stage 3 · Exact-routing runtime validation

Only proceed after Stages 1 and 2 pass and the owner approves the implementation and run. On every demand, use the same original quantized expert weights selected by the native router. Prefetch and eviction affect placement only. Misses wait for exact slices. Start with GPU execution for both hits and misses and CPU miss share zero. A separately labelled CPU-miss variant may qualify as a generic baseline after numerical validation.

Check same-input selected IDs, mixture weights, logits and deterministic output against the reference. Establish repeatability and numerical tolerance on the pinned backend before unblinding confirmation. A selected-ID mismatch, stale slot, missed copy, or correctness loss outside repeatability bounds fails the exact-routing design. Separate instrumented trace runs from timing runs.

Measure **peak device VRAM, peak host RAM and pinned memory, TTFT, mean and p95 inter-token latency, request throughput, upload volume, deadline misses, and cache pollution**. Run cold and warm cache, single and mixed subjects, and one versus two concurrent requests with identical scheduler settings and controlled arrival order. Cold means a fresh device expert cache with a specified host page state. Report host-cold startup separately from a cold device cache with warm host backing. Warm runs use fixed warm-up requests outside the measured window.

- **MC-H1 acceptance:** On the same device and host placement profile, at matched quality and parity, reduce measured peak VRAM by at least **15%** versus the reviewed larger-resident reference. Permit at most **10%** p95 TTFT or inter-token latency regression and **10%** aggregate throughput loss in each target workload. Report held-out paired intervals against the latency and throughput limits and repeated peak-memory measurements. A generic residency variant can independently satisfy H1.
- **MC-H2 runtime acceptance:** The learned-feature policy improves p95 decode inter-token latency by at least **10%** over the strongest matched generic predictor with a positive paired lower bound, at the same capacity and mixed-load guardrails. Stage 2's upload and exposed-stall guardrails still apply where measurable. Report TTFT and throughput regressions against the practical limits above.
- **Reject or hold:** A supported smaller working set that breaches the practical limits fails H1 at those settings. A replay benefit that disappears at runtime fails to establish H2. Missing instrumentation, reference capability or statistical resolution is inconclusive. Halt on parity failure, memory cap, invalid trace, paging-induced timing instability or approved compute cap.

## Stage 4 · Structural discovery

Use native demands, including misses and uncached requests, independent of what any predictor placed. Mine layer-specific expert groups and their optional PLE row associations on discovery sessions. Freeze group identities and score byte footprint, reuse distance, subject selectivity, paraphrase stability and deduplicated mixed-subject unions on disjoint sessions. Compare with global popularity, cheap token n-gram controls, and within-request co-activation. Where supported, compare usefulness for cache residency against ranking individual experts.

A candidate advances only if its grouping improves held-out byte coverage over a same-byte global or token-only group and the estimate survives source/format splits, with mixed unions still within a pre-reviewed budget. Publish misses and overlap. Reject a structural nomination if apparent specificity disappears after lexical or popularity controls, or if the joint footprint approaches the full expert bank. Stable groups may be submitted with evidence and manifests for a new NGS review. They confer no claim of causal sufficiency, permanent extraction or independent capability.
