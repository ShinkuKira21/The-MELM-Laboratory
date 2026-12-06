# NGS Step 0 · Weight-preserving conversion protocol

**Revision 2, 6 December 2026 · Ready for review.** The owner approved research formalisation and preparation. The margins, budgets and stop rules below are proposed for review. No experimental execution, model modification or confirmation-data access is authorised by this document.

## Objective and primary comparison

Can causal dependencies from Qwen4's learned n-gram lookup identify a compact set of original memory rows and MoE experts that can be exported as a subject module on a frozen shared core? The primary comparison is the joint NGS package against an equal-byte expert-only package and an equal-byte generic compression package. The deployment contains only the enabled packages and core. Weight-preserving means retained parameter values, quantisation data and logical IDs are unchanged. Restricting their availability can still change inference.

## Checkpoint, workloads and confirmation freeze

- Use one text-only Qwen4-35B-A3B checkpoint and quant. The existing Unsloth `UD-IQ3_XXS` is the first candidate, subject to verifying the on-disk artifacts and backend. Pin all shard hashes, tokenizer, template, runtime commit, backend, context, batch shape, precision, PLE placement, sampling and seed. Disable MTP and speculative decoding. Start each trial with fresh sequence state.
- Use four strata. The first two are narrow capabilities in different subjects. The third contains two independent tasks in one request. In the fourth, solving the second task requires using an output from the first. Cross wording and response format, include common-syntax prompts and repeated local token sequences in different contexts. Score a mixed request as a pass only if both parts and the required transfer are correct.
- Split by independent source or task family before drawing samples. Keep near-duplicates, paraphrases and templates in one split. Exclude pilot examples from confirmation. Evaluate all arms on the same cases. Fixed-continuation and free-generation runs are paired by case.
- Plan a pilot of 72 independent groups, with 24 per single-subject stratum and 12 per mixed stratum. Use paired pilot resampling to choose the smallest of 64, 128 or 256 groups per stratum that gives at least 80% power for the reviewed primary margins after multiplicity adjustment. If the largest option is underpowered or exceeds the resource cap, return for review before opening confirmation. Freeze prompts, scorers, selectors, cluster keys, endpoints, contrast signs, budgets, input hashes and analysis code before confirmation. Use source-group paired intervals and Holm adjustment within each gate family. Use one-sided 95% bounds for prespecified superiority and non-inferiority contrasts.

## Gate 0 · Parity and native dependency budget

Prove exact selected IDs and intact tensor values on the full repack, with a backend-specific logit tolerance fixed by repeat-run parity in the pilot. Check prompt and decode separately. Record original row IDs by head and native expert IDs by layer before cache remapping. Capture expert weights and the first missing dependency during fixed-continuation replay. Log full request footprints on representative free generation, including prompt, outputs and mixed requests.

Compute deduplicated stored bytes by union of required rows and experts, including quantisation data, indexes, and shared dependencies. Report cumulative and marginal bytes by token position and request count. Charge the shared core once, and show both individual and combined package sizes against the **full text deployment for the pinned quant, with the same optional components excluded**. The proposed ceilings are **75%** of baseline bytes for core plus one subject and **85%** for core plus the deduplicated two-package union. Those ceilings include metadata. Use observed coverage on the pilot as an optimistic bound and check generalisation on confirmation.

If the trace closure exceeds the ceiling, exact native-route preservation at that ceiling fails for those traces. Proceed to the causal stage only if pilot-only restricted replay under a preregistered miss policy finds a credible quality-preserving package within budget. Record exact-closure failure separately. A routing miss under a strict closure policy is a failed trial. The bounded restricted mode may select a different eligible top-k under native weighting and must explicitly account for any absent row through one fixed, reviewed operator. Neither mode may fetch excluded weights. If neither path is credible, stop before expensive interventions.

## Gate 1 · Causal memory–expert dependency

1. Hold recipient token IDs, positions and context fixed. Replace a candidate group of gathered rows with plausible matched donor vectors, then restore its original values. Compute gates and convolution in the recipient context. Use same-input replay, sham restore, same- and cross-subject donors, and a frequency/collision-matched row group. Record hash head and original bucket ID. Single frequent buckets are negative controls.
2. Cross original and substituted memory with the native expert IDs and mixture weights captured under both conditions at the nominated layer. When imposing a captured route, recompute experts from the current hidden input. Compare against the native route and verify forced native-route replay. Reset the sequence between arms.
3. Cross memory restoration with retaining or suppressing the candidate expert group, using a matched same-layer, activation-norm control. The primary causal estimate is the paired interaction on gold-answer log-probability per scored token, oriented so positive means the memory restoration helps more when the nominated experts remain available. Proposed gate requires a positive adjusted lower confidence bound against the matched expert control in both subject strata. Also require a positive restoration effect against the matched row control. Report task pass rates and effects that travel through shared computation separately. Stop the joint-extraction claim if this gate fails.

## Gate 2 · Isolated export and controlled evaluation

Materialise a core and separately loadable banks for both subjects. Prove parity with the matching in-memory restricted reference before task evaluation. Run each artifact in an environment with no readable parent checkpoint or external weight fallback. Audit bytes and mounted files. A failed isolation audit invalidates the run.

Evaluate core only, core plus rows, core plus experts, joint package, wrong-package swap, both packages together, and the full text model. Mount the mixed-task union before prefill and hold it fixed during generation. Use the same two package manifests from the single-subject arms. Compose independent and dependent mixed requests as separate co-primary strata.

- **Expert-only control.** Give expert selection access to the full PLE during discovery. At deployment, use the full PLE when it fits the matched byte cap. Otherwise use the shared plus generic row policy fixed before selection, and report the full-PLE variant separately as over budget. The control's subject-specific selection operates on experts only.
- **Generic control.** Freeze a domain-agnostic policy using frequency-selected rows and interaction-aware expert pruning where supported. If HOPE is unavailable for the pinned artifact, document the implementation dependency and use a predeclared REAP fallback. Match discovery data size, compute envelope, quant, context, miss policy and total retained bytes across arms. Match within 1% of the smaller artifact, or compare at a common predeclared budget across a retention curve. Charge the core, retained rows, expert banks, indexes, and any alignment or scales to every arm.
- **Routing divergence.** With fixed continuations, measure first missing lookup and expert, native top-k agreement, mixture-weight differences and divergence by layer and token. A route change has no automatic task verdict.
- **Functional capability.** Use free generation and deterministic task graders. Report paired task pass rates, both individual subtask scores on mixed requests, invalid-response rate, and cap failures. Report next-token loss as a secondary diagnostic. A missing dependency that terminates a request counts as a task failure.

## Gate 3 · Acceptance and decision

| Requirement | Proposed acceptance rule |
| --- | --- |
| Task retention and composition | Joint package task pass rate is non-inferior to full Qwen4 within **5 percentage points**, assessed by adjusted paired lower bounds in each of the four strata. The dependent mixed stratum has its own gate. |
| Incremental NGS value | Point estimate is at least **5 percentage points** above each matched control on the prespecified equally weighted four-stratum task score, and the adjusted paired lower bound for each difference exceeds zero. Also report stratum estimates and whether any capability regresses materially. |
| Physical conversion | Repack parity and isolation audit pass. Retained values agree with the parent artifact. Core-plus-package and union fit the Gate 0 byte ceilings. |
| Practical memory benefit | At matched task quality, peak device VRAM is at least **10% lower** than the pinned full text model under the same context, device and placement policy. Report host RAM and offload baseline separately. A full reference unable to fit on the same device leaves this gate unverified. |

If Gate 3 supports functional conversion but misses the VRAM comparison, report conversion evidence and leave the deployment claim open. If the joint package matches controls without surpassing them, report any modularity observed without claiming a benefit from NGS. If mixed subjects fail, do not generalise single-subject results. An inconclusive or failed gate does not change the frozen dense Scalpel findings. Any protocol extension, limited adaptation or architectural reconstruction needs its own review.
