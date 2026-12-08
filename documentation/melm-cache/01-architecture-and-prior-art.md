# MELM Cache architecture and prior art

## Proposed runtime contract

Keep the Qwen4 text backbone, routing, normalisation and model values fixed. Use host RAM as the complete backing store for offloaded routed experts. Keep a bounded cache of original quantized expert slices on the GPU. An entry is identified by checkpoint, layer and original expert ID, with the original layout and quantisation metadata. The scheduler can issue speculative transfers and retain or evict eligible slices. The native router determines the actual demand. A miss waits for that exact slice; an unready copy cannot become a cache hit. Pin slots until their asynchronous copies and consumers finish. Keep PLE placement, shared-expert placement and device arithmetic fixed across the primary comparison.

The first experiment should prefetch individual experts. Subject-specific groups can be tested later against individually ranked transfers at the same byte budget. A group pays for all its bytes, including experts loaded unnecessarily or evicted before their first use.

## Signal and deadline limits

Qwen4's hash addresses and raw lookup vectors are deterministic functions of the relevant token suffix and addressing state when weights are fixed. Therefore hash IDs add no information conditional on a predictor that already sees the complete suffix and addressing state. A fixed learned vector may nevertheless help a finite predictor through useful representation, sharing, size or speed. Contextual PLE gating additionally depends on hidden state, so its comparison needs the ordinary hidden-state feature at the same graph point. [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Pinned Qwen4 implementation](https://github.com/ggml-org/llama.cpp/blob/8f50b1db9a53059029f35bb6ae0084c01cee7b0b/src/models/qwen4exp.cpp)

| Feature availability | Practical consequence |
| --- | --- |
| Known prompt tokens, or the current decode token after it has been sampled | Raw n-grams and bucket IDs can be computed early. Future decode tokens are unavailable in the primary experiment. |
| Lookup rows gathered or an offline sketch indexed by already observed bucket IDs | The raw learned representation is usable only at its real availability time. Charge sketch storage, lookup and movement costs. A bucket unseen during training needs a specified fallback feature. |
| Contextual PLE feature in the second layer | The gated contribution may help for later layers, with less lead time. The ordinary early hidden-state control must be aligned to the same deadline and comparable extraction cost. |
| Observed native routes and prompt subject prior | Use only routes already emitted for the request or eligible historical sessions. A subject prior computed from the prompt can warm the cache; label availability and classifier cost must match deployment. |

A prediction helps when a requested slice completes transfer before the native demand and would have been late under the control. Extra transfers consume bandwidth, and premature fills can evict useful weights. A finite transfer link, slot layout, staging buffers, batching and concurrent requests constrain every policy. As an illustration, 40 layers × eight misses × about 1.77 MB per expert would require roughly 566 MB per generated token if every miss were uploaded. At an assumed 12 GB/s this is about 47 ms of transfer before overlap. This is an upper-traffic example for those assumptions, not a measured result. Use the pinned tensor strides, cache groups and transfer timings for replay.

## Closest precedents

| Prior art | Relevance |
| --- | --- |
| [MoE-Infinity](https://arxiv.org/abs/2401.14361) and [ProMoE](https://arxiv.org/abs/2410.22134) | Request activation traces, expert caching and proactive prefetch already exist. They motivate strong recency and routing-history controls. |
| [DoMoE](https://ijcai.org/proceedings/2026/657) | Domain-conditioned expert prediction is established prior art. It uses domain-specific routing tables and semantic historical matches. |
| [SpecPrefetch](https://arxiv.org/abs/2607.24787) and [pre-attention prediction](https://arxiv.org/abs/2511.10676) | Predictive transfers can be separated from native selection. Early hidden-state features provide a direct competing signal. |
| [Fiddler](https://arxiv.org/abs/2402.07033) | Host-side expert execution can avoid some uploads. It is a distinct runtime baseline because the arithmetic path may differ. |
| [Engram](https://arxiv.org/abs/2601.07372) and [OpenMoE](https://arxiv.org/abs/2402.01739) | Learned lookup gives early conditional memory. Strong lexical routing effects in OpenMoE make raw-token controls necessary. Findings on those checkpoints do not determine Qwen4's expert demand. |

No verified result in this review establishes an incremental PLE feature gain on Qwen4 under matched budgets. The candidate research contribution is that specific gain, together with a reproducible way to use unbiased native-demand traces to nominate structural dependencies. Cache hits, subject association and co-activation alone cannot establish causal importance or a permanent module.
