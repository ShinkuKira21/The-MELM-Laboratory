# Independent assessments and source checks

**Record, 6 December 2026.** Google AI Mode received the literature, mathematics and novelty brief. Z.ai received the adversarial brief and, after disputing the model release, received a follow-up with independently verified implementation facts. The user completed Z.ai's security challenge and the final response was collected. These are separate assistant assessments. Neither was an independent experiment or a source of Qwen4 measurements. Google AI Mode is the default for future lead discovery because it supplied useful source leads without the verification interruption. Primary sources and direct code checks determine what enters the evidence base.

## Google AI Mode · Literature, mathematics and novelty

| Assessment | Disposition |
| --- | --- |
| Deterministic lookup makes row addresses observable. Multi-head collisions, downstream mixing and shared context complicate subject ownership. | Supported as an architectural distinction. Fixing the relevant token input and hash state fixes the logical bucket ID. Changing the retrieved vector can still change the forward pass. [Qwen4 implementation](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/qwen4exp.cpp) |
| Conversion necessarily requires changing weights or re-indexing. | Overstated. A logical key can resolve to a new physical location while returning the original value. Exact reuse also requires retaining the relevant quant data. Deleting required rows or experts is a separate intervention. |
| Collision probabilities and the claimed universal consequence of collision noise. | Unverified for Qwen4. Independent, uniform hash assumptions and downstream outcomes were not established. Use measured bucket occupancy, matched sequences and causal interventions. |
| Engram-style lookup is a complementary source of capacity, and structured expert grouping is relevant. | Supported as related work. Engram's reported allocation curve is an experimental finding about its setup. It provides no universal guarantee of subject modules. HOPE and related structured pruning give strong expert controls. [Engram](https://arxiv.org/abs/2601.07372) · [HOPE](https://arxiv.org/abs/2609.18916) · [Structure-preserving expert pruning](https://arxiv.org/abs/2610.41236) |

Follow-up source checks found closer precedents than the general novelty framing. COUNT demonstrates inference-time domain table swaps using corpus counts. EngramEdit edits learned memory under a frozen backbone and accounts for interference from reused rows. Domain-conditioned expert pruning has already been demonstrated on OLMoE. The open contribution is **causal lookup-guided co-selection of original learned rows and experts, verified in physically isolated, composable packages against equal-byte controls**. This search did not establish exclusivity or priority. [COUNT](https://arxiv.org/abs/2610.20456) · [EngramEdit](https://arxiv.org/abs/2610.10533) · [Domain-conditioned expert pruning](https://arxiv.org/abs/2612.01722)

## Z.ai · Adversarial assessment

| Assessment | Disposition |
| --- | --- |
| Deterministic addresses carry lexical correlations and do not provide their own causal counterfactual. | Supported. Given the token history and addressing state, bucket identity provides no additional independent subject information. A matched retrieved-vector intervention holds those inputs fixed. |
| Removing an early expert can alter later hidden states and top-k selection. Mixed-subject generation can increase dependency demand. | Plausible and testable. The graph allows propagation and near-ties can flip selections. A cascade or expansion to most weights is unmeasured on the target workloads. Mount the union before prefill and measure routing divergence separately from task loss. [Qwen4 graph](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/qwen4exp.cpp) |
| Expert overlap above roughly 85% bounds the marginal contribution near 3% of FLOPs. | Unsupported. Overlap provides neither a FLOP estimate nor a causal or quality bound. Use it descriptively and measure bytes, expert effects and task performance separately. |
| A generic bucket ablation with similar cross-subject loss falsifies the main hypothesis. | Unsupported as a general conclusion. It is a negative control. A causal gate requires matched removal and restoration of candidate groups and distinct tests of their expert dependence. |
| Finite traces establish no exact equivalence beyond the sampled executions. | Valid evidence limitation. A compact closed dependency set for a specified workload remains possible. Treat trace closure as an optimistic bound and validate with unseen free generation. |
| MELM collapses into existing offloading or expert pruning. | A credible null explanation. The discriminating comparison is isolated joint packages versus equal-byte expert-only and generic packages, including dependent mixed-subject tasks. Domain-aware offloading is a runtime comparison. [DoMoE](https://ijcai.org/proceedings/2026/657) |

## Agreed limitations and resulting protocol changes

Both assessments highlighted lexical and collision confounding, context-dependent downstream computation, and the gap between finite routing observations and general capability. The revised protocol uses a **byte-budget screen**, **matched row restoration**, **expert-output interventions**, and **required mixed-subject composition**. It measures routing and task outcomes independently and prohibits hidden access to the original checkpoint in restricted deployment. These are proposed validation choices derived from the assessments and primary-source checks. They are not observations about how Qwen4 will perform. [Step 0 revision 2](02-step-0-protocol.md)
