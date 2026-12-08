# N-Gram-Guided Scalpel (NGS)

**Programme status, 6 December 2026.** Research formalisation and experimental preparation are approved. Step 0 revision 2 is ready for review. Its numerical gates and resource limits are proposals for that review. Execution, including GPU work, requires separate approval. No NGS experiment has run.

**Can Qwen4's learned n-gram retrieval guide the extraction of compact, subject-specific memory and computation modules that preserve capability on a shared MELM backbone?**

NGS starts from a native intervention point in Qwen4. Trace which learned n-gram rows are retrieved, test whether changing those rows changes downstream expert computation, then test whether a compact group of rows and experts can recover the capability together. NGS uses the lookup to guide the cut and a physically loadable package to test whether the cut works.

| Claim | Current evidence |
| --- | --- |
| Qwen4 separates learned lookup from routed expert computation. | Verified in the release configuration, llama.cpp forward graph, and existing GGUF loader metadata. |
| Lookup contributions can reach downstream routers and expert inputs. | The forward graph provides a causal path. Its practical effect on a capability is unmeasured in NGS. |
| A small row-and-expert package could recover a capability. | Working hypothesis. Stable routing may still accompany changes in expert outputs. Shared computation may also account for recovery. |
| NGS can improve subject-specific quality at a given memory budget. | Open. Requires expert-only and generic controls and measured residency. |

The first useful result would be a small, physically loadable row-and-expert package that restores a held-out capability better than an equal-byte expert-only package on the same frozen core, with excluded weights unavailable. Broad subject modules require additional evidence from mixed requests, package swaps, and independent maintenance.

## Programme sequence

1. **Weight-preserving conversion.** Use Qwen4's native learned lookup and MoE execution as the machinery for MELM. Preserve original stored parameter values and logical identities. Test whether a shared core and independently loadable subject banks preserve capability when excluded weights are physically absent. Step 0 covers the byte screen, causal dependencies, extraction parity, and composition at this level.
2. **Limited adaptation.** Consider module-local lookup residuals, router adjustments, or expert adapters only if Step 0 identifies compact packages with bounded, repeatable failure modes. A separate protocol would freeze the shared core and test whether adaptation repairs those failures without harming another package.
3. **Architectural reconstruction.** Consider a revised hashing scheme, module interface, or distilled backbone if dependencies are too distributed or the shared-core floor is too large. Revisit the architecture under a separate proposal and approval.

Generic offloading is a deployment control. The programme's outcome depends on the behaviour of an isolated model and its subject modules, with resource measurements taken after the functional tests.

## Reading order

1. [Architecture and evidence](01-architecture-and-evidence.md) covers the verified Qwen4 mechanism, prior MELM evidence, and relevant literature.
2. [Step 0 revision 2](02-step-0-protocol.md) defines the experimental design, acceptance gates, and stop rules.
3. [Implementation and execution plan](03-implementation-and-execution-plan.md) specifies the harness, isolated deployment, resource envelope, and review checkpoints.
4. [Independent assessment register](04-independent-assessments.md) records Google AI Mode and Z.ai's contributions, checks against primary sources, and unresolved claims.

The frozen Scalpel findings and the four-lane synthesis remain the historical baseline. NGS asks which components belong together before a deployment chooses where to keep them. [Frozen Scalpel findings](../../scalpel-feasibility/09-step0-v3-results.md) · [Four-lane synthesis](../../scalpel-feasibility/program/synthesis-01-lanes-A-B-C-D.md) · [Tiered residency proposal](../../heterogeneous-integration/architecture-proposal.md#a1--routed-heterogeneous-specialists-with-tiered-residency-routing-level)
