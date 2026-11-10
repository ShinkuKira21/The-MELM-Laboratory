# Evidence Register

Labels: **[Verified]** primary source checked · **[Reported]** stated, not confirmed · **[Inference]** assessor reasoning · **[Speculation]** unsupported.

## Sources

| # | Source | Type | Access status |
|---|---|---|---|
| P1 | https://rikiyat.github.io/blog/weight-space-programming/ — "Sparks of Weight-Space Programming", Takehi, Teoh, Zhang, Khattab (MIT CSAIL), 2 Nov 2026 | Primary (blog/paper) | Read |
| P2 | https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming | Primary (model card) | Read |
| P3 | https://github.com/RikiyaT/lm_understand-logs | Primary (logs) | **Not examined** |
| P4 | https://huggingface.co/spaces/akhaliq/weight-space-programming-demo | Demo | Not examined |
| S1 | https://apidog.com/blog/gpt-6-astra-fixed-qwen3-5-0-8b-weights/ | Secondary | Read |
| S2 | https://medium.com/@mayhemcode/mit-let-gpt-6-edit-another-ais-brain-its-math-score-jumped-sixfold-a30bc3210a5b | Secondary | HTTP 403 — unread |
| S3 | https://www.reddit.com/r/Qwen_AI/comments/1xm9g7x/new_gpt6_astra_edited_0016_of_qwens_weights_and/ | Discussion | Not fetchable — unread |
| S4 | https://korben.info/en/astra-tweaked-qwen-weights-finish-reasoning.html | Secondary | HTTP 403 — unread |
| R1 | Repo: `documentation/research-paper/The Bottleneck of Monolithic LLMs.pdf` (H1–H3) | Internal | Read |
| R2 | Repo: `llm-direction.md`, `experiment/Scalpel-Method/architecture-2.2/next_steps.md`, `experiment/Scalpel-Method/architecture-6/README.md`, `documentation/architecture-3/independent-melm-augmentation.md` | Internal | Read |

## Verified findings (P1, P2)
- Qwen3.5-0.8B edited by "GPT-6 Astra" without gradient training; forward-pass feedback (50 passes).
- 131,072 weights (~0.016%) in `down_proj.weight`, layers 15 and 19; hashes published (P2).
- MATH-500 7.9→48.1%; GSM8K 13.8→67.1%; IFEval 21.0→62.3%; token-limit hits 93.0→33.1%.
- 10/25-pass budgets: 12.3% / 14.1% MATH-500.
- Gemma 3 270M: 6.8→7.7% MATH-500 (different sampling settings).
- Sycophancy undetectable from weights alone.
- Authors: "very early" results; edits "could not add an ability the model lacked".
- Model size and architecture unchanged.

## Reported claims (not independently confirmed)
- Independent re-run 51.0% MATH-500, 31.6% hitting limit (stated in P2; reproducer's own artefacts not examined).
- Secondary articles S2–S4 report the same experiment; content unread.
- "MIT let GPT-6 edit…" framing (S2 title) — affiliation confirmed in P1; framing not assessed.
- General-literature claims used in reasoning (task-localised circuits; pruning degradation beyond ~50%; small-model domain competence) — not cited to specific sources in this register.

## Inferences
- Edit is effectively rank-1 per matrix.
- Gain reflects loop suppression, not new capability.
- Direction is cross-domain (from IFEval gain); no ablation confirms causation.
- Residual-stream dependence prevents independent execution of extracted subgraphs.
- Embedding + unembedding at 27B ≈ 0.75B params ≈ 1.5 GB bf16 (dimensions assumed).

## Key uncertainties
- Astra version, settings, compute cost undisclosed.
- Direction-finding procedure and column selection undisclosed.
- No variance, error bars or problem counts in P1; reproduction base check used 25 problems.
- No evidence of transfer to other models or scales.
- Qwen3.8-27B architecture (vocabulary, hidden width, layers) unverified.

## Outstanding verification tasks
1. Examine P3 logs for the direction-finding procedure and run counts.
2. Confirm the independent reproduction from the reproducer's own artefacts.
3. Read S2–S4 for any claims beyond P1/P2.
4. Check P1's other experiments for any domain-specific (not failure-repair) edit.
5. Verify Qwen3.8-27B specifications and recompute the embedding-size estimate.
6. Cite specific sources for the general-literature claims listed above.
