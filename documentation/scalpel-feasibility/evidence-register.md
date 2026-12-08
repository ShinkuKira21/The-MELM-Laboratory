# Evidence Register

Labels: **[Verified]** primary source checked · **[Reported]** stated, not confirmed · **[Inference]** assessor reasoning · **[Speculation]** unsupported.

## Sources

| # | Source | Type | Access status |
|---|---|---|---|
| P1 | https://rikiyat.github.io/blog/weight-space-programming/ — "Sparks of Weight-Space Programming", Takehi, Teoh, Zhang, Khattab (MIT CSAIL), 2 Nov 2026 | Primary (blog/paper) | Read |
| P2 | https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming | Primary (model card) | Read |
| P3 | https://github.com/RikiyaT/lm_understand-logs | Primary (logs) | Main README and Experiment 8 README reviewed by Fable 5.2; raw turn-by-turn logs not inspected |
| P4 | https://huggingface.co/spaces/akhaliq/weight-space-programming-demo | Demo | Not examined |
| S1 | https://apidog.com/blog/gpt-6-astra-fixed-qwen3-5-0-8b-weights/ | Secondary | Read |
| S2 | https://medium.com/@mayhemcode/mit-let-gpt-6-edit-another-ais-brain-its-math-score-jumped-sixfold-a30bc3210a5b | Secondary | HTTP 403 — unread |
| S3 | https://www.reddit.com/r/Qwen_AI/comments/1xm9g7x/new_gpt6_astra_edited_0016_of_qwens_weights_and/ | Discussion | Not fetchable — unread |
| S4 | https://korben.info/en/astra-tweaked-qwen-weights-finish-reasoning.html | Secondary | HTTP 403 — unread |
| L1 | arXiv abstracts of nine cited papers, incl. MatFormer, Flextron, Jin et al. | Literature (abstracts only) | Reviewed by Fable 5.2; full texts not read |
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

## Findings from Fable 5.2 source review (P1, P3 READMEs, L1 abstracts)
Attribution: these rest on Fable 5.2's reading of the named sources, not on independent inspection in this register.
- [Verified, P3] Logs identify the editor as `gpt-6-astra` run through Codex CLI at maximum reasoning effort.
- [Reported, P3] The 50-pass experiment took 158 turns and 20.3 hours.
- [Verified, P3] Turn-by-turn logs are published (contents not inspected).
- [Verified, P3] Documentation specifies samples per benchmark problem (e.g. four per MATH-500 problem).
- [Verified, P3] The 10-pass experiment is explicitly described as a rank-one intervention; the 25- and 50-pass edits are not so described.
- [Verified, P3] The 10-, 25- and 50-pass runs produced different interventions.
- [Verified, P3] Some runs are omitted from the published logs.
- [Verified, P3] Experiment 8 does not demonstrate domain-specific extraction.
- [Verified, P3] Experiment 3 used separately trained tiny models, not domains isolated within one pretrained model.
- [Verified, L1] MatFormer and Flextron train nested/elastic models; they do not demonstrate cheap extraction of nested modules from existing pretrained models. (Model compression / elastic training ≠ conditional computation ≠ MELM's independently executable domain modules.)
- [Reported, L1] Jin et al.'s results suggest fact-recall degradation is associated with reduced model size, including in models trained from scratch.

## Reported claims (not independently confirmed)
- Independent re-run 51.0% MATH-500, 31.6% hitting limit (stated in P2; reproducer's own artefacts not examined).
- Secondary articles S2–S4 report the same experiment; content unread.
- "MIT let GPT-6 edit…" framing (S2 title) — affiliation confirmed in P1; framing not assessed.
- General-literature claims used in reasoning (task-localised circuits; pruning degradation beyond ~50%; small-model domain competence) — not cited to specific sources in this register.

## Inferences
- The 50-pass edit's rank structure is unknown; only the 10-pass edit is documented as rank-one (P3) and this is not generalised.
- Gain reflects loop suppression, not new capability.
- Direction is cross-domain (from IFEval gain); no ablation confirms causation.
- Residual-stream dependence prevents independent execution of extracted subgraphs.
- Embedding + unembedding at 27B ≈ 0.75B params ≈ 1.5 GB bf16 (dimensions assumed).

## Key uncertainties
- Astra version/settings/compute now partly documented (P3); compute for 10/25-pass runs and token cost not recorded here.
- Direction-finding procedure and column selection: logs published, but not yet inspected.
- Samples per problem documented (P3); variance/error bars not confirmed. Omitted runs leave selection effects possible. Reproduction base check used 25 problems.
- No evidence of transfer to other models or scales.
- Qwen3.8-27B architecture (vocabulary, hidden width, layers) unverified.

## Outstanding verification tasks
1. Inspect P3 raw turn-by-turn logs for the direction-finding procedure; identify which runs are omitted and why.
2. Confirm the independent reproduction from the reproducer's own artefacts.
3. Read S2–S4 for any claims beyond P1/P2.
4. Done for Experiments 3 and 8 (neither shows domain extraction within one pretrained model); check remaining experiments.
5. Verify Qwen3.8-27B specifications and recompute the embedding-size estimate.
6. Cite specific sources for the general-literature claims listed above (L1 abstracts partly cover small-model fact recall; read full texts and record arXiv IDs).
