# 10 — Fresh-Data Sampling Protocol (frozen before any data access)

**Status:** protocol document only, approved in principle by the owner on 16 Nov 2026 (documentation-only boundary). **The draw has not been performed. No new data has been accessed, tokenised or evaluated.** Execution needs separate authorization.

Purpose: every Step 0.5 gate (`11-step0.5-structural-protocol.md`) must run on sequences that no scoring, masking, validation or post-hoc analysis in v1–v3 or the worker lanes has seen. The existing subsets are all consumed: `score_0–4` (scoring, v2 singles), `eval[0:128]` (masking v1/v2), `eval[128:152]` (v3), `ref` (reference means). `eval[152:256]` stays **sealed** for a final confirmatory protocol that does not yet exist.

## 1. Sources (unchanged)
The five corpora, dataset repositories, configs and pinned revisions in `experiment/Scalpel-Method/step0-overlap/config.json` are reused without change: python and javascript (CodeSearchNet, rev `bd0cf261…`), biomed (PubMedQA `pqa_unlabeled`, rev `9001f285…`), maths (Hendrycks MATH, rev `21a56338…`), wiki (wikitext-103-raw-v1, rev `b08601e0…`). Tokeniser: the pinned `Qwen/Qwen3.5-0.8B` revision. Document iteration, group keys, minimum lengths and the 2,048-token document cap are exactly those of `prepare_data.py` (`iter_docs`, `build_corpus`).

## 2. Exclusion of used material (document level)
A *group* is the unit that `prepare_data.py` never splits across subsets: a repository (code), a PubMed id, a MATH problem, a wikitext article.
1. **Used groups are excluded.** For biomed, maths and wiki the group key equals the `doc_ids` recorded in `artifacts/data/<corpus>.manifest.json`, so exclusion is by manifest. For python and javascript the manifest records function URLs; the excluded set is every repository that contains any recorded URL (recovered by re-streaming the pinned dataset and mapping URL → `repository_name`). The exclusion list is written to `artifacts/data_fresh/excluded_groups.<corpus>.json` with counts, before sampling.
2. **Streaming window.** The original draw saw only the first `max_stream_docs` documents of each stream (60,000 code, 15,000 biomed, 7,500 maths, 4,000 wiki). The fresh draw continues from the same stream but may extend the window (to 120,000 / 30,000 / all / 8,000) because the unused pool must be large enough; the window used is recorded. Availability from the original windows alone: python 2,374 unused groups, javascript 4,970, biomed 12,514, maths 4,260, wiki 3,320 (from `groups_available − groups_used` in the manifests), which already exceeds the need below.

## 3. Deduplication and contamination checks
1. **Exact duplicate removal:** SHA-256 of normalised text (whitespace-collapsed) within the fresh pool, and against the normalised text of every document whose id is in the existing manifests.
2. **Near-duplicate removal:** a fresh document is rejected if any 50-token window of its tokenisation occurs in any existing token tensor (`artifacts/data/<corpus>.pt`, all subsets, all corpora) or in any already-accepted fresh document. Implemented by hashing all 50-token windows of the existing tensors into a set (about 9 M windows; CPU, minutes).
3. **Cross-corpus leakage:** the same check is applied across corpora (e.g. a MATH problem quoted in a wiki article), with the same window length.
4. **Reporting:** counts of documents rejected at each step are written to the manifest. A rejection rate above 20% at step 2 for any corpus halts the draw for review (it would indicate the window length or source is wrong, not that the data is unusable).

## 4. Partitions, sizes and seeds (frozen)
| Subset | Sequences × tokens | Role | Who may read it, and when |
|---|---|---|---|
| `f_dev` | 128 × 512 | discovery, pilots, σ estimation, greedy construction | Step 0.5 parts S1–S3 before gates are fixed |
| `f_conf` | 192 × 512 | **gate measurements only** | read for the first time after the gate file (`gates.frozen.json`) is hashed into the freeze; never used for any choice |
| `f_shuf` | 128 × 512 | vocabulary control | derived from `f_dev` by a per-sequence token permutation, seed below; built at draw time, not later |
| `eval[152:256]` (existing) | 104 × 512 | sealed | nobody, until a separate final-confirmation protocol is approved |

- Seed: `20261116` for the group shuffle, `20261116 + 1` for the shuffle control permutation. Both recorded in `config_fresh.json`.
- Group order after shuffling is consumed sequentially: `f_dev` first, then `f_conf`, so the two partitions are group-disjoint by construction (same mechanism as the original subsets).
- 192 is the cap on gate sample size set by Step 0.5's power rule; if a pilot says more than 192 sequences are needed, the protocol stops and reports rather than drawing more.

## 5. Freeze and artifacts
- `config_fresh.json` (sources, exclusion rule, dedup parameters, partitions, seeds, window sizes) and `prepare_data_fresh.py` are committed **before** the draw and their hashes recorded.
- Outputs: `artifacts/data_fresh/<corpus>.pt` (tensors), `<corpus>.manifest.json` (sha256 per subset, doc ids, group counts, rejection counts, window used), `excluded_groups.<corpus>.json`. Tracked copies of the manifests (not tensors) go under `results/`.
- Step 0.5's `freeze.json` includes the sha256 of every fresh tensor and manifest, so any later change is detected (exit 3, as in v1–v3).
- No model weights are loaded by the draw; only the tokeniser. No GPU.

## 6. What this protocol does not do
- It does not re-draw or alter the existing subsets, manifests or any frozen artifact.
- It does not unseal `eval[152:256]`.
- It does not evaluate anything; building `f_shuf` is a permutation, not a measurement.
- It makes no claim about distribution match between fresh and original draws beyond "same source, same rules, later in the same stream"; Step 0.5 reports baseline losses on `f_dev` next to the original `eval` baselines as a drift check (descriptive).
