# 10 — Fresh-Data Sampling Protocol (revision 2; to be frozen before any data access)

**Status:** protocol document only, approved in principle by the owner on 16 Nov 2026; revised 17 Nov 2026 (stream-window extension withdrawn; deduplication window justified; per-sequence group ids added for the cluster bootstrap of `11`). **The draw has not been performed. No new data has been accessed, tokenised or evaluated.** Execution needs separate authorization.

Purpose: every Step 0.5 gate (`11-step0.5-structural-protocol.md`) must run on sequences that no scoring, masking, validation or post-hoc analysis in v1–v3 or the worker lanes has seen. The existing subsets are all consumed: `score_0–4` (scoring, v2 singles), `eval[0:128]` (masking v1/v2), `eval[128:152]` (v3), `ref` (reference means). `eval[152:256]` stays **sealed** for a final confirmatory protocol that does not yet exist.

## 1. Sources (unchanged)
The five corpora, dataset repositories, configs and pinned revisions in `experiment/Scalpel-Method/step0-overlap/config.json` are reused without change: python and javascript (CodeSearchNet, rev `bd0cf261…`), biomed (PubMedQA `pqa_unlabeled`, rev `9001f285…`), maths (Hendrycks MATH, rev `21a56338…`), wiki (wikitext-103-raw-v1, rev `b08601e0…`). Tokeniser: the pinned `Qwen/Qwen3.5-0.8B` revision. Document iteration, group keys, minimum lengths and the 2,048-token document cap are exactly those of `prepare_data.py` (`iter_docs`, `build_corpus`).

## 2. Exclusion of used material (document level)
A *group* is the unit that `prepare_data.py` never splits across subsets: a repository (code), a PubMed id, a MATH problem, a wikitext article.
1. **Used groups are excluded.** For biomed, maths and wiki the group key equals the `doc_ids` recorded in `artifacts/data/<corpus>.manifest.json`, so exclusion is by manifest. For python and javascript the manifest records function URLs; the excluded set is every repository that contains any recorded URL (recovered by re-streaming the pinned dataset and mapping URL → `repository_name`). The exclusion list is written to `artifacts/data_fresh/excluded_groups.<corpus>.json` with counts, before sampling.
2. **Streaming window (extension withdrawn).** The fresh draw uses exactly the original `max_stream_docs` windows (60,000 code, 15,000 biomed, 7,500 maths, 4,000 wiki), so no document outside the already-pinned windows enters. Justification that this suffices: the need is 320 sequences × 512 tokens ≈ 164k tokens per corpus (plus `f_shuf`, a permutation of `f_dev`, no new documents); the original draw filled 7 subsets (917k tokens) from 400 python groups, 490 wiki, 2,486 biomed, 2,835 maths and 691 javascript groups, so 320 sequences need roughly 140 / 170 / 870 / 990 / 240 groups respectively, against unused pools of 2,374 / 3,320 / 12,514 / 4,260 / 4,970 (`groups_available − groups_used` in the manifests). Every pool exceeds its need by at least 4×, so an extension is unnecessary and is not made.

## 3. Deduplication and contamination checks
1. **Exact duplicate removal:** SHA-256 of normalised text (whitespace-collapsed) within the fresh pool, and against the normalised text of every document whose id is in the existing manifests.
2. **Near-duplicate removal:** a fresh document is rejected if any 50-token window of its tokenisation occurs in any existing token tensor (`artifacts/data/<corpus>.pt`, all subsets, all corpora) or in any already-accepted fresh document. Implemented by hashing all 50-token windows of the existing tensors into a set (about 9 M windows; CPU, minutes).
   *Justification of 50 tokens.* (a) Precedent: exact-substring deduplication of training data at a 50-token threshold is the published setting of Lee et al., "Deduplicating Training Data Makes Language Models Better" (ACL 2022, arXiv 2107.06499) [Reported; cited from memory, to be verified before freezing]. (b) Scale: with this tokeniser 50 tokens is roughly 35–45 words of prose or 150–200 characters of code, which is longer than recurring boilerplate (license headers, import blocks, PubMed section labels, MATH boxed-answer templates, typically 10–30 tokens) and so does not reject on boilerplate alone, and shorter than a paragraph, so a quoted or copied passage is caught. (c) Relation to the unit of measurement: a window is about 10% of one 512-token sequence; any shared span large enough to affect a per-sequence loss materially is caught, while chance 50-token collisions between independent documents are negligible at this vocabulary size. (d) The 20% rejection-rate halt in step 4 guards against the window being too short for a corpus (it would show as mass rejection, e.g. of code with long shared templates), in which case the window is reviewed, not silently raised.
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
- **Per-sequence group ids (new).** The manifest records, for every packed sequence, the list of document groups whose tokens it contains and the group that contributes the majority of its tokens. `11` uses the majority group as the cluster id for its document-level bootstrap and design-effect power rule. Packing can place the tail of one group and the head of the next in one sequence; such sequences are flagged, and the pilot reports what fraction they are (expected small, since documents are capped at 2,048 tokens and sequences are 512).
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
