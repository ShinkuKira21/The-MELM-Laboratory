# Qwen4 Expert Storage Manifest

The manifest inventories original expert weights in the pinned two-shard Qwen4-35B-A3B `UD-IQ3_XXS` checkpoint. It is a file-layout artifact for later MELM Cache work.

## Reproduce and check

From `experiment/MELM-Cache`:

```sh
python3 -B -m unittest discover -s expert-storage-manifest -p 'test_*.py' -v
python3 -B expert-storage-manifest/reproduce.py expert-storage-manifest/artifacts/rebuilt
```

The generator reads the existing frozen launch packet, checks the pinned parser revision, headers and GGML library, and compiles a small CPU metadata reader in temporary storage. It uses the pinned offline image, a read-only container root, read-only shard mounts, and no GPU device nodes. The parser uses `gguf_init_from_callback` with `no_alloc=true`. It caps and tracks `pread` offsets, then requires every read to end at or before the tensor data boundary. It builds GGML tensor descriptors without assigning storage. Full-file SHA-256 identities are inherited from the verified launch packet. The metadata run does not re-read weight payloads to hash them again.

## Read the manifest

- `artifacts/verified/expert-storage.json` gives three ranges for every `(layer_id, expert_id)` in the 40-layer trunk. Read `layers[layer_id].expert_ranges[expert_id].ranges` in the actual artifact. Shard indices are zero-based and offsets are absolute from the respective shard start. Each range is half-open and carries its length and alignment remainder. The tensor catalog records actual per-tensor GGML types, quant block sizes, dimensions, strides, and full physical extents.
- `artifacts/verified/gguf-metadata.tsv` records the pinned parser's header and tensor descriptors. `manifest.py` can rebuild the exact JSON from this TSV and the frozen packet without opening either GGUF. The audit sorts all exclusive intervals and checks their disjointness and exact coverage of each bank independently of the mapper.
- Router matrices and the independently gated shared expert belong to the layer's shared dependencies. Quantization scales embedded in an expert block travel inside its bytes. The pinned trunk has no separate routed `scale` or `input_scale` tensors. The schema can distinguish scalar sidecars shared across experts from verified per-expert sidecars. Fused gate/up banks would be one coupled range, and unsupported shapes or ambiguous expert-like sidecars appear as unresolved without a speculative expert offset.
- The second shard holds the shared learned PLE table. Its individual row selection depends on token history, so the catalog identifies the tensor extent and does not assign its rows to experts. The draft/MTP bank at original layer 40 is catalogued separately and does not enter trunk coverage. Other backbone storage is catalogued without asserting an exhaustive dependency closure for any expert.

## Cross-check and limits

The file origin follows `llama_model_loader::llama_tensor_weight` in `src/llama-model-loader.h`. Its range starts at GGUF data offset plus tensor offset. Qwen4's `build_layer_ffn` and `create_tensor_gate_up_exps` establish the gate/up/down roles and the fused alternative. The pinned expert cache in `src/llama-moe-cache.cpp` enumerates these same matrices and copies source weights at `expert_id * w->nb[2]` for `w->nb[2]` bytes. The generator validates that against GGML descriptor strides, GGUF tensor lengths, and independent quant block arithmetic. It checks optional scale shapes against the loader and cache conventions before attributing any bytes to an expert. The manifest preserves **32-byte GGUF tensor-start alignment**; disjoint byte intervals can still touch the same OS pages.

The physical ranges are serialized GGUF payloads. Runtime repacking, any backend-specific layout, a GPU upload representation, file-to-VRAM latency, page-cache behavior, or a standalone expert package remain outside this check. The manifest records no model execution or predictive evidence.
