# Phase B host29 launch packet 01

**Owner review only, 7 December 2026.** Scope is one isolated behavioral capture for native expert-demand coverage, PLE availability observations and inference parity. It supplies no performance calibration or Stage 1 evidence.

## Frozen inputs

Use the files in this order for `supervise.py run --tokens`.

1. `short_prompt.tokens` (17)
2. `short_decode.tokens` (16)
3. `long_prompt.tokens` (129)
4. `long_decode.tokens` (16)

`inputs.json` contains the exact source text, embedded-template SHA-256, tokenizer settings, token counts and file digests. The pinned llama.cpp vocabulary-only path tokenized both cases. The short case splits a single rendered chat at token 17 because a complete chat prompt from this template exceeds that length even with an empty user turn. Its teacher-forced continuation can contain template tokens. The long case uses the full rendered prompt and a verified token-prefix boundary. Neither case uses generated continuations.

## Isolated mount plan

Use the locally present ROCm image by digest in `launch.json`, with offline networking, a read-only root filesystem and no service ports. A CPU-only container verified that binding the two blob files to the exact split filenames under `/checkpoint` presents both files read-only. Mount only those two files, the reviewed executable and supervisor, the pinned library directory, this packet and one fresh writable scratch directory. The arguments in `launch.json` are for that proposed container layout.

Reconfirm the approved PCI device and render node just before execution. This packet observed PCI `0000:03:00.0` and `renderD128`. Expose only its render node and KFD, with a matching ROCr visibility filter. The issued container must enumerate that one intended device as `ROCm0`. Keep all services and NGS outside the slot. The numerical preflight is a snapshot and does not establish slot ownership or grant GPU execution.

## Preconditions and caps

Owner approval is still required for the single capture, exact content hashes, and exclusive GPU window. Repeat preflight before load. Require 14.25 GiB free VRAM, 36 GiB available host RAM and 128 MiB free scratch. Retain 14.0 GiB sampled device increment plus 0.25 GiB device headroom, one model load, eight sequences, 15 minutes of GPU wall time and 16 MiB persisted output. Use the existing supervisor stops for resource limits, paging, observer failure, and timeout. Keep any partial result and exit without a second attempt.

Full SHA-256 verification reads the weight files and can warm their host page cache. This capture does not certify cold disk or warm page-cache performance. Any later file-backed n-gram prefetch evaluation should measure those conditions separately under its own review.

## Verification record

Both full SHA-256 hashes match the pre-existing content-addressed labels in the alternate local cache for the same immutable snapshot. The named Docker volume uses different object labels for the same shard inodes. Those labels fail SHA-256 comparison and are used only to locate the files. The actual byte hashes and both local identities are recorded in `launch.json`. The check used only local evidence.

All five pinned library digests matched, and the supervisor unit suite passed all five tests. The offline image resolved the pinned vocabulary helper, rendered token IDs through the pinned vocabulary, and exposed Python 3.12.3 for the observer supervisor. The `run --help` and `audit --help` entry points completed with no GPU devices. The recorded hardware snapshot passed the numerical preflight.
