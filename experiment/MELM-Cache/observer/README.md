# Phase B native observer

The observer links the existing HIP build at llama.cpp `8f50b1db9a53059029f35bb6ae0084c01cee7b0b`. It uses the public batch/decode API and the evaluation callback. Its output is raw behavioral observation. The feature report compares host readback completion against router callback ask time. Production transfer deadlines remain explicitly unknown, and the tool has no exporter to Phase A's timed replay schema.

## Build and CPU verification

From `experiment/MELM-Cache`, point `llama_vendor` at the pinned vendor checkout and `llama_lib_dir` at the existing wheel's `llama_cpp/lib` directory.

```sh
cmake -S observer -B artifacts/phase-b-build \
  -DLLAMA_CPP_SOURCE="${llama_vendor}" -DLLAMA_CPP_LIB_DIR="${llama_lib_dir}"
cmake --build artifacts/phase-b-build
ctest --test-dir artifacts/phase-b-build --output-on-failure
python3 -B -m unittest discover -s observer -p 'test_*.py' -v
```

The C++ core tests link only standard system libraries. The Python supervisor tests audit synthetic captures and exercise resource gates without loading the model. The native executable needs the matching ROCm image to load the HIP wheel and its transitive libraries.

## Capture contract

- `main.cpp` takes four immutable, whitespace-separated token-ID files representing the already tokenized and templated short prompt, short continuation, long prompt and long continuation. It accepts exactly 17, 16, 129 and 16 IDs, respectively. The owner-reviewed input manifest should identify the tokenizer/template and the text-to-token preparation. Continuations are teacher-forced.
- The harness reads tensor names and routing metadata from both GGUF shard headers, verifies the 40-layer trunk and excludes the MTP layer. It logs chunks and last-layer output rows before decode. Route tensors are checked for shape, type and strides, then reconciled against expected rows in each routed layer. Each explicit prefill chunk requests its last output, including the 64-, 48- and 17-token chunks of the long case. This is an observation schedule.
- The observer selects the raw PLE gather, layer-1 gated value, and preceding ordinary hidden-state output. It reads only selected token rows and independently reconstructs the 16 bucket IDs from the pinned metadata and token ledger, then checks those IDs against the gather input. Graph ordering, tensor visibility, alignment, timing and parity on real Qwen4 remain hardware-smoke checks.
- Two callback-off runs establish logit repeatability and argmax stability at selected positions. Route-only and feature-observed runs must match that envelope. Between route-observable runs the smoke screens for exact original IDs and mixture weights. Callback-off native IDs are unavailable. The smoke stops on missing nodes, coverage or parity failure and leaves a partial capture.
- The supervisor checks approved shard and library digests, records its own executable and input fingerprints, monitors elapsed time, device-level memory and swap counters, and audits the resulting JSONL. Sampling device memory is a guard, with incomplete coverage of transient peaks. It requires an exclusive slot. The model process has no server or network component. The separate ROCm container must enforce network and mount isolation.

## Read-only preflight and owner execution scope

```sh
python3 -B observer/supervise.py preflight --profile host29 \
  --device /sys/class/drm/card1/device --scratch /tmp
```

Select the sysfs entry matching the approved GPU's PCI identity. The host and child must refer to that same exclusive device. Before the GPU approval, the owner supplies the isolated window, verifies the mount targets and shard hashes, freezes the four token files and reviews the actual ROCm image compatibility. Use the supervisor's `run` entry point only in that approved window, with the separate container exposing one GPU, the reviewed checkpoint and libraries read-only, no service ports, and scratch writable. The `audit` entry point can review an existing `observations.jsonl` entirely offline.

| Profile | First-load free VRAM | Sampled device increment cap | Scope |
| --- | ---: | ---: | --- |
| `host29` | **14.25 GiB** | **14.0 GiB** | First proposed behavioral-observation smoke, pending qualification. |
| `host33` | **15.75 GiB** | **15.5 GiB** | Original observation profile, available only for a separately approved stronger comparison or alternate smoke. |

The memory rules preserve 0.25 GiB device headroom, at least 36 GiB available host RAM and 128 MiB free scratch. Keep the original one-load, eight-sequence and 15-minute GPU wall-time limits and the 16 MiB persisted output ceiling. The supervisor reserves up to 14 MiB for the raw capture and 1 MiB for runtime output, leaving room for the manifest. It stops on preflight failure, paging, timeout, memory or output breach, or observer failure and terminates only its own child. It never stops `rocm-AgentIShip`.

## Evidence for the lower-residency profile

The archived `srv-all-exps29-40.log` and `srv-all-exps33-40.log` both used 8,192-token contexts and a 128-token microbatch. They reported **11,573.95 MiB** and **13,177.95 MiB** of ROCm model buffers, respectively. The more aggressive profile moved **1,604 MiB (1.57 GiB)** from device model memory to ROCm host buffers, with total VRAM after load reported as **11.9 GiB** versus **13.4 GiB**. Phase B's `host29` profile preserves host PLE and the checkpoint, reduces context/microbatch to 2,048/64, and sets a conservative **14.0 GiB** device-increment budget pending a real smoke. These archived figures are allocation evidence rather than a measured Phase B peak.

Host placement can alter backend scheduling, numerical repeatability, synchronization, transfer timing and CPU memory pressure. A successful `host29` smoke would qualify trace collection for that profile. Transferring the traces as representative of the operational static deployment would require a reviewed cross-profile routing and output check. Timing and MC-H1 performance qualification still require the reviewed operational reference and same-device comparisons under the feasibility protocol. The lower-residency observer alone contributes no acceptance or performance calibration.

## CPU verification record

- The observer compiled and linked in the isolated worktree. The C++ CPU core test, five Python supervisor/audit tests, and all fifteen Phase A tests passed. Test inputs covered EOS reset, causal PLE rows, final-layer cropping, missing and misaligned routes, trace caps and refusal to infer production deadlines.
- The pinned ROCm image `sha256:c6648f6a60470959f5f9c653ce8397d72fc0adda455942b265a5f973c9ee5891` resolved the executable's dependencies and reached its argument validator in a temporary container with no GPU device nodes and no networking.
- The same image read both real GGUF headers from the existing `rocm-hf-cache` volume mounted read-only. The CPU-only `--inspect-shards` path confirmed **40 routed trunk layers (0–39), 256 experts, top-8**, and the normalized mixture-weight node family. It returned before backend initialization and model load. Full shard hashes remain a preflight check for the approved smoke.
- The latest read-only `host29` check observed **1.718 GiB free device VRAM**, **10.884 GiB available host RAM**, and **29,342 MiB free scratch** on the inspected host. The memory prerequisites were unmet at that snapshot. No service was stopped and no real-model inference or trace capture ran.
