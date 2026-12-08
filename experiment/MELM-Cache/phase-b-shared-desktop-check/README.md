# Phase B shared-desktop exploratory observer check

**Review draft, 7 December 2026.** This scope would qualify the existing observer's engineering behavior under `host29` with the desktop present. Intended evidence is native route coverage, token alignment, original expert IDs, mixture-weight and logit parity, PLE observation and trace format. The recorded bounds are safety stops. They carry no model memory attribution, performance, deadline or file-to-VRAM claims. The registered exclusive run remains separate.

## Read-only review entry point

From `experiment/MELM-Cache`:

```sh
python3 -B phase-b-shared-desktop-check/check.py --scratch /tmp
python3 -B -m unittest discover -s phase-b-shared-desktop-check -p 'test_*.py' -v
```

The first command checks the pinned local observer, runtime libraries and four token streams, exact PCI device and render mapping, current resources, and visibility of DRM and KFD process inventories. It returns a no-launch result by construction. The fixture suite exercises proposed gates without creating an inference context or running an observer.

## Scope for a future separately reviewed launch

- **Isolation and identity.** Use the existing immutable observer and four token streams, both pinned GGUF shards, pinned libraries and the same offline ROCm image by digest. Before device access, verify all hashes, including both full shard hashes inside the proposed mount layout. Inspect the created container before starting it. Require network mode `none`, a read-only root, no published ports or service mounts, only the reviewed read-only inputs, and one fresh private writable output mount. Expose only KFD and the reviewed render node, restrict ROCr visibility, and verify that the configured `ROCm0` maps to PCI `0000:03:00.0`. Keep the native router and original weights, with expert caching disabled.
- **Competing workloads.** Require a complete read-only graphics client inventory for the selected DRM device and a complete KFD PID inventory from the host. Resolve the graphics PIDs to executable paths and allow only the two reviewed display components, GNOME Shell and Xwayland, plus this observer's own process tree. Any other, unknown or unresolvable client blocks or stops the run. Conservatively block on any outside KFD client when device membership cannot be proved. Client lists are sampled and can miss brief activity between observations. An independent local operator must watch for gaming, other GPU jobs and desktop responsiveness, including work submitted through display processes.
- **Memory and liveness.** Before load require at least **15.0 GiB free VRAM**, **36 GiB available host RAM** and **128 MiB scratch**. During the run stop at **14.75 GiB aggregate device VRAM**, if free VRAM drops below **1 GiB**, if available host RAM drops below **4 GiB**, or on any paging, incomplete monitoring sample, device error, or desktop instability. Stop on a missing or stale positive operator heartbeat after **30 seconds**. A heartbeat should require an explicit response from a person who can see and interact with the desktop. Host resource samples are aggregate and can miss transient peaks.
- **Caps and custody.** Retain one model load attempt, up to eight frozen sequences, **15 minutes** including model load and cleanup, and **16 MiB** total persisted output. Preserve the observer's internal trace cap and bound runtime logs separately. On a stop, terminate only the owned worker/container, retain partial evidence and prohibit retries within this scope. After a clean finish, audit route, token, parity and PLE records using the existing read-only audit. A future shared-desktop launcher needs to wire these stops into a host watchdog that can kill only that owned container, and prove fail-closed behavior with a fake worker before GPU review.

## Present blocker

The current normal host account cannot read `/sys/kernel/debug/dri/1/clients` for the selected GPU. Per-process FD sampling and an empty KFD list do not establish complete graphics-client visibility. The approved ordinary tooling therefore cannot currently enforce the competing-workload stop across the run. Desktop heartbeat and launch supervision are also unintegrated. The prepared check is a **no-go for GPU launch** until a suitably complete read-only inventory and independent watchdog are available and verified. No access escalation, display changes or service changes are part of this scope.
