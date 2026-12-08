"""Read-only adapter to the pinned llama.cpp MCT1 cache replay functions."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from struct import error as StructError
from types import ModuleType

REVISION = "8f50b1db9a53059029f35bb6ae0084c01cee7b0b"
TUNER_SHA256 = "53f8ddb7b70e4d023e3f456e50d6f65c76eac0fd44934e793419b72b56a0386b"


@dataclass(frozen=True)
class NativeTuner:
    script: Path

    def _load(self) -> ModuleType:
        source = self.script.read_bytes()
        if sha256(source).hexdigest() != TUNER_SHA256:
            raise ValueError(f"expected the reviewed moe-cache-tune.py at {REVISION}")
        module = ModuleType("_melm_pinned_moe_tuner")
        exec(compile(source, str(self.script), "exec"), module.__dict__)
        return module

    def replay(self, path: Path, capacity_mib: int, cpu_share: float = 0,
               skip_tokens: int = 0) -> dict:
        if capacity_mib <= 0 or skip_tokens < 0 or not isfinite(cpu_share) or not 0 <= cpu_share <= 1:
            raise ValueError("invalid native replay inputs")
        tuner = self._load()
        try:
            trace = tuner.read_trace(path)
            _, top_k, groups, records = trace
            layer_groups = {layer: group for group in groups for layer in group.layers}
            if not groups or not records or top_k <= 0 or any(
                not isfinite(group.split) or not isfinite(group.split_sum)
                or group.split <= 0 or group.split_sum <= 0 or group.host_bytes <= 0
                or group.dev_host_bytes <= 0 or group.alignment <= 0
                or not group.nb2 or min(group.nb2) <= 0
                for group in groups
            ):
                raise ValueError("invalid MCT1 group or header")
            for layer, used, ids in records:
                group = layer_groups.get(layer)
                if (group is None or used != top_k or not ids or len(ids) % used
                    or any(not 0 <= expert < group.n_expert for expert in ids)):
                    raise ValueError("invalid MCT1 route record")
            covered_tokens = tuner.trace_tokens(trace)
            if skip_tokens >= covered_tokens:
                raise ValueError("warm-up exclusion leaves no recorded tokens")
            uploaded, cpu = tuner.replay(trace, capacity_mib, cpu_share, skip_tokens)
        except (StructError, SystemExit) as exc:
            raise ValueError(f"invalid MCT1 trace: {path}") from exc
        return {
            "schema": "melm-cache.mct1-report.v1",
            "scope": "native_slot_lookups_only",
            "runtime_revision": REVISION,
            "tuner_sha256": TUNER_SHA256,
            "capacity_mib": capacity_mib,
            "cpu_share": cpu_share,
            "route_records": len(records),
            "upstream_inferred_tokens": covered_tokens,
            "skip_tokens": skip_tokens,
            "uploaded_gib_per_token": uploaded,
            "cpu_or_bypass_gib_per_token": cpu,
        }
