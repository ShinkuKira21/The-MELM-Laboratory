"""Serial-link replay over native demands. Prefetch can affect placement only."""

from dataclasses import dataclass, field
from typing import Iterable

from .policies import EvictionPolicy, Prefetch
from .trace import Demand, Expert, Group, Trace, validate


@dataclass(frozen=True)
class Link:
    bytes_per_second: int
    startup_ns: int
    max_prefetch_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.bytes_per_second <= 0 or self.startup_ns < 0:
            raise ValueError("invalid transfer rate or startup latency")
        if self.max_prefetch_bytes is not None and self.max_prefetch_bytes < 0:
            raise ValueError("invalid prefetch byte cap")

    def service_ns(self, size: int) -> int:
        return self.startup_ns + (size * 10**9 + self.bytes_per_second - 1) // self.bytes_per_second


@dataclass
class PhaseTotals:
    batches: int = 0
    demanded_bytes: int = 0
    ready_bytes: int = 0
    late_bytes: int = 0
    bypass_bytes: int = 0
    stall_ns: int = 0


@dataclass
class ReplayResult:
    modeled_slot_bytes: int
    decode_tokens: int
    prefill_tokens: int
    phases: dict[str, PhaseTotals] = field(default_factory=lambda: {
        "prefill": PhaseTotals(), "decode": PhaseTotals(),
    })
    uploaded_bytes: int = 0
    demand_uploaded_bytes: int = 0
    prefetched_bytes: int = 0
    unused_prefetched_bytes: int = 0
    transfer_queue_ns: int = 0
    rejected_prefetches: int = 0
    # Per-demand keys support paired pollution diagnostics without exposing prediction inputs.
    late_demands: dict[tuple[int, Expert], int] = field(default_factory=dict, repr=False)

    @property
    def decode_stall_ns_per_token(self) -> float | None:
        if self.decode_tokens == 0:
            return None
        return self.phases["decode"].stall_ns / self.decode_tokens


@dataclass
class Entry:
    ready_ns: int
    unused_prefetch: bool


class Replay:
    def __init__(
        self, trace: Trace, policy: EvictionPolicy, link: Link, initial: Iterable[Expert],
    ) -> None:
        self.groups = trace.group_by_layer()
        self.entries: dict[str, dict[Expert, Entry]] = {group.name: {} for group in trace.groups}
        self.policy = policy
        self.link = link
        self.link_ready_ns = 0
        self.stall_ns = 0
        tokens = {phase: set() for phase in ("prefill", "decode")}
        for demand in trace.demands:
            tokens[demand.phase].update(row.token for row in demand.routes)
        self.result = ReplayResult(
            sum(group.slots * group.slot_bytes for group in trace.groups),
            decode_tokens=len(tokens["decode"]),
            prefill_tokens=len(tokens["prefill"]),
        )
        for key in initial:
            group = self.group_for(key)
            entries = self.entries[group.name]
            if key in entries or len(entries) == group.slots:
                raise ValueError("initial placement duplicates a key or exceeds group capacity")
            entries[key] = Entry(0, False)

    def group_for(self, key: Expert) -> Group:
        layer, expert = key
        group = self.groups.get(layer)
        if group is None or not 0 <= expert < group.expert_count:
            raise ValueError(f"unknown layer or expert: {key}")
        return group

    def reserve(self, group: Group, now: int, protected: set[Expert]) -> bool:
        if not self.policy.admits:
            return False
        entries = self.entries[group.name]
        if len(entries) < group.slots:
            return True
        candidates = [key for key, entry in entries.items()
                      if key not in protected and entry.ready_ns <= now]
        victim = self.policy.victim(candidates)
        if victim is None:
            return False
        if victim not in candidates:
            raise ValueError("eviction policy selected an unavailable slot")
        if entries.pop(victim).unused_prefetch:
            self.result.unused_prefetched_bytes += group.slice_bytes
        return True

    def upload(self, size: int, now: int, speculative: bool) -> int:
        start = max(now, self.link_ready_ns)
        self.link_ready_ns = start + self.link.service_ns(size)
        self.result.transfer_queue_ns += start - now
        self.result.uploaded_bytes += size
        if speculative:
            self.result.prefetched_bytes += size
        else:
            self.result.demand_uploaded_bytes += size
        return self.link_ready_ns

    def prefetch(self, action: Prefetch) -> None:
        group = self.group_for(action.key)
        entries = self.entries[group.name]
        if action.key in entries:
            return
        now = action.at_ns + self.stall_ns
        bytes_after = self.result.prefetched_bytes + group.slice_bytes
        cap = self.link.max_prefetch_bytes
        if (cap is not None and bytes_after > cap) or not self.reserve(group, now, set()):
            self.result.rejected_prefetches += 1
            return
        entries[action.key] = Entry(self.upload(group.slice_bytes, now, True), True)

    def demand(self, demand: Demand, index: int) -> None:
        group = self.groups[demand.layer]
        entries = self.entries[group.name]
        keys = demand.keys
        protected = set(keys)
        now = demand.deadline_ns + self.stall_ns
        done = now
        stats = self.result.phases[demand.phase]
        stats.batches += 1
        # A zero-slot or fixed-placement group can still source individual experts.
        # A native microbatch bypass takes the transient path for its entire demand.
        bypass = self.policy.admits and (demand.bypass or len(keys) > group.slots)
        for key in keys:
            stats.demanded_bytes += group.slice_bytes
            entry = None if bypass else entries.get(key)
            if entry is not None and entry.ready_ns <= now:
                stats.ready_bytes += group.slice_bytes
                entry.unused_prefetch = False
                continue
            stats.late_bytes += group.slice_bytes
            self.result.late_demands[index, key] = group.slice_bytes
            if entry is not None:
                entry.unused_prefetch = False
                done = max(done, entry.ready_ns)
                continue
            admit = not bypass and self.reserve(group, now, protected)
            if bypass:
                stats.bypass_bytes += group.slice_bytes
            ready = self.upload(group.slice_bytes, now, False)
            if admit:
                entries[key] = Entry(ready, False)
            done = max(done, ready)
        stall = done - now
        stats.stall_ns += stall
        self.stall_ns += stall
        if not bypass:
            self.policy.observe(keys)

    def finish(self) -> ReplayResult:
        for group in set(self.groups.values()):
            unused = sum(entry.unused_prefetch for entry in self.entries[group.name].values())
            self.result.unused_prefetched_bytes += unused * group.slice_bytes
        return self.result


def run_replay(
    trace: Trace, policy: EvictionPolicy, link: Link,
    prefetches: Iterable[Prefetch] = (), initial: Iterable[Expert] = (),
) -> ReplayResult:
    validate(trace)
    replay = Replay(trace, policy, link, initial)
    actions = sorted(prefetches, key=lambda action: action.at_ns)
    for action in actions:
        if action.at_ns < 0:
            raise ValueError("prefetch time must be nonnegative")
        replay.group_for(action.key)
    pending = iter(actions)
    action = next(pending, None)
    for index, demand in enumerate(trace.demands):
        # A demand at the same instant takes priority.
        while action is not None and action.at_ns < demand.deadline_ns:
            replay.prefetch(action)
            action = next(pending, None)
        replay.demand(demand, index)
    return replay.finish()


def pollution_bytes(control: ReplayResult, treatment: ReplayResult) -> int:
    """Bytes late only in the treatment, for paired runs at the same placement."""
    return sum(size for key, size in treatment.late_demands.items() if key not in control.late_demands)
