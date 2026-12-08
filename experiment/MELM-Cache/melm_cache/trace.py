"""Versioned native-demand and feature records for offline replay."""

from dataclasses import dataclass
from pathlib import Path
import json
import math
from typing import Protocol

SCHEMA = "melm-cache.trace.v1"
FEATURE_KINDS = frozenset({
    "token_ngram", "ple_bucket", "ple_row", "ple_context", "early_hidden", "route_history",
})
Expert = tuple[int, int]  # original layer and expert IDs


@dataclass(frozen=True)
class Token:
    request: str
    position: int


@dataclass(frozen=True)
class Group:
    name: str
    layers: tuple[int, ...]
    expert_count: int
    slice_bytes: int
    slot_bytes: int
    slots: int


@dataclass(frozen=True)
class Route:
    token: Token
    experts: tuple[int, ...]


@dataclass(frozen=True)
class Demand:
    microbatch: str
    phase: str
    layer: int
    deadline_ns: int
    routes: tuple[Route, ...]
    bypass: bool = False

    @property
    def keys(self) -> tuple[Expert, ...]:
        return tuple(dict.fromkeys((self.layer, expert) for row in self.routes for expert in row.experts))


@dataclass(frozen=True)
class Feature:
    token: Token
    kind: str
    available_ns: int
    values: tuple[int | float, ...]
    layer: int | None = None


@dataclass(frozen=True)
class Opportunity:
    token: Token
    layer: int
    at_ns: int


@dataclass(frozen=True)
class Trace:
    scenario: str
    source: str
    checkpoint: str
    runtime: str
    top_k: int
    groups: tuple[Group, ...]
    demands: tuple[Demand, ...]
    features: tuple[Feature, ...] = ()
    opportunities: tuple[Opportunity, ...] = ()

    def group_by_layer(self) -> dict[int, Group]:
        return {layer: group for group in self.groups for layer in group.layers}


class TraceSource(Protocol):
    def load(self) -> Trace:
        """Supply original, pre-remap routing and a common monotonic timeline."""


def integers(*values: int) -> bool:
    return all(type(value) is int for value in values)


def validate(trace: Trace) -> None:
    if trace.source not in {"synthetic", "native"} or not all(
        isinstance(value, str) and value for value in (trace.scenario, trace.checkpoint, trace.runtime)
    ):
        raise ValueError("trace must identify its scenario, source, checkpoint and runtime")
    if not integers(trace.top_k) or trace.top_k < 1 or not trace.groups or not trace.demands:
        raise ValueError("trace requires groups, demands and a positive top_k")
    names = set()
    layers = set()
    for group in trace.groups:
        if (
            not isinstance(group.name, str) or not group.name or group.name in names or not group.layers
            or not integers(group.expert_count, group.slice_bytes, group.slot_bytes, group.slots, *group.layers)
            or len(set(group.layers)) != len(group.layers)
            or layers.intersection(group.layers) or min(group.layers) < 0
            or group.expert_count < trace.top_k or group.slice_bytes < 1
            or group.slot_bytes < group.slice_bytes or group.slots < 0
            or group.slots > len(group.layers) * group.expert_count
        ):
            raise ValueError(f"invalid cache group: {group.name}")
        names.add(group.name)
        layers.update(group.layers)

    groups = trace.group_by_layer()
    previous_ns = -1
    route_rows: dict[tuple[Token, int], int] = {}
    batches = {}
    phases = {}
    for demand in trace.demands:
        if (
            not integers(demand.deadline_ns, demand.layer) or type(demand.bypass) is not bool
            or demand.deadline_ns < previous_ns or demand.deadline_ns < 0
            or demand.layer not in groups or not isinstance(demand.microbatch, str) or not demand.microbatch
            or demand.phase not in {"prefill", "decode"} or not demand.routes
        ):
            raise ValueError("invalid or out-of-order demand")
        previous_ns = demand.deadline_ns
        if demand.phase != batches.setdefault(demand.microbatch, demand.phase):
            raise ValueError("one microbatch cannot span phases in v1")
        group = groups[demand.layer]
        for route in demand.routes:
            key = (route.token, demand.layer)
            if (
                not isinstance(route.token.request, str) or not route.token.request
                or not integers(route.token.position, *route.experts)
                or route.token.position < 0 or key in route_rows
                or len(route.experts) != trace.top_k or len(set(route.experts)) != trace.top_k
                or any(not 0 <= expert < group.expert_count for expert in route.experts)
            ):
                raise ValueError(f"invalid or duplicate native route: {key}")
            route_rows[key] = demand.deadline_ns
            if demand.phase != phases.setdefault(route.token, demand.phase):
                raise ValueError("a token cannot span phases in v1")

    for feature in trace.features:
        if (
            feature.token not in phases or feature.kind not in FEATURE_KINDS
            or not integers(feature.available_ns) or feature.available_ns < 0 or not feature.values
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in feature.values)
            or (feature.layer is not None and (not integers(feature.layer) or feature.layer not in groups))
            or (feature.kind == "route_history" and (
                (feature.token, feature.layer) not in route_rows
                or feature.available_ns < route_rows[feature.token, feature.layer]
            ))
        ):
            raise ValueError("invalid feature record")
    for point in trace.opportunities:
        target = (point.token, point.layer)
        if not integers(point.layer, point.at_ns) or target not in route_rows or not 0 <= point.at_ns < route_rows[target]:
            raise ValueError("invalid scheduling opportunity")


@dataclass(frozen=True)
class JsonTraceSource:
    path: Path

    def load(self) -> Trace:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if raw.pop("schema", None) != SCHEMA:
            raise ValueError(f"expected {SCHEMA}")
        groups = tuple(Group(**{**g, "layers": tuple(g["layers"])}) for g in raw.pop("groups"))
        demands = []
        for row in raw.pop("demands"):
            routes = tuple(Route(**{**r, "token": Token(**r["token"]), "experts": tuple(r["experts"])})
                           for r in row["routes"])
            demands.append(Demand(**{**row, "routes": routes}))
        features = tuple(
            Feature(**{**f, "token": Token(**f["token"]), "values": tuple(f["values"])})
            for f in raw.pop("features", ())
        )
        opportunities = tuple(
            Opportunity(**{**p, "token": Token(**p["token"])})
            for p in raw.pop("opportunities", ())
        )
        trace = Trace(**raw, groups=groups, demands=tuple(demands), features=features,
                      opportunities=opportunities)
        validate(trace)
        return trace
