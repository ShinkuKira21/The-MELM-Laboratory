"""Cache controls and separate causal and future-aware planning interfaces."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
from typing import Iterable, Protocol, Sequence

from .trace import Expert, Feature, Group, Opportunity, Trace


class EvictionPolicy(Protocol):
    admits: bool

    def victim(self, candidates: Sequence[Expert]) -> Expert | None: ...
    def observe(self, keys: Sequence[Expert]) -> None: ...


class RecencyFrequency:
    admits = True

    def __init__(self, method: str = "lru") -> None:
        if method not in {"lru", "lfu"}:
            raise ValueError("policy must be lru or lfu")
        self.method = method
        self.clock = 0
        self.last: dict[Expert, int] = {}
        self.count: defaultdict[Expert, int] = defaultdict(int)

    def observe(self, keys: Sequence[Expert]) -> None:
        for key in keys:
            self.last[key] = self.clock
            self.count[key] += 1
            self.clock += 1

    def victim(self, candidates: Sequence[Expert]) -> Expert | None:
        def rank(key: Expert) -> tuple[int, int, Expert]:
            frequency = self.count[key] if self.method == "lfu" else 0
            return frequency, self.last.get(key, -1), key

        return min(candidates, key=rank, default=None)


class StaticPlacement:
    """A fixed, preloaded set supplied independently of the measured trace."""

    admits = False

    def observe(self, keys: Sequence[Expert]) -> None:
        pass

    def victim(self, candidates: Sequence[Expert]) -> None:
        return None


@dataclass(frozen=True)
class Prefetch:
    at_ns: int
    key: Expert


@dataclass(frozen=True)
class PredictionContext:
    opportunity: Opportunity
    features: tuple[Feature, ...]
    group: Group


class Predictor(Protocol):
    def rank(self, context: PredictionContext) -> Iterable[Expert]:
        """Rank placement candidates for the target layer using arrived features."""


class FutureAwarePlanner(Protocol):
    def plan(self, trace: Trace) -> Iterable[Prefetch]:
        """Plan with full future demand. Outputs still face replay constraints."""


def visible_features(features: Iterable[Feature], point: Opportunity) -> tuple[Feature, ...]:
    return tuple(
        feature for feature in features
        if feature.available_ns <= point.at_ns
        and feature.token.request == point.token.request
        and feature.token.position <= point.token.position
        and (
            feature.token.position < point.token.position
            or feature.layer is None or feature.layer <= point.layer
        )
        and (
            feature.kind != "route_history"
            or feature.token.position < point.token.position
            or (feature.layer is not None and feature.layer < point.layer)
        )
    )


class FeatureScheduler:
    def __init__(self, predictor: Predictor, max_per_opportunity: int, lookback_tokens: int = 2) -> None:
        if max_per_opportunity < 1 or lookback_tokens < 0:
            raise ValueError("invalid prediction or lookback budget")
        self.predictor = predictor
        self.limit = max_per_opportunity
        self.lookback_tokens = lookback_tokens

    def plan(self, trace: Trace) -> Iterable[Prefetch]:
        groups = trace.group_by_layer()
        by_token: defaultdict[tuple[str, int], list[Feature]] = defaultdict(list)
        for feature in trace.features:
            by_token[feature.token.request, feature.token.position].append(feature)
        for point in sorted(trace.opportunities, key=lambda item: item.at_ns):
            group = groups[point.layer]
            first = max(0, point.token.position - self.lookback_tokens)
            candidates = (
                feature for position in range(first, point.token.position + 1)
                for feature in by_token.get((point.token.request, position), ())
            )
            context = PredictionContext(point, visible_features(candidates, point), group)
            for key in islice(self.predictor.rank(context), self.limit):
                layer, expert = key
                if layer != point.layer or not 0 <= expert < group.expert_count:
                    raise ValueError(f"predictor emitted an invalid expert: {key}")
                yield Prefetch(point.at_ns, key)


@dataclass(frozen=True)
class LookaheadOracle:
    """Future-aware scheduling heuristic, with no optimality guarantee."""

    lead_ns: int

    def plan(self, trace: Trace) -> Iterable[Prefetch]:
        if self.lead_ns <= 0:
            raise ValueError("oracle lead must be positive")
        for demand in trace.demands:
            if not demand.bypass:
                for key in demand.keys:
                    yield Prefetch(max(0, demand.deadline_ns - self.lead_ns), key)
