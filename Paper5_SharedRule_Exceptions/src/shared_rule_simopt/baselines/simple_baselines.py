"""Low-cost economic recommendations from scalar paired CRN blocks.

Each draw(key, index) must supply a fresh complete keep-minus-change contrast.
Indices start at zero per key. Use separate stream namespaces for independent
runs. The empirical z intervals are screening heuristics. Repeated looks and
selection preclude interpreting them as action certificates.
"""

from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass
from math import sqrt
from operator import index
from statistics import fmean
from typing import Literal, TypeVar

from shared_rule_simopt.contracts.rule_contract import Number, exact_number

Key = TypeVar("Key", bound=Hashable)
Draw = Callable[[Key, int], Number]


@dataclass(frozen=True)
class Decision:
    """The action may use a pool. All reported sample statistics are local."""

    action: Literal["keep", "change"]
    blocks: int
    mean: float
    se: float
    interval: tuple[float, float]
    overridden: bool


@dataclass
class _Sample:
    blocks: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def add(self, value: Number) -> None:
        value = float(exact_number(value))
        self.blocks += 1
        delta = value - self.mean
        self.mean += delta / self.blocks
        self.m2 += delta * (value - self.mean)

    @property
    def se(self) -> float:
        return sqrt(self.m2 / (self.blocks * (self.blocks - 1)))


@dataclass(frozen=True)
class _Race:
    min_blocks: int = 4
    max_blocks: int = 32
    z: float = 2.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_blocks", index(self.min_blocks))
        object.__setattr__(self, "max_blocks", index(self.max_blocks))
        object.__setattr__(self, "z", float(exact_number(self.z)))
        if not 2 <= self.min_blocks <= self.max_blocks:
            raise ValueError("Require 2 <= min_blocks <= max_blocks")
        if self.z <= 0:
            raise ValueError("Require a positive finite interval multiplier")

    def _race(
        self,
        contexts: Iterable[Key],
        draw: Draw[Key],
        group_by: Callable[[Key], Hashable] | None,
    ) -> dict[Key, Decision]:
        keys = tuple(contexts)
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Provide distinct, nonempty context keys")
        samples = {key: _Sample() for key in keys}
        for index in range(self.min_blocks):
            for key in keys:
                samples[key].add(draw(key, index))

        # Freeze the equally weighted pool before any selective follow-up.
        pooled = {}
        if group_by is not None:
            groups = defaultdict(list)
            for key in keys:
                groups[group_by(key)].append(key)
            for members in groups.values():
                change = fmean(samples[key].mean for key in members) > 0
                pooled.update(dict.fromkeys(members, change))
            active = [key for key in keys if (samples[key].mean > 0) != pooled[key]]
        else:
            active = [key for key, s in samples.items() if abs(s.mean) <= self.z * s.se]

        for index in range(self.min_blocks, self.max_blocks):
            if not active:
                break
            for key in active:
                samples[key].add(draw(key, index))
            active = [key for key in active if abs(samples[key].mean) <= self.z * samples[key].se]

        results = {}
        for key, sample in samples.items():
            mean, se = sample.mean, sample.se
            radius = self.z * se
            change = mean > 0
            if key in pooled and abs(mean) <= radius:
                change = pooled[key]
            results[key] = Decision(
                "change" if change else "keep", sample.blocks, mean, se,
                (mean - radius, mean + radius), change != pooled.get(key, change),
            )
        return results


class DirectAdaptiveRaceCRN(_Race):
    """Retire each local race when its interval excludes zero or its cap binds.

    At the cap use the empirical sign. Exact ties retain the incumbent.
    """

    def run(self, contexts: Iterable[Key], draw: Draw[Key]) -> dict[Key, Decision]:
        return self._race(contexts, draw, None)


class PooledPlusLocalOverride(_Race):
    """Use the global or covariate-group mean sign and inspect disagreements.

    Conflicting local signs get a fresh block if budget permits, followed by
    racing with all local observations. Only a local interval excluding zero
    can override the frozen decision. Pool ties retain the incumbent.
    """

    def run(
        self,
        contexts: Iterable[Key],
        draw: Draw[Key],
        *,
        group_by: Callable[[Key], Hashable] = lambda key: None,
    ) -> dict[Key, Decision]:
        return self._race(contexts, draw, group_by)
