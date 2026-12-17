"""Frozen inventory rules projected in catalog order using only public inputs."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

from ..contracts.rule_contract import Number, exact_number
from .inventory_contexts import InventoryContext
from .perishable_inventory_des import Network


_CODES = {"raise_safety_buffer": "B", "disruption_expediting": "E", "priority_allocation": "P"}
S_original = MappingProxyType({
    "B": ("B0", "B1", "B3"),
    "E": ("E0", "E1", "E3"),
    "P": ("P0", "P1", "P2"),
})
S_dev = MappingProxyType({
    "B": ("B0", "B1", "B2", "B3"),
    "E": ("E0", "E1", "E2", "E3"),
    "P": ("P0", "P1", "P2", "P3"),
})


@dataclass(frozen=True)
class RuleProjection:
    """Rows follow original rule IDs, columns include even the structural P ties."""

    rule_ids: tuple[str, ...]
    vectors: Mapping[str, tuple[int, ...]]
    eligibility_mask: tuple[bool, ...]
    equivalence_classes: tuple[tuple[str, ...], ...]
    alias_map: Mapping[str, str]
    mixture_weights: Mapping[str, Fraction]
    hamming_matrix: tuple[tuple[int, ...], ...]
    d_min: int

    def select(self, scores: Mapping[str, Number]) -> str:
        """Maximize a finite score, resolving ties by lowest original rule index."""
        if scores.keys() != self.vectors.keys():
            raise ValueError("Require a score for exactly the projected rule IDs")
        return max(self.rule_ids, key=lambda name: exact_number(scores[name]))


def _actions(net: Network, code: str) -> tuple[bool, bool, bool, bool]:
    """Rule 1 changes exactly on eligible sites. Rule 0 always keeps."""
    long_life = net.shelf_life >= 6
    if code == "P":
        if len(set(net.penalties)) == 1:
            return False, False, False, False
        # Compare total public demand directly to outbound DC capacity.
        overloaded = (net.dc_capacity is not None
                      and sum(map(Fraction, net.demand_means)) > net.dc_capacity)
        return False, True, overloaded, long_life

    mean_penalty = sum(net.penalty_rates) / net.stores
    holding, spoilage, _, fee, _ = net.cost_rates
    if code == "B":
        high = mean_penalty >= 2 * (holding + spoilage)
        return False, True, high, high and long_life
    above_fee = mean_penalty > fee
    return False, True, above_fee, above_fee and net.disruption_probability >= 0.05


def project_library(
    networks: Iterable[InventoryContext | Network],
    intervention: str,
    library_set: str | Mapping[str, tuple[str, ...]] | tuple[str, ...],
) -> RuleProjection:
    """Project S_original or S_dev by name, frozen mapping or its intervention tuple.

    The full matrix retains aliases. Minimum separation counts distinct vectors
    only and is zero when the projection is constant across the library.
    """
    code = _CODES.get(intervention, intervention)
    if code not in S_dev:
        raise ValueError(f"Unknown intervention {intervention!r}")
    if library_set in ("S_dev", S_dev, S_dev[code]):
        ids = S_dev[code]
    elif library_set in ("S_original", S_original, S_original[code]):
        ids = S_original[code]
    else:
        raise ValueError("Expected the frozen S_original or S_dev library for this intervention")

    actions = tuple(_actions(item.network if isinstance(item, InventoryContext) else item, code)
                    for item in networks)
    if not actions:
        raise ValueError("Require a nonempty network portfolio")
    vectors = {name: tuple(int(row[i]) for row in actions)
               for i, name in enumerate(S_dev[code]) if name in ids}
    groups: dict[tuple[int, ...], list[str]] = {}
    for name, vector in vectors.items():
        groups.setdefault(vector, []).append(name)
    classes = tuple(tuple(group) for group in groups.values())
    aliases = {name: groups[vector][0] for name, vector in vectors.items()}
    weights = {name: Fraction(1, len(classes) * len(groups[vector]))
               for name, vector in vectors.items()}
    distances = tuple(
        tuple(sum(x != y for x, y in zip(left, right)) for right in vectors.values())
        for left in vectors.values()
    )
    return RuleProjection(
        rule_ids=ids, vectors=MappingProxyType(vectors),
        eligibility_mask=tuple(row[1] for row in actions),
        equivalence_classes=classes, alias_map=MappingProxyType(aliases),
        mixture_weights=MappingProxyType(weights), hamming_matrix=distances,
        d_min=min((d for row in distances for d in row if d), default=0),
    )
