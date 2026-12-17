"""Frozen inventory design. Only public operating inputs determine the policies.

Each 16-network tranche crosses balanced marginal levels by independent
permutations. Store volumes use a separate continuous draw. Development
and confirmation have different design seeds and disjoint physical layouts.
Constructing a catalog neither samples demand nor evaluates a policy.
"""

from dataclasses import dataclass, replace
from math import ceil, sqrt
from operator import index
from statistics import fmean

import numpy as np

from .perishable_inventory_des import Network, Policy, _nonnegative_float

LAW_VERSION = "inventory-periodic-v1"
INTERVENTIONS = ("raise_safety_buffer", "priority_allocation", "disruption_expediting")


@dataclass(frozen=True)
class InventoryContext:
    instance_id: str
    scale: str
    network: Network
    incumbent: Policy

    @property
    def features(self) -> dict[str, float | int | str]:
        net = self.network
        return {
            "scale": self.scale,
            "stores": net.stores,
            "mean_daily_demand_per_store": fmean(net.demand_means),
            "shelf_life": net.shelf_life,
            "penalty_ratio": fmean(net.penalties) / (net.holding_cost + net.spoilage_cost),
            "disruption_risk": net.disruption_probability,
            "dc_load": sum(net.demand_means) / net.dc_capacity,
            "penalty_asymmetry": max(net.penalties) / min(net.penalties),
        }


def intervention(context: InventoryContext, name: str) -> tuple[Policy, Policy]:
    """Return an incumbent and a single operational change, fixed before demand."""
    net, keep = context.network, context.incumbent
    if name == "raise_safety_buffer":
        # One half standard deviation of Poisson protection-period demand.
        cover = 1 + fmean(net.retail_leads)
        targets = tuple(s + ceil(0.5 * sqrt(mu * cover))
                        for s, mu in zip(keep.targets, net.demand_means))
        return keep, replace(keep, targets=targets)
    if name == "priority_allocation":
        return keep, replace(keep, allocation="priority_high_penalty")
    if name == "disruption_expediting":
        # Restore at most one day of cover from a separate emergency source.
        thresholds = tuple(map(ceil, net.demand_means))
        return keep, replace(keep, expedite_thresholds=thresholds)
    raise ValueError(f"Unknown intervention {name!r}")


def _context(name, means, life, penalty, asymmetry, risk, transport, common):
    life = index(life)
    means = tuple(map(_nonnegative_float, means))
    penalty, asymmetry, transport = map(_nonnegative_float, (penalty, asymmetry, transport))
    n = len(means)
    scale = {1: "fast_control", 6: "medium_6store", 12: "large_12store"}[n]
    # Premium and ordinary service contracts have the same network-average
    # penalty across symmetry levels. The first half are the premium stores.
    penalties = tuple(penalty * (1 + asymmetry if i < n // 2 else 1 - asymmetry)
                      for i in range(n))
    routes = (1, 1, 1, 2)
    total = sum(means)
    cover = 1 + fmean(routes)
    targets = tuple(ceil(mu * cover + 0.5 * sqrt(mu * cover)) for mu in means)
    keep = Policy(targets, dc_target=ceil(1.8 * total))
    # Both arms start from identical stock, with no backlog or open shipments.
    stock = tuple((qty,) + (0,) * (life - 1) for qty in (keep.dc_target, *targets))
    net = Network(
        means, penalties, life, horizon=8 if n == 1 else 56, warmup=2 if n == 1 else 14,
        supplier_capacity=ceil(1.35 * total), dc_capacity=ceil(transport * total),
        supplier_leads=(0, 1), retail_leads=routes, disruption_probability=risk,
        recovery_probability=0.35, disrupted_fraction=0.35, disruption_delay=1,
        common_fraction=common, expedite_capacity=ceil(0.7 * fmean(means)),
        holding_cost=0.35, spoilage_cost=2.65, transport_cost=0.25,
        expedite_cost=7.0, initial_stock=stock,
    )
    return InventoryContext(name, scale, net, keep)


def fast_control() -> InventoryContext:
    return _context("dev_fast_control", (6.0,), 6, 6.0, 0.0, 0.05, 1.25, 0.0)


def _catalog(split: str, seed: int) -> tuple[InventoryContext, ...]:
    design, layout = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    levels = (
        (6, 12), (5, 10), (4, 5, 8, 12), (1.5, 4.5, 12.0, 30.0),
        (0.0, 0.6), (0.015, 0.12), (0.85, 1.25), (0.0, 0.25),
    )
    catalog = []
    for _ in range(2):
        columns = [design.permutation(level * (16 // len(level))).tolist() for level in levels]
        for n, volume, life, penalty, asymmetry, risk, transport, common in zip(*columns):
            means = tuple(round(volume * x, 4) for x in layout.uniform(0.65, 1.35, n).tolist())
            name = f"{split}_network_{len(catalog) + 1:02d}"
            catalog.append(_context(name, means, life, penalty, asymmetry, risk, transport, common))
    return tuple(catalog)


def development_contexts() -> tuple[InventoryContext, ...]:
    return _catalog("dev", 51001)


def confirmation_contexts() -> tuple[InventoryContext, ...]:
    """Metadata only for the split-integrity check. Never invoked by the pilot."""
    return _catalog("confirm", 51002)
