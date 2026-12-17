"""Exact support of centered lost-sales inventory observations, Lemmas 3 and 3A."""

from fractions import Fraction
from typing import NamedTuple

from ..contracts.rule_contract import Number, exact_number
from .perishable_inventory_des import Network, PairedBlock, Policy

Interval = tuple[Fraction, Fraction]


class SupportViolationError(ArithmeticError):
    """An observation or its declared support failed the release gate."""


def assert_within_support(value: Number, interval: Interval, context: str) -> None:
    """Compare the supplied values exactly, with no floating tolerance or clipping."""
    try:
        lo, hi = map(exact_number, interval)
        x = exact_number(value)
    except (TypeError, ValueError) as exc:
        raise SupportViolationError(f"{context} needs a finite value and endpoints") from exc
    if not lo <= x <= hi:
        raise SupportViolationError(f"{context} observation {x} outside [{lo}, {hi}]")


def _validate(net, policy):
    if net.backlog or net.terminal_credit != 0:
        raise ValueError("Inventory support requires lost sales and zero terminal credit")
    if len(policy.targets) != net.stores:
        raise ValueError("Require a target for each store")


def _normal_capacity(net, policy):
    # With lost sales each order is at most its target, even without a supplier cap.
    if net.supplier_capacity is None:
        return policy.dc_target + sum(policy.targets)
    return net.supplier_capacity


def lemma3_original_bounds(network: Network, policy: Policy) -> Interval:
    """Common physical caps include every store's rush option even when disabled."""
    _validate(network, policy)
    stock = (sum(map(sum, network.initial_stock)) if network.initial_stock
             else policy.dc_target + sum(policy.targets))
    units = stock + network.periods * (
        _normal_capacity(network, policy) + network.stores * network.expedite_capacity
    )
    hold, spoil, transport, rush, _ = network.cost_rates
    return (-max(network.penalty_rates) * units,
            (hold * network.shelf_life + spoil + transport + rush) * units)


def _thresholds(net, policy):
    if net.expedite_capacity and policy.expedite_thresholds:
        return policy.expedite_thresholds
    return (0,) * net.stores


def _short_control(net):
    return net.warmup < net.shelf_life or min(net.retail_leads) == 0


def _can_tighten(net):
    return not _short_control(net) and net.horizon % 2 == 0 and net.shelf_life <= 12


def lemma3a_tightened_bounds(network: Network, policy: Policy) -> Interval:
    """Arm-specific box. Short warm-up or immediate delivery uses Lemma 3 alone."""
    _validate(network, policy)
    if _short_control(network):
        return lemma3_original_bounds(network, policy)
    if not _can_tighten(network):
        raise ValueError("Lemma 3A requires even horizon and L <= 12")

    h, life = network.horizon, network.shelf_life
    theta = _thresholds(network, policy)
    emergency = tuple(min(t, network.expedite_capacity) for t in theta)
    E = sum(emergency)
    normal = _normal_capacity(network, policy)
    disrupted = network.disrupted_capacity
    if disrupted is None:
        disrupted = normal
    outbound = network.dc_capacity if network.dc_capacity is not None else sum(policy.targets)
    m = max(normal, disrupted + E)
    available = (life + h - 1) * m
    hold, spoil, transport, rush, _ = network.cost_rates
    upper = (hold * h * life * m + spoil * available
             + transport * h * outbound + rush * h * E)
    pair_credit = sum(p * (target + t + e) for p, target, t, e in zip(
        network.penalty_rates, policy.targets, theta, emergency
    ))
    revenue = min(max(network.penalty_rates) * available, (h // 2) * pair_credit)
    return -revenue, upper


def arm_bounds(network: Network, policy: Policy, *, use_tightened: bool = True) -> Interval:
    """Intersect every applicable proved arm interval before taking contrasts."""
    lo, hi = lemma3_original_bounds(network, policy)
    if use_tightened and _can_tighten(network):
        lower, upper = lemma3a_tightened_bounds(network, policy)
        return max(lo, lower), min(hi, upper)
    return lo, hi


class PairedBounds(NamedTuple):
    keep: Interval
    change: Interval
    D: Interval
    Z_plus: Interval
    Z_minus: Interval

    def check(self, block: PairedBlock) -> None:
        assert_within_support(block.keep.centered_cost, self.keep, "keep")
        assert_within_support(block.change.centered_cost, self.change, "change")
        assert_within_support(block.paired_centered_contrast, self.D, "D")
        assert_within_support(block.materiality_contrast(1), self.Z_plus, "Z(+1)")
        assert_within_support(block.materiality_contrast(-1), self.Z_minus, "Z(-1)")


def paired_contrast_and_materiality_bounds(
    network: Network, keep_policy: Policy, change_policy: Policy, *, use_tightened: bool = True,
) -> PairedBounds:
    """Orient the two linear forms independently, including the known b0 offset."""
    keep = arm_bounds(network, keep_policy, use_tightened=use_tightened)
    change = arm_bounds(network, change_policy, use_tightened=use_tightened)
    contrast = keep[0] - change[1], keep[1] - change[0]
    offset = network.expected_shortage_b0 / 100

    def materiality(s):
        a = -s - Fraction(1, 100)
        k = a * keep[0], a * keep[1]
        c = s * change[0], s * change[1]
        return min(k) + min(c) - offset, max(k) + max(c) - offset

    return PairedBounds(keep, change, contrast, materiality(1), materiality(-1))
