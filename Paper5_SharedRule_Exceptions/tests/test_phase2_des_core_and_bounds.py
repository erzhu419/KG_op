"""Deterministic release checks. Confirmation occurs only in the covariate test."""

import json
from dataclasses import replace
from fractions import Fraction as Q
from itertools import product
from math import comb, fsum
from pathlib import Path
from statistics import median

import pytest

from shared_rule_simopt.simulation import perishable_inventory_des as des
from shared_rule_simopt.simulation.des_bounds import (
    SupportViolationError,
    assert_within_support,
    lemma3_original_bounds,
    lemma3a_tightened_bounds,
    paired_contrast_and_materiality_bounds,
)
from shared_rule_simopt.simulation.des_rule_libraries import S_dev, S_original, project_library
from shared_rule_simopt.simulation.inventory_contexts import (
    confirmation_contexts,
    development_contexts,
    fast_control,
    intervention,
)
from shared_rule_simopt.theory.certificates import (
    direct_binary_minimax_certificate,
    exact_pooled_override_binary_risk,
    exact_tilt_short_fit_m16,
    exact_tilt_wald_risk,
    exact_unequal_weak_site_false_change,
    support_power_ceiling,
)

NAMES = {"B": "raise_safety_buffer", "E": "disruption_expediting", "P": "priority_allocation"}


def _audit(net, result):
    ledger = result.unit_ledger
    assert result.conservation_error == 0
    assert all(b.conservation_error == 0 for b in result.balances)
    assert result.centered_cost == des.exact_centered_cost_from_ledger(net, ledger)
    assert result.shortage_baseline_b0_realized == sum(
        p * n for p, n in zip(net.penalty_rates, ledger.demand_units_by_store)
    )
    assert result.raw_cost == result.centered_cost + result.shortage_baseline_b0_realized
    assert result.cost == float(result.raw_cost)
    shared = min(net.demand_means) * net.common_fraction
    assert result.expected_shortage_b0 == net.horizon * sum(
        (Q(shared) + Q(mu - shared)) * p for mu, p in zip(net.demand_means, net.penalty_rates)
    )
    assert result.unbiased_cost == result.centered_cost + result.expected_shortage_b0


def _audit_pair(net, pair):
    _audit(net, pair.keep)
    _audit(net, pair.change)
    assert pair.trajectories == 2
    k, c = pair.keep.centered_cost, pair.change.centered_cost
    assert pair.paired_centered_contrast == k - c == pair.keep.raw_cost - pair.change.raw_cost
    assert pair.contrast == float(k - c)
    assert pair.evaluation_cost(0) == pair.keep.unbiased_cost
    assert pair.evaluation_cost(1) == pair.change.unbiased_cost
    for s in (-1, 1):
        expected = (-100 * s - 1) * k + 100 * s * c - net.expected_shortage_b0
        assert pair.materiality_contrast(s) == expected / 100


def test_extreme_demand_float_cancellation_and_exact_centered_consumers():
    d = 8_000_000_000_000_000_999
    net = des.Network((5.0,), (10.0,), 1, 3, supplier_capacity=1, initial_stock=((0,), (4,)))
    path = des.Path(((d,),) * 3, (False,) * 3, (0,) * 3, ((0,),) * 3)
    pair = des.paired_block(net, des.Policy((0,)), des.Policy((1,)), path=path, trace=True)
    legacy = 0.0
    for period in pair.keep.trace:
        legacy += (d - period.sales[0]) * 10.0
    assert legacy - float(30 * d) == 32768
    assert pair.keep.cost - pair.change.cost == 0
    assert (pair.keep.centered_cost, pair.change.centered_cost) == (-40, -60)
    # Both the optimization contrast and the evaluation score retain the difference.
    assert pair.paired_centered_contrast == pair.contrast == 20
    assert pair.evaluation_cost(0) == 110 and pair.evaluation_cost(1) == 90
    _audit_pair(net, pair)


def test_initial_stock_common_path_and_unequal_demand_even_with_equal_totals():
    ctx = development_contexts()[0]
    net = ctx.network
    policies = intervention(ctx, NAMES["B"])
    path = des.sample_path(net, 490)
    block = des.paired_block(net, *policies, path=path, trace=True)
    assert block.keep.trace[0].opening == block.change.trace[0].opening == net.initial_stock
    assert block.keep.unit_ledger.demand_units_by_store == block.change.unit_ledger.demand_units_by_store
    for t, (a, b) in enumerate(zip(block.keep.trace, block.change.trace)):
        assert a.disrupted == b.disrupted == path.disrupted[t]
        assert a.demand == b.demand == path.demand[t]
        assert all(node.conservation_error == 0 for node in (*a.balances, *b.balances))
    for result in (block.keep, block.change):
        units = result.unit_ledger
        periods = result.trace[net.warmup:]
        assert units.demand_units_by_store == tuple(map(sum, zip(*(p.demand for p in periods))))
        assert units.fulfilled_units_by_store == tuple(map(sum, zip(*(p.sales for p in periods))))
        assert units.transport_units_by_store == tuple(map(sum, zip(*(p.allocation for p in periods))))
        assert units.expedite_units_by_store == tuple(map(sum, zip(*(p.expedited for p in periods))))
        for i, balance in enumerate(result.balances):
            assert units.spoilage_units_by_node[i] == (
                balance.spoiled - result.trace[net.warmup - 1].balances[i].spoiled
            )
            assert units.holding_units_by_node[i] == sum(
                sum(p.opening[i]) - (p.sales[i-1] if i else 0) for p in periods
            )
        independent = fsum((
            units.holding_units * 0.35, units.spoilage_units * 2.65,
            units.transport_units * 0.25, units.expedite_units * 7.0,
            *(-price * count for price, count in zip(net.penalties, units.fulfilled_units_by_store)),
        ))
        assert float(result.centered_cost) == pytest.approx(independent, abs=1e-10)
        assert result.cost == pytest.approx(fsum(p.cost for p in periods), abs=1e-10)
    _audit_pair(net, block)
    rows = list(path.demand)
    rows[-2], rows[-1] = rows[-1], rows[-2]
    other = des.simulate(net, policies[1], path=replace(path, demand=tuple(rows)))
    assert other.shortage_baseline_b0_realized == block.keep.shortage_baseline_b0_realized
    with pytest.raises(ValueError, match="common"):
        des.PairedBlock(block.keep, other, 0, 0)
    with pytest.raises(ValueError, match="common"):
        des.PairedBlock(block.keep, des.simulate(net, policies[1], 491), 0, 0)


def test_warmup_transit_expiry_and_final_close_in_unit_ledger():
    net = des.Network(
        (2.0,), (5.0,), 2, 1, warmup=1, supplier_capacity=1, disrupted_fraction=1,
        retail_leads=(0, 1), expedite_capacity=1, holding_cost=0.35, spoilage_cost=2.65,
        expedite_cost=7.0, transport_cost=0.25, initial_stock=((1, 0), (1, 0)),
    )
    path = des.Path(((100,), (2,)), (False, True), (0, 0), ((1,), (1,)))
    result = des.simulate(net, des.Policy((1,), expedite_thresholds=(1,)), path=path, trace=True)
    first, last = result.trace
    assert first.cost == 0 and first.sales == (1,) and first.allocation == (1,)
    assert last.expired_in_transit == (0, 1) and last.allocation == last.expedited == (1,)
    assert result.unit_ledger == des.UnitLedger((0, 0), (0, 1), (1,), (1,), (0,), (2,), (0,), 2)
    assert result.centered_cost == Q("9.90")
    assert result.raw_cost == Q("19.90")
    _audit(net, result)


@pytest.mark.parametrize("s", [1, -1])
@pytest.mark.parametrize("epsilon", [Q(-1, 10**24), Q(0), Q(1, 10**24)])
def test_exact_materiality_threshold_and_sign(s, epsilon):
    # One final-close transfer, no sales. Both signs have the same b0 = 100.
    fee = (1 + epsilon) if s == 1 else (1 + epsilon) * Q(100, 99)
    net = des.Network((10.0,), (10.0,), 1, 1, initial_stock=((0,), (0,)), transport_cost=fee)
    keep, change = des.Policy((0,)), des.Policy((1,))
    if s == -1:
        keep, change = change, keep
    pair = des.paired_block(net, keep, change, 812)
    assert pair.materiality_contrast(s) == epsilon
    assert pair.materiality_contrast(-s) < 0
    _audit_pair(net, pair)


def test_zero_observations_and_invalid_signs():
    net = des.Network((0.0,), (0.0,), 1, 1, supplier_capacity=0)
    p = des.Policy((0,))
    block = des.paired_block(net, p, p)
    assert block.keep.centered_cost == block.change.centered_cost == block.paired_centered_contrast == 0
    assert block.materiality_contrast(1) == block.materiality_contrast(-1) == 0
    for s in (0, True, 1.0, 2):
        with pytest.raises(ValueError):
            block.materiality_contrast(s)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_and_support_violations_fail_closed(bad):
    ctx = fast_control()
    for name in ("holding_cost", "spoilage_cost", "transport_cost", "expedite_cost"):
        with pytest.raises(ValueError):
            replace(ctx.network, **{name: bad})
    for name in ("penalties", "demand_means"):
        with pytest.raises(ValueError):
            replace(ctx.network, **{name: (bad,)})
    result = des.simulate(ctx.network, ctx.incumbent)
    for name in ("centered_cost", "expected_shortage_b0", "shortage_baseline_b0_realized", "cost"):
        with pytest.raises(ValueError):
            replace(result, **{name: bad})
    for value, interval in ((bad, (0, 1)), (0, (bad, 1)), (0, (1, 0)), (1 + Q(1, 10**30), (0, 1))):
        with pytest.raises(SupportViolationError, match="audit"):
            assert_within_support(value, interval, "audit")
    assert_within_support(Q(1, 7), (Q(1, 7), Q(1, 7)), "closed")


def test_overflow_and_invalid_ledger_are_rejected():
    ctx = fast_control()
    with pytest.raises(ValueError, match="finite"):
        des.simulate(des.Network((0.0,), (1.0,), 1, 1, holding_cost=1e308), des.Policy((2,)))
    units = des.simulate(ctx.network, ctx.incumbent).unit_ledger
    with pytest.raises(ValueError, match="ledger"):
        des.exact_centered_cost_from_ledger(ctx.network, replace(units, demand_units_by_store=(-1,)))


def test_full_batches_charge_past_first_crossing_and_replay_from_visit(monkeypatch):
    ctx = fast_control()
    policies = intervention(ctx, NAMES["B"])
    # Independent stream fields for fit, inspection and scoring in this replay fixture.
    streams = [tuple((stream, 1, 0, visit) for visit in range(16)) for stream in (31, 32, 33)]
    assert len({des.sample_path(ctx.network, key) for tape in streams for key in tape}) == 48
    tape = streams[1]
    full = des.paired_batch(ctx.network, *policies, tape)
    resumed = tuple(pair for i in range(0, 16, 4)
                    for pair in des.paired_batch(ctx.network, *policies, tape[i:i+4]))
    assert len(full) == len(resumed) == 16
    assert sum(pair.trajectories for pair in full) == 32
    for a, b in zip(full, resumed):
        assert a.keep.unit_ledger == b.keep.unit_ledger and a.change.unit_ledger == b.change.unit_ledger
        assert a.paired_centered_contrast == b.paired_centered_contrast
    assert des.paired_batch(ctx.network, *policies, tape[:1])[0].keep.raw_cost == full[0].keep.raw_cost
    crossing = next(i for i, p in enumerate(full, 1) if p.paired_centered_contrast != 0)
    assert 1 <= crossing < len(full)
    monkeypatch.setattr(des, "sample_path", lambda *args: pytest.fail("Partial dispatch"))
    for bad in ((), tape[:3], tape[:1] * 4, (*tape[:3], -1)):
        with pytest.raises(ValueError):
            des.paired_batch(ctx.network, *policies, bad)


def test_support_failure_stops_the_pair_before_delivery(monkeypatch):
    ctx = fast_control()
    keep, change = intervention(ctx, NAMES["B"])
    bounds = paired_contrast_and_materiality_bounds(ctx.network, keep, change)
    invalid = bounds._replace(Z_minus=(Q(10**8), Q(10**9)))
    monkeypatch.setattr("shared_rule_simopt.simulation.des_bounds.paired_contrast_and_materiality_bounds",
                        lambda *args: invalid)
    with pytest.raises(SupportViolationError, match="Z"):
        des.paired_block(ctx.network, keep, change, 190)


def _check_corners(box, b0):
    corners = list(product(box.keep, box.change))
    ds = [k - c for k, c in corners]
    assert box.D == (min(ds), max(ds))
    for s, interval in ((1, box.Z_plus), (-1, box.Z_minus)):
        values = [-s * (k - c) - (k + b0) / 100 for k, c in corners]
        assert interval == (min(values), max(values))


@pytest.mark.parametrize("initial", [((1, 0), (1, 0)), ((0, 1), (1, 1))])
def test_exhaustive_small_lost_sales_demands_and_disruptions(initial):
    # At most two units at any opening, including an initially overstocked store.
    # Demand 2 represents the entire lost-sales tail. All 6**4 paths are covered.
    net = des.Network(
        (1.0,), (5.0,), 2, 2, warmup=2, supplier_capacity=1, dc_capacity=1,
        retail_leads=(1,), disruption_probability=0.5, recovery_probability=0.5,
        disruption_delay=0, expedite_capacity=1, initial_stock=initial,
        holding_cost=Q(1, 3), spoilage_cost=Q(5, 2), transport_cost=Q(1, 5), expedite_cost=3,
    )
    keep = des.Policy((1,), dc_target=1)
    change = replace(keep, expedite_thresholds=(1,))
    original = paired_contrast_and_materiality_bounds(net, keep, change, use_tightened=False)
    tight = paired_contrast_and_materiality_bounds(net, keep, change)
    _check_corners(original, net.expected_shortage_b0)
    _check_corners(tight, net.expected_shortage_b0)
    for demand, states in product(product(range(3), repeat=4), product((False, True), repeat=4)):
        path = des.Path(tuple((d,) for d in demand), states, (0,) * 4, ((1,),) * 4)
        block = des.paired_block(net, keep, change, path=path)
        original.check(block)
        tight.check(block)
        _audit_pair(net, block)


def test_lemma3a_preconditions_exact_floor_and_intersection():
    net = des.Network(
        (1.0,), (3.0,), 2, 2, warmup=2, supplier_capacity=180, dc_capacity=20,
        disrupted_fraction=0.35, retail_leads=(1,), expedite_capacity=120, holding_cost=0.35,
        spoilage_cost=2.65, transport_cost=0.25, expedite_cost=7.0,
    )
    p = des.Policy((2,), dc_target=1, expedite_thresholds=(120,))
    assert net.disrupted_capacity == 63
    # Disruption plus rush is binding. Incorrect float flooring would give 182.
    assert lemma3a_tightened_bounds(net, p) == (
        -3 * (2 + 120 + 120), Q("0.35") * 4 * 183 + Q("2.65") * 3 * 183 + 10 + 14 * 120,
    )
    assert lemma3_original_bounds(net, p) == (-3 * 1203, Q("10.6") * 1203)
    # A loose outbound cap can make the new upper bound worse.
    loose = replace(net, dc_capacity=10**6)
    old = lemma3_original_bounds(loose, p)
    new = lemma3a_tightened_bounds(loose, p)
    assert old[0] < new[0] and old[1] < new[1]
    assert paired_contrast_and_materiality_bounds(loose, p, p).keep == (new[0], old[1])
    for invalid in (replace(net, backlog=True), replace(net, terminal_credit=0.01)):
        for bound in (lemma3_original_bounds, lemma3a_tightened_bounds):
            with pytest.raises(ValueError, match="lost sales"):
                bound(invalid, p)
    for invalid in (replace(net, horizon=3), replace(net, shelf_life=13, warmup=13)):
        with pytest.raises(ValueError, match="even horizon"):
            lemma3a_tightened_bounds(invalid, p)
    for short in (replace(net, warmup=1), replace(net, retail_leads=(0, 1))):
        assert lemma3a_tightened_bounds(short, p) == lemma3_original_bounds(short, p)
    ctx = fast_control()
    pair = intervention(ctx, NAMES["B"])
    assert lemma3a_tightened_bounds(ctx.network, pair[0]) == lemma3_original_bounds(ctx.network, pair[0])
    assert paired_contrast_and_materiality_bounds(ctx.network, *pair) == (
        paired_contrast_and_materiality_bounds(ctx.network, *pair, use_tightened=False)
    )


@pytest.mark.parametrize(("code", "old_median", "tight_median", "reduction"), [
    ("B", 1776, 633, 64.4), ("E", 313, 122, 61.1), ("P", 608, 160, 73.7),
])
def test_all_development_support_and_archived_scale_ratios(code, old_median, tight_median, reduction):
    pilot = Path(__file__).resolve().parents[1] / "docs" / "phase0_des_pilot_summary.json"
    estimates = json.loads(pilot.read_text())["estimates"][NAMES[code]]
    original_ratios, tightened_ratios = [], []
    catalog = development_contexts()
    assert len(estimates) == len(catalog) == 32
    for i, (ctx, row) in enumerate(zip(catalog, estimates)):
        assert row["id"] == ctx.instance_id
        net = ctx.network
        assert net.cost_rates == (Q("0.35"), Q("2.65"), Q("0.25"), 7, 0)
        assert net.disrupted_capacity == net.supplier_capacity * 35 // 100
        keep, change = intervention(ctx, NAMES[code])
        old = paired_contrast_and_materiality_bounds(net, keep, change, use_tightened=False)
        tight = paired_contrast_and_materiality_bounds(net, keep, change)
        # One fixed contract fixture per pair, independent of the historical SE.
        pair = des.paired_block(net, keep, change, (529, i, ord(code), 0))
        _audit_pair(net, pair)
        for bounds in (old, tight):
            _check_corners(bounds, pair.keep.expected_shortage_b0)
            bounds.check(pair)
        for (lo, hi), (a, b) in zip(old, tight):
            assert lo <= a <= b <= hi
        if code == "P" and len(set(net.penalties)) == 1:
            assert row["SE"] == pair.paired_centered_contrast == 0
            assert pair.keep.balances == pair.change.balances
            assert pair.keep.unit_ledger == pair.change.unit_ledger
            assert pair.materiality_contrast(-1) == pair.materiality_contrast(1)
            continue
        sigma = 4 * row["SE"]
        assert sigma > 0
        original_ratios.append(float(max(map(abs, old.D))) / sigma)
        tightened_ratios.append(float(max(map(abs, tight.D))) / sigma)
    assert len(original_ratios) == (16 if code == "P" else 32)
    assert round(median(original_ratios)) == old_median
    assert round(median(tightened_ratios)) == tight_median
    assert round(100 * (1 - median(tightened_ratios) / median(original_ratios)), 1) == reduction


def test_lemma3b_support_power_at_development_planning_signal():
    ctx = development_contexts()[11]
    assert ctx.instance_id == "dev_network_12"
    policies = intervention(ctx, NAMES["B"])
    signal = Q("121.93125") - Q("2534.8625") / 100
    for tight, magnitude, percent in ((False, 68464.46, 0.32), (True, 15734.81, 3.59)):
        bounds = paired_contrast_and_materiality_bounds(ctx.network, *policies, use_tightened=tight)
        B = -bounds.Z_plus[0]
        assert round(float(B), 2) == magnitude
        ceiling = support_power_ceiling(Q(1, 640), signal, B, 512)
        assert ceiling == ((B + signal) / B) ** 512 / 640
        assert round(100 * float(ceiling), 2) == percent
    assert support_power_ceiling(Q(1, 20), 1, 1, 0) == Q(1, 20)
    assert support_power_ceiling(Q(1, 20), 1, 1, 5) == 1
    for bad in ((2, 1, 1, 1), (1, -1, 1, 1), (1, 1, 0, 1), (1, 1, 1, -1)):
        with pytest.raises(ValueError):
            support_power_ceiling(*bad)


@pytest.mark.parametrize(("catalog", "code", "distances", "d_min", "d_old"), [
    (development_contexts, "B", (32, 16, 9, 16, 23, 7), 7, 9),
    (development_contexts, "E", (32, 16, 7, 16, 25, 9), 7, 7),
    (development_contexts, "P", (16, 5, 7, 11, 9, 8), 5, 5),
    (confirmation_contexts, "B", (32, 16, 8, 16, 24, 8), 8, 8),
    (confirmation_contexts, "E", (32, 16, 10, 16, 22, 6), 6, 10),
    (confirmation_contexts, "P", (16, 7, 7, 9, 9, 10), 7, 7),
])
def test_public_projections_only(monkeypatch, catalog, code, distances, d_min, d_old):
    def forbidden(*args, **kwargs):
        pytest.fail("A public projection must never draw outcomes")

    for name in ("sample_path", "simulate", "_run", "paired_block"):
        monkeypatch.setattr(des, name, forbidden)
    contexts = catalog()
    expanded = project_library(contexts, code, "S_dev")
    original = project_library([ctx.network for ctx in contexts], NAMES[code], S_original)
    assert expanded.rule_ids == S_dev[code] == tuple(code + str(i) for i in range(4))
    assert original.rule_ids == S_original[code] == tuple(code + i for i in ("012" if code == "P" else "013"))
    assert original.eligibility_mask == expanded.eligibility_mask
    assert original.d_min == d_old and expanded.d_min == d_min
    assert sum(expanded.eligibility_mask) == (16 if code == "P" else 32)
    assert tuple(expanded.hamming_matrix[i][j] for i in range(4) for j in range(i + 1, 4)) == distances
    for lib in (original, expanded):
        assert len(lib.equivalence_classes) == len(lib.rule_ids)
        for i, name in enumerate(lib.rule_ids):
            assert lib.vectors[name] == expanded.vectors[name]
            assert lib.alias_map[name] == name
            assert lib.mixture_weights[name] == Q(1, len(lib.rule_ids))
            for j, other in enumerate(lib.rule_ids):
                assert lib.hamming_matrix[i][j] == sum(
                    a != b for a, b in zip(lib.vectors[name], lib.vectors[other])
                )
    for i, ctx in enumerate(contexts):
        f = ctx.features
        long = f["shelf_life"] >= 6
        high = f["penalty_ratio"] >= 2
        fee = sum(ctx.network.penalties) / ctx.network.stores > ctx.network.expedite_cost
        eligible = code != "P" or f["penalty_asymmetry"] > 1
        third, fourth = {
            "B": (high, high and long), "E": (fee, fee and f["disruption_risk"] >= .05),
            "P": (f["dc_load"] > 1, long),
        }[code]
        assert expanded.eligibility_mask[i] == eligible
        assert tuple(row[i] for row in expanded.vectors.values()) == (
            0, eligible, eligible and third, eligible and fourth,
        )


def test_alias_weights_lowest_original_tie_and_exact_thresholds():
    net = des.Network((1.0, 2.0), (4.0, 8.0), 6, 2, dc_capacity=3, holding_cost=0.35,
                      spoilage_cost=2.65, expedite_cost=6.0, disruption_probability=0.05)
    b = project_library([net], "B", S_dev)
    assert b.equivalence_classes == (("B0",), ("B1", "B2", "B3"))
    assert b.alias_map == {"B0": "B0", "B1": "B1", "B2": "B1", "B3": "B1"}
    assert b.mixture_weights == {"B0": Q(1, 2), "B1": Q(1, 6), "B2": Q(1, 6), "B3": Q(1, 6)}
    assert b.select({"B3": 2, "B2": 2, "B1": 2, "B0": 1}) == "B1"
    with pytest.raises(ValueError):
        b.select({"B3": 2, "B2": float("nan"), "B1": 2, "B0": 1})
    e = project_library([net, replace(net, expedite_cost=5.9)], "E", S_dev["E"])
    assert e.vectors["E2"] == e.vectors["E3"] == (0, 1)
    p = project_library([net], "P", S_dev)
    assert p.vectors["P2"] == (0,) and p.vectors["P3"] == (1,)
    ties = project_library([replace(net, penalties=(4, 4))], "P", "S_dev")
    assert ties.eligibility_mask == (False,) and ties.d_min == 0
    assert ties.equivalence_classes == (S_dev["P"],)
    assert all(weight == Q(1, 4) for weight in ties.mixture_weights.values())


@pytest.mark.parametrize(("M", "n", "clean", "flip", "average"), [
    (16, 544, 29.541, 42.979, 36.260), (32, 592, 59.092, 89.311, 74.202),
    (64, 665, 140.862, 194.242, 167.552), (128, 752, 307.208, 440.592, 373.900),
])
def test_pooled_grid_joint_risk_beats_frozen_tilt_conditionally(M, n, clean, flip, average):
    risks = []
    for k, expected in enumerate((clean, flip)):
        pooled = exact_pooled_override_binary_risk(M, flips=k)
        tilt = exact_tilt_wald_risk(M, Q(1, 5), M**3, flips=k)
        assert pooled.n_fit == n
        assert pooled.risk_lower == pooled.risk_upper < tilt.risk_lower
        assert round(pooled.risk, 3) == expected
        risks.append(pooled.risk_lower)
    assert round(float(sum(risks) / 2), 3) == average


def test_pooled_reuse_at_a_tied_fit_by_complete_enumeration():
    # Four draws on three sites, one exceptional. In the fitted orientation
    # the barriers are +1 and -2. Solve the two transient states by first steps.
    result = exact_pooled_override_binary_risk(3, r=0, x=Q(4, 5), flips=1, fit_frac=Q(1, 8))
    assert result.n_fit == 4
    error = extra = mistakes = Q(0)
    for orientation in (-1, 1):
        for sequence in product(product(range(3), (-1, 1)), repeat=4):
            weight = Q(1, 2)
            votes = [0] * 3
            truth = (orientation, orientation, -orientation)
            for site, sign in sequence:
                weight *= Q(3 if sign == truth[site] else 2, 15)
                votes[site] += sign
            fitted = 1 if sum(votes) >= 0 else -1
            error += weight * (fitted != orientation)
            for vote, sign in zip(votes, truth):
                score = vote * fitted
                p = Q(3 if sign == fitted else 2, 5)
                if score >= 1 or score <= -2:
                    override = int(score <= -2)
                else:
                    # Starting at zero a down-up loop returns to zero.
                    visits = (2 - p) / (1 - p * (1 - p))
                    override = (1 - p)**2 / (1 - p * (1 - p))
                    if score == -1:
                        visits = 1 + p * visits
                        override = 1 - p + p * override
                    extra += weight * visits
                mistakes += weight * (override if fitted == sign else 1 - override)
    assert result.fit_failure == error == Q(1519, 3375)
    assert result.sampling_cost == (4 + extra) / 25
    assert result.terminal_loss == mistakes * Q(4, 15)


def test_short_fit_worst_orientation_and_conditional_false_change():
    local = direct_binary_minimax_certificate(16, Q(1, 5), 4096)
    assert round(local.v_loc, 6) == 57.113820
    for k, risk in enumerate(exact_tilt_short_fit_m16()):
        assert risk.n_fit == 272
        assert risk.risk_lower == risk.risk_upper < local.v_loc_exact
        assert round(risk.risk, 6) == (40.536066, 49.584535)[k]
        # All ties count as failures in this orientation.
        p = Q(3, 5) - Q(k, 80)
        assert risk.fit_failure == sum(comb(272, j) * p**j * (1 - p)**(272 - j)
                                       for j in range(137))
    assert 16 * Q(2, 3)**21 < Q(1, 20)


def test_p5_113_false_change_under_misspecified_gap():
    site, family = exact_unequal_weak_site_false_change()
    t = Q(19, 21)
    assert site == (t**31 - t**43) / (1 - t**43)
    assert family == 1 - (1 - site)**32
    assert round(float(site), 7) == 0.0318434
    assert round(float(family), 5) == 0.64497
