"""Deterministic operational, accounting and observation checks for the Phase 0 DES."""

import ast
import hashlib
import json
from dataclasses import asdict, replace
from fractions import Fraction
from math import exp, factorial, fsum, sqrt
from pathlib import Path
from statistics import correlation, fmean, stdev, variance

import numpy as np
import pytest

from shared_rule_simopt.baselines.simple_baselines import (
    DirectAdaptiveRaceCRN,
    PooledPlusLocalOverride,
)
from shared_rule_simopt.simulation import perishable_inventory_des as des
from shared_rule_simopt.simulation.inventory_contexts import (
    INTERVENTIONS,
    confirmation_contexts,
    development_contexts,
    fast_control,
    intervention,
)


def test_frozen_catalogs_are_disjoint_by_id_and_physical_network():
    dev, confirm = development_contexts(), confirmation_contexts()
    for split, catalog in (("dev", dev), ("confirm", confirm)):
        assert [c.instance_id for c in catalog] == [f"{split}_network_{i:02d}" for i in range(1, 33)]
        assert len({c.network for c in catalog}) == 32
    assert {c.network.demand_means for c in dev}.isdisjoint(c.network.demand_means for c in confirm)
    assert {c.network for c in dev}.isdisjoint(c.network for c in confirm)

    def digest(catalog):
        data = json.dumps([asdict(c) for c in catalog], sort_keys=True).encode()
        return hashlib.sha256(data).hexdigest()

    assert digest((fast_control(), *dev)) == "69e7d24d0915319908800262c340460ea176aee9255a4ec709f5a6ee57636553"
    assert digest(confirm) == "f1b528466ad8e2bd87af8a6a045a994abc8070ac6533edc6911e6835e6f2c326"


def test_interventions_change_only_the_intended_policy_field():
    for context in (fast_control(), *development_contexts()):
        for name, field in zip(INTERVENTIONS, ("targets", "allocation", "expedite_thresholds")):
            keep, change = intervention(context, name)
            assert keep == context.incumbent and keep != change
            assert replace(change, **{field: getattr(keep, field)}) == keep
        keep, change = intervention(context, "raise_safety_buffer")
        assert all(a < b for a, b in zip(keep.targets, change.targets))


@pytest.mark.parametrize("backlog", [False, True])
def test_every_period_node_and_age_cohort_conserves_units(backlog):
    net = des.Network(
        (3.0, 4.0, 7.0), (5.0, 12.0, 9.0), shelf_life=5, horizon=32, warmup=8,
        supplier_capacity=14, dc_capacity=11, supplier_leads=(0, 1, 2), retail_leads=(1, 2),
        disruption_probability=0.3, recovery_probability=0.6, common_fraction=0.4,
        expedite_capacity=2, backlog=backlog,
    )
    policy = des.Policy((7, 9, 14), dc_target=18, expedite_thresholds=(2, 3, 4))
    result = des.simulate(net, policy, 731, trace=True)
    assert result.conservation_error == 0
    assert len(result.trace) == net.periods
    external = policy.dc_target + sum(policy.targets)
    for t, period in enumerate(result.trace):
        external += period.produced + sum(period.expedited)
        assert period.produced <= (7 if period.disrupted else 14)
        assert sum(period.allocation) <= net.dc_capacity
        assert all(0 <= sent <= order for sent, order in zip(period.allocation, period.orders))
        assert all(0 <= extra <= (2 if period.disrupted else 0) for extra in period.expedited)
        assert external == sum(
            b.fulfilled + b.spoiled + b.on_hand + b.in_transit for b in period.balances
        )
        # Audit cohorts independently. Transfers cancel at the network level.
        residual = [sum(row) for row in zip(*period.opening)]
        for opening, sold in zip(period.opening[1:], period.sales):
            for age in reversed(range(net.shelf_life)):
                used = min(opening[age], sold)
                sold -= used
                residual[age] -= used
            assert sold == 0
        if t:
            for pipeline in result.trace[t - 1].pipelines:
                for due, age, qty in pipeline:
                    if due > t:
                        residual[age] += qty
        expected = [period.produced + sum(period.expedited), *residual[:-1]]
        actual = [sum(row) for row in zip(*period.closing)]
        for balance, stock, pipeline in zip(period.balances, period.closing, period.pipelines):
            assert balance.conservation_error == 0
            assert all(type(qty) is int and qty >= 0 for qty in stock)
            assert sum(stock) == balance.on_hand
            assert sum(qty for _, _, qty in pipeline) == balance.in_transit
            for due, age, qty in pipeline:
                assert due > t and 0 <= age < net.shelf_life and qty > 0
                actual[age] += qty
        assert actual == expected
    assert result.balances == result.trace[-1].balances
    assert 0 <= result.fill_rate <= 1
    assert 0 < result.expedite_rate <= 1
    assert 0 < result.spoilage_rate <= 1


def test_fefo_at_both_echelons_and_transit_expiry_before_arrival():
    net = des.Network(
        (2.0,), (7.0,), 3, 3, supplier_capacity=0, dc_capacity=4, retail_leads=(0, 1),
        initial_stock=((2, 3, 4), (2, 1, 2)), spoilage_cost=3.0, transport_cost=2.0,
    )
    path = des.Path(((3,), (3,), (2,)), (False,) * 3, (0,) * 3, ((1,),) * 3)
    result = des.simulate(net, des.Policy((6,)), path=path, trace=True)
    first, middle, last = result.trace
    assert first.sales == (3,)
    assert first.closing == ((0, 1, 0), (0, 2, 0))
    assert first.pipelines == ((), ((2, 2, 3), (2, 1, 1)))
    assert first.balances[0].spoiled == 4
    assert middle.sales == (2,)
    assert middle.expired_in_transit == (0, 3)
    assert last.opening[1] == (0, 0, 1)
    assert last.sales == (1,) and last.expired_in_transit == (0, 1)
    assert [p.cost for p in result.trace] == [31, 19, 10]
    assert result.cost == 60
    assert result.fill_rate == 6 / 8
    assert result.spoilage_rate == 8 / 14
    # With a guaranteed minimum delay the last-day DC units must stay behind.
    restricted = des.simulate(replace(net, retail_leads=(1,)), des.Policy((6,)), path=path, trace=True)
    assert restricted.trace[0].allocation == (2,)
    assert restricted.trace[0].closing[0] == (0, 0, 3)


def test_disruption_precedes_dispatch_and_emergency_service_is_prospective():
    net = des.Network(
        (0.0,), (10.0,), 5, 2, warmup=1, supplier_capacity=6, retail_leads=(1,),
        disruption_probability=1, recovery_probability=1, disruption_delay=1,
        expedite_capacity=2, expedite_cost=4, backlog=True, terminal_credit=0.5,
        initial_stock=((0,) * 5,) * 2,
    )
    path = des.sample_path(net, 639)
    assert path.disrupted == (True, False, True)
    assert path.supplier_leads == (1, 0, 1)
    result = des.simulate(
        net, des.Policy((4,), dc_target=3, expedite_thresholds=(3,)),
        path=replace(path, demand=((4,), (1,), (1,))), trace=True,
    )
    start, normal, end = result.trace
    assert start.produced == 3 and start.pipelines[0] == ((2, 0, 3),)
    assert start.expedited == (2,) and start.sales == (0,)
    assert start.cost == 0 and start.balances[1].backlog == 4
    assert normal.sales == (2,) and normal.balances[1].backlog == 3
    assert normal.expedited == (0,) and normal.allocation == (6,)
    assert end.opening[0] == (0, 3, 0, 0, 0)
    assert end.expedited == (2,) and end.balances[1].backlog == 4
    assert result.fill_rate == 0  # old backlog served, both new arrivals deferred
    assert (normal.cost, end.cost) == (30, 51)
    assert result.cost == 30 + 51 - 0.5 * (3 + 6 + 2 + 2)


@pytest.mark.parametrize(("share", "expected"), [
    (0.35, 63), (np.float64(0.35), 63), (np.float32(0.35), 63),
    (Fraction(np.int8(7), np.int8(20)), 63), (np.nextafter(0.35, 0.0), 62),
])
def test_disruption_uses_exact_capacity_floor(share, expected):
    assert int(180 * 0.35) == 62
    net = des.Network(
        (0.0,), (1.0,), 3, 1, supplier_capacity=180, disruption_probability=1,
        disrupted_fraction=share, initial_stock=((0,) * 3,) * 2,
    )
    assert type(net.disrupted_capacity) is int
    assert net.disrupted_capacity == expected
    result = des.simulate(net, des.Policy((0,), dc_target=180), trace=True)
    assert result.trace[0].disrupted
    assert result.trace[0].produced == expected
    assert result.conservation_error == 0


def test_disruption_capacity_preserves_development_catalog():
    for context in (fast_control(), *development_contexts()):
        capacity = context.network.supplier_capacity
        assert context.network.disrupted_capacity == (capacity * 35) // 100 == int(capacity * 0.35)


def test_fixed_width_inputs_cannot_wrap_inventory_costs():
    price = Fraction(np.int8(100), np.int8(3))
    net = des.Network(
        (np.int8(0),), (price,), 1, 1, holding_cost=np.int8(80), spoilage_cost=np.int8(80),
    )
    path = des.Path(((4,),), (False,), (0,), ((0,),))
    assert des.simulate(net, des.Policy((0,)), path=path).cost == 400 / 3
    assert des.simulate(net, des.Policy((6,)), path=path).cost == 320
    assert des.exact_newsvendor_expected_cost(
        2, np.int8(0), np.int8(80), price, np.int8(80),
    ) == 320


def test_fixed_width_inputs_cannot_wrap_external_accounting():
    units = np.int8(80)
    assert des.Balance(units, units, 0, 0, 0, 0, 0, 0).conservation_error == 160
    result = des.Result(units, 0, 0, units, 0, 0, 0, 0, (), (), trajectories=units)
    pair = des.PairedBlock(result, replace(result, cost=-units), 0, 0)
    assert pair.contrast == pair.events_processed == pair.trajectories == 160
    high = replace(result, cost=np.int64(2**53 + 1))
    assert des.PairedBlock(high, replace(high, cost=2**53), 0, 0).contrast == 1


def test_priority_rations_a_binding_dc_with_equal_penalties_as_a_control():
    net = des.Network(
        (0.0, 0.0), (2.0, 9.0), 3, 1, dc_capacity=3, initial_stock=((0,) * 3,) * 3,
    )
    keep = des.Policy((4, 2))
    change = replace(keep, allocation="priority_high_penalty")
    assert des.simulate(net, keep, trace=True).trace[0].allocation == (2, 1)
    assert des.simulate(net, change, trace=True).trace[0].allocation == (1, 2)
    symmetric = replace(net, penalties=(2.0, 2.0))
    assert des.simulate(symmetric, change, trace=True).trace[0].allocation == (2, 1)


def test_newsvendor_pathwise_identity_and_poisson_expectation():
    target, mean, holding, penalty, spoilage = 7, 6.0, 0.5, 9.0, 1.5

    def cost(d):
        return (holding + spoilage) * max(target - d, 0) + penalty * max(d - target, 0)

    exact = des.exact_newsvendor_expected_cost(target, mean, holding, penalty, spoilage)
    direct_sum = fsum(cost(d) * exp(-mean) * mean**d / factorial(d) for d in range(80))
    assert exact == pytest.approx(direct_sum, abs=1e-12)
    net = des.Network((mean,), (penalty,), 1, 4096, holding_cost=holding, spoilage_cost=spoilage)
    # Each period independently starts at S because all leftovers expire.
    result = des.simulate(net, des.Policy((target,)), 412, trace=True)
    costs = [p.cost for p in result.trace]
    assert all(p.opening == ((0,), (target,)) for p in result.trace)
    assert costs == [cost(p.demand[0]) for p in result.trace]
    assert result.cost == sum(costs)
    se = stdev(costs) / sqrt(net.horizon)
    print(f"Newsvendor exact={exact:.10f}, mean={fmean(costs):.10f}, SE={se:.10f}, "
          f"absolute deviation in SE={abs(fmean(costs) - exact) / se:.4f}")
    assert abs(fmean(costs) - exact) <= 3 * se
    assert des.exact_newsvendor_expected_cost(0, mean, holding, penalty, spoilage) == mean * penalty
    assert des.exact_newsvendor_expected_cost(target, 0, holding, penalty, spoilage) == target * 2


def test_crn_replay_and_variance_reduction_vs_independent_seeds():
    net = des.Network(
        (4.0, 5.0), (8.0, 9.0), 6, 20, supplier_capacity=14, dc_capacity=11,
        supplier_leads=(0, 1), retail_leads=(0, 1), disruption_probability=0.1,
        recovery_probability=0.4, holding_cost=0.25, common_fraction=0.2,
    )
    keep, change = des.Policy((8, 10), dc_target=12), des.Policy((9, 11), dc_target=12)
    a = des.simulate(net, keep, 0, trace=True)
    b = des.simulate(net, keep, 0, trace=True)
    assert a == replace(b, cpu_sec=a.cpu_sec, wall_sec=a.wall_sec)
    assert des.sample_path(net, 0) == des.sample_path(net, 0)
    blocks = [des.paired_block(net, keep, change, i) for i in range(48)]
    assert blocks[0].keep.cost == a.cost
    assert blocks[0].change.cost == des.simulate(net, change, 0).cost
    assert all(b.cpu_sec >= 0 and b.wall_sec >= 0 and b.events_processed > 0
               and b.trajectories == 2 for b in blocks)
    x, y = [b.keep.cost for b in blocks], [b.change.cost for b in blocks]
    independent = [c - des.simulate(net, change, 100 + i).cost for i, c in enumerate(x)]
    paired_variance = variance(b.contrast for b in blocks)
    print(f"CRN correlation={correlation(x, y):.6f}, paired variance={paired_variance:.6f}, "
          f"independent variance={variance(independent):.6f}")
    assert correlation(x, y) > 0
    assert paired_variance < variance(independent)


def test_scalar_and_tuple_seed_namespaces_and_frozen_streams():
    net = fast_control().network
    for root in (0, 1, des.PILOT_ROOT_SEED):
        block = (root, 0, 0, 0)
        assert np.array_equal(np.random.SeedSequence(root).generate_state(4),
                              np.random.SeedSequence(block).generate_state(4))
        assert des.sample_path(net, root) != des.sample_path(net, block)
    for bad in (-1, True, 2**32, (), (1,), (0, 2**32, 1, 0), (1, 0, 0, 0, 0)):
        with pytest.raises(ValueError, match="uint32"):
            des.sample_path(net, bad)
    states = set()
    for index in range(33):
        for arm in range(len(INTERVENTIONS) if index else 1):
            for draw in range(16):
                seed = (des.PILOT_ROOT_SEED, index, arm, draw)
                expected = np.random.SeedSequence(seed).spawn(4)
                for before, after in zip(expected, des._block_sequence(seed).spawn(4)):
                    state = after.generate_state(4).tobytes()
                    assert state == before.generate_state(4).tobytes()
                    states.add(state)
    assert len(states) == 6208


def test_no_delay_calls_or_spin_loops_in_simulation_package():
    for file in Path(des.__file__).parent.rglob("*.py"):
        tree = ast.parse(file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert all(name.name != "sleep" for name in node.names), file
            if isinstance(node, ast.Call):
                assert getattr(node.func, "attr", None) != "sleep", file
                assert getattr(node.func, "id", None) != "sleep", file
            assert not isinstance(node, ast.While), file
            if isinstance(node, ast.For):
                assert not all(isinstance(s, (ast.Pass, ast.Continue)) for s in node.body), file


def test_direct_and_selective_pooled_races_account_for_each_local_block():
    values = {"a": 4.0, "b": -1.0, "c": 0.0}
    calls = []

    def draw(key, index):
        calls.append((key, index))
        return values[key]

    direct = DirectAdaptiveRaceCRN(min_blocks=3, max_blocks=6).run(values, draw)
    assert [d.action for d in direct.values()] == ["change", "keep", "keep"]
    assert [d.blocks for d in direct.values()] == [3, 3, 6]
    assert len(calls) == len(set(calls)) == 12
    calls.clear()
    pooled = PooledPlusLocalOverride(min_blocks=3, max_blocks=6).run(values, draw)
    assert pooled["a"].blocks == 3 and pooled["a"].action == "change"
    assert pooled["b"].overridden and pooled["b"].action == "keep"
    assert pooled["b"].interval == (-1.0, -1.0)
    assert not pooled["c"].overridden and pooled["c"].action == "change"
    assert len(calls) == len(set(calls)) == sum(d.blocks for d in pooled.values())


def test_phase0_pilot_charges_one_block_per_pair_and_reuses_prefix(monkeypatch):
    from shared_rule_simopt.experiments import run_phase0_des_pilot as pilot

    calls = {}
    dev = development_contexts()
    allowed = {c.network for c in (fast_control(), *dev[:3])}

    def record(net, keep, change, seed):
        assert net in allowed and seed not in calls
        calls[seed] = des.paired_block(net, keep, change, seed)
        return calls[seed]

    monkeypatch.setattr(pilot, "paired_block", record)
    result = pilot.run_phase0_des_pilot(sizes=(1, np.int8(3)), blocks=np.int8(3))
    assert result["total"]["blocks"] == len(calls) == 3 * (1 + 3 * len(INTERVENTIONS))
    assert result["total"]["events"] == sum(b.events_processed for b in calls.values())
    assert result["trajectories"] == 2 * len(calls)
    assert result["max_conservation_error"] == 0
    assert set(result["timing"]) == {"fast_control", "medium_6store", "large_12store"}
    for k, name in enumerate(INTERVENTIONS):
        for i, row in enumerate(result["estimates"][name], start=1):
            values = [calls[pilot.ROOT_SEED, i, k, j].contrast for j in range(3)]
            assert row["id"] == dev[i - 1].instance_id
            assert row["D"] == fmean(values)
            assert row["SE"] == stdev(values) / sqrt(3)
        first = result["results"]["1"][name]
        full = result["results"]["3"][name]
        assert first["signs"] == full["signs"][:1]
        assert first["patterns"]["guard"] == full["patterns"]["guard"][:1]
        assert full["r"] <= full["guard_misses"] <= full["resolved"]
    assert result["results"]["1"]["priority_allocation"]["signs"] == "?"
    assert json.loads(json.dumps(result, allow_nan=False))["results"] == result["results"]
    report = pilot.render_report(result)
    assert all(name in report for name in INTERVENTIONS)
    assert "fast_control" in report and "confirm_network_" not in report


@pytest.mark.parametrize("label", ["ineligible", "dev_foreign", "dev_network_01"])
def test_pilot_refuses_ineligible_catalog_before_drawing(monkeypatch, label):
    from shared_rule_simopt.experiments import run_phase0_des_pilot as pilot

    catalog = development_contexts()
    unknown = replace(fast_control(), instance_id=label)
    monkeypatch.setattr(pilot, "development_contexts", lambda: (unknown, *catalog[1:]))
    monkeypatch.setattr(pilot, "paired_block", lambda *args: pytest.fail("Unexpected draw"))
    with pytest.raises(ValueError, match="development"):
        pilot.run_phase0_des_pilot(sizes=(1,), blocks=2)


def test_fast_control_baselines_consume_complete_crn_contrasts():
    context = fast_control()
    for run, race in enumerate((DirectAdaptiveRaceCRN(2, 4), PooledPlusLocalOverride(2, 4))):
        def draw(name, index):
            pair = intervention(context, name)
            seed = (732, run, INTERVENTIONS.index(name), index)
            return des.paired_block(context.network, *pair, seed).contrast

        decisions = race.run(INTERVENTIONS, draw)
        assert all(2 <= d.blocks <= 4 for d in decisions.values())
        assert decisions["priority_allocation"].mean == 0
        assert decisions["priority_allocation"].interval == (0, 0)


def test_pilot_separates_ties_uncertainty_and_material_misses():
    from shared_rule_simopt.experiments import run_phase0_des_pilot as pilot

    context = fast_control()
    keep = des.simulate(context.network, context.incumbent, 78)

    def estimate(key, deltas):
        pairs = [
            des.PairedBlock(replace(keep, cost=100.0), replace(keep, cost=100.0 - delta), 0, 0)
            for delta in deltas
        ]
        return pilot._estimate(replace(context, instance_id=key), pairs)

    rows = [
        estimate("tie", (0, 0)), estimate("boundary", (1, 3)),
        estimate("small", (0.5, 0.5)), estimate("material", (1, 1)),
    ]
    assert all(row["rho_CRN"] is None for row in rows)
    score = pilot._score(rows, {"patterns": {"guard": "----", "change": "++++"}})
    assert score["signs"] == "??++"
    assert score["resolved"] == score["guard_misses"] == 2
    assert score["r"] == 1
    assert score["material_gaps_by_rule"] == {"guard": {"material": 1.0}, "change": {}}
