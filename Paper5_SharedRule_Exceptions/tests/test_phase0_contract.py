"""Phase 0 adversarial contracts. All paths are fixed or enumerated exactly."""

import sqlite3
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import ceil, exp, fsum, inf, log, nextafter, sqrt
from statistics import fmean

import numpy as np
import pytest
from scipy.stats import binom

from shared_rule_simopt.audit.archive import mirror_artifact, sha256_inventory
from shared_rule_simopt.contracts.rule_contract import (
    GlobalRuleRegistry,
    RuleLifecycle,
    StructuralRuleContract,
    exact_number,
)
from shared_rule_simopt.decision_risk.gates_and_reuse import (
    BudgetedNegativeTransferGuard,
    FactorialAttributionAuditor,
    FlatFIFOMargin,
    FlatSignedExactRecomputer,
    LifecycleResourceController,
    RootCoverage,
    SimultaneousConfidenceReuse,
    check_nonvacuous_coverage,
    AdmissionPolicy,
    TreatmentEvent,
    ValidationDesign,
    ValidationLedger,
)
from shared_rule_simopt.discovery.e_process import (
    BoundedBetting,
    ClippingGuard,
    LifetimeAlphaAllocator,
    ProposalTransaction,
    WitnessMixture,
    exposure_gate,
)
from shared_rule_simopt.discovery.two_stage_solver import TwoStageExceptionSolver
from shared_rule_simopt.evidence.trial_ledger import BetCommitment, IndependentTrialLedger
from shared_rule_simopt.structural_rules.grammar import (
    G0,
    GuardedRule,
    decision_projection,
    diagnose_patterns,
)
from shared_rule_simopt.theory.certificates import (
    _exact,
    clopper_pearson_upper,
    finite_certificate,
    stochastic_sanity,
)


def test_fixture_01_hidden_vertex_power_and_paid_queries():
    d, gap = 4, 0.25
    vertices = tuple(range(1, 2**d))
    m = len(vertices)

    def loss(u, hidden):
        return 0.5 if u == 0 else 0.5 + (-gap if u == hidden else gap)

    for u in range(2**d):
        for bit in range(d):
            assert loss(u, None) <= loss(u | (1 << bit), None)
        if u:
            assert loss(u & (u - 1), u) > loss(u, u)

    def search(order, hidden, budget):
        ledger = IndependentTrialLedger()
        observed = {}
        for step, u in enumerate((0,) + order[:budget]):
            key = str(step)
            ledger.register(key, step, ("value",))
            ledger.record(key, "value", loss(u, hidden))
            observed[u], = ledger.release(key).values
        assert ledger.physical_blocks == ledger.simulated_arms == len(observed) == budget + 1
        assert ledger.trajectories == ledger.batches == len(observed)
        best = min(observed, key=observed.get)
        # Allow one unqueried guess, as in the optimization lower bound.
        return best != 0, best or order[budget], len(observed)

    # Exact uniform random cyclic start, with the same tape under every alternative.
    orders = tuple(vertices[i:] + vertices[:i] for i in range(m))
    for budget in (3, m - 2):
        null = [search(order, None, budget) for order in orders]
        alpha = fmean(reject for reject, _, _ in null)
        assert alpha == 0
        success = []
        for v in vertices:
            paths = [search(order, v, budget) for order in orders]
            power = fmean(reject for reject, _, _ in paths)
            assert power == budget / m <= alpha + (budget + 1) / m
            success.append(fmean(loss(a, v) <= loss(v, v) + gap / 2 for _, a, _ in paths))
        assert min(success) == (budget + 1) / m
        delta = 1 - min(success)
        assert fmean(count for _, _, count in null) >= (1 - delta) * m - 1


def test_fixture_02_all_boundary_nulls_ever_crossing_per_root():
    # Exhaustive finite distribution, with two dependent tests per root.
    failures = 0
    for signs in product((-1, 1), repeat=7):
        levels = LifetimeAlphaAllocator(0.05)
        up = BoundedBetting(1, levels.allocate("up"))
        down = BoundedBetting(1, levels.allocate("down"))
        assert levels.spent == pytest.approx(0.05 * (1 - 1 / 3))
        for sign in signs:
            up.plan(1)
            down.plan(1)
            up.update(sign)
            down.update(-sign)
        assert up.rejected == (signs[:6] == (1,) * 6)
        assert down.rejected == (signs == (-1,) * 7)
        failures += up.rejected or down.rejected
    n = 2**7
    probability = failures / n
    assert probability == 3 / 128 < 0.05

    # Check the one-sided endpoint and its actual coverage for an independent
    # n-root design by summing its binomial law, without simulating FWER.
    upper = [clopper_pearson_upper(k, n) for k in range(n + 1)]
    assert upper[failures] == pytest.approx(0.05945880939140505)
    assert upper[0] == pytest.approx(1 - 0.05 ** (1 / n))
    assert upper[n] == 1
    coverage = fsum(binom.pmf(k, n, probability) for k, u in enumerate(upper) if probability <= u)
    assert coverage >= 0.95
    for k in (0, failures, n - 1):
        assert binom.cdf(k, n, upper[k]) == pytest.approx(0.05)
    for bad in (-1, n + 1):
        with pytest.raises(ValueError):
            clopper_pearson_upper(bad, n)


def _admission(witnesses=(("a", "b"), ("b", "c"))):
    contexts = sorted({a for w in witnesses for a in w})
    mu = {a: Fraction(1, len(contexts)) for a in contexts}
    nu = {w: Fraction(1, len(witnesses)) for w in witnesses}
    return AdmissionPolicy(RootCoverage(mu, nu, mu), 0, 0, 0, "direct")


def _funded(path, *rules, bound=1):
    witnesses = sorted({w for rule in rules for w in rule.witness_set})
    controller = LifecycleResourceController(
        GlobalRuleRegistry(path), alpha_F=0.05, node_cap=10, width_cap=10, dispatch_cap=32,
        compute_cap=100, admission=_admission(witnesses))
    for rule in rules:
        controller.register(rule, bound_L=bound)
        controller.screen(rule.contract_id)
        controller.provision(rule.contract_id, "patch")
    return controller, IndependentTrialLedger(controller)


def _plan(rule, bet=1, arms=("A", "B")):
    return BetCommitment(rule.contract_id, arms, (1, -1) if len(arms) == 2 else (1,),
                         bet, arms, rule.test_budget)


def _register(ledger, key, seed, arms, *plans, **options):
    ledger.register(key, seed, arms, plans, remaining_affected_exposure=100, charge=1, **options)


def _pair(ledger, rule, seed, sign=1, bet=1):
    key = str(seed)
    _register(ledger, key, seed, ("A", "B"), _plan(rule, bet))
    ledger.record(key, "A", sign)
    ledger.record(key, "B", 0)
    return ledger.release(key)


def test_fixture_03_false_parent_does_not_finance_retained_true_child(tmp_path):
    parent = replace(_contract("parent", 1), guard=("violation", "fair"),
                     witness_set=(("violation",), ("fair",)))
    # A separate, narrower null tracks a simultaneous marginal on the same stream.
    covered = replace(_contract("covered_fair", 2, 0.25), guard=("fair",), witness_set=(("fair",),))
    controller, ledger = _funded(tmp_path / "child.sqlite", parent, covered)
    for i in range(6):
        key = str(i)
        _register(ledger, key, i, ("violation", "fair"), _plan(parent, arms=("violation",)),
                  _plan(covered, arms=("fair",)), simultaneous=("covered_fair",))
        ledger.record(key, "violation", 1)
        ledger.record(key, "fair", 1)
        ledger.release(key)
    assert ledger.process("parent").rejected and ledger.process("parent").value == 64
    child = replace(_contract("retained", 3), guard=("fair",), witness_set=(("fair",),))
    controller.register(child)
    controller.screen("retained")
    controller.provision("retained", "fresh patch")
    for receipt in ledger.receipts:
        with pytest.raises(ValueError):
            ledger.independent_product([(receipt.block_id, "retained")])
        with pytest.raises(ValueError):
            ledger.simultaneous_evidence(receipt.block_id, "retained")
        scope = ledger.simultaneous_evidence(receipt.block_id, "covered_fair")
        assert scope.canonical_key == covered.canonical_key != child.canonical_key
        assert scope.law_version == "v1" and scope.witness_id == ("fair",)
        assert scope.process.allocated_level == covered.test_budget
        assert scope.process.value == Fraction(7, 4) ** (int(receipt.block_id) + 1)
        with pytest.raises(ValueError):
            ledger.release(receipt.block_id)
    assert ledger.process("retained").value == 1 and not ledger.process("retained").rejected
    _register(ledger, "fresh", 6, ("fair",), _plan(child, 0.5, ("fair",)))
    ledger.record("fresh", "fair", -1)
    ledger.release("fresh")
    assert ledger.process("retained").value == 0.5 and not ledger.process("retained").rejected


def test_fixture_04_shared_block_marginals_and_joint_dependence(tmp_path):
    marginal_factors = []
    for sign in (-1, 1):
        first = _contract("first", 1)
        second = replace(_contract("second", 2), witness_set=(("A", "B"),))
        controller, ledger = _funded(tmp_path / f"joint{sign}.sqlite", first, second)
        _register(ledger, "joint", 90, ("A", "B"), _plan(first), _plan(second, 0.5),
                  trajectories=12, batches=3)
        ledger.record("joint", "B", 0)
        ledger.record("joint", "A", sign)
        receipt = ledger.release("joint")
        assert receipt.joint_dependence and receipt.values == (sign, 0)
        with pytest.raises(FrozenInstanceError):
            receipt.values = (0, sign)
        factors = [("joint", test) for test in receipt.tests]
        for key in factors:
            assert ledger.independent_product([key]) == ledger.process(key[1]).value
        with pytest.raises(ValueError):
            ledger.release("joint")
        assert (ledger.physical_blocks, ledger.simulated_arms,
                ledger.trajectories, ledger.batches) == (1, 2, 12, 3)
        assert controller.snapshot().seeds == (90,)
        with pytest.raises(ValueError):
            ledger.independent_product(factors)
        marginal_factors.append(tuple(ledger.independent_product([key]) for key in factors))
    assert marginal_factors == [(0, 0.5), (2, 1.5)]
    assert tuple(map(fmean, zip(*marginal_factors))) == (1, 1)
    assert fmean(a * b for a, b in marginal_factors) == 1.5


def test_fixture_05_post_reveal_mate_selection_invalidates_credit(tmp_path):
    for late_arm in ("B", "C"):
        rule = _contract("selection", 1)
        _, ledger = _funded(tmp_path / f"{late_arm}.sqlite", rule)
        _register(ledger, "pair", 8, ("A", "B"), _plan(rule))
        ledger.record("pair", "A", -1)
        with pytest.raises(ValueError):
            ledger.release("pair")
        with pytest.raises(ValueError):
            ledger.record("pair", late_arm, 2, selected_after_reveal=True)
        with pytest.raises(ValueError):
            ledger.release("pair")
        with pytest.raises(ValueError):
            ledger.independent_product([("pair", "selection")])
        assert ledger.physical_blocks == 1 and not ledger.receipts
        assert ledger.process("selection").value == 1


def test_fixture_06_expensive_timeout_cannot_disappear_in_completion_order(tmp_path):
    rule = _contract("cost", 1)
    controller, ledger = _funded(tmp_path / "timeout.sqlite", rule)
    costs = {"slow": 100, "fast": 0}
    for i, key in enumerate(costs):
        _register(ledger, key, i, ("A", "B"), _plan(rule))
        ledger.record(key, "A", 1)
    ledger.record("fast", "B", costs["fast"])
    with pytest.raises(ValueError):
        ledger.release("fast")
    with pytest.raises(ValueError):
        ledger.release("slow", order="completion")
    for key, cost in costs.items():
        if cost > 10:
            ledger.timeout(key, "B")
    ledger = IndependentTrialLedger(controller)
    assert ledger.timeouts == (("slow", "B"),)
    with pytest.raises(ValueError):
        ledger.record("slow", "B", 0)
    for key in costs:
        with pytest.raises(ValueError):
            ledger.release(key)
        with pytest.raises(ValueError):
            ledger.independent_product([(key, "cost")])
    with pytest.raises(ValueError):
        _register(ledger, "retry", 2, ("A", "B"), _plan(rule))
    assert not ledger.receipts
    assert ledger.seed_history == (0, 1)
    assert ledger.physical_blocks == 2 and ledger.trajectories == 4


def test_fixture_07_validate_complete_policy_without_excision(tmp_path):
    law = {"ordinary": 0.75, "counterexample": 0.2, "fallback": 0.05}
    ledger = ValidationLedger(GlobalRuleRegistry(tmp_path / "validation.sqlite"), alpha_V=0.5)
    design = ValidationDesign(
        design_id="original", original_reference_weights=law, complete_policy_id="patch+fallback",
        reference_policy_id="direct", protected_strata=frozenset(), law_version="v1",
        fixed_stratum_counts={j: 4096 for j in law}, bound_L=8, margin=0,
        allocated_validation_alpha=0.05,
    )

    def panel(plan):
        return {j: tuple(f"{plan.design_id}/{j}/{k}" for k in range(n))
                for j, n in plan.fixed_stratum_counts.items()}

    def collect(ids, ordinary):
        # Every ID denotes one independent paired block under the frozen law.
        losses = {"ordinary": ordinary, "counterexample": 8, "fallback": 0}
        return {receipt: losses[j] for j, receipts in ids.items() for receipt in receipts}

    ledger.register(design)
    ids = panel(design)
    for missing in ("counterexample", "fallback"):
        with pytest.raises(ValueError, match="counts"):
            ledger.reserve("original", {j: v for j, v in ids.items() if j != missing})
    with pytest.raises(ValueError, match="counts"):
        ledger.reserve("original", {**ids, "counterexample": ("only-one",)})
    with pytest.raises(ValueError, match="RESERVED"):
        ledger.validate("original", {"unregistered": 1})
    ledger.reserve("original", ids)
    policy = collect(ids, -1)
    actual = ledger.validate("original", policy)
    assert actual.mean == pytest.approx(0.85)
    assert actual.lower > 0 and actual.decision == "INFERIOR"
    assert actual.upper == pytest.approx(1.114089, abs=1e-6)
    with pytest.raises(ValueError, match="RESERVED"):
        ledger.validate("original", policy)

    # The substituted law would reverse the estimated sign on this same panel.
    altered = {"ordinary": 0.94, "counterexample": 0.01, "fallback": 0.05}
    wrong_mean = -altered["ordinary"] + 8 * altered["counterexample"]
    wrong_radius = 8 * sqrt(2 * log(40) * sum(p**2 / 4096 for p in altered.values()))
    assert wrong_mean == pytest.approx(-0.86)
    assert wrong_mean + wrong_radius == pytest.approx(-0.540377, abs=1e-6)
    for name in ("original", "renamed"):
        with pytest.raises(ValueError, match="reference weights"):
            ledger.register(replace(design, design_id=name, original_reference_weights=altered))

    def run(plan, ordinary=-1):
        ledger.register(plan)
        fresh = panel(plan)
        ledger.reserve(plan.design_id, fresh)
        return ledger.validate(plan.design_id, collect(fresh, ordinary))

    for n in (0, 1):
        tiny = replace(design, design_id=f"tiny-{n}", fixed_stratum_counts={j: n for j in law})
        assert run(tiny).decision == "INCONCLUSIVE"
    # A portfolio win can hide protected losses.
    safer = replace(design, design_id="safer", complete_policy_id="safer+fallback")
    ledger.register(safer)
    with pytest.raises(ValueError, match="fresh"):
        ledger.reserve("safer", ids)
    fresh = panel(safer)
    ledger.reserve("safer", fresh)
    assert ledger.validate("safer", collect(fresh, -4)).decision == "CERTIFIED"
    reviewed = run(replace(safer, design_id="review", protected_strata={"counterexample"}), -4)
    assert reviewed.upper < 0 and reviewed.strata["counterexample"][0] > 0
    assert reviewed.decision == "INFERIOR"
    assert ledger.spent == 5 * Fraction(0.05)


def test_fixture_08_parity_guard_and_recursive_erosion():
    mass = {i: 1 / 16 for i in range(16)}
    edges = {(u, u | (1 << b)): 1 / 32 for u in mass for b in range(4) if not u & (1 << b)}
    root = RootCoverage(mass, edges, mass)
    even = {u for u in mass if u.bit_count() % 2 == 0}
    result = check_nonvacuous_coverage(root, even, eta_X=0.5, eta_W=0.1, eta_H=0.5)
    assert result.point_mass == result.exposure_mass == 0.5
    assert result.tuple_mass == 0 and not result.passed
    mass.clear()
    edges.clear()
    # Both splits keep >= 3/4 of the parent. Only the first keeps 3/4 of the root.
    gates = dict(eta_X=0.75, eta_W=0.1, eta_H=0.5)
    assert check_nonvacuous_coverage(root, range(12), **gates).passed
    eroded = check_nonvacuous_coverage(root, range(9), **gates)
    assert eroded.point_mass == 9 / 16 and not eroded.passed
    assert not check_nonvacuous_coverage(root, range(16), kept_witnesses=(), **gates).passed


def test_fixture_09_rare_costly_stratum_excision():
    mu = {"A": 0.49, "B": 0.50, "critical": 0.01}
    omega = {"A": 0.05, "B": 0.05, "critical": 0.90}
    root = RootCoverage(mu, {("A", "B"): 1}, omega, protected={"critical"})
    for threshold in (0.05, 0.5):
        removed = check_nonvacuous_coverage(root, {"A", "B"}, eta_X=0.9, eta_W=1, eta_H=threshold)
        assert removed.point_mass == (Fraction(0.49) + Fraction(0.50)) / sum(map(Fraction, mu.values()))
        assert removed.exposure_mass == 2 * Fraction(0.05) / sum(map(Fraction, omega.values()))
        assert removed.tuple_mass == 1 and removed.missing_protected == {"critical"}
        assert not removed.passed
    assert check_nonvacuous_coverage(root, mu, eta_X=1, eta_W=1, eta_H=1).passed


def test_fixture_10_clipping_reverses_a_mean_null():
    outcomes = [1] * 99 + [1 - 100]
    assert fmean(outcomes) == 0
    with pytest.raises(ValueError):
        ClippingGuard(limit=2)
    with pytest.raises(ValueError):
        ClippingGuard(limit=2, moment_order=2, moment_bound=99, bias_allowance=0.5)
    clipped = ClippingGuard(limit=2, estimand="clipped_mean")
    assert fmean(map(clipped.contrast, outcomes)) == 0.97
    second_moment = fmean(z**2 for z in outcomes)
    corrected = ClippingGuard(limit=2, moment_order=2, moment_bound=second_moment,
                              bias_allowance=second_moment / 2)
    assert fmean(map(corrected.contrast, outcomes)) <= 0
    assert max(abs(corrected.contrast(z)) for z in outcomes) == corrected.L


def test_fixture_10_wrapped_limit_cannot_fund_a_false_rejection():
    limit = Fraction(np.int32(1), np.int32(65537))
    a, p = Fraction(1, 2**18), Fraction(9, 10)
    assert p * a + (1 - p) * (-9 * a) == 0
    assert p * a**3 + (1 - p) * (9 * a)**3 < 2**-47
    T, bias = Fraction(1, 65537), Fraction(1, 2**24)
    assert p * a - (1 - p) * T - bias > 0
    assert (1 + (a - bias) / (T + bias))**17 > 40 and p**17 > Fraction(1, 20)
    with pytest.raises(ValueError, match="Insufficient clipping bias"):
        ClippingGuard(limit, moment_order=3, moment_bound=2**-47, bias_allowance=2**-24)
    required = Fraction(1, 2**47) / T**2
    guard = ClippingGuard(limit, moment_order=np.int8(3), moment_bound=2**-47,
                          bias_allowance=required)
    assert guard.limit**2 == Fraction(1, 4295098369)
    assert p * guard.contrast(a) + (1 - p) * guard.contrast(-9 * a) <= 0


def test_fixture_10_binary_float_correction_survives_subtraction():
    a = Fraction(1, 2**60)
    r = a**2
    masses = ((1 - r) / 2 + a, (1 - r) / 2 - a, r)
    outcomes = (2**-60, -(2**-60), -2.0)
    assert sum(p * Fraction(z) for p, z in zip(masses, outcomes)) == 0
    assert sum(p * Fraction(z)**2 for p, z in zip(masses, outcomes)) == 5 * r - r**2
    guard = ClippingGuard(1.0, moment_order=2.0, moment_bound=float(5 * r),
                          bias_allowance=float(5 * r))
    contrasts = tuple(map(guard.contrast, outcomes))
    assert contrasts == (a - 5 * r, -a - 5 * r, -1 - 5 * r)
    assert guard.L == 1 + 5 * r
    assert sum(p * z for p, z in zip(masses, contrasts)) == -4 * r
    factors = [BoundedBetting.increment(guard.L, Fraction(1, 4), z) for z in contrasts]
    assert sum(p * f for p, f in zip(masses, factors)) < 1


@pytest.mark.parametrize("limit, order, moment, lower", [
    (0.1, 3, 0.05, 4.999999999999999),
    (0.3, 1.5, 0.7, 1.2780193008453875),
])
def test_fixture_10_float_allowance_must_round_outward(limit, order, moment, lower):
    upper = nextafter(lower, inf)
    # Squaring the inequality gives an independent rational test for both orders.
    scale = Fraction(limit)**int(2 * (order - 1))
    assert Fraction(lower)**2 * scale < Fraction(moment)**2 < Fraction(upper)**2 * scale
    with pytest.raises(ValueError, match="Insufficient clipping bias"):
        ClippingGuard(limit, moment_order=order, moment_bound=moment, bias_allowance=lower)
    guard = ClippingGuard(limit, moment_order=order, moment_bound=moment, bias_allowance=upper)
    assert guard.L == Fraction(limit) + Fraction(upper)


def test_fixture_10_exact_fractional_power_and_fixed_width_contrast():
    guard = ClippingGuard(4, moment_order=Fraction(np.int8(3), np.int8(2)),
                          moment_bound=np.float32(1),
                          bias_allowance=Fraction(np.int8(1), np.int8(2)))
    assert guard.contrast(Fraction(np.int8(1), np.int8(97))) == Fraction(1, 97) - Fraction(1, 2)


def _contract(name, i, tolerance=0.0):
    return StructuralRuleContract(
        contract_id=name, estimand="ordered cost", guard=("A", "B", "C"),
        witness_set=(("A", "B"), ("B", "C")), tolerance=tolerance,
        sampling_law="fresh paired draws", noise_envelope="bounded unit contrast",
        birth_time=i, test_budget=Fraction(0.05) / (i * (i + 1)), decision_projection="ordered signs",
        influence_scope=("A", "B", "C"), fallback="direct", law_version="v1",
    )


def _validated(controller, registry, name, patch, *, attach=True):
    policy = controller.provision(name, patch)
    validation = ValidationLedger(registry, alpha_V=0.2)
    weights = _admission().root.mu0
    design = ValidationDesign("v-" + name, weights, policy, "direct", frozenset(), "v1",
                              dict.fromkeys(weights, 16), 1, 0, 0.05)
    validation.register(design)
    receipts = {j: tuple(f"{name}/{j}/{k}" for k in range(16)) for j in weights}
    validation.reserve(design.design_id, receipts)
    result = validation.validate(design.design_id, {key: -1 for ids in receipts.values() for key in ids})
    assert result.decision == "CERTIFIED"
    if attach:
        controller.attach_validation(name, design.design_id)
    return design


def test_fixture_11_alias_restart_rollback_and_failed_patch(tmp_path):
    path = tmp_path / "lifetime.sqlite"
    limits = dict(alpha_F=0.05, node_cap=5, width_cap=2, dispatch_cap=7,
                  compute_cap=15, residual_cap=4, admission=_admission())
    lifetime = LifecycleResourceController(GlobalRuleRegistry(path), **limits)
    parent = _contract("parent", 1)
    with pytest.raises(FrozenInstanceError):
        parent.tolerance = 1
    lifetime.register(parent)
    lifetime.register(_contract("child", 2, 0.1), parent="parent",
                      residual_capacity=4, residual_charge=2)
    lifetime.register(_contract("dependent", 3, 0.2), parent="child")
    lifetime.register(_contract("peer", 4, 0.3))
    for node in ("parent", "child", "dependent", "peer"):
        lifetime.screen(node)
    lifetime.provision("parent", "parent structure")
    lifetime.provision("child", "child structure")
    _validated(lifetime, GlobalRuleRegistry(path), "dependent", "dependent structure")
    _validated(lifetime, GlobalRuleRegistry(path), "peer", "original")
    ledger = IndependentTrialLedger(lifetime)
    for i in range(1, 6):
        _pair(ledger, parent, i)
    assert ledger.process("parent").value == 32
    with ProposalTransaction(lifetime) as first:
        first.stage("dependent", "dependent structure")
        first.stage("peer", "original")
        first.commit()
    assert lifetime.snapshot().structure["dependent"] == "dependent structure"

    with pytest.raises(RuntimeError, match="validation failed"):
        with ProposalTransaction(lifetime) as failed:
            failed.stage("peer", "invalid replacement")
            child = _contract("child", 2, 0.1)
            ledger.register("last", 77, ("A", "B"), (_plan(child, 0), _plan(parent)),
                            charge=3, remaining_affected_exposure=100)
            ledger.record("last", "A", 1)
            ledger.record("last", "B", 0)
            lifetime.charge_fallback(1)
            ledger.release("last")
            failed.commit()
            raise RuntimeError("validation failed")
    registry = GlobalRuleRegistry(path)
    restarted = LifecycleResourceController(registry, **limits)
    snapshot = restarted.snapshot()
    assert snapshot == lifetime.snapshot()
    assert snapshot.levels == {c.contract_id: c.test_budget for c in registry.contracts}
    assert fsum(snapshot.levels.values()) == pytest.approx(0.04)
    assert snapshot.seeds == (1, 2, 3, 4, 5, 77) and snapshot.charge == 11
    assert IndependentTrialLedger(restarted).process("parent").rejected
    assert snapshot.residual_capacity == 4 and snapshot.residual_charge == 2
    assert snapshot.fallback_charge == 1 and snapshot.remaining_compute == 4
    assert snapshot.rejections == {"parent"} and snapshot.revocations == {"child", "dependent"}
    assert snapshot.structure == {"peer": "original"}
    assert snapshot.remaining_dispatches == snapshot.remaining_nodes == 1

    alias = replace(_contract("new name", 5), estimand=" ORDERED   Cost ", tolerance=-0.0,
                    guard=("c", "a", "B", "C"), witness_set=(("b", "C"), ("A", "b")),
                    fallback="new fallback", sampling_law="alternate protocol")
    assert alias.canonical_key == parent.canonical_key
    with pytest.raises(ValueError, match="alias"):
        restarted.register(alias, parent="peer")
    with pytest.raises(ValueError):
        LifecycleResourceController(registry, **{**limits, "dispatch_cap": 100})
    with pytest.raises(ValueError):
        registry.register(_contract("bypass", 5, 0.4))
    with pytest.raises(ValueError, match="width"):
        restarted.register(_contract("third root", 5, 0.4))
    with pytest.raises(ValueError, match="capacity"):
        restarted.register(_contract("oversized", 5, 0.4), parent="peer",
                           residual_capacity=1, residual_charge=1)
    with pytest.raises(ValueError, match="Seed"):
        restarted.dispatch("peer", 77, 1, 1, "forecast")
    with pytest.raises(ValueError):
        with ProposalTransaction(restarted) as transaction:
            transaction.stage("peer", "partial overwrite")
            transaction.stage("dependent", "revoked")
            transaction.commit()
    assert restarted.snapshot() == snapshot
    restarted.register(replace(alias, law_version="v2"), parent="peer")
    restarted.dispatch("peer", 78, 4, 10, "forecast")
    with pytest.raises(ValueError, match="node"):
        restarted.register(_contract("sixth", 6, 0.5), parent="new name")
    with pytest.raises(ValueError, match="dispatch"):
        restarted.dispatch("peer", 79, 0, 10, "forecast")
    with pytest.raises(ValueError, match="Compute"):
        restarted.charge_fallback(1e-16)
    assert restarted.snapshot().remaining_compute == 0


def test_fixture_12_zero_remaining_exposure_declines_before_dispatch(tmp_path):
    controller = LifecycleResourceController(
        GlobalRuleRegistry(tmp_path / "exposure.sqlite"), alpha_F=0.05, node_cap=1,
        width_cap=1, dispatch_cap=1, compute_cap=4, admission=_admission(),
    )
    controller.register(_contract("root", 1))
    controller.screen("root")
    controller.provision("root", "patch")
    before = controller.snapshot()
    for kind in ("known_schedule", "forecast"):
        gate = controller.dispatch("root", 42, 4, 0, kind)
        assert gate.decision == "DECLINE_BEFORE_DISPATCH" and gate.schedule_kind == kind
        assert controller.snapshot() == before
    with pytest.raises(ValueError):
        exposure_gate(1, "guess")
    admitted = controller.dispatch("root", 42, 4, 2, "forecast")
    assert admitted.decision == "ADMIT" and admitted.schedule_kind == "forecast"
    assert controller.snapshot().seeds == (42,) and controller.snapshot().charge == 4


def test_fixture_13_one_flip_finite_separation_and_stochastic_policy():
    certificate = finite_certificate()
    assert (certificate.M, certificate.n0, certificate.n1) == (64, 624, 665)
    assert certificate.clean <= certificate.cap == 25.96
    assert certificate.one_flip_lower > 899.49
    assert certificate.robust < 754.39
    assert round(certificate.uniform_lower, 2) == 2091.42
    # Tiny fixed traces check actual dispatch costs and terminal loss separately
    # from the analytical inequalities. They cannot certify the population risk.
    for amplitude in (0.5, 1.0):
        panel = stochastic_sanity(amplitude)
        for blocks, errors, risk in (
            (panel.clean_blocks, panel.clean_errors, panel.clean_risk),
            (panel.one_flip_blocks, panel.one_flip_errors, panel.one_flip_risk),
        ):
            assert len(blocks) == len(errors) == panel.paths_per_case == 4
            assert min(blocks) > certificate.n1 + certificate.M and len(set(blocks)) > 1
            assert risk == pytest.approx(0.04 * fmean(blocks) + 4096 * fmean(errors))
            assert risk < 0.9 * certificate.robust


def test_fixture_14_global_refit_requires_checks_outside_guard():
    reuse = SimultaneousConfidenceReuse([(0.9, 1.1), (1.9, 2.1)], model_version="v1")
    before = {"keep": (1, 0), "rival": (0, 1)}
    assert reuse.certify("keep", before)
    after = {
        "guarded": ("keep", before),
        "outside": ("keep", {**before, "rival": (0, 0.4)}),
        "new shortlist": ("keep", {**before, "new": (0, 0)}),
        "lost feasibility": ("keep", {"rival": (0, 1)}),
    }
    for key in after:
        assert reuse.register_decision(key, "keep", before)
    reuse.update_model_version("v1", model_id="unrelated")
    assert reuse.register_decision("other", "keep", before, dependencies={"unrelated"})
    guard = {"guarded"}
    assert reuse.recheck(after, guard) == {"guarded": True}
    assert reuse.update_model_version("v2") == after.keys()
    assert reuse.model_version == "v2" and reuse.is_certified("other")
    assert not any(reuse.is_certified(key) for key in after)
    expected = {
        "guarded": True, "outside": False, "new shortlist": False, "lost feasibility": False,
    }
    assert reuse.recheck({"guarded": after["guarded"]}, guard) == expected
    assert not reuse.is_certified("outside")
    assert reuse.recheck(after, guard) == expected
    assert not reuse.is_certified("outside")
    with pytest.raises(ValueError):
        SimultaneousConfidenceReuse([(0.9, 1.1)], assumption_independent=False)


def test_fixture_15_signed_gap_reuse_and_exact_zero_abstention():
    intervals = [(2.9, 3.1), (-4, -2)]
    reuse = SimultaneousConfidenceReuse(intervals)
    flat = FlatSignedExactRecomputer(intervals)
    for w, lower, upper, expected in (
        (0.2, "1.52", "2.08", "RETAIN"),
        (0.5, "-0.55", "0.55", "UNRESOLVED"),
        (0.8, "-2.62", "-0.98", "SWITCH"),
    ):
        # Independent rational oracle using each float's binary ratio.
        q = Fraction(*w.as_integer_ratio())
        endpoints = tuple((1 - q) * Fraction(*a.as_integer_ratio()) + q * b
                          for a, b in zip(*intervals, strict=True))
        result = reuse.weight_shift(w)
        assert result == flat.weight_shift(w)
        assert (result.lower, result.upper, result.decision) == (*endpoints, expected)
        assert result.new_blocks == 0
        # The published decimal inputs retain their exact decimal endpoints.
        decimal_box = [(Decimal("2.9"), Decimal("3.1")), (-4, -2)]
        exact = SimultaneousConfidenceReuse(decimal_box).weight_shift(Decimal(str(w)))
        assert (exact.lower, exact.upper, exact.decision) == (Fraction(lower), Fraction(upper), expected)

    for box, weights in (
        (decimal_box, (Fraction(29, 69), Fraction(31, 51))),
        (intervals, (Fraction(2.9) / (4 + Fraction(2.9)), Fraction(3.1) / (2 + Fraction(3.1)))),
    ):
        for w in weights:
            tie = SimultaneousConfidenceReuse(box).weight_shift(w)
            assert tie == FlatSignedExactRecomputer(box).weight_shift(w)
            assert 0 in (tie.lower, tie.upper) and tie.decision == "UNRESOLVED"

    u = 1 + 2**-17
    v = -3 * u
    assert Fraction(3, 4) * Fraction(u) + Fraction(1, 4) * Fraction(v) == 0
    for engine in (SimultaneousConfidenceReuse, FlatSignedExactRecomputer):
        tie = engine([(u, u), (v, v)]).weight_shift(0.25)
        assert tie.lower == tie.upper == 0 and tie.decision == "UNRESOLVED"
        tiny = engine([(5e-324, 5e-324), (0, 0)]).weight_shift(0.5)
        assert tiny.lower == tiny.upper == Fraction(1, 2**1075)
        assert float(tiny.lower) == 0 and tiny.decision == "RETAIN"
    assert not reuse.certify("a", {"a": (1, 1), "b": (1, 1)})
    assert FlatFIFOMargin.revisit([("B", 1, 1), ("A", 2, 1), ("C", 1, 2)]) == ("B", "C")


def test_fixture_16_identical_traces_receive_no_credit():
    intervals = [(2.9, 3.1), (-4, -2)]
    flat = FlatSignedExactRecomputer(intervals)
    graph = SimultaneousConfidenceReuse(intervals)
    weights = (0.2, 0.8, 0.5, 0.5)

    def trace(engine):
        return [(i, engine.weight_shift(w)) for i, w in enumerate(weights)]

    comparison = FactorialAttributionAuditor.compare(trace(flat), trace(graph), 0.125, 0.5)
    assert comparison.identical
    assert comparison.scheduling_credit is comparison.indexing_credit is False
    assert comparison.overhead_delta == 0.375


def test_fixture_17_hidden_recurrent_fair_state_linear_regret():
    horizon = 8
    # Every prefix has two equiprobable continuations. Even a policy adapting
    # to every past state must incur a mistake on one of the two continuations.
    for policy in (lambda history: 1, lambda history: history[-1] if history else -1,
                   lambda history: 1 if sum(history) > 0 else -1):
        regret = []
        for states in product((-1, 1), repeat=horizon):
            informed = states
            regret.append(sum(policy(states[:t]) != informed[t] for t in range(horizon)))
        assert fmean(regret) == horizon / 2
        for t in range(horizon):
            for prefix in product((-1, 1), repeat=t):
                assert sum(policy(prefix) != sign for sign in (-1, 1)) == 1


def test_fixture_18_inactive_factorial_treatment_suppresses_attribution():
    traces = {
        "F00": (TreatmentEvent("root", "A", "keep"),),
        "H10": (TreatmentEvent("root", "B", "keep"),),
        "F01": (TreatmentEvent("root", "A", "switch"),),
        "G11": (TreatmentEvent("root", "B", "switch"),),
    }
    active = {"F00": 0, "H10": 1, "F01": 1, "G11": 1}
    losses = {"F00": 10, "H10": 8, "F01": 7, "G11": 4}
    audit = FactorialAttributionAuditor.audit
    complete = audit(traces, None, losses)
    assert complete.attributable and complete.activity == active
    assert complete == audit(traces, active, losses)
    assert complete.effects == {"H_at_V0": -2, "V_at_H0": -3, "interaction": -1}
    for outcome in (
        audit({**traces, "H10": ()}, active, losses),
        audit({**traces, "H10": traces["F00"]}, active, losses),
        audit(traces, {**active, "F01": 0}, losses),
        audit(traces, {**active, "G11": 0}, losses),
    ):
        assert not outcome.attributable and not outcome.effects


def test_public_grammar_sign_library_and_lifecycle():
    assert {state.name for state in RuleLifecycle} == {
        "PROPOSED", "SCREENED", "PROVISIONAL", "FALSIFIED", "DECISION_CERTIFIED", "RETIRED",
    }
    assert G0 == {"guarded_order", "approximate_symmetry", "localized_exception"}
    contexts = ("north", "west", "south", "east")
    rules = (
        GuardedRule("guarded_order", ("WEST", "North"), 1, -1),
        GuardedRule("approximate_symmetry", ("north", "west"), 1, -1),
        GuardedRule("localized_exception", ("north",), -1, 1),
    )
    library = diagnose_patterns(decision_projection(rule, contexts) for rule in rules)
    assert library.patterns == ((1, 1, -1, -1), (1, 1, -1, -1), (-1, 1, 1, 1))
    assert library.duplicates == ((0, 1),) and library.min_separation == 0
    assert library.distances == {(0, 1): 0, (0, 2): 3, (1, 2): 3}
    assert library.coordinate_comparisons == 12
    assert diagnose_patterns(library.patterns[1:]).min_separation == 0.75
    with pytest.raises(ValueError):
        decision_projection(rules[0], ["west", "WEST", "north"])


def test_prefix_code_spending_and_persistent_nonrefund(tmp_path):
    config = dict(alpha_F=0.05, node_cap=4, width_cap=4, dispatch_cap=6, compute_cap=6,
                  method="prefix_code", admission=_admission())
    path = tmp_path / "prefix.sqlite"
    lifetime = LifecycleResourceController(GlobalRuleRegistry(path), **config)
    lifetime.register(_contract("first", 1), code="0")
    lifetime.screen("first")
    lifetime.provision("first", "patch")
    ledger = IndependentTrialLedger(lifetime)
    for seed in range(6):
        _pair(ledger, _contract("first", 1), seed)
    assert lifetime.snapshot().rejections == {"first"}
    restarted = LifecycleResourceController(GlobalRuleRegistry(path), **config)
    second = replace(_contract("second", 2, 0.1), test_budget=0.0125)
    with pytest.raises(ValueError, match="prefix"):
        restarted.register(second, code="01")
    restarted.register(second, code="10")
    third = replace(_contract("third", 3, 0.2), test_budget=0.0125)
    with pytest.raises(ValueError, match="prefix"):
        restarted.register(third, code="1")
    restarted.register(third, code="11")
    assert fsum(restarted.snapshot().levels.values()) == 0.05


def test_visit_bound_rounds_outward_near_a_unit_level():
    alpha = nextafter(1.0, 0.0)
    process = WitnessMixture(1, alpha, {"w": 1}, {"w": 2**-62})
    with localcontext() as ctx:
        ctx.prec = 140
        delta = Decimal(2)**-62
        crossing = -2 * Decimal.from_float(alpha).ln() / delta**2
        assert ceil(crossing) == 4_722_366_482_869_645_475_841
        analytical = crossing + 2 / delta
        for q in (1, Fraction(np.int8(1), np.int8(23))):
            bound = process.visit_bound("w", q=q)
            expected = analytical * int(q.denominator) / int(q.numerator)
            assert nextafter(bound, 0.0) < expected <= bound


def test_visit_bound_refines_when_the_level_rounds_to_one_at_low_precision():
    alpha = 1 - Fraction(1, 10**100)
    process = WitnessMixture(1, alpha, {"w": 1}, {"w": Fraction(1, 10**100)})
    # -ln(1-u) is strictly greater than u.
    bound = process.visit_bound("w")
    assert nextafter(bound, 0) <= 4 * 10**100 < bound


def test_predictable_witness_mixture_visit_bound_and_idle_wealth():
    process = WitnessMixture(2, 0.05, {"rare": 0.25, "idle": 0.75}, {"rare": 1, "idle": 0.1})
    bound = 8 * (log(1 / (0.05 * 0.25)) + 0.5)
    assert process.visit_bound("rare") == pytest.approx(bound)
    assert process.visit_bound("rare", q=0.1) == pytest.approx(10 * bound)
    with pytest.raises(ValueError):
        process.visit_bound("rare", q=0)
    with pytest.raises(ValueError):
        process.update(1)
    for visits in range(1, int(bound) + 1):
        process.plan("rare")
        with pytest.raises(ValueError):
            process.plan("idle")
        # At the deterministic drift 1, log growth equals the lower bound.
        assert process.update(1) == pytest.approx(exp(1 / 8))
        expected = 0.75 + 0.25 * exp(visits / 8)
        assert process.value == pytest.approx(expected)
        assert process.rejected == (expected >= 20)
    assert process.rejected and 0.25 * exp(visits / 8) >= 20
    linear = BoundedBetting(1, 0.05)
    linear.plan(0.5)
    with pytest.raises(ValueError):
        linear.update(1.1)
    with pytest.raises(ValueError):
        linear.plan(0.5)


def test_bounded_betting_exact_crossing_and_adjacent_level():
    for n in (4, 25):
        exact = BoundedBetting(1, 2**-n)
        below = BoundedBetting(1, nextafter(2**-n, 0))
        for _ in range(n):
            for process in (exact, below):
                assert not process.rejected
                process.plan(1)
                process.update(1)
        assert exact.value == below.value == 2**n
        assert exact.rejected and not below.rejected


def test_budgeted_negative_transfer_displacement_and_exposure():
    guard = BudgetedNegativeTransferGuard(tau=5, gamma=4, beta=Fraction(1, 20), B=2, H=20, B0=100, b=20)

    def direct_loss(budget):
        return 800 / budget

    result = guard.evaluate(5, [(10, -0.5), (10, Fraction(2, 5))], direct_loss)
    assert result.allowed and result.exposure_charge == 4
    assert result.direct_budget == 80 and result.displacement == 2
    assert result.bound == 5 + 4 + 0.05 * 2 * 20
    assert result.total_bound == 13
    for spend, switches in ((1, [(20, 2)]), (6, []), (1, [(21, 0)])):
        refused = guard.evaluate(spend, switches, direct_loss)
        assert not refused.allowed and refused.bound is refused.total_bound is None


def test_registration_order_fresh_streams_and_credit_once(tmp_path):
    test = _contract("test", 1)
    controller, ledger = _funded(tmp_path / "order.sqlite", test, bound=2)
    for i in (1, 2):
        _register(ledger, str(i), i, ("A", "B"), _plan(test))
    with pytest.raises(ValueError):
        _register(ledger, "replay", 1, ("A", "B"), _plan(test))
    for i in (2, 1):
        ledger.record(str(i), "A", i)
        ledger.record(str(i), "B", 0 if i == 1 else 3)
    ledger = IndependentTrialLedger(controller)
    with pytest.raises(ValueError):
        ledger.release("2")
    assert ledger.release("1").values == (1, 0)
    assert ledger.process("test").value == 1.5
    assert ledger.release("2").values == (2, 3)
    with pytest.raises(ValueError):
        ledger.release("2")
    with pytest.raises(ValueError):
        ledger.independent_product([("2", "test")])
    assert ledger.independent_product([("1", "test"), ("2", "test")]) == 0.75
    assert ledger.process("test").value == 0.75


def test_durable_mirror_inventory_and_atomic_replacement(tmp_path):
    source = tmp_path / "record.txt"
    source.write_bytes(b"first version")
    mirror = tmp_path / "mirror"
    published = mirror_artifact(source, mirror, relative_name="run/record.txt")
    assert published.read_bytes() == b"first version"
    with published.open("rb") as previous:
        source.write_bytes(b"next version")
        assert mirror_artifact(source, mirror, relative_name="run/record.txt") == published
        # A reader holding the previous inode must never see a partial rewrite.
        assert previous.read() == b"first version"
    digest = sha256(b"next version").hexdigest()
    assert sha256_inventory([published, source]) == {str(published): digest, str(source): digest}
    assert list(published.parent.iterdir()) == [published]
    with pytest.raises(ValueError):
        mirror_artifact(source, mirror, relative_name="../outside")


def test_post_reveal_betting_386_of_1024_paths_is_unfundable(tmp_path):
    paths = tuple(product((-1, 1), repeat=10))
    level = Fraction(0.05) / 2
    # Betting only on positives doubles wealth for every positive observation.
    assert sum(level * 2**s.count(1) >= 1 for s in paths) == 386
    assert Fraction(386, len(paths)) == Fraction(386, 1024) > 0.05
    assert sum(s[:6] == (1,) * 6 for s in paths) == 16
    rule = replace(_contract("up", 1), guard=("z",), witness_set=(("z",),))
    controller, ledger = _funded(tmp_path / "timing.sqlite", rule)
    with pytest.raises(ValueError, match="pre-reveal"):
        ledger.register("0", 0, ("z",), ("up",))
    assert not controller.snapshot().seeds
    for i, sign in enumerate((-1,) * 4 + (1,) * 6):
        key, arms = str(i), ("z",)
        _register(ledger, key, i, arms, _plan(rule, arms=arms))
        ledger.record(key, "z", sign)
        with pytest.raises(ValueError, match="fresh"):
            _register(ledger, key, i, arms, _plan(rule, int(sign > 0), arms))
        receipt = ledger.release(key)
        assert receipt.commitments == (_plan(rule, arms=arms),)
        with pytest.raises(ValueError, match="fresh"):
            _register(ledger, key, i, arms, _plan(rule, int(receipt.values[0] > 0), arms))
    state = ledger.process("up")
    assert state.value == 0 and not state.rejected
    with pytest.raises(FrozenInstanceError):
        state.value = 1


def test_no_restart_laundering_across_four_six_block_attempts(tmp_path):
    assert 1 - Fraction(63, 64)**4 > 0.05
    path = tmp_path / "attempts.sqlite"
    rule = _contract("up", 1)
    limits = dict(alpha_F=0.05, node_cap=10, width_cap=10, dispatch_cap=32,
                  compute_cap=100, admission=_admission())
    _funded(path, rule)
    for attempt in range(4):
        controller = LifecycleResourceController(GlobalRuleRegistry(path), **limits)
        with pytest.raises(ValueError):
            controller.register(rule)
        fresh = BoundedBetting(1, 0.025)
        ledger = IndependentTrialLedger(controller)
        assert ledger.process("up").value == int(attempt == 0)
        for t in range(6):
            sign = -1 if attempt == t == 0 else 1
            _pair(ledger, rule, attempt * 6 + t, sign)
            fresh.plan(1)
            fresh.update(sign)
        assert fresh.rejected == (attempt > 0)
        assert ledger.process("up").value == 0 and not ledger.process("up").rejected
        assert not controller.snapshot().rejections
    assert ledger.physical_blocks == 24 and controller.snapshot().charge == 24


def test_child_seven_replays_and_fabricated_product_cannot_buy_a_crossing(tmp_path):
    parent = _contract("parent", 1)
    controller, ledger = _funded(tmp_path / "replay.sqlite", parent)
    original = _pair(ledger, parent, 1)
    child = replace(_contract("child", 2), witness_set=(("A", "B"),))
    controller.register(child, parent="parent")
    controller.screen("child")
    controller.provision("child", "child patch")
    fake = BoundedBetting(1, child.test_budget)
    for _ in range(7):
        fake.plan(1)
        fake.update(original.values[0])
        with pytest.raises(ValueError):
            _register(ledger, "1", 1, original.arms, _plan(child))
        with pytest.raises(ValueError):
            ledger.independent_product([("1", "child")])
        with pytest.raises(ValueError):
            ledger.simultaneous_evidence("1", "child")
    assert fake.value == 128 and fake.rejected
    assert ledger.process("child").value == 1 and not ledger.process("child").rejected
    assert ledger.independent_product([("1", "parent")]) == 2
    with pytest.raises(ValueError):
        ledger.independent_product([("1", "parent", 1e20)])
    with pytest.raises(ValueError):
        ledger.independent_product([("1", "parent")] * 7)
    with pytest.raises(ValueError, match="separate funded"):
        _register(ledger, "2", 2, original.arms, _plan(parent), simultaneous=("child",))
    assert not controller.snapshot().rejections


def test_frozen_contrast_and_joint_release_are_atomic_across_restart(tmp_path):
    parent = _contract("wide", 1)
    strict = _contract("tight", 2, 0.5)
    controller, ledger = _funded(tmp_path / "frozen.sqlite", parent, strict)
    with pytest.raises(ValueError):
        replace(_plan(parent), oriented_contrast=(-1, 1))
    for plan in (replace(_plan(parent), allocated_level=0.05), _plan(parent, arms=("B", "A")),
                 _plan(parent, arms=("A", "C")), _plan(parent, arms=("B", "C"))):
        with pytest.raises(ValueError):
            _register(ledger, "bad", 0, ("A", "B"), plan)
    assert ledger.physical_blocks == controller.snapshot().charge == 0
    _register(ledger, "joint", 1, ("A", "B"), _plan(parent), _plan(strict))
    ledger.record("joint", "A", -1)
    ledger.record("joint", "B", 0)
    with pytest.raises(ValueError, match="envelope"):
        ledger.release("joint")
    restarted = IndependentTrialLedger(controller)
    with pytest.raises(ValueError):
        restarted.release("joint")
    with pytest.raises(ValueError):
        _pair(restarted, parent, 2)
    assert not restarted.receipts and controller.snapshot().charge == 1
    assert restarted.process("wide").value == restarted.process("tight").value == 1


def test_work_counts_require_each_arm_per_batch_or_one_explicit_shared_path():
    ledger = IndependentTrialLedger()
    for trajectories, batches, shared in ((1, 1, False), (2, 2, False), (1, 2, True), (2, 1, True)):
        with pytest.raises(ValueError):
            ledger.register("block", 1, ("A", "B"), trajectories=trajectories, batches=batches,
                            shared_path=shared)
    assert ledger.physical_blocks == 0
    ledger.register("block", 1, ("A", "B"), trajectories=1, batches=1, shared_path=True)
    ledger.record("block", "A", 0)
    ledger.record("block", "B", 1)
    assert ledger.release("block").shared_path
    assert ledger.trajectories == ledger.batches == 1 and ledger.simulated_arms == 2


def test_exact_linear_crossing_at_nonterminating_ratio():
    process = BoundedBetting(3, 0.5)
    for z in (1, 1.5):
        assert not process.rejected
        process.plan(1)
        process.update(z)
    assert process.value == 2 and process.rejected


@pytest.mark.parametrize("convert", [exact_number, _exact])
def test_exact_converters_unwrap_both_components_and_int_subclasses(convert):
    class WrappedInt(int):
        @property
        def numerator(self):
            return np.int8(self)

    for value, expected in ((Fraction(np.int8(-1), np.int8(7)), Fraction(-1, 7)),
                            (WrappedInt(3), Fraction(3))):
        result = convert(value)
        assert result == expected
        assert type(result.numerator) is type(result.denominator) is int
    with pytest.raises(ValueError):
        convert(True)


@pytest.mark.parametrize("observation, bound, factor", [
    (Fraction(np.int8(-1)), 7, Fraction(6, 7)),
    (Fraction(np.int64(2**59 + 1)), 2**60, 1 + Fraction(2**59 + 1, 2**60)),
])
def test_numpy_backed_fraction_betting_stays_exact(observation, bound, factor):
    process = BoundedBetting(bound, Fraction(1, 20))
    for step in range(1, 4):
        process.plan(1)
        assert process.update(observation) == factor
        assert process.value == factor**step > 0


def test_numpy_backed_fraction_validation_exceeds_int64_without_wrapping(tmp_path):
    ledger = ValidationLedger(GlobalRuleRegistry(tmp_path / "exact.sqlite"), alpha_V=0.05)
    large = 2**59 + 1
    panel = {str(i): Fraction(np.int64(large)) for i in range(16)}
    panel["negative"] = Fraction(np.int8(-1))
    ledger.register(ValidationDesign("exact", {"x": 1}, "patch", "ref", frozenset(), "law",
                                     {"x": len(panel)}, large, 0, 0.05))
    ledger.reserve("exact", {"x": tuple(panel)})
    result = ledger.validate("exact", panel)
    assert result.mean == Fraction(16 * large - 1, 17)
    assert 0 < result.lower < result.mean < result.upper
    assert result.mean - result.lower == result.upper - result.mean
    assert result.decision == "INFERIOR"


@pytest.mark.parametrize("failure", ["commit", "evaluation", "storage"])
def test_complete_panel_failure_is_durable_and_cannot_be_redrawn(tmp_path, monkeypatch, failure):
    path = tmp_path / "failed.sqlite"
    registry = GlobalRuleRegistry(path)
    ledger = ValidationLedger(registry, alpha_V=0.1)
    design = ValidationDesign("failed", {"x": 1}, "patch", "ref", frozenset(), "law",
                              {"x": 2}, 1, 0, 0.05)
    ledger.register(design)
    ids = {"x": ("first", "second")}
    ledger.reserve("failed", ids)
    if failure == "commit":
        transaction = registry.transaction

        @contextmanager
        def fail_first_commit():
            monkeypatch.setattr(registry, "transaction", transaction)
            with transaction() as db:
                yield db
                raise sqlite3.OperationalError("simulated commit failure")

        monkeypatch.setattr(registry, "transaction", fail_first_commit)
        error = sqlite3.OperationalError
    elif failure == "evaluation":
        def fail_evaluation(design, totals):
            raise ArithmeticError("simulated evaluation failure")

        monkeypatch.setattr("shared_rule_simopt.decision_risk.gates_and_reuse._evaluate_panel",
                            fail_evaluation)
        error = ArithmeticError
    else:
        with registry.transaction() as db:
            db.execute("""
                CREATE TRIGGER fail_write BEFORE UPDATE OF paired_difference ON g2_receipts
                WHEN OLD.receipt_id = 'second'
                BEGIN SELECT RAISE(ROLLBACK, 'simulated storage failure'); END
            """)
        error = sqlite3.IntegrityError

    with pytest.raises(error, match=f"simulated {failure} failure"):
        ledger.validate("failed", {"first": 1, "second": 1})
    restarted = ValidationLedger(GlobalRuleRegistry(path), alpha_V=0.1)
    with registry.transaction() as db:
        assert db.execute("SELECT state FROM g2_designs").fetchone() == ("INVALID",)
        assert db.execute("SELECT paired_difference FROM g2_receipts").fetchall() == [(None,), (None,)]
    assert restarted.spent == design.allocated_validation_alpha
    with pytest.raises(ValueError, match="RESERVED"):
        restarted.validate("failed", {"first": -1, "second": -1})
    with pytest.raises(ValueError, match="REGISTERED"):
        restarted.reserve("failed", {"x": ("fresh-1", "fresh-2")})
    restarted.register(replace(design, design_id="other"))
    with pytest.raises(ValueError, match="fresh"):
        restarted.reserve("other", ids)


def test_outward_mixture_near_one_and_conventional_thirteenth_visit():
    process = WitnessMixture(1, nextafter(1.0, 0.0), {"x": 0.25, "y": 0.75},
                             {"x": 1e-10, "y": 1e-10})
    process.plan("x")
    process.update(0)
    assert not process.rejected
    z = 0.7304409441195377
    for observation, crossed in ((z, False), (nextafter(z, 1), True)):
        process = WitnessMixture(1, 0.05, {"x": 1}, {"x": 1})
        for _ in range(13):
            assert not process.rejected
            process.plan("x")
            process.update(observation)
        assert process.rejected is crossed


def test_mixture_refines_ambiguous_interval_and_inspection_waits_until_24():
    from random import Random

    with localcontext() as ctx:
        ctx.prec = 160
        center = Fraction(Decimal("-0.5").exp())
    for delta in (-1, 1):
        process = WitnessMixture(1, center + Fraction(delta, 10**130), {"x": 1}, {"x": 1})
        process.plan("x")
        process.update(1)
        assert process.rejected == (delta > 0)
    solver = TwoStageExceptionSolver(((1,) * 8, (-1,) * 8), 0.5, 1, 677.6263578034404, 0.05)
    assert solver.plan.sweep.a0 * Fraction(5, 4)**23 < 1
    assert solver.solve(lambda j: -0.5 if j == 0 else 0.5, rng=Random(1)).sweep_visits[0] == 24


def test_prefix_code_subnormal_pathwise_cap_and_durable_levels(tmp_path):
    alpha = 1.5e-323
    allocator = LifetimeAlphaAllocator(alpha, "prefix_code")
    config = dict(alpha_F=alpha, node_cap=2, width_cap=2, dispatch_cap=0, compute_cap=0,
                  method="prefix_code")
    registry = GlobalRuleRegistry(tmp_path / "subnormal.sqlite")
    for i, code in enumerate(("0", "1"), 1):
        level = allocator.allocate(code, code)
        assert level == Fraction(alpha) / 2
        controller = LifecycleResourceController(registry, **config)
        controller.register(replace(_contract(code, i, i), test_budget=level), code=code)
    assert sum(controller.snapshot().levels.values()) == allocator.spent == Fraction(alpha)
    assert 2 * Fraction(float(level)) > Fraction(alpha)


def test_managed_registry_external_connection_and_integer_parent_are_refused(tmp_path):
    registry = GlobalRuleRegistry(tmp_path / "tree.sqlite")
    config = dict(alpha_F=0.05, node_cap=3, width_cap=1, dispatch_cap=6, compute_cap=6,
                  admission=_admission())
    controller = LifecycleResourceController(registry, **config)
    parent = _contract("1", 1)
    controller.register(parent)
    with registry.transaction() as db:
        with pytest.raises(ValueError, match="external"):
            registry.register(_contract("bypass", 2, 0.1), connection=db)
        types = {r[1]: r[2] for r in db.execute("PRAGMA table_info(g3_births)")}
        assert types["parent"] == types["id"] == "TEXT"
    assert registry.contracts == (parent,)
    controller.screen("1")
    controller.provision("1", "base")
    child = _contract("child", 2, 0.1)
    for invalid in (1, "", " "):
        with pytest.raises(ValueError):
            controller.register(child, parent=invalid)
        with pytest.raises(ValueError):
            controller.screen(invalid)
        with pytest.raises(ValueError):
            replace(child, contract_id=invalid)
    controller.register(child, parent="1")
    controller.register(_contract("grandchild", 3, 0.2), parent="child")
    controller.screen("grandchild")
    _validated(controller, registry, "grandchild", "dependent")
    controller.commit_structure({"grandchild": "dependent"})
    controller.certify("grandchild")
    assert controller.deploy("grandchild") == ("dependent", "direct")
    ledger = IndependentTrialLedger(controller)
    for seed in range(6):
        _pair(ledger, parent, seed)
    restarted = LifecycleResourceController(registry, **config)
    assert restarted.snapshot().revocations == {"child", "grandchild"}
    assert restarted.snapshot().states == {"1": RuleLifecycle.FALSIFIED,
                                           "child": RuleLifecycle.RETIRED,
                                           "grandchild": RuleLifecycle.RETIRED}
    assert restarted.history("1")[-1] is RuleLifecycle.FALSIFIED
    assert restarted.history("grandchild")[-2:] == (
        RuleLifecycle.DECISION_CERTIFIED, RuleLifecycle.RETIRED)
    with pytest.raises(ValueError):
        restarted.deploy("grandchild")
    with pytest.raises(ValueError):
        _pair(ledger, parent, 7)
    assert ledger.process("1").rejected and ledger.process("1").value == 64


def test_sqlite_capacity_above_binary_precision_cannot_round_away_one(tmp_path):
    controller = LifecycleResourceController(
        GlobalRuleRegistry(tmp_path / "capacity.sqlite"), alpha_F=0.05, node_cap=3, width_cap=3,
        dispatch_cap=0, compute_cap=3, residual_cap=2**53)
    controller.register(_contract("full", 1), residual_capacity=2**53, residual_charge=1)
    before = controller.snapshot()
    with pytest.raises(ValueError, match="capacity"):
        controller.register(_contract("overshoot", 2, 0.1), residual_capacity=1, residual_charge=1)
    assert controller.snapshot() == before
    assert before.residual_capacity == 2**53 and before.residual_charge == 1


def test_lifecycle_requires_g1_matching_g2_then_explicit_deployment(tmp_path):
    registry = GlobalRuleRegistry(tmp_path / "gates.sqlite")
    config = dict(alpha_F=0.05, node_cap=4, width_cap=4, dispatch_cap=1, compute_cap=1,
                  admission=replace(_admission(), eta_X=1, eta_W=1, eta_H=1))
    controller = LifecycleResourceController(registry, **config)
    rule = _contract("root", 1)
    with pytest.raises(ValueError, match="guard"):
        replace(rule, guard=("A",), witness_set=(("A", "B"),))
    controller.register(rule)
    controller.register(replace(_contract("eroded", 2), guard=("A", "B"), witness_set=(("A", "B"),)))
    with pytest.raises(ValueError, match="G1"):
        controller.screen("eroded")
    with pytest.raises(ValueError):
        controller.provision("root", "unauthorized")
    with pytest.raises(ValueError):
        controller.commit_structure({"root": "unauthorized"})
    assert controller.screen("root").passed
    assert controller.snapshot().states["root"] is RuleLifecycle.SCREENED
    with pytest.raises(ValueError):
        controller.screen("root")
    with pytest.raises(ValueError):
        controller.deploy("root")
    design = _validated(controller, registry, "root", "valid", attach=False)
    with pytest.raises(ValueError):
        controller.commit_structure({"root": "valid"})
    controller.register(_contract("other", 3, 0.2))
    controller.screen("other")
    controller.provision("other", "valid")
    with pytest.raises(ValueError, match="scope"):
        controller.attach_validation("other", design.design_id)
    controller.attach_validation("root", design.design_id)
    with pytest.raises(ValueError):
        controller.certify("root")
    with pytest.raises(ValueError):
        controller.commit_structure({"root": "unvalidated replacement"})
    controller.commit_structure({"root": "valid"})
    assert controller.snapshot().states["root"] is RuleLifecycle.PROVISIONAL
    with pytest.raises(ValueError):
        controller.deploy("root")
    controller = LifecycleResourceController(registry, **config)
    controller.certify("root")
    assert controller.snapshot().states["root"] is RuleLifecycle.DECISION_CERTIFIED
    assert controller.deploy("root") == ("valid", "direct")
    with pytest.raises(ValueError):
        controller.provision("root", "another")
    controller.retire("root")
    assert controller.snapshot().states["root"] is RuleLifecycle.RETIRED
    assert controller.history("root") == (
        RuleLifecycle.PROPOSED, RuleLifecycle.SCREENED, RuleLifecycle.PROVISIONAL,
        RuleLifecycle.DECISION_CERTIFIED, RuleLifecycle.RETIRED)
    assert not controller.snapshot().structure
    with pytest.raises(ValueError):
        controller.deploy("root")


def test_discovery_and_validation_physical_ids_are_disjoint_both_ways(tmp_path):
    path = tmp_path / "physical.sqlite"
    rule = _contract("test", 1)
    controller, ledger = _funded(path, rule)
    _pair(ledger, rule, 1)
    g2 = ValidationLedger(GlobalRuleRegistry(path), alpha_V=0.05)
    g2.register(ValidationDesign("design", {"x": 1}, "patch+fallback", "ref", frozenset(),
                                 "law", {"x": 1}, 1, 0, 0.05))
    with pytest.raises(ValueError, match="recycle"):
        g2.reserve("design", {"x": ("1",)})
    g2.reserve("design", {"x": ("2",)})
    with pytest.raises(ValueError, match="recycle"):
        _pair(ledger, rule, 2)
    assert controller.snapshot().seeds == (1,)


def test_persistent_exact_products_survive_large_rational_denominators(tmp_path):
    rule = _contract("tiny", 1)
    controller, ledger = _funded(tmp_path / "tiny.sqlite", rule)
    for seed in range(15):
        _pair(ledger, rule, seed, bet=5e-324)
    restarted = IndependentTrialLedger(controller)
    expected = (1 + Fraction(5e-324))**15
    assert expected > 1 and restarted.process("tiny").value == expected
    assert restarted.independent_product([(str(i), "tiny") for i in range(15)]) == expected
