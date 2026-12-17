"""Phase 0 adversarial contracts. All paths are fixed or enumerated exactly."""

from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import exp, fsum, log, nextafter
from statistics import fmean

import pytest
from scipy.stats import binom

from shared_rule_simopt.audit.archive import mirror_artifact, sha256_inventory
from shared_rule_simopt.contracts.rule_contract import (
    GlobalRuleRegistry,
    RuleLifecycle,
    StructuralRuleContract,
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
    validate_decision_noninferiority,
)
from shared_rule_simopt.discovery.e_process import (
    BoundedBetting,
    ClippingGuard,
    LifetimeAlphaAllocator,
    ProposalTransaction,
    WitnessMixture,
    exposure_gate,
)
from shared_rule_simopt.evidence.trial_ledger import IndependentTrialLedger
from shared_rule_simopt.structural_rules.grammar import (
    G0,
    GuardedRule,
    decision_projection,
    diagnose_patterns,
)
from shared_rule_simopt.theory.certificates import (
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
            ledger.register(key, step, ("value",), ("order",))
            ledger.record(key, "value", loss(u, hidden))
            ledger.release(key)
            observed[u], = ledger.credit(key, "order").values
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


def test_fixture_03_false_parent_does_not_finance_retained_true_child():
    # Parent includes a deterministically positive contrast. The retained
    # contrast is a fair sign, even though this selected path shows all pluses.
    ledger = IndependentTrialLedger()
    levels = LifetimeAlphaAllocator(0.05)
    parent = BoundedBetting(1, levels.allocate("parent"))
    for i in range(6):
        key = str(i)
        parent.plan(1)
        ledger.register(key, i, ("violation", "fair"), ("parent",),
                        simultaneous=("covered_fair",))
        ledger.record(key, "violation", 1)
        ledger.record(key, "fair", 1)
        ledger.release(key)
        parent.update(ledger.credit(key, "parent").values[0])
    assert parent.rejected and parent.value == pytest.approx(64)
    child = BoundedBetting(1, levels.allocate("retained"))
    for receipt in ledger.receipts:
        with pytest.raises(ValueError):
            ledger.credit(receipt.block_id, "retained")
        with pytest.raises(ValueError):
            ledger.simultaneous_evidence(receipt.block_id, "retained")
        assert ledger.simultaneous_evidence(receipt.block_id, "covered_fair") == receipt
        with pytest.raises(ValueError):
            ledger.credit(receipt.block_id, "covered_fair")
    assert child.value == 1 and not child.rejected
    child.plan(0.5)
    ledger.register("fresh", 6, ("fair",), ("retained",))
    ledger.record("fresh", "fair", -1)
    ledger.release("fresh")
    child.update(ledger.credit("fresh", "retained").values[0])
    assert child.value == 0.5 and not child.rejected


def test_fixture_04_shared_block_marginals_and_joint_dependence():
    marginal_factors = []
    for sign in (-1, 1):
        ledger = IndependentTrialLedger()
        tests = ("first", "second")
        processes = [BoundedBetting(1, 0.01) for _ in tests]
        for process, bet in zip(processes, (1, 0.5)):
            process.plan(bet)
        ledger.register("joint", 90, ("A", "B"), tests, trajectories=12, batches=3)
        ledger.record("joint", "B", 0)
        ledger.record("joint", "A", sign)
        receipt = ledger.release("joint")
        assert receipt.joint_dependence and receipt.values == (sign, 0)
        with pytest.raises(FrozenInstanceError):
            receipt.values = (0, sign)
        factors = []
        for test, process in zip(tests, processes):
            a, b = ledger.credit("joint", test).values
            factors.append(("joint", test, process.update(a - b)))
            with pytest.raises(ValueError):
                ledger.credit("joint", test)
        assert (ledger.physical_blocks, ledger.simulated_arms,
                ledger.trajectories, ledger.batches) == (1, 2, 12, 3)
        with pytest.raises(ValueError):
            ledger.independent_product(factors)
        marginal_factors.append(tuple(row[2] for row in factors))
    assert marginal_factors == [(0, 0.5), (2, 1.5)]
    assert tuple(map(fmean, zip(*marginal_factors))) == (1, 1)
    assert fmean(a * b for a, b in marginal_factors) == 1.5


def test_fixture_05_post_reveal_mate_selection_invalidates_credit():
    for late_arm in ("B", "C"):
        ledger = IndependentTrialLedger()
        ledger.register("pair", 8, ("A", "B"), ("selection",))
        ledger.record("pair", "A", -1)
        with pytest.raises(ValueError):
            ledger.release("pair")
        with pytest.raises(ValueError):
            ledger.record("pair", late_arm, 2, selected_after_reveal=True)
        with pytest.raises(ValueError):
            ledger.release("pair")
        with pytest.raises(ValueError):
            ledger.credit("pair", "selection")
        assert ledger.physical_blocks == 1 and not ledger.receipts


def test_fixture_06_expensive_timeout_cannot_disappear_in_completion_order():
    ledger = IndependentTrialLedger()
    costs = {"slow": 100, "fast": 0}
    for i, key in enumerate(costs):
        ledger.register(key, i, ("A", "B"), ("cost",))
        ledger.record(key, "A", 1)
    ledger.record("fast", "B", costs["fast"])
    with pytest.raises(ValueError):
        ledger.release("fast")
    with pytest.raises(ValueError):
        ledger.release("slow", order="completion")
    for key, cost in costs.items():
        if cost > 10:
            ledger.timeout(key, "B")
    assert ledger.timeouts == (("slow", "B"),)
    with pytest.raises(ValueError):
        ledger.record("slow", "B", 0)
    for key in costs:
        with pytest.raises(ValueError):
            ledger.release(key)
        with pytest.raises(ValueError):
            ledger.credit(key, "cost")
    with pytest.raises(ValueError):
        ledger.register("retry", 2, ("A", "B"), ("cost",))
    assert not ledger.receipts
    assert ledger.seed_history == (0, 1)
    assert ledger.physical_blocks == 2 and ledger.trajectories == 4


def test_fixture_07_validate_complete_policy_without_excision():
    law = {"ordinary": 0.75, "counterexample": 0.2, "fallback": 0.05}
    # Differences against the frozen reference on all three original strata.
    policy = {"ordinary": [-1] * 4096, "counterexample": [8] * 4096, "fallback": [0] * 4096}
    design = {j: 4096 for j in law}
    options = dict(bound=8, alpha=0.05, independent=True, registered_counts=design)
    for missing in ("counterexample", "fallback"):
        with pytest.raises(ValueError):
            validate_decision_noninferiority(
                law, {j: v for j, v in policy.items() if j != missing}, **options
            )
    with pytest.raises(ValueError):
        validate_decision_noninferiority(law, policy, **{**options, "independent": False})
    with pytest.raises(ValueError, match="counts"):
        validate_decision_noninferiority(law, {**policy, "counterexample": [8]}, **options)
    actual = validate_decision_noninferiority(law, policy, **options)
    assert actual.mean == pytest.approx(0.85)
    assert actual.lower > 0 and actual.decision == "INFERIOR"
    for n in (0, 1):
        small = {j: data[:n] for j, data in policy.items()}
        tiny_design = {**options, "registered_counts": {j: n for j in law}}
        assert validate_decision_noninferiority(law, small, **tiny_design).decision == "INCONCLUSIVE"
    # A portfolio win can hide protected losses.
    safer = {**policy, "ordinary": [-4] * 4096}
    assert validate_decision_noninferiority(law, safer, **options).decision == "CERTIFIED"
    reviewed = validate_decision_noninferiority(law, safer, protected=("counterexample",), **options)
    assert reviewed.upper < 0 and reviewed.strata["counterexample"][0] > 0
    assert reviewed.decision == "INFERIOR"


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
        assert removed.point_mass == 0.99 and removed.tuple_mass == 1
        assert removed.exposure_mass == 0.1 and removed.missing_protected == {"critical"}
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


def _contract(name, i, tolerance=0.0):
    return StructuralRuleContract(
        contract_id=name, estimand="ordered cost", guard=("A", "B", "C"),
        witness_set=(("A", "B"), ("B", "C")), tolerance=tolerance,
        sampling_law="fresh paired draws", noise_envelope="bounded unit contrast",
        birth_time=i, test_budget=0.05 / (i * (i + 1)), decision_projection="ordered signs",
        influence_scope=("A", "B", "C"), fallback="direct", law_version="v1",
    )


def test_fixture_11_alias_restart_rollback_and_failed_patch(tmp_path):
    path = tmp_path / "lifetime.sqlite"
    limits = dict(alpha_F=0.05, node_cap=5, width_cap=2, dispatch_cap=2,
                  compute_cap=10, residual_cap=4)
    lifetime = LifecycleResourceController(GlobalRuleRegistry(path), **limits)
    parent = _contract("parent", 1)
    with pytest.raises(FrozenInstanceError):
        parent.tolerance = 1
    lifetime.register(parent)
    lifetime.register(_contract("child", 2, 0.1), parent="parent",
                      residual_capacity=4, residual_charge=2)
    lifetime.register(_contract("dependent", 3, 0.2), parent="child")
    lifetime.register(_contract("peer", 4, 0.3))
    with ProposalTransaction(lifetime) as first:
        first.stage("dependent", "dependent structure")
        first.stage("peer", "original")
        first.commit()
    assert lifetime.snapshot().structure["dependent"] == "dependent structure"

    with pytest.raises(RuntimeError, match="validation failed"):
        with ProposalTransaction(lifetime) as failed:
            failed.stage("peer", "invalid replacement")
            lifetime.dispatch("child", 77, 3, 100, "known_schedule")
            lifetime.charge_fallback(1)
            lifetime.reject("parent")
            failed.commit()
            raise RuntimeError("validation failed")
    registry = GlobalRuleRegistry(path)
    restarted = LifecycleResourceController(registry, **limits)
    snapshot = restarted.snapshot()
    assert snapshot == lifetime.snapshot()
    assert snapshot.levels == {c.contract_id: c.test_budget for c in registry.contracts}
    assert fsum(snapshot.levels.values()) == pytest.approx(0.04)
    assert snapshot.seeds == (77,) and snapshot.charge == 6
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
        width_cap=1, dispatch_cap=1, compute_cap=4,
    )
    controller.register(_contract("root", 1))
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
    reuse = SimultaneousConfidenceReuse([(0.9, 1.1), (1.9, 2.1)])
    before = {"keep": (1, 0), "rival": (0, 1)}
    assert reuse.certify("keep", before)
    after = {
        "guarded": ("keep", before),
        "outside": ("keep", {**before, "rival": (0, 0.4)}),
        "new shortlist": ("keep", {**before, "new": (0, 0)}),
        "lost feasibility": ("keep", {"rival": (0, 1)}),
    }
    guard = {"guarded"}
    assert reuse.recheck(after, guard) == {"guarded": True}
    assert reuse.recheck(after, guard, global_refit=True) == {
        "guarded": True, "outside": False, "new shortlist": False, "lost feasibility": False,
    }
    with pytest.raises(ValueError):
        SimultaneousConfidenceReuse([(0.9, 1.1)], assumption_independent=False)


def test_fixture_15_signed_gap_reuse_and_exact_zero_abstention():
    intervals = [(2.9, 3.1), (-4, -2)]
    reuse = SimultaneousConfidenceReuse(intervals)
    flat = FlatSignedExactRecomputer(intervals)
    for w, lower, upper, expected in (
        (0.2, 1.52, 2.08, "RETAIN"),
        (0.5, -0.55, 0.55, "UNRESOLVED"),
        (0.8, -2.62, -0.98, "SWITCH"),
    ):
        result = reuse.weight_shift(w)
        assert result == flat.weight_shift(w)
        assert (result.lower, result.upper, result.decision) == (lower, upper, expected)
        if expected != "UNRESOLVED":
            assert result.new_blocks == 0
    for w in (Fraction(29, 69), Fraction(31, 51)):
        tie = reuse.weight_shift(w)
        assert tie == flat.weight_shift(w)
        assert 0 in (tie.lower, tie.upper) and tie.decision == "UNRESOLVED"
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
    traces = {"F00": ("A", "B"), "H10": ("B", "A"), "F01": ("A",), "G11": ("B",)}
    active = {"F00": 0, "H10": 1, "F01": 1, "G11": 1}
    losses = {"F00": 10, "H10": 8, "F01": 7, "G11": 4}
    audit = FactorialAttributionAuditor.audit
    complete = audit(traces, active, losses)
    assert complete.attributable
    assert complete.effects == {"H_at_V0": -2, "V_at_H0": -3, "interaction": -1}
    for outcome in (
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
    config = dict(alpha_F=0.05, node_cap=4, width_cap=4, dispatch_cap=1, compute_cap=1,
                  method="prefix_code")
    path = tmp_path / "prefix.sqlite"
    lifetime = LifecycleResourceController(GlobalRuleRegistry(path), **config)
    lifetime.register(_contract("first", 1), code="0")
    lifetime.reject("first")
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
    guard = BudgetedNegativeTransferGuard(tau=5, gamma=4, beta=0.05, B=2, H=20, B0=100, b=20)

    def direct_loss(budget):
        return 800 / budget

    result = guard.evaluate(5, [(10, -0.5), (10, 0.4)], direct_loss)
    assert result.allowed and result.exposure_charge == 4
    assert result.direct_budget == 80 and result.displacement == 2
    assert result.bound == 5 + 4 + 0.05 * 2 * 20
    assert result.total_bound == 13
    for spend, switches in ((1, [(20, 2)]), (6, []), (1, [(21, 0)])):
        refused = guard.evaluate(spend, switches, direct_loss)
        assert not refused.allowed and refused.bound is refused.total_bound is None


def test_registration_order_fresh_streams_and_credit_once():
    ledger = IndependentTrialLedger()
    for i in (1, 2):
        ledger.register(str(i), i, ("arm",), ("test",))
    with pytest.raises(ValueError):
        ledger.register("replay", 1, ("arm",), ("test",))
    for i in (2, 1):
        ledger.record(str(i), "arm", i)
    with pytest.raises(ValueError):
        ledger.release("2")
    ledger.release("1")
    ledger.release("2")
    with pytest.raises(ValueError):
        ledger.credit("2", "test")
    assert ledger.credit("1", "test").values == (1,)
    assert ledger.credit("2", "test").values == (2,)
    assert ledger.independent_product([("1", "test", 1.5), ("2", "test", 0.5)]) == 0.75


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
