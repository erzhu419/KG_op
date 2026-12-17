"""Deterministic Study 1 contracts, finite enumerations and dry-run replay."""

from collections import Counter
from dataclasses import replace
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, product
import json
from math import ceil, comb, inf, isfinite, log, nextafter, prod
from random import Random
from time import perf_counter

import numpy as np
import pytest

from shared_rule_simopt.baselines import study1_baselines as baselines
from shared_rule_simopt.discovery._bounds import log_interval
from shared_rule_simopt.discovery.two_stage_solver import (
    CovariateGuardLocalizer, TwoStageExceptionSolver,
)
from shared_rule_simopt.evidence.trial_ledger import IndependentTrialLedger
from shared_rule_simopt.experiments import study1_analysis as analysis
from shared_rule_simopt.experiments import study1_prereg as prereg
from shared_rule_simopt.experiments import study1_runner as runner
from shared_rule_simopt.theory.certificates import linear_bet_drift_enclosure


CELLS = prereg.generate_study1_cells()


def _cell(panel, **fields):
    return next(row for row in CELLS if row["panel"] == panel
                and all(row[k] == v for k, v in fields.items()))


def _world(cell, root=0, namespace=prereg.DRY_NAMESPACE):
    seed = prereg.SeedChannel(namespace, cell["id"], root)
    return prereg.generate_world(cell, seed)


def _solver(public):
    return TwoStageExceptionSolver(public.prototypes, Q(1, 5), public.r, public.x, Q(1, 20))


def test_locked_matrix():
    assert len(CELLS) == len({frozenset((k, v) for k, v in c.items() if k != "id")
                              for c in CELLS}) == 150
    assert Counter(c["panel"] for c in CELLS) == dict(A=48, B=36, C=20, D=12, E=12, F=18, G=4)
    assert sum(c["roots"] for c in CELLS) == 125_952
    blob = json.dumps(CELLS, sort_keys=True, separators=(",", ":")).encode()
    assert sha256(blob).hexdigest() == "911ad42d0a54f2649f8c5cc9e8e5ce35866704e505f09069a1e52e29cfc8fc98"
    assert (prereg.DELTA, prereg.ALPHA_F) == (Q(1, 5), Q(1, 20))


def test_linear_bet_drift_enclosure():
    d = Q(1, 5)
    weak = linear_bet_drift_enclosure(d, Q(1, 20))
    assert weak["both_barriers_negative_drift"] is True
    lo, hi = weak["delta_crit"]
    assert Q("0.10067") < lo <= hi < Q("0.10069")
    reverse = linear_bet_drift_enclosure(d, -Q(1, 20))
    for side, other in (("log_drift_plus", "log_drift_minus"), ("log_drift_minus", "log_drift_plus")):
        lo, hi = weak[side]
        assert isinstance(lo, Q) and isinstance(hi, Q) and lo <= hi < 0
        assert weak[side] == reverse[other]
    for gap in (d, Q(7, 20)):
        strong = linear_bet_drift_enclosure(d, gap)
        assert strong["both_barriers_negative_drift"] is False
        assert strong["log_drift_plus"][0] > 0
    # A lower bound below zero alone cannot certify negative drift.
    uncertain = linear_bet_drift_enclosure(d, Q("0.100679"), precision=4)
    lo, hi = uncertain["log_drift_plus"]
    assert lo < 0 < hi and uncertain["both_barriers_negative_drift"] is False
    touching = linear_bet_drift_enclosure(Q(1, 1000), 0, precision=4)
    assert touching["log_drift_plus"][1] == touching["log_drift_minus"][1] == 0
    assert touching["both_barriers_negative_drift"] is False


def test_unequal_frozen_barriers_and_exit_probability_bounds():
    cells = [c for c in CELLS if c["panel"] == "D" and c.get("noise") == "unequal"]
    assert [c["id"] for c in cells] == ["P5-113", "P5-115"]
    for cell in cells:
        plan = runner._v1(cell).plan
        assert plan.sample and plan.fit_blocks == 665
        assert (plan.sweep.a0, plan.sweep.b0) == (Q(1, 8192), Q(1, 128))
    # Square-root wealth gives an exit bound of 9/sqrt(8192) per weak site.
    assert 798**2 * 24 < (8000 - 4090)**2 and 9**2 * 100 < 8192
    # This binomial event forces an exit even for the higher barrier.
    assert Q(6, 5)**234 * Q(4, 5)**150 > 8192
    assert 10_000 * comb(384, 234) * 21**234 * 19**150 > 40**384


def test_analytical_v1_requires_certified_negative_drifts(monkeypatch):
    monkeypatch.setattr(runner, "linear_bet_drift_enclosure",
                        lambda d, mu: {"both_barriers_negative_drift": False})
    with pytest.raises(ArithmeticError, match="negative drift"):
        runner._analytical_v1("fixture")


def test_walsh_skeletons_and_inverse_relabeling():
    rows = [c for c in CELLS if c["panel"] == "B" and c["y"] == "1" and c["flips"]]
    assert len(rows) == 6
    for c in rows:
        length = int(c["geometry"].removeprefix("walsh"))
        library = prereg.make_library(c)
        assert library == tuple(
            tuple((-1)**(i & j).bit_count() if j < length else 1 for j in range(c["M"]))
            for i in range(c["K"])
        )
        distance = min(sum(a != b for a, b in zip(s, t)) for s, t in combinations(library, 2))
        assert distance == length // 2 > 4 * c["r"]
        w = _world(c)
        assert tuple(tuple(row[j] for j in w.inverse) for row in w.public.prototypes) == library
        truth = w.public.prototypes[w.prototype_index]
        assert len(w.mask) == c["r"]
        assert {j for j, s in enumerate(truth) if w.theta[j] != s} == set(w.mask)
        for private in ("theta", "mask", "flips", "prototype_index", "seed", "noise", "inverse"):
            assert not hasattr(w.public, private)


def test_seed_sealing_tuple_boundaries_pairing_and_stage_isolation():
    with pytest.raises(ValueError):
        prereg.SeedChannel("P5-S1-eval-2c127815-v1", "P5-001", 0)
    cell = _cell("A", M=16, x="1", flips=0)
    w = _world(cell)
    seed = w.seed
    assert seed.rng("a", "bc").bytes(32) != seed.rng("ab", "c").bytes(32)
    assert seed.private("first").getstate() != seed.private("second").getstate()
    assert seed.private("first").getstate() == seed.private("first").getstate()
    assert seed.rng("world").bytes(32) != _world(cell, 1).seed.rng("world").bytes(32)
    dev = _world(cell, namespace="P5-S1-dev-v1")
    assert dev.seed.rng("world").bytes(32) != seed.rng("world").bytes(32)
    a, b = w.tape(), w.tape()
    b.batch(2, 13)
    initial = a.batch(0, 64)
    np.testing.assert_array_equal(initial, [b.scalar(0) for _ in range(64)])
    post = a.batch(0, 64, "post_fit")
    fallback = a.batch(0, 64, "fallback")
    np.testing.assert_array_equal(fallback, b.batch(0, 64, "fallback"))
    np.testing.assert_array_equal(post, b.batch(0, 64, "post_fit"))
    assert len({tuple(x) for x in (initial, post, fallback)}) == 3
    assert a.blocks == 192 and b.blocks == 205
    # Splitting a large batch across two calls must replay exactly.
    batch = a.batch(3, 4100)
    np.testing.assert_array_equal(batch, np.r_[b.batch(3, 4095), b.batch(3, 5)])
    original = batch[0]
    batch[0] = 0
    assert w.tape().scalar(3) == original
    with pytest.raises(ValueError):
        a.joint()
    with pytest.raises(ValueError):
        a.group_probe((0,), w.public.prototypes[0])


def test_individual_scalar_and_presence_addresses_match_length_delimited_hashes():
    w = _world(_cell("F", cover="partial", gamma="1/2", placement="outside"))
    tape = w.tape()

    def ticket(*keys):
        digest = sha256()
        for key in (w.seed.namespace, w.seed.cell_id, w.seed.root_id, *keys):
            field = json.dumps(key, separators=(",", ":")).encode()
            digest.update(len(field).to_bytes(8, "big") + field)
        return next(b for b in digest.digest() if b < 200)

    j, = w.mask
    draws = tape.batch(j, 4100)
    for t in (0, 1, 10, 99, 4095, 4096, 4099):
        raw = ticket("scalar", "scalar", j, t)
        assert draws[t] == (1 if raw < 100 + 20 * w.theta[j] else -1)
    fitted = w.public.prototypes[w.prototype_index]
    pattern = sha256(bytes(s == 1 for s in fitted)).hexdigest()
    for t in range(12):
        raw = ticket("group_probe", pattern, [j], t)
        assert tape.group_probe((j,), fitted) == (1 if raw < 150 else -1)
    assert tape.blocks == 4112


@pytest.mark.parametrize("law,rho", [("pair28", Q(1, 2)), ("pair52", 0), ("pair76", Q(-1, 2))])
@pytest.mark.parametrize("theta", (-1, 1))
def test_paired_binary_exact_marginals_and_correlation(law, rho, theta):
    p = prereg.paired_probabilities(law, theta)
    assert sum(p.values()) == 1 and min(p.values()) > 0
    a, b = p[1, 0] + p[1, 1], p[0, 1] + p[1, 1]
    assert (a, b) == (Q(5 + theta, 10), Q(5 - theta, 10))
    assert p[1, 0] + p[0, 1] == Q(int(law[-2:]), 100)
    assert (p[1, 1] - a * b) / (a * b) == rho  # a+b=1 gives identical variances


def test_original_coordinate_laws_and_unequal_terminal_loss():
    for law in ("ampHalf", "hetero"):
        w = _world(_cell("C", noise=law))
        tape = w.tape()
        for original, j in enumerate(w.inverse):
            assert abs(tape.scalar(j)) == (1 if law == "hetero" and original % 2 else Q(1, 2))
    w = _world(_cell("D", noise="unequal"))
    assert w.terminal_loss(w.theta) == 0
    for original, gap in enumerate((Q(1, 20), Q(7, 20))):
        actions = list(w.theta)
        j = w.inverse[original]
        actions[j] *= -1
        assert w.terminal_loss(actions) == w.public.x / w.public.M * gap / Q(1, 5)


def test_near_forbids_positive_radius_and_excludes_disagreement_from_mask():
    w = _world(_cell("D", noise="near", flips=1))
    a, b = w.public.prototypes
    assert sum(x != y for x, y in zip(a, b)) == 1
    assert len(w.mask) == 1 and a[w.mask[0]] == b[w.mask[0]]
    assert w.public.r == 0 and _solver(w.public).eta == Q(1, 64)
    with pytest.raises(ValueError, match="eta"):
        _solver(replace(w.public, r=1))
    for k in (8, 32):
        w = _world(_cell("D", flips=k))
        assert len(w.mask) == k and w.public.r == 1


def test_v1_branch_counts_partial_cover_and_group_pairing():
    assert runner.verify_branch_counts() == {"A": (8, 24, 16), "B": (2, 22, 12), "F": (11, 7)}
    p = _world(_cell("F", M=128, gamma="1/5", placement="inside")).public
    assert CovariateGuardLocalizer(p.cells, p.gamma).plan(_solver(p)).admissible
    for gamma, blocks, admit in (("1/2", 121, True), ("1/5", 753, False)):
        w = _world(_cell("F", cover="partial", gamma=gamma, placement="outside"))
        p = w.public
        localizer = CovariateGuardLocalizer(p.cells, p.gamma)
        solver = _solver(p)
        plan = localizer.plan(solver)
        assert (plan.max_tests, plan.blocks_per_test, plan.admissible) == (13, blocks, admit)
        assert len(localizer.covered) == 48 and localizer.covered.isdisjoint(w.mask)
        randomized = baselines.RandomPartitionLocalizer(p.cells, p.gamma, Random(1))
        assert randomized.covered == localizer.covered and randomized.cells != p.cells
        assert tuple(map(len, randomized.cells)) == (3,) * 16
        assert randomized.plan(solver) == plan
        sweep = baselines.SingletonPresenceSweep(p.cells, p.gamma).plan(solver)
        assert sweep.max_tests == 49 and sweep.rho == plan.rho
        assert sweep.blocks_per_test == ceil(2 * log(49 / sweep.rho) / Q(gamma)**2)
        assert sweep.admissible == admit
        forced = baselines.SingletonPresenceSweep(p.cells, p.gamma, always_attempt=True)
        assert forced.plan(solver) == replace(sweep, admissible=True)
        outside = set(range(p.M)) - localizer.covered
        report = forced.search(solver, p.prototypes[0], lambda js, _: 1 if set(js) == outside else -1)
        assert report.status == "OUTSIDE" and report.blocks == sweep.blocks_per_test
        a, b = w.tape(), w.tape()
        for _ in range(10):
            assert a.group_probe(p.cells[0], p.prototypes[0]) == b.group_probe(
                p.cells[0][::-1], p.prototypes[0])
        assert a.blocks == b.blocks == 10


def test_off_grid_fixtures():
    fixtures = baselines.run_static_fixtures()
    assert fixtures["ScopeVeto-Only"] == ("DECLINE_BEFORE_DISPATCH", "ADMIT")
    assert fixtures["Flat-Signed-Exact"] == (
        "RETAIN", "UNRESOLVED", "SWITCH", "UNRESOLVED", "UNRESOLVED",
    )
    assert fixtures["Flat-FIFO-Margin"] == ("RETAIN",) + ("UNRESOLVED",) * 4
    assert fixtures["global_refit"] == {
        "SimultaneousConfidenceReuse": {"inside": True, "outside": False},
        "Flat-FIFO-Margin": {"inside": "RETAIN", "outside": "UNRESOLVED"},
        "Flat-Signed-Exact": {"inside": "RETAIN", "outside": "SWITCH"},
    }
    assert fixtures["factual_zero_row"] is True


def test_off_grid_hidden_vertex_ceiling_with_repeated_queries():
    # Under the null a targeted policy visits vertex one twice. Both calls cost
    # a block, while its average power ceiling counts that vertex only once.
    vertices, queries = range(1, 2**4), (1, 1, 3, 7)

    def reject(hidden):
        ledger = IndependentTrialLedger()
        observations = []
        for step, j in enumerate(queries):
            key = str(step)
            ledger.register(key, step, ("value",))
            ledger.record(key, "value", Q(1, 2) + (-1 if j == hidden else 1) * Q(1, 5))
            observations.extend(ledger.release(key).values)
        assert ledger.physical_blocks == len(queries)
        return min(observations) < Q(1, 2)

    assert not reject(None)
    powers = [reject(v) for v in vertices]
    assert max(powers) == 1
    assert Q(sum(powers), len(vertices)) == Q(len(set(queries)), 15) < Q(len(queries), 15)


def test_off_grid_two_flips_in_one_cell():
    p = _world(_cell("F", M=64, gamma="1/2", cover="full")).public
    pair = p.cells[0][:2]
    guard = CovariateGuardLocalizer(p.cells, p.gamma)
    report = guard.search(_solver(replace(p, r=2)), p.prototypes[0],
                          lambda indices, _: 1 if set(pair).intersection(indices) else -1)
    assert report.status == "LOCALIZED" and set(report.flips) == set(pair)


def test_contextual_posterior_and_portfolio_evsi_against_full_cube():
    # Sum over the latent sign vectors directly, including the impact of a
    # purchase on the *other* coordinates. Integer masses omit common factors.
    patterns = ((1, 1, 1), (-1, 1, -1), (1, -1, -1))
    p = prereg.PublicDesign(M=3, prototypes=patterns, x=Q(99), r=0)
    signs = tuple(product((-1, 1), repeat=p.M))
    # The transcript is (+), (-,-), (). Epsilon=1/5 and Delta=1/5.
    def mass(row, s):
        prior = prod(4 if a == b else 1 for a, b in zip(row, s))
        return prior * (3 if s[0] > 0 else 2) * (3 if s[1] < 0 else 2)**2

    model = baselines.ContextualRS(eps=Q(1, 5))
    weights, means, moments = model.posterior(p, np.array((1, -2, 0)))
    masses = {s: sum(mass(row, s) for row in patterns) for s in signs}
    total = sum(masses.values())
    assert weights == pytest.approx([sum(mass(row, s) for s in signs) / total for row in patterns])
    mean = [sum(n * s[i] for s, n in masses.items()) for i in range(p.M)]
    np.testing.assert_allclose(means, np.array(mean) / total, atol=1e-14)
    for i, j in product(range(p.M), repeat=2):
        assert moments[i, j] == pytest.approx(sum(n * s[i] * s[j] for s, n in masses.items()) / total)
    evsi = model.evsi(means, moments)
    exact = baselines._ExactPosterior(p, 0.2, (1, -2, 0))
    for index, size in enumerate((1, 8, 32, 128)):
        for j in range(p.M):
            future = 0
            for k in range(size + 1):
                updated = {}
                for s, n in masses.items():
                    plus = 3 if s[j] > 0 else 2
                    updated[s] = n * comb(size, k) * plus**k * (5 - plus)**(size - k)
                future += sum(abs(sum(n * s[i] for s, n in updated.items())) for i in range(p.M))
            gain = Q(future - sum(map(abs, mean)) * 5**size, 2 * total * 5**size)
            assert evsi[index, j] == pytest.approx(float(gain), abs=1e-12)
            assert exact.net(size, j) == p.x / p.M * gain / size - Q(1, 25)


def test_contextual_gain_zero_and_sub_float_positive_preference():
    design = prereg.PublicDesign(M=4, prototypes=tuple(product((-1, 1), repeat=4)), x=Q(8, 5))
    sums = np.zeros(4, dtype=int)
    model = baselines.ContextualRS(eps=0.25)
    _, means, moments = model.posterior(design, sums)
    # The fair independent prior gives a one-draw gain of exactly 1/10.
    gains = 0.4 * model.evsi(means, moments) / np.array((1, 8, 32, 128))[:, None] - 1 / 25
    positive = replace(design, x=design.x + Q(1, 10**18))
    assert float(positive.x) == float(design.x)
    assert baselines._purchase(design, 0.25, sums, gains) is None
    assert baselines._purchase(positive, 0.25, sums, gains) == (0, 0)


def test_contextual_evsi_at_unit_margin_and_extreme_transcripts():
    model = baselines.ContextualRS(eps=0.25)
    cutoffs, tails = baselines._binomial_tails()
    assert np.all(np.diff(cutoffs) < 0) and cutoffs[-1] > 0
    assert len(tails) == 129 and not tails[-1].any()

    # Construct the posterior directly to probe the last representable
    # margin below one. Its 128-block gain is lost if rounded after costs.
    single = prereg.PublicDesign(M=1, prototypes=((1,),), x=Q(1))
    for margin in (1 - 1e-16, 1.0):
        exact = baselines._ExactPosterior(single, (1 - Q(margin)) / 2, (0,))
        evsi = model.evsi(np.array([margin]), np.ones((1, 1)))
        for index, size in enumerate((1, 8, 32, 128)):
            gain = (exact.net(size, 0) + Q(1, 25)) * size
            assert evsi[index, 0] == pytest.approx(float(gain), rel=1e-13, abs=0)
        assert (evsi[-1, 0] > 0) == (margin < 1)

    design = prereg.PublicDesign(M=4, prototypes=tuple(product((-1, 1), repeat=4)), x=Q(40))
    sums = np.array([200, 0, 0, 0])
    _, means, moments = model.posterior(design, sums)
    evsi = model.evsi(means, moments)
    exact = baselines._ExactPosterior(design, 0.25, sums)
    for index, size in enumerate((1, 8, 32, 128)):
        for j in range(design.M):
            net = float(exact.scale) * evsi[index, j] / size - 1 / 25
            assert net == pytest.approx(float(exact.net(size, j)), abs=1e-14)


def test_contextual_purchases_by_gain_per_block():
    design = prereg.PublicDesign(M=4, prototypes=tuple(product((-1, 1), repeat=4)), x=Q(40))
    exact = baselines._ExactPosterior(design, 0.25, (0,) * design.M)
    scores = {size: exact.net(size, 0) for size in (1, 8, 32, 128)}
    assert max(scores, key=lambda size: size * scores[size]) == 32
    assert scores[1] > max(scores[8], scores[32], scores[128]) > 0

    purchases = []

    class PositiveTape:
        def batch(self, j, size):
            purchases.append((j, size))
            return (1,) * size

    baselines.ContextualRS(eps=0.25).solve(design, PositiveTape(), Random(0))
    assert purchases[0] == (0, 1)


def test_dev_grids_and_shared_prefixes_match_individually_charged_policies():
    # Unequal stratum sizes make weighting by root, instead of by stratum, detectable.
    worlds = [[_world(_cell("A", M=16, y="4", flips=k), i, prereg.DEV_NAMESPACE)
               for i in range(k + 1)] for k in (0, 1)]
    strata = [[(w, w.seed) for w in group] for group in worlds]
    p = worlds[0][0].public
    dry = _world(_cell("A"))
    with pytest.raises(ValueError, match="development"):
        baselines.BestDevFixed.tune_on_dev([[(dry, dry.seed)]])
    assert len(set(baselines.ContextualRS.grid(p))) == 8
    for cls, size, key in (
        (baselines.BestDevFixed, 2, "BestDevFixed"),
        (baselines.PooledPlusLocalOverride, 40, "PooledPlusLocalOverride"),
        (baselines.TunedCUSUM, 13, "TwoStageExceptionSolver-v1"),
    ):
        report = {}
        selected = cls.tune_on_dev(strata, report=report)
        assert len(report["candidates"]) == size
        expected, paid = {}, 0
        for candidate in cls.grid(p):
            risk, blocks = Q(), Q()
            for group in worlds:
                for w in group:
                    tape = w.tape()
                    result = candidate.solve(w.public, tape, w.seed.private(key))
                    paid += tape.blocks
                    blocks += Q(tape.blocks, len(group))
                    loss = w.terminal_loss(result["actions"]) + Q(tape.blocks, 25)
                    risk += loss / len(group)
            expected[candidate] = risk, blocks, repr(candidate)
            row = report["candidates"][repr(candidate)]
            assert Q(row["mean_risk"]) == risk / 2 and Q(row["mean_blocks"]) == blocks / 2
        assert selected == min(expected, key=expected.get)
        assert report["offline_blocks"] == paid


def test_tuning_transfer_matches_pairs_and_excludes_out_of_class_data():
    a = _cell("A", M=64, x=str(64**3))
    anchor = runner.tuning_cells(a)
    assert [row["flips"] for row in anchor] == [0, 1]
    for cell in (_cell("C", x=a["x"], noise="hetero"),
                 _cell("D", x=a["x"], flips=32), _cell("D", noise="unequal"),
                 _cell("F", placement="outside")):
        assert runner.tuning_cells(cell) == anchor
    for y in ("63/64", "65/64"):
        assert runner.tuning_cells(_cell("D", y=y)) == runner.tuning_cells(_cell("A", M=64, y="1"))
    assert runner.tuning_cells(_cell("D", noise="near", flips=1)) == (
        _cell("D", noise="near", flips=0),)
    b = _cell("B", M=128, flips=6)
    assert [row["flips"] for row in runner.tuning_cells(b)] == [0, 6]
    assert not runner.tuning_cells(_cell("G"))


def test_pooled_fit_exits_before_new_draws_and_race_checks_economics():
    class ConstantTape:
        def batch(self, j, n, stage="scalar"):
            assert stage == "scalar"
            return np.full(n, 1 if j else -1)

        def scalar(self, j, stage="scalar"):
            pytest.fail("Every coordinate already crossed a boundary at the fit")

    p = _world(_cell("A", M=16, y="4")).public
    result = baselines.PooledPlusLocalOverride(1, 0.5, 0.5).solve(p, ConstantTape(), Random(6))
    assert sum(result["fit_visits"]) == _solver(p).plan.fit_blocks
    assert result["fitted"] == (1,) * 16
    assert result["actions"] == (-1,) + (1,) * 15
    # At x=32 and M=16, b is positive but its bound still exceeds x/2.
    p = replace(p, x=Q(32))
    expected = baselines.ZeroSampleFair().solve(p, None, Random(2))
    actual = baselines.DirectAdaptiveRaceCRN().solve(p, ConstantTape(), Random(2))
    assert actual["levels"]["b"] > 0 and actual["actions"] == expected["actions"]


def test_race_uses_raw_heterogeneous_contrasts_until_first_exit():
    w = _world(_cell("C", noise="hetero", flips=1))
    tape, replay = w.tape(), w.tape()
    result = baselines.DirectAdaptiveRaceCRN().solve(w.public, tape, Random(1))
    ell = log(1.5)
    boundary = log(5 * ell * w.public.x / w.public.M)
    for j, count in enumerate(tape.visits["scalar"]):
        likelihoods = ell * np.cumsum(replay.batch(j, count))
        assert np.all(np.abs(likelihoods[:-1]) < boundary)
        assert result["actions"][j] * likelihoods[-1] >= boundary


@pytest.mark.parametrize("price", ("3/2", "32", "48"))
def test_panel_e_menu_prices_and_stopping(price):
    w = _world(_cell("E", price=price, error="1/20"))
    p = w.public
    tape = w.tape()
    result = baselines.panel_e_menu_choice(p, tape, Random(0))
    joint = p.price < p.M
    assert result["acquisition"] == ("joint_freeze" if joint else "singles")
    assert result["blocks"] == tape.blocks
    assert result["cost"] == (p.price if joint else 1) * tape.blocks
    assert result["levels"]["abs_sum"] == ceil(log(640) / log(1.5))
    assert (max if joint else sum)(result["first_crossing"]) == tape.blocks
    expected = min(p.price, p.M) * 0.9 * log(19) / (0.2 * log(1.5))
    assert result["feasible"] and result["lower_bound"] == pytest.approx(expected)
    assert result["ratio"] == pytest.approx(result["cost"] / expected)
    if joint:
        fixed = baselines.panel_e_joint_hoeffding(p, w.tape(), Random(0))
        assert fixed["blocks"] == 324 and fixed["cost"] == 486


@pytest.mark.parametrize("price", ("3/2", "32", "48"))
def test_panel_e_serialized_duals_satisfy_both_constraints_exactly(price):
    cell = _cell("E", price=price, error="1/20")
    world = _world(cell)
    p = world.public
    root = baselines.panel_e_menu_choice(p, world.tape(), Random(0))
    methods = {fn.__name__: dict(means={"cost": 1}, totals={"family_error": 0})
               for fn in runner.VECTOR}
    report = analysis._vector(dict(cell=cell, roots=1, methods=methods))
    information = prereg.DELTA * log_interval(Q(3, 2))[1]
    for record in json.loads(runner._encode([root, report])):
        assert isinstance(record["dual_exact"], str)
        assert isinstance(record["dual_weight"], float)
        exact, rounded = Q(record["dual_exact"]), Q(record["dual_weight"])
        assert information * exact == min(1, p.price / p.M)
        assert rounded <= exact < Q(nextafter(record["dual_weight"], inf))
        assert information * rounded <= 1
        assert p.M * information * rounded <= p.price


def test_panel_g_exact_crossings_and_excluded_invalid_arm(monkeypatch):
    assert baselines.enumerate_fair() == Q(3, 128)
    # These fixed histories hit the first possible true-claim crossing. They
    # exercise post-selection indexing and the child's fresh wealth directly.
    paths = {"fair": (1,) * 6 + (-1,), "child": (1,) * 128,
             "select": (-1,) * 3 + (1,) * 517, "clip": (1,) * 256}
    monkeypatch.setattr(baselines, "panel_g_data", lambda test, rng: paths[test])
    for name, claim, t, blocks in (("fair", "positive", 6, 7), ("child", "child", 10, 134),
                                   ("select", 3, 13, 520)):
        record = baselines.run_panel_g(name, Random(0))
        assert record["denominator"] == 1 and record["primary_fwer"]
        assert record["blocks"] == blocks
        assert record["first_crossing"] == dict(claim=claim, round=t)
    paths["child"] = (-1,) * 128
    child = baselines.run_panel_g("child", Random(0))
    assert child["diagnostics"]["false_parent_crossing"] == 6
    assert not child["primary_fwer"] and child["first_crossing"] is None
    clip = baselines.run_panel_g("clip", Random(0))
    assert clip["denominator"] == 1 and clip["first_crossing"] is None
    d = clip["diagnostics"]
    assert Q(d["exact_bias"]) == Q(97, 100)
    assert d["invalid_uncorrected"] and not d["moment_corrected"] and not clip["primary_fwer"]


def test_unequal_dry_roots_record_analytical_v1_and_run_all_controls(tmp_path, monkeypatch):
    solve = TwoStageExceptionSolver.solve

    def check_sweep(solver, *args, **kwargs):
        if type(solver) is TwoStageExceptionSolver and solver.plan.sweep is not None:
            pytest.fail("The frozen linear sweep must never start on unequal gaps")
        return solve(solver, *args, **kwargs)

    monkeypatch.setattr(TwoStageExceptionSolver, "solve", check_sweep)
    controls = {"ZeroSampleFirst", "ZeroSampleFair", "BestDevFixed", "FitOnly", "CleanOnly",
                "DirectAdaptiveRaceCRN", "DirectAdaptiveRaceCRN-unrounded", "DirectBinaryMinimax",
                "TwoStageGapTilt", "PooledPlusLocalOverride", "ContextualRS"}
    bounds = linear_bet_drift_enclosure(Q(1, 5), Q(1, 20))
    keys = ("P5-113", "P5-115")
    args = ["--mode", "dry", "--cell-ids", ",".join(keys), "--roots-override", "1",
            "--output-dir", str(tmp_path)]
    start = perf_counter()
    assert runner.main(args) == 0
    elapsed = perf_counter() - start
    rows = []
    for key in keys:
        row = json.loads((tmp_path / f"{key}.json").read_bytes())
        rows.append(row)
        root = json.loads((tmp_path / f"{key}.jsonl").read_bytes())
        assert root.pop("checksum") == runner._digest(root)
        assert root["replay"] == [prereg.DRY_NAMESPACE, key, 0]
        assert Counter(root["sealed"]["gaps"]) == {"1/20": 32, "7/20": 32}
        assert row["status"] == root["status"] == "complete"
        assert row["failures"] == 0 and row["roots"] == 1
        assert "certificates.py" in row["hashes"]
        assert set(row["methods"]) == set(root["methods"]) == controls | {runner.V1}
        v1 = root["methods"][runner.V1]
        summary = row["methods"][runner.V1]
        assert v1["policy"] == runner.V1 and v1["tuning_id"] == root["tuning_id"]
        assert v1["auxiliary"] is False and v1["cpu_seconds"] == v1["wall_seconds"] == 0.0
        assert v1["reason"] == "fixed_linear_bet_negative_drift_both_barriers"
        assert v1["status"] == summary["status"] == "analytically_nonterminating"
        assert v1["analytical_expected_risk"] == summary["analytical_expected_risk"] == "inf"
        assert summary["nonterminating_roots"] == 1
        assert v1["delta_nominal"] == "1/5" and v1["delta_true_min"] == "1/20"
        assert summary["drift_certificate"] == v1["drift_certificate"]
        for field in ("delta_crit", "log_drift_plus", "log_drift_minus"):
            lo, hi = map(Q, v1["drift_certificate"][field])
            assert lo <= bounds[field][0] <= bounds[field][1] <= hi
        for field in ("risk", "blocks", "sampling_cost", "terminal_loss"):
            assert v1[field] is None and field not in summary["means"]
        for name in controls:
            arm = root["methods"][name]
            assert arm["status"] == "complete" and isfinite(arm["risk"])
            assert row["methods"][name]["means"]["risk"] == arm["risk"]
        risks = [root["methods"][name]["risk"] for name in controls]
        assert row["minimum_ties"] == int(risks.count(min(risks)) > 1)
        print(f"{key} one dry root took {analysis._timing(row, 'wall_seconds'):.6f} s in methods")
    assert elapsed < 2, f"Both unequal dry roots took {elapsed:.3f}s"
    results = analysis._analytical_arms(rows)
    assert [(a["cell_id"], a["method"]) for a in results] == [
        ("P5-113", runner.V1), ("P5-115", runner.V1)]


def test_two_dry_roots_per_panel_timing_accounting_and_resume(tmp_path):
    cases = (
        _cell("A", M=64, x=str(64**3), flips=1),
        _cell("B", M=32, y="1/4"),
        _cell("C", noise="pair52", x=str(4 * 64**2), flips=1),
        _cell("D", y="63/64"),
        _cell("E", price="3/2", error="1/20"),
        _cell("F", cover="partial", gamma="1/2", placement="outside"),
        _cell("G", test="clip"),
    )
    args = ["--mode", "dry", "--namespace", "P5-S1-dry-v1",
            "--cell-ids", ",".join(c["id"] for c in cases), "--roots-override", "2",
            "--output-dir", str(tmp_path)]
    start = perf_counter()
    assert runner.main(args) == 0
    elapsed = perf_counter() - start
    before = {}
    for c in cases:
        key, panel = c["id"], c["panel"]
        ledger = tmp_path / f"{key}.jsonl"
        before[ledger] = ledger.read_bytes()
        assert json.loads((tmp_path / f"{key}.json").read_text())
        roots = [json.loads(line) for line in before[ledger].splitlines()]
        assert [r["root_id"] for r in roots] == [0, 1]
        for root in roots:
            assert root["status"] == "complete"
            m = root["methods"]
            if panel in "ABCDF":
                assert {"ZeroSampleFirst", "ZeroSampleFair", "BestDevFixed",
                        "DirectAdaptiveRaceCRN", "PooledPlusLocalOverride", "ContextualRS",
                        "TwoStageExceptionSolver-v1", "FitOnly"} <= set(m)
                assert ("TunedCUSUM" in m) == (panel in "AC")
                assert m["ContextualRS"]["blocks"] <= ceil(Q(c["x"]) * 25)
                v1 = m["TwoStageExceptionSolver-v1"]
                assert m["FitOnly"]["blocks"] == sum(v1["fit_visits"])
                assert m["FitOnly"]["fitted"] == v1["fitted"]
                if "TunedCUSUM" in m:
                    assert m["TunedCUSUM"]["fit_visits"] == v1["fit_visits"]
                    assert m["TunedCUSUM"]["fitted"] == v1["fitted"]
                for name, cls in runner._optional_solvers().items():
                    assert (name in m) == (cls is not None)
                if "TwoStageGapTilt" in m:
                    assert ("TiltLevelsLinear" in m) == (panel == "A")
                    assert ("V1LevelsExponential" in m) == (panel == "A")
                    if panel == "D":
                        assert m["ForcedFitOnly"]["auxiliary"]
                        assert m["ForcedInspection"]["auxiliary"]
                        assert m["ForcedFitOnly"]["fitted"] == m["ForcedInspection"]["fitted"]
                if panel == "A" and root["root_id"] == 0:
                    ms = 1000 * m["ContextualRS"]["wall_seconds"]
                    print(f"ContextualRS {key} M=64 root 0 took {ms:.3f} ms")
                if panel == "F":
                    assert {"SingletonPresenceSweep", "CovariateGuardLocalizer",
                            "RandomPartitionLocalizer"} <= set(m)
                    for name in ("SingletonPresenceSweep", "SingletonPresenceSweep-always",
                                 "CovariateGuardLocalizer", "RandomPartitionLocalizer"):
                        guard = m[name]
                        assert guard["fit_visits"] == v1["fit_visits"]
                        assert guard["fallback_reason"] == "OUTSIDE"
                        assert guard["fallback_blocks"] == sum(guard["visits"]["fallback"])
                        assert sum(guard["group_visits"].values()) == guard["guard"]["plan"]["blocks_per_test"]
            elif panel == "E":
                assert {"panel_e_independent_llr", "panel_e_joint_hoeffding",
                        "panel_e_joint_llr_freeze", "panel_e_menu_choice"} <= set(m)
                assert m["panel_e_menu_choice"]["actions"] == m["panel_e_joint_llr_freeze"]["actions"]
            else:
                assert m["clip"]["denominator"] == 1
            for record in m.values():
                assert record["status"] == "complete"
                assert record["cpu_seconds"] >= 0 and record["wall_seconds"] >= 0
                if panel != "G":
                    assert len(record["actions"]) == c["M"] and set(record["actions"]) <= {-1, 1}
                    visits = sum(map(sum, record["visits"].values()))
                    probes = sum(record["group_visits"].values())
                    assert visits + probes + record["joint_draws"] == record["blocks"]
    assert elapsed < 10, f"Two dry roots per panel took {elapsed:.3f}s"
    assert runner.main(args) == 0
    assert all(path.read_bytes() == blob for path, blob in before.items())
    # Simulate interruption during the second vector root. The completed
    # first record must survive verbatim, including its original timings.
    path = tmp_path / (cases[4]["id"] + ".jsonl")
    first, second = before[path].splitlines(keepends=True)
    path.write_bytes(first + second[:len(second) // 2])
    assert runner.main(args) == 0
    retained, regenerated = path.read_bytes().splitlines(keepends=True)
    assert retained == first
    old, new = json.loads(second), json.loads(regenerated)
    assert new["root_id"] == 1 and old["sealed"] == new["sealed"]
    for name, record in old["methods"].items():
        for field in ("actions", "blocks", "cost", "first_crossing"):
            assert record[field] == new["methods"][name][field]


def test_root_screen_has_conservative_rational_endpoint_and_registered_cutoff():
    assert runner._upper(128, 128) == 1
    u = runner._upper(127, 128, 1 - Q(1, 2**60))
    assert Q(u)**128 >= Q(1, 2**60)
    assert u == pytest.approx(0.7225904034885233, abs=1e-15)
    assert runner._upper(443, 8192) <= 0.06 < runner._upper(444, 8192)
    totals = runner._Totals()
    totals.observe(dict(host="fixture", methods={"clip": dict(
        status="complete", primary_fwer=False, denominator=1,
        diagnostics={"invalid_uncorrected": True, "moment_corrected": False},
    )}))
    summary = totals.summarize()["methods"]["clip"]
    assert summary["totals"]["invalid_uncorrected"] == 1
    assert summary["means"]["primary_fwer"] == 0 and summary["screen_pass"] is None


def test_contextual_pilot_cap_tie_and_private_binarization():
    w = _world(_cell("A", M=64, x="1"))
    tape = w.tape()
    result = baselines.ContextualRS(pilot=1).solve(w.public, tape, Random(0))
    assert result["stop"] == "CAP" and result["blocks"] == tape.blocks == 0
    assert result["actions"] == w.public.prototypes[0] and result["ties"] == 64

    rng = Random(2)
    assert baselines._binary_sum((1, -1, -1), rng) == -1
    assert rng.getstate() == Random(2).getstate()
    samples = (0, 0.5, -0.5, 0)
    oracle = Random(2)
    assert baselines._binary_sum(samples, rng) == sum(
        1 if oracle.random() < (1 + y) / 2 else -1 for y in samples
    )


def test_runner_locks_and_development_freeze(tmp_path, monkeypatch, synthetic_tuning):
    args = ["--output-dir", str(tmp_path), "--cell-ids", "P5-001"]
    with pytest.raises(SystemExit):
        runner.main(args + ["--mode", "eval"])
    with pytest.raises(SystemExit):
        runner.main(args + ["--mode", "dry", "--namespace", prereg.DEV_NAMESPACE])
    assert not list(tmp_path.iterdir())
    a = _cell("A", M=64, x=str(64**3))
    with pytest.raises(ValueError, match="Missing frozen"):
        runner._configuration(a, "eval", tmp_path, {})
    source = runner.tuning_cells(a)
    assert [s.root_id for _, s in runner._dev_stratum(a)] == list(range(64))
    calls = []

    def fixture_tune(strata, dry):
        calls.append(strata)
        return synthetic_tuning(strata, dry)

    monkeypatch.setattr(runner, "_tune", fixture_tune)
    result = runner._configuration(a, "dev", tmp_path, {})
    for cell in (*source, _cell("C", x=a["x"]), _cell("F", placement="outside")):
        assert runner._configuration(cell, "eval", tmp_path, {}) == result
    assert calls == [source]
    with pytest.raises(ValueError, match="mismatched"):
        runner._configuration(a, "eval", tmp_path, {"method": "changed"})


def test_resume_preserves_failure_retries_same_key_and_refuses_corruption(tmp_path, monkeypatch):
    args = ["--mode", "dry", "--panel", "E", "--cell-ids", "P5-117",
            "--output-dir", str(tmp_path), "--roots-override"]
    policy = baselines.panel_e_independent_llr

    def broken(design, tape, rng, acquisition):
        tape.scalar(0)
        raise ArithmeticError("fixture interruption")

    with monkeypatch.context() as patch:
        patch.setattr(baselines, "_vector_procedure", broken)
        with pytest.raises(ArithmeticError, match="fixture interruption"):
            runner.main(args + ["1"])
    failure = json.loads((tmp_path / "P5-117.failures.jsonl").read_bytes())
    assert failure["root_id"] == 0 and failure["methods"][policy.__name__]["blocks"] == 1
    ledger = tmp_path / "P5-117.jsonl"
    assert not ledger.read_bytes()
    assert runner.main(args + ["1"]) == 0
    first = ledger.read_bytes()
    assert json.loads(first)["sealed"] == failure["sealed"]
    assert runner.main(args + ["2"]) == 0
    assert ledger.read_bytes().startswith(first)
    assert json.loads((tmp_path / "P5-117.json").read_bytes())["failures"] == 1
    ledger.write_bytes(ledger.read_bytes().replace(b'"root_id":0', b'"root_id":9'))
    with pytest.raises(ValueError, match="Corrupt"):
        runner.main(args + ["2"])
