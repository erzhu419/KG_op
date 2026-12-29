"""Synthetic checks of the v2 core. No application data or simulator is needed."""

from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.special import expit, ndtr, ndtri
from scipy.stats import binom, norm


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import archive_subspace_is as core
from archive_subspace_is import baselines
from archive_subspace_is.benchmarks import make_kf49_suite
from archive_subspace_is.gates_and_estimators import summarize_stage2


SEED = 20261229
RULES = ("G_A_hierarchical", "G_B_pairwise", "G_C_global_local_model_averaging")
CHALLENGERS = ("G_C_sqrt", "G_C_adapt", "G_C_adapt_alpha")
OPERATORS = ("M1_sample_weighted_delta", "M1b_capped_task_weighted_delta",
             "M2_indep_block_symmetrized_sq_excess")


class GaussianTask:
    """One or more independent oriented Gaussian scores with a known union probability."""

    def __init__(self, k=1, d=5, p=0.015, *, positive_only=False):
        self.d, self.k, self.p = d, k, p
        self.U = np.eye(d, k)
        self.U[:, 1::2] *= -1
        self.b = ndtri((1 - p) ** (1 / k))
        self.offset = self.b if positive_only else 0.0
        self.gamma = self.b - self.offset
        self.calls = []

    def evaluate(self, Z):
        self.calls.append(len(Z))
        return np.maximum((Z @ self.U).max(axis=1) - self.offset, 0)

    def omc_halfspaces(self):
        return self.U.T, np.full(self.k, self.b)

    def zerosim_proxy_subspace(self, k):
        return np.eye(self.d, k)

    def archive(self):
        # Offline conditioning is independent of every online target call.
        rng = np.random.default_rng(42)
        Z = rng.standard_normal((30000, self.d))
        return Z[(Z @ self.U).max(axis=1) > 2.0]

    def proposal(self):
        return np.eye(self.d, self.k), 3 * np.eye(self.k), np.full(self.k, 1 / self.k)


def test_archive_collection_and_shared_group_multiplicities():
    tasks = [GaussianTask(), GaussianTask()]
    archive = core.collect_antithetic_archive(tasks, 100, np.random.default_rng(7))
    for Z, loss, ids in archive:
        assert_array_equal(Z[:50], -Z[50:])
        assert_array_equal(ids[:50], ids[50:])
        assert_array_equal(loss, np.maximum(0, Z[:, 0]))
    assert not np.intersect1d(archive[0][2], archive[1][2]).size
    shared = core.collect_antithetic_archive(tasks, 100, np.random.default_rng(7), shared_draws=True)
    for left, right in zip(*shared):
        assert_array_equal(left, right)

    # Both signs, one shared row, and unequal positive task counts.
    a = np.array([[1., 2.], [-1., -2.], [3., 4.], [0., 0.]])
    archive = [(a, [2, 1, 4, 0], [0, 0, 1, 2]), (a, [3, 0, 0, 0], [0, 0, 1, 2])]
    m1 = core.M1_sample_weighted_delta(archive, q0=1)
    capped = core.M1b_capped_task_weighted_delta(archive, q0=1, c_cap=1)
    for result, w in [(m1, [0.75, 0.25]), (capped, [5 / 6, 1 / 6])]:
        assert_array_equal(result.task_counts, [3, 1])
        assert result.n_tail == 4
        assert_allclose(result.group_weights, w)
        ref = a[[0, 2]].T @ np.diag(w) @ a[[0, 2]] - np.eye(2)
        assert_allclose(result.matrix, ref)


@pytest.mark.parametrize("operator", OPERATORS)
def test_group_invariance_and_empty_archive(operator):
    rng = np.random.default_rng(SEED)
    tasks = [GaussianTask(2), GaussianTask(3)]
    archive = core.collect_antithetic_archive(tasks, 1000, rng, shared_draws=True)
    op = getattr(core, operator)
    Q, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    result = op(archive)
    flipped = op([(-Z, L, g) for Z, L, g in archive])
    transformed = op([(Z, np.expm1(2 * L), g) for Z, L, g in archive])
    rotated = op([(Z @ Q.T, L, g) for Z, L, g in archive])
    assert_allclose(result.matrix, flipped.matrix, atol=1e-12, rtol=0)
    assert_array_equal(result.tail_Z, transformed.tail_Z)
    U = core.leading_subspace(result, 2)
    assert U.shape == (5, 2)
    assert_allclose(U, core.leading_subspace(transformed, 2), atol=1e-12, rtol=0)
    V = core.leading_subspace(rotated, 2)
    assert_allclose(V @ V.T, Q @ U @ U.T @ Q.T, atol=1e-10, rtol=0)
    empty = op([(Z, np.zeros_like(L), g) for Z, L, g in archive])
    assert empty.n_tail == 0 and empty.tail_Z.shape == (0, 5)
    assert core.leading_subspace(empty, 2).shape == (5, 0)
    if operator != OPERATORS[2]:
        assert core.select_rank_wishart_interlacing(empty) == core.select_rank_mp(empty) == 0


def test_m2_splits_groups_before_fixed_threshold_and_symmetrizes():
    half = np.random.default_rng(33).normal(size=(12, 3))
    Z = np.vstack((half, -half))
    g = np.tile(np.arange(12), 2)
    L = np.abs(Z[:, 0])
    a = np.random.default_rng(10).permutation(12)[g] < 6
    A, B = Z[a & (L > 0.25)], Z[~a & (L > 0.25)]
    D1, D2 = (x.T @ x / len(x) - np.eye(3) for x in (A, B))
    result = core.M2_indep_block_symmetrized_sq_excess([(Z, L, g)], threshold=0.25, rng=10)
    assert_allclose(result.matrix, (D1 @ D2 + D2 @ D1) / 2)
    assert core.leading_subspace(result, 3).shape[1] == (np.linalg.eigvalsh(result.matrix) > 0).sum()
    with pytest.raises(ValueError):
        core.select_rank_wishart_interlacing(result)


def test_rank_spikes_null_overselection_and_mp_strict_edge():
    rng = np.random.default_rng(SEED)
    d, n = 6, 90
    null_ranks = []
    for _ in range(100):
        half = rng.standard_normal((n, d))
        Z = np.vstack((half, -half))
        L = np.tile(np.arange(n), 2)
        result = core.M1_sample_weighted_delta([(Z, L, L)], q0=0.5)
        assert result.n_tail == n
        assert_allclose(result.group_weights, np.full(n // 2, 2 / n))
        null_ranks.append(core.select_rank_wishart_interlacing(result, rng))
    assert null_ranks.count(0) >= 90
    Z = rng.standard_normal((500, d)) * [4, 4, 4, 1, 1, 1]
    spike = core.M1_sample_weighted_delta([(Z, np.arange(500), np.arange(500))], q0=1)
    assert core.select_rank_wishart_interlacing(spike, rng) >= 3
    assert core.select_rank_mp(spike) == 3
    assert core.select_rank_mp(np.diag([3., 3., 3.01]), 3) == 1


@pytest.mark.parametrize("d,groups", [(3, 7), (8, 3)])
def test_wishart_dual_primal_and_plus_one(d, groups):
    weights = np.arange(1., groups + 1)
    weights /= weights.sum()
    X = np.random.default_rng(5).normal(size=(39, groups, d))
    roots = np.linalg.eigvalsh(X.transpose(0, 2, 1) @ (weights[None, :, None] * X))[:, -1]
    # Two exceedances give 3/40 > .05, while one gives 2/40 = .05.
    for count, expected in [(2, 0), (1, 1)]:
        ordered = np.sort(roots)[::-1]
        cutoff = (ordered[count - 1] + ordered[count]) / 2
        D = np.eye(d) * (cutoff - 1)
        assert core.select_rank_wishart_interlacing(
            D, 5, group_weights=weights, n_mc=39, k_max=1
        ) == expected


def test_mode_selection_orientation_shrinkage_and_axes():
    I = np.eye(3)
    Z = np.repeat(5 * I, 50, axis=0)
    rays = np.vstack((-Z, -Z, Z))
    modes, weights = core.fit_archive_modes(rays, I)
    assert modes.shape == (3, 3)
    assert_allclose(np.sort(modes, axis=0)[0], -3)
    assert_allclose(weights, np.full(3, 1 / 3))
    assert_array_equal(modes, core.fit_archive_modes(rays, I)[0])
    assert core.fit_archive_modes(rays, I, max_modes=1)[0].shape == (1, 3)
    one = np.tile([2.0, 0, 0], (10, 1))
    assert_allclose(core.fit_archive_modes(one, I)[0], [[2 * (1 - 3 / 40), 0, 0]])
    assert core.fit_archive_modes(one, I[:, :0])[0].shape == (0, 0)
    assert_allclose(core.fit_archive_modes(0 * one, I)[0], 0)
    Z = np.array([[2., -3., 1.], [2., 3., -1.]])
    assert_array_equal(core.fit_axis_aligned_subspace(Z, 2), I[:, [1, 0]])


@pytest.mark.parametrize("max_modes", [1, 6])
def test_antipodal_fit_does_not_split_a_ray_across_coordinate_pivots(max_modes):
    # Flipping column 2 used to fold the two nearly identical rows in opposite
    # directions, either splitting their cluster or shrinking it to zero.
    Z = np.tile([[3.0, 2.99], [2.99, 3.0]], (50, 1))
    for U in (np.eye(2), np.diag([1, -1]), np.diag([-1, 1])):
        modes, weights = core.fit_archive_modes(Z, U, max_modes=max_modes)
        assert_array_equal(weights, [1.0])
        assert_allclose(modes @ U.T, [[3 / np.sqrt(2)] * 2], atol=1e-13)


@pytest.mark.parametrize("max_modes", [1, 6])
def test_antipodal_fit_preserves_physical_modes_under_basis_changes(max_modes):
    rng = np.random.default_rng(SEED)
    U = np.linalg.qr(rng.normal(size=(8, 3)))[0]
    # Exact right angles exercise both orientation and nearest-center ties.
    Y = np.repeat(5 * np.eye(3), [30, 40, 50], axis=0)
    Z = np.vstack((-Y, Y, Y)) @ U.T
    modes, weights = core.fit_archive_modes(Z, U, max_modes=max_modes)
    assert len(modes) == min(max_modes, 3)
    assert np.all(np.linalg.norm(modes, axis=1) > 0)
    changes = [np.diag(1 - 2 * axis) for axis in np.eye(3)]
    changes.extend(np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(12))
    for R in changes:
        basis = U @ R
        fitted, masses = core.fit_archive_modes(Z, basis, max_modes=max_modes)
        # Fixed seeding and the strict source majority also preserve order and sign.
        assert_array_equal(masses, weights)
        assert_allclose(fitted @ basis.T, modes @ U.T, atol=1e-13, rtol=0)


def _within_three_se(samples, expected):
    values = np.asarray(samples)
    se = values.std(ddof=1) / np.sqrt(len(values))
    assert abs(values.mean() - expected) < 3 * se + 1e-14, (values.mean(), expected, se)


@pytest.mark.parametrize("k", [1, 3], ids=["halfspace", "union"])
@pytest.mark.parametrize("method", [*RULES, *CHALLENGERS, "omc_structural_trigger_is",
                                    "deo_murthy_ssis", "deo_murthy_ssis_published",
                                    "cold_full_ce_is", "cold_projected_ce_is",
                                    "archive_projected_ce_is"])
def test_probability_and_weight_unbiasedness(method, k):
    task = GaussianTask(k)
    U, modes, b = task.proposal()
    Z_tail = task.archive()
    rng = np.random.default_rng(SEED)
    if method in RULES:
        fn, args, options = core.run_as_dis_estimator, (U, modes, b), dict(sign_rule=method)
    elif method in CHALLENGERS:
        b = np.arange(1., k + 1)
        fn, args = core.run_as_dis_estimator, (U, modes, b / b.sum())
        options = dict(sign_rule=method, h_min=None)
        if k > 1:
            # One unrepresented score produces high-weight hits, so the fitted
            # slope is sometimes positive and p_cv exercises the correction.
            task.U[:, -1] = np.eye(task.d)[:, -1]
        if method == "G_C_adapt_alpha":
            options.update(sign_rule="G_C_adapt", alpha_rule="adaptive_h", n0=8 if k == 1 else 16)
    else:
        fn = getattr(core, method)
        args = (U, Z_tail) if method == "archive_projected_ce_is" else ()
        options = dict(defensive_alpha=0.10) if method == "omc_structural_trigger_is" else {}
    runs = [fn(task, 256, rng, *args, **options) for _ in range(400)]
    assert sum(task.calls) == len(runs) * 256
    assert all(r.n_calls_used == 256 and 0 < r.extra["max_weight"] <= 10 for r in runs)
    assert sum(not r.abstained for r in runs) > 20
    if method in CHALLENGERS and k > 1:
        assert any(r.p_cv != r.p_raw for r in runs)
    _within_three_se([r.extra["mean_weight"] for r in runs], 1)
    _within_three_se([r.p_raw for r in runs], task.p)
    _within_three_se([r.p_cv for r in runs], task.p)


@pytest.mark.parametrize("budget", [128, 256, 512])
def test_budget_is_counted_at_the_simulator_for_all_methods(budget):
    task = GaussianTask(2)
    U, modes, b = task.proposal()
    tail = task.archive()
    n0 = 16 if budget <= 128 else 24
    for fn, args, options, pilot in [
        (core.crude_mc, (), {}, 0),
        (core.omc_structural_trigger_is, (), {}, 0),
        (core.omc_structural_trigger_is, (), dict(defensive_alpha=0.10), 0),
        (core.cold_full_ce_is, (), {}, budget // 4),
        (core.cold_projected_ce_is, (), {}, budget // 3),
        (core.deo_murthy_ssis, (), {}, budget // 4),
        (core.deo_murthy_ssis_published, (), {}, n0),
        (core.archive_projected_ce_is, (U, tail), {}, n0),
        (core.naive_warm_is, (U, modes, b), {}, 0),
        (core.naive_warm_is, (U, modes, b), dict(alpha=0), 0),
        (core.zerosim_proxy_best_is, (), {}, budget // 4),
        (core.axis_aligned_archive_dis_matched_rank, (tail, 2), {}, n0),
        (core.axis_aligned_archive_dis_tuned_rank, (tail,), {}, n0),
        (core.unimodal_archive_dis_single, (U, tail), {}, n0),
        (core.unimodal_archive_dis_antipodal, (U, tail), {}, n0),
        (core.rot_static_dis_nopilot, (U, modes, b), {}, 0),
        (core.as_dis_sym0_nopilot, (U, modes, b), {}, 0),
        (core.run_as_dis_estimator, (U, modes, b), {}, n0),
        (core.run_as_dis_estimator, (U[:, :0], [], []), {}, n0),
    ]:
        task.calls.clear()
        out = fn(task, budget, np.random.default_rng(7), *args, **options)
        assert isinstance(out, core.EstimatorOutput)
        assert out.n_calls_used == sum(task.calls) == budget
        assert task.calls == ([pilot, budget - pilot] if pilot else [budget])
        assert out.extra["n0"] == pilot and out.extra["n2"] == budget - pilot
        assert 0 < out.ess <= budget - pilot + 1e-10
        assert 0 <= out.extra["frac_zero"] <= 1
        assert 0 <= out.extra["eff_tail_obs"] <= budget - pilot + 1e-10
        assert 0 <= out.extra["pos_loss_max_weight"] <= out.extra["max_weight"]
        assert out.extra["tail_underfilled"] is (
            out.extra["eta_99"] <= 1e-12 and out.extra["tail_fill_frac"] < 1.0
        )
        assert np.isfinite([out.p_raw, out.p_cv, out.cvar_99, out.cvar_upper]).all()
    assert out.abstained and out.ess == budget - n0


def test_exact_null_certificate_and_paired_mc_replays():
    # An event on the last coordinate is independent of every probe in the first.
    task = GaussianTask(d=3)
    U, modes, b = task.proposal()
    task.U = np.eye(3)[:, -1:]
    estimates, controls = [], []
    for seed in np.random.SeedSequence(SEED).spawn(200):
        estimates.append(core.run_as_dis_estimator(task, 256, np.random.default_rng(seed),
                                                   U, modes, b, n0=24, h_min=3))
        controls.append(core.crude_mc(task, 256, np.random.default_rng(seed)))
    assert np.mean([out.abstained for out in estimates]) >= 0.95
    mse = np.mean([(out.p_cv - task.p) ** 2 for out in estimates])
    mse_mc = np.mean([(out.p_raw - task.p) ** 2 for out in controls])
    assert mse / mse_mc <= 1.25
    assert mse / (task.p * (1 - task.p) / 256) <= 1.25
    for B, n0 in [(128, 16), (256, 24), (512, 24)]:
        acceptance = binom.sf(2, n0, 0.02)
        # The protocol's 98.82% is rounded at 24 probes.
        if n0 == 24:
            assert 1 - acceptance == pytest.approx(0.9881722767886212, abs=1e-14)
        else:
            assert 1 - acceptance > 0.99
        bound = B / (B - n0) * (1 + 9 * acceptance * (1 + 2 * 0.02 / 0.98))
        assert bound <= 1.25


def test_mixture_weights_use_all_components_and_preserve_the_complement():
    rng = np.random.default_rng(12)
    U = np.linalg.qr(rng.normal(size=(5, 2)))[0]
    modes = np.array([[3., 0.], [-1., 2.], [0., -1.]])
    weights = np.array([0.6, 0.4, 0.0])
    scale = np.array([1., 1.15])
    n = 60000
    Z, W = core.draw_subspace_mixture(U, modes, weights, n, rng, scale)
    Y = Z @ U
    nominal = norm.pdf(Y).prod(axis=1)
    tilt = sum(w * norm.pdf(Y, mode, scale).prod(axis=1) for mode, w in zip(modes, weights))
    assert_allclose(W, nominal / (0.1 * nominal + 0.9 * tilt), rtol=2e-13)
    assert np.all((W > 0) & (W <= 10.0))
    _within_three_se(W, 1)
    replay = np.random.default_rng(12)
    replay.normal(size=(5, 2))
    base = replay.normal(size=Z.shape)
    assert_allclose((Z - base) @ (np.eye(5) - U @ U.T), 0, atol=1e-14)
    for basis, alpha in [(U, 1.0), (U[:, :0], 0.10)]:
        Z, W = core.draw_subspace_mixture(basis, [], [], 50, np.random.default_rng(7), alpha=alpha)
        assert_array_equal(Z, np.random.default_rng(7).normal(size=(50, 5)))
        assert_array_equal(W, np.ones(50))


def test_leakage_closed_form_for_orthogonal_halfspace():
    # With mu^2 = 2 log 9, W(y) + W(-y) = 10 for every y. A midpoint
    # bank conditional on each event stratum gives E_P[W|E] = 5 exactly.
    n = 20000
    y = ndtri((np.arange(n) + 0.5) / n)
    Z = np.column_stack((np.repeat([1., -1.], n), np.tile(y, 2)))
    hit = Z[:, 0] > 0
    mu = np.sqrt(2 * np.log(9))
    I = np.eye(2)
    result = core.compute_projection_and_leakage_diagnostics(
        Z, hit, I[:, 1:], [[mu]], [1.0], scale=1.0, U_true=I[:, :1]
    )
    eps = result["eps"]
    exact = ndtr((np.log(eps) + mu**2 / 2) / mu)
    assert_allclose(result["delta"], exact, atol=0.5 / n)
    assert_allclose(result["ceiling"], (0.1 + 0.9 * eps) / result["delta"])
    assert_allclose(result["rho"], [0], atol=1e-14)
    assert_allclose(result["principal_angles"], [np.pi / 2])
    assert result["conditional_mean_weight"] == pytest.approx(5.0, abs=1e-13)
    assert result["second_moment"] == pytest.approx(2.5, abs=1e-13)
    assert result["variance_ratio"] == pytest.approx(9.0, abs=1e-12)
    assert np.all(result["ceiling"] >= result["p"] / result["second_moment"])
    assert np.all(result["vrf_ceiling"] >= 0.25 / (2.5 - 0.25))


@pytest.mark.parametrize("hits", [0, 1, 4])
def test_nominal_second_moment_and_centered_variance_ratio(hits):
    Z = np.arange(4.)[:, None]
    result = core.compute_projection_and_leakage_diagnostics(
        Z, Z[:, 0] < hits, np.eye(1), [[0.0]], [1.0], scale=1.0
    )
    assert result["second_moment"] == hits / 4
    if hits == 1:
        assert result["variance_ratio"] == 1.0
    else:
        assert np.isnan(result["variance_ratio"])


def test_sign_rule_posteriors_and_unequal_exposures():
    hp, hm = np.array([2, 1, 0]), np.array([0, 0, 1])
    n = np.full(3, 2)
    b = np.array([0.2, 0.5, 0.3])
    ga, gb, gc = [core.pilot_arm_weights(hp, hm, n, n, b, rule) for rule in RULES]
    assert_allclose(ga, np.r_[0.75 * (hp + 0.5) / 4.5, 0.25 * (hm + 0.5) / 2.5])
    assert_allclose(gb[:3], b * [0.95, 0.95, 0.05])
    assert_allclose(gb[:3] + gb[3:], b)
    odds = (hp - hm) * np.log((0.60 / 0.40) / (0.05 / 0.95))
    global_likelihood = (1 + np.exp(odds.sum())) / 2
    local_likelihood = np.prod((1 + np.exp(odds)) / 2)
    post = global_likelihood / (global_likelihood + local_likelihood)
    u = 0.01 + 0.98 * (post * expit(odds.sum()) + (1 - post) * expit(odds))
    assert_allclose(gc, np.r_[b * u, b * (1 - u)])
    # With one pair the global and local models coincide. More failures
    # on the plus arm give evidence for minus, even with tied hit counts.
    gb = core.pilot_arm_weights([1], [1], [5], [2], [1], RULES[1])
    gc = core.pilot_arm_weights([1], [1], [5], [2], [1], RULES[2])
    assert_allclose(gb, [0.05, 0.95])
    assert gc[0] == pytest.approx(0.01 + 0.98 * expit(3 * np.log(0.4 / 0.95)))
    ga = core.pilot_arm_weights(hp, 0 * hm, n, n, b, RULES[0])
    assert_array_equal(ga[3:], np.zeros(3))


def test_gc_pair_mass_challengers_retain_signs_and_normalize_exposure():
    # Equal hit counts but six versus two probes. The third pair was unprobed.
    counts = ([1, 0, 0], [0, 1, 0], [4, 1, 0], [2, 1, 0])
    b = np.array([0.5, 0.3, 0.2])
    u = core.pilot_arm_weights(*counts, b, RULES[2])[:3] / b
    assert u[2] == 0.5
    rates = np.array([1.5 / 7, 1.5 / 3])
    adapted = np.r_[0.8 * rates / rates.sum(), 0.2]
    for rule, mass in [("G_C_sqrt", np.sqrt(b) / np.sqrt(b).sum()),
                       ("G_C_adapt", 0.5 * (adapted + b))]:
        pi = core.pilot_arm_weights(*counts, b, rule)
        assert_allclose(pi, np.r_[mass * u, mass * (1 - u)])
        assert pi.sum() == pytest.approx(1.0)
    zero = np.zeros(3)
    assert_allclose(core.pilot_arm_weights(zero, zero, zero, zero, b, "G_C_adapt"),
                    np.r_[b, b] / 2)


@pytest.mark.parametrize("hits,expected", [(3, 1.), (4, 0.25), (5, 0.25), (6, 0.10)])
def test_adaptive_defense_uses_the_same_frozen_mixture_for_draws_and_weights(hits, expected):
    class ForcedPilot(GaussianTask):
        def evaluate(self, Z):
            if len(Z) == 24:
                return np.where(np.arange(24) < hits, self.gamma + 1, 0)
            self.Z = Z
            return super().evaluate(Z)

    assert [core.default_h_min(B) for B in (128, 129, 256, 512)] == [3, 4, 4, 4]
    task = ForcedPilot(k=2)
    U, modes, b = task.proposal()
    out = core.run_as_dis_estimator(task, 256, np.random.default_rng(SEED), U, modes, b,
                                    h_min=None, alpha_rule="adaptive_h", alpha=0.4)
    assert out.abstained == (hits < 4)
    assert out.extra["alpha_eff"] == expected
    replay = np.random.default_rng(SEED)
    replay.standard_normal((24, task.d))
    Z, W = core.draw_subspace_mixture(U, np.vstack((modes, -modes)),
                                      out.extra["proposal_weights"], 232, replay, alpha=expected)
    assert_array_equal(task.Z, Z)
    event = (Z @ task.U).max(axis=1) > task.gamma
    assert out.p_raw == np.mean(W * event)
    assert out.p_cv == core.crossfit_prob_cv(event, W)
    if hits == 3:
        legacy = core.run_as_dis_estimator(task, 256, np.random.default_rng(SEED), U, modes, b)
        assert not legacy.abstained and legacy.extra["alpha_eff"] == 0.10
        with pytest.raises(ValueError):
            core.run_as_dis_estimator(task, 256, replay, U, modes, b, alpha_rule="invalid")


@pytest.mark.parametrize("geometry", ["broad", "focused"])
@pytest.mark.parametrize("rule", RULES)
def test_pilot_geometry_priority_and_discard(geometry, rule):
    class RecordingTask:
        d = 2
        gamma = 0

        def __init__(self):
            self.samples = []

        def evaluate(self, Z):
            self.samples.append(Z.copy())
            # Only the independent pilot has hits.
            return (Z[:, 0] > 0).astype(float) if len(self.samples) == 1 else np.zeros(len(Z))

    task = RecordingTask()
    b = np.arange(1., 16)
    b /= b.sum()
    U, modes = np.eye(2)[:, :1], np.full((15, 1), 3.)
    out = core.run_as_dis_estimator(task, 256, np.random.default_rng(8), U, modes, b,
                                    pilot=geometry, sign_rule=rule)
    assert not out.abstained and out.p_raw == out.p_cv == out.cvar_99 == 0
    Z0, Z2 = task.samples
    assert (len(Z0), len(Z2)) == (24, 232)
    base = np.random.default_rng(8).normal(size=(24, 2))
    width, radius = (0.35, 3.6) if geometry == "focused" else (1.15, 3.)
    assert_array_equal(Z0[:, 1], base[:, 1])
    assert_allclose(Z0[:, 0], width * base[:, 0] + np.tile([radius, -radius], 12))
    assert_array_equal(out.extra["np_"], np.r_[np.zeros(3), np.ones(12)])
    assert_array_equal(out.extra["nm"], out.extra["np_"])
    pi = out.extra["proposal_weights"]
    assert_allclose(pi[:3], b[:3] / 2)
    assert_allclose(pi[15:18], b[:3] / 2)
    assert pi.sum() == pytest.approx(1)


def test_crossfit_exact_out_of_fold_correction_and_zero_mean():
    hit = np.array([1., 0., 0., 0., 1.])
    W = np.array([2., 0.4, 1.5, 0.5, 0.1])
    c, y = W - 1, W * hit
    first, second = slice(None, 2), slice(2, None)
    for clip in [False, True]:
        adjusted = y.copy()
        for tr, test in [(first, second), (second, first)]:
            centered = c[tr] - c[tr].mean()
            beta = centered @ (y[tr] - y[tr].mean()) / (centered @ centered + 1e-6)
            adjusted[test] -= (np.clip(beta, 0, 0.01) if clip else beta) * c[test]
        assert core.crossfit_prob_cv(hit, W, clip=clip) == pytest.approx(adjusted.mean())
        # Enumerate every outcome of four independent fair coins with E[W]=1.
        states = (np.arange(16)[:, None] >> np.arange(4)) & 1
        estimates = [core.crossfit_prob_cv(s, s + 0.5, clip=clip) for s in states]
        assert np.mean(estimates) == pytest.approx(0.75, abs=1e-15)


def test_unnormalized_ru_minimum_upper_bracket_and_policy_ties():
    L = np.array([0., -2., 5., 5., 10.])
    W = np.array([1.0, 0.02, 0.04, 0.05, 0.01])
    value, eta = core.weighted_ru_cvar(L, W, return_eta=True)
    objectives = [t + np.mean(W * np.maximum(L - t, 0)) / 0.01 for t in [0, 5, 10]]
    assert value == pytest.approx(min(objectives)) and eta == 5
    assert core.weighted_ru_cvar(L, W / 10, return_eta=True)[1] == 0
    # Training thresholds are 0 and 5. Each one is evaluated only on the other fold.
    assert core.cvar_upper_bracket(L, W) == pytest.approx((2 * 5 + W[2:] @ L[2:] / 0.01) / 5)
    # Exact expectation brackets for a Bernoulli loss with probability 0.005.
    states = (np.arange(16)[:, None] >> np.arange(4)) & 1
    mass = np.prod(np.where(states, 0.005, 0.995), axis=1)
    lower = [core.weighted_ru_cvar(s, np.ones(4)) for s in states]
    upper = [core.cvar_upper_bracket(s, np.ones(4)) for s in states]
    assert mass @ lower <= 0.5 <= mass @ upper
    rng = np.random.default_rng(55)
    policies = np.column_stack((L, L, L + 3))
    decisions = [core.select_policy(policies, W, [2., 2.125, 4.], rng, tol=0.125, n0=3)
                 for _ in range(500)]
    assert 0.4 < np.mean([d["selected"] for d in decisions]) < 0.6
    for d in decisions:
        assert d["selected"] in (0, 1)
        assert d["regret"] == 0.125 * d["selected"]
        assert d["pcs_exact"] == (d["selected"] == 0) and d["pcs_tol"]
        assert d["calls_per_policy"] == 8 and d["total_calls"] == 24


@pytest.mark.parametrize("scale,fill,underfilled,alloc", [
    (1., 2., False, [0.2, 0.8]), (0.25, 0.5, True, [0.05, 0.45]),
])
def test_tail_diagnostics_allocate_only_available_positive_mass(scale, fill, underfilled, alloc):
    # The largest importance weight lies at zero. Only part of the second
    # positive row is needed when the available mass exceeds m = 0.05.
    L = np.array([0., -1., 3., 0., 7.])
    W = scale * np.array([8., 1., 0.09, 1., 0.01])
    out = summarize_stage2(L, W, gamma=4., n_calls_used=5)
    assert out.extra["tail_fill_frac"] == pytest.approx(fill)
    assert out.extra["tail_underfilled"] is underfilled
    assert out.extra["pos_loss_max_weight"] == scale * 0.09
    assert out.extra["eff_tail_obs"] == pytest.approx(sum(alloc)**2 / np.dot(alloc, alloc))
    assert out.cvar_99 == pytest.approx(np.dot(alloc, [7., 3.]))


def test_omc_proved_cover_overlap_and_nominal_fallbacks():
    class TriggerTask(GaussianTask):
        def evaluate(self, Z):
            self.Z = Z
            return super().evaluate(Z)

    task = TriggerTask(k=3, p=0.2, positive_only=True)
    for alpha in (0.0, 0.10):
        out = core.omc_structural_trigger_is(task, 20000, np.random.default_rng(9),
                                             defensive_alpha=alpha)
        counts = (task.Z @ task.U > task.b).sum(axis=1)
        assert counts.max() > 1
        S = task.k * ndtr(-task.b)
        W = 1 / (alpha + (1 - alpha) * counts / S)
        assert out.p_raw == pytest.approx(np.mean(W * (counts > 0)))
        assert out.extra["mean_weight"] == pytest.approx(W.mean())
        _within_three_se(W * (counts > 0), task.p)
        if not alpha:
            assert counts.min() >= 1 and out.p_cv == out.p_raw
        else:
            assert counts.min() == 0
    task = TriggerTask(positive_only=True)
    out = core.omc_structural_trigger_is(task, 128, np.random.default_rng(9))
    assert out.p_raw == out.p_cv == pytest.approx(task.p)
    for definition in (None, ([], []), (task.U.T, [100.])):
        task.omc_halfspaces = lambda: definition
        assert core.omc_structural_trigger_is(task, 128, np.random.default_rng(15)) == (
            core.crude_mc(task, 128, np.random.default_rng(15))
        )


@pytest.mark.parametrize("alpha", [0., 0.10])
def test_pair_omc_correlated_signed_triggers_overlap_and_orthogonal_noise(alpha):
    rho = -0.4

    class BookTask:
        d, gamma = 5, 0.
        trigger_normals = np.eye(4, 5)
        trigger_normals[1, :2] = [rho, -np.sqrt(1 - rho**2)]
        trigger_thresholds = np.array([0., 0., 0.5, 1.3])

        def evaluate(self, Z):
            self.calls = Z @ self.trigger_normals.T > self.trigger_thresholds
            self.event = self.calls[:, 0] & self.calls[:, 1] & (Z[:, 4] > 0)
            return self.event.astype(float)

    task = BookTask()
    out = core.omc_kf49_pair_intersection(task, 20000, np.random.default_rng(SEED), alpha=alpha)
    # Only the first two signed projections are dependent. Their orthant
    # probability is known, and the fifth coordinate remains independent.
    p01 = 0.25 + np.arcsin(rho) / (2 * np.pi)
    p2, p3 = ndtr(-task.trigger_thresholds[2:])
    mass = p01 + p2 + p3 + p2 * p3
    assert_allclose(out.extra["pair_probs"], [p01, p2 / 2, p3 / 2, p2 / 2, p3 / 2, p2 * p3],
                    atol=1e-13, rtol=0)
    counts = task.calls.sum(axis=1)
    overlap = counts * (counts - 1) / 2
    assert overlap.max() == 6 and overlap.min() == (0 if alpha else 1)
    W = mass / (alpha * mass + (1 - alpha) * overlap)
    assert out.extra["mean_weight"] == pytest.approx(W.mean(), abs=1e-12)
    assert out.p_raw == pytest.approx(np.mean(W * task.event), abs=1e-12)
    cv = core.crossfit_prob_cv(task.event, W) if alpha else out.p_raw
    assert out.p_cv == pytest.approx(cv, abs=1e-12)
    _within_three_se(W * task.event, p01 / 2)


def test_pair_omc_unbiasedness_and_variance_reduction_on_kf49_fixture():
    task = make_kf49_suite(n_archive=0, n_targets=0, use_fixture=True).exact_null_tasks[1]
    rng = np.random.default_rng(SEED)
    pair = [core.omc_kf49_pair_intersection(task, 256, rng) for _ in range(160)]
    cover = [core.omc_structural_trigger_is(task, 256, rng) for _ in range(160)]
    assert all(r.n_calls_used == r.extra["n2"] == 256 for r in pair)
    for field in ("p_raw", "p_cv", "cvar_99"):
        estimates = [getattr(r, field) for r in pair]
        if field != "cvar_99":
            _within_three_se(estimates, task.p_null)
        assert np.var([getattr(r, field) for r in cover]) > 2 * np.var(estimates)


@pytest.mark.parametrize("r", [1., 1.10, 1.25, 1.45, 1.75])
def test_published_ssis_inverse_and_forward_log_jacobian(r):
    Z = np.random.default_rng(SEED).normal(size=(128, 99))
    Z[0] = 0
    Z[1, :3] = [-5., 5., 0.]
    Z[2] *= 1e-15
    X = baselines._ssis_inverse(Z, r)
    assert np.max(np.abs(baselines._ssis_transform(X, r) - Z)) < 1e-13
    assert_array_equal(X[0], Z[0])
    assert_array_equal(X[1, :3], Z[1, :3] / r)
    if r == 1:
        assert_array_equal(X, Z)
        assert_array_equal(baselines._ssis_log_jacobian(X, r), np.zeros(len(X)))

    # Perturb every coordinate, including the one that sets the common denominator.
    step = 1e-5 * np.eye(4)
    for x in (np.array([-4., -0.4, 0.8, 0.1]), np.array([1., -1.5, 2.3, 4.])):
        plus = baselines._ssis_transform(x + step, r)
        minus = baselines._ssis_transform(x - step, r)
        sign, numerical = np.linalg.slogdet((plus - minus) / 2e-5)
        assert sign == 1
        assert abs(numerical - baselines._ssis_log_jacobian(x, r)) < 1e-8


def _reference_ssis(X, r):
    """Direct products for small, nonzero test draws from Algorithm 1."""
    u = np.abs(X)
    M = np.log1p(u.max(axis=1, keepdims=True))
    kappa = np.log1p(u) / M
    factors = 1 + np.log(r) / M * u / (1 + u)
    J = factors.prod(axis=1) * r**kappa.sum(axis=1) / factors.max(axis=1)
    return X * r**kappa, J


@pytest.mark.parametrize("n0,positive_only", [(64, False), (64, True), (23, True)])
def test_published_ssis_pilot_and_every_mixture_weight(monkeypatch, n0, positive_only):
    class RecordingTask(GaussianTask):
        def evaluate(self, Z):
            batches.append(Z.copy())
            return super().evaluate(Z)

    def record(losses, W, *args, **kwargs):
        observed.append(W.copy())
        return summarize_stage2(losses, W, *args, **kwargs)

    batches, observed = [], []
    monkeypatch.setattr(baselines, "summarize_stage2", record)
    task = RecordingTask(d=3, p=0.1, positive_only=positive_only)
    out = core.deo_murthy_ssis_published(task, 512, np.random.default_rng(SEED), n0=n0, alpha=0.3)
    assert not out.abstained and task.calls == [n0, 512 - n0]
    pilot, Z = batches
    actual, = observed
    rng = np.random.default_rng(SEED)
    X0 = rng.standard_normal((n0, task.d))
    scores = {}
    for r, rows in zip((1.10, 1.25, 1.45, 1.75), np.array_split(np.arange(n0), 4)):
        Z0, jac = _reference_ssis(X0[rows], r)
        assert_allclose(pilot[rows], Z0, rtol=0, atol=1e-14)
        L0 = np.maximum(Z0[:, 0] - task.offset, 0)
        if L0.any():
            W0 = norm.pdf(Z0).prod(axis=1) / norm.pdf(X0[rows]).prod(axis=1) * jac
            scores[r] = np.mean((W0 * L0)**2)
    r = min(scores, key=scores.get)
    assert out.extra["r_beta"] == r
    assert out.extra["h"] * np.log(np.log(100)) == pytest.approx(r)

    base = rng.standard_normal((512 - n0, task.d))
    tilted = rng.random(len(base)) >= 0.3
    assert tilted.any() and (~tilted).any()
    assert_array_equal(Z[~tilted], base[~tilted])
    assert_allclose(Z[tilted], _reference_ssis(base[tilted], r)[0], rtol=0, atol=1e-14)
    # Independently invert all rows by bisection, without the production Newton solver.
    hi = np.abs(Z)
    lo = np.zeros_like(hi)
    a = np.log(r) / np.log1p(hi.max(axis=1, keepdims=True) / r)
    for _ in range(60):
        mid = (lo + hi) / 2
        below = mid * (1 + mid)**a < np.abs(Z)
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    X = np.copysign(mid, Z)
    jac = _reference_ssis(X, r)[1]
    nominal = norm.pdf(Z).prod(axis=1)
    W = nominal / (0.3 * nominal + 0.7 * norm.pdf(X).prod(axis=1) / jac)
    assert_allclose(actual, W, rtol=0, atol=1e-13)
    assert np.all(actual <= 1 / 0.3)
    hit = Z[:, 0] > task.b
    assert out.p_raw == pytest.approx(np.mean(W * hit), abs=1e-13)
    assert out.p_cv == pytest.approx(core.crossfit_prob_cv(hit, W), abs=1e-13)


def test_ssis_inverse_jacobian_on_both_nominal_and_transformed_rows():
    assert core.deo_murthy_ssis is core.quadratic_ssis_variant

    class RecordingTask(GaussianTask):
        def evaluate(self, Z):
            self.Z = Z
            return super().evaluate(Z)

    task = RecordingTask(d=4)
    B = 512
    out = core.deo_murthy_ssis(task, B, np.random.default_rng(43))
    coeff = out.extra["coeff"]
    assert np.all(coeff >= 0) and np.any(coeff > 0)
    rng = np.random.default_rng(43)
    rng.normal(size=(B // 4, task.d))
    base = rng.normal(size=(B - B // 4, task.d))
    tilted = rng.random(len(base)) >= 0.10
    assert_allclose(task.Z[tilted], base[tilted] * (1 + coeff * np.abs(base[tilted])))
    assert_array_equal(task.Z[~tilted], base[~tilted])
    # Recover the preimage by Newton iteration independently of the closed form.
    X = task.Z.copy()
    for _ in range(12):
        X -= (X * (1 + coeff * np.abs(X)) - task.Z) / (1 + 2 * coeff * np.abs(X))
    assert_allclose(X[tilted], base[tilted], atol=1e-13)
    jac = (1 + 2 * coeff * np.abs(X)).prod(axis=1)
    density = norm.pdf(task.Z).prod(axis=1)
    W = density / (0.1 * density + 0.9 * norm.pdf(X).prod(axis=1) / jac)
    assert out.extra["mean_weight"] == pytest.approx(W.mean(), abs=1e-13)
    assert out.p_raw == pytest.approx(np.mean(W * (task.Z[:, 0] > task.gamma)), abs=1e-13)
    zero = task.Z[:, 0] <= 0
    assert out.extra["proposal_frac_zero"] == zero.mean()
    assert out.extra["target_frac_zero_is"] == pytest.approx(np.mean(W * zero), abs=1e-13)
    assert not np.isclose(out.extra["proposal_frac_zero"], out.extra["target_frac_zero_is"])


def test_matched_information_ce_gaussian_and_pilot_threshold():
    task = GaussianTask(2, d=3)
    Z = np.array([[2., 3., 5.], [4., 5., 2.], [0., 0., 7.]])
    w = np.array([1., 3., 2.])
    Y = Z @ task.U
    mu = np.average(Y, weights=w, axis=0)
    cov = np.cov(Y, aweights=w, rowvar=False, ddof=0)
    values, axes = np.linalg.eigh(cov)
    assert values[0] < 1 < values[1]
    for h_min in [3, 25]:
        out = core.archive_projected_ce_is(task, 256, np.random.default_rng(5), task.U, Z,
                                           archive_weights=w, h_min=h_min)
        assert_allclose(out.extra["mu_ce"], mu)
        assert_allclose(out.extra["Sigma_ce"], axes @ np.diag(np.maximum(values, 1)) @ axes.T)
        assert out.abstained == (out.extra["H"] < h_min)
    assert out.abstained and out.ess == 232


@pytest.mark.parametrize("method,n1", [("cold_full_ce_is", 64), ("cold_projected_ce_is", 85),
                                      ("deo_murthy_ssis_published", 24),
                                      ("deo_murthy_ssis", 64), ("zerosim_proxy_best_is", 64)])
def test_zero_loss_pilots_are_charged_and_discarded(method, n1):
    class EmptyTask(GaussianTask):
        def evaluate(self, Z):
            self.calls.append(len(Z))
            return np.zeros(len(Z))

    task = EmptyTask()
    out = getattr(core, method)(task, 256, np.random.default_rng(19))
    assert task.calls == [n1, 256 - n1]
    if method == "deo_murthy_ssis_published":
        assert out.extra["r_beta"] == 1.0
    assert out.abstained and out.ess == 256 - n1
    assert out.p_raw == out.p_cv == out.cvar_99 == out.cvar_upper == 0
    assert out.extra["frac_zero"] == out.extra["mean_weight"] == 1
    assert out.extra["tail_underfilled"] is True
    assert out.extra["eff_tail_obs"] == out.extra["pos_loss_max_weight"] == 0


def test_empty_archive_fallbacks_and_no_pilot_arm_masses():
    task = GaussianTask(2)
    U, modes, b = task.proposal()
    empty = np.empty((0, task.d))
    for fn, args in [
        (core.archive_projected_ce_is, (U, empty)),
        (core.axis_aligned_archive_dis_tuned_rank, (empty,)),
        (core.unimodal_archive_dis_single, (U, empty)),
        (core.unimodal_archive_dis_antipodal, (U, empty)),
    ]:
        task.calls.clear()
        out = fn(task, 128, np.random.default_rng(7), *args)
        assert out.abstained and out.ess == 112
        assert task.calls == [16, 112]
    for fn, expected in [(core.rot_static_dis_nopilot, b),
                         (core.as_dis_sym0_nopilot, np.r_[b, b] / 2)]:
        task.calls.clear()
        out = fn(task, 128, np.random.default_rng(7), U, modes, b)
        assert_array_equal(out.extra["proposal_weights"], expected)
        assert task.calls == [128] and not out.abstained
