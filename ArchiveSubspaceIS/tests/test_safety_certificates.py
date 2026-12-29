"""Finite-sample Theorem 5 bounds and conditional pilot replay checks."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import archive_subspace_is as core
from archive_subspace_is import safety_certificates as safety
from archive_subspace_is.benchmarks import make_kf49_suite, make_supply80_suite
from archive_subspace_is.benchmarks.ieee_corrective_opf import IEEEExactNull


@pytest.fixture(scope="module")
def certificate():
    return core.certify_all_27_exact_nulls()


def test_exact_null_certificate_and_phase1_counterexamples(certificate):
    assert json.loads(json.dumps(certificate, allow_nan=False)) == certificate
    assert core.certify_all_27_exact_nulls({"512": 4, "256": 4, "128": 3}) == certificate
    assert certificate["h_schedule"] == [3, 4, 4]
    assert certificate["all_27_below_1_25"] and certificate["n_passed"] == 27
    assert len(certificate["cells"]) == 27
    assert {(c["domain"], c["p"], c["B"]) for c in certificate["cells"]} == {
        (domain, p, B) for domain in ("ieee118", "kf49", "supply80")
        for p in (0.005, 0.01, 0.02) for B in (128, 256, 512)
    }
    maxima = certificate["maxima"]
    assert maxima["cvar_99_upper"] == pytest.approx(1.229714637792077)
    assert maxima["p_raw_upper"] < 1.182
    assert maxima["p_cv_upper"] < 1.183
    assert maxima["activation_upper"] < 0.00369

    old = core.certify_all_27_exact_nulls(h_schedule=(3, 3, 3))
    assert not old["all_27_below_1_25"] and old["n_failed"] == 4
    assert old["maxima"]["cvar_99_upper"] == pytest.approx(2.0711220024038224)
    assert {(c["domain"], c["p"], c["B"]) for c in old["cells"] if not c["passed"]} == {
        (domain, 0.02, B) for domain in ("ieee118", "supply80") for B in (256, 512)
    }


def test_numerical_allowances_are_applied_in_both_directions(certificate):
    for cell in certificate["cells"]:
        e = cell["errors"]
        err, tail = e["quadrature_error"], e["outer_tail_bound"]
        beta = cell["activation_upper"]
        assert beta >= cell["activation_probability"]
        if cell["domain"] == "kf49":
            assert 0 < tail < 2e-5
            assert 0 < e["inner_refinement_delta"] + e["outer_refinement_delta"] <= err/10
            assert 0 < e["grid_error"] <= err
            assert e["p_range"][0] <= cell["p"] <= e["p_range"][1]
            assert e["cvar_range"][0] <= cell["C"] <= e["cvar_range"][1]
        elif cell["domain"] == "supply80":
            assert e["orders"] == [64, 128]
            assert e["pmf_tolerance"] >= 1e-8 + e["pmf_refinement_delta"]
            assert err >= max(e["nominal_error"], e["active_error"]) > 0
        else:
            assert err == tail == 0
        numerator = (1 - beta)*(cell["M_n"] + err) + beta*(cell["A"] + err) + tail
        denominator = cell["M_B"] - err - tail
        assert denominator > 0
        assert cell["cvar_99_upper"] == pytest.approx(numerator/denominator, abs=1e-13)
        assert cell["p_raw_upper"] >= cell["p_raw_model_bound"]
        assert cell["p_cv_upper"] >= cell["p_cv_model_bound"]


def test_ru_moment_identity_against_exhaustive_bernoulli_loss():
    # For a Bernoulli loss the fitted nominal estimator is min(1,K/(nt)).
    p = 0.02
    loss = np.array([0., 1.])
    C, grid = safety._discrete_grid(loss, np.array([1 - p, p]))
    assert C == 1.
    for n in (32, 100, 128, 256, 512):
        k = np.arange(n + 1)
        estimates = np.minimum(1, k / (n*0.01))
        truth = binom.pmf(k, n, p) @ (estimates - C)**2
        assert safety._risks([n], grid, C)[n] == pytest.approx(truth, abs=2e-14)


@pytest.mark.parametrize("p", [0.005, 0.01, 0.02])
def test_exact_probability_bounds(p):
    beta, raw, cv = core.probability_bounds(p, 256, 24, 4)
    assert core.probability_bounds(p, 256, None, 4) == (beta, raw, cv)
    assert beta == pytest.approx(binom.pmf(np.arange(4, 25), 24, p).sum())
    assert raw == pytest.approx(256/232 * (1 + 9*beta/(1 - p)))
    assert cv == pytest.approx(256/232 * (1 + 9*beta*(1 + 2*p/(1 - p))))
    assert core.probability_bounds(p, 256, 24, 4, alpha=1)[1:] == (256/232, 256/232)


@pytest.mark.parametrize("domain", ["ieee118", "kf49", "supply80"])
def test_stratified_replay_uses_actual_task_and_conserves_all_mass(domain, monkeypatch):
    U = np.eye({"ieee118": 99, "kf49": 49, "supply80": 80}[domain], 2)
    if domain == "ieee118":
        task = IEEEExactNull("test", 0.02, U, np.eye(99)[2:4], U)
    else:
        options = dict(n_archive=0, n_targets=0, archive_basis=U)
        suite = (make_kf49_suite(**options, use_fixture=True) if domain == "kf49"
                 else make_supply80_suite(**options))
        task = suite.exact_null_tasks[-1]

    calls = []
    evaluate = type(task).evaluate

    def counted(self, Z):
        calls.append(len(Z))
        return evaluate(self, Z)

    monkeypatch.setattr(type(task), "evaluate", counted)
    result = core.run_stratified_null_verification(
        task, 256, np.random.default_rng(482), U, 3*np.eye(2), [0.3, 0.7],
        k_values=(3, 4, 5, 6), replays_per_k=12, sign_rule="G_C_adapt", alpha_rule="adaptive_h",
    )
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert calls == [232] * 36
    assert result["simulator_calls"] == sum(calls)
    assert result["orthogonality_frob"] <= 1e-10
    assert result["all_below_1_25"] and result["within_analytical_bounds"]
    fallback, rows, rem = result["fallback"], result["strata"], result["remainder"]
    assert [(s["k"], s["alpha_eff"]) for s in rows] == [(4, .25), (5, .25), (6, .10)]
    assert fallback["mass"] == pytest.approx(binom.cdf(3, 24, .02))
    assert rem["mass"] == pytest.approx(binom.sf(6, 24, .02), rel=1e-12, abs=0)
    assert_allclose(fallback["mass"] + sum(s["mass"] for s in rows) + rem["mass"], 1)
    for s in rows:
        assert 0 <= s["tail_underfilled_rate"] <= 1
        assert 0 <= s["mean_pos_loss_max_weight"] <= s["pos_loss_max_weight"] <= 1/s["alpha_eff"]
        assert s["mass"] == pytest.approx(binom.pmf(s["k"], 24, .02))
    for metric in ("p_raw", "p_cv", "cvar_99"):
        risk = fallback["mass"] * fallback["mse"][metric]
        risk += sum(s["mass"] * s["mse"][metric] for s in rows)
        risk += rem["mass"] * rem["mse_upper"][metric]
        assert result["ratios"][metric] == pytest.approx(risk / result["nominal_mse"][metric])


def test_conditional_pilot_uses_probe_exposures_and_covers_skipped_counts():
    U = np.eye(99, 2)
    task = IEEEExactNull("test", .01, U, np.eye(99)[2:4], U)
    b = np.array([.2, .8])
    modes = 2*np.eye(2)
    result = core.run_stratified_null_verification(
        task, 128, np.random.default_rng(913), U, modes, b, n0=9, h_min=3,
        k_values=(3, 5), replays_per_k=1, alpha=.2, sign_rule="G_C_sqrt",
    )
    assert result["remainder"]["skipped_mass"] == pytest.approx(binom.pmf(4, 9, .01))
    assert result["remainder"]["tail_mass"] == pytest.approx(binom.sf(5, 9, .01))
    # Reconstruct the odd pilot by hand. The higher-mass pair probes first.
    rng = np.random.default_rng(913)
    arms = np.array([1, 3, 0, 2]*2 + [1 + 2*rng.integers(2)])
    hits = np.bincount(arms[rng.choice(9, 3, replace=False)], minlength=4)
    counts = np.bincount(arms, minlength=4)
    pi = core.pilot_arm_weights(hits[:2], hits[2:], counts[:2], counts[2:], b, "G_C_sqrt")
    Z, W = core.draw_subspace_mixture(U, np.vstack((modes, -modes)), pi, 119, rng, alpha=.2)
    losses = task.evaluate(Z)
    mse = result["strata"][0]["mse"]
    assert mse["p_raw"] == pytest.approx((np.mean(W*(losses > 0)) - .01)**2)
    assert mse["p_cv"] == pytest.approx((core.crossfit_prob_cv(losses > 0, W) - .01)**2)
    assert mse["cvar_99"] == pytest.approx((core.weighted_ru_cvar(losses, W) - 120)**2)


def test_replay_rejects_empirical_shift_and_nonorthogonal_fit():
    U = np.eye(80, 2)
    suite = make_supply80_suite(n_archive=0, n_targets=0, archive_basis=U)
    null = suite.exact_null_tasks[0]
    rng = np.random.default_rng(42)
    with pytest.raises(ValueError, match="exact-null"):
        core.run_stratified_null_verification(suite.shift_tasks[0], 128, rng, U, np.eye(2), [.5, .5])
    with pytest.raises(ValueError, match="orthogonal"):
        core.run_stratified_null_verification(null, 128, rng, np.eye(80)[:, 2:4], np.eye(2), [.5, .5])


def test_rank_zero_and_zero_pilot_use_only_the_nominal_stratum():
    U = np.eye(49, 1)
    task = make_kf49_suite(n_archive=0, n_targets=0, archive_basis=U,
                           use_fixture=True).exact_null_tasks[0]
    rng = np.random.default_rng(22)
    result = core.run_stratified_null_verification(task, 64, rng, U[:, :0], [], [], n0=0)
    assert result["fallback"]["mass"] == 1
    assert result["remainder"]["mass"] == 0
    assert result["strata"] == [] and result["simulator_calls"] == 0
    assert result["ratios"] == dict(p_raw=1., p_cv=1., cvar_99=1.)
