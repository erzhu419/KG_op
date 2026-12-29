"""Development-only physics, leakage and interface checks for the three benchmarks."""

import hashlib
import sys
from contextlib import nullcontext
from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.optimize import linprog
from scipy.special import ndtr

# The benchmark worktree can be tested before the package is installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from archive_subspace_is.baselines import omc_structural_trigger_is
from archive_subspace_is.benchmarks import (
    TaskSpec,
    make_ieee118_suite,
    make_kf49_suite,
    make_supply80_suite,
    verify_zero_local_gradient,
)
from archive_subspace_is.benchmarks import ieee_corrective_opf as grid_model
from archive_subspace_is.benchmarks import kf49_nonlinear as books
from archive_subspace_is.benchmarks import supply_recourse as recourse
from archive_subspace_is.benchmarks.ieee_corrective_opf import (
    CASE57_SHA256,
    CASE118_PATH,
    CASE118_SHA256,
    load_pglib_case,
)
from archive_subspace_is.benchmarks.kf49_nonlinear import KF49_SHA256, load_kf49
from archive_subspace_is.benchmarks.supply_recourse import unmet_fraction


@pytest.fixture(scope="module")
def ieee():
    return make_ieee118_suite()


@pytest.fixture(scope="module")
def kf():
    return make_kf49_suite()


@pytest.fixture(scope="module")
def supply():
    return make_supply80_suite()


def _cvar99(matrix):
    n = len(matrix) // 100
    return np.partition(matrix, -n, axis=0)[-n:].mean(axis=0)


def _relative_gap(matrix):
    best, second = np.sort(_cvar99(matrix))[:2]
    return (second - best) / best


def test_sealed_requests_fail_before_reading(monkeypatch):
    def forbidden(*args):
        pytest.fail("A sealed request reached the file reader")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    for override in (False, True):
        with pytest.raises(PermissionError):
            load_pglib_case("pglib_opf_CASE300_ieee.m", allow_sealed_confirmation=override)
        with pytest.raises(PermissionError):
            load_kf49(end_date="20110101", allow_sealed_confirmation=override)
    with pytest.raises(PermissionError):
        load_kf49(allow_sealed_confirmation=True, use_fixture=True)
    with pytest.raises(PermissionError):
        load_pglib_case(CASE118_PATH, allow_sealed_confirmation=True)
    for dates in (
        {"start_date": "1998-12-31"},
        {"start_date": "2018-01-01"},
        {"end_date": "2025-12-31", "use_fixture": True},
    ):
        with pytest.raises(PermissionError):
            load_kf49(**dates)
    with pytest.raises(ValueError, match="start_date"):
        load_kf49(start_date="2009-01-02", end_date="2009-01-01")


def test_reject_corrupt_data_before_parsing(monkeypatch):
    # Invalid UTF-8 would fail immediately if the loader decoded untrusted data.
    monkeypatch.setattr(Path, "open", lambda *args: BytesIO(b"\xff"))
    for name in (CASE118_PATH, "renamed.m", "case57.m"):
        with pytest.raises(PermissionError, match="SHA-256"):
            load_pglib_case(name)
    monkeypatch.setattr(books, "_stream_sha256", lambda *args: "bad checksum")
    with pytest.raises(ValueError, match="SHA-256"):
        load_kf49()


def test_kf49_stream_stops_at_first_post_dev_key(monkeypatch):
    def rows():
        yield ("," + ",".join(books._INDUSTRIES) + "\n").encode()
        yield b"19981231,invalid\n"
        for _ in range(50):
            yield b"20010102" + b",1" * 49 + b"\n"
        # Simulate absence of the final business day in a synthetic stream.
        yield b"20110101,invalid\n"
        pytest.fail("Read past the first date outside the development split")

    class SyntheticZip:
        def open(self, name):
            return nullcontext(rows())

    monkeypatch.setattr(books, "ZipFile", lambda _: nullcontext(SyntheticZip()))
    daily = books._value_weighted(None, date(1999, 1, 1), date(2010, 12, 31))
    assert_array_equal(daily, np.full((50, 49), 0.01))


def test_case57_is_authenticated_but_cannot_replace_case118():
    path = CASE118_PATH.with_name("pglib_opf_case57_ieee.m")
    assert load_pglib_case(path).source_sha256 == CASE57_SHA256
    with pytest.raises(PermissionError, match="case118"):
        make_ieee118_suite(path=path)


def test_both_dispatch_solvers_limit_highs_to_one_thread(monkeypatch):
    variables = set()

    def checked_solver(cost, *args, **kwargs):
        assert kwargs["method"] == "highs" and kwargs["options"] == {"threads": 1}
        variables.add(len(cost))
        return linprog(cost, *args, **kwargs)

    monkeypatch.setattr(grid_model, "linprog", checked_solver)
    make_ieee118_suite(n_archive=1, n_targets=0)
    overload = grid_model._peak_overloads(
        np.ones((1, 1)), np.ones(1), np.array([2.0]), np.array([2.0]),
        np.zeros((1, 1)), np.array([2.0]),
    )
    assert_allclose(overload, [1.0])
    assert variables == {19, 2}


def test_ieee_provenance_and_heat_kernel(ieee):
    grid = ieee.target_tasks[0].grid
    expected = "b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78"
    assert hashlib.sha256(CASE118_PATH.read_bytes()).hexdigest() == expected
    assert CASE118_SHA256 == grid.source_sha256 == expected
    assert (len(grid.bus), len(grid.active), len(grid.gen), len(grid.branch)) == (118, 99, 19, 186)
    assert_array_equal(grid.active, np.flatnonzero(grid.bus[:, 2] > 0))
    assert np.all((grid.gen[:, 7] > 0) & (grid.Pmax > 0))
    assert len(grid.gencost) == 19 and np.all(grid.gencost[:, 5] > 0)
    assert np.all(grid.rateA > 0)

    # Reconstruct the kernel independently by spectral calculus, without clipping.
    a = np.zeros((118, 118))
    i, j = grid.branch[:, :2].astype(int).T - 1
    a[i, j] = a[j, i] = 1
    degrees = a.sum(axis=1)
    laplacian = np.eye(118) - a / np.sqrt(np.outer(degrees, degrees))
    values, vectors = np.linalg.eigh(laplacian)
    H = (vectors * np.exp(-2.5 * values)) @ vectors.T
    H = H[np.ix_(grid.active, grid.active)]
    corr = H / np.sqrt(np.outer(H.diagonal(), H.diagonal()))
    assert_allclose(grid.Corr_heat, corr, atol=1e-14, rtol=1e-13)
    assert_allclose(grid.L_heat, np.linalg.cholesky(corr), atol=1e-14, rtol=1e-13)
    low = np.linalg.eigvalsh(grid.Corr_heat)[0]
    assert low > 0.01 and low == pytest.approx(0.04487199187926)
    assert (
        grid.corr_heat_sha256 == hashlib.sha256(grid.Corr_heat.astype("<f8").tobytes()).hexdigest()
    )


def test_ieee_dispatch_and_n_minus_two(ieee):
    for task in ieee.archive_tasks + ieee.target_tasks + ieee.shift_tasks:
        g = task.grid
        assert_allclose(task.pg0.sum(), task.Pd.sum(), atol=1e-8, rtol=0)
        assert np.all(task.pg0 >= g.Pmin - 1e-8)
        assert np.all(task.pg0 <= g.Pmax + 1e-8)
        assert np.all(np.abs(task.flow0) <= 0.92 * g.rateA + 1e-8)
        i, j = g.branch[:, :2].astype(int).T - 1
        incidence = np.eye(118)[i] - np.eye(118)[j]
        assert_allclose(incidence.T @ task.flow0, g.Cg @ task.pg0 - task.Pd, atol=1e-8)
        assert verify_zero_local_gradient(task) == 0
        assert not task.is_exact_null
        if task.shift_kind == "aligned":
            assert ndtr(-task.omc_halfspaces()[1]).sum() > 0.8
    for base, shifted in zip(ieee.target_tasks, ieee.shift_tasks, strict=True):
        assert shifted.shift_kind == "empirical_shift"
        assert_array_equal(base.Pd, shifted.Pd)
        assert_array_equal(base.cost, shifted.cost)
        assert len(shifted.grid.branch) == 184
        removed = set(map(tuple, base.grid.branch[:, :2])) - set(
            map(tuple, shifted.grid.branch[:, :2])
        )
        assert removed == {(8, 30), (65, 68)}
        assert not np.allclose(shifted.pg0, base.pg0)


def _full_peak_overload(task, demand, policy):
    """Independent reference using every signed thermal constraint."""
    g = task.grid
    G = g.PTDF @ g.Cg
    load = g.PTDF @ demand
    A = np.c_[np.vstack((G, -G)), -np.tile(policy.ratings, 2)]
    rhs = np.r_[policy.ratings + load, policy.ratings - load]
    bounds = np.vstack((np.c_[policy.lower, policy.upper], [0.0, np.inf]))
    result = linprog(
        np.r_[np.zeros(19), 1.0],
        A,
        rhs,
        [np.r_[np.ones(19), 0.0]],
        [demand.sum()],
        bounds,
        method="highs",
        options={"threads": 1},
    )
    assert result.success
    return result.fun


def _full_corrective_lp(task, demand, policy):
    t = _full_peak_overload(task, demand, policy)
    return 0.0 if t <= 0.05 else 100.0 + 1000.0 * t


def _assert_severe_blackout_coverage(task, costs, triggered):
    assert task.omc_trigger_covers_severe_blackouts
    assert len(task.policies) == costs.shape[1] == 6
    severe = costs > np.array([p.cost for p in task.policies])
    assert severe.any(axis=0).all()
    assert not severe[~triggered].any()


def test_ieee_agc_trigger_and_corrective_dispatch(ieee):
    task = ieee.target_tasks[0]
    grid = task.grid
    Z = np.random.default_rng(44).standard_normal((10_000, task.d))
    U, b = task.omc_halfspaces()
    assert U.shape == (len(b), 99) and len(b) >= 374
    delta = 0.20 * task.Pd[grid.active] * (Z @ grid.L_heat.T)
    demand = np.tile(task.Pd, (len(Z), 1))
    demand[:, grid.active] += delta
    agc = task.pg0 + delta.sum(axis=1)[:, None] * grid.Pmax / grid.Pmax.sum()
    raw = (agc @ grid.Cg.T - demand) @ grid.PTDF.T
    triggers = np.column_stack((raw > grid.rateA, -raw > grid.rateA))
    assert_array_equal(Z @ U[:372].T > b[:372], triggers)
    called = triggers.any(axis=1)
    assert 0.60 < called.mean() < 0.80
    costs = task.evaluate_policies(Z)
    loss = costs[:, 0]
    _assert_severe_blackout_coverage(task, costs, (Z @ U.T > b).any(axis=1))
    assert 0.004 <= (loss > 0).mean() <= 0.015
    assert np.all(loss[loss > 0] > 100.0)

    nominal = task.policies[0]
    assert_allclose(nominal.lower, np.maximum(grid.Pmin, task.pg0 - 0.26 * grid.Pmax))
    assert_allclose(nominal.upper, np.minimum(grid.Pmax, task.pg0 + 0.26 * grid.Pmax))
    feasible = (demand.sum(axis=1) >= nominal.lower.sum()) & (
        demand.sum(axis=1) <= nominal.upper.sum()
    )
    assert_array_equal((Z @ U[-2:].T > b[-2:]).any(axis=1), ~feasible)
    assert np.all(loss[feasible & (loss > 0)] > 150.0)
    failures = np.flatnonzero(called & feasible & (loss > 0))[:5]
    successes = np.flatnonzero(called & feasible & (loss == 0))[:5]
    assert len(failures) == len(successes) == 5
    for i in np.r_[failures, successes]:
        for j, policy in enumerate(task.policies):
            expected = policy.cost + _full_corrective_lp(task, demand[i], policy)
            assert costs[i, j] == pytest.approx(expected, abs=1e-6)
    assert task.evaluate(np.full((1, 99), 5.0))[0] > 150.0
    assert _cvar99(costs).argmin() != _cvar99(ieee.target_tasks[2].evaluate_policies(Z)).argmin()
    close = make_ieee118_suite(n_archive=1, n_targets=1, near_tie=True).target_tasks[0]
    assert _relative_gap(close.evaluate_policies(Z)) < 0.05 < _relative_gap(costs)


def test_ieee_off_agc_infeasible_balance_and_severe_thermal_cover():
    task = make_ieee118_suite(seed=2027, n_archive=0, n_targets=1).target_tasks[0]
    policies = task.policies
    # Keep AGC inside 99% of every rating while crossing each aggregate
    # limit or nearly exhausting upward reserves on a stressed line.
    upper = policies[0].upper
    drift = task._G @ (upper - task.pg0) - task._agc_flow * (upper.sum() - task.Pd.sum())
    hot = np.argmax(np.abs(drift) / task.grid.rateA)
    cap = 0.99 * task.grid.rateA
    totals = [min(p.lower.sum() for p in policies) - 4,
              max(p.upper.sum() for p in policies) + 4,
              upper.sum() - 1, upper.sum() + 1]
    draws = []
    for total in totals:
        probe = linprog(
            -np.sign(drift[hot]) * task.flow_slope[hot],
            np.vstack((task.flow_slope, -task.flow_slope)),
            np.r_[cap - task.flow0, cap + task.flow0],
            task._shock.sum(axis=0, keepdims=True), [total - task.Pd.sum()],
            bounds=(None, None), method="highs", options={"threads": 1},
        )
        assert probe.success
        draws.append(probe.x)
    Z = np.stack(draws)
    assert np.all(np.abs(task.flow0 + Z @ task.flow_slope.T) < task.grid.rateA)
    assert task.omc_trigger_covers_aggregate_bounds
    U, b = task.omc_halfspaces()
    triggered = Z @ U.T > b
    assert_array_equal(triggered[:, -2:], [[0, 1], [1, 0], [0, 0], [1, 0]])
    assert triggered[2, 372:-2].any()
    costs = task.evaluate_policies(Z)
    _assert_severe_blackout_coverage(task, costs, triggered.any(axis=1))
    assert_allclose(task.evaluate(Z), costs[:, 0])
    demands = np.tile(task.Pd, (len(Z), 1))
    demands[:, task.grid.active] += Z @ task._shock.T
    for j, policy in enumerate(policies):
        for i, total in enumerate(totals):
            shed = max(0, total - policy.upper.sum(), policy.lower.sum() - total)
            loss = 100 + 20 * shed if shed else _full_corrective_lp(task, demands[i], policy)
            assert loss > 0
            assert costs[i, j] == pytest.approx(policy.cost + loss, abs=1e-6)


def test_ieee_mild_overload_outside_omc_union_pays_only_premiums():
    task = make_ieee118_suite(seed=2027, n_archive=0, n_targets=1).target_tasks[0]
    assert task.sev_thresh == 0.05
    assert not task.omc_trigger_covers_all_thermal_infeasibilities
    U, b = task.omc_halfspaces()
    # Stress the first 77-80 circuit in reverse near the lower ramp limit.
    # Stay strictly outside the trigger union with positive demand at each load.
    line = np.flatnonzero((task.grid.branch[:, :2] == [77, 80]).all(axis=1))[0]
    change = 0.999 * (task.policies[0].lower.sum() - task.Pd.sum())
    probe = linprog(
        task.flow_slope[line],
        np.vstack((U, -task._shock)), np.r_[b - 1e-4, task.Pd[task.grid.active] - 0.5],
        task._shock.sum(axis=0, keepdims=True), [change],
        bounds=(None, None), method="highs", options={"threads": 1},
    )
    assert probe.success and (U @ probe.x < b).all()
    demand = task.Pd.copy()
    demand[task.grid.active] += task._shock @ probe.x
    assert (demand[task.grid.active] > 0).all()
    for policy in task.policies:
        assert 0 < _full_peak_overload(task, demand, policy) <= task.sev_thresh
    assert_array_equal(task.evaluate_policies(probe.x[None])[0], [p.cost for p in task.policies])


def test_ieee_thermal_severity_threshold_is_strict(ieee, monkeypatch):
    task = ieee.target_tasks[0]
    above = np.nextafter(0.05, np.inf)
    monkeypatch.setattr(grid_model, "_peak_overloads", lambda *args: np.array([0.05, above]))
    assert_array_equal(task.evaluate(np.zeros((2, task.d))), [0.0, 100.0 + 1000.0 * above])


def test_ieee_defensive_omc_has_full_support(ieee, monkeypatch):
    task = ieee.target_tasks[0]
    U, b = task.omc_halfspaces()
    evaluate = task.evaluate
    draws = []

    def record(Z):
        draws.append(Z)
        return evaluate(Z)

    monkeypatch.setattr(task, "evaluate", record)
    alpha = task.omc_defensive_alpha
    assert alpha == 0.10
    result = omc_structural_trigger_is(task, 512, np.random.default_rng(44), defensive_alpha=alpha)
    counts = (draws[0] @ U.T > b).sum(axis=1)
    assert counts.min() == 0 < counts.max()
    # q/phi is bounded below by alpha, with equality everywhere outside the union.
    weights = 1 / (alpha + (1 - alpha) * counts / ndtr(-b).sum())
    assert result.extra["mean_weight"] == pytest.approx(weights.mean())
    assert result.extra["max_weight"] == pytest.approx(1 / alpha)


def test_ieee_off_trigger_balanced_witness_needs_no_lp(ieee, monkeypatch):
    task = ieee.target_tasks[0]
    Z = np.random.default_rng(18).normal(0, 0.05, (256, task.d))
    assert np.all(np.abs(task.flow0 + Z @ task.flow_slope.T) < task.grid.rateA)

    def unexpected_lp(*args, **kwargs):
        pytest.fail("A feasible batch needed a corrective LP")

    monkeypatch.setattr(grid_model, "linprog", unexpected_lp)
    assert_array_equal(task.evaluate(Z), np.zeros(len(Z)))
    expected = np.tile([p.cost for p in task.policies], (len(Z), 1))
    assert_array_equal(task.evaluate_policies(Z), expected)


def test_ieee_cost_sweep_and_fitted_archive_basis(ieee):
    Q = np.linalg.qr(np.random.default_rng(33).normal(size=(99, 6)))[0]
    low = make_ieee118_suite(n_archive=1, n_targets=1, cost_sd=0, archive_basis=Q, near_tie=True)
    day = low.target_tasks[0]
    assert_array_equal(day.cost, day.grid.gencost[:, 5])
    assert_array_equal(day.Pd, ieee.target_tasks[0].Pd)
    assert day.policies[-1].cost - day.policies[-2].cost < 0.2
    assert [task.p_null for task in low.exact_null_tasks] == [0.005, 0.010, 0.020]
    for task in low.exact_null_tasks + ieee.exact_null_tasks:
        assert_allclose(task.archive_basis.T @ task.V_adv.T, 0, atol=1e-14)
        assert_allclose(task.V_adv @ task.V_adv.T, np.eye(2), atol=1e-14)
    assert_allclose(Q.T @ low.exact_null_tasks[0].V_adv.T, 0, atol=1e-14)


def test_kf49_official_unpermuted_covariance(kf):
    data = kf.target_tasks[0].data
    assert (
        data.sha256
        == KF49_SHA256
        == "40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353"
    )
    assert data.returns.shape == (3019, 49)
    assert data.industries[:4] == ("Agric", "Food", "Soda", "Beer")
    assert data.industries[-4:] == ("Insur", "RlEst", "Fin", "Other")
    assert not np.isclose(data.returns, -0.9999).any()
    covariance = np.cov(data.returns, rowvar=False)
    assert_allclose(data.covariance, covariance, rtol=1e-13)
    assert_allclose(data.L_std, np.linalg.cholesky(covariance), atol=1e-15)
    density = np.abs(data.V_true).sum(axis=1) / np.linalg.norm(data.V_true, axis=1)
    assert np.all((4.2 <= density) & (density <= 5.1))
    assert np.linalg.norm(data.V_true @ data.V_adv.T) < 1e-14
    assert_allclose(data.V_adv @ data.V_adv.T, np.eye(4), atol=1e-14)
    assert [task.p_null for task in kf.exact_null_tasks] == [0.005, 0.010, 0.020]


def test_kf49_even_and_odd_events_are_disjoint_across_repeated_cycles():
    suite = make_kf49_suite(n_archive=24, n_targets=24, use_fixture=True)
    archive = {tuple(t.signs) for t in suite.archive_tasks}
    targets = {tuple(t.signs) for t in suite.target_tasks}
    assert len(archive) == len(targets) == 8 and archive.isdisjoint(targets)
    assert all(np.prod(s) == 1 for s in archive)
    assert all(np.prod(s) == -1 for s in targets)
    for tasks in (suite.archive_tasks, suite.target_tasks):
        for i in range(0, 24, 8):
            assert len({tuple(t.signs) for t in tasks[i:i + 8]}) == 8


def test_kf49_fixture_is_explicit_and_reproducible(monkeypatch):
    monkeypatch.setenv("KF49_DATA_DIR", str(Path(__file__).parent / "absent-test-data"))
    with pytest.raises(FileNotFoundError):
        load_kf49()
    a = load_kf49(use_fixture=True)
    assert a.sha256 is None
    assert_array_equal(a.L_std, load_kf49(use_fixture=True).L_std)


def test_kf49_public_pair_intersection_metadata(kf):
    for group in kf:
        for task in group:
            U, b = task.omc_halfspaces()
            assert isinstance(task.call_threshold, float)
            assert task.book_normals.shape == (4, task.d)
            assert task.book_signs.shape == (4,)
            assert np.isin(task.book_signs, [-1, 1]).all()
            assert_allclose(np.linalg.norm(task.book_normals, axis=1), 1.0, atol=1e-14)
            assert_array_equal(task.book_signs, task.signs)
            expected = task.V_true if task.shift_kind == "aligned" else task.V_adv
            assert_array_equal(task.book_normals, expected)
            assert_array_equal(task.trigger_normals, task.book_signs[:, None] * task.book_normals)
            assert_array_equal(task.trigger_thresholds, np.full(4, task.call_threshold))
            assert_array_equal(U, task.trigger_normals)
            assert_array_equal(b, task.trigger_thresholds)
            with pytest.raises(ValueError):
                task.book_signs[0] *= -1
            with pytest.raises(ValueError):
                task.book_normals[0, 0] = 0
            with pytest.raises(AttributeError):
                task.call_threshold = 0.0


def test_kf49_cross_margin_requires_both_triggers(kf):
    Z = np.random.default_rng(431).standard_normal((60_000, 49))
    winners = set()
    signs = {tuple(task.signs) for task in kf.target_tasks + kf.archive_tasks}
    assert {(1, 1, 1, 1), (-1, -1, -1, -1), (1, -1, 1, -1)} <= signs
    for task in kf.target_tasks:
        assert 0.5 <= task.scale <= 3.0
        U, b = task.omc_halfspaces()
        assert_allclose(U, task.signs[:, None] * task.V_true)
        assert_array_equal(b, np.full(4, 1.70))
        scores = Z @ U.T
        calls = (scores > 1.70).sum(axis=1)
        convex = np.maximum(scores - 1.20, 0.0) ** 2
        loss = task.evaluate(Z)
        assert_array_equal(loss > 0, (calls >= 2) & (convex.sum(axis=1) > 1.05))
        assert 0.005 <= np.mean(loss > 0) <= 0.014
        winners.add(_cvar99(task.evaluate_policies(Z)).argmin())
    assert len(winners) >= 2

    # A single large breach, two shallow calls, then two severe calls.
    probes = np.array([[4.0, 0, 0, 0], [1.8, 1.8, 0, 0], [2.0, 2.0, 0, 0]])
    assert_array_equal(task.evaluate(probes @ np.linalg.pinv(U.T)) > 0, [False, False, True])


def test_supply_cut_formula_against_independent_flow_lp():
    # Variables are the dedicated and bypass flows AA, AB, BA, BB.
    # Full connectivity downstream permits any unit of hub flow to serve
    # any of the four market demands up to their combined normalized total.
    constraints = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1]])
    rng = np.random.default_rng(502)
    capacities = rng.uniform(0.2, 0.9, (30, 4))
    bypass = rng.uniform(0.05, 0.10, 30)
    for row, limit, unmet in zip(
        capacities, bypass, unmet_fraction(capacities, bypass), strict=True
    ):
        result = linprog(
            -np.ones(4),
            constraints,
            np.r_[row, 1.0],
            bounds=[(0, 1), (0, limit), (0, limit), (0, 1)],
            method="highs",
            options={"threads": 1},
        )
        assert result.success
        assert unmet == pytest.approx(1 + result.fun, abs=1e-12)
    single = np.array([0.27, 0.77, 0.90, 0.90])
    paired = np.array([0.27, 0.77, 0.90, 0.40])
    assert_allclose(unmet_fraction(np.stack((single, paired)), 0.06), [0.0, 0.27])


def test_supply_mechanistic_correlation_and_disjoint_shifts(supply):
    task = supply.target_tasks[0]
    C = task.Corr_supply
    assert np.linalg.eigvalsh(C)[0] > 0
    assert_allclose(C.diagonal(), 1)
    assert_allclose(task.L_supply, np.linalg.cholesky(C), atol=1e-15)
    # Shared port, same region, same coast, then opposite coast.
    assert C[0, 40] > C[0, 1] > C[0, 2] > C[0, 10] == 0
    U, b = task.omc_halfspaces()
    assert ndtr(-b).sum() > 1.0
    assert np.all((np.abs(U) > 1e-10).sum(axis=1) > 20)
    for other in supply.shift_tasks + supply.exact_null_tasks:
        shifted, _ = other.omc_halfspaces()
        assert_array_equal(U @ shifted.T, np.zeros((20, 20)))
        assert not (np.any(U, axis=0) & np.any(shifted, axis=0)).any()


def test_supply_multicorridor_shutdown_and_reserve_gap(supply):
    Z = np.random.default_rng(431).standard_normal((100_000, 80))
    close = make_supply80_suite(n_archive=1, n_targets=2, near_tie=True)
    winners = set()
    for task, near in zip(supply.target_tasks[:2], close.target_tasks[:2], strict=True):
        U, b = task.omc_halfspaces()
        triggered = (Z @ U.T > b).reshape(-1, 5, 4)
        failure = task.evaluate(Z) > 0
        assert 0.005 <= failure.mean() <= 0.015
        assert np.all(triggered[failure].sum(axis=2).max(axis=1) >= 2)
        assert (triggered.sum(axis=(1, 2)) == 1).any()
        assert_array_equal(failure, near.evaluate(Z) > 0)
        costs = task.evaluate_policies(Z)
        assert _relative_gap(costs) >= 0.05
        assert _relative_gap(near.evaluate_policies(Z)) < 0.05
        winners.add(_cvar99(costs).argmin())
    assert len(winners) == 2


@pytest.mark.parametrize(
    "factory, d, cvar",
    [
        (make_ieee118_suite, 99, [60.0, 120.0, 120.0 + 20.0 * np.log(2.0)]),
        # Independent quadrature with orders 48 (books) and 96 (coastal counts).
        (make_kf49_suite, 49, [1.042139402764337, 2.333669663354911, 3.873088631181874]),
        (make_supply80_suite, 80, [4.112163285990238, 8.338100940816572, 9.026663472970716]),
    ],
)
def test_fitted_nulls_preserve_calibrated_law_and_ignore_all_archive_scores(factory, d, cvar):
    rng = np.random.default_rng(d)
    Q = np.linalg.qr(rng.normal(size=(d, 8)))[0]
    suite = factory(n_archive=1, n_targets=1, archive_basis=Q)
    reference = factory(n_archive=1, n_targets=1)
    assert [task.p_null for task in suite.exact_null_tasks] == [0.005, 0.010, 0.020]
    Z = rng.normal(size=(4000, d))
    tilted = Z + 5 * rng.normal(size=(len(Z), Q.shape[1])) @ Q.T
    for task, base, expected in zip(suite.exact_null_tasks, reference.exact_null_tasks, cvar, strict=True):
        D, b = task.omc_halfspaces()
        old, old_b = base.omc_halfspaces()
        assert np.linalg.norm(D @ Q) < 1e-12
        # Gaussian score laws are identical, even conditional on Q.T @ Z.
        assert_allclose(D @ D.T, old @ old.T, atol=1e-13, rtol=0)
        assert_array_equal(b, old_b)
        if d == 49:
            calibrated = books._independent_probability(1.7 / b[0])
        elif d == 80:
            calibrated = recourse._closure_law(task.p_null)[1][1:].sum()
        else:
            calibrated = np.exp(-b[0]**2)
        assert calibrated == pytest.approx(task.p_null, abs=1e-13)
        loss = task.evaluate(Z)
        assert np.any(loss > 0)
        assert_allclose(task.evaluate(tilted), loss, atol=1e-11, rtol=0)
        truth = task.analytical_truth()
        assert truth["p_true"] == task.p_null
        assert truth["cvar_99_true"] == pytest.approx(expected, abs=1e-10)
    assert suite.shift_tasks
    for shifted, original in zip(suite.shift_tasks, reference.shift_tasks, strict=True):
        assert shifted.shift_kind == "empirical_shift" and not shifted.is_exact_null
        assert_array_equal(shifted.omc_halfspaces()[0], original.omc_halfspaces()[0])
    for bad in (2 * Q, np.eye(d), Q[:-1]):
        with pytest.raises(ValueError, match="orthonormal"):
            factory(n_archive=1, n_targets=1, archive_basis=bad)


@pytest.mark.parametrize("fixture, dimension", [("ieee", 99), ("kf", 49), ("supply", 80)])
def test_task_contract_and_null_probabilities(request, fixture, dimension):
    suite = request.getfixturevalue(fixture)
    assert len(suite.archive_tasks) == len(suite.target_tasks) == 12
    kinds = ("aligned", "aligned", "empirical_shift", "exact_null")
    tasks = [task for group in suite for task in group]
    assert len({task.task_id for task in tasks}) == len(tasks)
    rng = np.random.default_rng(718)
    Z = rng.standard_normal((128, dimension))
    for group, kind in zip(suite, kinds, strict=True):
        for task in group:
            assert isinstance(task, TaskSpec)
            assert task.domain and task.task_id and task.d == dimension
            assert task.gamma == 0.0 and task.shift_kind == kind
            assert task.is_exact_null is (kind == "exact_null")
        if not group:
            continue
        task = group[0]
        assert verify_zero_local_gradient(task) == 0
        for k in (0, 4, 8):
            Q = task.zerosim_proxy_subspace(k)
            assert Q.shape == (dimension, k)
            assert_allclose(Q.T @ Q, np.eye(k), atol=1e-12)
        with pytest.raises(ValueError):
            task.zerosim_proxy_subspace(dimension + 1)
        with pytest.raises(ValueError):
            task.evaluate(Z[:, :-1])
        loss = task.evaluate(Z)
        assert loss.shape == (len(Z),) and loss.dtype == np.float64
        assert np.all(np.isfinite(loss) & (loss >= 0))
        assert task.evaluate(Z[:0]).shape == (0,)
        U, b = task.omc_halfspaces()
        assert U.shape == (len(b), dimension)
        assert_allclose(np.linalg.norm(U, axis=1), 1, atol=1e-13, rtol=0)
        assert np.all((Z @ U.T > b).any(axis=1) | (loss <= task.gamma))
        costs = task.evaluate_policies(Z)
        if task.is_exact_null:
            assert costs is None
        else:
            assert costs.shape == (len(Z), 6) and costs.dtype == np.float64
            assert np.all(np.isfinite(costs) & (costs >= 0))
            assert_allclose(costs[::-1], task.evaluate_policies(Z[::-1]), atol=1e-7)

    # Independent controls have specified probabilities and a covering trigger union.
    draws = rng.standard_normal((80_000, dimension))
    for task in suite.exact_null_tasks:
        hit = task.evaluate(draws) > task.gamma
        U, b = task.omc_halfspaces()
        assert np.all((draws[hit] @ U.T > b).any(axis=1))
        se = np.sqrt(task.p_null * (1 - task.p_null) / len(draws))
        assert abs(hit.mean() - task.p_null) < 5 * se
