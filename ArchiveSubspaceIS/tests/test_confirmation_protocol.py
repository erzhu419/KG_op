"""Custody, development physics and end-to-end checks for the two-domain protocol."""

import json
import subprocess
import sys
from collections import Counter
from datetime import date, timedelta
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.special import expit

PROJECT = Path(__file__).resolve().parents[1]
RUNNER = PROJECT / "scripts" / "run_sealed_confirmation.py"
CASE57 = PROJECT / "data" / "pglib_opf_case57_ieee.m"
sys.path[:0] = [str(PROJECT / "src"), str(RUNNER.parent)]
import run_sealed_confirmation as runner
from archive_subspace_is.benchmarks import confirmation_domains as domains
from archive_subspace_is.benchmarks import ieee_corrective_opf as opf, kf49_nonlinear as books
from archive_subspace_is.benchmarks.ieee_corrective_opf import CASE57_SHA256


@pytest.fixture
def unlock_files(tmp_path):
    summary = tmp_path / "v22.json"
    predictor = tmp_path / "frozen_transfer_predictor_v22.json"
    summary.write_text(json.dumps({
        "config": {"protocol_version": "2.2"},
        "v2_2_promotion_scorecard": {"all_passed": True, "primary_arm": "focused_G_C_sqrt"},
    }))
    # Put features in a different order from the dev runner to test name-based lookup.
    predictor.write_text(json.dumps({
        "feature_names": ["max_sign_margin", "pilot_hit_rate", "k_wishart_over_d",
                          "top_eigenvalue_gap"],
        "means": [0.3, 0.25, 0.1, 1.0], "stds": [0.2, 0.3, 0.5, 4.0],
        "coef": [-0.3, 0.4, 0.8, -0.2], "intercept": 0.15, "threshold": 0.6,
    }))
    return summary, predictor


def test_unlock_requires_promotion_and_finite_predictor(unlock_files):
    summary, predictor = unlock_files
    original = json.loads(summary.read_text())
    card = original["v2_2_promotion_scorecard"]
    for bad_summary in (
        {}, dict(original, config={"protocol_version": "2.1"}),
        dict(original, v2_2_promotion_scorecard=dict(card, all_passed=1)),
        dict(original, v2_2_promotion_scorecard=dict(card, primary_arm="focused_G_C_adapt")),
    ):
        summary.write_text(json.dumps(bad_summary))
        with pytest.raises(PermissionError):
            domains.verify_confirmation_unlock(summary, predictor)

    summary.write_text(json.dumps(dict(protocol_version="2.2", v2_2_promotion_scorecard=card)))
    assert domains.verify_confirmation_unlock(summary, predictor)["verified"] is True
    frozen = json.loads(predictor.read_text())
    for change in (
        dict(feature_names=["x", "x", "z", "w"]), dict(means=[0.0] * 3),
        dict(stds=[1, 0, 1, 1]), dict(coef=[1, 2, 3, float("nan")]),
        dict(intercept=float("inf")), dict(threshold=None),
    ):
        predictor.write_text(json.dumps(dict(frozen, **change)))
        with pytest.raises(PermissionError):
            domains.verify_confirmation_unlock(summary, predictor)
    predictor.write_text("{")
    with pytest.raises(PermissionError):
        domains.verify_confirmation_unlock(summary, predictor)
    with pytest.raises(PermissionError):
        domains.verify_confirmation_unlock(summary, predictor.with_name("missing.json"))


def _forbidden_open(*args, **kwargs):
    pytest.fail("A rejected request reached file I/O")


def test_loaders_deny_access_before_open(monkeypatch, unlock_files):
    receipt = domains.verify_confirmation_unlock(*unlock_files)
    monkeypatch.setattr(Path, "open", _forbidden_open)
    monkeypatch.setattr("builtins.open", _forbidden_open)
    for path in (domains.CASE300_PATH, "CASE300/renamed.m"):
        with pytest.raises(PermissionError):
            domains.load_pglib_confirmation_case(path, dry_run_dev=True)
    for fake in (None, {"verified": True}, dict(receipt)):
        with pytest.raises(PermissionError):
            domains.load_pglib_confirmation_case(
                domains.CASE300_PATH, dry_run_dev=False, unlock_receipt=fake
            )
        with pytest.raises(PermissionError):
            domains.load_kf49_confirmation(dry_run_dev=False, unlock_receipt=fake)
    with pytest.raises(PermissionError):
        domains.load_kf49_confirmation(dry_run_dev=False, unlock_receipt=receipt, use_fixture=True)
    monkeypatch.setattr(domains, "_SEALED_WINDOW", (date(2012, 1, 1), date(2012, 1, 2)))
    with pytest.raises(PermissionError):
        domains.load_kf49_confirmation(dry_run_dev=False, unlock_receipt=receipt)


def test_gap_is_unconditionally_forbidden_even_after_unlock(unlock_files):
    assert domains.verify_confirmation_unlock(*unlock_files)["verified"] is True
    validate = domains._validate_confirmation_dates
    validate("1999-01-01", "20101231", True)
    validate("20180101", "2025-12-31", False)
    for dry_run in (True, False):
        day = date(2011, 1, 1)
        while day < date(2018, 1, 1):
            with pytest.raises(PermissionError):
                validate(day, day, dry_run)
            day += timedelta(days=1)
        for dates in (("20101231", "20180101"), ("2011-01-01", "20110101"),
                      ("20171231", "2018-01-01")):
            with pytest.raises(PermissionError):
                validate(*dates, dry_run)
    with pytest.raises(PermissionError):
        validate("20180101", "20251231", True)


def test_dev_grid_rejects_unauthenticated_bytes_before_parsing(tmp_path):
    case = tmp_path / "case57.m"
    case.write_bytes(b"\xff")
    with pytest.raises(PermissionError):
        domains.load_pglib_confirmation_case(case)


def test_case57_maintenance_dispatch_and_controls():
    grid = domains.load_pglib_confirmation_case(CASE57)
    assert grid.source_sha256 == CASE57_SHA256
    assert np.linalg.eigvalsh(grid.Corr_heat)[0] > 0.01
    outage = domains.topology_agnostic_maintenance(grid)
    assert len(outage.branch) == 78
    removed = set(map(tuple, grid.branch[:, :2])) - set(map(tuple, outage.branch[:, :2]))
    assert removed == {(3, 4), (22, 38)}
    basis = np.linalg.qr(np.random.default_rng(57).standard_normal((42, 5)))[0]
    suite = domains.make_opf_confirmation_suite(
        grid, seed=202901, domain_name="ieee57_dryrun", archive_basis=basis
    )
    assert len(suite.archive_tasks) == len(suite.target_tasks) == len(suite.shift_tasks) == 12
    assert len(suite.near_tie_tasks) == 2
    np.testing.assert_array_equal(suite.shift_tasks[0].grid.branch, outage.branch)
    for task in suite.archive_tasks + suite.target_tasks + suite.shift_tasks:
        assert isinstance(task, domains.GeneralOPFTask)
        assert task.domain == "ieee57_dryrun" and task.d == 42 and not task.is_exact_null
        assert task.pg0.sum() == pytest.approx(task.Pd.sum())
        assert np.all(abs(task.flow0) <= 0.92 * task.grid.rateA + 1e-8)
        assert [np.sum(p.ratings > task.grid.rateA) for p in task.policies] == [0, 1, 1, 2, 3, 5]

    task = suite.target_tasks[0]
    order = np.argsort(-abs(task._G).max(axis=0), kind="stable")
    for policy, n_gen, extra in zip(task.policies, (0, 1, 1, 2, 3, 4),
                                    (0.0, 0.05, 0.10, 0.08, 0.10, 0.10), strict=True):
        ramp = 0.26 * grid.Pmax
        ramp[order[:n_gen]] *= 1 + extra
        np.testing.assert_allclose(policy.lower, np.maximum(grid.Pmin, task.pg0 - ramp))
        np.testing.assert_allclose(policy.upper, np.minimum(grid.Pmax, task.pg0 + ramp))
    Z = np.random.default_rng(4).standard_normal((1024, task.d))
    costs = task.evaluate_policies(Z)
    assert costs.shape == (len(Z), 6)
    np.testing.assert_allclose(task.evaluate(Z), costs[:, 0])
    normals, bounds = task.omc_halfspaces()
    assert normals.shape == (len(bounds), 42) and np.isfinite(bounds).all()
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
    covered = (Z @ normals.T > bounds).any(axis=1)
    assert not (costs[~covered] > [p.cost for p in task.policies]).any()
    assert task.zerosim_proxy_subspace(4).shape == (42, 4)

    # Independently solve a severe but aggregate-feasible row with every thermal constraint.
    base = task.policies[0]
    totals = task.Pd.sum() + Z @ task._shock.sum(axis=0)
    feasible = (base.lower.sum() < totals) & (totals < base.upper.sum())
    row = np.flatnonzero(feasible & (costs[:, 0] > 0))[0]
    demand = task.Pd.copy()
    demand[grid.active] += task._shock @ Z[row]
    load = grid.PTDF @ demand
    G = grid.PTDF @ grid.Cg
    result = linprog(
        np.r_[np.zeros(len(grid.gen)), 1.0],
        np.c_[np.vstack((G, -G)), -np.tile(grid.rateA, 2)],
        np.r_[grid.rateA + load, grid.rateA - load],
        [np.r_[np.ones(len(grid.gen)), 0.0]], [demand.sum()],
        bounds=np.vstack((np.c_[base.lower, base.upper], [0.0, np.inf])),
        method="highs", options={"threads": 1},
    )
    assert result.success and result.fun > 0.05
    assert costs[row, 0] == pytest.approx(100 + 1000 * result.fun)
    assert [null.p_null for null in suite.exact_null_tasks] == [0.005, 0.010, 0.020]
    for null in suite.exact_null_tasks:
        assert isinstance(null, domains.GeneralOPFNullTask)
        assert null.d == 42 and null.is_exact_null
        np.testing.assert_allclose(null.V_adv @ basis, 0, atol=1e-12)
        np.testing.assert_allclose(null.V_adv @ null.V_adv.T, np.eye(2), atol=1e-12)


def test_day_ahead_retries_are_deterministic_and_bounded(monkeypatch):
    grid = domains.load_pglib_confirmation_case(CASE57)
    dispatch = opf._day_ahead
    attempts = []

    def dispatch_with_failures(grid, demand, cost):
        attempts.append(demand)
        if len(attempts) == 1 or always_fail:
            raise RuntimeError("Day-ahead dispatch failed. Model is infeasible.")
        return dispatch(grid, demand, cost)

    monkeypatch.setattr(opf, "_day_ahead", dispatch_with_failures)

    def build():
        return domains.make_opf_confirmation_suite(
            grid, seed=202901, domain_name="ieee57_dryrun", n_archive=1, n_targets=0, n_shift=0
        )

    always_fail = False
    first = build().archive_tasks[0]
    assert not np.array_equal(first.Pd, attempts[0])
    attempts.clear()
    np.testing.assert_array_equal(first.Pd, build().archive_tasks[0].Pd)
    always_fail = True
    attempts.clear()
    with pytest.raises(RuntimeError):
        build()
    assert 1 < len(attempts) <= 64


def test_fixture_uses_dev_window_and_balanced_disjoint_panels(monkeypatch):
    load = books.load_kf49

    def checked_load(*args, **kwargs):
        assert str(kwargs["start_date"]) == "1999-01-01"
        assert str(kwargs["end_date"]) == "2010-12-31"
        assert kwargs["use_fixture"] is True
        return load(*args, **kwargs)

    monkeypatch.setattr(books, "load_kf49", checked_load)
    data = domains.load_kf49_confirmation(use_fixture=True)
    assert data.sha256 is None
    basis = data.pca[:, :5]
    suite = domains.make_kf49_confirmation_suite(data, seed=202901, archive_basis=basis)
    assert len(suite.archive_tasks) == len(suite.target_tasks) == 12
    assert len(suite.near_tie_tasks) == 2 and all(task.near_tie for task in suite.near_tie_tasks)
    assert len(suite.shift_tasks) == len(suite.exact_null_tasks) == 3
    assert all(task.signs.prod() == 1 for task in suite.archive_tasks)
    assert all(task.signs.prod() == -1 for task in suite.target_tasks)
    assert Counter(tuple(t.signs) for t in suite.rs_target_tasks) == {
        pattern: 6 for pattern in product((-1, 1), repeat=4) if np.prod(pattern) == -1
    }
    assert len({t.task_id for t in suite.target_tasks + suite.rs_target_tasks}) == 60
    for task in suite.exact_null_tasks:
        np.testing.assert_allclose(task.V_adv @ basis, 0, atol=1e-12)


def test_cli_is_locked_by_default_and_rejects_sealed_fixture(tmp_path, unlock_files):
    output = ["--output-dir", str(tmp_path)]
    args = runner.parse_args(output)
    assert args.dry_run_dev and args.dry_run_opf_case == CASE57
    with pytest.raises(PermissionError):
        runner.parse_args([*output, "--execute-sealed"])
    with pytest.raises(PermissionError):
        runner.parse_args([*output, "--dry-run-opf-case", "case300.m"])
    summary, predictor = unlock_files
    with pytest.raises(PermissionError, match="fixture"):
        runner.parse_args([*output, "--execute-sealed", "--use-kf49-fixture",
                           "--v22-summary", str(summary), "--frozen-predictor", str(predictor)])


def test_missing_rehearsal_stops_before_preparation(tmp_path, unlock_files, monkeypatch):
    summary, predictor = unlock_files
    monkeypatch.setattr(domains, "load_pglib_confirmation_case", _forbidden_open)
    monkeypatch.setattr(domains, "load_kf49_confirmation", _forbidden_open)
    folder = tmp_path / "blocked"
    with pytest.raises(PermissionError, match="rehearsal"):
        runner.main(["--stage", "prepare", "--execute-sealed", "--output-dir", str(folder),
                     "--v22-summary", str(summary), "--frozen-predictor", str(predictor)])
    assert not folder.exists()


def test_reference_resampling_matches_explicit_bank_and_preserves_atoms():
    rng = np.random.default_rng(805)
    counts = runner._multiplicity(rng, 20)
    for size in (80, 800):
        loss = np.maximum(rng.normal(size=size) - 2.0, 0.0)
        expected = [
            runner.core.weighted_ru_cvar(np.repeat(loss, np.repeat(row, size // 8)), np.ones(size))
            for row in counts
        ]
        np.testing.assert_allclose(runner._bank_draws(loss, counts), expected)


def test_ru_bracket_uses_opposite_reference_and_checks_every_replay():
    truth = dict(p_true=0.25, p_se=0, cvar_99_true=2, cvar_se=0,
                 lower=[1.0] * 8, upper=[3.0] * 8)
    row = dict(p_raw=[0.25] * 3, p_cv=[0.25] * 3, target_frac_zero_is=[0.75] * 3,
               cvar_99=[2.5] * 3, cvar_upper=[2.5] * 3)
    rows = [{runner.PRIMARY: row}]
    assert runner.integrity(rows, [truth])["passed"]
    row["cvar_99"][1] += 1e-10
    assert runner.integrity(rows, [truth])["passed"]
    row["cvar_99"][1] += 1e-8
    cell = runner.integrity(rows, [truth])
    assert cell["replay_violations"] == 1 and not cell["passed"]
    row.update(cvar_99=[4.0] * 3, cvar_upper=[5.0] * 3)
    assert not runner.integrity(rows, [truth])["passed"]


def test_frozen_design_and_comparators(tmp_path):
    config = runner.configuration(runner.parse_args(["--output-dir", str(tmp_path)]), None)
    assert config["n_archive"] == 12 and config["n_archive_draws"] == 4096
    assert config["shift_bootstraps"] == 20000
    assert set(config["design"]) == {"ieee300", "kf49_2018_2025"}
    model = dict(U=np.eye(42, 4), modes=None, weights=None, tail=None, k_axis=2)
    for domain, plan in config["design"].items():
        is_grid = domain == "ieee300"
        assert plan["n_oracle"] == (20000 if is_grid else 80000)
        assert plan["shift_replays"] == (80 if is_grid else 320)
        assert plan["dev_replays"] == 80 and plan["null_replays"] == 200
        assert plan["counts"] == dict(aligned=12, shift=12 if is_grid else 3, near_tie=2,
                                      rs=0 if is_grid else 48, exact_null=3)
        for budget, n0, h in ((128, 16, 3), (256, 24, 4), (512, 24, 4)):
            arms = runner.arm_matrix(domain, model, budget)
            assert set(arms) == set(plan["comparators"])
            for name in ("focused_G_C_sqrt", "axis_aligned_matched_rank", "axis_aligned_tuned_rank"):
                opts = arms[name][2]
                assert dict(sign_rule="G_C_sqrt", radius_mult=1.45, pilot_width=0.35,
                            comp_scale=1.15, pilot="focused", n0=n0, h_min=h, alpha=0.10,
                            alpha_rule="fixed", clip_cv=True).items() <= opts.items()
            assert arms["archive_projected_ce_is"][2]["radius_mult"] == 1.20
            assert arms["archive_projected_ce_is_r145"][2]["radius_mult"] == 1.45


# Install before importing the runner and isolate the permanent audit hook to a subprocess.
_GUARDED_CLI = """
import os, runpy, sys
def guard(event, args):
    if event == "open" and not isinstance(args[0], int):
        name = os.path.basename(os.fsdecode(args[0])).lower()
        if "case300" in name or name.startswith("49_industry_portfolios_daily"):
            raise AssertionError("Attempted to open a protected input " + name)
sys.addaudithook(guard)
sys.argv.pop(0)
sys.path[0] = os.path.dirname(sys.argv[0])
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def test_confirmation_smoke(tmp_path, unlock_files):
    _, predictor = unlock_files
    folder = tmp_path / "smoke"
    args = ("--dry-run-dev", "--use-kf49-fixture", "--smoke", "--frozen-predictor", str(predictor))
    for stage in ("prepare", "shard", "reduce"):
        subprocess.run([sys.executable, "-B", "-c", _GUARDED_CLI, str(RUNNER),
                        "--output-dir", str(folder), *args, "--stage", stage], cwd=PROJECT, check=True)
    summary = json.loads((folder / "confirmation_summary.json").read_text())
    json.dumps(summary, allow_nan=False)
    assert summary["dry_run_dev_passed"] and not summary["all_passed"]
    assert summary["prepared_archives"][runner.OPF]["asset_sha256"] == CASE57_SHA256
    assert summary["prepared_archives"][runner.KF]["asset_sha256"] is None
    endpoints = summary["endpoints"]
    assert set(endpoints) == {"C1", "C2", "C3", "C4", "C5"}
    assert all(isinstance(result["passed"], bool) for result in endpoints.values())
    assert len(endpoints["C1"]["cells"]) == 6
    for cell in endpoints["C1"]["cells"].values():
        assert cell["oracle_blocks"] == 8 and cell["replay_violations"] == 0
        assert {"z_L", "z_U", "passed"} <= cell.keys()

    estimation = endpoints["C2"]
    lcl, opf = estimation["lcl95"], estimation["opf_vs_omc"]
    assert Counter(key.split("/")[-1] for key in lcl) == {
        "crude_mc": 2, "archive_projected_ce_is": 2, "as_dis_sym0_nopilot": 1,
    }
    assert "equal_weight/as_dis_sym0_nopilot" in lcl
    assert set(opf) == {"p_cv", "cvar_99"}
    assert estimation["passed"] == (
        all(x is not None and x > 1.0 for x in lcl.values())
        and all(x is not None and x >= 2.0 for x in opf.values())
    )
    rotation = endpoints["C3"]["harmonic_vrf"]
    assert Counter(key.split("/")[-1] for key in rotation) == {"p_cv": 2, "p_raw": 2, "cvar_99": 2}
    assert endpoints["C3"]["passed"] == all(x is not None and x >= 2.0 for x in rotation.values())

    decision = endpoints["C4"]
    ci, tost = decision["opf_ci95"], decision["kf49_tost"]
    assert set(ci) == {"crude_mc", "omc_structural_trigger_is"}
    assert tost["n_tasks"] == 8 and {"upper_plus", "upper_minus"} <= tost.keys()
    assert decision["omc_kf49_pair_intersection"]["mean_regret"] >= 0
    assert decision["passed"] == (
        all(lo <= hi < 0 for lo, hi in ci.values())
        and all(tost[k] is not None and tost[k] < 0 for k in ("upper_plus", "upper_minus"))
        and tost["n_tasks"] == 48
    )

    safety = endpoints["C5"]
    assert len(safety["exact_null"]) == 18 and len(safety["empirical_shift"]) == 6
    for null in safety["exact_null"].values():
        assert null["pilot_invariance"]["passed"]
        assert null["orthogonality_frob"] <= 1e-10
        assert 0 <= null["clopper_pearson_lcl"] <= 1
    assert not safety["passed"]  # A reduced smoke sample cannot certify the 95% CP floor.
    model = json.loads(predictor.read_text())
    for budget, h_min in (("128", 3), ("256", 4), ("512", 4)):
        report = safety["transfer_predictor"][budget]
        assert report["refit"] is False and report["predictions"]
        for row in report["predictions"]:
            x = np.array([row["features"][key] for key in model["feature_names"]])
            z = (x - model["means"]) / model["stds"]
            assert row["score"] == pytest.approx(expit(model["intercept"] + z @ model["coef"]))
            assert row["feature_replay_index"] == 0 and row["label_replay_range"][0] == 1
            assert row["h_min"] == h_min and row["baseline_positive"] == (row["H"] >= h_min)

    shard = folder / "shard_0000.json"
    obj = json.loads(shard.read_text())
    del obj["items"][0]["budgets"]["256"][runner.AXIS]
    shard.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="arm matrix"):
        runner.main([*args, "--output-dir", str(folder), "--stage", "reduce"])
