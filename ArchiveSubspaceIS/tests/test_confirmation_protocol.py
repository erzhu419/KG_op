"""Custody, development physics and end-to-end checks for the two-domain protocol."""

import copy
import hashlib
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
sys.path[:0] = [str(PROJECT / "src"), str(RUNNER.parent), str(PROJECT / "tests")]
import run_phase2_v22_study as study
import run_sealed_confirmation as runner
from test_v22_protocol import passing_evidence
from archive_subspace_is.benchmarks import confirmation_domains as domains
from archive_subspace_is.benchmarks import ieee_corrective_opf as opf, kf49_nonlinear as books
from archive_subspace_is.benchmarks.ieee_corrective_opf import CASE57_SHA256


@pytest.fixture
def unlock_files(tmp_path):
    summary = tmp_path / "v22.json"
    predictor = tmp_path / "frozen_transfer_predictor_v22.json"
    evidence = passing_evidence()
    cfg = evidence["config"]
    provenance = study.source_provenance()
    prepared = evidence["prepared_archives"]
    for domain, meta in prepared.items():
        meta["npz_sha256"] = hashlib.sha256(domain.encode()).hexdigest()
        meta["spec"] = domains._prepared_spec(cfg, domain, provenance)
    evidence.update(study.batch_identity(cfg, prepared, provenance))
    # Put features in a different order from the dev runner to test name-based lookup.
    predictor.write_text(json.dumps({
        "source_code_sha": provenance["source_code_sha"],
        "primary": study.PRIMARY, "protocol": "2.2", "smoke": False, "budgets": cfg["budgets"],
        "feature_names": ["max_sign_margin", "pilot_hit_rate", "k_wishart_over_d",
                          "top_eigenvalue_gap"],
        "means": [0.3, 0.25, 0.1, 1.0], "stds": [0.2, 0.3, 0.5, 4.0],
        "coef": [-0.3, 0.4, 0.8, -0.2], "intercept": 0.15, "threshold": 0.6,
    }))
    evidence["release_digests"] = dict(
        shard_sha256={f"shard_{i:04d}.json": hashlib.sha256(f"{evidence['batch']}/{i}".encode()).hexdigest()
                      for i in range(cfg["num_shards"])},
        frozen_predictor_sha256=study.file_sha256(predictor),
    )
    card = evidence["v2_2_promotion_scorecard"] = study.v2_2_promotion_scorecard(evidence)
    assert card["full_dev_design"] is True and card["all_passed"] is True
    study.write_json(summary, evidence)
    return summary, predictor


@pytest.mark.parametrize("metric", ["p_cv", "cvar_99"])
def test_unlock_recomputes_ieee_g2_despite_stored_pass(unlock_files, metric):
    summary, predictor = unlock_files
    evidence = study.read_json(summary)
    cell = evidence["aligned_results"]["ieee118"]["256"][study.PRIMARY][metric]
    cell["equal_task_harmonic_vrf_vs_" + study.OMC] = 2.0
    assert evidence["v2_2_promotion_scorecard"]["all_passed"] is True
    assert study.v2_2_promotion_scorecard(evidence)["G2"]["passed"] is False
    study.write_json(summary, evidence)
    with pytest.raises(PermissionError, match="scorecard"):
        domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)


def test_unlock_rejects_inconsistent_gate_details_and_partial_design(unlock_files):
    summary, predictor = unlock_files
    evidence = study.read_json(summary)
    card = evidence["v2_2_promotion_scorecard"]
    for gate in ("G1", "G2", "G3", "G4", "G5"):
        changed = dict(card, **{gate: dict(card[gate], checks={})})
        study.write_json(summary, dict(evidence, v2_2_promotion_scorecard=changed))
        with pytest.raises(PermissionError, match="scorecard"):
            domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)
    cfg = dict(evidence["config"], dev_replays=4)
    evidence.update(study.batch_identity(cfg, evidence["prepared_archives"], study.source_provenance()))
    study.write_json(summary, evidence)
    with pytest.raises(PermissionError, match="full"):
        domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)


def test_unlock_requires_complete_batch_prepared_and_shard_provenance(unlock_files):
    summary, predictor = unlock_files
    evidence = study.read_json(summary)
    release = evidence["release_digests"]
    shards = release["shard_sha256"]
    other_name = shards.copy()
    other_name["unregistered.json"] = other_name.pop("shard_0000.json")
    for invalid in ({}, other_name, dict(shards, **{"shard_0000.json": "z" * 64}),
                    dict(list(shards.items())[1:])):
        study.write_json(summary, dict(evidence, release_digests=dict(release, shard_sha256=invalid)))
        with pytest.raises(PermissionError, match="shard"):
            domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)
    for section, key in ((evidence, "batch"), (release, "shard_sha256"),
                         (evidence["provenance"], "prepared_npz_sha256"),
                         (evidence["provenance"]["prepared_npz_sha256"], "ieee118"),
                         (evidence["prepared_archives"]["kf49"], "spec"),
                         (evidence["prepared_archives"]["kf49"], "npz_sha256")):
        original = section.pop(key)
        for replacement in (None, "0" * 64):
            if replacement is not None:
                section[key] = replacement
            study.write_json(summary, evidence)
            with pytest.raises(PermissionError):
                domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)
        section[key] = original


def test_unlock_rejects_contradictory_prepared_spec_even_with_rebuilt_batch(unlock_files):
    summary, predictor = unlock_files
    evidence = study.read_json(summary)
    prepared = evidence["prepared_archives"]
    prepared["kf49"]["spec"]["use_fixture"] = True
    evidence.update(study.batch_identity(evidence["config"], prepared, study.source_provenance()))
    study.write_json(summary, evidence)
    with pytest.raises(PermissionError, match="prepared archive"):
        domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)


def test_unlock_requires_promotion_and_finite_predictor(unlock_files):
    summary, predictor = unlock_files
    original = json.loads(summary.read_text())
    card = original["v2_2_promotion_scorecard"]

    def check():
        return domains.verify_confirmation_unlock(summary, predictor, require_live_release=False)

    assert check()["verified"] is True
    with pytest.raises(PermissionError, match="rehearsal"):
        domains.verify_confirmation_unlock(summary, predictor)
    for bad_summary in (
        {}, dict(original, config={"protocol_version": "2.1", "smoke": False}),
        dict(original, config={"protocol_version": "2.2", "smoke": True}),
        dict(original, config={"protocol_version": "2.2", "smoke": False, "use_kf49_fixture": True}),
        dict(original, config={"protocol_version": "2.2"}),
        dict(original, release_digests={}), dict(original, provenance={}),
        dict(original, v2_2_promotion_scorecard=dict(card, full_dev_design=False)),
        *(dict(original, v2_2_promotion_scorecard=dict(card, **{f"G{i}": {"passed": 1}}))
          for i in range(1, 6)),
        dict(original, v2_2_promotion_scorecard=dict(card, all_passed=1)),
        dict(original, v2_2_promotion_scorecard=dict(card, primary_arm="focused_G_C_adapt")),
    ):
        summary.write_text(json.dumps(bad_summary))
        with pytest.raises(PermissionError):
            check()

    summary.write_text(json.dumps(original))
    predictor.write_bytes(predictor.read_bytes() + b" ")
    with pytest.raises(PermissionError, match="predictor"):
        check()
    frozen = json.loads(predictor.read_text())
    for change in (
        dict(source_code_sha="0" * 64), dict(feature_names=["x", "y", "z", "w"]),
        dict(smoke=True), dict(primary="focused_G_C_adapt"), dict(protocol="2.1"),
        dict(feature_names=["x", "x", "z", "w"]), dict(means=[0.0] * 3),
        dict(stds=[1, 0, 1, 1]), dict(coef=[1, 2, 3, float("nan")]),
        dict(intercept=float("inf")), dict(threshold=None),
    ):
        predictor.write_text(json.dumps(dict(frozen, **change)))
        original["release_digests"]["frozen_predictor_sha256"] = study.file_sha256(predictor)
        summary.write_text(json.dumps(original))
        with pytest.raises(PermissionError):
            check()
    predictor.write_text("{")
    with pytest.raises(PermissionError):
        domains.verify_confirmation_unlock(summary, predictor)
    with pytest.raises(PermissionError):
        domains.verify_confirmation_unlock(summary, predictor.with_name("missing.json"))


def _forbidden_open(*args, **kwargs):
    pytest.fail("A rejected request reached file I/O")


def test_loaders_deny_access_before_open(monkeypatch, unlock_files):
    receipt = domains.verify_confirmation_unlock(*unlock_files, require_live_release=False)
    monkeypatch.setattr(Path, "open", _forbidden_open)
    monkeypatch.setattr("builtins.open", _forbidden_open)
    for path in (domains.CASE300_PATH, "CASE300/renamed.m"):
        with pytest.raises(PermissionError):
            domains.load_pglib_confirmation_case(path, dry_run_dev=True)
    for fake in (None, {"verified": True}, dict(receipt), receipt):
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
    assert domains.verify_confirmation_unlock(*unlock_files, require_live_release=False)["verified"] is True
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
    case = tmp_path / CASE57.name
    case.write_bytes(b"\xff")
    with pytest.raises(PermissionError):
        domains.load_pglib_confirmation_case(case)


def test_matpower_active_cost_rows_and_network_schema():
    bus = np.array([[10, 3], [20, 1]])
    gen = np.zeros((3, 10))
    gen[:, 7:9] = [[1, 50], [0, 60], [1, 70]]
    branch = np.zeros((2, 11))
    branch[0, [3, 10]] = [0.2, 1]  # An out-of-service zero reactance is ignored.
    cost = np.array([[2, 0, 0, 2, 11, 1, 0], [2, 0, 0, 3, 1, 22, 2],
                     [2, 0, 0, 3, 2, 33, 3]], dtype=float)
    for rows in (cost, np.vstack((cost, np.zeros_like(cost)))):
        active, lines, prices = domains._active_power_tables(bus, gen, branch, rows)
        np.testing.assert_array_equal(active, gen[[0, 2]])
        np.testing.assert_array_equal(lines, branch[:1])
        np.testing.assert_array_equal(domains._linear_costs(prices), [11, 33])
    with pytest.raises(ValueError, match="row"):
        domains._active_power_tables(bus, gen, branch, cost[:2])
    for column, value in ((0, 1), (3, 1), (3, 2.5), (3, 4), (4, np.nan)):
        invalid = cost.copy()
        invalid[0, column] = value
        with pytest.raises(ValueError):
            domains._active_power_tables(bus, gen, branch, invalid)
    for reactance in (0, np.nan, np.inf):
        invalid = branch.copy()
        invalid[0, 3] = reactance
        with pytest.raises(ValueError, match="reactance"):
            domains._active_power_tables(bus, gen, invalid, cost)
    for kind in (1, 3):
        invalid = bus.copy()
        invalid[:, 1] = kind
        with pytest.raises(ValueError, match="reference bus"):
            domains._active_power_tables(invalid, gen, branch, cost)


def test_maintenance_skips_vertex_disjoint_cut_set():
    # Two triangles connected only by the two highest-rated lines.
    bus = np.zeros((6, 10))
    bus[:, 0] = [10, 20, 30, 40, 50, 60]
    bus[:, 9] = 100
    bus[0, 1], bus[1, 2] = 3, 1
    branch = np.zeros((8, 11))
    branch[:, :2] = [(10, 40), (20, 50), (10, 20), (40, 50),
                     (20, 30), (30, 10), (50, 60), (60, 40)]
    branch[:, 3] = 0.1
    branch[:, 5] = [100, 90, 80, 70, 10, 10, 10, 10]
    branch[:, 10] = 1
    grid = opf._grid(bus, np.array([[10]]), branch, np.array([[2, 0, 0, 2, 1, 0]]), "test")
    outage = domains.topology_agnostic_maintenance(grid)
    np.testing.assert_array_equal(outage.branch, np.delete(branch, [2, 3], axis=0))


def test_generator_sensitivity_weights_volatility_and_breaks_ties_by_index():
    from types import SimpleNamespace

    grid = SimpleNamespace(rateA=np.array([1., 100.]), Pmin=np.zeros(3), Pmax=np.full(3, 100.))
    task = SimpleNamespace(grid=grid, flow0=np.zeros(2), pg0=np.full(3, 50.), ramp_frac=0.2,
                           _G=np.array([[0.9, 0., 0.], [0., 0.5, -0.5]]),
                           flow_slope=np.array([[1., 0.], [3., 4.]]))
    assert np.argmax(np.abs(task._G).max(axis=0)) == 0
    policies = domains.GeneralOPFTask._reinforcements(task, near_tie=False)
    # Weighted scores (0.9, 2.5, 2.5) promote generator 1 before generator 2.
    np.testing.assert_allclose(policies[1].upper, [70., 71., 70.])
    np.testing.assert_allclose(policies[3].upper, [70., 71.6, 71.6])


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
    score = (abs(task._G) * np.linalg.norm(task.flow_slope, axis=1)[:, None]).max(axis=0)
    order = np.argsort(-score, kind="stable")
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


def _synthetic_kf49(lines, start="20180101", end="20251231", *, newline=b"\n",
                    title=b"Average Value Weighted Returns -- Daily"):
    from io import BytesIO
    from zipfile import ZIP_DEFLATED, ZipFile

    header = ("," + ",".join(books._INDUSTRIES)).encode("ascii")
    data = BytesIO()
    with ZipFile(data, "w", ZIP_DEFLATED) as zf:
        zf.writestr("synthetic.csv", newline.join([title, header, *lines]))
    with ZipFile(data) as zf, zf.open("synthetic.csv") as stream:
        return domains._sealed_returns(stream, start, end)


def _synthetic_day(day):
    return day.strftime("%Y%m%d").encode("ascii") + b",1.25" * 49


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
@pytest.mark.parametrize("boundary", [b"", b"Average Equal Weighted Returns -- Daily",
                                      b"20260102" + b",9.0" * 49])
def test_sealed_returns_skip_gap_and_stop_at_first_boundary(monkeypatch, newline, boundary):
    fromstring = np.fromstring
    parsed = []

    def record_values(values, **kwargs):
        parsed.append(values)
        assert values.rstrip() == b"1.25" + b",1.25" * 48
        return fromstring(values, **kwargs)

    monkeypatch.setattr(np, "fromstring", record_values)
    start = date(2025, 9, 1)
    lines = [b"19990104,short", b"20110103,skip without parsing", b"20171229" + b",9.0" * 49]
    lines.extend(_synthetic_day(start + timedelta(days=i)) for i in range(55))
    lines.extend([boundary, b"20251103" + b",9.0" * 49])
    daily = _synthetic_kf49(lines, start=start, newline=newline)
    assert len(parsed) == 55 and daily.shape == (55, 49)
    np.testing.assert_allclose(daily, 0.0125)


@pytest.mark.parametrize("offset", [53, 54])
def test_sealed_returns_reject_out_of_order_and_duplicate_dates(offset):
    start = date(2018, 1, 1)
    lines = [_synthetic_day(start + timedelta(days=i)) for i in range(55)]
    with pytest.raises(ValueError, match="Non-increasing date order"):
        _synthetic_kf49([*lines, lines[offset]], end="20180401")


def test_sealed_returns_reject_interleaved_history_before_skipping():
    start = date(2018, 1, 1)
    lines = [_synthetic_day(start + timedelta(days=i)) for i in range(55)]
    lines.insert(1, b"20171229,never parse this row")
    with pytest.raises(ValueError, match="Non-increasing date order in KF49 stream"):
        _synthetic_kf49(lines, end="20180401")


def test_sealed_returns_require_preceding_value_weighted_title():
    start = date(2018, 1, 1)
    lines = [_synthetic_day(start + timedelta(days=i)) for i in range(55)]
    title = b"Average Value Weighted Returns -- Daily"
    for valid in (title, title.upper()):
        assert _synthetic_kf49(lines, end="20180401", title=valid).shape == (55, 49)
    for invalid in (b"", b"Number of Firms in Portfolios", title + b"\nNumber of Firms in Portfolios"):
        with pytest.raises(ValueError, match="value-weighted"):
            _synthetic_kf49(lines, end="20180401", title=invalid)


def test_sealed_returns_require_value_weighted_block_and_complete_coverage():
    start, end = date(2018, 1, 1), date(2025, 12, 31)
    weekdays = [_synthetic_day(d) for i in range((end - start).days + 1)
                if (d := start + timedelta(days=i)).weekday() < 5]
    assert _synthetic_kf49(weekdays).shape == (len(weekdays), 49)
    for partial in (weekdays[:55], weekdays[:-1], weekdays[:400] + weekdays[500:]):
        with pytest.raises(ValueError, match="coverage"):
            _synthetic_kf49(partial)
    with pytest.raises(ValueError, match="Too few"):
        _synthetic_kf49(weekdays[:49], end="20180401")
    with pytest.raises(ValueError, match="value-weighted"):
        _synthetic_kf49(weekdays, title=b"Average Equal Weighted Returns -- Daily")
    with pytest.raises(PermissionError, match="always forbidden"):
        domains._validate_confirmation_dates(b"20110103", b"20171229", False)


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


@pytest.fixture
def rehearsal_file(tmp_path, unlock_files):
    _, predictor = unlock_files
    args = runner.parse_args(["--output-dir", str(tmp_path), "--dry-run-dev", "--rehearsal",
                              "--frozen-predictor", str(predictor)])
    cfg = runner.configuration(args, *runner._predictor(args))
    proof = dict(
        config=cfg, dry_run_dev_passed=True, rehearsal_eligible_for_live_unlock=True,
        frozen_predictor_sha256=study.file_sha256(predictor),
        confirm_manifest_sha256=study.file_sha256(runner.MANIFEST),
        rehearsal_checks=dict(complete_panels=True, replay_bracket=True, exact_controls=True,
                              predictor_applied=True),
        prepared_archives={
            runner.OPF: dict(asset_sha256=CASE57_SHA256),
            runner.KF: dict(asset_sha256=books.KF49_SHA256, window=["1999-01-01", "2010-12-31"]),
        },
        endpoints={f"C{i}": {"passed": False} for i in range(1, 6)},
    )
    path = tmp_path / "rehearsal.json"
    path.write_text(json.dumps(proof))
    return path


def test_rehearsal_requires_registered_replays_and_inputs(rehearsal_file, unlock_files):
    proof = json.loads(rehearsal_file.read_text())
    assert domains.rehearsal_eligible(proof)
    for domain, plan in proof["config"]["design"].items():
        assert (plan["dev_replays"], plan["shift_replays"], plan["null_replays"]) == (8, 16, 16)
        for key in ("dev_replays", "shift_replays", "null_replays"):
            changed = copy.deepcopy(proof)
            changed["config"]["design"][domain][key] -= 1
            assert not domains.rehearsal_eligible(changed)
    for key in ("dry_run_dev", "rehearsal", "smoke", "use_kf49_fixture"):
        changed = copy.deepcopy(proof)
        changed["config"][key] = not changed["config"][key]
        assert not domains.rehearsal_eligible(changed)
    for domain, changes in ((runner.OPF, dict(asset_sha256=opf.CASE118_SHA256)),
                            (runner.KF, dict(asset_sha256=None)), (runner.KF, dict(window=[]))):
        changed = copy.deepcopy(proof)
        changed["prepared_archives"][domain].update(changes)
        assert not domains.rehearsal_eligible(changed)
    for key, value in (("dry_run_dev_passed", False), ("rehearsal_eligible_for_live_unlock", 1),
                       ("confirm_manifest_sha256", "0" * 64), ("frozen_predictor_sha256", "0" * 64)):
        rehearsal_file.write_text(json.dumps(dict(proof, **{key: value})))
        with pytest.raises(PermissionError, match="rehearsal"):
            domains.verify_confirmation_unlock(*unlock_files, dry_run_summary_path=rehearsal_file)


def _live_options(unlock_files, proof, registry, folder):
    summary, predictor = unlock_files
    return ["--execute-sealed", "--v22-summary", str(summary), "--frozen-predictor", str(predictor),
            "--dry-run-summary", str(proof), "--reservation-registry", str(registry),
            "--output-dir", str(folder)]


def test_receipt_requires_current_reservation(tmp_path, rehearsal_file, unlock_files, monkeypatch):
    registry = tmp_path / "registry.json"
    options = _live_options(unlock_files, rehearsal_file, registry, tmp_path / "output")
    args = runner.parse_args(options)
    cfg = runner.configuration(args, *runner._predictor(args))

    def verify():
        return domains.verify_confirmation_unlock(*unlock_files, dry_run_summary_path=rehearsal_file,
                                                   reservation_path=registry)

    with pytest.raises(PermissionError, match="reservation"):
        verify()
    record = runner._reservation(args, cfg)
    with pytest.raises(PermissionError, match="reservation"):
        verify()
    record["state"] = "running_prepare"
    record["pending"] = ["prepare"]
    registry.write_text(json.dumps(record))
    receipt = verify()
    # An alternate test registry can never authorize an actual data loader.
    with pytest.raises(PermissionError):
        domains._require_unlock(receipt)
    monkeypatch.setattr(domains, "RESERVATION_REGISTRY", registry)
    domains._require_unlock(receipt)
    receipt["frozen_predictor"]["coef"][0] += 1
    with pytest.raises(PermissionError):
        domains._require_unlock(receipt)
    receipt = verify()
    for key in ("v22_summary_sha256", "frozen_predictor_sha256", "dry_run_summary_sha256",
                "confirm_manifest_sha256", "seeds", "code_sha", "execute_sealed", "output_dir"):
        registry.write_text(json.dumps(dict(record, **{key: None})))
        with pytest.raises(PermissionError, match="reservation"):
            verify()
    registry.write_text(json.dumps(dict(record, state="completed")))
    with pytest.raises(PermissionError, match="reservation"):
        verify()
    with pytest.raises(PermissionError):
        domains._require_unlock(receipt)


def test_prepare_value_error_is_terminal_and_blocks_retry(tmp_path, rehearsal_file, unlock_files, monkeypatch):
    folder, registry = tmp_path / "output", tmp_path / "registry.json"
    options = _live_options(unlock_files, rehearsal_file, registry, folder)

    def corrupt_preparation(cfg, domain, data, path):
        np.savez(path, synthetic=[0])
        return dict(sha256="0" * 64)

    monkeypatch.setattr(domains, "load_pglib_confirmation_case", lambda *a, **kw: object())
    monkeypatch.setattr(domains, "load_kf49_confirmation", lambda **kw: object())
    monkeypatch.setattr(runner, "prepare_domain", corrupt_preparation)
    with pytest.raises(ValueError, match="data SHA-256 mismatch") as error:
        runner.main([*options, "--stage", "prepare"])
    record = json.loads(registry.read_text())
    assert record["state"] == "failed_terminal"
    assert record["failure"] == dict(stage="prepare", exception="ValueError", message=str(error.value))
    assert not record["finished"] and not record["pending"] and not record["incidents"]
    for extra in ([], ["--infrastructure-retry", "Scheduler event 123, node unavailable"]):
        with pytest.raises(PermissionError, match="failed_terminal"):
            runner.main([*options, "--stage", "prepare", *extra])
        assert json.loads(registry.read_text()) == record


@pytest.mark.parametrize("error", [PermissionError, AssertionError, KeyError, TypeError, RuntimeError,
                                   MemoryError, TimeoutError])
def test_prepare_failure_classification(tmp_path, rehearsal_file, unlock_files, monkeypatch, error):
    registry = tmp_path / "registry.json"
    options = _live_options(unlock_files, rehearsal_file, registry, tmp_path / "output")

    def fail(*args, **kwargs):
        raise error("synthetic preparation failure")

    monkeypatch.setattr(domains, "load_pglib_confirmation_case", fail)
    with pytest.raises(error, match="synthetic preparation failure"):
        runner.main([*options, "--stage", "prepare"])
    record = json.loads(registry.read_text())
    if error in (MemoryError, TimeoutError):
        assert record["state"] == "interrupted_infra" and record["pending"] == ["prepare"]
    else:
        assert record["state"] == "failed_terminal" and record["failure"]["exception"] == error.__name__


def test_single_shot_registry_and_interruption(tmp_path, rehearsal_file, unlock_files, monkeypatch):
    folder, registry = tmp_path / "output", tmp_path / "registry.json"
    options = _live_options(unlock_files, rehearsal_file, registry, folder)
    retry = ["--infrastructure-retry", "Scheduler event 123, node unavailable"]

    def record():
        return json.loads(registry.read_text())

    def load(*args, **kwargs):
        assert kwargs["unlock_receipt"]["live"] is True
        assert record()["state"] == "running_prepare"
        if not record()["incidents"]:
            raise OSError("node unavailable")
        return object()

    def prepare(cfg, domain, data, path):
        np.savez(path, synthetic=[0])
        return dict(sha256=study.file_sha256(path))

    def run_shard(*args):
        if len(record()["incidents"]) == 1:
            raise KeyboardInterrupt
        return []

    decisions = []

    def reduce(*args):
        assert record()["state"] == "running_reduce"
        decisions.append(False)
        return dict(all_passed=False)

    file_sha256 = runner.dev.file_sha256

    def interrupt_after_publication(path):
        if path.name == "confirmation_summary.json" and len(record()["incidents"]) == 2:
            raise OSError("node failure after publishing the decision")
        return file_sha256(path)

    monkeypatch.setattr(runner.dev, "file_sha256", interrupt_after_publication)
    monkeypatch.setattr(domains, "load_pglib_confirmation_case", load)
    monkeypatch.setattr(domains, "load_kf49_confirmation", load)
    monkeypatch.setattr(runner, "prepare_domain", prepare)
    monkeypatch.setattr(runner, "plan", lambda cfg: [])
    monkeypatch.setattr(runner, "run_shard", run_shard)
    monkeypatch.setattr(runner, "reduce_results", reduce)
    with pytest.raises(PermissionError, match="No existing"):
        runner.main([*options, *retry])
    assert not registry.exists()
    with pytest.raises(OSError, match="node unavailable"):
        runner.main([*options, "--stage", "prepare"])
    interrupted = record()
    assert interrupted["state"] == "interrupted_infra"
    for incident in ("x", "node   crash  \t", "rerun after failed G2 validation", "scheduler looks fine"):
        with pytest.raises(PermissionError, match="incident"):
            runner.main([*options, "--stage", "prepare", "--infrastructure-retry", incident])
        assert record() == interrupted
    with pytest.raises(PermissionError, match="infrastructure-retry"):
        runner.main(options)
    for key in ("v22_summary_sha256", "frozen_predictor_sha256", "dry_run_summary_sha256",
                "confirm_manifest_sha256", "output_dir", "seeds", "code_sha"):
        registry.write_text(json.dumps(dict(interrupted, **{key: "different"})))
        with pytest.raises(PermissionError, match="Incompatible"):
            runner.main([*options, *retry])
    registry.write_text(json.dumps(interrupted))
    runner.main([*options, "--stage", "prepare", *retry])
    assert record()["state"] == "sharding"
    assert record()["incidents"] == [dict(stage="prepare", incident=retry[-1])]
    with pytest.raises(PermissionError, match="unstarted"):
        runner.main([*options, "--stage", "shard", *retry])
    with pytest.raises(KeyboardInterrupt):
        runner.main([*options, "--stage", "shard"])
    interrupted = record()
    assert interrupted["state"] == "interrupted_infra"
    assert interrupted["resume_state"] == "running_shard"
    # An external kill leaves the pending shard without an exception handler update.
    interrupted["state"] = interrupted.pop("resume_state")
    registry.write_text(json.dumps(interrupted))
    with pytest.raises(PermissionError, match="infrastructure-retry"):
        runner.main([*options, "--stage", "shard"])
    runner.main([*options, "--stage", "shard", *retry])
    assert record()["state"] == "sharding"
    with pytest.raises(PermissionError):
        runner.main([*options, "--stage", "shard", *retry])
    with pytest.raises(OSError, match="after publishing"):
        runner.main([*options, "--stage", "reduce"])
    assert record()["state"] == "interrupted_infra" and record()["resume_state"] == "running_reduce"
    runner.main([*options, "--stage", "reduce", *retry])
    assert decisions == [False]
    assert [event["stage"] for event in record()["incidents"]] == ["prepare", "shard_0000", "reduce"]
    assert record()["state"] == "completed"
    assert set(record()["finished"]) == {"prepare", "shard_0000", "reduce"}
    assert json.loads((folder / "confirmation_summary.json").read_text())["all_passed"] is False
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    copies = [relocated / f.name for f in unlock_files]
    for src, dest in zip(unlock_files, copies, strict=True):
        dest.write_bytes(src.read_bytes())
    for extra in ([], retry):
        for cli in (options, _live_options(copies, rehearsal_file, registry, relocated)):
            with pytest.raises(PermissionError, match="completed"):
                runner.main([*cli, *extra])


def test_cli_registry_override_is_test_only(tmp_path, monkeypatch):
    options = ["--output-dir", str(tmp_path)]
    assert runner.parse_args(options).reservation_registry == (
        PROJECT / "workflow/02_plan/.sealed_confirmation_v1_reservation.json")
    monkeypatch.setattr(sys, "argv", [str(RUNNER), *options, "--reservation-registry", str(tmp_path / "r")])
    with pytest.raises(PermissionError, match="unit tests"):
        runner.parse_args()


def test_input_path_guards_precede_authentication(tmp_path, monkeypatch):
    directory = tmp_path / "data"
    directory.mkdir()
    (tmp_path / "linked").symlink_to(directory, target_is_directory=True)
    for name in (CASE57.name, books.KF49_FILENAME):
        (directory / name).symlink_to(tmp_path / "unused")
    monkeypatch.setattr(Path, "open", _forbidden_open)
    monkeypatch.setattr(domains, "_require_unlock", _forbidden_open)
    for dry in (True, False):
        for folder in (directory, tmp_path / "linked", tmp_path / "case300"):
            with pytest.raises(PermissionError):
                domains.load_kf49_confirmation(folder, dry_run_dev=dry)
        for path in (directory / CASE57.name, tmp_path / "renamed.m", tmp_path / "linked" / CASE57.name):
            with pytest.raises(PermissionError):
                domains.load_pglib_confirmation_case(path, dry_run_dev=dry)
        with monkeypatch.context() as patch:
            patch.setattr(books, "KF49_FILENAME", "renamed.zip")
            with pytest.raises(PermissionError):
                domains.load_kf49_confirmation(tmp_path, dry_run_dev=dry)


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
    assert summary["rehearsal_eligible_for_live_unlock"] is False
    assert summary["frozen_predictor_sha256"] == study.file_sha256(predictor)
    assert summary["confirm_manifest_sha256"] == study.file_sha256(runner.MANIFEST)
    with pytest.raises(PermissionError, match="rehearsal"):
        domains.verify_confirmation_unlock(*unlock_files, dry_run_summary_path=folder / "confirmation_summary.json")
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
