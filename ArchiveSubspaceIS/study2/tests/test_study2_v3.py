"""Deterministic local tests only. No live inputs, reservation or qualification."""
import itertools
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.stats import binom, norm

ROOT = Path(__file__).resolve().parents[1]
CASE57 = ROOT.parent / "data" / "pglib_opf_case57_ieee.m"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from study2_is import domains, study2_source_provenance
from study2_is import adaptive_cv as cv, angle_sweep as angles, loao_v3 as loao, scoring_v3 as scoring
import run_study2_prospective as runner


def test_study2_imports_only_pure_frozen_kernels():
    import subprocess
    script = """
from pathlib import Path
import sys
root = Path(sys.argv[1])
sys.path[:0] = [str(root / "src"), str(root / "scripts"), str(root.parent / "src")]
import study2_is
import run_study2_prospective
forbidden = {
    "archive_subspace_is", "archive_subspace_is.safety_certificates",
    "archive_subspace_is.benchmarks.kf49_nonlinear",
    "archive_subspace_is.benchmarks.confirmation_domains",
}
assert not forbidden.intersection(sys.modules), forbidden.intersection(sys.modules)
frozen = root.parent / "src" / "archive_subspace_is"
loaded = {Path(module.__file__).resolve().relative_to(frozen).as_posix()
          for module in tuple(sys.modules.values()) if getattr(module, "__file__", None)
          and frozen in Path(module.__file__).resolve().parents}
assert loaded == {"subspace.py", "gates_and_estimators.py", "baselines.py"}, loaded
"""
    subprocess.run([sys.executable, "-B", "-c", script, str(ROOT)], check=True)


def test_radial_null_population_and_single_observation_risks():
    for p, truth in ((.005, 60.), (.01, 120.), (.02, 120. + 20*np.log(2))):
        cvar, active, risks = cv._radial_law(p, (1,))
        assert cvar == pytest.approx(truth)
        # A single nominal observation is the whole fitted upper tail.
        expected = (1-p)*truth**2 + p*((120-truth)**2 + 20**2)
        assert risks[1] == pytest.approx(expected)
        assert active == pytest.approx(
            truth**2 + 100*p*np.exp((100-2*truth)/20)*(40*truth+800))


@pytest.fixture(scope="module")
def grid57():
    return domains.load_study2_pglib_case(CASE57, domains.CASE57_SHA256)


def test_study2_makebdc_and_authentication(monkeypatch):
    import hashlib

    # A circulating shift in a mesh with transformer taps, noncontiguous
    # bus IDs, a non-first slack and non-default baseMVA. No fixture write.
    source = b"""
    mpc.baseMVA = 150;
    mpc.bus = [10 1 20 0 0 0 1 1 0 1 1 1.1 .9;
               41 3 50 0 0 0 1 1 0 1 1 1.1 .9;
               20 1 65 0 0 0 1 1 0 1 1 1.1 .9];
    mpc.gen = [41 100 0 0 0 1 100 1 200 0];
    mpc.branch = [
      10 41 0 0.2 0 200 200 200 1.1 4 1 -30 30; % shifted
      41 20 0 0.1 0 200 200 200 0 0 1 -30 30;
      20 10 0 0.3 0 200 200 200 0.9 -2 1 -30 30];
    """
    path = Path("synthetic_shifted.m")
    with monkeypatch.context() as context:
        context.setattr(Path, "read_bytes", lambda self: source)
        with pytest.raises(ValueError, match="SHA-256"):
            domains.load_study2_pglib_case(path, "0" * 64)
        g = domains.load_study2_pglib_case(path, hashlib.sha256(source).hexdigest())
        for invalid in (source.replace(b"41 3 50", b"41 1 50"),
                        source.replace(b"1 200 0]", b"1 200 250]"),
                        source.replace(b"0 200 200", b"0 0 200"),
                        source.replace(b"1 -30 30", b"0 -30 30", 2)):
            context.setattr(Path, "read_bytes", lambda self: invalid)
            with pytest.raises(ValueError):
                domains.load_study2_pglib_case(path)
    incidence = np.array([[1., -1., 0.], [0., 1., -1.], [-1., 0., 1.]])
    angles = np.array([[.01, 0., -.03], [.08, 0., .02], [.04, 0., .09]])
    flow = 150 * (angles @ incidence.T - np.deg2rad([4., 0., -2.])) / [.22, .1, .27]
    injections = flow @ incidence
    assert abs(g.f_shift).max() > 1.
    assert abs(injections @ g.PTDF.T + g.f_shift - flow).max() < 1e-11
    for bound, degrees in ((g.flow_min_ang, -30.), (g.flow_max_ang, 30.)):
        np.testing.assert_allclose(bound, 150 * np.deg2rad(degrees - np.array([4, 0, -2]))
                                   / [.22, .1, .27])


def test_two_bus_angle_limit_binds_dispatch_corrective_and_witness(monkeypatch):
    source = b"""
    mpc.baseMVA = 100;
    mpc.bus = [1 3 0 0 0 0 1 1 0 1 1 1.1 .9;
               2 1 70 0 0 0 1 1 0 1 1 1.1 .9];
    mpc.gen = [1 70 0 0 0 1 100 1 500 0];
    mpc.branch = [1 2 0 .5 0 200 200 200 0 0 1 -10 10];
    """

    def load(limits):
        monkeypatch.setattr(Path, "read_bytes", lambda self: source.replace(b"-10 10", limits))
        return domains.load_study2_pglib_case("angle.m")

    for invalid in (b"", b"-10", b"10 -10", b"20 20", b"nan 10", b"-361 10", b"-10 10 20"):
        with pytest.raises(ValueError):
            load(invalid)
    g = load(b"-10 10")
    assert np.rad2deg(70 * .5 / 100) == pytest.approx(20.0535, abs=5e-5)
    assert g.flow_max_ang[0] == pytest.approx(200 * np.deg2rad(10))
    assert g.flow_min_ang[0] == -g.flow_max_ang[0]
    with pytest.raises(RuntimeError, match="dispatch"):
        domains.OPFTask(g, g.bus[:, 2], np.ones(1))
    # Start from a feasible day. Even 35 MW breaches the hard angle
    # bound by less than the 5% thermal allowance. The audit uses 70 MW.
    for grid, binds in ((g, True), (load(b"-360 360"), False)):
        task = domains.OPFTask(grid, np.array([0., 30.]), np.ones(1))
        z = np.array([[0.], [5.], [40.]]) / task.shock[0, 0]
        losses = task.evaluate_policies(z)
        assert losses.shape == (3, 6) and not losses[0].any()
        assert ((losses[1:] > 0) == binds).all()


def test_case57_all_policy_rows_and_topology_shift(grid57):
    t = domains.make_task("2A_rare", 7, 0, grid=grid57)
    assert t.d == 42 and set(grid57.zones) == {0, 1, 2}
    # Co-locate the reduction in demand with the generator redispatch.
    # This preserves every base flow while exhausting the fast-up plan's
    # tighter downward margin. A base-loss mask would misclassify row 1.
    delta = (grid57.Cg @ (t.policies[0].lower - t.pg0))[grid57.active] * .99
    z = np.linalg.solve(t.shock, delta)
    Z = np.stack((np.zeros(t.d), z))
    loss = t.evaluate_policies(Z)
    assert loss.shape == (2, 6) and not loss[0].any()
    assert loss[1, 0] == 0 and loss[1, 4] > 0
    assert t.solver["witnesses"] + t.solver["aggregate_shortfalls"] + sum(
        v for k, v in t.solver.items() if k.startswith("corrective_") and k.endswith("_accepted")
    ) == 6 * len(Z)
    assert np.array_equal(t.evaluate(Z), loss[:, 0])
    assert not t.solver["unresolved"] and t.solver["max_residual_mw"] <= 1e-8
    outage = domains.topology_n2(grid57)
    assert domains.topology_n2(grid57) is outage
    assert len(outage.outage) == 2 and len(outage.branch) == len(grid57.branch) - 2
    # Changing thermal ratings cannot affect a topology-only outage.
    from dataclasses import replace
    lines = grid57.branch.copy()
    lines[:, 5] = lines[::-1, 5]
    assert domains.topology_n2(replace(grid57, branch=lines)).outage == outage.outage


def test_regional_contracts_redistribute_reserves_and_interruption_cost(grid57):
    # This dispatch leaves upward headroom in all three zones.
    task = domains.make_task(scoring.RARE, 7, 1, grid=grid57)
    regional = task.policies[1:4]
    load = np.bincount(grid57.zones, weights=task.Pd)
    for zone, policy in enumerate(regional):
        assert np.argmin(policy.penalty) == zone
        assert np.argmax(policy.carrying / load) == zone
        assert policy.premium == pytest.approx(policy.carrying.sum())
    assert np.ptp([p.lower for p in regional], axis=0).max() > 0
    assert np.ptp([p.upper for p in regional], axis=0).max() > 0
    # Identical MW shortage, concentrated in a different region on each
    # row. A common scalar penalty would make the rows indistinguishable.
    required = max(p.upper.sum() for p in regional) + 100.
    z = []
    for zone in range(3):
        delta = -task.Pd[grid57.active].copy()
        delta[np.flatnonzero(grid57.zones[grid57.active] == zone)[0]] += required
        z.append(np.linalg.solve(task.shock, delta))
    assert np.array_equal(task.evaluate_policies(z)[:, 1:4].argmin(axis=1), np.arange(3))


def test_corrective_solver_fallback_and_unresolved(monkeypatch):
    from types import SimpleNamespace
    original = domains.linprog
    attempts = []

    def retry(*args, **kwargs):
        assert kwargs["options"]["threads"] == 1
        attempts.append((kwargs["method"], kwargs["options"]["primal_feasibility_tolerance"]))
        if len(attempts) < 5:
            return SimpleNamespace(success=False, message="forced retry")
        return original(*args, **kwargs)

    # t >= .5 + pg0, pg0 + pg1 = .5, so the optimum is exactly .5.
    args = (np.array([0., 0., 1.]), np.array([[1., 0., -1.], [-1., 0., -1.]]),
            np.array([-.5, 2.5]), np.array([1., 1., 0.]), .5,
            np.zeros(3), np.array([1., 1., 4.]))
    monkeypatch.setattr(domains, "linprog", retry)
    ledger = domains._ledger()
    assert domains._solve(*args, ledger, .05)[-1] == pytest.approx(.5)
    assert [v for _, v in attempts[:-1]] == [1e-8] * 4
    assert attempts[-1] == ("highs-ds", 1e-6)
    assert ledger["fallback_attempts"] == 4 and ledger["corrective_final_ds_accepted"] == 1
    monkeypatch.setattr(domains, "linprog",
                        lambda *a, **k: SimpleNamespace(success=False, message="failed"))
    with pytest.raises(RuntimeError, match="HiGHS retries"):
        domains._solve(*args, ledger, .05)
    assert ledger["unresolved"] == 1


@pytest.mark.skipif(not Path("/proc/self/task").exists(), reason="Linux native thread count")
def test_highs_dispatch_stays_single_threaded():
    import subprocess
    script = """
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import run_study2_prospective as worker
grid = worker.domains.load_study2_pglib_case(worker.CASE57, worker.domains.CASE57_SHA256)
threads = Path('/proc/self/task')
assert len(list(threads.iterdir())) == 1
worker.domains.make_task('2A_rare', 7, 0, grid=grid)
assert len(list(threads.iterdir())) == 1
"""
    subprocess.run([sys.executable, "-B", "-c", script, str(ROOT / "scripts")], check=True)


def test_supply120_epigraph_complete_recourse():
    from scipy.optimize import linprog
    task = domains.Supply120Task(seed=23, c0=25.)
    p = task.policies[0]
    assert task.d == 120 and np.allclose(task.corr.diagonal(), 1.)
    assert np.allclose(task.shock @ task.shock.T, task.L_120 @ task.L_120.T)
    rng = np.random.default_rng(584)
    Z = rng.standard_normal((16, 120))
    deficits = np.vstack((task.deficits(Z), rng.uniform(0., 30., (10, 6)),
                          np.zeros(6), np.full(6, 150.)))
    value = domains.expedite_cost(deficits, p.k1, p.k2)
    # Independent epigraph formulation. Six regional variables each
    # dominate the three affine pieces of their overtime cost.
    A = np.zeros((19, 9))
    A[0, :3] = -1.
    A[1:, 3:] = -np.tile(np.eye(6), (3, 1))
    bounds = [(0., p.k1), (0., p.k2)] + [(0., None)] * 7
    for u, expected in zip(deficits, value):
        rhs = np.r_[-u.sum(), -.5*u, 16 - 2.5*u, 70 - 5.5*u]
        result = linprog(np.r_[1.5, 4., 12., np.ones(6)], A, rhs,
                         bounds=bounds, method="highs")
        assert result.success and abs(result.fun - expected) < 1e-11
    assert value[-2] == 0 and 0 < value[-1] < np.inf
    panel = task.evaluate_policies(Z)
    assert np.array_equal(panel[:, 0], task.evaluate(Z))
    for j in range(6):
        assert np.array_equal(panel[:, j], np.maximum(0., task.recourse_cost(Z, j) - task.c0))


def test_disjoint_calibration_and_coast_reversal(grid57):
    audit = domains.calibrate("2A_rare", 419, grid=grid57, n_days=2, draws=32, smoke=True)
    history = sorted(audit["history"], key=lambda x: x["sigma"])
    assert (np.diff([pt["rate"] for pt in history]) >= 0).all()
    assert audit["bracket"][1] - audit["bracket"][0] <= 1e-6
    assert .015 <= audit["rate"] <= .035 and not audit["eligible"]
    assert len(set(audit["shock_sha256"])) == 2 and audit["tolerance"] > 0
    with pytest.raises(ValueError, match="Calibration reuse"):
        domains.make_task("2A_rare", 419, 0, audit, grid=grid57)
    b = domains.calibrate("2B_supply120_nl", 88, n_days=8, draws=32, smoke=True)
    assert .015 <= b["rate"] <= .035 and b["c0"] > 0 and not b["eligible"]
    assert len(set(b["winners"])) == b["winner_diversity"] >= 2
    a = domains.make_task("2B_supply120_nl", 89, 0, b)
    shifted = domains.make_task("2B_supply120_nl", 89, 0, b, shift=True)
    assert np.array_equal(a.profile, shifted.profile)
    Z = np.random.default_rng(119).standard_normal((16, 120))
    assert not np.array_equal(a.recourse_cost(Z), shifted.recourse_cost(Z))
    storm = np.linalg.solve(a.shock, np.full(120, 4.))
    panel = a.evaluate_policies(np.stack([np.zeros(120), storm]))
    assert not panel[0].any() and (panel[1] > 0).all() and np.isfinite(panel).all()
    assert (a.premiums[1:] > 0).all()


def test_local_per_draw_timings(grid57, capsys):
    from time import perf_counter
    rng = np.random.default_rng(411)
    tasks = (("case57", domains.make_task("2A_rare", 7, 0, grid=grid57)),
             ("Supply-120-NL", domains.Supply120Task(seed=11, c0=150.)))
    for name, task in tasks:
        Z = rng.standard_normal((128, task.d))
        times, lp_counts = [], []

        def correction_count():
            return sum(v for k, v in task.solver.items()
                       if k.startswith("corrective_") and k.endswith("_accepted"))

        for evaluate in (task.evaluate, task.evaluate_policies):
            evaluate(Z[:4])
            elapsed = []
            before = correction_count()
            for _ in range(5):
                start = perf_counter()
                loss = evaluate(Z)
                elapsed.append(perf_counter() - start)
            times.append(np.median(elapsed) * 1e6 / len(Z))
            lp_counts.append((correction_count() - before) // len(elapsed))
            assert np.isfinite(loss).all()
        with capsys.disabled():
            print(f"\n{name} median microseconds/draw over 5 x {len(Z)} rows "
                  f"single={times[0]:.3f}, all six={times[1]:.3f}, corrective LPs/batch={lp_counts}")


def test_source_isolation():
    proof = study2_source_provenance()
    assert proof["source_code_sha"] == "1b7fd67c690b9f9c161508efeff1f22d8c8d340c1c4891cbde00aa4dae0ac360"
    assert proof["confirm_code_sha"] == "ba6e4ccf1d2d2663f28964502cab05622fc3417438b71a7938732644e49d9480"
    assert set(proof["source_sha256"]) == {str(p.relative_to(ROOT)) for d in ("src", "scripts")
                                          for p in (ROOT / d).rglob("*.py")}
    assert len(proof["source_sha256"]) == 7


def test_mini_rehearsal_shard_equivalence_and_replay(tmp_path, monkeypatch):
    summaries = []
    for count in (1, 4):
        folder = tmp_path / str(count)
        args = ["--mode", "rehearsal", "--num-shards", str(count), "--case-path", str(CASE57),
                "--opf-replay-block-size", "16" if count == 1 else "1",
                "--out-dir", str(folder), "--stage"]
        runner.main([*args, "prepare"], mini=True)
        progress = folder / "prepare_progress"
        digests = runner.read(folder / "prepared.json")["checkpoint_sha256"]
        assert len(digests) == 2 * len(scoring.REGIMES)
        total = 0
        for regime in scoring.REGIMES:
            for phase in ("calibration", "archive"):
                name = f"{regime}.{phase}.json"
                checkpoint = runner.read(progress / name, digests[name])
                cal = checkpoint["calibration"]
                ledger = checkpoint.get("ledger", [])
                assert checkpoint["sigma"] == cal.get("rel_sigma")
                assert checkpoint["c0"] == cal.get("c0")
                assert checkpoint["resolved_winners"] == cal["resolved_winners"]
                calls = cal["policy_calls"] + sum(row["policy_calls"] for row in ledger)
                assert checkpoint["policy_evaluations"] == calls
                assert checkpoint["completed_policy_evaluations"] == total + calls
                assert checkpoint["solver_fallbacks"] == sum(
                    row["solver"].get("fallback_attempts", 0) for row in [cal, *ledger])
            total += calls
        with pytest.raises(FileExistsError):
            runner.main([*args, "prepare"], mini=True)
        for j in reversed(range(count)):
            runner.main([*args, "shard", "--shard-index", str(j)], mini=True)
        if count == 4:
            records = [runner.read(p) for p in (folder / "shards").glob("*.items/*.json")]
            for group in ("scalar", "rs", "shift"):
                parts = sorted((d for d in records if d["item_key"][:2] == [scoring.RARE, group]),
                               key=lambda d: d["item_key"][3])
                assert [d["item_key"][3:] for d in parts] == [[0, 1], [1, 2]]
                assert ["reference" in d["item"] for d in parts] == [True, False]
                assert parts[0]["index"] != parts[1]["index"]
        with pytest.raises(FileExistsError):
            runner.main([*args, "shard"], mini=True)
        runner.main([*args, "reduce"], mini=True)
        with pytest.raises(PermissionError):
            runner.main([*args, "reduce"], mini=True)
        path = folder / "summary.json"
        summaries.append(path.read_bytes())
        doc = runner.read(path)
        assert not doc["rehearsal_eligible_for_live_unlock"]
        assert set(doc["gates"]) == {f"S2-{k}" for k in range(1, 6)}
        assert doc["gates"]["S2-1"]["ledger"]["passed"]
        assert doc["gates"]["S2-1"]["coverage"]["passed"]
        assert len(doc["gates"]["S2-5"]["prediction_rows"]) == 7
        assert set(doc["gates"]["S2-4"]["regimes"]) == {scoring.RARE, scoring.SUPPLY}
        with pytest.raises(PermissionError):
            runner._rehearsal_proof(path, runner.read(runner.MANIFEST, runner.MANIFEST_SHA))
    assert summaries[0] == summaries[1]
    # Changing one completion record invalidates the reduction even if
    # the top-level shard documents and their receipts are intact.
    reservation = runner.read(folder / "reservation.json")
    archives, batch = runner._checkpoint(folder, reservation)
    target = folder / "shards" / "shard_0000.items" / "000000.json"
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: original(p) + (b" " if p == target else b""))
    with pytest.raises(PermissionError, match="Evidence mismatch"):
        runner._reduce(folder, reservation, archives, batch)


def test_manifest_and_receipt_custody(tmp_path):
    altered = tmp_path / "altered.json"
    altered.write_bytes(runner.MANIFEST.read_bytes() + b" ")
    with pytest.raises(PermissionError, match="Evidence mismatch"):
        runner.main(["--mode", "rehearsal", "--stage", "prepare", "--manifest", str(altered),
                     "--out-dir", str(tmp_path)], mini=True)
    receipt = tmp_path / "receipt.json"
    digest = runner.publish(receipt, dict(stage="prepare"))
    with pytest.raises(FileExistsError):
        runner.publish(receipt, dict(stage="reduce"))
    with pytest.raises(PermissionError):
        runner.read(receipt, "a"*64)
    assert runner.read(receipt, digest)["stage"] == "prepare"
    runner.publish(tmp_path / "prepared.json", dict(reservation={"num_shards": 1}))
    with pytest.raises(PermissionError, match="another reservation"):
        runner._checkpoint(tmp_path, {"num_shards": 2})
    with pytest.raises(PermissionError):
        runner.configuration({}, "live", True)


def test_live_requires_independent_matching_acquisition_before_reservation(tmp_path, monkeypatch):
    import json
    manifest = runner.read(runner.MANIFEST, runner.MANIFEST_SHA)
    source = manifest["domains_and_regimes"]["2A_case200_activ"]
    assert source["all_policies_evaluated_every_rs_and_policy_calibration_scenario"]
    assert source["acquisition_receipt"]["required_for_live"]
    case = tmp_path / Path(source["source_url"]).name
    data = b"synthetic bytes, deliberately not a MATPOWER case"
    case.write_bytes(data)
    path = tmp_path / "acquisition.json"
    folder = tmp_path / "out"
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "RESERVATION", tmp_path / "lock")
    monkeypatch.setattr(runner, "_rehearsal_proof", lambda *a, **k: "fixture")
    monkeypatch.setattr(domains, "load_study2_pglib_case",
                        lambda *a: pytest.fail("Unverified asset reached parser"))
    args = ["--mode", "live", "--stage", "prepare", "--case-path", str(case),
            "--out-dir", str(folder), "--rehearsal-summary", "fixture"]
    with pytest.raises(SystemExit):
        runner.main(args)
    args += ["--acquisition-receipt", str(path)]
    with pytest.raises(PermissionError, match="acquisition receipt"):
        runner.main(args)
    good = dict(source_url=source["source_url"], pglib_version="v23.07",
                asset_sha256=runner.sha(data), byte_size=len(data), acquired_at="2026-12-30T01:00:00Z")
    for changes in (dict(source_url="unregistered"), dict(pglib_version="v1"), dict(asset_sha256="0"*64),
                    dict(asset_sha256="invalid"), dict(byte_size=len(data)+1), dict(byte_size=0),
                    dict(acquired_at=""), dict(acquired_at=None)):
        path.write_text(json.dumps(dict(good, **changes)))
        with pytest.raises(PermissionError, match="acquisition receipt"):
            runner.main(args)
        assert not folder.exists() and not runner.RESERVATION.exists()
    path.write_text(json.dumps(good, indent=2))
    cfg = runner.configuration(manifest, "live", False)
    verified = runner._reservation(runner.parse_args(args), cfg, manifest, folder)
    assert verified["case_sha256"] == good["asset_sha256"]
    assert verified["acquisition_receipt"]["receipt_sha256"] == runner.sha(path.read_bytes())


@pytest.mark.parametrize("name,stage", [("reservation.json", "reservation"),
                                        ("prepare.claim.json", "prepare_claim")])
def test_prepare_publication_failure_before_grid_load(tmp_path, monkeypatch, name, stage):
    publish = runner.publish

    def fail_once(path, doc):
        if path.name == name:
            raise OSError("injected publication failure")
        return publish(path, doc)

    monkeypatch.setattr(runner, "publish", fail_once)
    with pytest.raises(OSError, match="injected publication failure"):
        runner.main(["--mode", "rehearsal", "--out-dir", str(tmp_path), "--stage", "prepare"], mini=True)
    failure = runner.read(tmp_path / "prepare.failed.json")
    assert failure["failing_regime"] is None and failure["failing_sub_stage"] == stage
    assert failure["completed_regimes"] == [] and failure["completed_policy_evaluations"] == 0
    assert failure["exception_type"] == "OSError"


def test_prepare_failure_preserves_first_regime_and_bisection_coordinates(tmp_path, monkeypatch):
    evaluate = domains.OPFTask.evaluate
    task_id = domains.task_identifier(scoring.COMMON, 20309901, 1)
    midpoint = (.05 + .90) / 2
    directory = tmp_path / "prepare_progress"
    first = scoring.RARE

    def fail_at_midpoint(task, z):
        if task.task_id == task_id and task.rel_sigma == midpoint:
            # Both receipts must be durable before the second regime fails.
            assert runner.read(directory / f"{first}.calibration.json")["policy_evaluations"] == 1792
            assert runner.read(directory / f"{first}.archive.json")["policy_evaluations"] == 2176
            raise RuntimeError("injected calibration failure")
        return evaluate(task, z)

    monkeypatch.setattr(domains.OPFTask, "evaluate", fail_at_midpoint)
    args = ["--mode", "rehearsal", "--out-dir", str(tmp_path), "--stage"]
    with pytest.raises(RuntimeError, match="injected calibration failure"):
        runner.main([*args, "prepare"], mini=True)
    failure = runner.read(tmp_path / "prepare.failed.json")
    assert failure["completed_regimes"] == [first]
    assert failure["failing_regime"] == scoring.COMMON
    assert failure["failing_sub_stage"] == "calibration_bisection"
    assert failure["failing_task_id"] == task_id
    assert failure["failing_bisection_point"] == midpoint
    assert failure["exception_type"] == "RuntimeError"
    assert failure["exception_message"] == "injected calibration failure"
    # Two endpoints on two days plus day zero at the first midpoint.
    assert failure["completed_policy_evaluations"] == 2176 + 5 * 32
    assert set(failure["checkpoint_sha256"]) == {f"{first}.calibration.json", f"{first}.archive.json"}
    for name, digest in failure["checkpoint_sha256"].items():
        checkpoint = runner.read(directory / name, digest)
        assert failure["calibration_ledgers"] == {first: checkpoint["calibration"]}
    assert not (tmp_path / "prepared.json").exists()
    with pytest.raises(PermissionError, match="terminal reservation"):
        runner.main([*args, "shard"], mini=True)


@pytest.mark.parametrize("phase,arm,replay", [("reference", "reference_bank", None),
                                              ("integration", scoring.MC, 0)])
def test_failure_keeps_earlier_ledger_and_exact_coordinates(tmp_path, monkeypatch, phase, arm, replay):
    args = ["--mode", "rehearsal", "--out-dir", str(tmp_path), "--stage"]
    runner.main([*args, "prepare"], mini=True)
    cfg = runner.read(tmp_path / "reservation.json")["config"]
    plan = runner._shard_plan(cfg, 1, 16)[0]
    assert plan[1][:2] == (scoring.RARE, "rs")
    evaluate = domains.OPFTask.evaluate_policies

    def fail_on_rs(task, z):
        values = evaluate(task, z)
        if len(z) == (32 if phase == "reference" else 256):
            values[17, 4] = np.nan
        return values

    monkeypatch.setattr(domains.OPFTask, "evaluate_policies", fail_on_rs)
    with pytest.raises(ValueError, match=f"Invalid {phase} losses"):
        runner.main([*args, "shard"], mini=True)
    failure = runner.read(tmp_path / "shard_0000.failed.json")
    assert failure["item_key"] == list(plan[1]) and failure["task_id"] == runner._task_id(plan[1], cfg)
    assert (failure["phase"], failure["arm"], failure["replay"]) == (phase, arm, replay)
    assert failure["policy"] == 4 and failure["scenario"] == 17 and "ValueError" in failure["exception"]
    digest, = failure["completed_item_sha256"]
    path, = (tmp_path / "shards" / "shard_0000.items").glob("*.json")
    done = runner.read(path, digest)
    assert done["state"] == "completed" and done["item_key"] == list(plan[0])
    assert done["item"]["solver"]["dispatch_primary_accepted"] == 1
    assert not (tmp_path / "shard_0000.json").exists()
    for stage in ("shard", "reduce"):
        with pytest.raises(PermissionError, match="terminal reservation"):
            runner.main([*args, stage], mini=True)


def test_opf_block_plan_coverage_and_balance():
    manifest = runner.read(runner.MANIFEST, runner.MANIFEST_SHA)
    cfg = runner.configuration(manifest, "live", False)
    args = ["--mode", "rehearsal", "--stage", "prepare", "--out-dir", "fixture"]
    assert runner.parse_args(args).opf_replay_block_size == 16
    with pytest.raises(SystemExit):
        runner.parse_args([*args, "--opf-replay-block-size", "0"])
    for count in [1, 4, *range(48, 129), 197]:
        limit = 7 if count == 197 else 16
        shards = runner._shard_plan(cfg, count, limit)
        assert len(shards) == count
        workloads = []
        coverage = {key: [] for key in runner.work_plan(cfg)}
        for shard in shards:
            calls = 0
            for r, g, i, start, stop in shard:
                coverage[r, g, i].append((start, stop))
                if r == scoring.SUPPLY or g == "null":
                    continue
                assert 0 < stop - start <= limit
                per_replay = dict(rs=17*256*6, scalar=22*896, shift=5*896)[g]
                calls += per_replay * (stop - start)
                if start == 0:
                    calls += cfg["replays"]["reference_bank"] * (6 if g == "rs" else 1)
            workloads.append(calls)
        for (_, g, _), intervals in coverage.items():
            cursor = 0
            for start, stop in sorted(intervals):
                assert start == cursor
                cursor = stop
            assert intervals and cursor == cfg["replays"].get(g, 0)
        assert sum(workloads) == 95882880
        if count <= 128:
            assert np.ptp(workloads) < .01 * np.mean(workloads)


def test_group_validation_and_unbiased_row_squares():
    rng = np.random.default_rng(1234)
    archive = []
    for i in range(12):
        z = rng.normal(size=(2048, 3))
        archive.append((np.vstack([z, -z]), np.zeros(4096), np.tile(2048*i + np.arange(2048), 2)))
    pairs = loao.validate_archive(archive)
    assert all(p.shape == (2048, 2) for p in pairs)
    with pytest.raises(ValueError, match="share"):
        loao.validate_archive([archive[0], *archive[:-1]])
    archive[-1][0][0, 0] += 1
    with pytest.raises(ValueError, match="antithetic"):
        loao.validate_archive(archive)

    # Enumerate IID pair draws. The population mean is 1.5 and E[h²] is 3.5.
    stats = []
    for labels in itertools.product([0, 1], repeat=3):
        x = np.array([[0., 1.], [2., 3.]])[list(labels)]
        w = np.where(x == 0, 2., 6/7)
        stats.append(loao.pair_u_statistic(x, w))
    assert np.mean([s["D"] for s in stats]) == pytest.approx(1.5**2)
    assert np.mean([s["N_P"] for s in stats]) == pytest.approx(3.5 - 1.5**2)
    assert np.mean([s["N_Q"] for s in stats]) == pytest.approx(3.5 * 6/7 - 1.5**2)
    assert stats[0]["pair_ess"] == pytest.approx(3.)
    assert stats[0]["largest_pair_share"] == pytest.approx(1/3)


def test_pooled_directions_and_locked_failure_policy():
    a = {k: dict(N_P=2., N_Q=.5) for k in loao.METRICS}
    b = {k: dict(N_P=4., N_Q=2.5) for k in loao.METRICS}
    pool = loao._pool([a, b], False)
    assert pool["scores"]["256"]["hinge"] == pytest.approx(256/232 * .5)
    b["hinge"]["N_P"] = -2
    assert loao._pool([a, b], False)["scores"]["256"]["hinge"] is None
    assert loao.select_basis([1]*12, [.6]*7 + [1]*5)["selected"] == "A"
    assert loao.select_basis([1]*12, [.6]*6 + [1]*6)["selected"] == "R"
    assert loao.select_basis([1]*12, [.91]*12)["selected"] == "R"
    result = loao.select_basis([1]*12, [.5]*11 + [None])
    assert result["selected"] == "R" and not result["selection_supported"]
    grid = {.1: dict(hinge=.1, p_cv=1.16), .25: dict(hinge=.4, p_cv=1.1),
            .5: dict(hinge=.4, p_cv=1.15), .75: dict(hinge=.7, p_cv=.8)}
    route = loao.route_objectives(grid)
    assert route["decoupled_p"] == "mc_full" and route["joint"] == .5
    assert loao.route_objectives({.1: dict(hinge=1., p_cv=.9)})["joint"] == "mc_full"
    assert loao.route_objectives({.1: dict(hinge=None, p_cv=.9)})["decoupled_p"] == .1
    assert loao.route_objectives({})["joint"] == "mc_full"


def _fit():
    R = loao.Basis(np.eye(6)[:, :1], np.array([[1.2], [2.2]]), np.array([.8, .2]))
    A = loao.Basis(np.eye(6)[:, 1:3], np.array([[1., -1.]]), np.ones(1))
    return dict(R=R, A=A, matched=R, decision=dict(selected="R", routes={
        str(b): dict(joint=.25, decoupled_p="mc_full") for b in (128, 256, 512)}))


def test_all_sign_vertices_and_held_out_scores():
    rng = np.random.default_rng(3)
    basis = loao.Basis(np.eye(6)[:, :2], rng.normal(size=(6, 2)), np.full(6, 1/6))
    z = rng.normal(size=(16, 6))
    z = np.vstack((z, -z))
    loss = np.maximum(z[:, 0], 0.)
    idx = np.arange(32).reshape(2, 16).T
    cell = loao._score_arm(basis, z, loss, idx)["grid"]["0.1"]
    assert cell["extreme_sign_envelope"]["n_vertices"] == 64
    assert cell["extreme_sign_envelope"]["abstention_included"]
    for j, (train, test) in enumerate((np.split(idx, 2), np.split(idx, 2)[::-1])):
        direction = cell["directions"][j]
        assert direction["eta"] == loss[train].max()
        assert direction["p_raw"]["contributing_pairs"] == len(test)
        assert direction["extreme_sign_envelope"]["p_raw"] >= .5
        assert 0 <= direction["slope"] <= .5
    assert len(cell["half_split_signed"]["directions"]) == 2


def test_mixture_full_density_and_expectation():
    fit = _fit()
    r, a = fit["R"], fit["A"]
    modes, pi = loao.q_sym_sqrt(r)
    np.testing.assert_allclose(pi, [1/3, 1/6, 1/3, 1/6])
    z, w = loao.fixed_50_50_ra_mixture(r, a, 16384, np.random.default_rng(5))
    # Independent full-space calculation. The orthogonal coordinates cancel.
    def density_ratio(arm):
        mu, weights = loao.q_sym_sqrt(arm)
        y = z @ arm.U
        return (np.prod(norm.pdf(y[:, None, :], mu, 1.15), axis=2) @ weights
                / np.prod(norm.pdf(y), axis=1))
    q_over_p = .1 + .45 * (density_ratio(r) + density_ratio(a))
    np.testing.assert_allclose(q_over_p * w, 1., rtol=1e-14, atol=1e-14)
    assert abs(np.mean(q_over_p * w) - 1.) < 1e-15
    assert abs(w.mean() - 1.) < 4 * w.std() / np.sqrt(len(w))
    assert w.max() <= 10 and w.min() > 0
    for alpha in (.1, .25, .50, .75, 1.):
        z, w = loao.fixed_50_50_ra_mixture(r, a, 128, np.random.default_rng(13), alpha)
        assert np.max(abs(w * loao.ra_density_ratio(z, r, a, alpha) - 1.)) < 1e-15


def test_crossfit_conditional_expectation_and_unclipped_outputs():
    estimates = []
    for hit in itertools.product([0., 1.], repeat=4):
        weights = np.where(hit, 1.5, .5)
        row = cv.adaptive_cv(hit, weights)
        estimates.append(row["p_cv_adaptive"])
        assert row["weight_identity_error"] < 1e-12
    assert np.mean(estimates) == pytest.approx(.75, abs=1e-15)
    assert max(estimates) > 1.
    loss, w = np.zeros(112), np.ones(112)
    loss[0], w[0], w[56:] = 1., 10., .5
    row = cv.adaptive_cv(loss, w, n0=16)
    assert row["fold_slopes"] == (10/56, 0.)
    assert row["zero_slope_count"] == 1
    assert row["p_cv_adaptive"] == pytest.approx((10/56 + .5 * 10/56) / 2)
    assert row["p_cv_old001"] == pytest.approx((10/56 + .005) / 2)
    assert row["n_calls_used"] == 128 and row["n2"] == 112
    assert cv.adaptive_cv(loss, np.ones(112), alpha=1)["fold_slopes"] == (0., 0.)
    with pytest.raises(ValueError):
        cv.adaptive_cv(loss[:-1], w[:-1])


@pytest.mark.parametrize("B,n0,h", [(128, 16, 3), (256, 24, 4), (512, 24, 4)])
def test_exact_probability_certificate_and_null_branches(B, n0, h):
    from math import comb
    for p, alpha in itertools.product([.005, .01, .02], [.10, .25, .5, .75, 1.]):
        c = cv.adaptive_cv_exact_null_certificate(p, B, n0, h, alpha)
        assert c["activation_probability"] == pytest.approx(binom.sf(h-1, n0, p))
        assert c["R_raw_upper"] <= c["R_cv_upper"] < 1.209
        assert c["F"] < 13.825
    assert B/(B-n0) * (1 + comb(n0, h) * .02**h * 12.825) < 1.209
    for alpha in (.1, "mc_full"):
        progress = {}
        v = cv.verify_stratified_exact_null_v3(
            _fit(), .01, B, np.random.default_rng(12), alpha=alpha, uncond_replays=4,
            replays_per_k=2, k_values=[h, h+2], progress=progress)
        assert progress == (dict(phase="forced", replay=0) if alpha == "mc_full"
                            else dict(phase=f"stratum_{h+2}", replay=1))
        assert v["orthogonality"] < 1e-12 and v["invariance"]
        assert v["forced_activation"] and v["offline_bypass"]
        assert v["cp_lcl95"] < .95 and not v["passed"]
        if alpha == "mc_full":
            assert v["deployed_bypass"] and set(v["ratios"].values()) == {1.}
        else:
            assert v["remainder"]["skipped_mass"] == pytest.approx(binom.pmf(h+1, n0, .01))
            assert v["remainder"]["mse_upper"]["p_cv_adaptive"] == pytest.approx(
                v["certificate"]["F"] * .01 * .99 / (B - n0))


class _Toy:
    d = 6
    gamma = 0.

    def evaluate(self, z):
        return np.maximum(0., z[:, 0] + .8 * z[:, 1] + .1)

    def evaluate_policies(self, z):
        return np.maximum(self.evaluate(z)[:, None] - .02 * np.arange(6), 0.)


@pytest.mark.parametrize("arm,phase", [("crude_mc", "integration"), ("v3_auto", "pilot")])
def test_policy_evaluation_failure_location(arm, phase):
    class Broken(_Toy):
        def evaluate_policies(self, z):
            error = RuntimeError("simulation failure")
            error.policy, error.scenario = 4, 7
            raise error

    with pytest.raises(RuntimeError, match="simulation failure") as raised:
        cv.run_estimator(Broken(), 128, np.random.default_rng(3), _fit(), arm, policies=True)
    error = raised.value
    assert (error.phase, error.policy, error.scenario) == (phase, 4, 7)


@pytest.mark.parametrize("selected", ["R", "A"])
def test_auto_stream_identity_pilots_and_noninferiority(selected):
    fit = _fit()
    fit["decision"]["selected"] = selected
    panels = []
    for i in range(3):
        rows = {name: [] for name in (scoring.MC, scoring.R, scoring.A, scoring.AUTO)}
        for j in range(4):
            for arm in rows:
                rng = np.random.default_rng([5, i, j])
                rows[arm].append(cv.run_estimator(_Toy(), 256, rng, fit, arm))
        assert rows[scoring.AUTO] == rows[scoring.R if selected == "R" else scoring.A]
        panels.append(rows)
    refs = [scoring.reference_bank(_Toy().evaluate(np.random.default_rng(i).normal(size=(240, 6))),
                                   0., i, 64) for i in range(3)]
    _, risks = scoring._performance(panels, refs, 17, 64)
    comparison = scoring._basis(risks["cvar_99"], True)[f"auto_over_{selected}"]
    assert comparison["estimate"] == comparison["lcl95"] == comparison["ucl95"] == 1.
    for alpha in (.1, .25, .5, .75, .89, 1.):
        row = cv.run_estimator(_Toy(), 128, np.random.default_rng(41), fit, alpha=alpha, policies=True)
        assert row["n_calls_used"] == 128 and row["total_calls"] == 6*128
        assert row["n0"] == (0 if alpha == 1 else 16)
        assert row["alpha_eff"] == alpha
        assert row["weight_identity_error"] < 1e-12 and not row["ru_violations"]
    row = cv.run_estimator(_Toy(), 256, np.random.default_rng(21), fit, scoring.FREQ)
    assert row["offline_bypass"] and row["n2"] == 256 and row["zero_slope_count"] == 2


def test_rank_zero_empty_modes_and_nominal_controls():
    fit = _fit()
    for k in (0, 1):
        empty = loao.Basis(np.eye(6)[:, :k], np.empty((0, k)), np.empty(0))
        fit["R"] = empty
        row = cv.run_estimator(_Toy(), 256, np.random.default_rng(1), fit)
        assert row["offline_bypass"] and row["n0"] == 0 and row["n2"] == 256
        assert row["p_cv_adaptive"] == row["p_raw"] and row["mean_weight"] == 1.
        z, w = loao.fixed_50_50_ra_mixture(empty, fit["A"], 128, np.random.default_rng(10))
        assert np.max(abs(w * loao.ra_density_ratio(z, empty, fit["A"]) - 1)) < 1e-15
    v = cv.verify_stratified_exact_null_v3(fit, .005, 128, np.random.default_rng(42),
                                           uncond_replays=60, replays_per_k=1)
    assert v["passed"] and v["forced_fixture"] and v["cp_lcl95"] == pytest.approx(.05**(1/60))
    z, w = loao.antithetic_mc(6, 128, np.random.default_rng(1))
    assert np.array_equal(z[::2], -z[1::2]) and np.all(w == 1)
    loss = np.broadcast_to(np.arange(6), (2, 16, 6))
    assert loao.archive_only_policy_selection(loss, [10, 10, 0, 0, 0, 0]) == 2


def test_gaussian_information_loss_covariance_and_endpoints():
    rng = np.random.default_rng(138)
    U = np.linalg.qr(rng.normal(size=(120, 5)))[0]
    S = angles.union_basis(U[:, :3], U[:, 2:])
    assert S.shape == (120, 5)
    z, xi = rng.normal(size=(40, 120)), rng.normal(size=(40, 5))
    assert np.array_equal(angles.rotate(z, xi, S, 0), z)
    assert angles.coefficients(90) == (0., 1.)
    assert angles.coefficients(0) == (1., 0.)
    np.testing.assert_allclose(angles.rotate(z, xi, S, 90),
                               angles.rotate(z + 4 * (xi @ S.T), xi, S, 90), atol=1e-14, rtol=0)
    # Push every standard basis vector through the actual linear map. These
    # are exact population covariances, including the independent innovations.
    I = np.eye(125)
    for angle in angles.ANGLES:
        transform = angles.rotate(I[:, :120], I[:, 120:], S, angle)
        np.testing.assert_allclose(transform.T @ transform, np.eye(120), atol=2e-14, rtol=0)
        np.testing.assert_allclose(S.T @ transform[:120], angles.coefficients(angle)[0] * S.T,
                                   atol=2e-14, rtol=0)


def test_gaussian_oracle_theorem_six():
    # Empirical conditional moments on a common normal quadrature grid.
    x, w = np.polynomial.hermite.hermgauss(64)
    x, w = x * np.sqrt(2), w / np.sqrt(np.pi)
    z, noise = np.meshgrid(x, x, indexing="ij")
    for g in (lambda t: t**2, lambda t: np.maximum(t - .5, 0.)):
        oracle, defensive = [], []
        for theta in angles.ANGLES:
            X = angles.rotate(z.reshape(-1, 1), noise.reshape(-1, 1), np.ones((1, 1)), theta)
            a = g(X.reshape(z.shape))**2 @ w
            oracle.append((np.sqrt(a) @ w)**2)
            lo, hi = 0., 100.
            for _ in range(55):
                c = (lo + hi) / 2
                if np.maximum(.1, c * np.sqrt(a)) @ w < 1:
                    lo = c
                else:
                    hi = c
            defensive.append((a / np.maximum(.1, hi * np.sqrt(a))) @ w)
        assert np.all(np.diff(oracle) > 0)
        assert np.all(np.diff(defensive) > 0)
        assert defensive[-1] == pytest.approx(oracle[-1])


def test_replay_split_and_no_dropped_strata():
    auto = [dict(cvar_99=999, H=6, n0=24), dict(cvar_99=2), dict(cvar_99=0)]
    mc = [dict(cvar_99=1), dict(cvar_99=3), dict(cvar_99=3)]
    row = angles.prediction_row(0, 30, auto, mc, 1.)
    assert row["score"] == .25 and row["vrf"] == 4 and row["label"]
    # A constant bank isolates resampling of the two later paired replays.
    # The point and first replay favor auto. Only two copies of replay two
    # reverse the comparison. Replay zero remains the predictor throughout.
    later_mc = [dict(cvar_99=999), dict(cvar_99=4), dict(cvar_99=1.5)]
    paired = [angles.prediction_row(0, a, auto, later_mc, np.ones(129))
              for a in angles.INTERMEDIATE]
    assert all(r["label"] and r["score"] == .25 for r in paired)
    assert set(paired[0]["bank_labels"]) == {0, 1}
    for r in paired[1:]:
        np.testing.assert_array_equal(r["bank_labels"], paired[0]["bank_labels"])
    panel = [dict(task=i, angle=a, score=(i % 2) / 3, predicted=i % 2 == 1,
                  label=i % 2 == 1, vrf=2. if i % 2 else .5, bank_labels=np.full(128, i % 2))
             for a in angles.INTERMEDIATE for i in range(32)]
    good = angles.angle_inference(panel, 8, draws=128)
    assert good["passed"] and good["within_lcl95"] == good["pooled_auc"] == 1.
    assert good["angle_only_auc"] == .5 and good["binary_balanced_accuracy"] == 1.
    tied = angles.angle_inference([dict(r, score=.1) for r in panel], 9, 128)
    assert tied["within_angle"] == .5 and not tied["passed"]
    bad = angles.angle_inference([dict(r, label=True) if r["angle"] == 45 else r
                                  for r in panel], 8, 128)
    assert bad["status"] == "inconclusive" and bad["by_angle"]["45"] is None
    assert not bad["passed"] and bad["within_lcl95"] is None
    with pytest.raises(ValueError):
        angles.angle_inference(panel[:-1], 42)


def test_angle_bank_relabels_matched_later_replays():
    def infer(truth):
        panel = []
        for i, a in itertools.product(range(32), angles.INTERMEDIATE):
            # Replay zero is deliberately misleading for the MSE comparison.
            auto = [dict(H=8*(i % 2), n0=24, cvar_99=999), dict(cvar_99=3 - 2*(i % 2))]
            mc = [dict(cvar_99=0), dict(cvar_99=1 + 2*(i % 2))]
            panel.append(angles.prediction_row(i, a, auto, mc, truth))
        return angles.angle_inference(panel, 8, 128)

    bank = np.full(129, .5)
    fixed = infer(bank)
    assert fixed["within_lcl95"] == fixed["pooled_lcl95"] == 1. and fixed["passed"]
    bank[1::2] = 3.5
    varied = infer(bank)
    assert varied["within_angle"] == varied["pooled_auc"] == 1.
    assert varied["within_lcl95"] == varied["pooled_lcl95"] == 0. and not varied["passed"]
    for key in ("within_angle_inference", "pooled_auc_inference"):
        interval = varied[key]
        assert interval["cluster_lcl95"] == 1. and interval["cluster_ci95"] == [1., 1.]
        assert interval["conditional_fixed_task_lcl95"] == 0.
        assert interval["conditional_fixed_task_ci95"] == interval["ci95"] == [0., 1.]
    bank[1] = 1.  # A single undefined MC denominator invalidates the bound.
    invalid = infer(bank)
    assert invalid["within_lcl95"] is None and not invalid["passed"]
    assert invalid["within_angle_inference"]["conditional_fixed_task_ci95"] is None
    with pytest.raises(ValueError, match="bank labels"):
        infer(bank[:-1])


def _constant_replay(value):
    return dict(dict.fromkeys(scoring.METRICS, value), alpha_eff=1., n0=0, abstained=True,
                fold_slopes=(0., 0.), zero_slope_count=2)


def test_performance_intact_task_variance():
    # The Bernoulli squared errors have variance .25 and MC has unit MSE.
    # Average over independent panels to allow for the twelve-cluster bootstrap.
    rng = np.random.default_rng(15)
    tasks, replays, draws = 12, 80, 512
    ref = dict(cvar=np.zeros(draws + 1), p=np.zeros(draws + 1))
    outcomes = [_constant_replay(x) for x in (0., 1.)]
    variances = []
    for panel in range(32):
        errors = rng.integers(0, 2, size=(tasks, replays))
        rows = [{scoring.MC: [outcomes[1]] * replays, scoring.AUTO: [outcomes[x] for x in task]}
                for task in errors]
        _, ratios = scoring._performance(rows, [ref] * tasks, panel, draws)
        values = ratios[scoring.CV][scoring.AUTO]
        np.testing.assert_allclose(values[:, 0], errors.mean())
        variances.append(np.var(values[:, 1:], axis=1, ddof=1))
    np.testing.assert_allclose(np.mean(variances, axis=0), .25 / (tasks * replays), rtol=.25)


def test_independent_bank_and_replay_variances():
    tasks, replays, draws = 12, 8, 1000
    # Each of eight 100-row blocks contains one Bernoulli loss and 99 zeros.
    # For K successes, policy 0 CVaR is K/8, including in resampled banks.
    # Policy 1 costs one. J independent successes among the replays select
    # policy 1 and estimate 1.5. The rest select policy 0 and estimate 1.
    # MC selects policy 1 and estimates 2.
    k, j = np.indices((9, replays + 1))
    probability = binom.pmf(k, 8, .5) * binom.pmf(j, replays, .5)
    truth, fraction = k / 8, j / replays
    regret = (1 - fraction) * (truth - 1)
    ratio = ((1 - fraction) * (1 - truth)**2 + fraction * (1.5 - truth)**2) / (2 - truth)**2
    # Sum over the exact joint law of (K, J), then take the variance of
    # the equal-weight mean of independent tasks.
    analytical = np.array([np.sum(probability * (x - np.sum(probability * x))**2) / tasks
                           for x in (regret, ratio)])

    rng = np.random.default_rng(176)
    outcomes = [dict(_constant_replay(.01*x), cvar_99=x, choice=choice)
                for x, choice in ((1., 0), (1.5, 1), (2., 1))]
    variances = []
    for panel in range(64):
        blocks = rng.integers(0, 2, size=(tasks, 8))
        choices = rng.integers(0, 2, size=(tasks, replays))
        rows = [{scoring.MC: [outcomes[2]] * replays, scoring.AUTO: [outcomes[c] for c in task]}
                for task in choices]
        refs = []
        for task, values in enumerate(blocks):
            losses = np.zeros((800, 6))
            losses[::100, 0] = values
            refs.append(scoring.reference_bank(losses, np.arange(6), [91, panel, task], draws))
        _, contrasts = scoring._decisions(rows, refs, 1., draws, panel)
        _, risks = scoring._performance(rows, refs, panel, draws)
        samples = np.stack([contrasts[scoring.MC], risks[scoring.CV][scoring.AUTO]])
        # Event probability is exactly .01 times CVaR. Shared replay and
        # bank resamples must give the same MSE ratios for both metrics.
        np.testing.assert_allclose(risks[scoring.P][scoring.AUTO], samples[1])
        counts = (blocks.sum(axis=1), choices.sum(axis=1))
        for pair, expected in zip(samples, (regret, ratio), strict=True):
            np.testing.assert_allclose(pair[:, 0], expected[counts].mean())
        variances.append(np.var(samples[:, :, 1:], axis=2, ddof=1))
    relative = np.mean(variances, axis=0) / analytical[:, None]
    for name, (cluster, conditional) in zip(("S2-4", "_performance"), relative, strict=True):
        print(f"{name} variance ratios  cluster={cluster:.6f}  conditional={conditional:.6f}")
        assert .70 <= cluster <= 1.35
        # With no task heterogeneity, skipping either replay or bank noise
        # would also underestimate the conditional variance in this fixture.
        assert .70 <= conditional <= 1.25


def test_integrity_requires_full_scalar_and_safety_family(monkeypatch):
    cfg = dict(mini=False, replays=dict(scalar=2, shift=2, angle=2), seeds=dict(master=0),
               bootstraps=16, budgets=[128, 256, 512])
    ref = dict(p=[.5], p_se=.01, ru=dict(block_upper_mean=1., block_lower_mean=1.,
                                        block_upper_var=.1, block_lower_var=.1))
    items = []
    for regime, group, index in runner.work_plan(cfg):
        if group in ("rs", "null"):
            continue
        panel = {}
        for B in cfg["budgets"]:
            result = dict(p_raw=.5, p_cv_old001=.5, p_cv_v22=.5, p_cv_adaptive=.5,
                          target_frac_zero_is=.5, cvar_99=1., cvar_upper=1., mean_weight=1.,
                          ru_violations=0, weight_identity_error=0., n0=0, n2=B, H=0,
                          alpha_eff=1., n_calls_used=B, total_calls=B)
            panel[str(B)] = {arm: [result]*2 for arm in runner._arms(cfg, group)}
        items.append(dict(regime=regime, group=group, index=index, reference=ref,
                          panels={"90" if group == "angle" else "0": panel}))
    gate = scoring._integrity_gate(items, cfg)
    assert gate["passed"] and gate["coverage"]["passed"]
    assert len(gate["brackets"]) == 3 * (3*22 + 3*5)
    assert len(gate["holm"]["tests"]) == 5 * len(gate["brackets"])

    def premature_holm(tests):
        pytest.fail("Incomplete family reached Holm")

    monkeypatch.setattr(scoring, "holm", premature_holm)
    for group, angle, arm in (("scalar", "0", "cold_full_ce_is"), ("angle", "90", scoring.JOINT)):
        cell = next(x for x in items if x["group"] == group)["panels"][angle]["128"]
        saved = cell.pop(arm)
        gate = scoring.scorecard(items, {}, cfg)["gates"]["S2-1"]
        assert not gate["passed"] and not gate["coverage"]["passed"]
        cell[arm] = saved
    missing = [x for x in items if (x["regime"], x["group"]) != (scoring.RARE, "shift")]
    gate = scoring.scorecard(missing, {}, cfg)["gates"]["S2-1"]
    assert not gate["passed"] and not gate["coverage"]["passed"]


def test_reference_block_bootstrap_and_missing_denominators():
    loss = np.random.default_rng(3).exponential(size=(408, 6))
    costs = np.arange(6)
    ref = scoring.reference_bank(loss, costs, 91, 16)
    counts = np.random.default_rng(91).multinomial(8, np.full(8, 1/8), size=16)
    for i, c in enumerate(counts):
        sample = np.repeat(loss.reshape(8, -1, 6), c, axis=0).reshape(-1, 6)
        exact = [cv.gates.weighted_ru_cvar(x, np.ones(len(x))) for x in sample.T]
        np.testing.assert_allclose(ref["policy"][i+1], costs + exact, atol=1e-13, rtol=0)
    assert not scoring.holm({"a": 0., "b": 4.})["passed"]
    assert not scoring.holm({"missing": None})["passed"]
    assert scoring.holm({"a": 2., "b": 0.})["passed"]
    assert scoring._summary([[1., np.nan, 1.], [1., 1., 1.]])["lcl95"] is None


def test_sparse_reference_bank_zero_mc_mse_fails_safety():
    losses = np.zeros(20_000)
    losses[0] = 120.
    draws = 1200
    ref = scoring.reference_bank(losses, 0., 62, draws)
    panel = {arm: [_constant_replay(0.)] * 80 for arm in scoring.SAFETY}
    report, risks = scoring._performance([panel], [ref], 5, draws)
    indices = scoring._replay_indices(np.random.default_rng(5), draws, 80)
    for field, arm, key in ((scoring.CV, scoring.AUTO, "cvar"), (scoring.P, scoring.JOINT, "p")):
        omitted = ref[key] == 0.
        assert not omitted[0] and omitted.sum() == 409
        mse = scoring._paired_mse(np.zeros((1, 80)), ref[key], indices)
        np.testing.assert_array_equal(mse[omitted], 0.)
        cluster, conditional = risks[field][arm]
        np.testing.assert_array_equal(cluster, 1.)
        np.testing.assert_array_equal(np.isnan(conditional), omitted)
        summary = report[field][arm]["mse_ratio"]
        assert summary["estimate"] == 1. and summary["cluster_ci95"] == [1., 1.]
        assert summary["conditional_fixed_task_ci95"] is summary["ci95"] is summary["ucl95"] is None
    safety = scoring._safety(report)
    assert not safety["passed"] and all(bound is None for bound in safety["upper"].values())
    assert runner.encode(safety).count(b"null") == 2


@pytest.mark.parametrize("index", [0, 63])
@pytest.mark.parametrize("n_replays", [2, 80])
@pytest.mark.parametrize("reference", [1e-12, np.inf, np.nan])
def test_mc_denominator_floor_and_nonfinite_fail_closed(index, n_replays, reference):
    # With a unit reference every method has MSE ratio .25 and passes.
    arms = (scoring.MC, scoring.R, scoring.A, scoring.AUTO, scoring.JOINT, scoring.FREQ, scoring.SEVERITY)
    panel = {arm: [_constant_replay(0. if arm == scoring.MC else .5)] * n_replays for arm in arms}
    truth = np.ones(65)
    route = loao.route_objectives({.1: dict(p_cv=.8, hinge=.4)})
    assert scoring.DENOM_ZERO_TOL == 1e-20
    for value, passed in ((1., True), (reference, False)):
        truth[index] = value
        report, risks = scoring._performance([panel], [dict(cvar=truth, p=truth)], 7, 64)
        basis = scoring._basis(risks[scoring.CV], True)
        objectives = scoring._objective_report(report, route, True)
        safety = scoring._safety(report)
        assert all(gate["passed"] == passed for gate in (basis, objectives, safety))
        if not passed:
            assert np.isnan(risks[scoring.CV][scoring.AUTO][1, index])
            assert basis["auto"]["lcl95"] is objectives["joint_p"]["lcl95"] is None
            assert all(bound is None for bound in safety["upper"].values())
            assert (basis["auto"]["estimate"] is None) == (index == 0)
            runner.encode(report)


@pytest.mark.parametrize("regime", scoring.REGIMES)
def test_registered_calibration_resolves_distinct_winners(grid57, regime, capsys):
    spec = runner.read(runner.MANIFEST, runner.MANIFEST_SHA)
    cfg = runner.configuration(spec, "rehearsal", False)
    assert cfg["seeds"]["calibration"] == 20309901
    draws = cfg["calibration_draws_per_day"][regime]
    assert draws == (16384 if regime == scoring.SUPPLY else 2048)
    report = domains.calibrate(regime, 20309901, grid=grid57, draws=draws)
    low, high = domains.BANDS[regime]
    assert low <= report["rate"] <= high and report["valid"] and report["eligible"]
    assert report["solver"].get("unresolved", 0) == 0
    assert report["policy_calls"] == report["scenario_rows"] + 5 * 8 * draws
    days = report["policies"]
    for day in days:
        assert day["resolved"] == (day["gap"] > day["paired_simultaneous_ci95_half_width"])
    winners = {d["winner"] for d in days if d["resolved"]}
    assert len(winners) >= 2 and sorted(winners) == report["resolved_winners"]
    assert runner._qualified_calibration(report, regime, cfg)
    with capsys.disabled():
        print(f"\n{regime} rate={report['rate']:.9f} valid={report['valid']} "
              f"resolved={sum(d['resolved'] for d in days)}/8 winners={sorted(winners)}")


@pytest.mark.parametrize("one_resolved", [False, True])
def test_unresolved_winner_diversity_does_not_qualify(monkeypatch, one_resolved):
    def apparent_winner(*args):
        winner = next(winners)
        resolved = one_resolved and winner == 0
        return dict(cvar_99=[10.] * 6, winner=winner, gap=2. if resolved else .5,
                    paired_simultaneous_ci95_half_width=1., resolved=resolved)
    winners = itertools.cycle([0, 1])
    monkeypatch.setattr(domains, "_policy_check", apparent_winner)
    report = domains.calibrate(scoring.SUPPLY, 20309901, draws=32, smoke=True)
    assert report["winner_diversity"] == 2 and not report["valid"]
    assert report["resolved_winners"] == ([0] if one_resolved else [])
    with pytest.raises(RuntimeError, match="insufficient resolved winners"):
        domains.calibrate(scoring.SUPPLY, 20309901)


def test_frozen_ce_and_focused_sampler_equivalence():
    from study2_is import baselines, gates_and_estimators as gates
    fit = _fit()
    fit["tail"] = np.random.default_rng(22).normal(1.5, .8, (30, 6))
    task = _Toy()
    for B in (128, 256, 512):
        def stream():
            return np.random.default_rng(188)
        options = dict(n0=gates.pilot_size(B), h_min=gates.default_h_min(B),
                       pilot="focused", pilot_width=.35, alpha=.1)
        for arm, key in (("coord_projected_ce_is", "A"), ("archive_projected_ce_is", "R"),
                         (scoring.R, "R"), (scoring.A, "A")):
            if arm.endswith("ce_is"):
                expected = baselines.archive_projected_ce_is(
                    task, B, stream(), fit[key].U, fit["tail"], radius_mult=1.20, **options)
            else:
                expected = gates.run_as_dis_estimator(
                    task, B, stream(), *fit[key], radius_mult=1.45, sign_rule="G_C_sqrt", **options)
            row = cv.run_estimator(task, B, stream(), fit, arm)
            assert row["p_raw"] == expected.p_raw and row["p_cv_v22"] == expected.p_cv
            assert row["cvar_99"] == expected.cvar_99


def test_loao_excludes_entire_held_out_task(monkeypatch):
    rng = np.random.default_rng(7)
    archive = []
    for i in range(3):
        half = rng.normal(size=(16, 6))
        z = np.vstack([half, -half])
        archive.append((z, np.maximum(z[:, 1], 0.), 16*i + np.tile(np.arange(16), 2)))
    original = loao._fit
    calls = []

    def checked(blocks, *args, **kwargs):
        calls.append([int(ids[0] // 16) for _, _, ids in blocks])
        return original(blocks, *args, **kwargs)

    monkeypatch.setattr(loao, "_fit", checked)
    fit = loao.fit_loao(archive, mini=True)
    assert calls == [[1, 2], [0, 2], [0, 1], [0, 1, 2]]
    assert not fit["decision"]["selection_supported"]
    assert len(fit["folds"]) == 3
    assert all("R_minus_A" in f for f in fit["folds"])
    assert set(fit["geometry"][0]) == {
        "d", "k", "m", "effective_count", "eff_over_d", "m_over_d", "C_m", "C_max", "score_share"}


def test_registered_plan_and_custody_guards():
    spec = runner.read(runner.MANIFEST, runner.MANIFEST_SHA)
    cfg = runner.configuration(spec, "rehearsal", False)
    plan = runner.work_plan(cfg)
    assert sum(group == "angle" for _, group, _ in plan) == 32
    assert sum(group == "rs" for _, group, _ in plan) == 72
    assert sum(group == "scalar" for _, group, _ in plan) == 36
    assert sum(group == "null" for _, group, _ in plan) == 9
    assert len(plan) == len(set(plan))
    assert cfg["budgets"] == [128, 256, 512]
    assert len(set(cfg["seeds"].values())) == 5
    assert cfg["replays"]["angle"] == 6 and cfg["replays"]["reference_bank"] == 2000
    assert {a for a in cfg["comparators"] if a != "v3_decoupled"} <= set(
        runner._arms(cfg, "scalar") + runner._arms(cfg, "rs"))
    with pytest.raises(ValueError, match="control grid"):
        runner.validate_item(dict(regime=scoring.RARE, index=0, group="null", controls={}),
                             (scoring.RARE, "null", 0), cfg, _fit())
    with pytest.raises(ValueError, match="defense"):
        cv.adaptive_cv([0, 1], [0., 1.])


def test_gate_boundaries_and_policy_bank_sensitivity():
    # S2-2 V_auto has a strict boundary. Matched-arm ratios are inclusive.
    x = np.ones((2, 17))
    risk = {scoring.AUTO: x/1.5, scoring.R: x, scoring.A: x}
    assert not scoring._basis(risk, True)["passed"]
    risk.update({scoring.AUTO: .5*x, scoring.R: .45*x})
    assert scoring._basis(risk, True)["passed"]
    assert not scoring._basis(risk, False)["passed"]

    def value(lo):
        return dict(vrf=dict(lcl95=lo), mse_ratio=dict(ucl95=1.25))
    report = {scoring.P: {scoring.JOINT: value(.8), scoring.FREQ: value(.95)},
              scoring.CV: {scoring.JOINT: value(3.), scoring.AUTO: value(2.), scoring.SEVERITY: value(2.)},
              "fallback": {name: {} for name in (scoring.JOINT, scoring.SEVERITY, scoring.FREQ)}}
    route = loao.route_objectives({.1: dict(p_cv=.8, hinge=.4)})
    assert scoring._objective_report(report, route, True)["passed"]
    assert not scoring._objective_report(report, route, False)["passed"]
    assert scoring._safety(report)["passed"]
    report[scoring.P][scoring.JOINT]["mse_ratio"]["ucl95"] = 1.25001
    assert not scoring._safety(report)["passed"]

    # Six actions and a common oracle. Holding choices fixed isolates the
    # effect of a change in optimal action on the paired sensitivity CI.
    panel = {scoring.AUTO: [dict(choice=0)]*3, scoring.MC: [dict(choice=1)]*3}
    bank = np.tile(np.arange(6), (65, 1))
    bank[1::2, :2] = [2, 0]
    decision, contrasts = scoring._decisions([panel]*4, [dict(policy=bank)]*4, .5, 64, 5)
    assert not decision["passed"]
    mc = decision["arms"][scoring.MC]
    assert mc["fixed_bank_diagnostic_ci95"] == [-1., -1.]
    assert mc["auto_minus_arm"]["cluster_ci95"] == [-1., -1.]
    assert mc["auto_minus_arm"]["conditional_fixed_task_ci95"] == [-1., 2.]
    assert mc["auto_minus_arm"]["ci95"] == [-1., 2.]
    assert mc["normalized"]["ci95"] == [-2., 4.]
    cluster, conditional = contrasts[scoring.MC]
    np.testing.assert_array_equal(cluster, -2.)
    np.testing.assert_array_equal(conditional, (bank[:, 0] - bank[:, 1]) / .5)
    assert decision["arms"][scoring.AUTO]["pcs"] == 1
    assert decision["arms"][scoring.MC]["pcs_tol"] == 0
