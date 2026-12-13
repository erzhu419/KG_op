"""Protocol checks. Confirmation is tested with metadata only."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
import os
import runpy
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest

from metaprior_mmlib import categorical_transfer as cat
from metaprior_mmlib import controls as ctl
from metaprior_mmlib import dev_gate as gate
from metaprior_mmlib import scheduler as sched
from metaprior_mmlib.feasible_pool import build_pool
from metaprior_mmlib.manifest import DATA_DIR, ROOT, dev_templates, guard, load_manifest
from metaprior_mmlib.parser import parse_mm, remaining_path
from metaprior_var.likelihood import fit_gamma_laplace
from metaprior_var.theory import scale_invariant_info

DEV = "J1001_1.mm"
CLI = ROOT / "scripts/run_mmlib_dev_gate.py"
SUMMARY = ROOT / "scripts/summarize_mmlib_dev.py"


@pytest.fixture(scope="module")
def instance():
    return parse_mm(DEV)


@pytest.fixture
def script_environment(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, os.environ.get(name, "1"))


def test_population_and_guard(instance, tmp_path):
    m = load_manifest()
    assert m["manifest_version"] == 2
    dev = dev_templates()
    confirm = [r for r in m["templates"] if r["split"] == "confirm"]
    assert (len(dev), len(confirm)) == (150, 390)
    assert len({r["class_id"] for r in dev}) == 30
    assert len({r["dag_component_id"] for r in dev}) == 8
    for k in ("graph_hash", "wl_graph_hash", "dag_component_id", "class_id"):
        assert {r[k] for r in dev}.isdisjoint(r[k] for r in confirm)
    row = confirm[0]
    reserved = replace(instance, **{k: row[k] for k in ("sha256", "filename", "split")})
    # Use an empty directory. Every refusal must precede file/cache access.
    token = "CONFIRMATION_AUTHORIZED"
    for kwargs in ({}, {"allow_confirm": True}, {"confirm_token": token},
                   {"allow_confirm": True, "confirm_token": "wrong"}):
        with pytest.raises(PermissionError):
            parse_mm(row["filename"], tmp_path, **kwargs)
        with pytest.raises(PermissionError):
            build_pool(reserved, 2, 1, cache_dir=tmp_path, **kwargs)
        with pytest.raises(PermissionError):
            sched.simulate_batch(reserved, np.zeros(100, int), **kwargs)
        with pytest.raises(PermissionError):
            sched.schedule_makespan_py(reserved, np.zeros(100, int), **kwargs)
    assert guard(row, allow_confirm=True, confirm_token=token) == row
    with pytest.raises(PermissionError):
        gate.Study(dict(row, split="dev"), tmp_path)
    with pytest.raises(PermissionError):
        guard(dict(row, filename=DEV, split="dev"))
    target = tmp_path / DEV
    target.write_bytes((DATA_DIR / DEV).read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        parse_mm(target)


def test_fetch_checks_all_layers_before_install(tmp_path, monkeypatch, script_environment):
    """No network or confirmation files needed to check nested-archive handling."""
    import metaprior_mmlib.manifest as manifest

    def pack(name, content):
        buf = BytesIO()
        with ZipFile(buf, "w") as archive:
            archive.writestr(name, content)
        return buf.getvalue()

    raw = (DATA_DIR / DEV).read_bytes()
    inner = pack("MMLIB100/" + DEV, raw)
    outer = pack("v2.1/MMLIB100.zip", inner)
    config = dict(templates=[guard(DEV)], inner_mmlib100_zip_sha256=sha256(inner).hexdigest(),
                  outer_zip_sha256=sha256(outer).hexdigest())
    monkeypatch.setattr(manifest, "load_manifest", lambda: config)
    module = runpy.run_path(str(ROOT / "scripts/fetch_mmlib100.py"))
    archive, out = tmp_path / "release.zip", tmp_path / "mm"
    archive.write_bytes(outer)
    for obj, key in ((config, "outer_zip_sha256"), (config, "inner_mmlib100_zip_sha256"),
                     (config["templates"][0], "sha256")):
        with monkeypatch.context() as m:
            m.setitem(obj, key, "wrong")
            with pytest.raises(ValueError, match="SHA-256"):
                module["fetch"](archive, out)
            assert not out.exists()
    module["fetch"](archive, out)
    assert (out / DEV).read_bytes() == raw


def test_parser_and_remaining_path(instance):
    i = instance
    np.testing.assert_array_equal(i.job_ids, np.arange(2, 102))
    np.testing.assert_array_equal(i.ren_cap, [48, 45])
    np.testing.assert_array_equal(i.nonren_cap, [172, 145])
    np.testing.assert_array_equal(np.c_[i.nr1.sum(0), i.nr2.sum(0)],
                                  [[325, 294], [227, 249], [223, 156]])
    assert i.dur.shape == (100, 3) and i.dur[0].tolist() == [4, 9, 10]
    u, v = i.r1/48, i.r2/45
    np.testing.assert_array_equal(i.w, np.divide(u, u+v, where=u+v > 0, out=np.full_like(u, .5)))
    modes = np.zeros(100, int)
    path = remaining_path(i, modes)
    assert max(path) == 24
    order = i.topo.argsort()
    for job in range(100):
        successors = i.succ_idx[i.succ_ptr[job]:i.succ_ptr[job+1]]
        assert (order[successors] > order[job]).all()
        assert path[job] == i.dur[job, 0] + max(path[successors], default=0)
        for k in successors:
            assert job in i.pred_idx[i.pred_ptr[k]:i.pred_ptr[k+1]]


def test_batch_scheduler_and_overlay(instance):
    rng = np.random.default_rng(120)
    m = rng.integers(3, size=(7, 100))
    common = sched.draw_shocks(rng, 11, .5)
    single = sched.draw_shocks(rng, (7, 11), .5)
    w = instance.w[np.arange(100), m[0]]
    d = instance.dur[np.arange(100), m[0]]
    W, p1, p2, jump, *e = common[0]
    G = .11*W + .18*(w*p1 + (1-w)*p2) + .12*np.array(e)
    var = .11**2 + .18**2*(w*w + (1-w)**2) + .12**2
    realized = sched.stochastic_durations(instance, m[0], common[0], zeta=.45)
    np.testing.assert_allclose(realized, d*np.exp(.45*(2*w-1) + G - var/2)*(1+1.5*w*jump),
                               rtol=0, atol=1e-13)
    for shocks in (None, common, single):
        py = sched.simulate_batch(instance, m, shocks, zeta=.45, use_c=False)
        fast = sched.simulate_batch(instance, m, shocks, zeta=.45)
        np.testing.assert_allclose(fast, py, rtol=0, atol=1e-12)
    if sched.c_available():
        for durations in (None, realized, rng.integers(1, 3, size=100)):
            assert abs(sched.schedule_makespan_c(instance, m[0], durations) -
                       sched.schedule_makespan_py(instance, m[0], durations)) < 1e-12


def test_nonanticipativity_and_job_id_ties(instance):
    # A and B compete for capacity. A releases C, which can overlap B.
    # Nominal A+C ties B. Hidden durations favor B first, giving 14 instead of 10.
    dur = np.ones((100, 3), np.int32)
    dur[1], dur[2] = 3, 2
    r1 = np.zeros_like(dur)
    r1[:2] = 48
    i = replace(instance, dur=dur, r1=r1, r2=np.zeros_like(dur),
                succ_ptr=np.array([0]+[1]*100, np.int32), succ_idx=np.array([2], np.int32),
                pred_ptr=np.array([0]*3+[1]*98, np.int32), pred_idx=np.array([0], np.int32),
                topo=np.arange(100, dtype=np.int32))
    real = np.ones(100)
    real[1:3] = 9, 4
    m = np.zeros(100, int)
    for schedule in ([sched.schedule_makespan_py, sched.schedule_makespan_c]
                     if sched.c_available() else [sched.schedule_makespan_py]):
        assert schedule(i, m, real) == 10
        later = dur.copy()
        later[1] = 4
        assert schedule(replace(i, dur=later), m, real) == 14


def test_distinct_exact_pool_and_cache(instance, tmp_path):
    p = build_pool(instance, 24, 8, cache_dir=tmp_path)
    for q in (build_pool(instance, 24, 8), build_pool(instance, 24, 8, cache_dir=tmp_path)):
        for name in ("modes", "menu", "nominal", "cp"):
            np.testing.assert_array_equal(getattr(p, name), getattr(q, name))
    assert len(set(map(tuple, p.modes))) == 24
    j = np.arange(100)
    assert instance.dur[j, p.modes[0]].sum() == 533
    assert p.cp[1] == 28
    for k, m in enumerate(p.modes):
        assert (instance.r1[j, m] <= 48).all() and (instance.r2[j, m] <= 45).all()
        assert instance.nr1[j, m].sum() <= 172 and instance.nr2[j, m].sum() <= 145
        assert sched.schedule_makespan_py(instance, m) == p.nominal[k]
        assert max(remaining_path(instance, m)) == p.cp[k]
    order = sorted(range(24), key=lambda k: (p.nominal[k], tuple(p.modes[k])))
    assert p.menu.tolist() == order[:8] and p.D == min(p.nominal)


def test_highs_presolve_feasible_prefix():
    i = parse_mm("J1003_1.mm")
    pool = build_pool(i, 1, 1)
    assert i.dur[np.arange(100), pool.modes[0]].sum() == 339


def test_whitening_screen_and_eb_mixture(tmp_path):
    rng = np.random.default_rng(32)
    np.testing.assert_allclose(cat.HELMERT.T @ cat.HELMERT, np.eye(2), atol=1e-15)
    modes = rng.integers(3, size=(64, 9))
    modes[:, -1] = 1
    modes[:, -2] %= 2
    d = cat.build_design(modes, cache_dir=tmp_path)
    assert d.main_rank[-2:].tolist() == [1, 0]
    for x, rank in ((d.main, d.main_rank), (d.pair, d.pair_rank)):
        np.testing.assert_allclose(x.mean(0), 0, atol=1e-13)
        for group in np.split(x, rank.cumsum()[:-1], axis=1):
            np.testing.assert_allclose(group.T @ group/len(modes), np.eye(group.shape[1]), atol=1e-12)
    np.testing.assert_allclose(np.diag(d.cold).mean(), 1., atol=1e-14)
    np.testing.assert_array_equal(cat.build_design(modes, cache_dir=tmp_path).cold, d.cold)
    w = rng.normal(size=64)
    walsh = rng.choice([-1., 1.], size=64)
    assert cat.off_diagonal_energy(walsh, w) == pytest.approx(((w @ walsh)**2 - w @ w)/(64*63))
    x = d.pair[:, :4]
    explicit = sum(w[i]*w[j]*x[i]*x[j] for i in range(64) for j in range(64) if i != j)/(64*63)
    np.testing.assert_allclose(cat.off_diagonal_energy(x, w), explicit, atol=1e-14)
    tasks = [(rng.permutation(64)[:16], np.exp(rng.normal(size=16)), 4) for _ in range(12)]
    a = cat.fit_source_archive(d, tasks)
    assert a.calls == 768 and len(a.diagnostics["selected_main"]) == 6
    assert len(a.diagnostics["selected_pairs"]) == 8
    train, y, r = tasks[0]
    test = np.arange(9)
    pred = cat.predict(d, a, train, y, r, test)
    assert set(pred) == set(cat.METHODS)
    mu = a.phi @ a.mu
    K = a.phi @ (a.C + a.U) @ a.phi.T + .05*d.cold + 4
    cold, warm = [], []
    for m, cov, out in ((np.zeros(64), d.cold+4, cold), (mu, K, warm)):
        fit = fit_gamma_laplace(y, r, m[train], cov[np.ix_(train, train)])
        cross = cov[np.ix_(test, train)]
        out.extend([fit.log_Z, fit.predict_skew(m[test], cross, 1)[0], m[test]+cross@fit.alpha])
    wt = 1/(1+np.exp(cold[0]-warm[0]))
    for method, idx in ((cat.PRIMARY, 1), (cat.RAW, 2)):
        np.testing.assert_allclose(pred[method], (1-wt)*cold[idx]+wt*warm[idx], atol=1e-12)
    np.testing.assert_allclose(pred[cat.COLD], cold[1], atol=1e-12)
    np.testing.assert_allclose(pred[cat.POOL], warm[1], atol=1e-12)


def test_location_cancellation():
    rng = np.random.default_rng(785)
    y = rng.normal(size=(24, 4))
    mu, g = rng.normal(size=(2, 24))
    final, gf = rng.normal(size=(2, 64))
    score = ctl.calibrate(y, mu, final, g, gf)
    for c in (-7.5, .45, 11.):
        shifted = ctl.calibrate(y, mu, final, g+c, gf+c)
        np.testing.assert_allclose(shifted, score, atol=1e-12, rtol=0)


def test_day_one_tail_reversal_and_fractional_boundary():
    A = np.tile([99., 101.], 10)
    B = np.r_[np.full(19, 99.9-1/np.sqrt(19)), 99.9+np.sqrt(19)]
    np.testing.assert_allclose([A.std(), B.std()], 1, atol=1e-12)
    assert B.mean() < A.mean()
    assert ctl.cvar(A) == (101, 101)
    assert ctl.cvar(B)[0] == pytest.approx(104.258899, abs=1e-6)
    assert ctl.cvar(B)[1] == B[0]
    assert np.argmin(ctl.oracle_moment(np.stack((A, B)), np.stack((A, B)))) == 1
    value, threshold = ctl.cvar(np.r_[np.zeros(19), 2., 4.])
    assert threshold == 2 and value == pytest.approx((4+.05*2)/1.05)


def test_split_panel_expectation():
    # Enumerate every pair of independent panels exactly. The true CVaR
    # difference for equiprobable {0,1} vs a constant 0.2 is 0.8.
    panels = [np.array([x, [.2, .2]]) for x in product((0., 1.), repeat=2)]
    differences = []
    for a, b in product(panels, repeat=2):
        assert ctl.paired_difference(a, b, 0, 0) == (0, 0)
        cons, ordinary = ctl.paired_difference(a, b, 0, 1)
        assert cons >= ordinary - 1e-14
        differences.append((cons, ordinary))
    cons, ordinary = np.mean(differences, axis=0)
    assert cons >= .8 > ordinary


def test_penalties_and_exact_pinball():
    # For b in [0,.5], the optimal intercept is 1-b. Minimize
    # .025*(1-2*b)+.1*b^2 to get b=.25, intercept=.75.
    x = np.array([[-1.], [1.]])
    y = np.array([[0., 0.], [1., 1.]])
    idx = np.arange(2)
    pred = ctl.quantile_predict(x, y, np.zeros(2), idx, idx, .1)
    np.testing.assert_allclose(pred, [.5, 1.], atol=1e-6)
    tied = dict(mean=[1]*4, quantile=[2]*4, es=[[3]*4]*4)
    assert ctl.lock_penalties([tied]) == dict(mean=10, quantile=10, es=10)
    # Two siblings of class 1 do not get twice the weight of class 3.
    rows = [r for r in dev_templates() if r["class_id"] in (1, 3) and r["sibling_id"] <= 2]
    records = [dict(r, losses=dict(tied, mean=[0, 2, 5, 6] if r["class_id"] == 1 else [3, 0, 5, 6]))
               for r in rows[:3]]
    lock, info = gate.tuning_lock(records)
    assert lock["mean"] == .1 and info["classes"] == 2


def test_grid_and_call_accounting():
    trace = []

    def draw(actions, k):
        trace.append((tuple(actions), k))
        # The worst stage-1 finalist wins on fresh data. Never pool stages.
        scores = actions if len(trace) == 1 else -.01*actions
        return np.repeat(scores[:, None], k, axis=1)

    assert ctl.direct_saa(draw) == (0, 4096, False)
    assert trace == [(tuple(range(64)), 64)]
    trace.clear()
    assert ctl.adaptive_race(draw) == (7, 4096, False)
    assert trace == [(tuple(range(64)), 32), (tuple(range(8)), 256)]
    trace.clear()
    ctl.rank_finalists(np.zeros(64), draw)
    assert trace == [(tuple(range(8)), 64)]
    for bs in (64, 128, 256):
        for key, rule in (("F_inv", gate.INVARIANT), ("F_known", gate.KNOWN)):
            assert max(gate.SOURCE_DEPTHS, key=lambda r: scale_invariant_info(bs//r, r, .25)[key]) == rule[bs]
        for h in ctl.HORIZONS:
            trace.clear()
            budget = ctl.amortized_budget(bs, h)
            _, calls, fallback = ctl.adaptive_race(draw, budget)
            assert not fallback and calls == sum(len(a)*k for a, k in trace) <= budget
            assert budget-calls < 8
            if h == np.inf:
                assert budget == 4096 - 12*bs
    for budget in (48, 99, 192, 255, 256, 1027):
        trace.clear()
        _, calls, fallback = ctl.adaptive_race(draw, budget)
        assert calls == sum(len(a)*k for a, k in trace) <= budget
    assert ctl.timed_race(draw, 0, nominal=23) == (23, 0, True)


def test_cli_guard_and_smoke(tmp_path, monkeypatch, script_environment):
    cmd = [sys.executable, str(CLI), "--smoke", "--out-dir", str(tmp_path)]
    for args in (["--class-ids", "1,2"], ["--template", "J1002_1.mm"], ["--allow-confirm"]):
        result = subprocess.run(cmd+args, capture_output=True, text=True)
        assert result.returncode != 0
        assert ("PermissionError" if args[0] != "--allow-confirm" else "unrecognized") in result.stderr
        assert not list(tmp_path.iterdir())
    cmd += ["--template", DEV, "--shard-index", "0", "--num-shards", "2"]
    subprocess.run(cmd, check=True)
    path = tmp_path / "J1001_1.dev.json"
    record = gate.read_shard(path)
    assert record["smoke"] and record["filename"] == DEV
    p = record["decisions"][0]["policies"]
    for name in ("Primary", "FullBudgetCold", "QuantileRegression", "DirectESRegression",
                 "DirectSAA", "DirectAdaptiveRace", "BalancedDesign", "Race_H1",
                 "KnownScale", *set(cat.METHODS).difference({cat.COLD})):
        assert p[name]["calls"] == 4096
    assert p["IncrementalCold"]["calls"] == p["Race_Hinf"]["calls"] == 1024
    assert p["NominalSchedule"]["calls"] == p["PrecedenceCP"]["calls"] == 0
    assert p["TimedPrimary"]["choice"] == p["Primary"]["choice"]
    assert p["Primary"]["conservative"] == 0
    assert "unrefined_cvar" in p["Primary"]
    raw = path.read_bytes()
    # Run resume and summarization in process to avoid paying for three
    # separate NumPy and SciPy imports in this test.
    monkeypatch.setattr(sys, "argv", cmd[1:])
    runpy.run_path(str(CLI), run_name="__main__")
    assert raw == path.read_bytes()
    monkeypatch.setattr(sys, "argv", [str(SUMMARY), "--out-dir", str(tmp_path)])
    runpy.run_path(str(SUMMARY), run_name="__main__")
    summary = json.loads((tmp_path / "mmlib_dev_summary.json").read_text())
    assert len(summary["gates"]) == 17
    assert summary["power"]["confirm_classes"] == 78
    assert summary["templates"] == summary["classes"] == summary["components"] == 1
    assert summary["penalties"] == record["penalties"] and not summary["complete_dev"]
    assert set(summary["horizons"]) == {"1", "4", "16", "64", "inf"}
    assert "Smoke" in (tmp_path / "mmlib_dev_report.md").read_text()
    path.write_text(json.dumps(dict(json.loads(raw), D=0)))
    with pytest.raises(ValueError, match="checksum"):
        gate.read_shard(path)


def test_indexed_training_prefixes_and_independence(tmp_path, monkeypatch):
    # Exercise actual stream generation without paying for a second menu.
    from types import SimpleNamespace
    pool = SimpleNamespace(modes=np.zeros((2048, 100), int), menu=np.arange(64),
                           nominal=np.ones(2048), cp=np.ones(2048), D=1., template_sha256="test")
    monkeypatch.setattr(gate, "build_pool", lambda *a, **k: pool)
    monkeypatch.setattr(gate.controls, "features", lambda *a: None)
    s = gate.Study(DEV, tmp_path, mode="full_45cell")
    assert len(s.budgets)*len(s.rs)*len(s.rt) == 45
    monkeypatch.setattr(s, "_paths", lambda rows, panel, zeta: panel[..., 0]+panel[..., 3])
    i, x = s.target(1, 64, 2)
    j, y = s.target(1, 256, 8)
    assert set(i[:64]) == set(s.menu) and len(set(i)) == 1408
    np.testing.assert_array_equal(i[:64], j)
    np.testing.assert_array_equal(x[:64], y[:, :2])
    assert not np.array_equal(x[0], x[1])
    assert not np.array_equal(x, s.target(2, 64, 2)[1])
    for (ia, sa, _), (ib, sb, _) in zip(s.source_tasks(64, 8), s.source_tasks(256, 8)):
        np.testing.assert_array_equal(ia, ib[:8])
        np.testing.assert_array_equal(sa, sb[:8])


def test_gate_margins_and_cluster_weights(script_environment):
    summary = runpy.run_path(str(SUMMARY))
    # Class 1 has two siblings. Classes 1 and 3 share a DAG component.
    # Three independent class means 0, .03, .06 give component means .015, .06.
    shards = []
    for filename, value in zip((DEV, "J1001_2.mm", "J1003_1.mm", "J10037_1.mm"),
                               (-.01, .01, .03, .06)):
        policy = dict(ordinary=value-.001, conservative=value, calls=4096, cvar=1,
                      congestion=0, fallback=False)
        cells = [dict(regime=r, bs=b, policies={"test": policy},
                      share_contrasts={"256": dict(ordinary=value-.001, conservative=value)})
                 for r in range(3) for b in gate.INVARIANT]
        shards.append(dict(guard(filename), decisions=cells))
    agg = summary["_aggregate"](shards, "test")
    share = summary["_aggregate"](shards, "Primary", bs=64, rival_bs=256)
    for field in ("ordinary", "conservative"):
        assert agg["class"][field]["values"] == pytest.approx(share["class"][field]["values"])
    assert agg["class"]["conservative"]["mean"] == pytest.approx(.03)
    assert agg["class"]["ordinary"]["mean"] == pytest.approx(.029)
    assert agg["component"]["conservative"]["mean"] == pytest.approx(.0375)
    names = [f"Depth_{r}_4" for r in gate.SOURCE_DEPTHS]
    names += [*summary["CONTROLS"], "KnownScale", "IncrementalCold", "TimedRace"]
    policies = dict.fromkeys(names, agg)
    conditions, power, family = summary["_gates"](
        policies, {"1": policies, "2": policies}, "Depth_2_4", True)
    assert [r["margin"] for r in conditions] == [0.]*7 + [-.01]*7 + [.005]*2 + [0.]
    assert all(r["available"] and r["sigma_class"] == pytest.approx(.03) for r in conditions)
    assert power["standardized_80"] == pytest.approx(.284045, abs=1e-6)
    assert power["standardized_joint_80"] == pytest.approx(.446635, abs=1e-6)
    assert not family["all_uppers"]
