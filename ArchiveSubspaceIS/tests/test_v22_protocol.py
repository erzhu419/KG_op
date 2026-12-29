"""Regression and protocol checks for the frozen Phase 2 v2.2 design."""

import copy
import inspect
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import t

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import archive_subspace_is as core
from archive_subspace_is import baselines, gates_and_estimators as gates
sys.path.insert(0, str(PROJECT / "scripts"))
import run_phase2_v22_study as study


def test_cluster_radii_retain_pre_cap_membership_and_legacy_fit():
    # The two antipodal clusters coincide after capping. Reassignment would
    # put all rows in one cluster. The last coordinate must be projected out.
    x = np.repeat([4., -5., 10., -11.], [15, 5, 8, 4])
    tail = np.column_stack((x, np.zeros(len(x)), np.full(len(x), 100.)))
    U = np.eye(3)[:, :2]
    original = core.fit_archive_modes(tail, U, max_modes=2)
    modes, weights, radii = core.fit_archive_modes_with_cluster_radii(tail, U, max_modes=2)
    np.testing.assert_array_equal(original[0], [[3., 0.], [3., 0.]])
    np.testing.assert_array_equal(original[1], np.array([12.5, 20.5]) / 33)
    assert modes.tobytes() == original[0].tobytes()
    assert weights.tobytes() == original[1].tobytes()
    np.testing.assert_array_equal(radii, [11., 4.25])
    median = core.fit_archive_modes_with_cluster_radii(tail, U, max_modes=2, quantile=0.5)
    np.testing.assert_array_equal(median[2], [10., 4.])
    empty = core.fit_archive_modes_with_cluster_radii(tail, U[:, :0])
    assert [a.shape for a in empty] == [(0, 0), (0,), (0,)]


class _ProbeTask:
    d = 3
    gamma = 0.

    def __init__(self):
        self.samples = []

    def evaluate(self, Z):
        self.samples.append(Z.copy())
        return 1. + Z[:, -1] ** 2


def test_pilot_radii_rescale_only_nonzero_probes_and_keep_fresh_integration():
    task = _ProbeTask()
    U = np.eye(3)[:, :2]
    modes = np.array([[1., 0.], [0., 2.], [0., 0.]])
    weights = np.array([0.5, 0.3, 0.2])
    fit = (U, modes, weights)
    radii = np.array([8., 1., 3.])
    result = core.run_as_dis_estimator(
        task, 128, np.random.default_rng(7), *fit, n0=6, sign_rule="G_C_sqrt",
        radius_mult=1.45, pilot_radii=radii,
    )
    pilot, integration = task.samples
    rng = np.random.default_rng(7)
    expected = rng.standard_normal((6, 3))
    expected[:, :2] *= 0.35
    expected[:4, :2] += [[4., 0.], [-4., 0.], [0., 1.], [0., -1.]]
    np.testing.assert_allclose(pilot, expected, atol=1e-14)
    assert not result.abstained
    fresh, _ = core.draw_subspace_mixture(
        U, np.vstack((modes, -modes)), result.extra["proposal_weights"], 122, rng,
    )
    np.testing.assert_array_equal(integration, fresh)
    for invalid in (radii[:2], [1., -1., 0.], [np.nan, 2., 0.]):
        with pytest.raises(ValueError):
            core.run_as_dis_estimator(task, 128, rng, *fit, pilot_radii=invalid)


def test_library_comparator_options_are_forwarded(monkeypatch):
    task = _ProbeTask()
    rng = np.random.default_rng(55)
    tail = rng.normal(size=(60, 3))
    tail[:, 0] += 2.
    seen = []
    draw = baselines._draw_pilot

    def observe(*args, **kwargs):
        seen.append(inspect.signature(draw).bind(*args, **kwargs).arguments["radius_mult"])
        return draw(*args, **kwargs)

    monkeypatch.setattr(baselines, "_draw_pilot", observe)
    monkeypatch.setattr(gates, "_draw_pilot", observe)
    for options in ({}, dict(radius_mult=1.45)):
        core.archive_projected_ce_is(task, 128, rng, np.eye(3)[:, :1], tail,
                                     pilot="focused", **options)
        result = core.axis_aligned_archive_dis(task, 128, rng, tail, k=1,
                                               sign_rule="G_C_sqrt", **options)
        assert result.extra["sign_rule"] == "G_C_sqrt"
    assert seen == [1.20, 1.20, 1.45, 1.45]
    assert gates.V22_PILOT_RADIUS_MULT == 1.45 and gates.V22_PILOT_RADIUS_CAP == 4.
    assert inspect.signature(core.run_as_dis_estimator).parameters["radius_mult"].default == 1.20


def test_ru_tolerance_and_disjoint_block_reference():
    assert core.check_replay_ru_inequality(1e6 + 9e-5, 1e6)
    assert not core.check_replay_ru_inequality(1e6 + 2e-4, 1e6)
    assert core.check_replay_ru_inequality(9e-11, 0.)
    assert not core.check_replay_ru_inequality(2e-10, 0.)
    assert not core.check_replay_ru_inequality(1., np.inf)
    losses = np.random.default_rng(7).exponential(size=1600)
    ref = core.eight_block_ru_reference(losses)
    assert ref["n_blocks"] == 8
    for side, statistic in (("lower", core.weighted_ru_cvar), ("upper", core.cvar_upper_bracket)):
        values = [statistic(block, np.ones(200)) for block in losses.reshape(8, 200)]
        assert ref[f"block_{side}_mean"] == pytest.approx(np.mean(values))
        assert ref[f"block_{side}_var"] == pytest.approx(np.var(values, ddof=1))
    full, eta = core.weighted_ru_cvar(losses, np.ones(1600), return_eta=True)
    assert ref["full_cvar"] == full
    assert ref["full_se"] == pytest.approx(np.maximum(losses - eta, 0.).std(ddof=1) / 0.4)
    with pytest.raises(ValueError):
        core.eight_block_ru_reference(losses[:-1])


def test_tv_bound_combines_all_probes_with_projected_covariance():
    V = np.eye(4)[:, :2]
    U = np.array([[0.6, 0., 0.8, 0.], [0., 1., 0., 0.]]).T
    old = np.array([[1., 1.], [-1., -1.]])
    new = old + [[1., 0.], [0., -0.5]]
    d2 = 0.6**2 / (1 - (1 - 0.35**2) * 0.6**2) + 0.5**2 / 0.35**2
    bound = core.gaussian_tv_overlap_bound
    assert bound(V, U, old, new) == pytest.approx(2 * ndtr(np.sqrt(d2) / 2) - 1)
    assert bound(V, U, old, old) == 0.
    assert bound(V, np.eye(4)[:, 2:], old, new) == 0.


def full_config():
    args = SimpleNamespace(smoke=False, use_kf49_fixture=False, ieee_case_path=None,
                           ieee_replay_block_size=10, num_shards=96, domains=list(study.DOMAINS))
    return study.configuration(args)


def test_pinned_design_and_complete_development_provenance(monkeypatch):
    sources = study.source_provenance()
    assert sources["manifest_sha256"] == study.MANIFEST_SHA256
    assert sources["input_sha256"] == {"ieee118": study.CASE118_SHA256, "kf49": study.KF49_SHA256}
    assert study.source_provenance(True)["input_sha256"] == {"ieee118": study.CASE118_SHA256}
    for name in ("__init__", "ieee_corrective_opf", "kf49_nonlinear", "supply_recourse"):
        path = f"src/archive_subspace_is/benchmarks/{name}.py"
        assert sources["source_sha256"][path] == study.file_sha256(PROJECT / path)

    manifest = study.read_json(study.MANIFEST)
    design = manifest["prospective_v2_2_dev_design"]
    assert design["bootstrap_percentile_convention"] == {"lower": "lower", "upper": "higher"}
    design["bootstrap_percentile_convention"]["upper"] = "linear"
    monkeypatch.setattr(study, "read_json", lambda path: manifest)
    with pytest.raises(ValueError, match="manifest"):
        full_config()


def test_kf49_rejects_unapproved_paths_before_open(tmp_path, monkeypatch):
    cfg = full_config()
    linked_folder = tmp_path / "linked"
    linked_folder.symlink_to(tmp_path, target_is_directory=True)
    linked_file = tmp_path / "folder"
    linked_file.mkdir()
    (linked_file / study.kf.KF49_FILENAME).symlink_to(tmp_path / "untrusted")
    monkeypatch.setattr(Path, "open", lambda *a, **kw: pytest.fail("unexpected file open"))
    for folder in (linked_folder, linked_file, tmp_path / "CASE300" / "other"):
        with pytest.raises(PermissionError):
            study.make_suite(SimpleNamespace(kf49_data_dir=folder), cfg, "kf49")
    monkeypatch.setenv("KF49_DATA_DIR", str(linked_folder))
    with pytest.raises(PermissionError):
        study.make_suite(SimpleNamespace(kf49_data_dir=None), cfg, "kf49")
    monkeypatch.setattr(study.kf, "KF49_FILENAME", "renamed.zip")
    with pytest.raises(PermissionError):
        study.make_suite(SimpleNamespace(kf49_data_dir=tmp_path), cfg, "kf49")


@pytest.mark.parametrize("budget,n0,h", [(128, 16, 3), (256, 24, 4), (512, 24, 4)])
def test_frozen_arm_matrix_matches_axis_and_separates_ce_radii(budget, n0, h):
    model = {"tail_m1": np.ones((4, 4)), "q75_m1": np.array([3.7])}
    for j, fit in enumerate(("m1", "m1b", "axis_matched", "axis_tuned")):
        model["U_" + fit] = np.eye(4)[:, j:j+1]
        model["modes_" + fit] = np.array([[j + 1.]])
        model["weights_" + fit] = np.ones(1)
    arms = study.arm_matrix("kf49", model, budget)
    assert set(arms) == set(study.rs_arms("kf49"))
    assert study.PAIR_OMC in arms
    for arm, fit in [(study.PRIMARY, "m1"), (study.AXIS, "axis_matched"),
                     ("axis_aligned_tuned_rank", "axis_tuned"), (study.M1B, "m1b")]:
        run, params, options = arms[arm]
        assert run is core.run_as_dis_estimator
        assert all(p is model[key + fit] for key, p in zip(("U_", "modes_", "weights_"), params))
        assert options == dict(sign_rule="G_C_sqrt", radius_mult=1.45, pilot="focused",
                               pilot_width=.35, n0=n0, h_min=h, comp_scale=1.15,
                               alpha=.10, alpha_rule="fixed", clip_cv=True)
    assert arms[study.CE][2]["radius_mult"] == arms[study.LEGACY][2]["radius_mult"] == 1.20
    assert arms[study.CE_MATCHED][2]["radius_mult"] == 1.45
    assert arms[study.P1][2]["pilot_radii"] is model["q75_m1"]


def test_ru_diagnostics_use_opposite_blocks_and_distinct_task_replay_variances():
    refs = [dict(n_blocks=8, block_lower_mean=2., block_upper_mean=4., block_lower_var=8.,
                 block_upper_var=16., full_cvar=3., full_se=.25)] * 2
    L = np.array([[1., 3.], [2., 2.]])
    U = np.array([[4., 8.], [3., 5.]])
    stats = study.ru_diagnostics(L, U, refs)
    assert stats["passed"] and stats["violations"] == 0
    assert stats["z_L"] == pytest.approx((2 - 4) / (np.sqrt(1 + 2 * 16/8) / 2))
    assert stats["z_U"] == pytest.approx((5 - 2) / (np.sqrt(5 + 2 * 8/8) / 2))
    assert stats["z_U_full"] == pytest.approx((5 - 3) / (np.sqrt(5 + 2 * .25**2) / 2))
    U[0, 0] = .9
    stats = study.ru_diagnostics(L, U, refs)
    assert stats["violations"] == 1 and not stats["passed"]
    fixed = [dict(refs[0], block_lower_var=0, block_upper_var=0, full_se=0)]
    assert study.ru_diagnostics([[3., 3.]], [[3., 3.]], fixed)["passed"]
    assert not study.ru_diagnostics([[5., 5.]], [[5., 5.]], fixed)["passed"]


def test_direct_harmonic_bootstrap_and_invalid_denominators():
    rows = [{a: {"cvar_99": [v, v]} for a, v in
             zip((study.PRIMARY, study.MC, study.CE, study.SYMMETRIC), values)}
            for values in ((2., 1., 4., 4.), (2., 4., 1., 4.))]
    truths = [dict(domain=d, cvar_99_true=0.) for d in ("ieee118", "kf49")]
    oracle = np.zeros((2, 100))
    bounds = study.harmonic_lower_bounds(rows, truths, oracle, 12)
    # One task per stratum. Comparing the MC efficiencies would give a different answer.
    assert bounds[study.CE] == pytest.approx(1 / ((.25 + 4) / 2))
    assert bounds[study.SYMMETRIC] == 4
    rows[1][study.CE]["cvar_99"] = [0., 0.]
    assert study.harmonic_lower_bounds(rows, truths, oracle, 12)[study.CE] is None


@pytest.mark.parametrize("sign", [-1, 1])
def test_paired_relative_tost_keeps_the_stochastic_margin(sign):
    mc = np.linspace(.1, .9, 48)
    D = sign * (.15 * mc - .001)
    result = study.paired_relative_tost(D, mc)
    assert result["equivalent"] and result["df"] == 47
    for key, x in (("u95_X1", D - .15 * mc), ("u95_X2", -D - .15 * mc)):
        assert result[key] == pytest.approx(x.mean() + t.ppf(.95, 47) * x.std(ddof=1)/np.sqrt(48))
    assert not study.paired_relative_tost(sign * .15 * mc, mc)["equivalent"]
    assert not study.paired_relative_tost(sign * .16 * mc, mc)["equivalent"]


def test_kf49_panel_is_distinct_and_balanced_and_shards_cover_each_replay_once():
    args = SimpleNamespace(kf49_data_dir=None)
    cfg = full_config()
    fixture = dict(cfg, use_kf49_fixture=True)
    scalar = study.make_suite(args, fixture, "kf49").target_tasks
    tasks = study.kf49_rs_panel(args, fixture)
    assert len(scalar) == 12 and len(tasks) == 48
    assert not {x.task_id for x in scalar} & {x.task_id for x in tasks}
    counts = study.kf49_balance(tasks)
    assert len(counts) == 8 and set(counts.values()) == {6}
    assert all(s.count("-") % 2 for s in counts)
    with pytest.raises(ValueError):
        study.kf49_balance([tasks[0]] * 48)

    prepared = {"kf49": {"truths": {"rs": tasks, "shift": [None] * 3}},
                "supply80": {"truths": {"shift": [None] * 15}}}
    work = list(study.work_plan(cfg, prepared))
    for i in range(96):
        shard = work[i::96]
        assert sum(stop-start for _, g, _, start, stop in shard if g == "rs") == 40
        assert sum(stop-start for _, g, _, start, stop in shard if g == "shift") == 60
    assert [(a, b) for d, g, i, a, b in work if (d, g, i) == ("kf49", "shift", 0)] == [
        (i, i+10) for i in range(0, 320, 10)]


@pytest.mark.parametrize("bounds,expected", [
    ((.8, -.1, .1, .3), True),
    ((1.25, .3, -.1, -.2), True),
    ((1.25001, .3, -.1, -.2), False),
    ((1.1, .1, -.2, 0.), False),
    ((1.2, .1, None, -.3), False),
])
def test_empirical_shift_conjunction(bounds, expected):
    assert study.empirical_shift_conjunction(*bounds) is expected


def test_shift_bootstrap_uses_whole_paired_vectors_and_equal_task_ratios():
    rows = []
    for i, scale in enumerate([1., 10.]):
        shared = np.arange(1., 21.) * scale
        rows.append({arm: dict({m: shared * a for m in study.METRICS}, abstained=[True] * 20)
                     for arm, a in [(study.PRIMARY, [.5, 1.][i]), (study.MC, 1.),
                                    (study.STATIC, 2.), (study.SYMMETRIC, 3.)]})
    truths = [dict(task_id=i, p_true=0., cvar_99_true=0.) for i in range(2)]
    bank = np.zeros((2, 20000, 2))
    results = study.shift_statistics(rows, truths, bank, 256, study.BOOTSTRAP_SEED)
    for stats in results.values():
        assert stats["passed"] and stats["worst_task"] == 1
        assert stats["x_G"] == stats["u95_G"] == .625
        assert stats["u975_G_minus_S"] == pytest.approx(.625 - 4.)
        assert stats["u975_G_minus_Y"] == pytest.approx(.625 - 9.)
    rows[1][study.MC]["p_raw"] = np.zeros(20)
    invalid = study.shift_statistics(rows, truths, bank[:, :10], 256, 9)
    assert invalid["p_raw"]["u95_G"] is None and not invalid["p_raw"]["passed"]


def test_exact_null_pilot_invariance_including_active_history():
    class Null:
        d, gamma, domain = 5, 0., "kf49"

        def evaluate(self, Z):
            return np.maximum(Z[:, -1] - 1., 0.)

    params = np.eye(5)[:, :2], np.array([[1., 2.], [2., -2.]]), np.array([.4, .6])
    for B in study.H_SCHEDULE:
        trials = [study.pilot_invariance(Null(), B, params, seed) for seed in range(20)]
        assert all(t["passed"] and t["hit_vector"] and t["stage2"] and t["proposal"] for t in trials)
        assert any(not t["activated"] for t in trials)
        active = study.targeted_activation(Null(), B, params)
        assert active["passed"] and active["activated"] and active["H"] >= study.H_SCHEDULE[B]


def passing_evidence():
    """Complete synthetic gate inputs for both the primary and one ablation."""
    cfg = full_config()
    adapt = "focused_G_C_adapt"
    summary = dict(config=cfg, aligned_results={}, all_domains={}, rs_results={},
                   exact_null_safety={}, shift_conjunction={}, prepared_archives={},
                   exact_null_certificate=core.certify_all_27_exact_nulls(study.H_SCHEDULE))
    scalar = dict(n_tasks=12, replays_per_task=80)
    for metric in study.METRICS:
        scalar[metric] = dict(bias_zscore=0., **{"equal_task_harmonic_vrf_vs_" + a:
                              (2.01 if a == study.OMC else 2.)
                              for a in (study.AXIS, study.OMC, study.PAIR_OMC)})
    scalar["cvar_99"].update(
        harmonic_vrf_lcl95={a: 1.01 for a in study.BOOTSTRAP_REFS},
        target_frac_zero_is_full_support=True, target_frac_zero_bias_zscore=0.,
        ru_diagnostics=dict(violations=0, n_replays=960, z_L=1., z_U=-1., se_L=1., se_U=1.,
                            passed_L=True, passed_U=True))
    for domain in study.DOMAINS:
        arms = study.rs_arms(domain)
        aligned = summary["aligned_results"][domain] = {}
        null = summary["exact_null_safety"][domain] = {}
        shift = summary["shift_conjunction"][domain] = {}
        truths = [dict(task_id=str(p), domain=domain, p_true=p, archive_overlap=0.)
                  for p in (.005, .01, .02)]
        summary["prepared_archives"][domain] = dict(
            k_wishart=2, truths={"exact_null": truths}, rs_sign_counts={str(i): 6 for i in range(8)})
        row = dict(n_tasks=study.RS_TASKS[domain], replays_per_task=80, mean_cvar_regret=.1,
                   mean_tie_aware_regret=.05, pcs_exact=.8, pcs_tol=.9, paired_vs_baselines={
                       study.MC: dict(regret_diff_ci95=[-.1, -.01]),
                       study.OMC: dict(regret_diff_ci95=[-.1, -.01],
                                       tost=study.paired_relative_tost(np.zeros(48), np.ones(48))),
                       study.PAIR_OMC: dict(regret_diff_ci95=[.1, .2])})
        summary["rs_results"][domain] = {
            "aligned": {a: copy.deepcopy(row) for a in arms},
            "near_tie": {a: dict(row, n_tasks=2, pcs_exact=0., pcs_tol=0.) for a in arms}}
        for B in cfg["budgets"]:
            key = str(B)
            aligned[key] = {a: copy.deepcopy(scalar) for a in arms}
            common = set.intersection(*(set(study.rs_arms(d)) for d in study.DOMAINS))
            summary["all_domains"][key] = {a: dict(scalar, n_tasks=36) for a in common}
            shift[key] = {m: dict(n_tasks={"ieee118": 12, "kf49": 3, "supply80": 15}[domain],
                                  replays_per_task=study.SHIFT_REPLAYS[domain], bootstrap_draws=20000,
                                  x_G=.5, x_S=1., x_Y=1., u95_G=.6, u975_G_minus_1=-.3,
                                  u975_G_minus_S=-.2, u975_G_minus_Y=-.1) for m in study.METRICS}
            cells = {}
            for truth in truths:
                report = dict(study.gate_options(study.PRIMARY, B), domain=domain, B=B,
                              p=truth["p_true"], replays_per_k=250, orthogonality_frob=0.,
                              strata=[dict(k=k, alpha_eff=.1) for k in study.K_VALUES
                                      if k >= study.H_SCHEDULE[B]], all_below_1_25=True,
                              within_analytical_bounds=True, ratios=dict.fromkeys(study.METRICS, 1.),
                              analytical_upper=dict.fromkeys(study.METRICS, 1.1))
                cells[truth["task_id"]] = dict(n_total=200, clopper_pearson_lcl=.98,
                    stratified_verification=report, pilot_invariance=dict(
                        n=200, passed=True, targeted=dict(activated=True, passed=True)))
            null[key] = {a: dict(per_task=copy.deepcopy(cells)) for a in (study.PRIMARY, adapt)}
    return summary


@pytest.mark.parametrize("metric", ["p_cv", "cvar_99"])
def test_ieee118_omc_g2_is_strict_but_g3_includes_equality(metric):
    evidence = passing_evidence()
    cell = evidence["aligned_results"]["ieee118"]["256"][study.PRIMARY][metric]
    key = "equal_task_harmonic_vrf_vs_" + study.OMC
    cell[key] = 2.0
    score = study.v2_2_promotion_scorecard(evidence)
    assert score["G3"]["passed"] and not score["G2"]["passed"] and not score["all_passed"]
    cell[key] = np.nextafter(2., np.inf)
    assert study.v2_2_promotion_scorecard(evidence)["all_passed"]


def test_no_promotion_when_only_the_ablation_passes():
    evidence = passing_evidence()
    score = study.v2_2_promotion_scorecard
    assert score(evidence)["all_passed"] is True
    cell = evidence["aligned_results"]["kf49"]["128"]
    cell[study.PRIMARY]["cvar_99"]["ru_diagnostics"]["violations"] = 1
    result = score(evidence)
    assert not result["G1"]["passed"] and all(result[f"G{i}"]["passed"] for i in range(2, 6))
    assert result["all_passed"] is False and result["selected_rule"] is None
    # Every other gate input is identical. Substituting the ablation's intact
    # cell in this synthetic fixture demonstrates that it would have passed.
    cell[study.PRIMARY] = cell["focused_G_C_adapt"]
    assert score(evidence)["all_passed"] is True
    evidence["config"]["seed"] += 1
    assert score(evidence)["all_passed"] is False
    del evidence["aligned_results"]["ieee118"]["256"][study.PRIMARY]
    assert score(evidence)["all_passed"] is False


def test_staged_smoke(tmp_path, monkeypatch):
    # Exercise both analytical and resampled shift banks, disjoint R&S tasks,
    # replay chunk merging and explicit reduction without real KF data.
    common = [sys.executable, str(PROJECT / "scripts/run_phase2_v22_study.py"),
              "--smoke", "--domains", "kf49,supply80", "--use-kf49-fixture",
              "--ieee-replay-block-size", "3"]
    single = tmp_path / "single"
    subprocess.run([*common, "--output-dir", str(single), "--num-shards", "1"], check=True)
    cli = [*common, "--num-shards", "4", "--output-dir", str(tmp_path)]
    for stage, index in [("prepare", 0), *(("shard", i) for i in (3, 1, 2, 0)), ("reduce", 0)]:
        subprocess.run([*cli, "--stage", stage, "--shard-index", str(index)], check=True)
    output = tmp_path / "phase2_v22_summary.json"
    frozen_path = tmp_path / "frozen_transfer_predictor_v22.json"
    assert frozen_path.read_bytes() == (single / frozen_path.name).read_bytes()

    def scientific_bytes(path):
        # Only timings, partition metadata and the dependent digests may differ.
        skip = {"archive_wall_sec", "wall_sec_total", "rs_wall_sec",
                "batch", "num_shards", "release_digests"}
        def strip(record):
            return {key: value for key, value in record.items() if key not in skip}
        return json.dumps(json.loads(path.read_bytes(), object_hook=strip), sort_keys=True).encode()

    assert scientific_bytes(output) == scientific_bytes(single / output.name)
    summary = study.read_json(output)
    frozen = study.read_json(frozen_path)
    shards = sorted((tmp_path / "shards").glob("shard_*.json"))
    assert len(shards) == 4
    assert summary["release_digests"] == dict(
        shard_sha256={p.name: study.file_sha256(p) for p in shards},
        frozen_predictor_sha256=study.file_sha256(frozen_path))
    for path in (tmp_path / "prepared").glob("*.npz"):
        with np.load(path, allow_pickle=False) as bank:
            assert {"tail_m1", "q75_m1", "aligned_0_bootstrap"} <= set(bank.files)
            assert all(key in ("tail_m1", "q75_m1") or key.startswith(("U_", "modes_", "weights_"))
                       or key.endswith("_bootstrap") for key in bank.files)
    score = summary["v2_2_promotion_scorecard"]
    assert not score["all_passed"] and not score["full_dev_design"]
    assert score["G5"]["checks"]["all_27_certificates"]
    assert all(score["G5"]["targeted"].values())
    assert frozen["source_code_sha"] == summary["provenance"]["source_code_sha"]
    assert frozen["threshold"] == .5 and frozen["primary"] == study.PRIMARY
    assert len(frozen["coef"]) == len(frozen["means"]) == len(frozen["stds"]) == len(frozen["feature_names"])
    assert set(summary["prepared_archives"]["kf49"]["rs_sign_counts"].values()) == {6}
    rs = summary["rs_results"]["kf49"]
    assert rs["aligned"][study.PRIMARY]["n_tasks"] == 48
    assert rs["near_tie"][study.PRIMARY]["n_tasks"] == 2
    assert study.PAIR_OMC in rs["aligned"]
    for domain in ("kf49", "supply80"):
        for B in ("128", "256", "512"):
            inv = summary["exact_null_safety"][domain][B][study.PRIMARY]["per_task"]
            assert all(c["pilot_invariance"]["passed"] and c["pilot_invariance"]["n"] == 8
                       for c in inv.values())
            assert len(summary["partial_overlap"][domain][B]["sweep"]) == 7
            assert set(summary["shift_conjunction"][domain][B]) == set(study.METRICS)
            task = summary["scalar_mse_decomposition"][domain]["aligned"][B][0]
            mse = summary["per_task"][domain][B][0]["arms"][study.PRIMARY]["p_cv"]["mse"]
            assert sum(p["contribution"] for p in task["p_cv"].values()) == pytest.approx(mse)
    predictor = summary["transfer_predictor"]
    assert all(r["feature_replay_index"] == 0 and r["label_replay_range"][0] == 1
               for r in predictor["predictions"])
    for group in ("all_tasks", "excluding_exact_null"):
        for model in ("ridge", "hit_threshold"):
            assert set(predictor[group][model]) >= {"auc", "accuracy", "positive_vrf_precision"}

    # A queued worker may verify the frozen output, but cannot recompute or replace it.
    monkeypatch.setattr(study, "reduce_results", lambda *args: pytest.fail("repeated reduction"))
    monkeypatch.setattr(study, "write_json", lambda *args: pytest.fail("overwritten release"))
    monkeypatch.setattr(sys, "argv", [*cli[1:], "--stage", "reduce"])
    study.main()
    for path in (*shards, frozen_path):
        original = path.read_bytes()
        path.write_bytes(original + b"\n")  # valid JSON and identical dimensions
        with pytest.raises(ValueError, match="SHA-256"):
            study.main()
        path.write_bytes(original)
    original_hash = study.file_sha256
    monkeypatch.setattr(study, "file_sha256", lambda p: "0" * 64 if p.name == "supply_recourse.py"
                        else original_hash(p))
    for stage in ("shard", "reduce"):
        monkeypatch.setattr(sys, "argv", [*cli[1:], "--stage", stage])
        with pytest.raises(ValueError, match="Incompatible"):
            study.main()
