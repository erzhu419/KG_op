"""Check the prospective dev design even before the Track 1 estimators are merged."""

import ast
import hashlib
import json
import sys
from importlib.util import find_spec
from inspect import signature
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import beta

PROJECT = Path(__file__).resolve().parents[1]
RUNNER = PROJECT / "scripts" / "run_phase2_dev_study.py"
sys.path.insert(0, str(RUNNER.parent))
import run_phase2_dev_study as runner
from archive_subspace_is import baselines, gates_and_estimators


DOMAINS = ("ieee118", "kf49", "supply80")
CANDIDATES = {"focused_G_C_h344", "focused_G_C_sqrt", "focused_G_C_adapt",
              "focused_G_C_adapt_alpha"}
BASELINES = {
    "crude_mc", "omc_structural_trigger_is", "archive_projected_ce_is",
    "deo_murthy_ssis_published", "quadratic_ssis_variant", "axis_aligned_matched_rank",
    "axis_aligned_tuned_rank", "rot_static_dis_nopilot", "as_dis_sym0_nopilot",
    "unimodal_antipodal", "cold_projected_ce_is", "cold_full_ce_is", "zerosim_proxy_best_is",
}
SPECIAL = {"ieee118": {"omc_structural_trigger_defensive"},
           "kf49": {"omc_kf49_pair_intersection"}, "supply80": set()}
RS_COMMON = BASELINES | CANDIDATES | {"focused_G_A_h344", "focused_G_B_h344"}
COMMON = RS_COMMON | {"M1b_focused_G_C_adapt"}


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _config(monkeypatch, folder, *options):
    monkeypatch.setattr(sys, "argv", [str(RUNNER), "--output-dir", str(folder), *options])
    return runner.configuration(runner.parse_args())


def test_python310_and_provenance():
    ast.parse(RUNNER.read_text(), feature_version=(3, 10))
    manifest = PROJECT / "workflow" / "02_plan" / "protocol_manifest_v2_1.json"
    assert runner.MANIFEST == manifest
    stamps = runner.source_provenance()
    assert stamps["manifest_sha256"] == _digest(manifest)
    assert stamps["source_sha256"] == {
        str(path.relative_to(PROJECT)): _digest(path)
        for path in (RUNNER, *(PROJECT / "src").rglob("*.py"))
    }


def test_prepared_digest_is_part_of_shard_identity(monkeypatch, tmp_path):
    cfg = _config(monkeypatch, tmp_path, "--domains", "supply80")
    sources = runner.source_provenance()
    prepared = {"supply80": {"npz_sha256": "a" * 64}}
    original = runner.batch_identity(cfg, prepared, sources)
    assert original["provenance"]["prepared_npz_sha256"] == {"supply80": "a" * 64}
    prepared["supply80"]["npz_sha256"] = "b" * 64
    changed = runner.batch_identity(cfg, prepared, sources)
    assert original["batch"] != changed["batch"]
    monkeypatch.setattr(runner, "read_json", lambda _: dict(original, shard_index=0, items=[]))
    with pytest.raises(ValueError, match="Incompatible"):
        runner.read_shard(tmp_path / "stale.json", changed, 0, [], prepared)


def test_dev_config_and_arm_matrix(monkeypatch, tmp_path):
    cfg = _config(monkeypatch, tmp_path)
    assert cfg["protocol"] == "2.1"
    assert (cfg["suite_seed"], cfg["seed"]) == (2027, 20261230)
    assert tuple(cfg["domains"]) == DOMAINS
    assert cfg["budgets"] == [128, 256, 512]
    assert cfg["n0_schedule"] == {"128": 16, "256": 24, "512": 24}
    assert cfg["h_schedule"] == {"128": 3, "256": 4, "512": 4}
    assert cfg["k_values"] == [3, 4, 5, 6]
    assert (cfg["n_archive"], cfg["n_targets"], cfg["n_archive_draws"]) == (12, 12, 4096)
    assert (cfg["dev_replays"], cfg["null_replays"], cfg["stratified_replays_per_k"]) == (80, 200, 250)
    assert cfg["manifest_stratified_replays_per_k"] == 250
    assert cfg["bootstrap_draws"] == 1000
    assert set(runner.CANDIDATES) == CANDIDATES
    for domain in DOMAINS:
        assert set(runner.rs_arms(domain)) == RS_COMMON | SPECIAL[domain]
        budgets, arms, replays = runner.design(cfg, "aligned", domain)
        assert budgets == cfg["budgets"] and replays == 80
        assert len(arms) == len(set(arms))
        assert set(arms) == COMMON | SPECIAL[domain]
        for group, count_replays in (("shift", 80), ("exact_null", 200)):
            budgets, arms, replays = runner.design(cfg, group, domain)
            assert budgets == cfg["budgets"] and replays == count_replays
            assert CANDIDATES | {"crude_mc", "as_dis_sym0_nopilot", "rot_static_dis_nopilot"} <= set(arms)

    with pytest.raises(ValueError, match="--smoke"):
        _config(monkeypatch, tmp_path, "--use-kf49-fixture")
    with pytest.raises(PermissionError, match="sealed"):
        _config(monkeypatch, tmp_path, "--smoke", "--ieee-case-path", "case300.m")
    smoke = _config(monkeypatch, tmp_path, "--smoke", "--use-kf49-fixture")
    assert smoke["stratified_replays_per_k"] == 20
    assert smoke["use_kf49_fixture"]
    assert not list(tmp_path.iterdir())


def test_full_replay_work_plan(monkeypatch, tmp_path):
    cfg = _config(monkeypatch, tmp_path, "--ieee-replay-block-size", "31")
    groups = {"aligned": 12, "shift": 12, "rho_0.08": 4, "exact_null": 3}
    prepared = {"ieee118": {"truths": {g: range(n) for g, n in groups.items()}},
                "supply80": {"truths": {"aligned": range(12)}}}
    plan = list(runner.work_plan(cfg, prepared))
    expected = []
    for group, count_tasks in groups.items():
        blocks = [(0, 200)] if group == "exact_null" else [(0, 31), (31, 62), (62, 80)]
        expected.extend(("ieee118", group, i, lo, hi)
                        for i in range(count_tasks) for lo, hi in blocks)
    expected.extend(("supply80", "aligned", i, 0, 80) for i in range(12))
    assert plan == expected


def test_manifest_replay_counts_allow_one_global_winner(monkeypatch, tmp_path):
    cfg = _config(monkeypatch, tmp_path)
    assert (cfg["dev_replays"], cfg["null_replays"], cfg["stratified_replays_per_k"]) == (80, 200, 250)
    monkeypatch.setattr(runner, "estimation_gates", lambda summary, arm: {
        gate: {"passed": True} for gate in ("G1", "G2", "G3")
    })
    for gate in ("decision_gate", "safety_gate"):
        monkeypatch.setattr(runner, gate, lambda summary, arm: {"passed": True})
    scores = {arm: {"cvar_99": {"harmonic_vrf_lcl95": {
        runner.MC: 2.0 if arm == runner.ADAPT_ALPHA else 1.5
    }}} for arm in CANDIDATES}
    summary = dict(config=cfg, all_domains={"256": scores})
    card = runner.promotion_scorecard(summary)
    assert card["full_dev_design"] is True
    assert card["promotion"] is card["passed"] is True
    assert card["selected_rule"] == runner.ADAPT_ALPHA
    cfg["stratified_replays_per_k"] = 200
    stale = runner.promotion_scorecard(summary)
    assert not stale["full_dev_design"] and not stale["promotion"]
    assert stale["selected_rule"] is None


def test_gate_options_are_shared_across_domains(monkeypatch):
    monkeypatch.setattr(runner, "gates_and_estimators",
                        SimpleNamespace(default_h_min=lambda b: 3 if b <= 128 else 4))
    rules = {
        "focused_G_C_h344": "G_C_global_local_model_averaging",
        "focused_G_C_sqrt": "G_C_sqrt",
        "focused_G_C_adapt": "G_C_adapt",
        "focused_G_C_adapt_alpha": "G_C_adapt",
        "focused_G_A_h344": "G_A_hierarchical",
        "focused_G_B_h344": "G_B_pairwise",
    }
    for budget, n0, h in ((128, 16, 3), (256, 24, 4), (512, 24, 4)):
        for arm, sign in rules.items():
            assert runner.gate_options(arm, budget) == {
                "sign_rule": sign, "n0": n0, "h_min": h, "alpha": 0.10,
                "alpha_rule": "adaptive_h" if arm == "focused_G_C_adapt_alpha" else "fixed",
            }


def test_paired_harmonic_bounds_fail_closed_per_comparator():
    names = [*runner.CANDIDATES, *runner.BOOTSTRAP_REFS]
    domains = ["ieee118", "ieee118", "kf49", "kf49"]
    errors = np.arange(1.0, 17.0).reshape(4, 4)
    squared = np.stack([errors * x for x in (1, 2, 3, 4, 8, 4, 2)])
    bounds = runner.harmonic_lower_bounds(squared, names, domains, 123)
    assert bounds[runner.PRIMARY] == {runner.MC: 8, runner.CE: 4, runner.SYMMETRIC: 2}
    assert bounds[runner.ADAPT_ALPHA][runner.MC] == 2
    # A zero-error task in CE and a zero-error replay resample in MC must
    # invalidate those comparisons even when pooled MSE is strictly positive.
    squared[names.index(runner.CE), 1] = 0
    squared[names.index(runner.MC), 2, 1:] = 0
    bounds = runner.harmonic_lower_bounds(squared, names, domains, 123)
    assert bounds[runner.PRIMARY] == {runner.MC: None, runner.CE: None, runner.SYMMETRIC: 2}
    assert runner.harmonic_lower_bounds(squared, names, domains, 123) == bounds


def test_tost_requires_both_one_sided_tests():
    assert runner.paired_tost([-0.01, 0, 0.01], 0.03)["equivalent"]
    wide = runner.paired_tost([-0.1, 0, 0.1], 0.03)
    assert wide["ci90"][0] < 0 < wide["ci90"][1] and not wide["equivalent"]
    for differences in ([0.03, 0.03], [-0.03, -0.03], [0.0]):
        assert not runner.paired_tost(differences, 0.03)["equivalent"]
    assert not runner.paired_tost([0.0, 0.0], 0.0)["equivalent"]


def test_near_tie_ci_is_diagnostic_even_when_it_crosses_zero():
    def rows(domain, regret):
        ledger = dict(n_calls_used=256, n0=0, n2=256)
        arms = {}
        for name in runner.rs_arms(domain):
            value = regret if name == runner.PRIMARY else 1.0
            arms[name] = dict(ledger, **runner.policy_ledger(ledger), rs_wall_sec=0,
                              regret=[value], tie_aware_regret=[max(value - 0.1, 0)],
                              pcs_exact=[value == 0], pcs_tol=[value <= 0.1])
        return arms

    results = {}
    for domain in DOMAINS:
        items = []
        for i in range(12):
            rs = {"aligned": rows(domain, 1.0 if domain == "kf49" else 0.5)}
            if i < 2:
                # Same mean improvement, but the two-task interval has df=1.
                rs["near_tie"] = rows(domain, 1.0 if domain == "kf49" else (0.1, 0.9)[i])
            items.append(dict(domain=domain, rs=rs))
        results[domain] = {regime: runner.summarize_rs(items, regime)
                           for regime in ("aligned", "near_tie")}

    gate = runner.decision_gate({"rs_results": results}, runner.PRIMARY)
    assert gate["passed"] and all("/aligned/" in key for key in gate["checks"])
    diagnostic = gate["near_tie_diagnostic"]
    assert not diagnostic["passed"]
    near = diagnostic["by_domain"]["ieee118"]
    assert (near["n_tasks"], near["df"]) == (2, 1)
    assert (near["mean_cvar_regret"], near["mean_tie_aware_regret"]) == (0.5, 0.4)
    assert (near["pcs_exact"], near["pcs_tol"]) == (0.0, 0.5)
    for ref in (runner.MC, runner.OMC):
        paired = near["paired_vs_baselines"][ref]
        assert paired["regret_diff"] == -0.5 and paired["regret_diff_ci95"][1] > 0
    kf49 = diagnostic["by_domain"]["kf49"]
    assert kf49["paired_vs_baselines"][runner.OMC]["tost"]["equivalent"]
    results["ieee118"]["aligned"][runner.PRIMARY]["n_tasks"] = 2
    assert not runner.decision_gate({"rs_results": results}, runner.PRIMARY)["passed"]


def test_predictor_uses_only_pilot_features_and_training_fold_labels():
    pilot = dict(H=4, n0=16, hp=[3, 0], hm=[0, 1], np_=[4, 4], nm=[4, 4])
    assert runner.pilot_features(pilot) == (0.25, 0.75)
    assert runner.pilot_features(dict(pilot, cvar_99=1e9, p_cv=-1)) == (0.25, 0.75)
    X = np.random.default_rng(102).normal(size=(8, 4))
    y = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    groups = np.repeat(np.arange(4), 2)
    before = runner.held_out_scores(X, y, groups)
    y[:2] = 1 - y[:2]
    after = runner.held_out_scores(X, y, groups)
    np.testing.assert_array_equal(before[:2], after[:2])


def test_predictor_reserves_replay_zero_for_features_only():
    counts = {"aligned": 80, "shift": 80, "exact_null": 200}
    truths = {g: [dict(task_id=g, cvar_99_true=0.25, p_true=0.125)] for g in counts}
    prepared = {"supply80": dict(k_wishart=2, d=80, operators={"m1": {"eigenvalues": [2, 1]}},
                                truths=truths)}
    items = {}
    for group, nr in counts.items():
        mc = dict(cvar_99=[1.25] * nr, p_cv=[0.25] * nr)
        candidate = dict(cvar_99=[0.75] * nr, p_cv=[0.375] * nr,
                         pilot_hit_rate=[0.25] * nr, max_sign_margin=[0.75] * nr)
        items["supply80", group, 0] = {
            "budgets": {"256": {runner.MC: mc, runner.PRIMARY: candidate}}
        }

    def evaluate():
        return runner.transfer_predictor(prepared, items, "256", runner.PRIMARY)

    before = evaluate()
    assert before["feature_replay_index"] == 0 and before["label_replay_range"] == [1, 80]
    assert before["label_replay_range_by_group"] == {g: [1, nr] for g, nr in counts.items()}
    for row in before["predictions"]:
        assert row["label_replay_range"] == [1, counts[row["group"]]]
        assert row["vrf_cvar"] == 4.0 and row["beats_mc_cvar"] and row["vrf_p_cv"] == 0.25
    for item in items.values():
        for arm in item["budgets"]["256"].values():
            arm["cvar_99"][0] = 100.0
            arm["p_cv"][0] = 1.0
    assert evaluate() == before

    for item in items.values():
        candidate = item["budgets"]["256"][runner.PRIMARY]
        for key, value in (("pilot_hit_rate", 1.0), ("max_sign_margin", 0.0),
                           ("cvar_99", 2.25), ("p_cv", 0.25)):
            candidate[key][1:] = [value] * (len(candidate[key]) - 1)
    for old, new in zip(before["predictions"], evaluate()["predictions"], strict=True):
        assert new["features"] == old["features"]
        assert new["vrf_cvar"] == 0.25 and not new["beats_mc_cvar"] and new["vrf_p_cv"] == 1.0


def test_certificate_requires_every_cell_and_enclosed_errors():
    report = dict(alpha=0.10, all_27_below_1_25=True, cells=[])
    for domain in DOMAINS:
        for p in (0.005, 0.01, 0.02):
            for B, h in runner.H_SCHEDULE.items():
                report["cells"].append(dict(
                    domain=domain, p=p, B=B, h_min=h, n0=runner.N0_SCHEDULE[B], passed=True,
                    p_raw_upper=1.1, p_cv_upper=1.11, cvar_99_upper=1.25, M_B=1, M_n=1, A=1.2,
                    activation_upper=0.01, denominator_lower=0.97,
                    errors=dict(quadrature_error=0.01, outer_tail_bound=0.01),
                ))
    assert runner.certificate_passes(report)
    assert not runner.certificate_passes(dict(report, cells=report["cells"][:-1]))
    cell = report["cells"][-1]
    for change in (dict(p_cv_upper=1.251), dict(errors={}), dict(denominator_lower=1.0),
                   dict(h_min=3), dict(cvar_99_upper=1.0), dict(denominator_lower=0)):
        report["cells"][-1] = dict(cell, **change)
        assert not runner.certificate_passes(report)


def test_scheduled_certificate_and_seeded_strata_contract(monkeypatch):
    def certify(h_schedule, n0_schedule, alpha):
        return h_schedule, n0_schedule, alpha

    def verify(task, B, U_hat, modes, weights, *, seed, **options):
        return seed, options

    api = SimpleNamespace(certify_all_27_exact_nulls=certify, run_stratified_null_verification=verify)
    monkeypatch.setattr(runner.core, "safety_certificates", api, raising=False)
    monkeypatch.setattr(runner, "gates_and_estimators", SimpleNamespace(default_h_min=lambda B: 4))
    assert runner.exact_null_certificate() == ({128: 3, 256: 4, 512: 4},
                                               {128: 16, 256: 24, 512: 24}, 0.1)
    cfg = dict(stratified_replays_per_k=200)
    seeds = set()
    for arm in CANDIDATES:
        seed, options = runner.stratified_verification(
            SimpleNamespace(domain="supply80"), 512, (None, None, None), arm, 1, cfg
        )
        seeds.add(seed)
        assert options["k_values"] == (3, 4, 5, 6) and options["replays_per_k"] == 200
        assert options["alpha_rule"] == ("adaptive_h" if arm == runner.ADAPT_ALPHA else "fixed")
    assert len(seeds) == 1


def test_estimation_gates_respect_strict_and_inclusive_boundaries():
    def cell():
        stats = {"n_tasks": 12}
        for metric in runner.METRICS:
            stats[metric] = {"bias_zscore": -2.58,
                             "equal_task_harmonic_vrf_vs_" + runner.AXIS: 2.0,
                             "equal_task_harmonic_vrf_vs_" + runner.OMC: 2.1,
                             "equal_task_harmonic_vrf_vs_" + runner.PAIR_OMC: 0.8}
        stats["cvar_99"].update(bracket_holds=True, target_frac_zero_is_full_support=True,
                                target_frac_zero_bias_zscore=2.58,
                                harmonic_vrf_lcl95={ref: 1.1 for ref in runner.BOOTSTRAP_REFS})
        return {runner.PRIMARY: stats}

    aligned = {d: {str(B): cell() for B in runner.H_SCHEDULE} for d in DOMAINS}
    combined = {str(B): cell() for B in runner.H_SCHEDULE}
    summary = dict(aligned_results=aligned, all_domains=combined)
    assert all(g["passed"] for g in runner.estimation_gates(summary, runner.PRIMARY).values())
    aligned["supply80"]["512"][runner.PRIMARY]["p_raw"]["bias_zscore"] = 2.581
    combined["256"][runner.PRIMARY]["cvar_99"]["harmonic_vrf_lcl95"][runner.SYMMETRIC] = None
    aligned["ieee118"]["256"][runner.PRIMARY]["p_cv"]["equal_task_harmonic_vrf_vs_" + runner.OMC] = 2
    aligned["kf49"]["256"][runner.PRIMARY]["p_raw"]["equal_task_harmonic_vrf_vs_" + runner.AXIS] = 1.99
    gates = runner.estimation_gates(summary, runner.PRIMARY)
    assert not any(g["passed"] for g in gates.values())
    assert not gates["G2"]["checks"]["cross_domain/lcl95_vs_sym0"]
    assert not gates["G2"]["checks"]["ieee118/p_cv/vs_omc"]


def test_stratification_requires_the_active_strata_and_correct_adaptive_defense(monkeypatch):
    monkeypatch.setattr(runner, "gates_and_estimators", SimpleNamespace(default_h_min=lambda B: 4))
    cfg = dict(stratified_replays_per_k=200)
    truth = dict(domain="kf49", p_true=0.01)
    strata = [dict(k=k, alpha_eff=a) for k, a in ((4, 0.25), (5, 0.25), (6, 0.1))]
    report = dict(runner.gate_options(runner.ADAPT_ALPHA, 256), B=256, p=0.01, domain="kf49",
                  replays_per_k=200, all_below_1_25=True, within_analytical_bounds=True,
                  orthogonality_frob=1e-14, ratios={m: 1.2 for m in runner.METRICS}, strata=strata)
    args = (cfg, runner.ADAPT_ALPHA, 256, truth, 2)
    assert runner.stratified_passes(report, *args)
    for change in (dict(replays_per_k=20), dict(strata=strata[1:]), dict(orthogonality_frob=1e-8),
                   dict(within_analytical_bounds=False), dict(all_below_1_25=False)):
        assert not runner.stratified_passes(dict(report, **change), *args)
    strata[1]["alpha_eff"] = 0.1
    assert not runner.stratified_passes(report, *args)


def _track1_available():
    if find_spec("archive_subspace_is.safety_certificates") is None:
        return False
    from archive_subspace_is import safety_certificates

    return (hasattr(gates_and_estimators, "default_h_min")
            and "alpha_rule" in signature(gates_and_estimators.run_as_dis_estimator).parameters
            and all(hasattr(baselines, name) for name in (
                "deo_murthy_ssis_published", "quadratic_ssis_variant", "omc_kf49_pair_intersection"
            ))
            and hasattr(safety_certificates, "certify_all_27_exact_nulls")
            and hasattr(safety_certificates, "run_stratified_null_verification"))


@pytest.mark.skipif(not _track1_available(), reason="Phase 2 Track 1 APIs pending merge")
def test_two_shard_smoke_matches_unpartitioned_bit_for_bit(monkeypatch, tmp_path):
    # Deterministic elapsed times let us compare even the ledger and timing sums.
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=count().__next__))

    def study(shards, block_size):
        folder = tmp_path / str(shards)
        output = folder / "phase2_dev_summary.json"

        def invoke(stage, index=0):
            monkeypatch.setattr(sys, "argv", [
                str(RUNNER), "--output-dir", str(folder), "--smoke", "--use-kf49-fixture",
                "--stage", stage, "--num-shards", str(shards), "--shard-index", str(index),
                "--ieee-replay-block-size", str(block_size),
            ])
            runner.main()

        if shards == 1:
            invoke("all")
        else:
            invoke("prepare")
            invoke("run", 1)
            assert not output.exists()
            invoke("run", 0)
            original = output.read_bytes()
            invoke("run", 1)
            invoke("reduce")
            assert output.read_bytes() == original
        summary = json.loads(output.read_bytes())
        blocks = []
        for index in range(shards):
            shard = json.loads((folder / "shards" / f"shard_{index:04d}.json").read_bytes())
            assert shard["batch"] == summary["batch"]
            assert shard["provenance"] == summary["provenance"]
            blocks.extend(shard["items"])
        cfg = summary["config"]
        if shards == 2:
            assert {x["replay_start"] for x in blocks if x["domain"] == "ieee118"
                    and x["group"] == "aligned"} == set(range(0, cfg["dev_replays"], block_size))
        merged = runner.merge_replay_blocks(blocks, cfg)
        for domain in DOMAINS:
            digest = _digest(folder / "prepared" / f"{domain}_prepared.npz")
            assert summary["provenance"]["prepared_npz_sha256"][domain] == digest
        # Partition settings and their content hash necessarily differ.
        del summary["batch"], cfg["num_shards"], cfg["ieee_replay_block_size"]
        return summary, [merged[key] for key in sorted(merged)]

    reference = study(1, 80)
    actual = study(2, 2)
    assert json.dumps(reference, sort_keys=True, allow_nan=False) == json.dumps(
        actual, sort_keys=True, allow_nan=False)
    summary, _ = actual
    cfg = summary["config"]
    assert runner.certificate_passes(summary["exact_null_certificate"])
    assert summary["v2_1_promotion_scorecard"]["selected_rule"] is None
    assert summary["v2_1_promotion_scorecard"]["sealed_confirmation_locked"]
    candidates = summary["v2_1_promotion_scorecard"]["candidates"]
    assert set(candidates) == CANDIDATES
    for gates in candidates.values():
        for gate in ("G1", "G2", "G3", "G4", "G5"):
            assert isinstance(gates[gate]["passed"], bool)
    for budget, combined in summary["all_domains"].items():
        assert set(combined) == COMMON
        assert all(row["n_tasks"] == 3 * cfg["n_targets"] for row in combined.values())
        for candidate in CANDIDATES:
            assert set(combined[candidate]["cvar_99"]["harmonic_vrf_lcl95"]) == set(runner.BOOTSTRAP_REFS)
            predictor = summary["transfer_predictor"][budget][candidate]
            assert {row["group"] for row in predictor["predictions"]} == {"aligned", "exact_null", "shift"}
            for metric in ("auc", "accuracy", "positive_vrf_precision"):
                assert predictor[metric] is None or 0 <= predictor[metric] <= 1
        for domain in DOMAINS:
            aligned = summary["aligned_results"][domain][budget]
            assert set(aligned) == COMMON | SPECIAL[domain]
            for row in aligned.values():
                assert row["n_calls_used"] == row["n0"] + row["n2"] == int(budget)
                assert 0 <= row["tail_underfilled_rate"] <= 1
                for field in ("tail_fill_frac_mean", "pos_loss_max_weight_p95", "eff_tail_obs_mean"):
                    assert row[field] >= 0
            for candidate in CANDIDATES:
                assert aligned[candidate]["n0"] == (16 if budget == "128" else 24)
                cells = summary["exact_null_safety"][domain][budget][candidate]["per_task"]
                assert len(cells) == 3
                for row in cells.values():
                    n, k = row["n_total"], row["n_abstain"]
                    assert n == cfg["null_replays"]
                    assert row["stratified_verification"]
                    lcl = beta.ppf(0.05, k, n - k + 1) if k else 0
                    assert row["clopper_pearson_lcl"] == pytest.approx(lcl)
    for domain in DOMAINS:
        truths = summary["prepared_archives"][domain]["truths"]["aligned"]
        assert all(truth["static_proposal_leakage"] for truth in truths)
        if domain == "ieee118":
            for truth in truths:
                assert truth["thermal_severity_threshold"] == 0.05
                assert truth["omc_trigger_covers_severe_blackouts"]
                assert not truth["omc_trigger_covers_all_thermal_infeasibilities"]
                assert truth["omc_full_support_arm"] == "omc_structural_trigger_defensive"
                assert truth["omc_defensive_alpha"] == 0.10
        for regime in ("aligned", "near_tie"):
            policies = summary["rs_results"][domain][regime]
            assert set(policies) == RS_COMMON | SPECIAL[domain]
            for name, row in policies.items():
                assert row["allocated_total_calls"] == 6 * 256
                assert row["physical_policy_rows_executed"] == 6 * row["n2"]
                assert row["physical_rs_rows_including_shared_pilot"] == row["n0"] + 6 * row["n2"]
                assert row["rs_wall_sec"] > 0
                assert 0 <= row["pcs_exact"] <= row["pcs_tol"] <= 1
                assert 0 <= row["mean_tie_aware_regret"] <= row["mean_cvar_regret"]
                comparisons = row["paired_vs_baselines"]
                assert set(comparisons) == BASELINES | SPECIAL[domain]
                assert len(comparisons["crude_mc"]["regret_diff_ci95"]) == 2
                if domain == "kf49" and name in CANDIDATES:
                    tost = comparisons["omc_structural_trigger_is"]["tost"]
                    assert tost["margin"] == pytest.approx(0.15 * policies["crude_mc"]["mean_cvar_regret"])
                    if tost["equivalent"]:
                        lo, hi = tost["ci90"]
                        assert -tost["margin"] < lo <= hi < tost["margin"]
                        assert max(tost["p_lower"], tost["p_upper"]) < 0.05
