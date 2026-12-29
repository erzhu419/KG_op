"""Exercise the Phase 1 CLI with separate preparation, worker and reducer processes."""

import hashlib
import json
import math
import subprocess
import sys
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import beta, t


RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "run_phase1_dev_study.py"
sys.path.insert(0, str(RUNNER.parent))
import run_phase1_dev_study as runner


DOMAINS = ("ieee118", "kf49", "supply80")
RS_ARMS = {
    "crude_mc", "omc_structural_trigger_is", "cold_full_ce_is", "deo_murthy_ssis",
    "archive_projected_ce_is", "axis_aligned_matched_rank", "rot_static_dis_nopilot",
    "cold_projected_ce_is", "naive_warm_is", "zerosim_proxy_best_is",
    "axis_aligned_tuned_rank", "unimodal_single", "unimodal_antipodal",
    "as_dis_sym0_nopilot", "focused_G_C",
}
NULL_ARMS = {
    "crude_mc", "as_dis_sym0_nopilot", "rot_static_dis_nopilot", "broad_G_C",
    "focused_G_C", "focused_G_A", "focused_G_B", "archive_projected_ce_is",
}
ALIGNED_ARMS = RS_ARMS | NULL_ARMS | {
    "cold_projected_ce_is", "naive_warm_is", "naive_warm_is_nondefensive",
    "zerosim_proxy_best_is", "axis_aligned_tuned_rank", "unimodal_single",
    "unimodal_antipodal", "broad_G_A", "broad_G_B", "M1b_focused_G_C", "M2_focused_G_C",
}


def _read(path):
    # Python's JSON decoder permits nonstandard constants and overflowing exponents.
    def finite(token):
        value = float(token)
        assert math.isfinite(value), (path, token)
        return value

    return json.loads(path.read_bytes(), parse_constant=finite, parse_float=finite)


def _invoke(folder, stage, index=0):
    subprocess.run(
        [sys.executable, "-B", str(RUNNER), "--smoke", "--use-kf49-fixture",
         "--domains", ",".join(DOMAINS), "--output-dir", str(folder),
         "--num-shards", "2", "--shard-index", str(index), "--stage", stage],
        check=True,
    )


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    folder = tmp_path_factory.mktemp("phase1")
    summary = folder / "phase1_dev_summary.json"
    _invoke(folder, "prepare")
    for domain in DOMAINS:
        prefix = folder / "prepared" / f"{domain}_prepared"
        meta = _read(prefix.with_suffix(".json"))
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as bank:
            k = meta["k_wishart"]
            assert bank["U_m1"].shape[1] == bank["U_m1b"].shape[1] == k
            assert bank["U_m2"].shape[1] <= k
            assert bank["modes_m1"].shape[1] == k
            assert {"M1", "M1b", "M2"} <= set(bank.files)
            z = bank["archive_Z"]
            np.testing.assert_array_equal(z[:, :128], -z[:, 128:])
            for i, truth in enumerate(meta["truths"]["aligned"]):
                losses = bank[f"aligned_{i}_loss"]
                assert len(losses) == 2000
                assert truth["p_true"] == np.mean(losses > 0)
                costs = bank[f"aligned_{i}_policies"]
                assert costs.shape == (2000, 6)
                np.testing.assert_allclose(truth["policy_cvar_true"], np.sort(costs, axis=0)[-20:].mean(0))
    _invoke(folder, "run", 0)
    assert not summary.exists()
    _invoke(folder, "run", 1)
    return folder, _read(summary)


def _check_budget(row, budget):
    assert row["n_calls_used"] == row["n0"] + row["n2"] == budget
    assert row["n0"] >= 0 and row["n2"] > 0


def test_study_matrix_and_budgets(study):
    _, summary = study
    assert summary["config"]["budgets"] == [128, 256]
    assert summary["rho_response_curve"] == {}
    card = summary["scorecard"]
    assert {"G1", "G2", "G3", "G4", "G5"} <= card["v1_original_gates"].keys()
    assert card["v2_scorecard"]["all_domains"]["256"]["n_tasks"] == 6
    for domain in DOMAINS:
        archive = summary["prepared_archives"][domain]
        assert archive["archive_calls"] == 512 and archive["amortization_ratio"] == 2
        assert archive["archive_wall_sec"] >= 0
        for rank in ("k_wishart", "k_mp", "k_wishart_m1b"):
            assert 0 <= archive[rank] <= 8
        truths = archive["truths"]["aligned"]
        assert len(truths) == 2 and all(t["projection"] for t in truths)
        assert all(x["truth_source"] == "oracle_mc" for x in truths)
        controls = archive["truths"]["exact_null"]
        assert [x["p_true"] for x in controls] == [0.005, 0.010, 0.020]
        for x in controls:
            assert x["archive_overlap"] < 1e-12 and x["max_abs_overlap"] < 1e-10
            assert x["truth_source"] == "analytical" and x["p_se"] == x["cvar_99_se"] == 0
        if domain == "ieee118":
            assert [x["cvar_99_true"] for x in controls] == pytest.approx(
                [60, 120, 120 + 20 * np.log(2)])
        assert len(card["v2_scorecard"]["per_task"][domain]["256"]) == 2
        shifted = summary["empirical_shift"][domain]
        assert shifted and all(x["truth_source"] == "oracle_mc" for x in archive["truths"]["shift"])
        for budget, pilot in (("128", 16), ("256", 24)):
            aligned = summary["aligned_results"][domain][budget]
            null = summary["exact_null_safety"][domain][budget]
            extra = {"omc_structural_trigger_defensive"} if domain == "ieee118" else set()
            assert aligned.keys() == ALIGNED_ARMS | extra
            assert null.keys() == NULL_ARMS
            for arms in (aligned, null, shifted.get(budget, {})):
                for row in arms.values():
                    _check_budget(row, int(budget))
                if arms:
                    assert arms["focused_G_C"]["n0"] == pilot
            for row in null.values():
                count = row["n_abstain"]
                cells = row["per_task"].values()
                assert len(cells) == 3 and all(cell["n_total"] == 8 for cell in cells)
                assert sum(cell["n_abstain"] for cell in cells) == count
                assert row["n_total"] == 3 * 8
                assert row["abstention_rate"] == pytest.approx(count / 24)
                lcl = beta.ppf(0.05, count, 25 - count) if count else 0
                assert row["clopper_pearson_lcl"] == pytest.approx(lcl)
                for metric in ("p_raw", "p_cv", "cvar_99"):
                    assert row[metric]["mse_ratio_vs_mc_upper_95"] >= 0
        for regime in ("aligned", "near_tie"):
            arms = summary["rs_results"][domain][regime]
            assert arms.keys() == RS_ARMS
            assert arms["focused_G_C"]["n0"] == 24
            for row in arms.values():
                _check_budget(row, 256)
                assert row["calls_per_policy"] == 256 and row["total_calls"] == 1536
                assert row["allocated_calls_per_policy"] == 256 and row["allocated_total_calls"] == 1536
                assert row["physical_policy_rows_executed"] == 6 * row["n2"]
                assert row["physical_rs_rows_including_shared_pilot"] == row["n0"] + 6 * row["n2"]
                assert row["joint_scalar_and_policy_rows"] == 256 + 6 * row["n2"]
                assert row["rs_wall_sec"] > 0
                assert row["paired_vs_baselines"].keys() == RS_ARMS - {"focused_G_C"}
                assert 0 <= row["pcs_exact"] <= row["pcs_tol"] <= 1
                assert row["mean_cvar_regret"] >= 0
                assert len(row["paired_difference_ci95"]) == 2


def test_shard_partition_and_reduction(study):
    folder, summary = study
    items = []
    for i in range(2):
        shard = _read(folder / "shards" / f"shard_{i:04d}.json")
        items.extend(shard["items"])
    keys = {(t["domain"], t["group"], t["task_idx"]) for t in items}
    assert len(keys) == len(items) == 6 + 9 + 10
    for item in items:
        for budget, arms in item["budgets"].items():
            for row in arms.values():
                _check_budget(row, int(budget))
                assert len(row["p_raw"]) == (8 if item["group"] == "exact_null" else 4)
        for policies in item["rs"].values():
            for name, row in policies.items():
                _check_budget(row, 256)
                assert row["n0"] == item["budgets"]["256"][name]["n0"]
                assert row["total_calls"] == 6 * row["calls_per_policy"] == 1536
                assert len(row["regret"]) == 4

    for domain in DOMAINS:
        tasks = {t["task_id"]: t for t in items if t["domain"] == domain}
        truths = summary["prepared_archives"][domain]["truths"]["aligned"]
        rows = [tasks[t["task_id"]]["budgets"]["256"] for t in truths]
        target = np.array([t["p_true"] for t in truths])[:, None]
        for metric in ("p_raw", "p_cv"):
            values = np.array([row["focused_G_C"][metric] for row in rows])
            baseline = np.array([row["crude_mc"][metric] for row in rows])
            mse = np.mean((values - target) ** 2, axis=1)
            mc = np.mean((baseline - target) ** 2, axis=1)
            result = summary["aligned_results"][domain]["256"]["focused_G_C"][metric]
            assert result["mse"] == pytest.approx(mse.mean())
            if mse.sum() > 0:
                assert result["pooled_vrf_vs_mc"] == pytest.approx(mc.mean() / mse.mean())
            if mse.sum() > 0 and np.all(mc > 0):
                harmonic = 1 / np.mean(mse / mc)
                assert result["equal_task_harmonic_vrf_vs_mc"] == pytest.approx(harmonic)
            variance = values.var(axis=1, ddof=1) / 4 + np.square([t["p_se"] for t in truths])
            assert result["bias_se"] == pytest.approx(np.sqrt(variance.sum()) / len(truths))
        risk = summary["aligned_results"][domain]["256"]["focused_G_C"]["cvar_99"]
        assert risk["bracket_holds"] == (risk["mean"] <= risk["true_mean"] <= risk["cvar_upper_mean"])
        for name, result in summary["aligned_results"][domain]["256"].items():
            risk = result["cvar_99"]
            assert "frac_zero_mean" not in risk
            for field in ("proposal_frac_zero", "target_frac_zero_is"):
                assert risk[field + "_mean"] == pytest.approx(np.mean([r[name][field] for r in rows]))
            assert risk["oracle_frac_zero_mean"] == pytest.approx(np.mean([x["frac_zero"] for x in truths]))
            assert risk["target_frac_zero_is_full_support"] == (name != runner.OMC or domain != "ieee118")


def test_idempotent_replay_and_explicit_reduce(study):
    folder, _ = study
    path = folder / "phase1_dev_summary.json"
    original = path.read_bytes()
    _invoke(folder, "run", 1)
    assert path.read_bytes() == original
    _invoke(folder, "reduce")
    assert path.read_bytes() == original


def test_pairwise_harmonic_vrf_uses_each_comparators_own_task_errors():
    names = [runner.MC, runner.PRIMARY, runner.CE, runner.OMC, runner.AXIS]
    mse = np.array([[1, 1], [1, 1], [1, 9], [0.25, 1], [0, 5]], float)
    stats = list(runner.efficiencies(names, mse))[1]
    prefix = "equal_task_harmonic_vrf_vs_"
    assert stats["pooled_vrf_vs_" + runner.CE] == 5
    assert stats[prefix + runner.CE] == pytest.approx(1.8)
    assert stats[prefix + runner.OMC] == pytest.approx(0.4)
    assert stats["best_harmonic_baseline"] == runner.OMC
    assert stats[prefix + "best_baseline"] == pytest.approx(0.4)
    assert stats[prefix + runner.AXIS] is None
    mse[0, 0] = 0
    stats = list(runner.efficiencies(names, mse))[1]
    assert stats[prefix + "mc"] is None
    assert stats[prefix + runner.CE] == pytest.approx(1.8)


@pytest.mark.parametrize("metric", ["p_raw", "p_cv", "cvar_99"])
def test_strict_safety_uses_every_upper_limit(metric):
    row = {key: dict(mse_ratio_vs_mc=1.2360, mse_ratio_vs_mc_upper_95=1.25)
           for key in runner.METRICS}
    row.update(abstention_rate=199 / 200, clopper_pearson_lcl=beta.ppf(0.05, 199, 2))
    assert runner.passes_safety(row, True)
    for upper in (1.4907, 1.3482, None):
        row[metric]["mse_ratio_vs_mc_upper_95"] = upper
        assert not runner.passes_safety(row, True)
        assert runner.passes_safety(row, False)
    row[metric]["mse_ratio_vs_mc_upper_95"] = 1.25
    row["clopper_pearson_lcl"] = beta.ppf(0.05, 195, 6)
    assert not runner.passes_safety(row, True)


def test_reject_overlapping_exact_null_before_saving():
    task = runner.make_supply80_suite().exact_null_tasks[0]
    invalid = task.omc_halfspaces()[0][0, :, None]
    with pytest.raises(ValueError, match="orthogonal"):
        runner.oracle(task, np.zeros((10, task.d)), {"U_m1": invalid}, "exact_null", None,
                      lambda *_: pytest.fail("Saved an invalid null"))


def test_g4_requires_every_baseline(study):
    _, study_summary = study
    assert set(runner.RS_ARMS) == RS_ARMS
    assert len(runner.RS_ARMS) == len(RS_ARMS) == 15
    winning = {name: dict(mean_cvar_regret=2, pcs_exact=0.5) for name in RS_ARMS}
    winning[runner.PRIMARY] = dict(mean_cvar_regret=1, pcs_exact=0.6)
    results = {domain: {"aligned": winning.copy()} for domain in DOMAINS}
    summary = dict(study_summary, rs_results=results)
    assert runner.original_gates(summary)["G4"]["passed"]
    for name in RS_ARMS:
        results["kf49"]["aligned"] = {k: v for k, v in winning.items() if k != name}
        assert not runner.original_gates(summary)["G4"]["passed"]


def test_regret_and_pcs_intervals_are_paired_by_task_against_each_baseline(study):
    folder, summary = study
    items = [item for path in (folder / "shards").glob("*.json")
             for item in _read(path)["items"] if item["group"] == "aligned"]
    for domain in DOMAINS:
        for regime in ("aligned", "near_tie"):
            rows = [x["rs"][regime] for x in items if x["domain"] == domain and regime in x["rs"]]
            result = summary["rs_results"][domain][regime][runner.PRIMARY]
            assert result["rs_wall_sec"] == pytest.approx(sum(x[runner.PRIMARY]["rs_wall_sec"] for x in rows))
            for ref, stats in result["paired_vs_baselines"].items():
                for metric in ("regret", "pcs_exact", "pcs_tol"):
                    pairs = np.array([np.array(x[runner.PRIMARY][metric], float) - x[ref][metric]
                                      for x in rows])
                    means = pairs.mean(axis=1)
                    radius = t.ppf(0.975, len(rows) - 1) * means.std(ddof=1) / np.sqrt(len(rows))
                    assert stats[metric + "_diff"] == pytest.approx(means.mean())
                    assert stats[metric + "_diff_ci95"] == pytest.approx(
                        [means.mean() - radius, means.mean() + radius])


def test_fixture_banned_outside_smoke(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", [str(RUNNER), "--output-dir", str(tmp_path),
                                     "--use-kf49-fixture", "--stage", "prepare"])
    with pytest.raises(ValueError, match="--smoke"):
        runner.main()
    assert not list(tmp_path.iterdir())


def test_content_fingerprints_and_rejection_of_stale_inputs(study, monkeypatch):
    folder, summary = study
    stamps = summary["provenance"]
    sources = stamps["source_sha256"]
    paths = [RUNNER, *(RUNNER.parents[1] / "src" / "archive_subspace_is").rglob("*.py")]
    assert sources == {str(p.relative_to(RUNNER.parents[1])): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in paths}
    assert stamps["manifest_sha256"] == hashlib.sha256(runner.MANIFEST.read_bytes()).hexdigest()
    for domain in DOMAINS:
        bank = folder / "prepared" / f"{domain}_prepared.npz"
        assert stamps["prepared_npz_sha256"][domain] == hashlib.sha256(bank.read_bytes()).hexdigest()
    for path in (folder / "shards").glob("*.json"):
        shard = _read(path)
        assert shard["provenance"] == stamps and shard["batch"] == summary["batch"]

    # Simulate changed content without modifying the frozen inputs or shared test bank.
    monkeypatch.setattr(sys, "argv", [str(RUNNER), "--output-dir", str(folder), "--stage", "reduce",
                                     "--smoke", "--use-kf49-fixture", "--num-shards", "2"])
    digest = runner.file_sha256
    for changed in (RUNNER, runner.MANIFEST, bank):
        monkeypatch.setattr(runner, "file_sha256", lambda p: "0" * 64 if p == changed else digest(p))
        with pytest.raises(ValueError, match="Incompatible|SHA-256"):
            runner.main()
    monkeypatch.setattr(runner, "file_sha256", digest)
    read = runner.read_json
    for stale in ("shard_0000.json", "phase1_dev_summary.json"):
        def stale_read(path):
            data = read(path)
            if path.name == stale:
                data["provenance"]["manifest_sha256"] = "0" * 64
            return data

        monkeypatch.setattr(runner, "read_json", stale_read)
        with pytest.raises(ValueError, match="Incompatible"):
            runner.main()


def test_full_ieee_work_plan():
    cfg = dict(ieee_replay_block_size=20, budgets=[128, 256, 512], dev_replays=80, null_replays=200)
    groups = {"aligned": 12, "shift": 12, "rho_0.08": 4, "exact_null": 3}
    prepared = {"ieee118": {"truths": {group: range(n) for group, n in groups.items()}}}
    plan = list(runner.work_plan(cfg, prepared))
    for group, n in groups.items():
        expected = [(0, 200)] if group == "exact_null" else [(0, 20), (20, 40), (40, 60), (60, 80)]
        for index in range(n):
            assert [(lo, hi) for _, g, i, lo, hi in plan if g == group and i == index] == expected


def test_ieee_replay_blocks_match_one_shard_bit_for_bit(tmp_path, monkeypatch):
    # Use a deterministic clock so the comparison also checks every timing sum.
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=count().__next__))
    configure = runner.configuration
    monkeypatch.setattr(runner, "configuration", lambda args: dict(
        configure(args), cost_sds=[0.04], dev_replays=3))

    def run(shards, block_size):
        folder = tmp_path / f"workers_{shards}"
        for index in reversed(range(shards)):
            monkeypatch.setattr(sys, "argv", [
                str(RUNNER), "--smoke", "--domains", "ieee118", "--output-dir", str(folder),
                "--num-shards", str(shards), "--shard-index", str(index),
                "--ieee-replay-block-size", str(block_size),
            ])
            runner.main()
        result = _read(folder / "phase1_dev_summary.json")
        blocks = [item for path in (folder / "shards").glob("*.json") for item in _read(path)["items"]]
        if shards > 1:
            for group in ("aligned", "shift", "rho_0.04"):
                assert {(x["replay_start"], x["replay_stop"]) for x in blocks
                        if x["group"] == group} == {(0, 2), (2, 3)}
        replay_data = list(runner.merge_replay_blocks(blocks, result["config"]).values())
        # The partition settings and their identity intentionally differ.
        del result["config"], result["batch"]
        return json.dumps([replay_data, result], sort_keys=True, allow_nan=False)

    assert run(1, 80) == run(2, 2)
