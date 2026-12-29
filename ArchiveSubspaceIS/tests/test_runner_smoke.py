"""Exercise the Phase 1 CLI with separate preparation, worker and reducer processes."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import beta


RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "run_phase1_dev_study.py"
DOMAINS = ("ieee118", "kf49", "supply80")
RS_ARMS = {
    "crude_mc", "omc_structural_trigger_is", "cold_full_ce_is", "deo_murthy_ssis",
    "archive_projected_ce_is", "axis_aligned_matched_rank", "rot_static_dis_nopilot",
    "focused_G_C",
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
        assert len(card["v2_scorecard"]["per_task"][domain]["256"]) == 2
        shifted = summary["empirical_shift"][domain]
        assert bool(shifted) == (domain != "kf49")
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
                for metric in ("p_raw", "p_cv"):
                    assert row[metric]["mse_ratio_vs_mc_upper_95"] >= 0
        for regime in ("aligned", "near_tie"):
            arms = summary["rs_results"][domain][regime]
            assert arms.keys() == RS_ARMS
            assert arms["focused_G_C"]["n0"] == 24
            for row in arms.values():
                _check_budget(row, 256)
                assert row["calls_per_policy"] == 256 and row["total_calls"] == 1536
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
    assert len(keys) == len(items) == 6 + 9 + 4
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


def test_idempotent_replay_and_explicit_reduce(study):
    folder, _ = study
    path = folder / "phase1_dev_summary.json"
    original = path.read_bytes()
    _invoke(folder, "run", 1)
    assert path.read_bytes() == original
    _invoke(folder, "reduce")
    assert path.read_bytes() == original
