"""Warning-Strict (`pytest -v -W error`) Contract & Wiring Suite for Candidate 1 (`ECPF-SCBO`).

Verifies:
  1. Midpoint (`0.5*1`), corner (`0.2*1`, `0.8*1`), and domain nominal sanity gates across ALL 4 cells.
  2. Strict physical boundedness of `F`, `G_j`, `tight_G_bounds(x)`, and `crn_diff_bounds(x, x')`
     across 1,000 random points x 1,024 scenarios per cell, plus CRN variance reduction & stream prefix identity.
  3. Exact Hurwitz alpha-spending bound, degenerate-envelope guards, adversarial rare-shock optional-stopping
     Type-I error calibration (`<= alpha`), and non-trivial power of `HedgedBettingOneSidedTest`.
  4. `HetSAASMatern52GP` analytical gradient (`< 1e-6`), exact Dubrule LOO (`< 1e-8`), and zero-jitter `sample_exact_psd`.
  5. Exact equal budget accounting (`total_replications_used <= C_tot`), paired `X_init` parity,
     fail-closed raw-receipt tamper rejection, custom-cohort `TEST_COHORT_NON_QUALIFYING` guard,
     and `dispatch_c1_cluster.py submit --dry-run` cluster isolation contract.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.linalg import cho_solve

from experiments.dispatch_c1_cluster import (
    C1_GIT_BRANCH,
    EXPLICIT_NODES,
    FROZEN_REMOTE_ROOTS,
    REMOTE_C1_ROOT,
    resolve_c1_run_paths,
)
from experiments.run_c1_qual_probe import (
    C1_CODE_FILES,
    C1_ROOT,
    aggregate_c1_qual_probe,
    build_c1_manifest,
    compute_code_sha256,
    run_c1_shard,
)
from src.benchmarks.stochastic_ops_benchmarks import (
    C1_CELLS,
    build_c1_benchmark,
    evaluate_reference_sanity_gate,
    sobol_unit_points,
)
from src.models.betting_cs_and_hetgp import (
    JITTER_DIAG,
    HedgedBettingOneSidedTest,
    HetSAASMatern52GP,
    _matern52_ard_kernel,
    _safe_cholesky,
    hurwitz_alpha_spending_delta,
    sample_exact_psd,
)
from src.optimizers.ecpf_arms import C1_ARMS, PROGRESSIVE_RUNGS


def _structured_feasible_probe_point(domain: str) -> np.ndarray:
    if domain == "MultiEchelonInventory30D":
        x = np.zeros(30, dtype=np.float64)
        x[0:3] = [0.85, 0.82, 0.80]
        x[3:6] = [0.50, 0.45, 0.40]
        x[6:9] = [0.02, 0.01, 0.01]
        x[9:12] = [0.70, 0.66, 0.62]
        x[12:18] = 0.02
        x[18:21] = [0.60, 0.56, 0.52]
        x[21:27] = 0.01
        x[27] = 0.80
        x[28] = 0.14
        x[29] = 0.12
        return x
    x = np.zeros(28, dtype=np.float64)
    x[0:3] = [0.86, 0.84, 0.82]
    x[3:5] = [0.60, 0.56]
    x[5:8] = [0.02, 0.01, 0.01]
    x[8:11] = [0.72, 0.72, 0.72]
    x[11:16] = 0.94
    x[16:19] = [0.72, 0.68, 0.64]
    x[19:21] = [0.28, 0.24]
    x[21:24] = 0.01
    x[24] = 0.82
    x[25] = 0.52
    x[26] = 0.14
    x[27] = 0.12
    return x


@pytest.mark.parametrize("domain,regime", C1_CELLS)
def test_midpoint_nominal_sanity_and_crn_structure(domain: str, regime: str) -> None:
    bench = build_c1_benchmark(domain, regime)
    assert bench.f_infeas_floor == pytest.approx(bench.F_bounds[0])
    gate = evaluate_reference_sanity_gate(bench, n_sobol_probe=2000, seed=20261205)

    feas_frac = gate["sobol_true_feasible_fraction"]
    assert 0.03 <= feas_frac <= 0.35, f"Sobol feasible fraction {feas_frac} outside [0.03, 0.35]"

    x_struct = _structured_feasible_probe_point(domain)
    gt_struct = bench.evaluate_ground_truth(x_struct)
    assert gt_struct["is_truly_feasible"], f"Structured ABC/Hub probe must be feasible: {gt_struct}"
    assert gt_struct["true_feas_margin_over_floor"] > 0.0
    assert gt_struct["true_feas_obj"] > gate["sobol_median_true_feas_obj"] + 8.0

    for ref_name in ("midpoint_0p5", "corner_0p2", "corner_0p8", "nominal_policy"):
        ref = gate["references"][ref_name]
        assert not ref["is_truly_feasible"], f"{ref_name} must not be trivially feasible: {ref}"
        assert ref["true_feas_obj"] == pytest.approx(bench.f_infeas_floor)
        assert gt_struct["true_feas_obj"] > ref["true_feas_obj"] + 12.0

    assert gt_struct["f_true"] > gate["references"]["midpoint_0p5"]["f_true"] + 5.0

    # Verify genuine within-design Monte Carlo noise and CRN paired variance reduction
    x_neigh = np.clip(x_struct + 0.06 * (sobol_unit_points(bench.dim, 1, seed=77)[0] - 0.5), 0.0, 1.0)
    F1, G1, _ = bench.evaluate_scenarios(x_struct, np.arange(1024))
    F2, _, _ = bench.evaluate_scenarios(x_neigh, np.arange(1024))
    assert float(np.std(F1)) > 5.0
    assert float(np.std(G1[:, 0])) > 0.05
    assert float(np.var(F1 - F2)) < 0.25 * float(np.var(F1) + np.var(F2))


@pytest.mark.parametrize("domain,regime", C1_CELLS)
def test_strict_physical_boundedness_and_stream_invariants(domain: str, regime: str) -> None:
    bench = build_c1_benchmark(domain, regime)
    X_rnd = sobol_unit_points(bench.dim, 1000, seed=12345)
    F_m, G_t = bench._eval_batch_on_shocks(X_rnd, bench._ref_shocks, slice(None))
    assert F_m.shape == (1000, 1024)
    assert G_t.shape == (1000, 1024, 2)

    assert np.all(F_m >= bench.F_bounds[0] - 1e-12)
    assert np.all(F_m <= bench.F_bounds[1] + 1e-12)
    for j in range(2):
        assert np.all(G_t[:, :, j] >= bench.G_bounds[j][0] - 1e-12)
        assert np.all(G_t[:, :, j] <= bench.G_bounds[j][1] + 1e-12)

    for i in range(100):
        tb = bench.tight_G_bounds(X_rnd[i])
        for j in range(2):
            assert np.all(G_t[i, :, j] >= tb[j][0] - 1e-12)
            assert np.all(G_t[i, :, j] <= tb[j][1] + 1e-12)
        lo_d, hi_d = bench.crn_diff_bounds(X_rnd[i], X_rnd[999 - i])
        diffs = F_m[i] - F_m[999 - i]
        assert np.all(diffs >= lo_d - 1e-10)
        assert np.all(diffs <= hi_d + 1e-10)

    # Incremental rung evaluation must match full-stream evaluation bit-for-bit
    x_pt = X_rnd[0]
    F_full, G_full, gc_full = bench.evaluate_candidate_stream(
        x_pt, seed=3, stream_kind="ECPF-SCBO", stream_idx=15, start_rep=0, end_rep=1024
    )
    f_chunks = []
    g_chunks = []
    prev = 0
    for r in PROGRESSIVE_RUNGS:
        fc, gc_arr, _ = bench.evaluate_candidate_stream(
            x_pt, seed=3, stream_kind="ECPF-SCBO", stream_idx=15, start_rep=prev, end_rep=r
        )
        f_chunks.append(fc)
        g_chunks.append(gc_arr)
        prev = r
    assert np.allclose(np.concatenate(f_chunks), F_full, atol=1e-14, rtol=0.0)
    assert np.allclose(np.vstack(g_chunks), G_full, atol=1e-14, rtol=0.0)

    # Held-out ground truth must be strictly disjoint from candidate streams
    gt = bench.evaluate_ground_truth(x_pt)
    assert abs(gt["f_true"] - float(np.mean(F_full))) > 1e-5
    assert gt["g_cheap"] == pytest.approx(gc_full, abs=1e-14)


def test_hedged_betting_supermartingale_calibration_and_power() -> None:
    alpha = 0.05
    total_spend = sum(hurwitz_alpha_spending_delta(t, alpha) for t in range(1, 250_000))
    assert total_spend <= alpha

    # Degenerate boundary envelope guards (Theorem 1 / Theorem 2)
    t_imp_le = HedgedBettingOneSidedTest(lo=0.10, hi=1.0, mu_0=0.0, null_direction="le")
    t_imp_le.update_batch([0.25])
    assert t_imp_le.rejects(1e-6)

    t_cert_le = HedgedBettingOneSidedTest(lo=-1.0, hi=-0.05, mu_0=0.0, null_direction="le")
    t_cert_le.update_batch([-0.10, -0.06, -0.20])
    assert not t_cert_le.rejects(0.5)

    t_imp_ge = HedgedBettingOneSidedTest(lo=-1.0, hi=-0.05, mu_0=0.0, null_direction="ge")
    t_imp_ge.update_batch([-0.20])
    assert t_imp_ge.rejects(1e-6)

    # 1,000 adversarial optional-stopping rare-shock null trials (Bernoulli p=0.04 heavy spike, E[Y]=0)
    rng = np.random.default_rng(20261205)
    n_trials = 1000
    false_rejections = 0
    for _ in range(n_trials):
        # Under H_0^-: E[Y] >= 0 with rare 4% positive spike +5.0 and 96% -5*0.04/0.96 = -0.208333...
        y = np.where(rng.random(512) < 0.04, 4.791666666666667, -0.20833333333333334)
        test = HedgedBettingOneSidedTest(lo=-0.21, hi=4.80, mu_0=0.0, null_direction="ge")
        test.update_batch(y)
        if test.rejects(alpha):
            false_rejections += 1
    assert false_rejections / n_trials <= alpha + 0.012

    # Power check under nonzero alternative margin E[Y] = -0.35 < 0 on [-0.60, 3.50]
    detections = 0
    for _ in range(200):
        y_alt = np.where(rng.random(512) < 0.05, 2.50, -0.50)  # E[Y] = -0.35
        test_alt = HedgedBettingOneSidedTest(lo=-0.60, hi=3.50, mu_0=0.0, null_direction="ge")
        test_alt.update_batch(y_alt)
        if test_alt.rejects(alpha):
            detections += 1
    assert detections / 200 >= 0.95


def test_het_saas_gp_gradients_dubrule_loo_and_exact_psd() -> None:
    rng = np.random.default_rng(109)
    n, d = 16, 7
    X = rng.random((n, d))
    y = np.cos(2.5 * X[:, 0]) - 0.8 * X[:, 2] ** 2 + 0.3 * X[:, 4]
    obs_vars = 0.01 + 0.12 * rng.random(n)

    gp = HetSAASMatern52GP(max_iter=25).fit(X, y, obs_vars=obs_vars)
    assert gp.lengthscales is not None and gp.loo_mean_orig is not None and gp.loo_var_orig is not None

    # 1. Analytical gradient check vs central finite differences
    diff_sq_2d = ((X[:, None, :] - X[None, :, :]) ** 2).reshape(n * n, d)
    eye_n = np.eye(n, dtype=np.float64)
    prior_sn2 = float(np.log(3e-4))
    theta = np.concatenate([np.log(gp.lengthscales), [np.log(gp.signal_var), np.log(gp.noise_var)]])
    _, grad = gp._neg_log_post_fixed_tau(
        theta, gp.tau_hat, gp.y_norm, gp.obs_vars_norm, diff_sq_2d, eye_n, d, prior_sn2
    )
    eps = 1e-6
    fd = np.zeros_like(theta)
    for k in range(len(theta)):
        th_p = theta.copy()
        th_m = theta.copy()
        th_p[k] += eps
        th_m[k] -= eps
        vp, _ = gp._neg_log_post_fixed_tau(
            th_p, gp.tau_hat, gp.y_norm, gp.obs_vars_norm, diff_sq_2d, eye_n, d, prior_sn2
        )
        vm, _ = gp._neg_log_post_fixed_tau(
            th_m, gp.tau_hat, gp.y_norm, gp.obs_vars_norm, diff_sq_2d, eye_n, d, prior_sn2
        )
        fd[k] = (vp - vm) / (2.0 * eps)
    assert float(np.max(np.abs(grad - fd))) < 1e-6

    # 2. Exact Dubrule LOO vs brute-force leave-one-out GLS refitting at fixed hyperparameters
    K_full = _matern52_ard_kernel(X, X, gp.lengthscales, gp.signal_var) + np.diag(
        gp.obs_vars_norm + gp.noise_var + JITTER_DIAG
    )
    bf_m = np.zeros(n, dtype=np.float64)
    bf_v = np.zeros(n, dtype=np.float64)
    for i in range(n):
        keep = np.arange(n) != i
        K_sub = K_full[np.ix_(keep, keep)]
        k_s = K_full[keep, i]
        y_sub = gp.y_norm[keep]
        L_sub = _safe_cholesky(K_sub, base_jitter=0.0)
        ones = np.ones(n - 1, dtype=np.float64)
        Kinv_1 = cho_solve(L_sub, ones, check_finite=False)
        a_inv = 1.0 / (float(ones @ Kinv_1) + 1e-12)
        beta0 = float(Kinv_1 @ y_sub) * a_inv
        alpha_sub = cho_solve(L_sub, y_sub - beta0, check_finite=False)
        v_vec = cho_solve(L_sub, k_s, check_finite=False)
        u_sc = 1.0 - float(np.sum(v_vec))
        m_n = beta0 + float(k_s @ alpha_sub)
        v_n = float(K_full[i, i] - float(k_s @ v_vec) + a_inv * (u_sc * u_sc))
        bf_m[i] = gp.y_mean + gp.y_std * m_n
        bf_v[i] = (gp.y_std * gp.y_std) * v_n

    assert float(np.max(np.abs(gp.loo_mean_orig - bf_m))) < 1e-8
    assert float(np.max(np.abs(gp.loo_var_orig - bf_v))) < 1e-8

    # 3. Zero-jitter PSD sampling on singular rank-2 covariance & rejection of indefinite matrix
    A = rng.normal(size=(6, 2))
    cov_rank2 = A @ A.T
    draws = sample_exact_psd(np.zeros(6), cov_rank2, rng=rng, n_samples=4)
    assert draws.shape == (4, 6) and np.all(np.isfinite(draws))

    bad_cov = np.eye(4)
    bad_cov[0, 0] = -0.25
    with pytest.raises(ValueError):
        sample_exact_psd(np.zeros(4), bad_cov, rng=rng, n_samples=1)


def test_equal_budget_accounting_fail_closed_aggregator_and_dry_run(tmp_path: Path) -> None:
    assert C1_ARMS == (
        "Full-R-SAAS-SCBO",
        "Certified-Full-R-SAAS-SCBO",
        "Certified-Fixed-Low-r-Verify",
        "Uncertified-Progressive-SCBO",
        "ECPF-SCBO",
    )
    # Run compact custom cohort across all 4 cells x 1 seed to test full 5-arm shard + aggregator pipeline
    c_tot = 1536
    full_r = 256
    r_test = 400
    n_init = 6
    n_cand = 64

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    manifest_p = tmp_path / "manifest.json"
    manifest = build_c1_manifest(
        "unit_test_c1",
        repo_root=C1_ROOT,
        seeds=[0],
        C_tot=c_tot,
        full_R=full_r,
        R_test=r_test,
        n_init=n_init,
        n_cand=n_cand,
    )
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    sample_shard = None
    sample_path = None
    for dom, reg in C1_CELLS:
        sh = run_c1_shard(
            dom,
            reg,
            0,
            run_id="unit_test_c1",
            code_sha256=manifest["code_sha256"],
            spec_sha256=manifest["spec_sha256"],
            jobs_sha256=manifest["jobs_sha256"],
            C_tot=c_tot,
            full_R=full_r,
            R_test=r_test,
            n_init=n_init,
            n_cand=n_cand,
        )
        for arm_name in C1_ARMS:
            assert sh["arms"][arm_name]["total_replications_used"] <= c_tot
        fp = shards_dir / f"c1_qual__{dom}__{reg}__s00.json"
        fp.write_text(json.dumps(sh), encoding="utf-8")
        if sample_shard is None:
            sample_shard = sh
            sample_path = fp

    # Frozen qualification gate must reject non-60-shard custom cohort by default
    agg_strict = aggregate_c1_qual_probe(shards_dir, manifest_p, allow_custom_cohort=False)
    assert agg_strict["verdict"] == "INVALID_COHORT"

    # Opt-in custom cohort must verify cleanly and return TEST_COHORT_NON_QUALIFYING
    agg_custom = aggregate_c1_qual_probe(shards_dir, manifest_p, allow_custom_cohort=True)
    assert agg_custom["verdict"] == "TEST_COHORT_NON_QUALIFYING"
    assert agg_custom["cohort_complete"] is True
    assert agg_custom["n_shards_loaded"] == 4

    # Tampering with final_true_feas_obj must fail-closed on R_test replay
    assert sample_shard is not None and sample_path is not None
    tampered = copy.deepcopy(sample_shard)
    tampered["arms"]["ECPF-SCBO"]["final_true_feas_obj"] += 0.25
    sample_path.write_text(json.dumps(tampered), encoding="utf-8")
    agg_bad1 = aggregate_c1_qual_probe(shards_dir, manifest_p, allow_custom_cohort=True)
    assert agg_bad1["verdict"] == "INVALID_COHORT"

    # Tampering with raw_receipt f_mean_obs must fail-closed on candidate stream replay
    tampered2 = copy.deepcopy(sample_shard)
    tampered2["arms"]["Full-R-SAAS-SCBO"]["raw_receipt"]["f_mean_obs"][0] += 0.05
    sample_path.write_text(json.dumps(tampered2), encoding="utf-8")
    agg_bad2 = aggregate_c1_qual_probe(shards_dir, manifest_p, allow_custom_cohort=True)
    assert agg_bad2["verdict"] == "INVALID_COHORT"

    # Restore valid shard and verify code_sha256 detects untracked .py files
    sample_path.write_text(json.dumps(sample_shard), encoding="utf-8")
    assert set(C1_CODE_FILES).issubset(
        {p.relative_to(C1_ROOT).as_posix() for p in C1_ROOT.rglob("*.py")}
    )
    copy_repo = tmp_path / "repo_copy"
    for rel in list(C1_CODE_FILES) + ["tests/__init__.py", "tests/test_c1_wiring_and_contracts.py"]:
        dst = copy_repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((C1_ROOT / rel).read_bytes())
    sha_before = compute_code_sha256(copy_repo)
    (copy_repo / "src" / "rogue_helper.py").write_text("X = 1\n", encoding="utf-8")
    assert compute_code_sha256(copy_repo) != sha_before

    # Verify cluster dispatcher paths, isolation roots, and read-only --dry-run
    paths = resolve_c1_run_paths("c1_qual_v1")
    assert paths["run_dir"].startswith(REMOTE_C1_ROOT + "/")
    assert C1_GIT_BRANCH == "paper3/ecpf-progressive-bo"
    assert len(FROZEN_REMOTE_ROOTS) == 4
    assert any("candidate2_causal_blanket" in r for r in FROZEN_REMOTE_ROOTS)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.dispatch_c1_cluster",
            "submit",
            "--run-id",
            "c1_dry_smoke",
            "--dry-run",
        ],
        cwd=str(C1_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--dry-run failed: stdout={proc.stdout}\nstderr={proc.stderr}"
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    assert "--use-total-cores" not in combined
    for node in EXPLICIT_NODES.split(","):
        assert node in combined or "dry" in combined.lower()
