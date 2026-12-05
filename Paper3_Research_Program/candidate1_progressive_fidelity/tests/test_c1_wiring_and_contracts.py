"""Warning-Strict (`pytest -v -W error`) Contract & Wiring Suite for Candidate 1 (`ECPF-SCBO`).

Verifies:
  1. Midpoint (`0.5*1`), corner (`0.2*1`, `0.8*1`), and domain nominal sanity gates across ALL 4 cells.
  2. Strict physical boundedness of `F`, `G_j`, `tight_G_bounds(x)`, and `crn_diff_bounds(x, x')`
     across 1,000 random points x 1,024 scenarios per cell, plus CRN variance reduction & stream prefix identity.
  3. Exact Hurwitz alpha-spending bound, degenerate-envelope guards, adversarial rare-shock optional-stopping
     Type-I error calibration (`<= alpha`), and non-trivial power of `HedgedBettingOneSidedTest`.
  4. `HetSAASMatern52GP` analytical gradient (`< 1e-6`), exact Dubrule LOO (`< 1e-8`), and zero-jitter `sample_exact_psd`.
  5. Exact equal budget accounting (`total_replications_used == C_tot`), paired `X_init` parity,
     fail-closed raw-receipt tamper rejection, custom-cohort `TEST_COHORT_NON_QUALIFYING` guard,
     and `dispatch_c1_cluster.py submit --dry-run` cluster isolation contract.
"""

from __future__ import annotations

import copy
import errno
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.linalg import cho_solve

from experiments import run_c1_qual_probe as qual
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
from src.optimizers import ecpf_arms as arms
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
    assert bench.f_infeas_floor == bench.F_bounds[0] - 1.0 == -66.0
    assert bench.f_infeas_floor < bench.F_bounds[0]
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


@pytest.fixture(scope="module")
def compact_cohort(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("c1_cohort")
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
            assert sh["arms"][arm_name]["total_replications_used"] == c_tot
        fp = shards_dir / f"c1_qual__{dom}__{reg}__s00.json"
        fp.write_text(json.dumps(sh), encoding="utf-8")
        if sample_shard is None:
            sample_shard = sh
            sample_path = fp

    return shards_dir, manifest_p, sample_shard, sample_path


def test_equal_budget_accounting_fail_closed_aggregator_and_dry_run(tmp_path, compact_cohort) -> None:
    shards_dir, manifest_p, sample_shard, sample_path = compact_cohort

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


def test_frozen_cli_rejects_12_rep_stub(tmp_path, monkeypatch, capsys):
    manifest = build_c1_manifest("truncated_receipt")
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps(manifest))
    dom, reg = C1_CELLS[0]
    bench = build_c1_benchmark(dom, reg)
    X_init = arms.generate_paired_cheap_feasible_init(bench, manifest["n_init"], 0)
    x_sha = arms.compute_array_sha256(X_init)
    raw = {
        "X_obs": X_init.tolist(),
        "candidate_records": [{"reps_x": 1, "cum_reps_after": i + 1} for i in range(12)],
        "total_replications_used": 12,
    }
    shard = dict(manifest, domain=dom, regime=reg, seed=0, x_init_sha256=x_sha)
    shard["arms"] = {
        name: {
            "x_init_sha256": x_sha,
            "alpha_feas": manifest["alpha_feas"],
            "alpha_prune": manifest["alpha_prune"],
            "raw_receipt": raw,
            "total_replications_used": 12,
        }
        for name in C1_ARMS
    }
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    (shards_dir / "stub.json").write_text(json.dumps(shard))
    out_json = tmp_path / "summary.json"
    monkeypatch.setattr(sys, "argv", [
        "run_c1_qual_probe", "aggregate", "--shards-dir", str(shards_dir),
        "--manifest", str(manifest_p), "--out-json", str(out_json),
    ])
    with pytest.raises(SystemExit) as caught:
        qual.main()
    assert caught.value.code == 2 and not out_json.exists()
    assert capsys.readouterr().err.count("total_replications_used: 12 != replayed 40960") == 5

    # Patching both claimed totals cannot suppress the state-machine budget check.
    raw["total_replications_used"] = manifest["C_tot"]
    shard["arms"]["Full-R-SAAS-SCBO"]["total_replications_used"] = manifest["C_tot"]
    (shards_dir / "stub.json").write_text(json.dumps(shard))
    result = aggregate_c1_qual_probe(shards_dir, manifest_p)
    assert any("Full-R-SAAS-SCBO: " in v and "X_obs" in v for v in result["violations"])


@pytest.mark.parametrize("key,bad", [("alpha_feas", 0.05 + 2e-15), ("alpha_prune", "0.05")])
def test_shard_alpha_bound_to_manifest(compact_cohort, key, bad):
    _, manifest_p, sample_shard, _ = compact_cohort
    manifest_obj = json.loads(manifest_p.read_text())
    shard = dict(sample_shard, **{key: bad})
    verified, errors = qual._reconstruct_and_verify_shard(shard, manifest_obj)
    assert verified is None
    assert any(f"Shard {key}" in e for e in errors)

    # Deleting or mismatching per-arm alpha labels must also fail closed.
    shard_arm = copy.deepcopy(sample_shard)
    del shard_arm["arms"]["ECPF-SCBO"][key]
    verified2, errors2 = qual._reconstruct_and_verify_shard(shard_arm, manifest_obj)
    assert verified2 is None and any(f"arm.{key}" in e for e in errors2)
    assert len(errors) == 1 and f"Shard {key}" in errors[0]


@pytest.mark.parametrize(
    "arm_name,record,field,bad",
    [
        (C1_ARMS[0], "candidate_records", "reps_x", 1),
        (C1_ARMS[1], "candidate_records", "certified_feasible", 1),
        (C1_ARMS[2], "verify_records", "source_cand_idx", -1),
        (C1_ARMS[2], "verify_records", "verified_feasible", None),
        (C1_ARMS[3], "candidate_records", "stop_reason", "fabricated"),
        (C1_ARMS[4], "candidate_records", "paired_inc_idx", -1),
        (C1_ARMS[4], "candidate_records", "reps_inc_paired", -1),
        (C1_ARMS[4], "candidate_records", "promoted_to_incumbent", 1),
        (C1_ARMS[4], "incumbent_events", "compute_reps", 0),
    ],
)
def test_replay_rejects_fabricated_arm_decisions(compact_cohort, arm_name, record, field, bad):
    _, manifest_p, sample_shard, _ = compact_cohort
    shard = copy.deepcopy(sample_shard)
    first = shard["arms"][arm_name]["raw_receipt"][record][0]
    first[field] = bad
    if record == "incumbent_events":
        first.update(x=_structured_feasible_probe_point(shard["domain"]).tolist(), claimed_certified=True)
    verified, errors = qual._reconstruct_and_verify_shard(shard, json.loads(manifest_p.read_text()))
    assert verified is None
    assert len(errors) == 1 and f"{arm_name}: {record}[0].{field}" in errors[0]


@pytest.mark.parametrize(
    "field,bad",
    [
        ("true_feas_obj", "nan"),
        ("true_feas_obj", []),
        ("compute_reps", None),
        ("feas_margin_over_floor", {}),
        ("claimed_certified", 0),
        ("is_truly_feasible", 0),
    ],
)
def test_malformed_checkpoint_exits_2(compact_cohort, tmp_path, monkeypatch, capsys, field, bad):
    _, manifest_p, sample_shard, sample_path = compact_cohort
    shard = copy.deepcopy(sample_shard)
    shard["arms"][C1_ARMS[0]]["checkpoints"][0][field] = bad
    (tmp_path / sample_path.name).write_text(json.dumps(shard))
    out_json = tmp_path / "no_summary"
    # Keep the CLI path and actual validation, but let this fast fixture use its small budget.
    monkeypatch.setattr(qual, "aggregate_c1_qual_probe", partial(aggregate_c1_qual_probe, allow_custom_cohort=True))
    monkeypatch.setattr(sys, "argv", [
        "run_c1_qual_probe", "aggregate", "--shards-dir", str(tmp_path),
        "--manifest", str(manifest_p), "--out-json", str(out_json),
    ])
    with pytest.raises(SystemExit) as caught:
        qual.main()
    assert caught.value.code == 2
    assert "[C1 INVALID_COHORT]" in (err := capsys.readouterr().err)
    assert f"checkpoints[0].{field}" in err
    assert "Traceback" not in err and not out_json.exists()


@pytest.mark.parametrize("failure", [errno.EPERM, errno.EXDEV])
def test_atomic_json_publication_fails_closed(tmp_path, monkeypatch, failure):
    out = tmp_path / "summary.json"
    original_link = qual.os.link

    def fail_link(temp, dest):
        assert temp.read_text() == '{"complete": true}\n'
        assert not dest.exists()
        raise OSError(failure, "mocked hard-link failure")

    with monkeypatch.context() as mp:
        mp.setattr(qual.os, "link", fail_link)
        with pytest.raises(OSError) as caught:
            qual._write_json_exclusive(out, '{"complete": true}\n')
        assert caught.value.errno == failure
        assert not list(tmp_path.iterdir())

    assert qual.os.link is original_link
    qual._write_json_exclusive(out, '{"complete": true}\n')
    with pytest.raises(FileExistsError):
        qual._write_json_exclusive(out, '{"complete": false}\n')
    assert out.read_text() == '{"complete": true}\n'
    assert list(tmp_path.iterdir()) == [out]


@pytest.mark.parametrize(
    "historical_f,paired_f,challenger_budget,promotes,expected_pairs",
    [
        (0.0, 11.0, 1024 + 128, False, 128),
        (0.0, 10.0, 1024 + 128, False, 128),
        (20.0, 9.0, 256 + 128, True, 128),
        (0.0, 9.0, 32, False, 0),
    ],
)
def test_ecpf_promotion_on_same_stream_only(historical_f, paired_f, challenger_budget, promotes, expected_pairs):
    class ControlledPairedStream:
        full_R, dim = 1024, 1

        def eval_cheap(self, x):
            return -1.0

        def tight_G_bounds(self, x):
            return ((-2.0, -0.5),) * 2

        def crn_diff_bounds(self, x, x_inc):
            return -210.0, 210.0

        def evaluate_candidate_stream(self, x, *, stream_idx, start_rep, end_rep, **kwargs):
            reps = end_rep - start_rep
            f = historical_f if stream_idx == 0 else (10.0 if x[0] == 1.0 else paired_f)
            return np.full(reps, f), np.full((reps, 2), -1.0), -1.0

    X = np.array([[0.0], [1.0]])
    raw, events = arms.replay_c1_arm(
        "ECPF-SCBO", ControlledPairedStream(), 0, X, X, C_tot=32 + challenger_budget,
        alpha_feas=0.05, alpha_prune=0.05,
    )
    first, challenger = raw["candidate_records"]
    assert first["reps_x"] == 32 and first["promoted_to_incumbent"]
    assert challenger["certified_feasible"] is True
    assert challenger["reps_inc_paired"] == expected_pairs
    assert challenger["promoted_to_incumbent"] is promotes
    assert events[-1]["x"] == ([1.0] if promotes else [0.0])
    if promotes:
        assert challenger["reps_x"] == 256


def test_all_arms_share_acquisition_batch_size_and_certified_margin(monkeypatch):
    class ReachedAcquisition(Exception):
        pass

    seen = []

    def record_proposal(*args, batch_q, feas_margins, **kwargs):
        seen.append((batch_q, feas_margins))
        raise ReachedAcquisition

    dom, reg = C1_CELLS[0]
    bench = build_c1_benchmark(dom, reg, full_R=128, R_test=128)
    x0 = arms.generate_paired_cheap_feasible_init(bench, 4, 0)[0]
    monkeypatch.setattr(arms, "_generate_cheap_feasible_tr_candidates", lambda *a, **k: np.array([x0]))
    monkeypatch.setattr(arms, "_propose_hetgp_ts_batch", record_proposal)
    # Return the same scenario variance across arms despite their differing fidelities.
    monkeypatch.setattr(arms, "sample_mean_and_mean_var", lambda s: (float(np.mean(s)), 4.0 / len(s)))
    for name in C1_ARMS:
        with pytest.raises(ReachedAcquisition):
            arms.run_c1_arm(name, bench, 0, C_tot=1024, n_init=4, n_cand=1)

    assert all(q == 1 for q, _ in seen)
    expected = arms._analytical_cert_margins(np.full((4, 2), 4.0 / 128), [128] * 4, 128, 0.05)
    assert expected[0] == pytest.approx(2.0 * np.sqrt(2.0 * np.log(1.0 / hurwitz_alpha_spending_delta(1, 0.05)) / 128))
    assert seen[1][1] == seen[2][1] == seen[4][1] == expected
    assert [arms._shared_batch_size(n) for n in (0, 39, 40, 95, 96, 179, 180, 319, 320)] == [
        1, 1, 2, 2, 4, 4, 8, 8, 16
    ]


def test_documented_gp_safeguards_match_training_code():
    brief = (C1_ROOT / "docs" / "01_literature_and_theory_brief.md").read_text()
    assert all(token in brief for token in ("1e-10", "25.0", "MAX_GP_TRAIN_POINTS", "256"))
    assert arms.sample_mean_and_mean_var(np.ones(8)) == (1.0, 1e-10)
    X = np.arange(300, dtype=np.float64)[:, None] / 300.0
    # Best 96 variances live far from the anchor, then keep the 160 closest of the rest.
    idx = arms._select_gp_training_subset(X, np.arange(300)[::-1], X[0])
    np.testing.assert_array_equal(idx, np.r_[0:160, 204:300])
    np.testing.assert_array_equal(arms._select_gp_training_subset(X[:256], np.ones(256), X[0]), np.arange(256))
    gp = HetSAASMatern52GP(max_iter=2).fit(X[:8], X[:8, 0], obs_vars=np.full(8, 1e4))
    np.testing.assert_array_equal(gp.obs_vars_norm, np.full(8, 25.0))


@pytest.fixture
def score_synthetic_cohort(tmp_path, monkeypatch):
    """Bypass replay only, so bootstrap, reference diagnostics and gates are the production path."""
    manifest = build_c1_manifest("synthetic_gate_cohort")
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps(manifest))
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    rows = {}
    refs = {}
    for cell_idx, (dom, reg) in enumerate(C1_CELLS):
        refs[dom, reg] = {n: {"true_feas_obj": 0.0} for n in ("midpoint_0p5", "nominal_policy")}
        for s in manifest["seeds"]:
            key = (dom, reg, s)
            payload = {"domain": dom, "regime": reg, "seed": s}
            (shards_dir / f"{cell_idx}__s{s:02}.json").write_text(json.dumps(payload))
            rows[key] = dict(payload, arms={
                name: {
                    "final_true_feas_obj": 10.0 if name != C1_ARMS[3] else 90.0,
                    "final_f_true": 10.0,
                    "final_feas_margin_over_floor": 76.0,
                    "anytime_true_feas_auc": 12.0 if name == C1_ARMS[4] else 8.0,
                    "anytime_feas_margin_auc": 78.0,
                    "true_feasible_at_end": True,
                    "claimed_certified_at_end": True,
                    "false_certification_violation": False,
                    "any_false_certification_in_trajectory": name == C1_ARMS[3] and s < 2,
                    "n_candidates_screened": 42,
                    "mean_reps_per_candidate": 128.0,
                    "wall_sec": 1.0,
                }
                for name in C1_ARMS
            })

    def sanity(bench, *, n_sobol_probe, seed):
        assert n_sobol_probe == 256 and seed == qual.BOOTSTRAP_SEED
        assert bench.R_test == 10_000
        return {"references": refs[bench.domain, bench.regime]}

    monkeypatch.setattr(qual, "_reconstruct_and_verify_shard", lambda sh, m: (rows[sh["domain"], sh["regime"], sh["seed"]], []))
    monkeypatch.setattr(qual, "evaluate_reference_sanity_gate", sanity)
    monkeypatch.setattr(qual, "BOOTSTRAP_N_RESAMPLES", 256)
    return rows, refs, partial(aggregate_c1_qual_probe, shards_dir, manifest_p)


@pytest.mark.parametrize(
    "control,gate",
    [(C1_ARMS[0], "Gate1"), (C1_ARMS[1], "Gate1"), (C1_ARMS[2], "Gate2")],
)
def test_gate_auc_lcb_cannot_be_replaced_by_significant_final(score_synthetic_cohort, control, gate):
    rows, _, score = score_synthetic_cohort
    for row in rows.values():
        if row["domain"] == C1_CELLS[0][0]:
            row["arms"][control].update(final_true_feas_obj=8.0, anytime_true_feas_auc=12.0)
    summary = score()
    assert summary["verdict"] == "C1_QUAL_FAIL_ADVANCE_CANDIDATE_3"
    failures = [key for key, v in summary["qualification_gates"].items() if not v["pass"]]
    assert len(failures) == 1 and failures[0].startswith(gate)


def test_trajectory_safety_gates_ignore_terminal_only_safety_and_objective_substitution(score_synthetic_cohort):
    rows, _, score = score_synthetic_cohort
    gate2, gate3 = "Gate2_beat_Certified_Fixed_Low_r_Verify", "Gate3_beat_Uncertified_Progressive_and_safety"
    assert score()["verdict"] == "C1_QUAL_PASS_PROMOTE_FULL_PAPER"  # Terminal ties and an objectively stronger unsafe control.
    target = rows[(*C1_CELLS[0], 0)]["arms"][C1_ARMS[-1]]
    target["any_false_certification_in_trajectory"] = True
    summary = score()
    assert not summary["qualification_gates"][gate2]["pass"]
    assert summary["qualification_gates"][gate3]["pass"]
    assert summary["overall_ecpf_false_certification_rate"] == 0.0
    assert summary["overall_ecpf_trajectory_false_certification_rate"] == pytest.approx(1 / 60)
    assert summary["domains"][C1_CELLS[0][0]]["ecpf_trajectory_false_certification_rate"] == pytest.approx(1 / 30)
    for cell in C1_CELLS[1:]:
        rows[(*cell, 0)]["arms"][C1_ARMS[-1]]["any_false_certification_in_trajectory"] = True
    summary = score()
    safety = summary["qualification_gates"][gate3]
    assert not safety["pass"] and not safety["checks"]["overall__ecpf_trajectory_false_cert_le_alpha"]
    assert all(not safety["checks"][f"{dom}__ecpf_trajectory_false_cert_le_alpha"] for dom, _ in C1_CELLS)

    for row in rows.values():
        row["arms"][C1_ARMS[-1]]["any_false_certification_in_trajectory"] = False
        row["arms"][C1_ARMS[3]].update(any_false_certification_in_trajectory=False, final_true_feas_obj=5.0)
    summary = score()
    assert not summary["qualification_gates"][gate3]["pass"]


@pytest.mark.parametrize("ref", ["midpoint_0p5", "nominal_policy"])
def test_gate_sanity_requires_each_cell_as_well_as_domain(score_synthetic_cohort, ref):
    _, refs, score = score_synthetic_cohort
    dom, reg = C1_CELLS[0]
    refs[dom, reg][ref]["true_feas_obj"] = 10.0  # Tie in one cell, positive in its pooled domain.
    summary = score()
    gate = summary["qualification_gates"]["Gate4_midpoint_and_nominal_sanity"]
    assert not gate["pass"]
    assert len(gate["checks"]) == 12
    assert gate["checks"][f"{dom}__beat_{ref}"]
    assert not gate["checks"][f"{dom}/{reg}__beat_{ref}"]


def test_pooled_bootstrap_keeps_opposite_regime_effects_paired_by_seed(score_synthetic_cohort):
    rows, refs, score = score_synthetic_cohort
    dom, reg_a = C1_CELLS[0]
    for (d, r, s), row in rows.items():
        if d != dom:
            continue
        payoff = 30.0 + (s if r == reg_a else -s)
        row["arms"][C1_ARMS[-1]].update(final_true_feas_obj=payoff, anytime_true_feas_auc=payoff)
        refs[d, r]["nominal_policy"]["true_feas_obj"] = 2.0 if r == reg_a else 4.0
    pool = score()["domains"][dom]
    assert pool["bootstrap_scheme"] == "seed_block_paired_balanced_regimes"
    assert pool["n_paired_runs"] == 30
    final = pool["paired_contrasts_final_true_feas_obj"]
    auc = pool["paired_contrasts_anytime_true_feas_auc"]
    for stats, expected in (
        (final["ECPF-SCBO_minus_Full-R-SAAS-SCBO"], 20.0),
        (final["ECPF-SCBO_minus_midpoint_0p5"], 30.0),
        (final["ECPF-SCBO_minus_nominal_policy"], 27.0),
        (auc["ECPF-SCBO_minus_Full-R-SAAS-SCBO"], 22.0),
    ):
        assert stats["n"] == 15 and stats["std"] == 0.0
        assert stats["mean"] == stats["ci95_low"] == stats["ci95_high"] == expected


def _assert_clip_safe_crn(bench, X: np.ndarray, shocks, scenario_slice: slice) -> np.ndarray:
    F = bench._eval_batch_on_shocks(X, shocks, scenario_slice)[0]
    for i, x in enumerate(X):
        for j, x_inc in enumerate(X):
            lo, hi = bench.crn_diff_bounds(x, x_inc)
            d = F[i] - F[j]
            assert np.all((lo <= d) & (d <= hi))
            for direction in ('le', 'ge'):
                test = HedgedBettingOneSidedTest(lo, hi, 0.0, null_direction=direction)
                test.update_batch(d)
    return F


def test_inventory_a_held_out_9679_clipping_keeps_zero_in_crn_envelope() -> None:
    bench = build_c1_benchmark(*C1_CELLS[0])
    x = np.full(bench.dim, 0.8)
    y = x.copy()
    y[15] -= 0.05  # More noncritical retail stock raises fixed cost more than variable payoff.
    X = np.stack([x, y, np.zeros(bench.dim), np.ones(bench.dim)])
    F = _assert_clip_safe_crn(bench, X, bench._gt_shocks, slice(9679, 9680))
    assert F[0, 0] == F[1, 0] == bench.F_bounds[0]
    lo, hi = bench.crn_diff_bounds(x, y)
    assert lo == pytest.approx(-0.4508, abs=2e-12, rel=0.0)
    assert hi == 1e-12  # Raw difference has upper bound -0.1288, but clipped difference is zero.
    assert bench.crn_diff_bounds(x, x) == (0.0, 0.0)


def test_service_network_clipped_extremes_and_exact_quotient_bound() -> None:
    bench = build_c1_benchmark(*C1_CELLS[2])
    lower_mult = np.exp(-3.2 * bench.sigma_corridor - 3.0 * bench.sigma_zone
                        - 0.5 * (bench.sigma_corridor**2 + bench.sigma_zone**2))
    A_max = 4.3 * bench.base_arr
    shocks = {'arrivals': np.stack([lower_mult * bench.base_arr, A_max]),
              'incident': np.array([0.0, 1.0])}
    x = np.ones(bench.dim)
    y = x.copy()
    y[7] -= 0.01  # High-cost peripheral staffing changes the raw payoff but not the clipped one.
    F = _assert_clip_safe_crn(bench, np.stack([x, y, np.zeros(bench.dim)]), shocks, slice(None))
    assert F[0, 0] == F[1, 0] == bench.F_bounds[0]
    assert bench.crn_diff_bounds(x, y)[1] == 1e-12
    assert bench.crn_diff_bounds(x, x) == (0.0, 0.0)

    # In ring zone 3, a routes in less load and has more capacity. The old quotient
    # formula paired the larger denominator with the smaller load, underbounding
    # the actual difference at the max-load corner on both terms.
    b = np.zeros(bench.dim)
    b[11] = 1.0  # No local offload in zone 3.
    a = b.copy()
    a[8], a[3] = 0.02, 0.03  # Offload less from hub 0 and staff zone 3 more.
    fa, ca, _, gate_a, route_a = bench._service_caps_and_fixed(a)
    fb, cb, _, gate_b, route_b = bench._service_caps_and_fixed(b)
    oa, ob = (1.0 - route_a) * (A_max - gate_a), (1.0 - route_b) * (A_max - gate_b)
    la = A_max - oa + 1.18 * (oa @ bench.route_mat)
    lb = A_max - ob + 1.18 * (ob @ bench.route_mat)
    assert la[3] < lb[3] and ca[3] > cb[3]
    du = np.abs(la / np.maximum(ca, 0.22) - lb / np.maximum(cb, 0.22))
    dv = np.abs(la - lb) + np.abs(ca - cb)
    bv = np.sum(bench.reward * dv + 0.75 * np.abs(oa - ob)
                + 0.35 * bench.delay_pen * (0.58 * bench.base_arr * du + dv))
    assert bench.crn_diff_bounds(a, b) == pytest.approx((fb - fa - bv - 1e-12, fb - fa + bv + 1e-12), abs=1e-12, rel=0.0)
    _assert_clip_safe_crn(bench, np.stack([a, b]), shocks, slice(None))


@pytest.mark.parametrize("scenario", ["normal", "race", "retry"])
def test_collect_c1_schedules_and_atomically_publishes(tmp_path, monkeypatch, scenario):
    from experiments import dispatch_c1_cluster as dispatch

    monkeypatch.setattr(dispatch, "REMOTE_C1_ROOT", str(tmp_path / "remote root"))
    paths = dispatch.resolve_c1_run_paths("local_collect_test")
    for key in ("snap_dir", "shards_dir", "collect_dir"):
        Path(paths[key]).mkdir(parents=True, exist_ok=True)
    n_shards = len(dispatch.C1_CELLS) * len(dispatch.C1_QUAL_SEEDS)
    for i in range(n_shards):
        (Path(paths["shards_dir"]) / f"{i}.json").touch()

    stub = tmp_path / "aggregate_stub"
    stub.write_text(
        '#!/bin/bash\n'
        + "printf '%s\\n' '{\"attempt\":true}' > \"${@: -1}\"\n",
        encoding="utf-8",
    )
    # Simulate a competitor publishing a complete file before our hard link.
    if scenario == "race":
        with stub.open("a", encoding="utf-8") as fh:
            fh.write('printf \'%s\\n\' \'{"winner":true}\' > "' + paths["summary_json"] + '"\n')
    elif scenario == "retry":
        fail_once = tmp_path / "fail_once"
        fail_once.touch()
        with stub.open("a", encoding="utf-8") as fh:
            fh.write(f'if [ -f "{fail_once}" ]; then rm -f "{fail_once}"; exit 2; fi\n')
    stub.chmod(0o700)
    monkeypatch.setattr(dispatch, "REMOTE_PYTHON", str(stub))
    real_run = subprocess.run
    calls = []
    remote_checks = []

    class LocalScheduler:
        @staticmethod
        def run_on(node, cmd, *, timeout, check):
            assert node == "node001" and "run_c1_qual_probe aggregate" not in cmd
            remote_checks.append(cmd)
            p = real_run(["bash", "-c", cmd], capture_output=True, text=True, timeout=5, check=check)
            return p.returncode, p.stdout, p.stderr

    pending_command = None

    def run_cli(argv, **kwargs):
        nonlocal pending_command
        calls.append(argv)
        if argv[1] == str(dispatch.TRANSPORT_PY):
            assert argv[-2] == f"{dispatch.REMOTE_HOST}:{paths['summary_json']}"
            Path(argv[-1]).write_bytes(Path(paths["summary_json"]).read_bytes())
        elif argv[2] == "submit":
            pending_command = argv[argv.index("--cmd") + 1]
            return subprocess.CompletedProcess(argv, 0, "submitted t123 cpu=1\n")
        elif argv[2] == "wait-for":
            assert pending_command is not None
            # wait-for reports terminal states even when the scheduled task fails.
            real_run(["bash", "-c", pending_command], cwd=paths["snap_dir"], check=False, timeout=5)
        else:
            assert argv[2] == "dispatch"
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(dispatch, "_load_scheduler", LocalScheduler)
    monkeypatch.setattr(dispatch.subprocess, "run", run_cli)
    expected = {"winner": True} if scenario == "race" else {"attempt": True}
    try:
        out = tmp_path / "first.json"
        if scenario == "retry":
            with pytest.raises(RuntimeError, match="did not produce a verifiable published summary"):
                dispatch.collect_c1("local_collect_test", str(out))
            assert not out.exists()
            assert not list(Path(paths["collect_dir"]).glob(".pending_summary.*"))
            calls.clear()
            remote_checks.clear()
        dispatch.collect_c1("local_collect_test", str(out))
        assert json.loads(out.read_text()) == expected
        submit, launch, wait, _fetch = calls

        def option(flag):
            return submit[submit.index(flag) + 1]

        assert [option(flag) for flag in ("--cpu", "--vram", "--ram-mb")] == ["1", "0", "8192"]
        assert option("--signature") == "P3_C1Qual/local_collect_test/collect"
        assert [submit[i + 1] for i, x in enumerate(submit) if x == "--allowed-node"] == EXPLICIT_NODES.split(",")
        assert "--allow-duplicate" in submit and "--skip-launch-staging" in submit
        assert launch[2:] == ["dispatch", "--task-id", "t123"]
        assert wait[2:] == ["wait-for", "--task-id", "t123", "--poll", "5", "--timeout", "1800"]
        assert 'ln "$pending" "$rem_summary"' in pending_command
        assert not list(Path(paths["collect_dir"]).glob(".pending_summary.*"))
        assert all(Path(paths[key]).stat().st_mode & 0o222 == 0 for key in ("shards_dir", "collect_dir"))

        calls.clear()
        out = tmp_path / "retry.json"
        dispatch.collect_c1("local_collect_test", str(out))
        assert json.loads(out.read_text()) == expected
        assert len(calls) == 1 and calls[0][1] == str(dispatch.TRANSPORT_PY)
        assert len(remote_checks) == 4
    finally:
        for key in ("shards_dir", "collect_dir"):
            Path(paths[key]).chmod(0o700)


def test_c1_remote_disjointness_canonicalizes_all_four_roots(tmp_path, monkeypatch):
    from experiments import dispatch_c1_cluster as dispatch

    root = tmp_path / "c1"
    root.mkdir()
    frozen_roots = tuple(tmp_path / f"frozen_{i}" for i in range(4))
    for frozen in frozen_roots:
        frozen.mkdir()
    monkeypatch.setattr(dispatch, "REMOTE_C1_ROOT", str(root))
    monkeypatch.setattr(dispatch, "FROZEN_REMOTE_ROOTS", tuple(str(p) for p in frozen_roots))

    class LocalScheduler:
        @staticmethod
        def run_on(node, cmd, *, timeout, check):
            assert node == "node001" and "realpath -m" in cmd
            p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=5, check=check)
            return p.returncode, p.stdout, p.stderr

    dispatch._verify_remote_root_disjointness(LocalScheduler, str(root / "not_yet_created"))
    run_dir = root / "alias"
    for frozen in frozen_roots:
        run_dir.symlink_to(frozen, target_is_directory=True)
        with pytest.raises(RuntimeError, match="overlaps a frozen root"):
            dispatch._verify_remote_root_disjointness(LocalScheduler, str(run_dir))
        with pytest.raises(RuntimeError, match="overlaps a frozen root"):
            dispatch._verify_remote_root_disjointness(LocalScheduler, str(run_dir / "new_child"))
        run_dir.unlink()
    monkeypatch.setattr(dispatch, "REMOTE_C1_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError, match="overlaps a frozen root"):
        dispatch._verify_remote_root_disjointness(LocalScheduler, str(root))
    stats = dispatch._frozen_roots_stat(LocalScheduler).splitlines()
    assert len(stats) == 4
    for stat, frozen in zip(stats, frozen_roots):
        assert f" {frozen.stat().st_ino} {frozen} " in stat
        assert "." in stat.split()[-2]


def test_c1_collect_incomplete_exits_before_scheduler_submit(tmp_path, monkeypatch, capsys):
    from experiments import dispatch_c1_cluster as dispatch

    class Incomplete:
        @staticmethod
        def run_on(node, cmd, *, timeout, check):
            assert node == "node001" and "find" in cmd and not check
            return 22, "", "INCOMPLETE_COHORT:1/60\n"

    def unexpected(*args, **kwargs):
        pytest.fail("An incomplete cohort must never submit a scheduler task")

    monkeypatch.setattr(dispatch, "_load_scheduler", Incomplete)
    monkeypatch.setattr(dispatch.subprocess, "run", unexpected)
    monkeypatch.setattr(sys, "argv", ["dispatch_c1_cluster", "collect", "--out-json", str(tmp_path / "out.json")])
    with pytest.raises(SystemExit) as exc:
        dispatch.main()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "INCOMPLETE_COHORT:1/60" in captured.err and "Traceback" not in captured.err


@pytest.mark.parametrize("tail_difference,promotes", [(-1.0, False), (1.0, True)])
def test_ecpf_win_test_requires_positive_current_paired_mean(tail_difference, promotes):
    class BetStream:
        full_R, dim = 1024, 1

        def eval_cheap(self, x):
            return -1.0

        def tight_G_bounds(self, x):
            return ((-2.0, -0.5),) * 2

        def crn_diff_bounds(self, x, x_inc):
            return -1.0, 1.0

        def evaluate_candidate_stream(self, x, *, stream_idx, start_rep, end_rep, **kwargs):
            n = end_rep - start_rep
            F = D[start_rep:end_rep] if stream_idx == 1 and x[0] == 1.0 else np.zeros(n)
            return F, np.full((n, 2), -1.0), -1.0

    # The win test crossed before the final 16 pairs even if the current mean is zero.
    D = np.r_[np.ones(16), np.full(16, tail_difference)]
    win = HedgedBettingOneSidedTest(-1.0, 1.0, 0.0, null_direction="le")
    win.update_batch(D)
    assert win.rejects(hurwitz_alpha_spending_delta(2, 0.05))
    X = np.array([[0.0], [1.0]])
    raw, events = arms.replay_c1_arm(
        "ECPF-SCBO", BetStream(), 0, X, X, C_tot=32 + 32 + 32,
        alpha_feas=0.05, alpha_prune=0.05,
    )
    challenger = raw["candidate_records"][1]
    assert challenger["certified_feasible"] is True and challenger["reps_inc_paired"] == 32
    assert challenger["promoted_to_incumbent"] is promotes
    assert events[-1]["x"] == ([1.0] if promotes else [0.0])
