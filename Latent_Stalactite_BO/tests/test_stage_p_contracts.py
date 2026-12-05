"""Comprehensive Acceptance-Contract Tests for Paper 3 Stage P (All 12 Build Acceptance Checks).

Strictly uses discovery seed 0 or synthetic fixtures (NEVER touches confirmation seeds 20..39 with real benchmarks).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import dispatch_stage_p_cluster as stage_dispatch
from experiments.run_stage_p_pilot import (
    BOOTSTRAP_N_RESAMPLES,
    STAGE_P_CELLS,
    STAGE_P_CODE_FILES,
    STAGE_P_SCHEMA_VERSION,
    STAGE_P_SEEDS,
    STAGE_P_SPEC_REL,
    _exec_shard,
    _write_json_exclusive,
    aggregate_stage_p,
    build_stage_p_manifest,
)
from src.benchmarks import build_benchmark, hash_array
from src.models.gp_core import ExactMatern52GP, UniversalKrigingGP
from src.models.prequential_bank import (
    CalibratedIsoUKGP,
    HybridUniversalKrigingGP,
    PrequentialExpertWeights,
    sample_exact_psd,
    student_t_log_predictive_density,
)
from src.optimizers.arms import _SCBOTrustRegion, _sobol_sample
import src.optimizers.stage_p_arms as sp_arms
from src.optimizers.stage_p_arms import (
    AMBIENT_BANK_EXPERTS,
    AMBIENT_BANK_NULL_INDICES,
    AMBIENT_BANK_PRIORS,
    FULL_BANK_EXPERTS,
    FULL_BANK_NULL_INDICES,
    FULL_BANK_PRIORS,
    HF15_CHECKPOINT,
    NULL_FAMILY_EXPERTS,
    NULL_FAMILY_NULL_INDICES,
    NULL_FAMILY_PRIORS,
    PREQ_BURN_IN,
    PREQ_DF,
    STAGE_P_ARMS,
    STAGE_P_CELL_SPECS,
    IndexedLowFiAdapter,
    compute_cost_integrated_utility,
    compute_hf15_s15_from_receipts,
    eval_cheap_stochnet_g3,
    make_stage_p_objective_gp,
    run_stage_p_arm,
    sample_gp_joint,
)


def test_non_dry_run_verifies_sealed_stage_before_mock_submit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = subprocess.run
    remote_root = tmp_path / "remote"
    source = tmp_path / "source"
    for rel in (*STAGE_P_CODE_FILES, STAGE_P_SPEC_REL):
        (source / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, source / rel)
    monkeypatch.setattr(stage_dispatch, "P3_ROOT", source)
    monkeypatch.setattr(stage_dispatch, "REMOTE_P3_ROOT", str(remote_root))
    monkeypatch.setattr(stage_dispatch, "_paper12_stat", lambda sched: "stable")
    calls = []

    def run_on(node, command, *, timeout, check):
        assert node == "node001"
        if " -c " in command:
            program = shlex.split(command)[-1]
            exec(compile(program, "<verify_py>", "exec"), {})
            calls.append("verified")
            return 0, "REMOTE_DIGEST_OK", ""
        result = real_run(["bash", "-c", command], timeout=timeout, check=check, capture_output=True, text=True)
        return result.returncode, result.stdout, result.stderr

    def mock_transport_and_scheduler(args, **kwargs):
        if "rsync" in args:
            dest = Path(args[-1].split(":", 1)[1])
            if "--bulk" in args:
                shutil.copytree(args[-2], dest, dirs_exist_ok=True)
            else:
                shutil.copyfile(args[-2], dest)
        elif "submit-cpu-batch" in args:
            assert calls == ["verified"]
            calls.append("submitted")
            return subprocess.CompletedProcess(args, 0, "submitted t1\n", "")
        else:
            assert args[-3:] == ["dispatch", "--task-id", "t1"]
            calls.append("dispatched")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(stage_dispatch, "_load_scheduler", lambda: SimpleNamespace(run_on=run_on))
    monkeypatch.setattr(stage_dispatch.subprocess, "run", mock_transport_and_scheduler)
    try:
        stage_dispatch.stage_and_submit_stage_p("stage_p_pilot_v1", dry_run=False)
        assert calls == ["verified", "submitted", "dispatched"]
    finally:
        real_run(["chmod", "-R", "u+w", str(tmp_path)], check=True)


def test_collect_atomically_claims_complete_cohort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_id = "stage_p_pilot_v1"
    run_dir = tmp_path / run_id
    shards = run_dir / "shards"
    collect = run_dir / "collect"
    for directory in (shards, collect, run_dir / "repo_snapshot"):
        directory.mkdir(parents=True)
    for i in range(79):
        (shards / f"{i}.json").touch()

    # The stub records each aggregate invocation, and produces one compact summary.
    calls = tmp_path / "aggregate_calls"
    stub = tmp_path / "mock-python"
    stub.write_text(
        "#!/bin/bash\nset -eu\n"
        f"echo aggregate >> {shlex.quote(str(calls))}\n"
        "printf '{}\\n' > \"${!#}\"\n",
        encoding="utf-8",
    )
    stub.chmod(0o700)
    monkeypatch.setattr(stage_dispatch, "REMOTE_P3_ROOT", str(tmp_path))
    monkeypatch.setattr(stage_dispatch, "REMOTE_PYTHON", str(stub))
    real_run = subprocess.run
    start_together = Barrier(2)

    def run_on(node, command, *, timeout, check):
        assert node == "node001"
        if (shards / "79.json").exists():
            start_together.wait(timeout=10)
        result = real_run(["bash", "-c", command], timeout=timeout, check=check, capture_output=True, text=True)
        return result.returncode, result.stdout, result.stderr

    def mock_pull(args, **kwargs):
        assert "rsync" in args
        shutil.copyfile(args[-2].split(":", 1)[1], args[-1])

    monkeypatch.setattr(stage_dispatch, "_load_scheduler", lambda: SimpleNamespace(run_on=run_on))
    monkeypatch.setattr(stage_dispatch.subprocess, "run", mock_pull)
    outputs = [tmp_path / "first.json", tmp_path / "second.json"]
    try:
        with pytest.raises(RuntimeError, match="INCOMPLETE_COHORT"):
            stage_dispatch.collect_stage_p(run_id, str(outputs[0]))
        assert not (collect / ".collect_claimed").exists() and not calls.exists()
        (shards / "79.json").touch()
        with ThreadPoolExecutor(max_workers=2) as pool:
            attempts = [pool.submit(stage_dispatch.collect_stage_p, run_id, str(out)) for out in outputs]
        assert sum(attempt.exception() is None for attempt in attempts) == 1
        assert sum(isinstance(attempt.exception(), RuntimeError) for attempt in attempts) == 1
        assert (collect / ".collect_claimed").is_dir()
        assert calls.read_text().splitlines() == ["aggregate"]
        assert [out.read_bytes() for out in outputs if out.exists()] == [b"{}\n"]
    finally:
        real_run(["chmod", "-R", "u+w", str(tmp_path)], check=True)


@pytest.mark.parametrize("output", ["", "aggregation completed\n", "a" * 64 + "  unrelated.json\n"])
def test_collect_requires_remote_summary_sha(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str) -> None:
    sched = SimpleNamespace(run_on=lambda *args, **kwargs: (0, output, ""))
    monkeypatch.setattr(stage_dispatch, "_load_scheduler", lambda: sched)
    monkeypatch.setattr(stage_dispatch.subprocess, "run", lambda *args, **kwargs: pytest.fail("Unverified transfer"))
    local = tmp_path / "summary.json"
    with pytest.raises(RuntimeError, match="required SHA-256"):
        stage_dispatch.collect_stage_p("stage_p_pilot_v1", str(local))
    assert not local.exists()


def test_01_shared_cheap_g3_equals_oracle_without_simulator_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check #5: Shared cheap g3 helper equals full oracle g3 to 1e-14 with ZERO simulator/HF calls."""
    bench = build_benchmark("StochNet60D_MF", "R1_LowRep4", seed=0)
    rng = np.random.default_rng(123)
    X = rng.uniform(0.0, 1.0, size=(25, bench.dim))
    _, G_ref = bench.eval_highfi_raw(X)
    g3_ref = G_ref[:, 3].copy()

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Cheap g3 helper must NEVER call oracle or simulator!")

    monkeypatch.setattr(bench, "eval_highfi_raw", _forbidden)
    monkeypatch.setattr(bench, "eval_lowfi_raw", _forbidden)
    monkeypatch.setattr(bench, "_eval_lowfi_impl", _forbidden)
    monkeypatch.setattr(bench, "_simulate_batch", _forbidden)

    g3_cheap = eval_cheap_stochnet_g3(bench, X)
    np.testing.assert_allclose(g3_cheap, g3_ref, atol=1e-14, rtol=1e-14)


def test_02_indexed_lowfi_prefix_invariance_and_exp_cons_nan_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check #12 & P1-2: Noisy low-response chunking invariance (100+500 == 600) & excluded c3=NaN isolation."""
    for dom, reg in STAGE_P_CELLS:
        spec = STAGE_P_CELL_SPECS[(dom, reg)]
        b1 = build_benchmark(dom, reg, seed=0)
        b2 = build_benchmark(dom, reg, seed=0)
        a_chunked = IndexedLowFiAdapter(b1, seed=0, cost_ratio=spec["cost_ratio"], max_low_calls=600)
        a_single = IndexedLowFiAdapter(b2, seed=0, cost_ratio=spec["cost_ratio"], max_low_calls=600)

        X100, f100, G100 = a_chunked.eval_slice(0, 100, after_hf_call=0)
        assert a_chunked.n_low_paid == 100 and len(X100) == 100
        X600_a, f600_a, G600_a = a_chunked.eval_slice(100, 600, after_hf_call=15)
        X600_b, f600_b, G600_b = a_single.eval_slice(0, 600, after_hf_call=0)

        np.testing.assert_array_equal(X600_a[:100], X100)
        np.testing.assert_array_equal(G600_a[:100], G100)
        np.testing.assert_array_equal(X600_a, X600_b)
        np.testing.assert_array_equal(f600_a, f600_b)
        np.testing.assert_array_equal(G600_a, G600_b)
        with pytest.raises(RuntimeError):
            a_single.eval_slice(600, 601, after_hf_call=16)

    # Verify excluded c3=NaN does NOT abort when exp_cons=[0,1,2], whereas c0=NaN STILL aborts!
    b_sn = build_benchmark("StochNet60D_MF", "R1_LowRep4", seed=0)
    orig_impl = b_sn._eval_lowfi_impl

    def _c3_nan_impl(X: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        f_r, g_r = orig_impl(X, rng)
        g_r = g_r.copy()
        g_r[:, 3] = np.nan
        return f_r, g_r

    monkeypatch.setattr(b_sn, "_eval_lowfi_impl", _c3_nan_impl)
    ad_exp = IndexedLowFiAdapter(b_sn, seed=0, cost_ratio=50, max_low_calls=10, exp_cons=[0, 1, 2])
    _, _, G_exp = ad_exp.eval_slice(0, 10, after_hf_call=0)
    assert G_exp.shape == (10, 3) and np.all(np.isfinite(G_exp))

    def _c0_nan_impl(X: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        f_r, g_r = orig_impl(X, rng)
        g_r = g_r.copy()
        g_r[:, 0] = np.nan
        return f_r, g_r

    monkeypatch.setattr(b_sn, "_eval_lowfi_impl", _c0_nan_impl)
    ad_bad = IndexedLowFiAdapter(b_sn, seed=0, cost_ratio=50, max_low_calls=10, exp_cons=[0, 1, 2])
    with pytest.raises(RuntimeError, match="Non-finite low-fi expensive"):
        ad_bad.eval_slice(0, 5, after_hf_call=0)


def test_03_psd_sampler_and_weight_tracker_numerical_rejection() -> None:
    """Checks #8 & #9 + P1-3: Reject indefinite/nonfinite cov, NaN/neg tol, NaN scores; handle extreme finite priors."""
    rng = np.random.default_rng(7)
    with pytest.raises(ValueError, match="indefinite"):
        sample_exact_psd(np.zeros(2), np.diag([1.0, -1.0]), rng)
    with pytest.raises(ValueError, match="neg_eig_tol"):
        sample_exact_psd(np.zeros(2), np.diag([1.0, -1.0]), rng, neg_eig_tol=float("nan"))
    with pytest.raises(ValueError, match="neg_eig_tol"):
        sample_exact_psd(np.zeros(2), np.eye(2), rng, neg_eig_tol=-1e-6)
    with pytest.raises(ValueError, match="neg_eig_tol"):
        sample_exact_psd(np.zeros(2), np.diag([1.0, -1.0]), rng, neg_eig_tol=float("inf"))
    with pytest.raises(ValueError, match="Non-finite"):
        sample_exact_psd(np.array([0.0, np.nan]), np.eye(2), rng)
    with pytest.raises(ValueError, match="Non-finite"):
        sample_exact_psd(np.zeros(2), np.array([[1.0, np.inf], [np.inf, 1.0]]), rng)

    # Tiny roundoff negative eigenvalue is clipped cleanly
    draws = sample_exact_psd(np.zeros(2), np.array([[1.0, 1.0], [1.0, 1.0 - 1e-12]]), rng, n_samples=4)
    np.testing.assert_allclose(draws[:, 0], draws[:, 1], atol=1e-5)

    # Weight tracker rejects NaN/Inf scores & invalid priors; overflow-safe normalization for [1e308, 1e308]
    tr = PrequentialExpertWeights(["E0_Iso", "E0_SAAS", "E1"], null_prior=0.8, null_indices=(0, 1))
    with pytest.raises(ValueError, match="Non-finite"):
        tr.update(np.array([0.0, float("nan"), -1.0]))
    with pytest.raises(ValueError):
        PrequentialExpertWeights(["E0", "E1"], prior_weights=[0.5, -0.1])
    with pytest.raises(ValueError):
        PrequentialExpertWeights(["E0", "E1"], prior_weights=[0.5, float("nan")])
    tr_big = PrequentialExpertWeights(["E0", "E1"], prior_weights=[1e308, 1e308], null_indices=(0,))
    np.testing.assert_allclose(tr_big.weights, [0.5, 0.5], atol=1e-12)
    assert math.isfinite(tr_big.null_mass) and math.isfinite(tr_big.non_null_mass)
    with pytest.raises(ValueError, match="underflowed"):
        PrequentialExpertWeights(["E0", "E1"], prior_weights=[1e308, 1e-308], null_indices=(0,))

    # Unified sample_gp_joint adapter on SAAS, Exact, UK, CalibratedIso, Hybrid with duplicate test rows
    X = rng.uniform(0.0, 1.0, size=(14, 8))
    Z = X[:, :3]
    h = np.sin(2.0 * X[:, 0]) + 0.5 * X[:, 1]
    y = 1.5 * h + 0.2 * X[:, 2] + rng.normal(0.0, 0.05, size=14)
    Xt = np.vstack([rng.uniform(0.0, 1.0, size=(3, 8)), np.zeros((1, 8))])
    Xt[3] = Xt[0]
    Zt = Xt[:, :3]
    ht = np.sin(2.0 * Xt[:, 0]) + 0.5 * Xt[:, 1]

    for mdl, kw in (
        (make_stage_p_objective_gp().fit(X, y), {}),
        (ExactMatern52GP(ard=True, max_iter=20).fit(X, y), {}),
        (UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=20).fit(X, y, h_low=h), {"h_test": ht}),
        (CalibratedIsoUKGP(nonneg_rho=True, max_iter=20).fit(X, y, h_low=h), {"h_test": ht}),
        (HybridUniversalKrigingGP(nonneg_rho=True, max_iter=20).fit(Z, X, y, h_low=h), {"Z_test": Zt, "h_test": ht}),
    ):
        d_s = sample_gp_joint(mdl, Xt, np.random.default_rng(11), n_samples=5, **kw)
        assert d_s.shape == (5, 4) and np.all(np.isfinite(d_s))
        np.testing.assert_allclose(d_s[:, 0], d_s[:, 3], atol=1e-10)


def test_psd_sampler_extreme_scale() -> None:
    rng = np.random.default_rng(7)
    indefinite = np.full((4, 4), 8e307) - np.eye(4) * 7e307
    with pytest.raises(ValueError, match="materially indefinite"):
        sample_exact_psd(np.zeros(4), indefinite, rng)

    # A zero row forces the eigenvalue path. The leading block's largest
    # eigenvalue (2e308) exceeds the finite float64 range.
    overflowing = np.zeros((3, 3))
    overflowing[:2, :2] = 1e308
    with pytest.raises(ValueError, match="overflows"):
        sample_exact_psd(np.zeros(3), overflowing, rng)

    for cov in (np.diag([1e308, 1e308]), np.diag([1e308, 0.0])):
        draws = sample_exact_psd(np.zeros(2), cov, rng, n_samples=4)
        assert np.all(np.isfinite(draws)) and np.any(draws[:, 0] != 0)


def test_implicit_null_prior_split_underflow() -> None:
    with pytest.raises(ValueError, match="underflowed"):
        PrequentialExpertWeights(["E0a", "E0b", "E1"], null_prior=5e-324, null_indices=(0, 1))


def test_04_all_7_arms_objective_and_tr_parity_on_common_history(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check #6: All 7 arms produce identical SAAS objective fit, tau, TR candidates, and f_draw on common HF history."""
    # 1. Run ALL 7 arms on RotatedRing50D/R1_Aligned (seed 0) with a guaranteed-feasible common 10-point HF history
    #    and record step t=10 objective GP, TR candidates, and objective TS draw!
    captured: Dict[str, Dict[str, Any]] = {}
    orig_gen_tr = sp_arms._generate_tr_candidates
    orig_sample_joint = sp_arms.sample_gp_joint
    orig_make_obj = sp_arms.make_stage_p_objective_gp
    active_arm: List[str] = [""]
    active_obj_gp: List[Any] = [None]

    def _wrap_make_obj() -> Any:
        gp = orig_make_obj()
        active_obj_gp[0] = gp
        return gp

    def _wrap_gen_tr(anchor: np.ndarray, length: float, ls_ref: np.ndarray, n_cand: int, rng: np.random.Generator) -> np.ndarray:
        X_c = orig_gen_tr(anchor, length, ls_ref, n_cand, rng)
        if active_arm[0] and "X_cand" not in captured[active_arm[0]]:
            gp = active_obj_gp[0]
            mu_c, cov_c = gp.predict(X_c, return_cov=True)
            captured[active_arm[0]]["tau_hat"] = float(gp.tau_hat)
            captured[active_arm[0]]["lengthscales"] = gp.lengthscales.copy()
            captured[active_arm[0]]["anchor"] = anchor.copy()
            captured[active_arm[0]]["tr_length"] = float(length)
            captured[active_arm[0]]["ls_ref"] = ls_ref.copy()
            captured[active_arm[0]]["X_cand"] = X_c.copy()
            captured[active_arm[0]]["obj_mu"] = mu_c.copy()
            captured[active_arm[0]]["obj_cov"] = cov_c.copy()
        return X_c

    def _wrap_sample_joint(model: Any, X_test: np.ndarray, rng: np.random.Generator, **kwargs: Any) -> np.ndarray:
        draws = orig_sample_joint(model, X_test, rng, **kwargs)
        if active_arm[0] and model is active_obj_gp[0] and "f_draw" not in captured[active_arm[0]]:
            captured[active_arm[0]]["f_draw"] = draws.copy()
        return draws

    monkeypatch.setattr(sp_arms, "make_stage_p_objective_gp", _wrap_make_obj)
    monkeypatch.setattr(sp_arms, "_generate_tr_candidates", _wrap_gen_tr)
    monkeypatch.setattr(sp_arms, "sample_gp_joint", _wrap_sample_joint)

    for arm_name in STAGE_P_ARMS:
        bench = build_benchmark("RotatedRing50D", "R1_Aligned", seed=0)
        orig_hf = bench._eval_highfi_impl

        def _feasible_init_hf(X: np.ndarray, _orig=orig_hf) -> Tuple[np.ndarray, np.ndarray]:
            f_v, g_v = _orig(X)
            # Shift constraints down slightly so the shared 10-point init has a feasible anchor for ALL 7 arms
            return f_v, g_v - 1.5

        monkeypatch.setattr(bench, "_eval_highfi_impl", _feasible_init_hf)
        active_arm[0] = arm_name
        active_obj_gp[0] = None
        captured[arm_name] = {}
        # Give every arm exact init_max_hi = 11 (n_init + 1) on Ring (r=100) so all 7 arms execute step t=10!
        arm_b = 11 if arm_name in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0") else (12 if arm_name in ("PreqBank-Fixed100", "PreqBank-Adaptive100to600") else 17)
        run_stage_p_arm(
            arm_name,
            bench,
            seed=0,
            n_init=10,
            n_cand=24,
            expert_max_iter=10,
            l15_epochs=15,
            budget_override=arm_b,
        )

    ref = captured["SAAS-MAP-SCBO"]
    assert "f_draw" in ref and "X_cand" in ref
    for arm_name in STAGE_P_ARMS[1:]:
        cur = captured[arm_name]
        assert cur["tau_hat"] == ref["tau_hat"], f"{arm_name} tau_hat mismatch"
        assert cur["tr_length"] == ref["tr_length"], f"{arm_name} tr_length mismatch"
        np.testing.assert_allclose(cur["lengthscales"], ref["lengthscales"], atol=1e-12)
        np.testing.assert_allclose(cur["anchor"], ref["anchor"], atol=1e-12)
        np.testing.assert_allclose(cur["ls_ref"], ref["ls_ref"], atol=1e-12)
        np.testing.assert_allclose(cur["X_cand"], ref["X_cand"], atol=1e-12)
        np.testing.assert_allclose(cur["obj_mu"], ref["obj_mu"], atol=1e-12)
        np.testing.assert_allclose(cur["obj_cov"], ref["obj_cov"], atol=1e-12)
        np.testing.assert_allclose(cur["f_draw"], ref["f_draw"], atol=1e-12)

    # 2. Explicit SCBO Trust-Region state transition arithmetic
    tr = _SCBOTrustRegion(dim=50, length=0.8, length_min=0.1, length_max=1.6)
    tr.initialize_from_batch(np.array([5.0, 4.0]), np.array([[0.4, 0.0], [0.2, 0.0]]))
    assert tr.best_feas_val is None and math.isclose(tr.best_min_viol, 0.2, abs_tol=1e-12)
    # Better infeasible point counts as success
    tr.update(10.0, np.array([0.1, -0.5]))
    assert tr.success_count == 1 and tr.fail_count == 0 and math.isclose(tr.best_min_viol, 0.1, abs_tol=1e-12)
    # First feasible point counts as success
    tr.update(3.0, np.array([-0.1, -0.2]))
    assert tr.best_feas_val == 3.0 and tr.success_count == 2
    # Worse feasible point resets success_count and increments fail_count
    tr.update(3.5, np.array([-0.1, -0.2]))
    assert tr.success_count == 0 and tr.fail_count == 1
    # Expand after success_tol=3 consecutive successes
    for fv in (2.8, 2.5, 2.0):
        tr.update(fv, np.array([-0.1, -0.2]))
    assert math.isclose(tr.length, 1.6, abs_tol=1e-12) and tr.success_count == 0
    # Shrink after fail_tol consecutive failures
    for _ in range(tr.fail_tol):
        tr.update(9.0, np.array([0.5, 0.5]))
    assert math.isclose(tr.length, 0.8, abs_tol=1e-12) and tr.fail_count == 0


def test_05_stochnet_g3_perturbation_and_c3_nan_noninterference_including_s15(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check #4 + P1-2: Perturbing excluded low-fi c3 (both finite junk & NaN) leaves Adaptive X_hi, receipts & S15 identical."""
    b_clean = build_benchmark("StochNet60D_MF", "R1_LowRep4", seed=0)
    b_junk = build_benchmark("StochNet60D_MF", "R1_LowRep4", seed=0)
    b_nan = build_benchmark("StochNet60D_MF", "R1_LowRep4", seed=0)

    orig_junk_impl = b_junk._eval_lowfi_impl
    orig_nan_impl = b_nan._eval_lowfi_impl

    def _junk_c3(X: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        f_r, g_r = orig_junk_impl(X, rng)
        g_r = g_r.copy()
        g_r[:, 3] = 1e6 + 777.0
        return f_r, g_r

    def _nan_c3(X: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        f_r, g_r = orig_nan_impl(X, rng)
        g_r = g_r.copy()
        g_r[:, 3] = np.nan
        return f_r, g_r

    monkeypatch.setattr(b_junk, "_eval_lowfi_impl", _junk_c3)
    monkeypatch.setattr(b_nan, "_eval_lowfi_impl", _nan_c3)

    kw = dict(seed=0, n_init=10, n_cand=32, expert_max_iter=15, l15_epochs=25, budget_override=28)
    res_clean = run_stage_p_arm("PreqBank-Adaptive100to600", b_clean, **kw)
    res_junk = run_stage_p_arm("PreqBank-Adaptive100to600", b_junk, **kw)
    res_nan = run_stage_p_arm("PreqBank-Adaptive100to600", b_nan, **kw)

    for other in (res_junk, res_nan):
        assert res_clean["lowfi_g_exp_sha_prefix100"] == other["lowfi_g_exp_sha_prefix100"]
        assert res_clean["lowfi_g_exp_sha"] == other["lowfi_g_exp_sha"]
        assert math.isclose(
            res_clean["hf15_purchase_record"]["S15"],
            other["hf15_purchase_record"]["S15"],
            abs_tol=1e-12,
        )
        assert res_clean["hf15_purchase_record"]["committed"] == other["hf15_purchase_record"]["committed"]
        np.testing.assert_allclose(res_clean["raw_receipt"]["X_hi"], other["raw_receipt"]["X_hi"], atol=1e-12)
        np.testing.assert_allclose(res_clean["raw_receipt"]["f_hi"], other["raw_receipt"]["f_hi"], atol=1e-12)
        np.testing.assert_allclose(res_clean["raw_receipt"]["G_hi"], other["raw_receipt"]["G_hi"], atol=1e-12)
        for r1, r2 in zip(res_clean["raw_receipt"]["preq_step_receipts"], other["raw_receipt"]["preq_step_receipts"]):
            np.testing.assert_allclose(r1["mu"], r2["mu"], atol=1e-12)
            np.testing.assert_allclose(r1["var_obs"], r2["var_obs"], atol=1e-12)
            np.testing.assert_allclose(r1["lp_t5"], r2["lp_t5"], atol=1e-12)


def test_06_adaptive_matches_fixed100_precommit_stopped_chronology_and_no_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks #3 & #7 + P1-2: Literal pre-response HF9/10 timing, Adaptive==Fixed100 parity, and zero-reset commit."""
    # Verify literal pre-response evaluation order: HF9 & HF10 are queried one-by-one AFTER burn-in [:8]
    hf_batch_sizes: List[int] = []
    b_r3 = build_benchmark("StochNet60D_MF", "R3_MismatchedDist", seed=0)
    orig_hf = b_r3.eval_highfi_raw

    def _spy_hf(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hf_batch_sizes.append(len(X))
        return orig_hf(X)

    monkeypatch.setattr(b_r3, "eval_highfi_raw", _spy_hf)

    r_ad_r3 = run_stage_p_arm(
        "PreqBank-Adaptive100to600",
        b_r3,
        seed=0,
        n_init=10,
        n_cand=32,
        expert_max_iter=15,
        l15_epochs=25,
        budget_override=19,
    )
    # First call evaluates burn-in [:8], followed by individual 1-point evaluations for HF9, HF10, HF11..HF17!
    assert hf_batch_sizes[0] == 8 and all(sz == 1 for sz in hf_batch_sizes[1:])

    r_fix_r3 = run_stage_p_arm(
        "PreqBank-Fixed100",
        build_benchmark("StochNet60D_MF", "R3_MismatchedDist", seed=0),
        seed=0,
        n_init=10,
        n_cand=32,
        expert_max_iter=15,
        l15_epochs=25,
        budget_override=19,
    )
    assert r_ad_r3["hf15_purchase_record"]["committed"] is False
    for key in ("X_hi", "f_hi", "G_hi"):
        np.testing.assert_array_equal(r_ad_r3["raw_receipt"][key], r_fix_r3["raw_receipt"][key])
    for key in ("A", "terminal_penalized_score"):
        assert r_ad_r3["utility_summary"][key] == r_fix_r3["utility_summary"][key]
    assert r_ad_r3["theorem_b_summary"]["all_hold"] is True

    # Verify explicit pre-response timing & model_version fields on EVERY scored step including HF9 (t=8) & HF10 (t=9)
    prev_obs = r_ad_r3["wall_sec_by_hf_step"][PREQ_BURN_IN - 1]
    for row in r_ad_r3["raw_receipt"]["preq_step_receipts"]:
        assert row["pred_before_obs"] is True
        assert row["n_train_hf"] == row["t"]
        assert row["model_version"] == f"prefix_{row['prefix_version']}__hf_{row['t']}"
        assert prev_obs <= row["pred_ts_monotonic"] <= row["obs_ts_monotonic"]
        prev_obs = row["obs_ts_monotonic"]

    # Committed case: StochNet R1 (S15 >= 1.0, budget=28 so 12 low + 16 HF -> runs through HF16!)
    r_fix_r1 = run_stage_p_arm(
        "PreqBank-Fixed100",
        build_benchmark("StochNet60D_MF", "R1_LowRep4", seed=0),
        seed=0,
        n_init=10,
        n_cand=32,
        expert_max_iter=15,
        l15_epochs=30,
        budget_override=28,
    )
    r_ad_r1 = run_stage_p_arm(
        "PreqBank-Adaptive100to600",
        build_benchmark("StochNet60D_MF", "R1_LowRep4", seed=0),
        seed=0,
        n_init=10,
        n_cand=32,
        expert_max_iter=15,
        l15_epochs=30,
        budget_override=28,
    )
    assert r_ad_r1["hf15_purchase_record"]["committed"] is True
    assert r_ad_r1["hf15_purchase_record"]["post_commit_reset"] is False
    for key in ("X_hi", "f_hi", "G_hi"):
        np.testing.assert_array_equal(r_ad_r1["raw_receipt"][key][:15], r_fix_r1["raw_receipt"][key][:15])
    ad_steps = r_ad_r1["raw_receipt"]["preq_step_receipts"]
    fx_steps = r_fix_r1["raw_receipt"]["preq_step_receipts"]
    for idx in range(7):
        assert ad_steps[idx]["prefix_version"] == 100
        assert ad_steps[idx]["model_version"] == f"prefix_100__hf_{8 + idx}"
        np.testing.assert_allclose(ad_steps[idx]["lp_t5"], fx_steps[idx]["lp_t5"], atol=1e-12)
        np.testing.assert_allclose(ad_steps[idx]["weights_after"], fx_steps[idx]["weights_after"], atol=1e-12)
    # Post-commit step t=15 (index 7): prefix_version switches to 600, weights_before == weights_after[t=14] (NO RESET!)
    assert ad_steps[7]["t"] == 15 and ad_steps[7]["prefix_version"] == 600
    assert ad_steps[7]["model_version"] == "prefix_600__hf_15"
    np.testing.assert_allclose(ad_steps[7]["weights_before"], ad_steps[6]["weights_after"], atol=1e-12)
    assert r_ad_r1["utility_summary"]["total_low_calls"] == 600
    assert r_ad_r1["utility_summary"]["total_high_calls"] == 16
    assert r_ad_r1["theorem_b_summary"]["all_hold"] is True


def test_07_cost_integrated_utility_edge_cases() -> None:
    """Check #10 + P0-3: Purchase gaps, ties, clipping, exact-budget jump, archived f_ref+min_viol penalty."""
    # Case 1: Purchase gap carries incumbent constant
    f = np.array([10.0, 60.0, 0.0], dtype=np.float64)
    G = np.array([[0.5, -1.0], [-0.1, -0.2], [-0.3, -0.4]], dtype=np.float64)
    evs = [
        {"after_hf_call": 0, "n_low": 100, "cost_added": 2.0},
        {"after_hf_call": 2, "n_low": 500, "cost_added": 10.0},
    ]
    out = compute_cost_integrated_utility(f, G, evs, budget_B=20.0, f_ref=120.0, f_good=0.0)
    assert math.isclose(out["A"], 10.5 / 20.0, abs_tol=1e-12)
    assert math.isclose(out["cost_to_first_feas_censored"], 4.0, abs_tol=1e-12)
    assert out["terminal_feasible"] is True and math.isclose(out["terminal_penalized_score"], 0.0, abs_tol=1e-12)

    # Case 2: No feasible points -> A == 0, cost_to_first_feas_censored == B, archived penalty = f_ref + min_viol!
    G_inf = np.array([[0.2, 0.3], [0.1, -0.5]], dtype=np.float64)
    out_inf = compute_cost_integrated_utility(np.array([1.0, 2.0]), G_inf, [], budget_B=10.0, f_ref=6.0, f_good=0.0)
    assert out_inf["A"] == 0.0
    assert out_inf["terminal_feasible"] is False
    assert math.isclose(out_inf["cost_to_first_feas_censored"], 10.0, abs_tol=1e-12)
    assert math.isclose(out_inf["terminal_penalized_score"], 6.0 + 0.1, abs_tol=1e-12)

    # Case 3: Ties, worse feasible points, and [0, 1] utility clipping (f > f_ref -> 0, f < f_good -> 1)
    f_tie = np.array([8.0, 3.0, 3.0, 4.5, -2.0], dtype=np.float64)
    G_tie = np.full((5, 2), -0.1, dtype=np.float64)
    # c=1: f=8>6 -> u=0; c=2: f=3 -> u=0.5 (c in [2,3]=0.5); c=3: tie f=3 -> u=0.5 ([3,4]=0.5);
    # c=4: worse f=4.5 -> u=0.5 ([4,5]=0.5); c=5: f=-2<0 -> clipped u=1.0 ([5,6]=1.0). Area = 2.5 / 6.0
    out_tie = compute_cost_integrated_utility(f_tie, G_tie, [], budget_B=6.0, f_ref=6.0, f_good=0.0)
    assert math.isclose(out_tie["A"], 2.5 / 6.0, abs_tol=1e-12)
    assert math.isclose(out_tie["cost_to_first_feas_censored"], 1.0, abs_tol=1e-12)
    assert math.isclose(out_tie["terminal_utility"], 1.0, abs_tol=1e-12)
    assert math.isclose(out_tie["terminal_penalized_score"], -2.0, abs_tol=1e-12)

    # Case 4: Exact-budget jump (first feasible arrives at c == B -> A == 0, terminal_feasible == True, terminal_u == 1)
    f_end = np.array([1.0, 1.0, 0.0], dtype=np.float64)
    G_end = np.array([[0.5, 0.0], [0.2, 0.0], [-0.1, -0.1]], dtype=np.float64)
    out_end = compute_cost_integrated_utility(f_end, G_end, [], budget_B=3.0, f_ref=6.0, f_good=0.0)
    assert out_end["A"] == 0.0
    assert out_end["terminal_feasible"] is True
    assert math.isclose(out_end["terminal_utility"], 1.0, abs_tol=1e-12)
    assert math.isclose(out_end["cost_to_first_feas_censored"], 3.0, abs_tol=1e-12)

    # Case 5: Over-budget & out-of-range after_hf_call strictly rejected
    with pytest.raises(ValueError, match="exceeds"):
        compute_cost_integrated_utility(
            np.zeros(5), -np.ones((5, 2)), [{"after_hf_call": 0, "n_low": 100, "cost_added": 2.0}], budget_B=6.0, f_ref=6.0, f_good=0.0
        )
    with pytest.raises(ValueError, match="Invalid purchase event"):
        compute_cost_integrated_utility(
            np.zeros(2), -np.ones((2, 2)), [{"after_hf_call": 9, "n_low": 100, "cost_added": 1.0}], budget_B=10.0, f_ref=6.0, f_good=0.0
        )


def _make_synthetic_arm(
    arm_name: str,
    spec: Dict[str, Any],
    seed: int,
    *,
    X_init: np.ndarray,
    f_init: np.ndarray,
    G_init: np.ndarray,
    f_post_init: float,
    f_post_hf15: Optional[float] = None,
    commit_s15: bool = False,
    g_post_feasible: bool = True,
    post_infeas_viol: float = 0.2,
    fixed100_pre_var_override: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Construct a paired, chronologically & mathematically valid synthetic Stage P arm receipt."""
    B = int(spec["budget_B"])
    r = int(spec["cost_ratio"])
    exp_cons = list(spec["expensive_con_indices"])
    m_exp = len(exp_cons)
    dim = 60 if spec["domain"] == "StochNet60D_MF" else 50
    n_init = len(X_init)

    if arm_name in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0"):
        evs: List[Dict[str, Any]] = []
        n_hi = B
        pv_fn = lambda t: 0
        sha100 = None
        sha_final = None
    elif arm_name in ("Layer0-Gated-CK-SAASobj", "PreqBank-Fixed600", "PreqBank-AmbientOnly600"):
        evs = [{"after_hf_call": 0, "start_idx": 0, "end_idx": 600, "n_low": 600, "cost_added": 600.0 / r}]
        n_hi = int(math.floor(B - 600.0 / r))
        pv_fn = lambda t: 600
        sha100 = None
        sha_final = hash_array(np.array([seed, 600]))
    elif arm_name == "PreqBank-Fixed100":
        evs = [{"after_hf_call": 0, "start_idx": 0, "end_idx": 100, "n_low": 100, "cost_added": 100.0 / r}]
        n_hi = int(math.floor(B - 100.0 / r))
        pv_fn = lambda t: 100
        sha100 = hash_array(np.array([seed, 100]))
        sha_final = sha100
    else:  # PreqBank-Adaptive100to600
        sha100 = hash_array(np.array([seed, 100]))
        if commit_s15:
            evs = [
                {"after_hf_call": 0, "start_idx": 0, "end_idx": 100, "n_low": 100, "cost_added": 100.0 / r},
                {"after_hf_call": HF15_CHECKPOINT, "start_idx": 100, "end_idx": 600, "n_low": 500, "cost_added": 500.0 / r},
            ]
            n_hi = int(math.floor(B - 600.0 / r))
            pv_fn = lambda t: 100 if t < HF15_CHECKPOINT else 600
            sha_final = hash_array(np.array([seed, 600]))
        else:
            evs = [{"after_hf_call": 0, "start_idx": 0, "end_idx": 100, "n_low": 100, "cost_added": 100.0 / r}]
            n_hi = int(math.floor(B - 100.0 / r))
            pv_fn = lambda t: 100
            sha_final = sha100

    X_hi = np.full((n_hi, dim), 0.5, dtype=np.float64)
    X_hi[:n_init] = X_init
    f_hi = np.full(n_hi, float(f_post_init), dtype=np.float64)
    f_hi[:n_init] = f_init
    if f_post_hf15 is not None and n_hi > HF15_CHECKPOINT:
        f_hi[HF15_CHECKPOINT:] = float(f_post_hf15)
    G_hi = np.full((n_hi, 4), -0.5, dtype=np.float64) if g_post_feasible else np.full((n_hi, 4), float(post_infeas_viol) / 4.0, dtype=np.float64)
    G_hi[:n_init] = G_init

    u_sum = compute_cost_integrated_utility(
        f_hi, G_hi, evs, budget_B=float(B), f_ref=float(spec["f_ref"]), f_good=float(spec["f_good"])
    )
    wall_by_hf = [0.1 + 0.05 * (k + 1) for k in range(n_hi)]
    wall_total = wall_by_hf[-1] + 0.05

    is_bank = arm_name.startswith("PreqBank-")
    steps: List[Dict[str, Any]] = []
    hf15_rec = None
    tb_sum = None
    exp_names: Tuple[str, ...] = ()
    priors: Tuple[float, ...] = ()
    null_idx: Tuple[int, ...] = ()

    if is_bank:
        if arm_name == "PreqBank-NullFamily0":
            exp_names, priors, null_idx = NULL_FAMILY_EXPERTS, NULL_FAMILY_PRIORS, NULL_FAMILY_NULL_INDICES
        elif arm_name == "PreqBank-AmbientOnly600":
            exp_names, priors, null_idx = AMBIENT_BANK_EXPERTS, AMBIENT_BANK_PRIORS, AMBIENT_BANK_NULL_INDICES
        else:
            exp_names, priors, null_idx = FULL_BANK_EXPERTS, FULL_BANK_PRIORS, FULL_BANK_NULL_INDICES
        k_e = len(exp_names)
        trackers = [PrequentialExpertWeights(exp_names, prior_weights=priors, null_indices=null_idx) for _ in range(m_exp)]
        for t in range(PREQ_BURN_IN, n_hi):
            mu_m = np.full((m_exp, k_e), float(G_hi[t, exp_cons[0]]), dtype=np.float64)
            for j_pos, orig_j in enumerate(exp_cons):
                mu_m[j_pos, :] = float(G_hi[t, orig_j])
            var_m = np.full((m_exp, k_e), 0.25, dtype=np.float64)
            # Keep Adaptive & Fixed100 IDENTICAL on t=8..14 so cross-arm pre-commit equality holds!
            if arm_name in ("PreqBank-Fixed100", "PreqBank-Adaptive100to600") and t < HF15_CHECKPOINT:
                if fixed100_pre_var_override is not None:
                    v_null, v_src = fixed100_pre_var_override
                    var_m[:, 0:2] = v_null
                    var_m[:, 2:4] = v_src
                elif commit_s15:
                    var_m[:, 0:2] = 1.0
                    var_m[:, 2:4] = 0.04
            lp_m = np.zeros((m_exp, k_e), dtype=np.float64)
            wb, wa = [], []
            for j_pos, orig_j in enumerate(exp_cons):
                wb.append(trackers[j_pos].weights.tolist())
                lp_j = student_t_log_predictive_density(
                    np.full(k_e, G_hi[t, orig_j]), mu_m[j_pos], var_m[j_pos], df=PREQ_DF
                )
                w_a, _ = trackers[j_pos].update(lp_j)
                lp_m[j_pos] = lp_j
                wa.append(w_a.tolist())
            pv = int(pv_fn(t))
            obs_ts = float(wall_by_hf[t])
            pred_ts = float(obs_ts - 0.01)
            steps.append(
                {
                    "t": int(t),
                    "hf_call_1based": int(t + 1),
                    "n_train_hf": int(t),
                    "prefix_version": pv,
                    "model_version": f"prefix_{pv}__hf_{int(t)}",
                    "pred_ts_monotonic": pred_ts,
                    "obs_ts_monotonic": obs_ts,
                    "pred_before_obs": True,
                    "mu": mu_m.tolist(),
                    "var_obs": var_m.tolist(),
                    "lp_t5": lp_m.tolist(),
                    "weights_before": wb,
                    "weights_after": wa,
                }
            )
        regrets = [float((-tr.cum_mixture_loglik) - (-tr.cum_null_mixture_loglik)) for tr in trackers]
        bnd = float(math.log(1.0 / trackers[0].null_prior_mass))
        tb_sum = {
            "expert_names": list(exp_names),
            "priors": list(priors),
            "null_indices": list(null_idx),
            "null_prior_mass": float(trackers[0].null_prior_mass),
            "per_con_bound_null_mix": bnd,
            "per_con_regret_vs_null_mix": regrets,
            "sum_regret_vs_null_mix": float(sum(regrets)),
            "sum_bound_null_mix": float(m_exp * bnd),
            "all_hold": all(reg <= bnd + 1e-9 for reg in regrets),
            "final_weights": [tr.weights.tolist() for tr in trackers],
            "final_non_null_mass": [float(tr.non_null_mass) for tr in trackers],
        }
        if arm_name == "PreqBank-Adaptive100to600":
            s15_v, pcd = compute_hf15_s15_from_receipts(steps, exp_names, m_exp)
            hf15_rec = {
                "checkpoint_hf_call": HF15_CHECKPOINT,
                "S15": s15_v,
                "threshold": 1.0,
                "committed": bool(s15_v >= 1.0),
                "per_con_dll": pcd,
                "post_commit_reset": False,
            }

    return {
        "arm_name": arm_name,
        "domain": spec["domain"],
        "regime": spec["regime"],
        "seed": int(seed),
        "budget_B": int(B),
        "cost_ratio": int(r),
        "f_ref": float(spec["f_ref"]),
        "f_good": float(spec["f_good"]),
        "expensive_con_indices": exp_cons,
        "has_cheap_g3": bool(spec["has_cheap_g3"]),
        "n_init": int(n_init),
        "n_cand": 600,
        "corridor_gradients": False,
        "wall_sec_total": float(wall_total),
        "wall_sec_lowfi_fit": 0.05 if evs else 0.0,
        "wall_sec_by_hf_step": wall_by_hf,
        "lowfi_x_sha": sha_final,
        "lowfi_g_exp_sha": sha_final,
        "lowfi_x_sha_prefix100": sha100,
        "lowfi_g_exp_sha_prefix100": sha100,
        "utility_summary": u_sum,
        "hf15_purchase_record": hf15_rec,
        "theorem_b_summary": tb_sum,
        "raw_receipt": {
            "X_hi": X_hi.tolist(),
            "f_hi": f_hi.tolist(),
            "G_hi": G_hi.tolist(),
            "purchase_events": evs,
            "preq_expert_names": list(exp_names),
            "preq_priors": list(priors),
            "preq_null_indices": list(null_idx),
            "preq_step_receipts": steps,
        },
    }


def _write_synthetic_cohort(
    tmp_path: Path,
    *,
    adaptive_r1_post15_f: float = 10.0,
    n_r3_commits: int = 0,
    ring_r3_adaptive_f: Optional[float] = None,
    ring_r3_saas_f: Optional[float] = None,
    ring_r3_infeas_adaptive_viol: Optional[float] = None,
    ring_r3_infeas_saas_viol: Optional[float] = None,
    sn_r1_fixed100_f: float = 75.0,
    sn_r1_saas_f: float = 95.0,
    fixed100_pre_var_override: Optional[Tuple[float, float]] = None,
    sn_r1_commit_flag: bool = True,
) -> Tuple[Path, Path]:
    """Write a complete 80-shard paired synthetic cohort obeying every cross-arm & Sobol invariant."""
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    run_id = "test_run"
    manifest = build_stage_p_manifest(run_id, repo_root=ROOT)
    m_path = tmp_path / "approved_stage_p_manifest.json"
    m_path.write_text(json.dumps(manifest), encoding="utf-8")

    for dom, reg in STAGE_P_CELLS:
        spec = STAGE_P_CELL_SPECS[(dom, reg)]
        dim = 60 if dom == "StochNet60D_MF" else 50
        is_sn_r1 = dom == "StochNet60D_MF" and reg == "R1_LowRep4"
        is_rg_r3 = dom == "RotatedRing50D" and reg == "R3_Garbage"
        is_r3 = "R3" in reg
        for seed_pos, s in enumerate(STAGE_P_SEEDS):
            X_init = _sobol_sample(dim, 10, int(s) * 23 + 2)
            # Identical infeasible initial 10 observations across ALL 7 arms so post-init trajectories cleanly isolate gates!
            f_init = np.full(10, float(spec["f_ref"]) * 0.9, dtype=np.float64)
            G_init = np.full((10, 4), 0.5, dtype=np.float64)
            arms = {}
            for arm_name in STAGE_P_ARMS:
                if is_sn_r1:
                    f_map = {
                        "SAAS-MAP-SCBO": sn_r1_saas_f,
                        "PreqBank-NullFamily0": sn_r1_saas_f - 1.0,
                        "Layer0-Gated-CK-SAASobj": sn_r1_saas_f - 2.0,
                        "PreqBank-Fixed100": sn_r1_fixed100_f,
                        "PreqBank-Fixed600": 25.0,
                        "PreqBank-AmbientOnly600": 45.0,
                        "PreqBank-Adaptive100to600": sn_r1_fixed100_f,
                    }
                    post15 = adaptive_r1_post15_f if (arm_name == "PreqBank-Adaptive100to600" and sn_r1_commit_flag) else None
                    arms[arm_name] = _make_synthetic_arm(
                        arm_name,
                        spec,
                        s,
                        X_init=X_init,
                        f_init=f_init,
                        G_init=G_init,
                        f_post_init=f_map[arm_name],
                        f_post_hf15=post15,
                        commit_s15=sn_r1_commit_flag,
                        fixed100_pre_var_override=fixed100_pre_var_override,
                    )
                elif is_rg_r3:
                    commit_here = seed_pos < n_r3_commits
                    if ring_r3_infeas_adaptive_viol is not None and ring_r3_infeas_saas_viol is not None:
                        viol_v = ring_r3_infeas_adaptive_viol if arm_name in ("PreqBank-Fixed100", "PreqBank-Adaptive100to600") else ring_r3_infeas_saas_viol
                        arms[arm_name] = _make_synthetic_arm(
                            arm_name,
                            spec,
                            s,
                            X_init=X_init,
                            f_init=f_init,
                            G_init=G_init,
                            f_post_init=3.0,
                            commit_s15=commit_here,
                            g_post_feasible=False,
                            post_infeas_viol=viol_v,
                        )
                    else:
                        base_f = 2.0
                        if arm_name in ("PreqBank-Fixed100", "PreqBank-Adaptive100to600") and ring_r3_adaptive_f is not None:
                            fv = ring_r3_adaptive_f
                        elif arm_name in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0") and ring_r3_saas_f is not None:
                            fv = ring_r3_saas_f
                        else:
                            fv = base_f
                        arms[arm_name] = _make_synthetic_arm(
                            arm_name,
                            spec,
                            s,
                            X_init=X_init,
                            f_init=f_init,
                            G_init=G_init,
                            f_post_init=fv,
                            commit_s15=commit_here,
                        )
                elif is_r3:
                    commit_here = seed_pos < n_r3_commits
                    arms[arm_name] = _make_synthetic_arm(
                        arm_name,
                        spec,
                        s,
                        X_init=X_init,
                        f_init=f_init,
                        G_init=G_init,
                        f_post_init=70.0,
                        commit_s15=commit_here,
                    )
                else:
                    arms[arm_name] = _make_synthetic_arm(
                        arm_name,
                        spec,
                        s,
                        X_init=X_init,
                        f_init=f_init,
                        G_init=G_init,
                        f_post_init=1.0,
                        commit_s15=True,
                    )
            shard = {
                "schema_version": STAGE_P_SCHEMA_VERSION,
                "run_id": run_id,
                "domain": dom,
                "regime": reg,
                "seed": int(s),
                "code_sha256": manifest["code_sha256"],
                "spec_sha256": manifest["spec_sha256"],
                "jobs_sha256": manifest["jobs_sha256"],
                "cell_spec": spec,
                "wall_sec_shard": 7.0,
                "arms": arms,
            }
            (shards_dir / f"stage_p__{dom}__{reg}__s{s:02d}.json").write_text(json.dumps(shard), encoding="utf-8")
    return shards_dir, m_path


def test_stopped_pair_rejects_flipped_cheap_constraint_and_forged_fee(tmp_path: Path) -> None:
    shards, manifest = _write_synthetic_cohort(tmp_path, sn_r1_commit_flag=False, sn_r1_fixed100_f=10.0)
    # Isolate each forgery in its own stopped StochNet R1 shard. Refresh all affected caches.
    expected = {}
    for seed in (20, 21):
        path = shards / f"stage_p__StochNet60D_MF__R1_LowRep4__s{seed}.json"
        shard = json.loads(path.read_text())
        adaptive = shard["arms"]["PreqBank-Adaptive100to600"]
        fixed = shard["arms"]["PreqBank-Fixed100"]
        assert adaptive["hf15_purchase_record"]["committed"] is False
        assert adaptive["utility_summary"]["A"] == fixed["utility_summary"]["A"]
        if seed == 20:
            for arm, c3 in ((adaptive, -4e-13), (fixed, 4e-13)):
                for row in arm["raw_receipt"]["G_hi"][10:]:
                    row[3] = c3
            expected[path.name] = ["paired G_hi mismatch", "paired feasibility mismatch",
                                   "reconstructed A mismatch", "reconstructed terminal_penalized_score mismatch"]
        else:
            purchase = adaptive["raw_receipt"]["purchase_events"][0]
            assert purchase["cost_added"] == 2.0
            purchase["cost_added"] = 1.999999999
            expected[path.name] = ["purchase_event cost_added"]
        for arm in (adaptive, fixed):
            raw = arm["raw_receipt"]
            arm["utility_summary"] = compute_cost_integrated_utility(
                raw["f_hi"], raw["G_hi"], raw["purchase_events"], budget_B=52.0, f_ref=120.0, f_good=0.0,
            )
        assert adaptive["utility_summary"]["A"] > fixed["utility_summary"]["A"]
        path.write_text(json.dumps(shard))
    result = aggregate_stage_p(shards, manifest)
    assert result["verdict"] == "INVALID_COHORT"
    assert result["n_shards_loaded"] == 80
    for filename, messages in expected.items():
        for message in messages:
            assert any(filename in v and message in v for v in result["violations"]), (filename, message)


def test_aggregate_rejects_each_contradictory_receipt(tmp_path: Path) -> None:
    shards, manifest = _write_synthetic_cohort(tmp_path)
    adaptive = "PreqBank-Adaptive100to600"
    # One altered field per independent shard, with a distinct expected diagnostic for each.
    forgeries = [
        (adaptive, ("utility_summary", "terminal_best_feas"), -1234.0, "terminal_best_feas"),
        (adaptive, ("hf15_purchase_record", "checkpoint_hf_call"), 14, "checkpoint_hf_call"),
        (adaptive, ("hf15_purchase_record", "threshold"), 1.0000000001, "threshold"),
        (adaptive, ("hf15_purchase_record", "per_con_dll", 0), 100.0, "per_con_dll"),
        (adaptive, ("hf15_purchase_record", "S15"), -5.0, "cached S15"),
        (adaptive, ("hf15_purchase_record", "committed"), None, "cached committed"),
        (adaptive, ("hf15_purchase_record", "post_commit_reset"), True, "post_commit_reset"),
        (adaptive, ("raw_receipt", "preq_expert_names"), None, "preq_expert_names"),
        (adaptive, ("raw_receipt", "preq_null_indices"), None, "preq_null_indices"),
        ("SAAS-MAP-SCBO", ("raw_receipt", "preq_expert_names"), None, "preq_expert_names"),
        (adaptive, ("expensive_con_indices", 0), False, "expensive_con_indices"),
        (adaptive, ("raw_receipt", "G_hi", 12, 0), "-0.5", "expected a JSON array of numbers"),
        (adaptive, ("raw_receipt", "preq_step_receipts", 0, "weights_before", 0, 0), False, "expected a JSON array of numbers"),
        (adaptive, ("raw_receipt", "preq_step_receipts", 0, "pred_ts_monotonic"), 0.0, "non-causal timing at t=8"),
        (adaptive, ("raw_receipt", "preq_step_receipts", 2, "pred_ts_monotonic"), 0.0, "non-causal timing at t=10"),
        ("PreqBank-Fixed600", ("lowfi_x_sha",), None, "lowfi_x_sha"),
        ("PreqBank-Fixed600", ("lowfi_g_exp_sha",), "", "lowfi_g_exp_sha"),
        (adaptive, ("lowfi_x_sha_prefix100",), None, "lowfi_x_sha_prefix100"),
        ("PreqBank-Fixed100", ("lowfi_g_exp_sha_prefix100",), "", "lowfi_g_exp_sha_prefix100"),
        ("SAAS-MAP-SCBO", ("lowfi_x_sha",), "abc", "lowfi_x_sha must be null"),
        ("PreqBank-NullFamily0", ("lowfi_g_exp_sha",), "abc", "lowfi_g_exp_sha must be null"),
        ("PreqBank-AmbientOnly600", ("lowfi_g_exp_sha_prefix100",), "abc", "lowfi_g_exp_sha_prefix100 must be null"),
    ]
    for field, suffix, value in (
        ("expert_names", (0,), "forged"), ("priors", (0,), 0.3),
        ("null_indices", (0,), False), ("null_prior_mass", (), 0.7),
        ("per_con_bound_null_mix", (), 1.0), ("per_con_regret_vs_null_mix", (0,), 100.0),
        ("sum_regret_vs_null_mix", (), 100.0), ("sum_bound_null_mix", (), 100.0),
        ("all_hold", (), False), ("final_weights", (0, 0), 1.1), ("final_non_null_mass", (0,), -0.1),
    ):
        forgeries.append((adaptive, ("theorem_b_summary", field, *suffix), value, f"theorem_b_summary {field} mismatch"))
    expected = []
    for path, (arm, keys, forged, message) in zip(sorted(shards.glob("*.json")), forgeries):
        shard = json.loads(path.read_text())
        target = shard["arms"][arm]
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = forged
        path.write_text(json.dumps(shard))
        expected.append((path.name, message))

    result = aggregate_stage_p(shards, manifest)
    assert result["verdict"] == "INVALID_COHORT" and result["n_shards_loaded"] == 80
    assert len(expected) == len(forgeries)
    for filename, message in expected:
        assert any(filename in v and message in v for v in result["violations"]), (filename, message)


def test_08_aggregator_pass_kill_exact_gate_boundaries_and_forgery_rejection(tmp_path: Path) -> None:
    """Checks #1, #2, #3, #10, #11 + P0-1/2/4 + P1-1/4: Frozen 100k bootstrap, exact gate boundaries & forgery rejection."""
    # 1. Clean passing cohort -> STAGE_P_PASS_PROMOTE_PHASE1 with frozen 100,000 bootstrap & full summaries
    sd_ok, mp_ok = _write_synthetic_cohort(tmp_path / "pass_case")
    res_ok = aggregate_stage_p(sd_ok, mp_ok, verify_live_digests=True, n_bootstrap=BOOTSTRAP_N_RESAMPLES)
    assert res_ok["verdict"] == "STAGE_P_PASS_PROMOTE_PHASE1"
    assert res_ok["cohort_complete"] is True
    assert res_ok["all_theorem_b_inequalities_hold"] is True
    assert res_ok["run_id"] == "test_run"
    assert res_ok["bootstrap"]["n_resamples"] == BOOTSTRAP_N_RESAMPLES
    sn_ad = res_ok["cells"]["StochNet60D_MF/R1_LowRep4"]["arms"]["PreqBank-Adaptive100to600"]
    assert "mean_low_cost" in sn_ad and "wall_sec_lowfi_fit_mean" in sn_ad
    assert "prefix_wall_sec_hf15_mean" in sn_ad and len(sn_ad["prefix_wall_sec_by_hf_step_mean"]) == 40

    # 2. Release controls: disabled live digests or non-frozen bootstrap MUST return INVALID_COHORT (never PASS!)
    assert aggregate_stage_p(sd_ok, mp_ok, verify_live_digests=False)["verdict"] == "INVALID_COHORT"
    assert aggregate_stage_p(sd_ok, mp_ok, verify_live_digests=True, n_bootstrap=2000)["verdict"] == "INVALID_COHORT"

    # 3. Exact Gate Boundaries:
    # 3a. G4 exact boundary: 2/20 R3 commits -> mean_low = (2*600 + 18*100)/20 = 150.0 (passes <= 150); 3/20 -> 175.0 (FAILS!)
    sd_g4_ok, mp_g4_ok = _write_synthetic_cohort(tmp_path / "g4_exact_150", n_r3_commits=2)
    res_g4_ok = aggregate_stage_p(sd_g4_ok, mp_g4_ok)
    assert res_g4_ok["promotion_gates"]["G4_purchase_R3_expenditure"]["pass"] is True
    sd_g4_fail, mp_g4_fail = _write_synthetic_cohort(tmp_path / "g4_fail_175", n_r3_commits=3)
    res_g4_fail = aggregate_stage_p(sd_g4_fail, mp_g4_fail)
    assert res_g4_fail["verdict"] == "STAGE_P_KILL_OR_INCONCLUSIVE"
    assert res_g4_fail["promotion_gates"]["G4_purchase_R3_expenditure"]["pass"] is False

    # 3b. G3 strict > 0 boundary: Adaptive stopped on StochNet R1 -> Adaptive - Fixed100 == 0.0 -> MUST FAIL strict > 0!
    sd_g3_tie, mp_g3_tie = _write_synthetic_cohort(tmp_path / "g3_exact_zero", sn_r1_commit_flag=False)
    res_g3_tie = aggregate_stage_p(sd_g3_tie, mp_g3_tie)
    assert res_g3_tie["verdict"] == "STAGE_P_KILL_OR_INCONCLUSIVE"
    assert res_g3_tie["promotion_gates"]["G3_purchase_useful_stochnet_r1"]["checks"]["vs_Fixed100_lcb_gt_0"] is False

    # 3c. G5 strict > -0.45 boundary on archived `f_ref + min_viol` penalty:
    #     Ring R3 infeasible: SAAS viol=0.20 (pen=6.20), Adaptive viol=0.65 (pen=6.65) -> baseline - adaptive == -0.45 EXACTLY -> MUST FAIL strict > -0.45!
    sd_g5_eq, mp_g5_eq = _write_synthetic_cohort(
        tmp_path / "g5_exact_boundary",
        ring_r3_infeas_saas_viol=0.20,
        ring_r3_infeas_adaptive_viol=0.65,
    )
    res_g5_eq = aggregate_stage_p(sd_g5_eq, mp_g5_eq)
    assert res_g5_eq["verdict"] == "STAGE_P_KILL_OR_INCONCLUSIVE"
    assert res_g5_eq["promotion_gates"]["G5_terminal_penalized_safeguard"]["pass"] is False

    # 3d. G2 strict > -0.03 boundary on Ring R3 (step-sum exact IEEE-754 float64 <= -0.03):
    #     Adaptive (pre-HF1 cost 1.0, feasible at HF11 -> c=12, active [12, 46] len 34) vs SAAS (feasible at HF11 -> c=11, active [11, 46] len 35).
    f_ad_exact_g2 = 6.0 * (1.0 - (17.5 - 0.03 * 46.0) / 34.0)
    f_saas_probe = np.concatenate([np.full(10, 5.4), np.full(36, 3.0)])
    G_saas_probe = np.vstack([np.full((10, 4), 0.5), np.full((36, 4), -0.5)])
    A_saas_probe = compute_cost_integrated_utility(f_saas_probe, G_saas_probe, [], budget_B=46.0, f_ref=6.0, f_good=0.0)["A"]
    ev_100_probe = [{"after_hf_call": 0, "start_idx": 0, "end_idx": 100, "n_low": 100, "cost_added": 1.0}]
    while True:
        f_ad_probe = np.concatenate([np.full(10, 5.4), np.full(35, f_ad_exact_g2)])
        G_ad_probe = np.vstack([np.full((10, 4), 0.5), np.full((35, 4), -0.5)])
        A_ad_probe = compute_cost_integrated_utility(f_ad_probe, G_ad_probe, ev_100_probe, budget_B=46.0, f_ref=6.0, f_good=0.0)["A"]
        if (A_ad_probe - A_saas_probe) <= -0.03:
            break
        f_ad_exact_g2 = math.nextafter(f_ad_exact_g2, 10.0)
    sd_g2_eq, mp_g2_eq = _write_synthetic_cohort(
        tmp_path / "g2_exact_boundary",
        ring_r3_saas_f=3.0,
        ring_r3_adaptive_f=f_ad_exact_g2,
    )
    res_g2_eq = aggregate_stage_p(sd_g2_eq, mp_g2_eq)
    g2_lcb = res_g2_eq["cells"]["RotatedRing50D/R3_Garbage"]["paired_contrasts_A"]["PreqBank-Adaptive100to600_minus_SAAS-MAP-SCBO"]["ci95_low"]
    assert math.isclose(g2_lcb, -0.03, abs_tol=1e-14) and g2_lcb <= -0.03
    assert res_g2_eq["verdict"] == "STAGE_P_KILL_OR_INCONCLUSIVE"
    assert res_g2_eq["promotion_gates"]["G2_R3_noninferiority"]["pass"] is False

    # 3e. Also check G2 PASSES just above -0.03 (1e-6 above threshold)
    sd_g2_ok, mp_g2_ok = _write_synthetic_cohort(
        tmp_path / "g2_just_above",
        ring_r3_saas_f=3.0,
        ring_r3_adaptive_f=f_ad_exact_g2 - 1e-4,
    )
    assert aggregate_stage_p(sd_g2_ok, mp_g2_ok)["promotion_gates"]["G2_R3_noninferiority"]["pass"] is True

    # 4. Tampering, Forgery & Malformed JSON attacks MUST ALL yield INVALID_COHORT (never raise!)
    target_fp = sd_ok / "stage_p__StochNet60D_MF__R1_LowRep4__s20.json"
    orig_txt = target_fp.read_text(encoding="utf-8")

    # 4a. Forged cached utility A
    forged = json.loads(orig_txt)
    forged["arms"]["PreqBank-Adaptive100to600"]["utility_summary"]["A"] = 0.9999
    target_fp.write_text(json.dumps(forged), encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # 4b. P0-2 reproduced attack: 1e-9 edit to submitted lp_t5 flipping S15 from <1.0 to >=1.0!
    #     Build a cohort where Adaptive & Fixed100 have exact true S15 = 1.0 - 5e-10 (stopped!), then forge lp_t5 += 1e-9 on one step!
    #     For StochNet (m_exp=3, 7 steps=21 terms), d(lp)/step = 0.5*log(v_null/v_src) when mu==y -> set 21 * 0.5 * log(v_null/v_src) = 1.0 - 5e-10!
    v_src_b = 0.25
    v_null_b = v_src_b * math.exp(2.0 * (1.0 - 5e-10) / 21.0)
    sd_b, mp_b = _write_synthetic_cohort(
        tmp_path / "s15_boundary_attack",
        sn_r1_commit_flag=False,
        fixed100_pre_var_override=(v_null_b, v_src_b),
    )
    fp_b = sd_b / "stage_p__StochNet60D_MF__R1_LowRep4__s20.json"
    obj_b = json.loads(fp_b.read_text(encoding="utf-8"))
    # True freshly recomputed S15 is 1.0 - 5e-10 < 1.0; inject tiny +1e-9 shift into submitted lp_t5[0][2] (Ridge)
    obj_b["arms"]["PreqBank-Adaptive100to600"]["raw_receipt"]["preq_step_receipts"][0]["lp_t5"][0][2] += 1e-9
    fp_b.write_text(json.dumps(obj_b), encoding="utf-8")
    res_b = aggregate_stage_p(sd_b, mp_b)
    assert res_b["verdict"] == "INVALID_COHORT"

    # 4c. P0-1: Forged cross-arm initial f_hi[0] mismatch (different objectives at same initial point!)
    forged = json.loads(orig_txt)
    forged["arms"]["SAAS-MAP-SCBO"]["raw_receipt"]["f_hi"][0] += 1.0
    target_fp.write_text(json.dumps(forged), encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # 4d. P0-1: Forged X_hi[:10] deviating from frozen Sobol initial design (even if identical across all 7 arms!)
    forged = json.loads(orig_txt)
    for an in STAGE_P_ARMS:
        forged["arms"][an]["raw_receipt"]["X_hi"][0][0] = 0.123456
    target_fp.write_text(json.dumps(forged), encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # 4e. P0-1: Forged Adaptive != Fixed100 pre-commit X_hi[12]
    forged = json.loads(orig_txt)
    forged["arms"]["PreqBank-Adaptive100to600"]["raw_receipt"]["X_hi"][12][0] = 0.99
    target_fp.write_text(json.dumps(forged), encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # 4f. P0-1: Wrong purchase_events start_idx/end_idx bounds
    forged = json.loads(orig_txt)
    forged["arms"]["PreqBank-Fixed100"]["raw_receipt"]["purchase_events"][0]["start_idx"] = 50
    forged["arms"]["PreqBank-Fixed100"]["raw_receipt"]["purchase_events"][0]["end_idx"] = 150
    target_fp.write_text(json.dumps(forged), encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # 4g. P0-1: Non-finite field in wall_sec_shard
    forged = json.loads(orig_txt)
    forged["wall_sec_shard"] = float("nan")
    target_fp.write_text(json.dumps(forged), encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # 4h. P0-4: Wrong run_id in shard
    forged = json.loads(orig_txt)
    forged["run_id"] = "other_run"
    target_fp.write_text(json.dumps(forged), encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # 4i. P1-1: JSON array shard MUST return INVALID_COHORT (never raise AttributeError!)
    target_fp.write_text("[1, 2, 3]", encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # 4j. P1-1: Duplicate JSON keys in shard MUST return INVALID_COHORT!
    target_fp.write_text('{"schema_version": 1, "schema_version": 1}', encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # Restore valid shard and test manifest-level P1-1 attacks (duplicate cells & duplicate JSON keys)
    target_fp.write_text(orig_txt, encoding="utf-8")
    orig_m_txt = mp_ok.read_text(encoding="utf-8")
    m_dup_cells = json.loads(orig_m_txt)
    m_dup_cells["cells"][1] = dict(m_dup_cells["cells"][0])
    mp_ok.write_text(json.dumps(m_dup_cells), encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    mp_ok.write_text('{"manifest_schema_version": 1, "manifest_schema_version": 1}', encoding="utf-8")
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"

    # 4k. Missing shard (79/80)
    mp_ok.write_text(orig_m_txt, encoding="utf-8")
    target_fp.unlink()
    assert aggregate_stage_p(sd_ok, mp_ok)["verdict"] == "INVALID_COHORT"


def test_09_exclusive_non_overwrite_shard_summary_and_dispatch_cli_controls(tmp_path: Path) -> None:
    """P0-4 & P1-4: Refuses overwriting completed shards or one-shot summary; dispatch has no --use-total-cores."""
    out_dir = tmp_path / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = out_dir / "stage_p__RotatedRing50D__R1_Aligned__s20.json"
    sentinel = '{"completed": true}'
    existing.write_text(sentinel, encoding="utf-8")

    # _exec_shard MUST refuse to overwrite an already-completed shard and leave sentinel untouched!
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        _exec_shard(("RotatedRing50D", "R1_Aligned", 20, str(out_dir), "r1", "a" * 64, "b" * 64, "c" * 64))
    assert existing.read_text(encoding="utf-8") == sentinel

    # _write_json_exclusive MUST refuse repeat summary write!
    summary_p = tmp_path / "stage_p_pilot_summary.json"
    _write_json_exclusive(summary_p, '{"verdict": "DONE"}')
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        _write_json_exclusive(summary_p, '{"verdict": "OVERWRITTEN"}')
    assert summary_p.read_text(encoding="utf-8") == '{"verdict": "DONE"}'

    # dispatch_stage_p_cluster.py MUST NOT accept --use-total-cores!
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.dispatch_stage_p_cluster", "submit", "--dry-run", "--use-total-cores"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0 and "unrecognized arguments" in (proc.stderr or "")


@pytest.mark.parametrize("malformed_field", ["seeds", "cells", "cell_indices"])
def test_malformed_manifest_elements_return_invalid_cohort(tmp_path: Path, malformed_field: str) -> None:
    manifest = build_stage_p_manifest("test_run")
    if malformed_field == "seeds":
        manifest["seeds"][0] = []
    elif malformed_field == "cells":
        manifest["cells"][0]["domain"] = []
    else:
        manifest["cells"][0]["expensive_con_indices"][0] = False
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = aggregate_stage_p(tmp_path, path)
    assert result["verdict"] == "INVALID_COHORT"
    expected = "seeds" if malformed_field == "seeds" else "cells"
    assert any(expected in error for error in result["violations"])


def test_worker_verifies_full_manifest_and_staged_identity_before_any_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from experiments import run_stage_p_pilot as runner

    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    manifest_path = run_dir / "approved_stage_p_manifest.json"
    jobs_path = run_dir / "jobs.jsonl"
    jobs = runner.build_stage_p_jobs_payload()
    jobs_path.write_bytes(jobs.encode("utf-8"))
    approved = build_stage_p_manifest(run_dir.name)
    calls = []

    def mock_shard(payload):
        calls.append(payload)
        return "mock worker"

    monkeypatch.setattr(runner, "_exec_shard", mock_shard)
    monkeypatch.setattr(sys, "argv", [
        "runner", "run-range", "--manifest", str(manifest_path), "--jobs-file", str(jobs_path),
        "--start", "0", "--end", "1", "--out-dir", str(run_dir / "shards"),
    ])
    for field, bad in [
        ("manifest_schema_version", 999), ("cells", []), ("run_id", "../bad"),
        ("run_id", "another_valid_id"), ("hf15_commit_threshold", 1.0 + 1e-12),
    ]:
        manifest_path.write_text(json.dumps({**approved, field: bad}), encoding="utf-8")
        with pytest.raises(RuntimeError, match=field):
            runner.main()
        assert calls == []

    manifest_path.write_text(json.dumps(approved), encoding="utf-8")
    jobs_path.write_bytes(jobs.replace("\n", "\r\n").encode("utf-8"))
    with pytest.raises(RuntimeError, match="jobs file digest"):
        runner.main()
    assert calls == []

    jobs_path.write_bytes(jobs.encode("utf-8"))
    runner.main()
    assert len(calls) == 1 and calls[0][4] == run_dir.name


def test_code_digest_covers_imported_project_modules() -> None:
    assert {
        "src/__init__.py", "src/models/__init__.py", "src/optimizers/__init__.py",
        "src/benchmarks/__init__.py", "src/benchmarks/base.py", "src/benchmarks/nonpoly_50d.py",
        "src/benchmarks/rover_56d_mf.py", "src/benchmarks/stochnet_60d_mf.py",
        "src/models/gp_core.py", "src/models/l15_stalactite.py", "src/models/prequential_bank.py",
        "src/optimizers/arms.py", "src/optimizers/stage_p_arms.py",
        "experiments/run_stage_p_pilot.py", "experiments/dispatch_stage_p_cluster.py",
        "experiments/dispatch_phase0_cluster.py", "experiments/run_phase0_kill_gate.py",
    } <= set(STAGE_P_CODE_FILES)


def test_final_hardenings_exact_preq_pairing_provenance_and_summary_overflow(tmp_path: Path) -> None:
    """Audit-3 hardenings: exact preq pairing, prefix600/n_cand provenance, and 1e308 summary overflow -> INVALID_COHORT."""
    sd, mp = _write_synthetic_cohort(tmp_path / "harden")
    target = sd / "stage_p__StochNet60D_MF__R1_LowRep4__s20.json"
    orig = target.read_text(encoding="utf-8")

    # 1. Tiny 1e-12 divergence in Adaptive vs Fixed100 pre-commit var_obs/lp_t5 -> INVALID_COHORT
    obj = json.loads(orig)
    ad_step0 = obj["arms"]["PreqBank-Adaptive100to600"]["raw_receipt"]["preq_step_receipts"][0]
    ad_step0["var_obs"][0][2] += 1e-12
    target.write_text(json.dumps(obj), encoding="utf-8")
    res = aggregate_stage_p(sd, mp)
    assert res["verdict"] == "INVALID_COHORT"

    # 2. Mismatched paid-prefix600 digest between committed Adaptive and Fixed600 -> INVALID_COHORT
    obj = json.loads(orig)
    obj["arms"]["PreqBank-Adaptive100to600"]["lowfi_x_sha"] = "deadbeef00000000"
    target.write_text(json.dumps(obj), encoding="utf-8")
    res = aggregate_stage_p(sd, mp)
    assert res["verdict"] == "INVALID_COHORT" and any("prefix600" in v for v in res["violations"])

    # 3. Contradictory n_cand=1 against frozen 600 -> INVALID_COHORT
    obj = json.loads(orig)
    obj["arms"]["PreqBank-Adaptive100to600"]["n_cand"] = 1
    target.write_text(json.dumps(obj), encoding="utf-8")
    res = aggregate_stage_p(sd, mp)
    assert res["verdict"] == "INVALID_COHORT" and any("n_cand" in v for v in res["violations"])

    # 4. Finite 1e308 timing inputs overflowing mean under -W error -> clean INVALID_COHORT (never raises!)
    target.write_text(orig, encoding="utf-8")
    for s in STAGE_P_SEEDS:
        fp_s = sd / f"stage_p__StochNet60D_MF__R1_LowRep4__s{s:02d}.json"
        ob_s = json.loads(fp_s.read_text(encoding="utf-8"))
        ob_s["arms"]["SAAS-MAP-SCBO"]["wall_sec_total"] = 1e308
        fp_s.write_text(json.dumps(ob_s), encoding="utf-8")
    res_ov = aggregate_stage_p(sd, mp)
    assert res_ov["verdict"] == "INVALID_COHORT" and any("Non-finite aggregate summary" in v for v in res_ov["violations"])
