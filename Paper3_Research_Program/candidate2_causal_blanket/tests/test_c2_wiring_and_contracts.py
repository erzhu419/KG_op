"""Comprehensive Deterministic Wiring & Contract Tests for Candidate 2 (`Safe-CB-FNSCBO`).

Must pass 100% cleanly under `pytest -v -W error`.
"""

from __future__ import annotations

from copy import deepcopy
import inspect
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.integrate import quad

from experiments import dispatch_c2_cluster
from experiments.dispatch_c2_cluster import (
    C2_GIT_BRANCH,
    EXPLICIT_NODES,
    REMOTE_C2_ROOT,
    collect_c2,
    resolve_c2_run_paths,
    stage_and_submit_c2,
)
from experiments.run_c2_qual_probe import (
    C2_ROOT,
    aggregate_c2_qual_probe,
    build_c2_jobs_payload,
    build_c2_manifest,
    compute_jobs_sha256,
    run_c2_shard,
    validate_run_id,
)
from src.benchmarks import (
    C2_CELLS,
    build_c2_benchmark,
    compute_benchmark_calibration_summary,
    sobol_cheap_feasible_points,
    sobol_unit_points,
)
from src.models import (
    BANK_PRIOR_WEIGHTS,
    PrequentialExpertWeights,
    sample_exact_psd,
    student_t_log_predictive_density,
)
from src.optimizers import C2_ARMS, generate_paired_cheap_feasible_init


@pytest.mark.parametrize("domain,regime", C2_CELLS)
def test_phi_reproduces_simulator_scalar_and_batch(domain: str, regime: str) -> None:
    bench = build_c2_benchmark(domain, regime)
    X = sobol_unit_points(bench.dim, 32, seed=101)
    f_b, ge_b, gc_b, Y_b = bench.evaluate_batch(X)
    f_phi_b, ge_phi_b = bench.Phi(X, Y_b)

    assert f_b.shape == (32,)
    assert ge_b.shape == (32, 3)
    assert gc_b.shape == (32, 1)
    assert Y_b.shape == (32, bench.n_nodes)
    assert float(np.max(np.abs(f_b - f_phi_b))) < 1e-12
    assert float(np.max(np.abs(ge_b - ge_phi_b))) < 1e-12

    for idx in (0, 7, 19, 31):
        f_s, ge_s, gc_s, y_s = bench.evaluate(X[idx])
        f_ps, ge_ps = bench.Phi(X[idx], y_s)
        assert abs(f_s - f_ps) < 1e-12
        assert float(np.max(np.abs(ge_s - ge_ps))) < 1e-12
        assert abs(f_s - float(f_b[idx])) < 1e-12
        assert float(np.max(np.abs(ge_s - ge_b[idx]))) < 1e-12
        assert float(np.max(np.abs(gc_s - gc_b[idx]))) < 1e-12


@pytest.mark.parametrize("domain,regime", C2_CELLS)
def test_sobol_2000_calibration_and_spread(domain: str, regime: str) -> None:
    cal = compute_benchmark_calibration_summary(domain, regime, n_sobol=2000, seed=20261205)
    assert 0.02 <= cal["feasible_fraction"] <= 0.35
    assert cal["phi_max_abs_err"] < 1e-12
    assert cal["f_feas_max_sobol"] - cal["f_feas_min"] >= 0.45
    assert cal["f_ref_low"] < cal["f_feas_median"] < cal["f_ref_high"]


@pytest.mark.parametrize("domain,regime", C2_CELLS)
def test_dag_acyclicity_and_expanded_blanket_legality(domain: str, regime: str) -> None:
    bench = build_c2_benchmark(domain, regime)
    spec = bench.graph_spec
    assert len(spec.topo_order) == spec.n_nodes
    assert set(spec.topo_order) == set(range(spec.n_nodes))

    for v in range(spec.n_nodes):
        assert spec.topo_order[spec.topo_pos[v]] == v
        assert set(spec.local_x_idx[v]).issubset(set(spec.expanded_x_idx[v]))
        assert set(spec.local_parent_nodes[v]).issubset(set(spec.expanded_parent_nodes[v]))
        for u in spec.local_parent_nodes[v]:
            assert spec.topo_pos[u] < spec.topo_pos[v]
        for u in spec.expanded_parent_nodes[v]:
            assert spec.topo_pos[u] < spec.topo_pos[v]


@pytest.mark.parametrize("domain", ["SupplyNet60D", "TrafficGrid64D"])
def test_r2_local_noninterference_and_r3_derangement(domain: str) -> None:
    b_r1 = build_c2_benchmark(domain, "R1_ExactGraph")
    b_r2 = build_c2_benchmark(domain, "R2_HiddenSpillover")
    b_r3 = build_c2_benchmark(domain, "R3_ScrambledGraph")

    X = sobol_cheap_feasible_points(b_r1, 128, seed=777)
    f1, ge1, gc1, Y1 = b_r1.evaluate_batch(X)
    _, _, _, Y2 = b_r2.evaluate_batch(X)
    f3, ge3, gc3, Y3 = b_r3.evaluate_batch(X)

    sp2 = b_r2.graph_spec
    assert 3 <= len(sp2.spillover_nodes) <= 4
    assert len(sp2.ambient_spillover_nodes) == 1
    assert len(sp2.expanded_spillover_nodes) in (2, 3)
    assert len(sp2.clean_nodes) in (5, 6)

    # Clean nodes on R2 match R1 identically (< 1e-12), while spillover nodes genuinely change
    for v in sp2.clean_nodes:
        assert float(np.max(np.abs(Y2[:, v] - Y1[:, v]))) < 1e-12
    for v in sp2.spillover_nodes:
        assert float(np.max(np.abs(Y2[:, v] - Y1[:, v]))) > 0.05

    # R3 preserves underlying physics identically while deranging every node's declared local blanket
    assert float(np.max(np.abs(f3 - f1))) < 1e-12
    assert float(np.max(np.abs(ge3 - ge1))) < 1e-12
    assert float(np.max(np.abs(gc3 - gc1))) < 1e-12
    assert float(np.max(np.abs(Y3 - Y1))) < 1e-12
    for v in range(b_r1.n_nodes):
        assert set(b_r3.graph_spec.local_x_idx[v]).isdisjoint(set(b_r1.graph_spec.local_x_idx[v]))
        assert set(b_r3.graph_spec.local_parent_nodes[v]).isdisjoint(
            set(b_r1.graph_spec.local_parent_nodes[v])
        )


def test_sample_exact_psd_and_student_t5_density() -> None:
    rng = np.random.default_rng(42)
    A = rng.standard_normal((6, 3))
    cov_rank_def = A @ A.T  # rank 3 in 6D (exact zero eigenvalues, zero jitter inflation!)
    mu = np.linspace(-1.0, 1.0, 6)
    draws = sample_exact_psd(mu, cov_rank_def, rng, n_samples=2000)
    assert draws.shape == (2000, 6)
    emp_cov = np.cov(draws, rowvar=False)
    assert float(np.max(np.abs(emp_cov - cov_rank_def))) < 0.25

    bad_cov = np.diag([1.0, -0.05, 1.0])
    with pytest.raises(ValueError, match="indefinite"):
        sample_exact_psd(np.zeros(3), bad_cov, rng, n_samples=2)

    # Verify normalized Student-t5 density integrates to 1 and handles extreme |z| = 1e160
    integ, _ = quad(
        lambda y: float(
            np.exp(
                student_t_log_predictive_density(
                    np.array([y]), np.array([0.4]), np.array([0.25]), df=5.0
                )[0]
            )
        ),
        -40.0,
        40.0,
    )
    assert abs(integ - 1.0) < 1e-5
    lp_extreme = student_t_log_predictive_density(
        np.array([1e160]), np.array([0.0]), np.array([1.0]), df=5.0
    )
    assert np.all(np.isfinite(lp_extreme))

    # PrequentialExpertWeights pathwise Theorem B under extreme adversarial log-losses
    pw = PrequentialExpertWeights()
    for step_lp in (
        np.array([-1.2, -3.5, -2.0]),
        np.array([-800.0, -5.0, -12.0]),
        np.array([-2.0, -1.0, -0.4]),
    ):
        pw.update(step_lp)
    assert float(np.min(pw.theorem_b_slacks())) >= -1e-12


def test_paired_fairness_and_theorem_b_on_b18_minirun(tmp_path: Path) -> None:
    shard = run_c2_shard(
        "SupplyNet60D",
        "R2_HiddenSpillover",
        seed=0,
        run_id="test_mini_b18",
        budget_B=18,
        n_init=15,
        t_warm=10,
        n_cand=96,
    )
    assert set(shard["arms"].keys()) == set(C2_ARMS)
    n0 = 15
    expected_X0 = generate_paired_cheap_feasible_init(
        build_c2_benchmark("SupplyNet60D", "R2_HiddenSpillover"), n0, 0
    )

    ref_raw = shard["arms"]["SAAS-MAP-SCBO"]["raw_receipt"]
    f0_ref = np.asarray(ref_raw["f_obs"], dtype=np.float64)[:n0]
    ge0_ref = np.asarray(ref_raw["g_exp_obs"], dtype=np.float64)[:n0]
    gc0_ref = np.asarray(ref_raw["g_cheap_obs"], dtype=np.float64)[:n0]
    Y0_ref = np.asarray(ref_raw["Y_obs"], dtype=np.float64)[:n0]

    for arm_name in C2_ARMS:
        a = shard["arms"][arm_name]
        raw = a["raw_receipt"]
        X_a = np.asarray(raw["X_obs"], dtype=np.float64)
        gc_a = np.asarray(raw["g_cheap_obs"], dtype=np.float64)
        assert X_a.shape == (18, 60)
        assert np.array_equal(X_a[:n0], expected_X0)
        assert np.array_equal(np.asarray(raw["f_obs"], dtype=np.float64)[:n0], f0_ref)
        assert np.array_equal(np.asarray(raw["g_exp_obs"], dtype=np.float64)[:n0], ge0_ref)
        assert np.array_equal(gc_a[:n0], gc0_ref)
        assert np.array_equal(np.asarray(raw["Y_obs"], dtype=np.float64)[:n0], Y0_ref)
        # Every queried point must satisfy cheap algebraic constraint g_cheap(x) <= 0
        assert np.all(gc_a <= 1e-12)

    safe_arm = shard["arms"]["Safe-CB-FNSCBO"]
    assert safe_arm["theorem_b_hold_all_nodes"] is True
    slacks = np.asarray(safe_arm["theorem_b_slack"], dtype=np.float64)
    assert slacks.shape == (10, 3)
    assert float(np.min(slacks)) >= -1e-9
    final_w = np.asarray(safe_arm["per_node_final_weights"], dtype=np.float64)
    assert final_w.shape == (10, 3)
    assert np.allclose(np.sum(final_w, axis=1), 1.0, atol=1e-9)
    assert np.allclose(BANK_PRIOR_WEIGHTS, (0.50, 0.25, 0.25))


def test_dispatcher_dry_run_and_fail_closed_aggregator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert validate_run_id("c2_qual_v1") == "c2_qual_v1"
    for bad_id in ("", "../escape", "bad/slash", "trail\n", "-dashstart"):
        with pytest.raises(ValueError):
            validate_run_id(bad_id)

    paths = resolve_c2_run_paths("c2_qual_v1")
    assert paths["run_dir"].startswith(REMOTE_C2_ROOT + "/")
    assert C2_GIT_BRANCH == "paper3/causal-blanket-fnbo"
    assert EXPLICIT_NODES == "node001,node002,node003,node004,node005,node006"

    # Verify `cd <snap_dir>` precedes `find` inside collect_c2 source
    src_collect = inspect.getsource(collect_c2)
    assert src_collect.index("cd {shlex.quote(paths['snap_dir'])}") < src_collect.index("find {shlex.quote(paths['shards_dir'])}")

    # Verify `--dry-run` is strictly read-only (never touches remote scheduler/SSH)
    monkeypatch.setattr(
        dispatch_c2_cluster,
        "_load_scheduler",
        lambda: (_ for _ in ()).throw(AssertionError("dry-run must not load remote scheduler")),
    )
    captured_cmds = []

    def _fake_run(cmd, **kwargs):
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="DRY_RUN_OK\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    stage_and_submit_c2("c2_qual_v1", dry_run=True)
    assert len(captured_cmds) == 1
    assert "--dry-run" in captured_cmds[0]

    # Test fail-closed aggregator checks: missing shard, bad code_sha256, bad x_init_sha256
    run_id = "unit_agg_check"
    seeds = [0]
    manifest = build_c2_manifest(run_id, repo_root=C2_ROOT, seeds=seeds, budget_B=14, n_init=12, t_warm=9, n_cand=64)
    manifest["jobs_sha256"] = compute_jobs_sha256(build_c2_jobs_payload(seeds))
    mf_path = tmp_path / "approved_c2_manifest.json"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")
    sh_dir = tmp_path / "shards"
    sh_dir.mkdir()

    # 1. Missing shards -> INVALID_COHORT
    res_missing = aggregate_c2_qual_probe(sh_dir, mf_path, repo_root=C2_ROOT)
    assert res_missing["verdict"] == "INVALID_COHORT"
    assert any("Missing" in v for v in res_missing["violations"])

    # Populate synthetic minimal valid shards for all 6 cells (seed=0, B=14, n_init=12, t_warm=9)
    base_shards = {}
    for dom, reg in C2_CELLS:
        sh = run_c2_shard(
            dom,
            reg,
            seed=0,
            run_id=run_id,
            code_sha256=manifest["code_sha256"],
            spec_sha256=manifest["spec_sha256"],
            jobs_sha256=manifest["jobs_sha256"],
            budget_B=14,
            n_init=12,
            t_warm=9,
            n_cand=64,
        )
        base_shards[(dom, reg)] = sh
        (sh_dir / f"{dom}__{reg}__s00.json").write_text(json.dumps(sh), encoding="utf-8")

    res_valid = aggregate_c2_qual_probe(sh_dir, mf_path, repo_root=C2_ROOT)
    assert res_valid["cohort_complete"] is True
    assert res_valid["verdict"] in ("C2_QUAL_PASS_PROMOTE_FULL_PAPER", "C2_QUAL_FAIL_ADVANCE_CANDIDATE_1")

    # 2. Tamper `code_sha256` on one shard -> INVALID_COHORT
    bad_code = deepcopy(base_shards[("SupplyNet60D", "R1_ExactGraph")])
    bad_code["code_sha256"] = "0" * 64
    (sh_dir / "SupplyNet60D__R1_ExactGraph__s00.json").write_text(json.dumps(bad_code), encoding="utf-8")
    res_bad_code = aggregate_c2_qual_probe(sh_dir, mf_path, repo_root=C2_ROOT)
    assert res_bad_code["verdict"] == "INVALID_COHORT"
    assert any("code_sha256" in v for v in res_bad_code["violations"])

    # 3. Tamper `x_init_sha256` on one arm -> INVALID_COHORT
    bad_x = deepcopy(base_shards[("SupplyNet60D", "R1_ExactGraph")])
    bad_x["arms"]["SAAS-MAP-SCBO"]["x_init_sha256"] = "f" * 64
    (sh_dir / "SupplyNet60D__R1_ExactGraph__s00.json").write_text(json.dumps(bad_x), encoding="utf-8")
    res_bad_x = aggregate_c2_qual_probe(sh_dir, mf_path, repo_root=C2_ROOT)
    assert res_bad_x["verdict"] == "INVALID_COHORT"
    assert any("x_init_sha256" in v for v in res_bad_x["violations"])
