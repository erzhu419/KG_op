"""Comprehensive Deterministic Wiring & Contract Tests for Candidate 2 (`Safe-CB-FNSCBO`).

Must pass 100% cleanly under `pytest -v -W error`.
"""

from __future__ import annotations

from copy import deepcopy
import errno
import hashlib
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import quad

from experiments import dispatch_c2_cluster, run_c2_qual_probe
from experiments.dispatch_c2_cluster import (
    C2_GIT_BRANCH,
    EXPLICIT_NODES,
    REMOTE_C2_ROOT,
    collect_c2,
    resolve_c2_run_paths,
    stage_and_submit_c2,
)
from experiments.run_c2_qual_probe import (
    C2_CODE_FILES,
    C2_ROOT,
    _reconstruct_and_verify_shard,
    _write_json_exclusive,
    aggregate_c2_qual_probe,
    build_c2_jobs_payload,
    build_c2_manifest,
    compute_code_sha256,
    compute_jobs_sha256,
    compute_spec_sha256,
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
    PerNodeSafeBlanketBank,
    PrequentialExpertWeights,
    sample_exact_psd,
    student_t_log_predictive_density,
)
from src.optimizers import C2_ARMS, generate_paired_cheap_feasible_init
from src.optimizers.fnbo_arms import compute_trajectory_metrics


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


@pytest.fixture(scope="module")
def b18_shard() -> dict:
    return run_c2_shard(
        "SupplyNet60D",
        "R2_HiddenSpillover",
        seed=0,
        run_id="test_mini_b18",
        budget_B=18,
        n_init=15,
        t_warm=10,
        n_cand=96,
    )


def test_paired_fairness_and_theorem_b_on_b18_minirun(b18_shard: dict) -> None:
    shard = b18_shard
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
    assert float(np.min(slacks)) >= -1e-10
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
    assert src_collect.index("cd {shlex.quote(paths['snap_dir'])};") < src_collect.index("find {shlex.quote(paths['shards_dir'])}")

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
    assert "--use-total-cores" not in captured_cmds[0]

    # Test fail-closed aggregator checks: missing shard, bad code_sha256, bad x_init_sha256
    run_id = "unit_agg_check"
    seeds = [0]
    manifest = build_c2_manifest(run_id, repo_root=C2_ROOT, seeds=seeds, budget_B=14, n_init=12, t_warm=9, n_cand=64)
    manifest["jobs_sha256"] = compute_jobs_sha256(build_c2_jobs_payload(seeds))
    mf_path = tmp_path / "approved_c2_manifest.json"
    mf_path.write_text(json.dumps(manifest), encoding="utf-8")
    sh_dir = tmp_path / "shards"
    sh_dir.mkdir()

    def aggregate_mini() -> dict:
        return aggregate_c2_qual_probe(sh_dir, mf_path, repo_root=C2_ROOT, allow_custom_cohort=True)

    # 1. Missing shards -> INVALID_COHORT
    res_missing = aggregate_mini()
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

    res_default = aggregate_c2_qual_probe(sh_dir, mf_path, repo_root=C2_ROOT)
    assert res_default["verdict"] == "INVALID_COHORT"
    assert any("seeds" in v for v in res_default["violations"])

    res_valid = aggregate_mini()
    assert res_valid["cohort_complete"] is True
    assert res_valid["verdict"] == "TEST_COHORT_NON_QUALIFYING"

    # 2. Tamper `code_sha256` on one shard -> INVALID_COHORT
    bad_code = deepcopy(base_shards[("SupplyNet60D", "R1_ExactGraph")])
    bad_code["code_sha256"] = "0" * 64
    (sh_dir / "SupplyNet60D__R1_ExactGraph__s00.json").write_text(json.dumps(bad_code), encoding="utf-8")
    res_bad_code = aggregate_mini()
    assert res_bad_code["verdict"] == "INVALID_COHORT"
    assert any("code_sha256" in v for v in res_bad_code["violations"])

    # 3. Tamper `x_init_sha256` on one arm -> INVALID_COHORT
    bad_x = deepcopy(base_shards[("SupplyNet60D", "R1_ExactGraph")])
    bad_x["arms"]["SAAS-MAP-SCBO"]["x_init_sha256"] = "f" * 64
    (sh_dir / "SupplyNet60D__R1_ExactGraph__s00.json").write_text(json.dumps(bad_x), encoding="utf-8")
    res_bad_x = aggregate_mini()
    assert res_bad_x["verdict"] == "INVALID_COHORT"
    assert any("x_init_sha256" in v for v in res_bad_x["violations"])


@pytest.mark.parametrize("allow_custom_cohort", [False, True], ids=["frozen", "custom"])
@pytest.mark.parametrize("defect, field", [
    ("duplicate seeds", "seeds"),
    ("duplicate cell", "cells"),
    ("unknown cell", "cells"),
    ("wrong arms", "arms"),
    ("bad jobs digest", "jobs_sha256"),
])
def test_aggregate_always_checks_manifest_integrity(
    tmp_path: Path, defect: str, field: str, allow_custom_cohort: bool
) -> None:
    manifest = build_c2_manifest("unit_manifest")
    if defect == "duplicate seeds":
        manifest["seeds"][-1] = manifest["seeds"][0]
        # A self-consistent jobs hash must not make a duplicate seed admissible.
        manifest["jobs_sha256"] = compute_jobs_sha256(build_c2_jobs_payload(manifest["seeds"]))
    elif defect == "duplicate cell":
        manifest["cells"][-1] = manifest["cells"][0]
    elif defect == "unknown cell":
        manifest["cells"][-1] = {"domain": "Unknown", "regime": "R1_ExactGraph"}
    elif defect == "wrong arms":
        manifest["arms"][-1] = "Unapproved-Arm"
    else:
        manifest["jobs_sha256"] = "0" * 64
    mf = tmp_path / "manifest.json"
    mf.write_text(json.dumps(manifest), encoding="utf-8")
    result = aggregate_c2_qual_probe(tmp_path, mf, allow_custom_cohort=allow_custom_cohort)
    assert result["verdict"] == "INVALID_COHORT"
    assert any(field in v for v in result["violations"]), result


@pytest.mark.parametrize("field, value", [
    ("budget_B", 49), ("n_init", 14), ("t_warm", 9), ("n_cand", 383),
    ("expected_total_shards", 59),
])
def test_aggregate_checks_each_frozen_numeric_field(tmp_path: Path, field: str, value: int) -> None:
    manifest = build_c2_manifest("unit_manifest")
    manifest[field] = value
    mf = tmp_path / "manifest.json"
    mf.write_text(json.dumps(manifest), encoding="utf-8")
    result = aggregate_c2_qual_probe(tmp_path, mf)
    assert result["verdict"] == "INVALID_COHORT"
    assert any(field in v for v in result["violations"]), result


def test_invalid_aggregate_cli_exits_without_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = build_c2_manifest("unit_cli", seeds=[0], budget_B=14, n_init=12, t_warm=9, n_cand=64)
    mf = tmp_path / "manifest.json"
    mf.write_text(json.dumps(manifest), encoding="utf-8")
    shards = tmp_path / "shards"
    shards.mkdir()
    out = tmp_path / "summary.json"
    expected = aggregate_c2_qual_probe(shards, mf)
    assert expected["verdict"] == "INVALID_COHORT"
    monkeypatch.setattr(sys, "argv", [
        "run_c2_qual_probe", "aggregate", "--shards-dir", str(shards),
        "--manifest", str(mf), "--out-json", str(out),
    ])
    with pytest.raises(SystemExit) as exc:
        run_c2_qual_probe.main()
    assert exc.value.code == 2
    assert not out.exists()
    err = capsys.readouterr().err
    assert all(v in err for v in expected["violations"])


def _assert_invalid_shard(shard: dict, field: str) -> None:
    # All manifest fields needed by the receipt replayer are in the shard header.
    verified, errors = _reconstruct_and_verify_shard(shard, shard)
    assert verified is None
    assert any(field in err for err in errors), errors


@pytest.mark.parametrize("field, bogus", [
    ("f_obs", None), ("X_obs", True), ("g_exp_obs", "0.0"),
    ("g_cheap_obs", float("nan")), ("Y_obs", float("inf")),
])
def test_raw_receipts_reject_coercible_and_nonfinite_values(b18_shard: dict, field: str, bogus: object) -> None:
    shard = deepcopy(b18_shard)
    raw = shard["arms"]["SAAS-MAP-SCBO"]["raw_receipt"]
    if field == "f_obs":
        # JSON null must not become NaN and mask a false objective elsewhere in the row buffer.
        raw[field][-1] = bogus
        raw[field][-2] = 100.0
        shard = json.loads(json.dumps(shard, allow_nan=False))
    else:
        raw[field][-1][0] = bogus
    _assert_invalid_shard(shard, field)


@pytest.mark.parametrize("field", ["f_obs", "g_exp_obs", "g_cheap_obs", "Y_obs"])
def test_raw_receipts_must_match_all_simulator_outputs(b18_shard: dict, field: str) -> None:
    shard = deepcopy(b18_shard)
    arm = shard["arms"]["SAAS-MAP-SCBO"]
    raw = arm["raw_receipt"]
    bench = build_c2_benchmark(shard["domain"], shard["regime"])
    if field == "f_obs":
        raw[field][-1] += 5e-12
    elif field != "Y_obs":
        raw[field][-1][0] += 5e-12
    else:
        # Forge a state and consistently recompute Phi, so Phi alone cannot spot it.
        raw[field][-1][0] += 0.1
        f, ge = bench.eval_phi_batch(np.asarray(raw["X_obs"]), np.asarray(raw[field]))
        raw["f_obs"], raw["g_exp_obs"] = f.tolist(), ge.tolist()
    arm.update(compute_trajectory_metrics(
        raw["f_obs"], raw["g_exp_obs"], raw["g_cheap_obs"],
        f_ref_low=bench.f_ref_low, f_ref_high=bench.f_ref_high,
    ))
    _assert_invalid_shard(shard, field)


def test_receipt_phi_consistency_has_independent_strict_tolerance(
    b18_shard: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    shard = deepcopy(b18_shard)
    benchmark_type = type(build_c2_benchmark(shard["domain"], shard["regime"]))
    evaluate_batch = benchmark_type.evaluate_batch

    def faulty_evaluate(self, X):
        f, ge, gc, Y = evaluate_batch(self, X)
        f[-1] += 5e-12
        return f, ge, gc, Y

    monkeypatch.setattr(benchmark_type, "evaluate_batch", faulty_evaluate)
    # The receipts match evaluate_batch, but disagree with the independently evaluated Phi.
    for arm in shard["arms"].values():
        arm["raw_receipt"]["f_obs"][-1] += 5e-12
    _assert_invalid_shard(shard, "Phi(X_obs, Y_obs)")


@pytest.mark.parametrize("point_kind, field", [("out of bounds", "X_obs"), ("cheap infeasible", "g_cheap_obs")])
def test_raw_receipts_enforce_point_constraints(b18_shard: dict, point_kind: str, field: str) -> None:
    shard = deepcopy(b18_shard)
    arm = shard["arms"]["SAAS-MAP-SCBO"]
    raw = arm["raw_receipt"]
    bench = build_c2_benchmark(shard["domain"], shard["regime"])
    X = np.asarray(raw["X_obs"])
    if point_kind == "out of bounds":
        X[-1] = 0.0
        X[-1, 0] = -0.01
    else:
        X[-1] = 1.0
    f, ge, gc, Y = bench.evaluate_batch(X)
    assert (gc[-1, 0] > 1e-12) == (point_kind == "cheap infeasible")
    for name, arr in zip(("X_obs", "f_obs", "g_exp_obs", "g_cheap_obs", "Y_obs"), (X, f, ge, gc, Y)):
        raw[name][-1] = arr[-1].tolist()
    arm.update(compute_trajectory_metrics(
        f, ge, gc, f_ref_low=bench.f_ref_low, f_ref_high=bench.f_ref_high,
    ))
    _assert_invalid_shard(shard, field)


@pytest.mark.parametrize("index, value", [(0, np.nan), (1, np.inf), (2, np.inf), (2, 0.0), (2, -1.0)])
def test_student_t_density_requires_finite_inputs_and_positive_variance(index: int, value: float) -> None:
    args = [np.array([0.1]), np.array([0.2]), np.array([1.0])]
    args[index][0] = value
    with pytest.raises(ValueError):
        student_t_log_predictive_density(*args)


@pytest.mark.parametrize("field, defect", [
    ("var_obs", -1.0), ("var_obs", 0.0), ("mu", "extra node"), ("mu", None),
    ("step_idx", "fractional type"), ("n_train", "wrong index"), ("n_train", "fractional type"),
    ("n_train", True), ("lp_t5", "drift"), ("weights_before", "drift"),
    ("weights_after", "drift"), ("theorem_b_slack", "drift"), ("theorem_b_slack", "extra node"),
    ("theorem_b_hold_all_nodes", False),
])
def test_prequential_receipts_fail_closed(b18_shard: dict, field: str, defect: object) -> None:
    shard = deepcopy(b18_shard)
    safe = shard["arms"]["Safe-CB-FNSCBO"]
    step = safe["raw_receipt"]["preq_step_receipts"][0]
    receipt = safe if field.startswith("theorem_b_") else step
    expected_error = field
    if field in {"step_idx", "n_train"}:
        expected_error = "causal index mismatch"
        if defect == "fractional type":
            receipt[field] = float(receipt[field])  # Same numeric value, wrong JSON type.
        elif defect == "wrong index":
            receipt[field] += 1
        else:
            receipt[field] = defect
    elif defect == "extra node":
        receipt[field].append([0.1, 0.2, 0.3])
    elif defect == "drift":
        receipt[field][0][0] += 5e-10
    elif field == "theorem_b_hold_all_nodes":
        receipt[field] = defect
    else:
        receipt[field][0][0] = defect
    _assert_invalid_shard(shard, expected_error)


@pytest.mark.parametrize("slack, expected_hold", [(-1e-10, True), (-5e-10, False)])
def test_theorem_b_threshold_agrees_in_bank_and_replay(
    b18_shard: dict, monkeypatch: pytest.MonkeyPatch, slack: float, expected_hold: bool
) -> None:
    monkeypatch.setattr(PrequentialExpertWeights, "theorem_b_slacks", lambda self: np.full(3, slack))
    shard = deepcopy(b18_shard)
    spec = build_c2_benchmark(shard["domain"], shard["regime"]).graph_spec
    bank_summary = PerNodeSafeBlanketBank(spec).summary()
    assert bank_summary["theorem_b_hold_all_nodes"] is expected_hold
    safe = shard["arms"]["Safe-CB-FNSCBO"]
    safe["theorem_b_slack"] = bank_summary["theorem_b_slack"]
    assert safe["theorem_b_hold_all_nodes"] is True
    if expected_hold:
        verified, errors = _reconstruct_and_verify_shard(shard, shard)
        assert errors == []
        assert verified is not None
    else:
        _assert_invalid_shard(shard, "theorem_b_hold_all_nodes")


def test_snapshot_digest_covers_all_python_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prefix = "Paper3_Research_Program/candidate2_causal_blanket"
    root = tmp_path / prefix

    def put(rel: str) -> Path:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {rel}\n", encoding="utf-8")
        return path

    tracked = list(C2_CODE_FILES)
    for rel in tracked:
        put(rel)
    for rel in ("tests/regression.py", "src/other/helper.py", "usercustomize.py"):
        before = compute_code_sha256(root)
        put(rel)
        tracked.append(rel)
        assert compute_code_sha256(root) != before
    expected = hashlib.sha256()
    for rel in sorted(tracked):
        expected.update(rel.encode("utf-8") + b"\0" + (root / rel).read_bytes() + b"\0")
    code_sha = expected.hexdigest()
    for rel in ("results/ignored.py", "src/__pycache__/ignored.py", ".pytest_cache/ignored.py", "README.md"):
        put(rel)
    put("docs/theory.md")
    assert compute_code_sha256(root) == code_sha

    def git(*args: str) -> str:
        cmd = ["git", "-C", str(tmp_path), "-c", "commit.gpgsign=false", *args]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()

    git("init", "--quiet", "--template=")
    git("add", "-f", "--", prefix)
    git("-c", "user.name=Candidate 2 Test", "-c", "user.email=c2@example.invalid", "commit", "-qm", "Snapshot fixture")
    git("branch", C2_GIT_BRANCH)
    monkeypatch.setattr(dispatch_c2_cluster, "KG_OP_ROOT", tmp_path)
    spec_sha = compute_spec_sha256(root)
    assert dispatch_c2_cluster._verify_committed_branch_digests(code_sha, spec_sha) == git("rev-parse", "HEAD")

    startup = put("sitecustomize.py")
    live_sha = compute_code_sha256(root)
    assert live_sha != code_sha
    with pytest.raises(RuntimeError):
        dispatch_c2_cluster._verify_committed_branch_digests(live_sha, spec_sha)
    startup.unlink()
    (root / C2_CODE_FILES[0]).unlink()
    with pytest.raises(FileNotFoundError):
        compute_code_sha256(root)

    # Inspect the staging route without invoking any non-dry-run submit.
    src_stage = inspect.getsource(stage_and_submit_c2)
    assert '"archive"' in src_stage and '"--format=tar"' in src_stage
    assert 'f"{C2_ROOT}/"' not in src_stage


def test_dispatcher_no_total_core_override(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "use_total_cores" not in inspect.signature(stage_and_submit_c2).parameters
    monkeypatch.setattr(sys, "argv", ["dispatch_c2_cluster", "submit", "--dry-run", "--use-total-cores"])
    with pytest.raises(SystemExit) as exc:
        dispatch_c2_cluster.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --use-total-cores" in capsys.readouterr().err


def test_collect_fails_closed_and_retries_frozen_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dispatch_c2_cluster, "REMOTE_C2_ROOT", str(tmp_path / "remote"))
    paths = resolve_c2_run_paths("unit_collect")
    snap, shards, collect, summary = (Path(paths[key]) for key in ("snap_dir", "shards_dir", "collect_dir", "summary_json"))
    claim = collect / ".collect_claimed"
    local = tmp_path / "download" / "collected.json"
    shards.mkdir(parents=True)
    collect.mkdir()
    for i in range(60):
        (shards / f"receipt_{i}.json").touch()

    # Run the actual remote shell command locally against controlled stubs. Never use SSH or a scheduler.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    find_log = tmp_path / "find.log"
    find_stub = bin_dir / "find"
    find_stub.write_text(
        f"#!/bin/bash\nprintf x >> {shlex.quote(str(find_log))}\nexec /usr/bin/find \"$@\"\n", encoding="utf-8"
    )
    find_stub.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    aggregate_log = tmp_path / "aggregate.log"
    fail_aggregate = tmp_path / "fail_aggregate"
    fail_aggregate.touch()
    summary_bytes = b'{"verdict":"C2_QUAL_FAIL_ADVANCE_CANDIDATE_1"}\n'
    writer = tmp_path / "fake-aggregate"
    writer.write_text(
        "#!/bin/bash\nset -euo pipefail\n"
        f"printf x >> {shlex.quote(str(aggregate_log))}\n"
        f"if [ -e {shlex.quote(str(fail_aggregate))} ]; then exit 2; fi\n"
        "while [ \"$1\" != --out-json ]; do shift; done\n"
        f"printf %s {shlex.quote(summary_bytes.decode())} > \"$2\"\n", encoding="utf-8",
    )
    writer.chmod(0o755)
    monkeypatch.setattr(dispatch_c2_cluster, "REMOTE_PYTHON", str(writer))

    run_shell = subprocess.run
    remote_commands = []

    class FakeScheduler:
        def run_on(self, node: str, cmd: str, *, timeout: int, check: bool) -> tuple:
            assert node == "node001"
            remote_commands.append(cmd)
            proc = run_shell(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout, check=check)
            return proc.returncode, proc.stdout, proc.stderr

    monkeypatch.setattr(dispatch_c2_cluster, "_load_scheduler", FakeScheduler)
    pulls = []

    def fake_rsync(cmd: list[str], *, check: bool) -> subprocess.CompletedProcess:
        assert check and "rsync" in cmd and cmd[-2].endswith(f":{summary}")
        pulls.append(cmd)
        if len(pulls) == 1:
            raise subprocess.CalledProcessError(23, cmd)
        Path(cmd[-1]).write_bytes(b"wrong digest\n" if len(pulls) == 2 else summary.read_bytes())
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake_rsync)
    try:
        with pytest.raises(RuntimeError, match="aggregation failed"):
            collect_c2("unit_collect", str(local))
        assert not find_log.exists()  # `cd` really aborts under `set -e`, before `find`.
        assert not claim.exists() and not local.exists() and not pulls

        snap.mkdir()
        with pytest.raises(RuntimeError, match="aggregation failed"):
            collect_c2("unit_collect", str(local))
        assert aggregate_log.read_text() == "x"
        assert not claim.exists() and not summary.exists() and not local.exists() and not pulls
        assert shards.stat().st_mode & 0o222
        fail_aggregate.unlink()

        with pytest.raises(subprocess.CalledProcessError):
            collect_c2("unit_collect", str(local))
        assert not local.exists()
        assert summary.read_bytes() == summary_bytes
        assert all(path.stat().st_mode & 0o222 == 0 for path in (shards, collect, summary))
        find_count_before_retries = find_log.read_text()

        with pytest.raises(RuntimeError, match="SHA mismatch"):
            collect_c2("unit_collect", str(local))
        assert not local.exists()
        collect_c2("unit_collect", str(local))
        assert local.read_bytes() == summary_bytes
        assert aggregate_log.read_text() == "xx"
        assert find_log.read_text() == find_count_before_retries
        calls = len(remote_commands)
        with pytest.raises(FileExistsError):
            collect_c2("unit_collect", str(local))
        assert len(remote_commands) == calls
    finally:
        # Leave pytest's temporary tree removable even after a successful mock seal.
        for path in (shards, collect, *shards.iterdir(), *collect.iterdir()):
            path.chmod(path.stat().st_mode | 0o200)


@pytest.mark.parametrize("link_error", [None, errno.EXDEV, errno.EPERM])
def test_json_publication_is_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link_error: int | None
) -> None:
    if link_error is not None:
        def no_hardlinks(*args: object) -> None:
            raise OSError(link_error, "hard link unsupported")

        monkeypatch.setattr(os, "link", no_hardlinks)
    out = tmp_path / "receipt.json"
    _write_json_exclusive(out, '{"first": true}\n')
    with pytest.raises(FileExistsError):
        _write_json_exclusive(out, '{"second": true}\n')
    assert out.read_text() == '{"first": true}\n'
    assert list(tmp_path.iterdir()) == [out]


def test_json_fallback_cannot_replace_concurrent_publisher(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "receipt.json"
    real_open = os.open

    def no_hardlinks(*args: object) -> None:
        raise OSError(errno.EPERM, "hard link unsupported")

    def concurrent_open(path: str, flags: int, mode: int = 0o777) -> int:
        if Path(path) == out:
            assert flags & os.O_EXCL
            out.write_text('{"winner": true}\n', encoding="utf-8")
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "link", no_hardlinks)
    monkeypatch.setattr(os, "open", concurrent_open)
    with pytest.raises(FileExistsError):
        _write_json_exclusive(out, '{"loser": true}\n')
    assert out.read_text() == '{"winner": true}\n'
    assert list(tmp_path.iterdir()) == [out]


def test_theorem_b_documentation_counts_only_safe_arm() -> None:
    brief = (C2_ROOT / "docs" / "01_literature_and_theory_brief.md").read_text(encoding="utf-8")
    assert "60/60 Safe-CB-FNSCBO runs" in brief


@pytest.mark.parametrize("bad_df", [float("nan"), float("inf"), float("-inf"), 0.0, -5.0, True])
def test_student_t_rejects_invalid_df(bad_df: object) -> None:
    with pytest.raises(ValueError):
        student_t_log_predictive_density(
            np.array([0.0]), np.array([0.0]), np.array([1.0]), df=bad_df  # type: ignore[arg-type]
        )


def test_receipt_metrics_use_replayed_simulator_outputs_and_enforce_sim_cheap_ceiling() -> None:
    import math as _math
    from experiments.run_c2_qual_probe import _verify_arm_receipt
    from src.optimizers.fnbo_arms import compute_array_sha256, run_c2_arm

    bench = build_c2_benchmark("SupplyNet60D", "R1_ExactGraph")
    X_init = generate_paired_cheap_feasible_init(bench, 6, seed=0)
    x_sha = compute_array_sha256(X_init)
    rec = run_c2_arm("SAAS-MAP-SCBO", bench, seed=0, budget_B=8, n_init=6, t_warm=4, n_cand=48)

    # Case 1: Boundary point with g_cheap_sim > 1e-12 and reported g_cheap_obs <= 1e-12 is rejected
    x_hi = np.ones(bench.dim, dtype=np.float64)
    x_lo = X_init[0].copy()
    lo, hi = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if float(bench.eval_cheap_batch((1.0 - mid) * x_lo + mid * x_hi)[0, 0]) <= 1.5e-12:
            lo = mid
        else:
            hi = mid
    x_bdy = (1.0 - hi) * x_lo + hi * x_hi
    f_b, ge_b, gc_b, y_b = bench.evaluate_batch(x_bdy[None, :])
    assert 1e-12 < float(gc_b[0, 0]) < 2e-12

    tampered_ceiling = deepcopy(rec)
    tampered_ceiling["raw_receipt"]["X_obs"][-1] = x_bdy.tolist()
    tampered_ceiling["raw_receipt"]["f_obs"][-1] = float(f_b[0])
    tampered_ceiling["raw_receipt"]["g_exp_obs"][-1] = ge_b[0].tolist()
    tampered_ceiling["raw_receipt"]["g_cheap_obs"][-1] = [float(gc_b[0, 0]) - 6e-13]
    tampered_ceiling["raw_receipt"]["Y_obs"][-1] = y_b[0].tolist()
    with pytest.raises(ValueError, match="cheap feasibility"):
        _verify_arm_receipt(tampered_ceiling, "SAAS-MAP-SCBO", bench, 8, 6, 4, X_init, x_sha)

    # Case 2: Point with 0 < g_cheap_sim < 5e-13 cannot flip feasibility via reported g_cheap_obs <= 0
    lo2, hi2 = 0.0, 1.0
    for _ in range(70):
        mid = 0.5 * (lo2 + hi2)
        if float(bench.eval_cheap_batch((1.0 - mid) * x_lo + mid * x_hi)[0, 0]) <= 2e-13:
            lo2 = mid
        else:
            hi2 = mid
    x_eps = (1.0 - hi2) * x_lo + hi2 * x_hi
    f_e, ge_e, gc_e, y_e = bench.evaluate_batch(x_eps[None, :])
    assert 0.0 < float(gc_e[0, 0]) < 5e-13

    tampered_flip = deepcopy(rec)
    tampered_flip["raw_receipt"]["X_obs"][-1] = x_eps.tolist()
    tampered_flip["raw_receipt"]["f_obs"][-1] = float(f_e[0])
    tampered_flip["raw_receipt"]["g_exp_obs"][-1] = ge_e[0].tolist()
    tampered_flip["raw_receipt"]["g_cheap_obs"][-1] = [-1e-13]
    tampered_flip["raw_receipt"]["Y_obs"][-1] = y_e[0].tolist()
    replayed_true = compute_trajectory_metrics(
        np.asarray(tampered_flip["raw_receipt"]["f_obs"]),
        np.asarray(tampered_flip["raw_receipt"]["g_exp_obs"]),
        np.vstack([np.asarray(rec["raw_receipt"]["g_cheap_obs"][:-1]), gc_e]),
        f_ref_low=bench.f_ref_low,
        f_ref_high=bench.f_ref_high,
    )
    tampered_flip["A"] = float(replayed_true["A"])
    tampered_flip["final_feas_utility"] = float(replayed_true["final_feas_utility"])
    tampered_flip["feasible_rate"] = float(replayed_true["feasible_rate"])
    verified, _ = _verify_arm_receipt(tampered_flip, "SAAS-MAP-SCBO", bench, 8, 6, 4, X_init, x_sha)
    assert _math.isclose(verified["A"], float(replayed_true["A"]), rel_tol=0.0, abs_tol=1e-12)
    assert _math.isclose(verified["feasible_rate"], float(replayed_true["feasible_rate"]), rel_tol=0.0, abs_tol=1e-12)

