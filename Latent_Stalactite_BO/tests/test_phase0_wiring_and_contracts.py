"""Deterministic Unit, Mathematical-Identity, Isolation & P3-R1-01..05 Regression Tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.dispatch_phase0_cluster import validate_run_id
from experiments.run_phase0_kill_gate import (
    COST_RATIO_KEYS,
    DEFAULT_BUDGET_CONTRACT,
    DOMAIN_SPECS,
    GATED_ARMS,
    PHASE0_MATRIX,
    _expected_snapshot_usage,
    _reconstruct_snapshot_from_raw,
    _validate_and_reconstruct_shard,
    aggregate_shards,
    build_approved_manifest,
    compute_code_provenance_sha256,
    run_single_shard,
)
from src.benchmarks import DualChannelBenchmark, build_benchmark
from src.models.gp_core import (
    ExactMatern52GP,
    SAASMatern52GP,
    UniversalKrigingGP,
    _exact_per_fold_constrained_loo,
    _matern52_ard_kernel,
    _safe_cholesky,
)
from src.models.l15_stalactite import LOOGatedConstraintModel
from src.optimizers.arms import ALL_ARMS, PURE_HI_ARMS, _SCBOTrustRegion, run_arm


def _make_complete_fake_cohort(
    tmp_path: Path,
    manifest: Dict[str, Any],
    r3_l15_pen_by_seed: np.ndarray,
    r3_scbo_pen_by_seed: np.ndarray,
    r3_endpoint_gate: float = 0.05,
    omit_budget: bool = False,
    code_override: str | None = None,
    corrupt_hi_calls: bool = False,
    matrix_override: list | None = None,
) -> None:
    """Helper constructing an internally consistent 120-shard cohort matching OracleMeter & gate contracts."""
    bc = manifest["budget_contract"]
    n_init = int(bc["n_init"])
    n_dual_steps = int(bc["n_hi_dual"]) - n_init
    mat = PHASE0_MATRIX if matrix_override is None else matrix_override
    for dom, reg in mat:
        exp_dim, exp_ncon, ceil_v = DOMAIN_SPECS[dom]
        for s in range(10):
            arms_dict: Dict[str, Any] = {}
            x_row = [0.5] * exp_dim
            for arm in ALL_ARMS:
                is_pure = arm in PURE_HI_ARMS
                n_hi = int(bc["n_hi_pure"] if is_pure else bc["n_hi_dual"])
                n_lo = 0 if is_pure else int(bc["n_low"])
                if reg.startswith("R3"):
                    if arm == "L15-Stalactite-SCBO":
                        pen_val = float(r3_l15_pen_by_seed[s])
                    else:
                        pen_val = float(r3_scbo_pen_by_seed[s])
                else:
                    # Make L15 clearly win R1/R2 against all baselines so ONLY K5/manifest controls GO!
                    if arm in ("L15-Stalactite-SCBO", "L15-NoCorridorGrad"):
                        pen_val = 1.0 + 0.01 * s
                    else:
                        pen_val = 4.0 + 0.01 * s

                if pen_val <= ceil_v:
                    f_arr = np.full(n_hi, pen_val, dtype=np.float64)
                    g_arr = np.full((n_hi, exp_ncon), -0.1, dtype=np.float64)
                else:
                    f_arr = np.zeros(n_hi, dtype=np.float64)
                    g_arr = np.zeros((n_hi, exp_ncon), dtype=np.float64)
                    g_arr[:, 0] = pen_val - ceil_v

                snaps_map = {}
                for rkey in COST_RATIO_KEYS:
                    s_hi, s_lo = _expected_snapshot_usage(rkey, is_pure, bc)
                    snaps_map[rkey] = _reconstruct_snapshot_from_raw(f_arr, g_arr, s_hi, s_lo, ceil_v)

                g_nn = float(r3_endpoint_gate if reg.startswith("R3") else 0.90)
                w_row = [1.0 - g_nn, 0.5 * g_nn, 0.5 * g_nn]
                ep_w = [list(w_row) for _ in range(exp_ncon)] if arm in GATED_ARMS else None
                hist_w = (
                    [[list(w_row) for _ in range(exp_ncon)] for _ in range(n_dual_steps)]
                    if arm in GATED_ARMS
                    else None
                )

                arms_dict[arm] = {
                    "arm": arm,
                    "n_highfi_calls": (1 if (corrupt_hi_calls and arm == "SCBO-q1") else n_hi),
                    "n_lowfi_calls": n_lo,
                    "wall_sec_total_incl_encoder": 1.0,
                    "first_feas_step": (1 if pen_val <= ceil_v else None),
                    "mean_gate_non_null": (g_nn if arm in GATED_ARMS else None),
                    "gate_at_last_decision_non_null": (g_nn if arm in GATED_ARMS else None),
                    "gate_endpoint_refit_non_null": (g_nn if arm in GATED_ARMS else None),
                    "endpoint_gate_weights": ep_w,
                    "gate_weights_history": hist_w,
                    "cost_snapshots": snaps_map,
                    "raw_receipt": {
                        "X_hi": [x_row] * n_hi,
                        "f_hi": f_arr.tolist(),
                        "G_hi": g_arr.tolist(),
                    },
                }

            shard = {
                "schema_version": 3,
                "code_sha256": code_override if code_override is not None else manifest["code_sha256"],
                "domain": dom,
                "regime": reg,
                "seed": s,
                "emp_feas_vol": 0.01,
                "shared_l15_subspace_dim": 6,
                "shared_l15_val_r2": [0.9] * exp_ncon,
                "arms": arms_dict,
            }
            if not omit_budget:
                shard["budget_contract"] = dict(bc)
            (tmp_path / f"shard__{dom}__{reg}__s{s:02d}.json").write_text(json.dumps(shard))


def test_strict_isolation_no_paper1_paper2_imports() -> None:
    forbidden = ("sc_olh_kg", "sc-olh-kg", "bidirectional_meta_pruner", "track_c_rover", "track_a_")
    for folder in (ROOT / "src", ROOT / "experiments"):
        for py in folder.rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name.lower() for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.lower()]
                else:
                    continue
                for nm in names:
                    for bad in forbidden:
                        assert bad not in nm, f"Forbidden cross-paper import {nm!r} in {py}"


def test_anti_cheating_no_handcoded_poly_basis() -> None:
    forbidden_tokens = ("_poly2", "PolynomialFeatures", "(X - 0.5) ** 2", "(x - 0.5) ** 2")
    for rel in ("src/models/l15_stalactite.py", "src/optimizers/arms.py"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in txt
        ast.parse(txt)


def test_p0_1_cholesky_joint_sampling_exact_covariance() -> None:
    cov = np.array([[4.0, 2.0, -1.0], [2.0, 5.0, 0.5], [-1.0, 0.5, 3.0]], dtype=np.float64)
    L, lower = _safe_cholesky(cov, base_jitter=1e-12)
    assert lower is True
    assert np.allclose(np.triu(L, k=1), 0.0)
    np.testing.assert_allclose(L @ L.T, cov, atol=1e-9)


def test_p3_r1_01_k5_enforces_noninferiority_and_precision(tmp_path: Path) -> None:
    """P3-R1-01 regression: 6 Pro's exact counterexample (8x -2, 2x +5) AND 0.150049 gate MUST NOT return GO."""
    manifest = build_approved_manifest("test_r1_01", "deadbeef", n_seeds=10)

    # Case A: 6 Pro exact harmful/inconclusive fixture (diff = scbo - l15 = [-2]*8 + [+5]*2)
    dir_a = tmp_path / "case_a"
    dir_a.mkdir()
    scbo_vals = np.full(10, 5.0)
    l15_vals = np.array([7.0] * 8 + [0.0] * 2)  # diff = scbo - l15 = [-2]*8 + [+5]*2
    _make_complete_fake_cohort(dir_a, manifest, l15_vals, scbo_vals, r3_endpoint_gate=0.02)
    agg_a = aggregate_shards(dir_a, manifest=manifest)
    assert agg_a["kill_gate_verdict"]["COHORT_COMPLETE"] is True
    assert agg_a["kill_gate_verdict"]["K5_PASS"] is False
    assert agg_a["kill_gate_verdict"]["OVERALL_VERDICT"] != "GO"

    # Case B: Unrounded gate = 0.150049 MUST FAIL <= 0.15 (never rounded to 0.1500!)
    dir_b = tmp_path / "case_b"
    dir_b.mkdir()
    _make_complete_fake_cohort(dir_b, manifest, np.full(10, 5.0), np.full(10, 5.0), r3_endpoint_gate=0.150049)
    agg_b = aggregate_shards(dir_b, manifest=manifest)
    assert agg_b["kill_gate_verdict"]["K5_PASS"] is False
    assert agg_b["kill_gate_verdict"]["OVERALL_VERDICT"] != "GO"

    # Case C: Straddling CI [-0.525, -0.225] across -0.45 MUST classify INCONCLUSIVE (never FAIL_HARMFUL or GO)
    dir_c0 = tmp_path / "case_c0"
    dir_c0.mkdir()
    # 5 diffs of -0.525 and 5 diffs of -0.225 -> mean -0.375, bootstrap 95% CI straddles -0.45
    scbo_str = np.full(10, 5.0)
    l15_str = np.array([5.525] * 5 + [5.225] * 5)
    _make_complete_fake_cohort(dir_c0, manifest, l15_str, scbo_str, r3_endpoint_gate=0.05)
    agg_c0 = aggregate_shards(dir_c0, manifest=manifest)
    ct_k5 = [x for x in agg_c0["kill_gate_verdict"]["K5_noninferiority_r3"] if x["cell"].startswith("CoupledTrig50D")][0]
    assert ct_k5["status"] == "INCONCLUSIVE"
    assert agg_c0["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCONCLUSIVE_K5"

    # Case D: Tampered manifest NI margin MUST fail contract validation!
    bad_manifest = dict(manifest)
    bad_manifest["noninferiority_margins"] = dict(manifest["noninferiority_margins"], CoupledTrig50D=3.0)
    agg_tamper = aggregate_shards(dir_a, manifest=bad_manifest)
    assert agg_tamper["kill_gate_verdict"]["COHORT_COMPLETE"] is False
    assert agg_tamper["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # Case E: Clean passing cohort returns GO
    dir_c = tmp_path / "case_c"
    dir_c.mkdir()
    _make_complete_fake_cohort(dir_c, manifest, np.full(10, 5.0), np.full(10, 5.0), r3_endpoint_gate=0.05)
    agg_c = aggregate_shards(dir_c, manifest=manifest)
    assert agg_c["kill_gate_verdict"]["COHORT_COMPLETE"] is True
    assert agg_c["kill_gate_verdict"]["K5_PASS"] is True
    assert agg_c["kill_gate_verdict"]["OVERALL_VERDICT"] == "GO"


def test_p3_r1_02_forced_null_exact_policy_equivalence() -> None:
    """P3-R1-02 regression: forced-null L15 MUST produce bit-identical trajectory to SCBO-q1 before & after feas."""
    bench = build_benchmark("CoupledTrig50D", "R3_Garbage", seed=0)
    r_scbo = run_arm(
        "SCBO-q1", bench, seed=0, n_init=6, n_hi_dual=10, n_hi_pure=10, n_low=64, n_cand=64, force_null_gate=True
    )
    r_l15 = run_arm(
        "L15-Stalactite-SCBO",
        bench,
        seed=0,
        n_init=6,
        n_hi_dual=10,
        n_hi_pure=10,
        n_low=64,
        n_cand=64,
        force_null_gate=True,
    )
    X_scbo = np.asarray(r_scbo["raw_receipt"]["X_hi"], dtype=np.float64)
    X_l15 = np.asarray(r_l15["raw_receipt"]["X_hi"], dtype=np.float64)
    np.testing.assert_allclose(X_l15, X_scbo, atol=0.0, rtol=0.0)
    assert r_l15["gate_endpoint_refit_non_null"] == 0.0

    # Also check upfront validation in sample_bma_joint (Codex P0-2 polish)
    rng = np.random.default_rng(42)
    X_hi = rng.uniform(0.0, 1.0, size=(12, 6))
    Z_hi = X_hi[:, :2]
    h_hi = np.sin(2.0 * Z_hi[:, 0])
    y_hi = 0.8 * h_hi + rng.normal(0.0, 0.05, size=12)
    gm = LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=True).fit(
        X_hi, y_hi, Z_hi=Z_hi, h_low_hi=h_hi, lowfi_valid=True
    )
    gm.weights = np.array([0.85, 0.15, 0.0], dtype=np.float64)
    with pytest.raises(ValueError):
        gm.sample_bma_joint(X_hi[:4], Z_test=None, h_test=None, rng=np.random.default_rng(0))
    # Row-count mismatch on positive-weight latent component MUST raise even if m0 wins draw!
    with pytest.raises(ValueError):
        gm.sample_bma_joint(X_hi[:4], Z_test=Z_hi[:3], h_test=h_hi[:4], rng=np.random.default_rng(0))


class _WrappedBenchmark(DualChannelBenchmark):
    """Wrapper to apply additive f_hi offset or 1e6 f_low decoy corruption."""

    def __init__(self, inner: DualChannelBenchmark, f_hi_offset: float = 0.0, f_low_scale: float = 1.0, f_low_offset: float = 0.0):
        self.inner = inner
        self.f_hi_offset = float(f_hi_offset)
        self.f_low_scale = float(f_low_scale)
        self.f_low_offset = float(f_low_offset)
        self.name = inner.name
        self.regime = inner.regime
        self.dim = inner.dim
        self.n_con = inner.n_con
        self.seed = inner.seed
        self.f_infeas_ceiling = inner.f_infeas_ceiling + max(0.0, self.f_hi_offset)
        self.natural_cost_ratio = inner.natural_cost_ratio

    def _eval_highfi_impl(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f, G = self.inner._eval_highfi_impl(X)
        return f + self.f_hi_offset, G

    def _eval_lowfi_impl(self, X: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        f, G = self.inner._eval_lowfi_impl(X, rng)
        return f * self.f_low_scale + self.f_low_offset, G


def test_p3_r1_03_objective_offset_and_decoy_invariance() -> None:
    """P3-R1-03 + Proposition A regression: exact invariance to f_hi + 100 and 1e6-scale f_low corruption."""
    base_b = build_benchmark("CoupledTrig50D", "R1_Aligned", seed=0)
    shifted_fhi_b = _WrappedBenchmark(base_b, f_hi_offset=100.0)
    corrupt_flow_b = _WrappedBenchmark(base_b, f_low_scale=1e6, f_low_offset=9999.0)

    # 1. Exact objective-offset invariance for TR adaptation AND full SCBO-q1 trajectory!
    tr1 = _SCBOTrustRegion(dim=50)
    tr2 = _SCBOTrustRegion(dim=50)
    f0 = np.array([1.0, 1.5, 2.0])
    G0 = np.zeros((3, 2))
    tr1.initialize_from_batch(f0, G0)
    tr2.initialize_from_batch(f0 + 100.0, G0)
    for step_d in (0.001, 0.002, 0.003):
        tr1.update(1.0 - step_d, np.array([-0.1, -0.1]))
        tr2.update(101.0 - step_d, np.array([-0.1, -0.1]))
    assert tr1.length == pytest.approx(tr2.length) == pytest.approx(1.6)

    r1 = run_arm("SCBO-q1", base_b, seed=0, n_init=6, n_hi_dual=9, n_hi_pure=9, n_low=64, n_cand=64)
    r2 = run_arm("SCBO-q1", shifted_fhi_b, seed=0, n_init=6, n_hi_dual=9, n_hi_pure=9, n_low=64, n_cand=64)
    np.testing.assert_allclose(r1["raw_receipt"]["X_hi"], r2["raw_receipt"]["X_hi"], atol=1e-10)

    # 2. Exact decoy-objective invariance for L15-Stalactite-SCBO (Proposition A)
    l1 = run_arm("L15-Stalactite-SCBO", base_b, seed=0, n_init=6, n_hi_dual=9, n_hi_pure=9, n_low=64, n_cand=64)
    l2 = run_arm("L15-Stalactite-SCBO", corrupt_flow_b, seed=0, n_init=6, n_hi_dual=9, n_hi_pure=9, n_low=64, n_cand=64)
    np.testing.assert_allclose(l1["raw_receipt"]["X_hi"], l2["raw_receipt"]["X_hi"], atol=0.0, rtol=0.0)


def test_p3_r1_04_manifest_blocks_unpinned_missing_budget_and_bad_receipts(tmp_path: Path) -> None:
    """P3-R1-04 regression: missing budget, unpinned hash, NaN X_hi, -Inf gate, snapshot forgery, missing arm/shard."""
    manifest = build_approved_manifest("test_r1_04", "deadbeef", n_seeds=10)
    d1 = tmp_path / "c1"
    d1.mkdir()
    _make_complete_fake_cohort(
        d1,
        manifest,
        np.full(10, 5.0),
        np.full(10, 5.0),
        omit_budget=True,
        code_override="UNPINNED-NOT-A-SHA",
        corrupt_hi_calls=True,
    )
    agg = aggregate_shards(d1, manifest=manifest)
    assert agg["kill_gate_verdict"]["COHORT_COMPLETE"] is False
    assert agg["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # Codex R2 adversarial probes: NaN in X_hi, -Inf gate, ratio_100 hi_used=80 forgery, missing arm, missing synthetic shard
    d2 = tmp_path / "c2"
    d2.mkdir()
    _make_complete_fake_cohort(d2, manifest, np.full(10, 5.0), np.full(10, 5.0), r3_endpoint_gate=0.05)
    f0 = d2 / "shard__CoupledTrig50D__R1_Aligned__s00.json"
    obj = json.loads(f0.read_text())
    obj["arms"]["SCBO-q1"]["raw_receipt"]["X_hi"][0][0] = float("nan")
    obj["arms"]["L15-Stalactite-SCBO"]["gate_endpoint_refit_non_null"] = float("-inf")
    obj["arms"]["SCBO-q1"]["cost_snapshots"]["ratio_100"]["hi_used"] = 80
    f0.write_text(json.dumps(obj))
    agg2 = aggregate_shards(d2, manifest=manifest)
    assert agg2["kill_gate_verdict"]["COHORT_COMPLETE"] is False
    assert agg2["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # Missing arm & matching unpinned manifest code string MUST NOT raise KeyError/ValueError or return GO!
    del obj["arms"]["MF-Joint-Matched"]
    f0.write_text(json.dumps(obj))
    bad_m = dict(manifest, code_sha256="UNPINNED-NOT-A-SHA")
    agg3 = aggregate_shards(d2, manifest=bad_m)
    assert agg3["kill_gate_verdict"]["COHORT_COMPLETE"] is False
    assert agg3["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # Tampered manifest omitting an arm (matching shards) MUST return INCOMPLETE_OR_INVALID_COHORT without KeyError!
    m_no_arm = dict(manifest, expected_arms=[a for a in ALL_ARMS if a != "MF-Joint-Matched"])
    agg_no_arm = aggregate_shards(d2, manifest=m_no_arm)
    assert agg_no_arm["kill_gate_verdict"]["COHORT_COMPLETE"] is False
    assert agg_no_arm["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # Trailing newline run_id rejected by re.fullmatch!
    for bad in ("../evil", "a/b", "", "bad space", ".hidden", "valid_id\n"):
        with pytest.raises(ValueError):
            validate_run_id(bad)


def test_p3_r2_01_and_02_raw_receipt_integrity_and_r3_scope_enforcement(tmp_path: Path) -> None:
    """P3-R2-01 & P3-R2-02 permanent regressions covering all 6 Pro Round-2 counterexamples."""
    manifest = build_approved_manifest("test_r2_integrity", "26af1d2e", n_seeds=10)

    # 1. P3-R2-01: Forged cached snapshot scores while raw f_hi/G_hi show R3 harm (SCBO=0, L15=6) MUST fail!
    d_forge = tmp_path / "forged_cache"
    d_forge.mkdir()
    _make_complete_fake_cohort(
        d_forge, manifest, np.full(10, 6.0), np.full(10, 0.0), r3_endpoint_gate=0.05
    )
    # Before forgery: true raw receipts fail K5 -> DIAGNOSE_OR_PIVOT
    agg_raw = aggregate_shards(d_forge, manifest=manifest)
    assert agg_raw["kill_gate_verdict"]["COHORT_COMPLETE"] is True
    assert agg_raw["kill_gate_verdict"]["K5_PASS"] is False
    assert agg_raw["kill_gate_verdict"]["OVERALL_VERDICT"] == "DIAGNOSE_OR_PIVOT"

    # Overwrite ONLY cached snapshots in R3 shards to report a tie (0.0 vs 0.0), keeping raw f_hi/G_hi intact
    for fp in d_forge.glob("shard__*__R3_*json"):
        o = json.loads(fp.read_text())
        for rkey in COST_RATIO_KEYS:
            o["arms"]["L15-Stalactite-SCBO"]["cost_snapshots"][rkey]["penalized_best_obj"] = 0.0
            o["arms"]["L15-Stalactite-SCBO"]["cost_snapshots"][rkey]["best_feas_obj"] = 0.0
            o["arms"]["L15-Stalactite-SCBO"]["cost_snapshots"][rkey]["feasible_utility"] = 6.0
        fp.write_text(json.dumps(o))
    agg_forge = aggregate_shards(d_forge, manifest=manifest)
    assert agg_forge["kill_gate_verdict"]["COHORT_COMPLETE"] is False
    assert agg_forge["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # 2. P3-R2-01 sub-probes: empty-width arrays, hi_used=46.9, inconsistent gate weights, NaN in weight vector
    d_sub = tmp_path / "sub_probes"
    d_sub.mkdir()
    _make_complete_fake_cohort(d_sub, manifest, np.full(10, 2.0), np.full(10, 2.0), r3_endpoint_gate=0.05)
    # Positive internally consistent 120-shard control passes cleanly!
    agg_pos = aggregate_shards(d_sub, manifest=manifest, verify_live_digests=True)
    assert agg_pos["kill_gate_verdict"]["COHORT_COMPLETE"] is True
    assert agg_pos["kill_gate_verdict"]["OVERALL_VERDICT"] == "GO"

    f_probe = d_sub / "shard__CoupledTrig50D__R3_Garbage__s00.json"
    orig_text = f_probe.read_text()

    # 2a: Empty-width X_hi / G_hi
    o = json.loads(orig_text)
    o["arms"]["SCBO-q1"]["raw_receipt"]["X_hi"] = [[]] * 80
    f_probe.write_text(json.dumps(o))
    assert aggregate_shards(d_sub, manifest=manifest)["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # 2b: Float hi_used=46.9 (blocks int() truncation!)
    o = json.loads(orig_text)
    o["arms"]["SCBO-q1"]["cost_snapshots"]["ratio_100"]["hi_used"] = 46.9
    f_probe.write_text(json.dumps(o))
    assert aggregate_shards(d_sub, manifest=manifest)["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # 2c: Gate weight vector implies non-null=1.0 while scalar says 0.05
    o = json.loads(orig_text)
    o["arms"]["L15-Stalactite-SCBO"]["endpoint_gate_weights"] = [[0.0, 0.5, 0.5]] * 4
    f_probe.write_text(json.dumps(o))
    assert aggregate_shards(d_sub, manifest=manifest)["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # 2d: NaN inside endpoint_gate_weights while scalar remains finite
    o = json.loads(orig_text)
    o["arms"]["L15-Stalactite-SCBO"]["endpoint_gate_weights"][0][1] = float("nan")
    f_probe.write_text(json.dumps(o))
    assert aggregate_shards(d_sub, manifest=manifest)["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # 3. P3-R2-02: Manifest removing all 4 R3 cells (80 consistent R1/R2 shards) MUST fail (no vacuous K5!)
    d_nor3 = tmp_path / "no_r3"
    d_nor3.mkdir()
    r12_mat = [(d, r) for d, r in PHASE0_MATRIX if not r.startswith("R3")]
    m_nor3 = dict(manifest, expected_matrix=[[d, r] for d, r in r12_mat])
    _make_complete_fake_cohort(d_nor3, manifest, np.full(10, 2.0), np.full(10, 2.0), matrix_override=r12_mat)
    agg_nor3 = aggregate_shards(d_nor3, manifest=m_nor3)
    assert agg_nor3["kill_gate_verdict"]["COHORT_COMPLETE"] is False
    assert agg_nor3["kill_gate_verdict"]["K5_PASS"] is False
    assert agg_nor3["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_OR_INVALID_COHORT"

    # 4. Real reduced-budget production shard passes `_validate_and_reconstruct_shard` with ZERO errors!
    real_shard = run_single_shard(
        "Rover56D_MF", "R1_CoarsePhysics", seed=0, n_init=6, n_hi_dual=9, n_hi_pure=11, n_low=64, n_cand=64
    )
    red_manifest = build_approved_manifest(
        "test_real_shard",
        "26af1d2e",
        n_seeds=10,
        budget_contract={"n_init": 6, "n_hi_dual": 9, "n_hi_pure": 11, "n_low": 64, "n_cand": 64},
    )
    real_fp = tmp_path / "shard__Rover56D_MF__R1_CoarsePhysics__s00.json"
    real_fp.write_text(json.dumps(real_shard))
    errs, verified = _validate_and_reconstruct_shard(real_fp, real_shard, red_manifest)
    assert errs == [], f"Real production shard failed integrity check: {errs}"
    assert verified is not None


def test_p0_3_per_fold_constrained_loo_matches_bruteforce_sign_flip() -> None:
    n = 7
    K = np.eye(n, dtype=np.float64)
    K_inv = np.eye(n, dtype=np.float64)
    h = np.array([3.0, -1.0, 1.0, -1.0, 1.0, -0.5, 0.5], dtype=np.float64)
    y = np.array([2.5, 0.6, -0.5, 0.4, -0.6, 0.2, -0.2], dtype=np.float64)
    loo_m, loo_v = _exact_per_fold_constrained_loo(K, K_inv, h, y, nonneg_rho=True)
    bf_m, bf_v = np.zeros(n), np.zeros(n)
    for i in range(n):
        idx = np.arange(n) != i
        Hm = np.column_stack([np.ones(n - 1), h[idx]])
        beta2 = np.linalg.lstsq(Hm, y[idx], rcond=None)[0]
        if beta2[1] > 0.0:
            A_inv = np.linalg.inv(Hm.T @ Hm)
            hi_row = np.array([1.0, h[i]])
            bf_m[i] = float(hi_row @ beta2)
            bf_v[i] = float(1.0 + hi_row @ A_inv @ hi_row)
        else:
            bf_m[i] = float(np.mean(y[idx]))
            bf_v[i] = float(1.0 + 1.0 / (n - 1))
    np.testing.assert_allclose(loo_m, bf_m, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(loo_v, bf_v, atol=1e-10, rtol=1e-10)


def test_p0_4_trust_region_infeasible_improvement_is_success() -> None:
    tr = _SCBOTrustRegion(dim=50)
    tr.initialize_from_batch(np.array([5.0, 4.0, 6.0]), np.array([[2.0, 1.0], [1.5, 0.5], [3.0, 2.0]]))
    assert tr.success_count == 0 and tr.fail_count == 0
    for v in (1.5, 1.0, 0.5):
        tr.update(5.0, np.array([v, 0.0]))
    assert tr.length == pytest.approx(1.6)
    assert tr.fail_count == 0


def test_4grid_loo_map_saas_identifies_sparse_dimensions() -> None:
    rng = np.random.default_rng(77)
    n, d = 35, 25
    X = rng.uniform(0.0, 1.0, size=(n, d))
    y = np.sin(4.0 * X[:, 0]) + 1.2 * (X[:, 1] - 0.5) ** 2 + rng.normal(0.0, 0.03, size=n)
    gp = SAASMatern52GP(max_iter=60).fit(X, y)
    assert gp.lengthscales is not None
    assert gp.tau_hat in SAASMatern52GP.TAU_GRID
    assert float(np.mean(gp.lengthscales[:2])) < float(np.median(gp.lengthscales[2:])) * 0.6


@pytest.mark.parametrize(
    "domain,regime",
    [
        ("CoupledTrig50D", "R1_Aligned"),
        ("Rover56D_MF", "R2_BiasedMap"),
        ("StochNet60D_MF", "R3_MismatchedDist"),
    ],
)
def test_micro_wiring_all_7_arms_deterministic(domain: str, regime: str) -> None:
    b = build_benchmark(domain, regime, seed=0)
    for arm in ALL_ARMS:
        r1 = run_arm(
            arm_name=arm,
            benchmark=b,
            seed=0,
            n_init=6,
            n_hi_dual=9,
            n_hi_pure=11,
            n_low=96,
            n_cand=97,
        )
        expected_hi = 11 if arm in PURE_HI_ARMS else 9
        expected_lo = 0 if arm in PURE_HI_ARMS else 96
        assert r1["n_highfi_calls"] == expected_hi
        assert r1["n_lowfi_calls"] == expected_lo
        assert len(r1["raw_receipt"]["X_hi"]) == expected_hi
        assert np.all(np.isfinite(r1["raw_receipt"]["anytime_penalized_best_obj"]))
