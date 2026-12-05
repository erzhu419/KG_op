"""Phase 0 Anti-Cheating Kill-Gate Runner & Manifest-Bound Aggregator for Paper 3 (Round 2).

Closes P3-R1-01, P3-R1-04, P3-R1-05:
  - Strict manifest validation (git commit, code_sha256, spec_sha256, budget_contract,
    embedded shard identities, raw receipt reconciliation `len(X_hi) == n_highfi_calls`).
  - Full-precision decision predicates (unrounded gate weights & bootstrap CI endpoints).
  - Strict prespecified non-inferiority enforcement in K5 (`ci95_low > -Delta_dom`), marking
    wide intervals explicitly as `INCONCLUSIVE` rather than passing.
  - Pooled standardized synthetic-family IUT for NonPoly50D (eliminating best-of-two inflation),
    plus single-factor causal contrasts (`L15-NoCorridorGrad`, `MF-Joint-Matched`).
  - Strict single-threaded execution (`OMP/MKL/OpenBLAS/NUMEXPR=1`, Torch intra+interop=1).
"""

from __future__ import annotations

import os

for _ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ek] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
from scipy.stats import wilcoxon
from scipy.stats.qmc import Sobol
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from src.benchmarks import build_benchmark, make_rng
from src.models.l15_stalactite import L15ManifoldEncoder
from src.optimizers.arms import ALL_ARMS, PURE_HI_ARMS, run_arm

ROOT_DIR = Path(__file__).resolve().parents[1]

PHASE0_MATRIX: List[Tuple[str, str]] = [
    ("CoupledTrig50D", "R1_Aligned"),
    ("CoupledTrig50D", "R2_NonlinearShift"),
    ("CoupledTrig50D", "R3_Garbage"),
    ("RotatedRing50D", "R1_Aligned"),
    ("RotatedRing50D", "R2_NonlinearShift"),
    ("RotatedRing50D", "R3_Garbage"),
    ("Rover56D_MF", "R1_CoarsePhysics"),
    ("Rover56D_MF", "R2_BiasedMap"),
    ("Rover56D_MF", "R3_WrongMap"),
    ("StochNet60D_MF", "R1_LowRep4"),
    ("StochNet60D_MF", "R2_BiasedDemand"),
    ("StochNet60D_MF", "R3_MismatchedDist"),
]

DOMAIN_FAMILY_MAP: Dict[str, str] = {
    "CoupledTrig50D": "NonPoly50D",
    "RotatedRing50D": "NonPoly50D",
    "Rover56D_MF": "Rover56D_MF",
    "StochNet60D_MF": "StochNet60D_MF",
}

# Fixed, outcome-independent prespecified per-domain practical non-inferiority tolerances (P3-R1-01 FIX)
FIXED_NI_MARGINS: Dict[str, float] = {
    "CoupledTrig50D": 0.45,  # 7.5% of [0, 6.0] objective range
    "RotatedRing50D": 0.45,  # 7.5% of [0, 6.0] objective range
    "Rover56D_MF": 2.00,  # ~5.3% of [0, 38.0] ceiling
    "StochNet60D_MF": 5.00,  # ~4.2% of [0, 120.0] ceiling
}

# Fixed scale denominators for pooling CoupledTrig50D + RotatedRing50D into NonPoly50D family
SYNTHETIC_POOL_SCALE: Dict[str, float] = {
    "CoupledTrig50D": 6.0,
    "RotatedRing50D": 6.0,
}

DEFAULT_BUDGET_CONTRACT: Dict[str, int] = {
    "n_init": 10,
    "n_hi_dual": 40,
    "n_hi_pure": 80,
    "n_low": 600,
    "n_cand": 600,
}

COST_RATIO_KEYS: Tuple[str, ...] = (
    "ratio_500",
    "ratio_100",
    "ratio_50",
    "ratio_30",
    "ratio_15",
    "equal_nhi_40",
)


def compute_code_provenance_sha256(root_dir: Path = ROOT_DIR) -> str:
    """Full 64-hex SHA-256 over all core production Python files under src/ and experiments/."""
    h = hashlib.sha256()
    files: List[Path] = []
    for sub in ("src", "experiments"):
        base = root_dir / sub
        if base.exists():
            for p in sorted(base.rglob("*.py")):
                if "__pycache__" not in p.parts:
                    files.append(p)
    for p in sorted(files):
        rel = p.relative_to(root_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_spec_sha256(root_dir: Path = ROOT_DIR) -> str:
    """Full 64-hex SHA-256 over docs/01_kill_gate_spec.md and workflow/ROADMAP.md."""
    h = hashlib.sha256()
    for rel in ("docs/01_kill_gate_spec.md", "workflow/ROADMAP.md"):
        p = root_dir / rel
        if p.exists():
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def build_approved_manifest(
    run_id: str,
    git_commit: str,
    n_seeds: int = 10,
    budget_contract: Optional[Dict[str, int]] = None,
    root_dir: Path = ROOT_DIR,
) -> Dict[str, Any]:
    """Build an immutable approved Phase 0 Kill-Gate manifest for fail-closed aggregation."""
    bc = dict(DEFAULT_BUDGET_CONTRACT if budget_contract is None else budget_contract)
    return {
        "schema_version": 2,
        "run_id": run_id,
        "git_commit": git_commit,
        "code_sha256": compute_code_provenance_sha256(root_dir),
        "spec_sha256": compute_spec_sha256(root_dir),
        "expected_matrix": [[d, r] for d, r in PHASE0_MATRIX],
        "expected_seeds": list(range(int(n_seeds))),
        "expected_arms": list(ALL_ARMS),
        "budget_contract": bc,
        "noninferiority_margins": dict(FIXED_NI_MARGINS),
        "gate_threshold": 0.15,
    }


def run_single_shard(
    domain: str,
    regime: str,
    seed: int,
    n_init: int = 10,
    n_hi_dual: int = 40,
    n_hi_pure: int = 80,
    n_low: int = 600,
    n_cand: int = 600,
    code_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all 7 matched arms on one (domain, regime, seed) instance with full raw receipts."""
    t0 = time.perf_counter()
    prov_sha = code_sha256 or compute_code_provenance_sha256()
    bench = build_benchmark(domain, regime, seed)

    m_pow = max(1, int(math.ceil(math.log2(max(n_low, 2)))))
    X_low = Sobol(d=bench.dim, scramble=True, seed=seed * 23 + 1).random_base2(m_pow)[:n_low].copy()
    f_low_ref, G_low_ref = bench.eval_lowfi_raw(X_low, make_rng(seed * 2027 + 17))
    t_enc = time.perf_counter()
    shared_enc = L15ManifoldEncoder(seed=seed * 97 + 13).fit(X_low, G_low_ref)
    enc_sec = float(time.perf_counter() - t_enc)

    # Independent diagnostic feasible volume (strictly outside optimizer trajectories)
    X_diag = Sobol(d=bench.dim, scramble=True, seed=seed * 997 + 555).random_base2(11)
    _, G_diag = bench.eval_highfi_raw(X_diag)
    emp_feas_vol = float(np.mean(np.all(G_diag <= 0.0, axis=1)))

    arm_results: Dict[str, Any] = {}
    shared_enc_arms = {
        "HardFilter-L15",
        "MF-Joint-Matched",
        "L15-NoCorridorGrad",
        "L15-Stalactite-SCBO",
    }
    for arm in ALL_ARMS:
        use_shared = arm in shared_enc_arms
        res = run_arm(
            arm_name=arm,
            benchmark=bench,
            seed=seed,
            n_init=n_init,
            n_hi_dual=n_hi_dual,
            n_hi_pure=n_hi_pure,
            n_low=n_low,
            n_cand=n_cand,
            shared_l15_encoder=(shared_enc if use_shared else None),
            shared_l15_fit_sec=(enc_sec if use_shared else 0.0),
            shared_lowfi_data=((X_low, f_low_ref, G_low_ref) if arm not in PURE_HI_ARMS else None),
        )
        arm_results[arm] = res

    return {
        "schema_version": 3,
        "code_sha256": prov_sha,
        "domain": domain,
        "regime": regime,
        "seed": int(seed),
        "dim": int(bench.dim),
        "n_con": int(bench.n_con),
        "f_infeas_ceiling": float(bench.f_infeas_ceiling),
        "natural_cost_ratio": float(bench.natural_cost_ratio),
        "emp_feas_vol": emp_feas_vol,
        "shared_l15_fit_sec": enc_sec,
        "shared_l15_subspace_dim": int(shared_enc.subspace_dim),
        "shared_l15_val_r2": [float(v) for v in shared_enc.val_r2]
        if shared_enc.val_r2 is not None
        else [],
        "budget_contract": {
            "n_init": int(n_init),
            "n_hi_dual": int(n_hi_dual),
            "n_hi_pure": int(n_hi_pure),
            "n_low": int(n_low),
            "n_cand": int(n_cand),
        },
        "total_shard_wall_sec": float(time.perf_counter() - t0),
        "arms": arm_results,
    }


def _paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    """Full-precision paired statistics for `diff = b - a` (positive means `a` has LOWER cost than `b`)."""
    diffs = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    p_val: Optional[float] = None
    wilcoxon_note: Optional[str] = None
    if n < 4:
        wilcoxon_note = "n_below_4"
    elif not np.any(np.abs(diffs) > 1e-12):
        p_val = 1.0
        wilcoxon_note = "all_zero_diffs"
    else:
        _, p_raw = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        p_val = float(p_raw)

    out: Dict[str, Any] = {
        "mean_reduction_over_baseline": float(np.mean(diffs)),
        "ci95_low": float(np.percentile(boot_means, 2.5)),
        "ci95_high": float(np.percentile(boot_means, 97.5)),
        "wilcoxon_p": p_val,
        "win_tie_loss": (
            f"{int(np.sum(diffs > 1e-9))}-{int(np.sum(np.abs(diffs) <= 1e-9))}-{int(np.sum(diffs < -1e-9))}"
        ),
    }
    if wilcoxon_note is not None:
        out["wilcoxon_note"] = wilcoxon_note
    return out


SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")


def _expected_snapshot_usage(
    rkey: str, is_pure: bool, exp_bc: Dict[str, int]
) -> Tuple[int, int]:
    """Exact expected `(hi_used, low_used)` for a cost snapshot under `exp_bc`."""
    n_hi_dual = int(exp_bc["n_hi_dual"])
    n_hi_pure = int(exp_bc["n_hi_pure"])
    n_low = int(exp_bc["n_low"])
    if rkey == "equal_nhi_40":
        return n_hi_dual, (0 if is_pure else n_low)
    ratio = float(rkey.split("_", 1)[1])
    tot_budget = float(n_hi_dual) + float(n_low) / ratio
    if is_pure:
        return min(n_hi_pure, int(math.floor(tot_budget + 1e-12))), 0
    return n_hi_dual, n_low


def _validate_manifest_contract(manifest: Dict[str, Any]) -> List[str]:
    """Fail-closed validation of the manifest itself (rejects unpinned hashes or tampered NI margins)."""
    errs: List[str] = []
    if SHA256_HEX_RE.fullmatch(str(manifest.get("code_sha256", ""))) is None:
        errs.append(f"invalid_manifest_code_sha256:{manifest.get('code_sha256')!r}")
    if SHA256_HEX_RE.fullmatch(str(manifest.get("spec_sha256", ""))) is None:
        errs.append(f"invalid_manifest_spec_sha256:{manifest.get('spec_sha256')!r}")
    if list(manifest.get("expected_arms", [])) != list(ALL_ARMS):
        errs.append("manifest_expected_arms_mismatch")
    ni = manifest.get("noninferiority_margins")
    if not isinstance(ni, dict) or {k: float(v) for k, v in ni.items()} != FIXED_NI_MARGINS:
        errs.append("manifest_noninferiority_margins_tampered")
    if float(manifest.get("gate_threshold", -1.0)) != 0.15:
        errs.append("manifest_gate_threshold_tampered")
    return errs


def _validate_shard_against_manifest(
    fp: Path, obj: Dict[str, Any], manifest: Dict[str, Any]
) -> List[str]:
    """Fail-closed validation of one shard's provenance, identity, budgets, and receipts (P3-R1-04)."""
    errs: List[str] = []
    dom = obj.get("domain")
    reg = obj.get("regime")
    seed = obj.get("seed")
    expected_fname = f"shard__{dom}__{reg}__s{int(seed):02d}.json" if isinstance(seed, int) else ""
    if fp.name != expected_fname:
        errs.append(f"filename_identity_mismatch:{fp.name}!=expected:{expected_fname}")

    if obj.get("code_sha256") != manifest["code_sha256"]:
        errs.append(f"code_sha256_mismatch:{fp.name}")

    exp_bc = manifest["budget_contract"]
    got_bc = obj.get("budget_contract")
    if not isinstance(got_bc, dict) or got_bc != exp_bc:
        errs.append(f"budget_contract_mismatch:{fp.name}")
        return errs

    arms = obj.get("arms")
    exp_arms = manifest["expected_arms"]
    if not isinstance(arms, dict) or set(arms.keys()) != set(exp_arms):
        errs.append(f"arms_set_mismatch:{fp.name}")
        return errs

    for arm in exp_arms:
        ar = arms[arm]
        is_pure = arm in PURE_HI_ARMS
        exp_hi = int(exp_bc["n_hi_pure"] if is_pure else exp_bc["n_hi_dual"])
        exp_lo = 0 if is_pure else int(exp_bc["n_low"])
        if ar.get("n_highfi_calls") != exp_hi or ar.get("n_lowfi_calls") != exp_lo:
            errs.append(f"oracle_call_count_mismatch:{fp.name}:{arm}")

        # Validate gate diagnostics for gated arms (blocks -Inf / NaN / out-of-[0,1] gates!)
        if arm in ("L15-Stalactite-SCBO", "L15-NoCorridorGrad", "Layer0-Gated-CK", "MF-Joint-Matched"):
            for gfield in ("mean_gate_non_null", "gate_at_last_decision_non_null", "gate_endpoint_refit_non_null"):
                gv = ar.get(gfield)
                if gv is None or not math.isfinite(float(gv)) or not (0.0 <= float(gv) <= 1.0):
                    errs.append(f"invalid_gate_value:{fp.name}:{arm}:{gfield}={gv!r}")

        receipt = ar.get("raw_receipt")
        if not isinstance(receipt, dict):
            errs.append(f"missing_raw_receipt:{fp.name}:{arm}")
        else:
            x_hi = receipt.get("X_hi", [])
            f_hi = receipt.get("f_hi", [])
            g_hi = receipt.get("G_hi", [])
            if len(x_hi) != exp_hi or len(f_hi) != exp_hi or len(g_hi) != exp_hi:
                errs.append(f"receipt_length_mismatch:{fp.name}:{arm}")
            elif not (
                np.all(np.isfinite(np.asarray(x_hi, dtype=np.float64)))
                and np.all(np.isfinite(np.asarray(f_hi, dtype=np.float64)))
                and np.all(np.isfinite(np.asarray(g_hi, dtype=np.float64)))
            ):
                errs.append(f"nonfinite_receipt:{fp.name}:{arm}")

        snaps = ar.get("cost_snapshots", {})
        for rkey in COST_RATIO_KEYS:
            sn = snaps.get(rkey)
            if not isinstance(sn, dict):
                errs.append(f"missing_snapshot:{fp.name}:{arm}:{rkey}")
                continue
            exp_snap_hi, exp_snap_lo = _expected_snapshot_usage(rkey, is_pure, exp_bc)
            if int(sn.get("hi_used", -1)) != exp_snap_hi or int(sn.get("low_used", -1)) != exp_snap_lo:
                errs.append(
                    f"snapshot_budget_mismatch:{fp.name}:{arm}:{rkey}:"
                    f"got=({sn.get('hi_used')},{sn.get('low_used')})!=exp=({exp_snap_hi},{exp_snap_lo})"
                )
            if not math.isfinite(float(sn.get("penalized_best_obj", float("nan")))):
                errs.append(f"nonfinite_snapshot:{fp.name}:{arm}:{rkey}")
    return errs


def aggregate_shards(
    shards_dir: Path,
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    """Fail-closed manifest-bound aggregation and K1-K5 Kill-Gate evaluation (P3-R1-01/04/05)."""
    expected_matrix = [(str(d), str(r)) for d, r in manifest["expected_matrix"]]
    expected_seeds = sorted(int(s) for s in manifest["expected_seeds"])
    expected_arms = list(manifest["expected_arms"])
    ni_margins: Dict[str, float] = {k: float(v) for k, v in manifest["noninferiority_margins"].items()}
    gate_thr = float(manifest.get("gate_threshold", 0.15))

    files = sorted(shards_dir.glob("shard__*.json"))
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    cohort_issues: List[str] = _validate_manifest_contract(manifest)
    seen_keys: set[Tuple[str, str, int]] = set()

    if len(expected_seeds) < 10:
        cohort_issues.append(f"min_10_seeds_required_for_GO:got={len(expected_seeds)}")

    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        shard_errs = _validate_shard_against_manifest(fp, obj, manifest)
        cohort_issues.extend(shard_errs)
        key = (str(obj.get("domain")), str(obj.get("regime")), int(obj.get("seed", -1)))
        if key in seen_keys:
            cohort_issues.append(f"duplicate_shard:{key}")
            continue
        seen_keys.add(key)
        # Only admit structurally valid shards into numeric scoring (prevents KeyError/NaN crashes!)
        if not shard_errs:
            grouped.setdefault((key[0], key[1]), []).append(obj)

    for dom, reg in expected_matrix:
        items = grouped.get((dom, reg), [])
        got_seeds = sorted(int(x["seed"]) for x in items)
        if got_seeds != expected_seeds:
            cohort_issues.append(f"incomplete_cell:{dom}/{reg}:got={got_seeds}")

    cohort_complete = (
        len(cohort_issues) == 0
        and len(seen_keys) == len(expected_matrix) * len(expected_seeds)
    )

    summary_cells: Dict[str, Dict[str, Any]] = {}
    # Store raw per-seed arrays for pooled synthetic NonPoly50D family K1 test (eliminates best-of-two!)
    raw_pen_by_cell: Dict[Tuple[str, str, str, str], np.ndarray] = {}

    for (dom, reg), items in sorted(grouped.items()):
        items.sort(key=lambda x: int(x["seed"]))
        n_seeds = len(items)
        l15_arm = "L15-Stalactite-SCBO"
        mean_gnn = float(
            np.mean([float(x["arms"][l15_arm]["mean_gate_non_null"]) for x in items])
        )
        last_dec_gnn = float(
            np.mean([float(x["arms"][l15_arm]["gate_at_last_decision_non_null"]) for x in items])
        )
        endpoint_gnn = float(
            np.mean([float(x["arms"][l15_arm]["gate_endpoint_refit_non_null"]) for x in items])
        )

        cell: Dict[str, Any] = {
            "n_seeds": n_seeds,
            "seeds": [int(x["seed"]) for x in items],
            "emp_feas_vol_mean": float(np.mean([float(x["emp_feas_vol"]) for x in items])),
            "l15_subspace_dim_mean": float(np.mean([float(x["shared_l15_subspace_dim"]) for x in items])),
            "l15_val_r2_mean": float(np.mean([np.mean(x["shared_l15_val_r2"]) for x in items])),
            "gate_non_null_l15_mean": mean_gnn,
            "gate_at_last_decision_l15_mean": last_dec_gnn,
            "gate_endpoint_refit_l15_mean": endpoint_gnn,
            "by_cost_ratio": {},
        }

        for rkey in COST_RATIO_KEYS:
            arm_tbl: Dict[str, Any] = {}
            for arm in expected_arms:
                snaps = [x["arms"][arm]["cost_snapshots"][rkey] for x in items]
                pen = np.array([float(s["penalized_best_obj"]) for s in snaps], dtype=np.float64)
                raw_pen_by_cell[(dom, reg, rkey, arm)] = pen
                util = np.array([float(s["feasible_utility"]) for s in snaps], dtype=np.float64)
                fnd = np.array([float(s["found_any"]) for s in snaps], dtype=np.float64)
                fr = np.array([float(s["feas_rate"]) for s in snaps], dtype=np.float64)
                feas_objs = [float(s["best_feas_obj"]) for s in snaps if s["best_feas_obj"] is not None]
                ff_steps = [
                    int(x["arms"][arm]["first_feas_step"])
                    for x in items
                    if x["arms"][arm].get("first_feas_step") is not None
                ]
                wall_tot = [float(x["arms"][arm]["wall_sec_total_incl_encoder"]) for x in items]
                arm_tbl[arm] = {
                    "penalized_best_obj_mean": float(np.mean(pen)),
                    "penalized_best_obj_sd": float(np.std(pen, ddof=1)) if n_seeds > 1 else 0.0,
                    "penalized_best_obj_se": float(np.std(pen, ddof=1) / math.sqrt(max(n_seeds, 1)))
                    if n_seeds > 1
                    else 0.0,
                    "feasible_utility_mean": float(np.mean(util)),
                    "found_any_rate": float(np.mean(fnd)),
                    "feas_eval_rate": float(np.mean(fr)),
                    "cond_best_feas_mean": float(np.mean(feas_objs)) if feas_objs else None,
                    "first_feas_step_mean": float(np.mean(ff_steps)) if ff_steps else None,
                    "wall_sec_total_incl_encoder_mean": float(np.mean(wall_tot)),
                    "hi_used_mean": float(np.mean([float(s["hi_used"]) for s in snaps])),
                    "low_used_mean": float(np.mean([float(s["low_used"]) for s in snaps])),
                }

            l15_pen = raw_pen_by_cell[(dom, reg, rkey, "L15-Stalactite-SCBO")]
            nocor_pen = raw_pen_by_cell[(dom, reg, rkey, "L15-NoCorridorGrad")]
            scbo_pen = raw_pen_by_cell[(dom, reg, rkey, "SCBO-q1")]
            saas_pen = raw_pen_by_cell[(dom, reg, rkey, "SAAS-MAP-SCBO")]
            l0_pen = raw_pen_by_cell[(dom, reg, rkey, "Layer0-Gated-CK")]
            hf_pen = raw_pen_by_cell[(dom, reg, rkey, "HardFilter-L15")]
            mf_pen = raw_pen_by_cell[(dom, reg, rkey, "MF-Joint-Matched")]

            c_scbo = _paired_bootstrap_diff(l15_pen, scbo_pen)
            c_saas = _paired_bootstrap_diff(l15_pen, saas_pen)
            c_nocor_scbo = _paired_bootstrap_diff(nocor_pen, scbo_pen)
            c_nocor_saas = _paired_bootstrap_diff(nocor_pen, saas_pen)
            cell["by_cost_ratio"][rkey] = {
                "arms": arm_tbl,
                "contrasts": {
                    "vs_both_pure_hi_IUT": {
                        "pass_both_ci95_gt_0": bool(c_scbo["ci95_low"] > 0.0 and c_saas["ci95_low"] > 0.0),
                        "min_ci95_low": min(c_scbo["ci95_low"], c_saas["ci95_low"]),
                    },
                    "nocor_vs_both_pure_hi_IUT": {
                        "pass_both_ci95_gt_0": bool(
                            c_nocor_scbo["ci95_low"] > 0.0 and c_nocor_saas["ci95_low"] > 0.0
                        ),
                        "min_ci95_low": min(c_nocor_scbo["ci95_low"], c_nocor_saas["ci95_low"]),
                    },
                    "vs_SCBO_q1": c_scbo,
                    "vs_SAAS_MAP_SCBO": c_saas,
                    "vs_L15_NoCorridorGrad": _paired_bootstrap_diff(l15_pen, nocor_pen),
                    "vs_Layer0_Gated_CK": _paired_bootstrap_diff(l15_pen, l0_pen),
                    "vs_HardFilter_L15": _paired_bootstrap_diff(l15_pen, hf_pen),
                    "vs_MF_Joint_Matched": _paired_bootstrap_diff(l15_pen, mf_pen),
                },
            }

        summary_cells.setdefault(dom, {})[reg] = cell

    # Pooled standardized NonPoly50D family IUT (CoupledTrig50D + RotatedRing50D -> ZERO best-of-two!)
    pooled_nonpoly_k1: Dict[str, Any] = {}
    for reg_tag, reg_name in (("R1", "R1_Aligned"), ("R2", "R2_NonlinearShift")):
        k_ct = ("CoupledTrig50D", reg_name, "ratio_100", "L15-Stalactite-SCBO")
        k_rr = ("RotatedRing50D", reg_name, "ratio_100", "L15-Stalactite-SCBO")
        ct_seeds = summary_cells.get("CoupledTrig50D", {}).get(reg_name, {}).get("seeds")
        rr_seeds = summary_cells.get("RotatedRing50D", {}).get(reg_name, {}).get("seeds")
        if (
            k_ct in raw_pen_by_cell
            and k_rr in raw_pen_by_cell
            and ct_seeds is not None
            and ct_seeds == rr_seeds
            and len(ct_seeds) > 0
        ):
            l15_pool = 0.5 * (
                raw_pen_by_cell[k_ct] / SYNTHETIC_POOL_SCALE["CoupledTrig50D"]
                + raw_pen_by_cell[k_rr] / SYNTHETIC_POOL_SCALE["RotatedRing50D"]
            )
            scbo_pool = 0.5 * (
                raw_pen_by_cell[("CoupledTrig50D", reg_name, "ratio_100", "SCBO-q1")]
                / SYNTHETIC_POOL_SCALE["CoupledTrig50D"]
                + raw_pen_by_cell[("RotatedRing50D", reg_name, "ratio_100", "SCBO-q1")]
                / SYNTHETIC_POOL_SCALE["RotatedRing50D"]
            )
            saas_pool = 0.5 * (
                raw_pen_by_cell[("CoupledTrig50D", reg_name, "ratio_100", "SAAS-MAP-SCBO")]
                / SYNTHETIC_POOL_SCALE["CoupledTrig50D"]
                + raw_pen_by_cell[("RotatedRing50D", reg_name, "ratio_100", "SAAS-MAP-SCBO")]
                / SYNTHETIC_POOL_SCALE["RotatedRing50D"]
            )
            c1 = _paired_bootstrap_diff(l15_pool, scbo_pool)
            c2 = _paired_bootstrap_diff(l15_pool, saas_pool)
            pooled_nonpoly_k1[reg_tag] = {
                "pass_both_ci95_gt_0": bool(c1["ci95_low"] > 0.0 and c2["ci95_low"] > 0.0),
                "vs_SCBO_q1": c1,
                "vs_SAAS_MAP_SCBO": c2,
            }

    # Evaluate K1..K5 with full-precision unrounded predicates
    k1_r1_families: set[str] = set()
    k1_r2_families: set[str] = set()
    k1_real_r1_wins, k1_real_r2_wins = [], []
    k1_stochnet_nat50: Dict[str, Any] = {}
    k2_l0_nonpoly, k2_l0_real, k2_nocor_wins = [], [], []
    k3_r2_families: set[str] = set()
    k3_r2_cells: List[str] = []
    k4_mf_matched_wins: List[str] = []
    k5_checks: List[Dict[str, Any]] = []

    if pooled_nonpoly_k1.get("R1", {}).get("pass_both_ci95_gt_0"):
        k1_r1_families.add("NonPoly50D")
    if pooled_nonpoly_k1.get("R2", {}).get("pass_both_ci95_gt_0"):
        k1_r2_families.add("NonPoly50D")

    for dom, reg_map in summary_cells.items():
        fam = DOMAIN_FAMILY_MAP.get(dom, dom)
        is_real = dom in ("Rover56D_MF", "StochNet60D_MF")
        for reg, cell in reg_map.items():
            c100 = cell["by_cost_ratio"]["ratio_100"]["contrasts"]
            c50 = cell["by_cost_ratio"]["ratio_50"]["contrasts"]
            c40 = cell["by_cost_ratio"]["equal_nhi_40"]["contrasts"]
            if dom == "StochNet60D_MF" and not reg.startswith("R3"):
                k1_stochnet_nat50[reg] = c50["vs_both_pure_hi_IUT"]

            if reg.startswith("R1"):
                if is_real and c100["vs_both_pure_hi_IUT"]["pass_both_ci95_gt_0"]:
                    k1_r1_families.add(fam)
                    k1_real_r1_wins.append(f"{dom}:{reg}")
                if c100["vs_Layer0_Gated_CK"]["ci95_low"] > 0.0:
                    (k2_l0_real if is_real else k2_l0_nonpoly).append(f"{dom}:{reg}")
                if c100["nocor_vs_both_pure_hi_IUT"]["pass_both_ci95_gt_0"]:
                    k2_nocor_wins.append(f"{dom}:{reg}")
                if c100["vs_MF_Joint_Matched"]["ci95_low"] > 0.0:
                    k4_mf_matched_wins.append(f"{dom}:{reg}")
            elif reg.startswith("R2"):
                if is_real and c100["vs_both_pure_hi_IUT"]["pass_both_ci95_gt_0"]:
                    k1_r2_families.add(fam)
                    k1_real_r2_wins.append(f"{dom}:{reg}")
                if c100["vs_Layer0_Gated_CK"]["ci95_low"] > 0.0:
                    (k2_l0_real if is_real else k2_l0_nonpoly).append(f"{dom}:{reg}")
                if c100["nocor_vs_both_pure_hi_IUT"]["pass_both_ci95_gt_0"]:
                    k2_nocor_wins.append(f"{dom}:{reg}")
                if c100["vs_HardFilter_L15"]["ci95_low"] > 0.0:
                    k3_r2_families.add(fam)
                    k3_r2_cells.append(f"{dom}:{reg}")
                if c100["vs_MF_Joint_Matched"]["ci95_low"] > 0.0:
                    k4_mf_matched_wins.append(f"{dom}:{reg}")
            elif reg.startswith("R3"):
                # P3-R1-01 FIX: full-precision endpoint & last-decision gate + STRICT fixed NI margin!
                ep_g = float(cell["gate_endpoint_refit_l15_mean"])
                ld_g = float(cell["gate_at_last_decision_l15_mean"])
                gate_ok = (ep_g <= gate_thr) and (ld_g <= gate_thr)
                delta_ni = float(ni_margins[dom])
                ci_lo = float(c40["vs_SCBO_q1"]["ci95_low"])
                ci_hi = float(c40["vs_SCBO_q1"]["ci95_high"])
                ni_pass = ci_lo > -delta_ni
                if not gate_ok:
                    r3_status = "FAIL_GATE_OPEN"
                elif ni_pass:
                    r3_status = "PASS_NONINFERIOR"
                elif ci_hi > -delta_ni:
                    r3_status = "INCONCLUSIVE"
                else:
                    r3_status = "FAIL_HARMFUL"

                k5_checks.append(
                    {
                        "cell": f"{dom}:{reg}",
                        "gate_endpoint_refit_mean": ep_g,
                        "gate_at_last_decision_mean": ld_g,
                        "gate_ok": gate_ok,
                        "fixed_noninferiority_margin": delta_ni,
                        "equal_nhi_40_vs_SCBO_q1_ci": [ci_lo, ci_hi],
                        "noninferiority_pass": ni_pass,
                        "status": r3_status,
                        "equal_cost_ratio_100_vs_SCBO_q1_ci": [
                            float(c100["vs_SCBO_q1"]["ci95_low"]),
                            float(c100["vs_SCBO_q1"]["ci95_high"]),
                        ],
                        "equal_cost_ratio_50_vs_SCBO_q1_ci": [
                            float(c50["vs_SCBO_q1"]["ci95_low"]),
                            float(c50["vs_SCBO_q1"]["ci95_high"]),
                        ],
                    }
                )

    n_r3_expected = sum(1 for _, r in expected_matrix if r.startswith("R3"))
    k1_pass = (
        len(k1_r1_families) >= 2
        and len(k1_r2_families) >= 2
        and (len(k1_real_r1_wins) >= 1 or len(k1_real_r2_wins) >= 1)
    )
    k2_pass = (len(k2_l0_nonpoly) >= 1 and len(k2_l0_real) >= 1)
    k3_pass = len(k3_r2_families) >= 2
    k4_pass = len(k4_mf_matched_wins) >= 2
    k5_pass = (
        len(k5_checks) == n_r3_expected
        and all(x["status"] == "PASS_NONINFERIOR" for x in k5_checks)
    )
    k5_any_inconclusive = any(x["status"] == "INCONCLUSIVE" for x in k5_checks)

    if not cohort_complete:
        overall = "INCOMPLETE_OR_INVALID_COHORT"
    elif k1_pass and k2_pass and k3_pass and k4_pass and k5_pass:
        overall = "GO"
    elif k1_pass and k5_any_inconclusive and not any(
        x["status"] in ("FAIL_GATE_OPEN", "FAIL_HARMFUL") for x in k5_checks
    ):
        overall = "INCONCLUSIVE_K5"
    else:
        overall = "DIAGNOSE_OR_PIVOT"

    kill_gate = {
        "COHORT_COMPLETE": cohort_complete,
        "cohort_issues": cohort_issues,
        "approved_run_id": manifest["run_id"],
        "approved_git_commit": manifest["git_commit"],
        "approved_code_sha256": manifest["code_sha256"],
        "approved_spec_sha256": manifest["spec_sha256"],
        "pooled_nonpoly_k1_IUT": pooled_nonpoly_k1,
        "K1_r1_domain_families": sorted(k1_r1_families),
        "K1_r2_domain_families": sorted(k1_r2_families),
        "K1_real_r1_wins": k1_real_r1_wins,
        "K1_real_r2_wins": k1_real_r2_wins,
        "K1_stochnet_natural_ratio_50_IUT": k1_stochnet_nat50,
        "K2_wholepolicy_layer15_over_layer0_nonpoly": k2_l0_nonpoly,
        "K2_wholepolicy_layer15_over_layer0_real": k2_l0_real,
        "K2_causal_nocor_vs_pure_IUT_wins": k2_nocor_wins,
        "K3_r2_families_over_hardfilter": sorted(k3_r2_families),
        "K3_r2_cells_over_hardfilter": k3_r2_cells,
        "K4_causal_wins_over_MF_Joint_Matched": k4_mf_matched_wins,
        "K5_noninferiority_r3": k5_checks,
        "K1_PASS": k1_pass,
        "K2_PASS": k2_pass,
        "K3_PASS": k3_pass,
        "K4_PASS": k4_pass,
        "K5_PASS": k5_pass,
        "OVERALL_VERDICT": overall,
    }

    return {
        "n_shards_loaded": len(seen_keys),
        "expected_total_shards": len(expected_matrix) * len(expected_seeds),
        "kill_gate_verdict": kill_gate,
        "cells": summary_cells,
    }


def _exec_item_tuple(payload: Tuple[str, str, int, str, int, int, int, int, int, str]) -> str:
    dom, reg, seed, out_dir_s, n_init, n_hi_dual, n_hi_pure, n_low, n_cand, prov_sha = payload
    out_dir = Path(out_dir_s)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"shard__{dom}__{reg}__s{seed:02d}.json"
    expected_budget = {
        "n_init": int(n_init),
        "n_hi_dual": int(n_hi_dual),
        "n_hi_pure": int(n_hi_pure),
        "n_low": int(n_low),
        "n_cand": int(n_cand),
    }
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if (
                prev.get("domain") == dom
                and prev.get("regime") == reg
                and prev.get("seed") == int(seed)
                and prev.get("code_sha256") == prov_sha
                and prev.get("budget_contract") == expected_budget
                and set(prev.get("arms", {}).keys()) == set(ALL_ARMS)
            ):
                return f"[SKIP-VERIFIED] {out_path.name}"
        except Exception:
            pass
    res = run_single_shard(
        domain=dom,
        regime=reg,
        seed=seed,
        n_init=n_init,
        n_hi_dual=n_hi_dual,
        n_hi_pure=n_hi_pure,
        n_low=n_low,
        n_cand=n_cand,
        code_sha256=prov_sha,
    )
    tmp = out_dir / f".{out_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp.write_text(json.dumps(res), encoding="utf-8")
    tmp.replace(out_path)
    return (
        f"[DONE] {dom}/{reg}/s{seed:02d} wall={res['total_shard_wall_sec']:.1f}s "
        f"vol={res['emp_feas_vol']:.5f} r_eff={res['shared_l15_subspace_dim']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Phase 0 Anti-Cheating Kill-Gate Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-shard")
    p_run.add_argument("--domain", required=True)
    p_run.add_argument("--regime", required=True)
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--n-init", type=int, default=10)
    p_run.add_argument("--n-hi-dual", type=int, default=40)
    p_run.add_argument("--n-hi-pure", type=int, default=80)
    p_run.add_argument("--n-low", type=int, default=600)
    p_run.add_argument("--n-cand", type=int, default=600)

    p_rng = sub.add_parser("run-range")
    p_rng.add_argument("--jobs-file", required=True)
    p_rng.add_argument("--start", type=int, required=True)
    p_rng.add_argument("--end", type=int, required=True)
    p_rng.add_argument("--workers", type=int, default=1)
    p_rng.add_argument("--out-dir", required=True)
    p_rng.add_argument("--n-init", type=int, default=10)
    p_rng.add_argument("--n-hi-dual", type=int, default=40)
    p_rng.add_argument("--n-hi-pure", type=int, default=80)
    p_rng.add_argument("--n-low", type=int, default=600)
    p_rng.add_argument("--n-cand", type=int, default=600)

    p_agg = sub.add_parser("aggregate")
    p_agg.add_argument("--shards-dir", required=True)
    p_agg.add_argument("--manifest-json", required=True)
    p_agg.add_argument("--out-json", required=True)

    args = parser.parse_args()
    prov_sha = compute_code_provenance_sha256()

    if args.cmd == "run-shard":
        msg = _exec_item_tuple(
            (
                args.domain,
                args.regime,
                args.seed,
                args.out_dir,
                args.n_init,
                args.n_hi_dual,
                args.n_hi_pure,
                args.n_low,
                args.n_cand,
                prov_sha,
            )
        )
        print(msg, flush=True)
    elif args.cmd == "run-range":
        raw_lines = [
            ln.strip()
            for ln in Path(args.jobs_file).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        slice_items = [json.loads(ln) for ln in raw_lines[args.start : args.end]]
        payloads = [
            (
                it["domain"],
                it["regime"],
                int(it["seed"]),
                args.out_dir,
                args.n_init,
                args.n_hi_dual,
                args.n_hi_pure,
                args.n_low,
                args.n_cand,
                prov_sha,
            )
            for it in slice_items
        ]
        n_w = max(1, min(int(args.workers), len(payloads)))
        done_cnt = 0
        total = len(payloads)
        if n_w == 1:
            for p in payloads:
                msg = _exec_item_tuple(p)
                done_cnt += 1
                print(f"SCHEDULEURM_PROGRESS {done_cnt}/{total} {msg}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=n_w) as pool:
                for msg in pool.map(_exec_item_tuple, payloads):
                    done_cnt += 1
                    print(f"SCHEDULEURM_PROGRESS {done_cnt}/{total} {msg}", flush=True)
    else:
        manifest = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))
        agg = aggregate_shards(Path(args.shards_dir), manifest=manifest)
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(agg, indent=2)
        out_p.write_text(payload, encoding="utf-8")
        sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        print(
            f"[AGGREGATED] shards={agg['n_shards_loaded']}/{agg['expected_total_shards']} "
            f"verdict={agg['kill_gate_verdict']['OVERALL_VERDICT']} sha256={sha} -> {out_p}",
            flush=True,
        )


if __name__ == "__main__":
    main()
