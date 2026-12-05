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
GIT_HEX_RE = re.compile(r"[0-9a-f]{7,40}")

# Frozen Phase 0 benchmark contracts: (dim, n_con, f_infeas_ceiling)
DOMAIN_SPECS: Dict[str, Tuple[int, int, float]] = {
    "CoupledTrig50D": (50, 4, 6.0),
    "RotatedRing50D": (50, 4, 6.0),
    "Rover56D_MF": (56, 3, 38.0),
    "StochNet60D_MF": (60, 4, 120.0),
}

REQUIRED_R3_CELLS: Tuple[Tuple[str, str], ...] = (
    ("CoupledTrig50D", "R3_Garbage"),
    ("RotatedRing50D", "R3_Garbage"),
    ("Rover56D_MF", "R3_WrongMap"),
    ("StochNet60D_MF", "R3_MismatchedDist"),
)

GATED_ARMS: Tuple[str, ...] = (
    "L15-Stalactite-SCBO",
    "L15-NoCorridorGrad",
    "Layer0-Gated-CK",
    "MF-Joint-Matched",
)


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_strict_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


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


def _reconstruct_snapshot_from_raw(
    f_arr: np.ndarray, G_arr: np.ndarray, k: int, exp_lo: int, ceil_v: float
) -> Dict[str, Any]:
    """Recompute exact OracleMeter cost-prefix snapshot directly from raw `(f_hi, G_hi)`."""
    if k <= 0:
        return {
            "hi_used": 0,
            "low_used": 0,
            "found_any": 0.0,
            "best_feas_obj": None,
            "penalized_best_obj": float(ceil_v + 10.0),
            "feasible_utility": 0.0,
            "feas_rate": 0.0,
        }
    fp = f_arr[:k]
    gp = G_arr[:k]
    is_feas = np.max(gp, axis=1) <= 0.0
    n_feas = int(np.sum(is_feas))
    if n_feas > 0:
        best_feas: Optional[float] = float(np.min(fp[is_feas]))
        pen_obj = float(best_feas)
        feas_util = max(0.0, float(ceil_v) - float(best_feas))
        found_any = 1.0
    else:
        best_feas = None
        min_viol = float(np.min(np.sum(np.maximum(gp, 0.0), axis=1)))
        pen_obj = float(ceil_v) + min_viol
        feas_util = 0.0
        found_any = 0.0
    return {
        "hi_used": int(k),
        "low_used": int(exp_lo),
        "found_any": found_any,
        "best_feas_obj": best_feas,
        "penalized_best_obj": pen_obj,
        "feasible_utility": feas_util,
        "feas_rate": float(n_feas) / float(k),
    }


def _parse_strict_float_array(
    raw: Any, expected_shape: Tuple[int, ...], label: str
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Parse nested list into exact float64 ndarray rejecting empty-width, ragged, bool, or non-finite values."""
    if not isinstance(raw, list):
        return None, f"not_a_list:{label}"
    if len(raw) != expected_shape[0]:
        return None, f"shape0_mismatch:{label}:{len(raw)}!={expected_shape[0]}"
    if len(expected_shape) == 1:
        if not all(_is_strict_finite_num(v) for v in raw):
            return None, f"nonfinite_or_badtype:{label}"
        arr = np.asarray(raw, dtype=np.float64)
    elif len(expected_shape) == 2:
        c = expected_shape[1]
        for row in raw:
            if not isinstance(row, list) or len(row) != c or not all(_is_strict_finite_num(v) for v in row):
                return None, f"shape2d_or_nonfinite:{label}"
        arr = np.asarray(raw, dtype=np.float64)
    elif len(expected_shape) == 3:
        d1, d2 = expected_shape[1], expected_shape[2]
        for mat in raw:
            if not isinstance(mat, list) or len(mat) != d1:
                return None, f"shape3d_mismatch:{label}"
            for row in mat:
                if not isinstance(row, list) or len(row) != d2 or not all(_is_strict_finite_num(v) for v in row):
                    return None, f"shape3d_or_nonfinite:{label}"
        arr = np.asarray(raw, dtype=np.float64)
    else:
        return None, f"unsupported_ndim:{label}"
    if arr.shape != expected_shape or not np.all(np.isfinite(arr)):
        return None, f"final_shape_or_nonfinite:{label}"
    return arr, None


def _validate_manifest_contract(
    manifest: Any,
    *,
    verify_live_digests: bool = False,
    root_dir: Path = ROOT_DIR,
) -> List[str]:
    """Fail-closed validation of frozen Phase 0 manifest scope, budgets, R3 cells, and digests (P3-R2-02)."""
    if not isinstance(manifest, dict):
        return ["manifest_not_a_dict"]
    errs: List[str] = []
    if not _is_strict_int(manifest.get("schema_version")) or manifest.get("schema_version") != 2:
        errs.append(f"invalid_manifest_schema_version:{manifest.get('schema_version')!r}")
    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        errs.append("invalid_manifest_run_id")
    git_commit = manifest.get("git_commit")
    if not isinstance(git_commit, str) or GIT_HEX_RE.fullmatch(git_commit) is None:
        errs.append(f"invalid_manifest_git_commit:{git_commit!r}")

    code_sha = manifest.get("code_sha256")
    spec_sha = manifest.get("spec_sha256")
    if not isinstance(code_sha, str) or SHA256_HEX_RE.fullmatch(code_sha) is None:
        errs.append(f"invalid_manifest_code_sha256:{code_sha!r}")
    elif verify_live_digests and code_sha != compute_code_provenance_sha256(root_dir):
        errs.append("manifest_code_sha256_differs_from_live_snapshot")

    if not isinstance(spec_sha, str) or SHA256_HEX_RE.fullmatch(spec_sha) is None:
        errs.append(f"invalid_manifest_spec_sha256:{spec_sha!r}")
    elif verify_live_digests and spec_sha != compute_spec_sha256(root_dir):
        errs.append("manifest_spec_sha256_differs_from_live_snapshot")

    raw_mat = manifest.get("expected_matrix")
    parsed_mat: List[Tuple[str, str]] = []
    if isinstance(raw_mat, list) and all(
        isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[0], str) and isinstance(p[1], str)
        for p in raw_mat
    ):
        parsed_mat = [(p[0], p[1]) for p in raw_mat]
    if parsed_mat != list(PHASE0_MATRIX):
        errs.append(f"manifest_expected_matrix_mismatch:len={len(parsed_mat)}")
    for r3_cell in REQUIRED_R3_CELLS:
        if r3_cell not in parsed_mat:
            errs.append(f"manifest_missing_required_r3_cell:{r3_cell[0]}/{r3_cell[1]}")

    raw_arms = manifest.get("expected_arms")
    if not isinstance(raw_arms, list) or raw_arms != list(ALL_ARMS):
        errs.append("manifest_expected_arms_mismatch")

    bc = manifest.get("budget_contract")
    if (
        not isinstance(bc, dict)
        or set(bc.keys()) != set(DEFAULT_BUDGET_CONTRACT.keys())
        or not all(_is_strict_int(bc[k]) and bc[k] == DEFAULT_BUDGET_CONTRACT[k] for k in DEFAULT_BUDGET_CONTRACT)
    ):
        errs.append("manifest_budget_contract_mismatch")

    seeds = manifest.get("expected_seeds")
    if (
        not isinstance(seeds, list)
        or not all(_is_strict_int(s) and s >= 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
        or len(seeds) < 10
    ):
        errs.append("manifest_invalid_expected_seeds")

    ni = manifest.get("noninferiority_margins")
    if (
        not isinstance(ni, dict)
        or set(ni.keys()) != set(FIXED_NI_MARGINS.keys())
        or not all(_is_strict_finite_num(ni[k]) and float(ni[k]) == FIXED_NI_MARGINS[k] for k in FIXED_NI_MARGINS)
    ):
        errs.append("manifest_noninferiority_margins_tampered")

    gthr = manifest.get("gate_threshold")
    if not _is_strict_finite_num(gthr) or float(gthr) != 0.15:
        errs.append("manifest_gate_threshold_tampered")
    return errs


def _validate_and_reconstruct_shard(
    fp: Path, obj: Any, manifest: Dict[str, Any]
) -> Tuple[List[str], Optional[Dict[str, Any]]]:
    """Fail-closed validation + raw-receipt snapshot & gate reconstruction for one shard (P3-R2-01)."""
    if not isinstance(obj, dict):
        return [f"shard_not_dict:{fp.name}"], None
    errs: List[str] = []
    if not _is_strict_int(obj.get("schema_version")) or obj.get("schema_version") != 3:
        errs.append(f"invalid_shard_schema_version:{fp.name}")

    dom = obj.get("domain")
    reg = obj.get("regime")
    seed = obj.get("seed")
    if not isinstance(dom, str) or not isinstance(reg, str) or (dom, reg) not in PHASE0_MATRIX:
        errs.append(f"invalid_domain_regime:{fp.name}:{dom}/{reg}")
        return errs, None
    if not _is_strict_int(seed) or seed not in manifest["expected_seeds"]:
        errs.append(f"invalid_seed:{fp.name}:{seed!r}")
        return errs, None

    expected_fname = f"shard__{dom}__{reg}__s{seed:02d}.json"
    if fp.name != expected_fname:
        errs.append(f"filename_identity_mismatch:{fp.name}!=expected:{expected_fname}")

    if obj.get("code_sha256") != manifest["code_sha256"]:
        errs.append(f"code_sha256_mismatch:{fp.name}")

    exp_bc = manifest["budget_contract"]
    got_bc = obj.get("budget_contract")
    if (
        not isinstance(got_bc, dict)
        or set(got_bc.keys()) != set(exp_bc.keys())
        or not all(_is_strict_int(got_bc[k]) and got_bc[k] == exp_bc[k] for k in exp_bc)
    ):
        errs.append(f"budget_contract_mismatch:{fp.name}")
        return errs, None

    for top_num in ("emp_feas_vol", "shared_l15_subspace_dim"):
        if not _is_strict_finite_num(obj.get(top_num)):
            errs.append(f"nonfinite_meta:{fp.name}:{top_num}")
    val_r2_arr, r2_err = _parse_strict_float_array(
        obj.get("shared_l15_val_r2"), (DOMAIN_SPECS[dom][1],), f"{fp.name}:shared_l15_val_r2"
    )
    if r2_err is not None:
        errs.append(r2_err)

    arms = obj.get("arms")
    exp_arms = manifest["expected_arms"]
    if not isinstance(arms, dict) or set(arms.keys()) != set(exp_arms):
        errs.append(f"arms_set_mismatch:{fp.name}")
        return errs, None

    exp_dim, exp_ncon, ceil_v = DOMAIN_SPECS[dom]
    n_init = int(exp_bc["n_init"])
    n_dual_steps = int(exp_bc["n_hi_dual"]) - n_init
    ref_x_init: Optional[np.ndarray] = None
    verified_arms: Dict[str, Dict[str, Any]] = {}

    for arm in exp_arms:
        ar = arms[arm]
        if not isinstance(ar, dict):
            errs.append(f"arm_not_dict:{fp.name}:{arm}")
            continue
        is_pure = arm in PURE_HI_ARMS
        exp_hi = int(exp_bc["n_hi_pure"] if is_pure else exp_bc["n_hi_dual"])
        exp_lo = 0 if is_pure else int(exp_bc["n_low"])
        if (
            not _is_strict_int(ar.get("n_highfi_calls"))
            or ar.get("n_highfi_calls") != exp_hi
            or not _is_strict_int(ar.get("n_lowfi_calls"))
            or ar.get("n_lowfi_calls") != exp_lo
        ):
            errs.append(f"oracle_call_count_mismatch:{fp.name}:{arm}")

        wall_tot = ar.get("wall_sec_total_incl_encoder")
        if not _is_strict_finite_num(wall_tot) or float(wall_tot) < 0.0:
            errs.append(f"invalid_wall_sec:{fp.name}:{arm}")

        receipt = ar.get("raw_receipt")
        if not isinstance(receipt, dict):
            errs.append(f"missing_raw_receipt:{fp.name}:{arm}")
            continue

        x_arr, x_err = _parse_strict_float_array(receipt.get("X_hi"), (exp_hi, exp_dim), f"{fp.name}:{arm}:X_hi")
        f_arr, f_err = _parse_strict_float_array(receipt.get("f_hi"), (exp_hi,), f"{fp.name}:{arm}:f_hi")
        g_arr, g_err = _parse_strict_float_array(receipt.get("G_hi"), (exp_hi, exp_ncon), f"{fp.name}:{arm}:G_hi")
        if x_err or f_err or g_err or x_arr is None or f_arr is None or g_arr is None:
            for e in (x_err, f_err, g_err):
                if e:
                    errs.append(e)
            continue

        # Verify shared initial design across all 7 arms within the shard
        if ref_x_init is None:
            ref_x_init = x_arr[:n_init]
        elif not np.allclose(x_arr[:n_init], ref_x_init, atol=1e-12, rtol=0.0):
            errs.append(f"shared_x_init_mismatch:{fp.name}:{arm}")

        # Verify no feasible observation exceeds the domain ceiling
        feas_mask = np.max(g_arr, axis=1) <= 0.0
        if np.any(feas_mask) and float(np.max(f_arr[feas_mask])) > ceil_v + 1e-12:
            errs.append(f"feasible_obj_exceeds_ceiling:{fp.name}:{arm}")

        # Recompute & reconcile gate summaries directly from validated weight vectors (P3-R2-01)
        rec_mean_g: Optional[float] = None
        rec_ld_g: Optional[float] = None
        rec_ep_g: Optional[float] = None
        if arm in GATED_ARMS:
            ep_w, ep_err = _parse_strict_float_array(
                ar.get("endpoint_gate_weights"), (exp_ncon, 3), f"{fp.name}:{arm}:endpoint_gate_weights"
            )
            hist_w, hist_err = _parse_strict_float_array(
                ar.get("gate_weights_history"), (n_dual_steps, exp_ncon, 3), f"{fp.name}:{arm}:gate_weights_history"
            )
            if ep_err or hist_err or ep_w is None or hist_w is None:
                for e in (ep_err, hist_err):
                    if e:
                        errs.append(e)
            else:
                if (
                    np.any(ep_w < -1e-12)
                    or np.any(ep_w > 1.0 + 1e-12)
                    or not np.allclose(np.sum(ep_w, axis=1), 1.0, atol=1e-5, rtol=0.0)
                    or np.any(hist_w < -1e-12)
                    or np.any(hist_w > 1.0 + 1e-12)
                    or not np.allclose(np.sum(hist_w, axis=2), 1.0, atol=1e-5, rtol=0.0)
                ):
                    errs.append(f"invalid_gate_simplex_weights:{fp.name}:{arm}")
                else:
                    rec_ep_g = float(np.mean(1.0 - ep_w[:, 0]))
                    rec_ld_g = float(np.mean(1.0 - hist_w[-1, :, 0]))
                    rec_mean_g = float(np.mean(1.0 - hist_w[:, :, 0]))
                    for gfield, rec_val in (
                        ("gate_endpoint_refit_non_null", rec_ep_g),
                        ("gate_at_last_decision_non_null", rec_ld_g),
                        ("mean_gate_non_null", rec_mean_g),
                    ):
                        gv = ar.get(gfield)
                        if not _is_strict_finite_num(gv) or abs(float(gv) - rec_val) > 1e-9:
                            errs.append(
                                f"gate_summary_mismatch:{fp.name}:{arm}:{gfield}:cached={gv!r}!=recomputed={rec_val:.12g}"
                            )

        # Recompute & reconcile ALL cost-prefix snapshots directly from raw (f_hi, G_hi) (P3-R2-01)
        snaps = ar.get("cost_snapshots")
        if not isinstance(snaps, dict):
            errs.append(f"missing_cost_snapshots:{fp.name}:{arm}")
            continue
        reconstructed_snaps: Dict[str, Dict[str, Any]] = {}
        for rkey in COST_RATIO_KEYS:
            sn = snaps.get(rkey)
            if not isinstance(sn, dict):
                errs.append(f"missing_snapshot:{fp.name}:{arm}:{rkey}")
                continue
            exp_snap_hi, exp_snap_lo = _expected_snapshot_usage(rkey, is_pure, exp_bc)
            got_hi = sn.get("hi_used")
            got_lo = sn.get("low_used")
            if (
                not _is_strict_int(got_hi)
                or got_hi != exp_snap_hi
                or not _is_strict_int(got_lo)
                or got_lo != exp_snap_lo
            ):
                errs.append(
                    f"snapshot_budget_mismatch:{fp.name}:{arm}:{rkey}:"
                    f"got=({got_hi!r},{got_lo!r})!=exp=({exp_snap_hi},{exp_snap_lo})"
                )
                continue
            rec_sn = _reconstruct_snapshot_from_raw(f_arr, g_arr, exp_snap_hi, exp_snap_lo, ceil_v)
            for sfield in ("found_any", "penalized_best_obj", "feasible_utility", "feas_rate"):
                cv = sn.get(sfield)
                if not _is_strict_finite_num(cv) or abs(float(cv) - float(rec_sn[sfield])) > 1e-9:
                    errs.append(
                        f"snapshot_value_mismatch:{fp.name}:{arm}:{rkey}:{sfield}:cached={cv!r}!=raw={rec_sn[sfield]:.12g}"
                    )
            c_bfo = sn.get("best_feas_obj")
            r_bfo = rec_sn["best_feas_obj"]
            if r_bfo is None:
                if c_bfo is not None:
                    errs.append(f"snapshot_best_feas_mismatch:{fp.name}:{arm}:{rkey}:cached={c_bfo!r}!=None")
            elif not _is_strict_finite_num(c_bfo) or abs(float(c_bfo) - float(r_bfo)) > 1e-9:
                errs.append(f"snapshot_best_feas_mismatch:{fp.name}:{arm}:{rkey}:cached={c_bfo!r}!=raw={r_bfo:.12g}")
            reconstructed_snaps[rkey] = rec_sn

        ff_idx = np.where(feas_mask)[0]
        rec_ff_step = int(ff_idx[0] + 1) if len(ff_idx) > 0 else None
        verified_arms[arm] = {
            "wall_sec_total_incl_encoder": float(wall_tot) if _is_strict_finite_num(wall_tot) else 0.0,
            "first_feas_step": rec_ff_step,
            "mean_gate_non_null": rec_mean_g,
            "gate_at_last_decision_non_null": rec_ld_g,
            "gate_endpoint_refit_non_null": rec_ep_g,
            "cost_snapshots": reconstructed_snaps,
        }

    if errs:
        return errs, None

    return [], {
        "domain": dom,
        "regime": reg,
        "seed": seed,
        "emp_feas_vol": float(obj["emp_feas_vol"]),
        "shared_l15_subspace_dim": float(obj["shared_l15_subspace_dim"]),
        "shared_l15_val_r2": val_r2_arr.tolist() if val_r2_arr is not None else [],
        "arms": verified_arms,
    }


def aggregate_shards(
    shards_dir: Path,
    manifest: Dict[str, Any],
    *,
    verify_live_digests: bool = False,
    root_dir: Path = ROOT_DIR,
) -> Dict[str, Any]:
    """Fail-closed manifest-bound aggregation and K1-K5 Kill-Gate evaluation (P3-R1-01/04/05, P3-R2-01/02)."""
    manifest_errs = _validate_manifest_contract(
        manifest, verify_live_digests=verify_live_digests, root_dir=root_dir
    )
    if manifest_errs:
        return {
            "n_shards_loaded": 0,
            "expected_total_shards": len(PHASE0_MATRIX) * 10,
            "kill_gate_verdict": {
                "COHORT_COMPLETE": False,
                "cohort_issues": manifest_errs,
                "approved_run_id": manifest.get("run_id") if isinstance(manifest, dict) else None,
                "approved_git_commit": manifest.get("git_commit") if isinstance(manifest, dict) else None,
                "approved_code_sha256": manifest.get("code_sha256") if isinstance(manifest, dict) else None,
                "approved_spec_sha256": manifest.get("spec_sha256") if isinstance(manifest, dict) else None,
                "K1_PASS": False,
                "K2_PASS": False,
                "K3_PASS": False,
                "K4_PASS": False,
                "K5_PASS": False,
                "OVERALL_VERDICT": "INCOMPLETE_OR_INVALID_COHORT",
            },
            "cells": {},
        }

    expected_matrix = [(str(d), str(r)) for d, r in manifest["expected_matrix"]]
    expected_seeds = sorted(int(s) for s in manifest["expected_seeds"])
    expected_arms = list(manifest["expected_arms"])
    ni_margins: Dict[str, float] = {k: float(v) for k, v in manifest["noninferiority_margins"].items()}
    gate_thr = float(manifest["gate_threshold"])

    files = sorted(shards_dir.glob("shard__*.json"))
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    cohort_issues: List[str] = []
    seen_keys: set[Tuple[str, str, int]] = set()

    for fp in files:
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as exc:
            cohort_issues.append(f"json_parse_error:{fp.name}:{type(exc).__name__}")
            continue
        shard_errs, verified = _validate_and_reconstruct_shard(fp, obj, manifest)
        cohort_issues.extend(shard_errs)
        if isinstance(obj, dict):
            s_raw = obj.get("seed")
            key = (str(obj.get("domain")), str(obj.get("regime")), s_raw if _is_strict_int(s_raw) else -1)
            if key in seen_keys:
                cohort_issues.append(f"duplicate_shard:{key}")
                continue
            seen_keys.add(key)
            if verified is not None:
                grouped.setdefault((key[0], key[1]), []).append(verified)

    for dom, reg in expected_matrix:
        items = grouped.get((dom, reg), [])
        got_seeds = sorted(int(x["seed"]) for x in items)
        if got_seeds != expected_seeds:
            cohort_issues.append(f"incomplete_cell:{dom}/{reg}:got={got_seeds}")

    cohort_complete = (
        len(cohort_issues) == 0
        and len(seen_keys) == len(expected_matrix) * len(expected_seeds)
        and sum(len(v) for v in grouped.values()) == len(expected_matrix) * len(expected_seeds)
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

    req_r3_labels = {f"{d}:{r}" for d, r in REQUIRED_R3_CELLS}
    k1_pass = (
        len(k1_r1_families) >= 2
        and len(k1_r2_families) >= 2
        and (len(k1_real_r1_wins) >= 1 or len(k1_real_r2_wins) >= 1)
    )
    k2_pass = (len(k2_l0_nonpoly) >= 1 and len(k2_l0_real) >= 1)
    k3_pass = len(k3_r2_families) >= 2
    k4_pass = len(k4_mf_matched_wins) >= 2
    k5_pass = (
        {x["cell"] for x in k5_checks} == req_r3_labels
        and len(k5_checks) == len(REQUIRED_R3_CELLS)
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
        manifest_bytes = Path(args.manifest_json).read_bytes()
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        agg = aggregate_shards(
            Path(args.shards_dir), manifest=manifest, verify_live_digests=True
        )
        agg["kill_gate_verdict"]["manifest_file_sha256"] = manifest_sha
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(agg, indent=2)
        out_p.write_text(payload, encoding="utf-8")
        sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        print(
            f"[AGGREGATED] shards={agg['n_shards_loaded']}/{agg['expected_total_shards']} "
            f"verdict={agg['kill_gate_verdict']['OVERALL_VERDICT']} "
            f"manifest_sha={manifest_sha[:16]} summary_sha={sha} -> {out_p}",
            flush=True,
        )


if __name__ == "__main__":
    main()
