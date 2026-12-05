"""Phase 0 Anti-Cheating Kill-Gate Runner & Fail-Closed Aggregator for Paper 3 (`Latent_Stalactite_BO`).

Strict single-threaded execution per worker (`OMP/MKL/OpenBLAS/NUMEXPR=1`, Torch intra+interop=1),
designed for `node001-node006` via `scheduleurm` (`submit-cpu-batch`, `vram=0`).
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
from src.optimizers.arms import ALL_ARMS, run_arm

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

COST_RATIO_KEYS: Tuple[str, ...] = (
    "ratio_500",
    "ratio_100",
    "ratio_50",
    "ratio_30",
    "ratio_15",
    "equal_nhi_40",
)


def compute_code_provenance_sha256() -> str:
    """Deterministic SHA-256 over all core production Python files under src/ and experiments/."""
    h = hashlib.sha256()
    files: List[Path] = []
    for sub in ("src", "experiments"):
        base = ROOT_DIR / sub
        if base.exists():
            for p in sorted(base.rglob("*.py")):
                if "__pycache__" not in p.parts:
                    files.append(p)
    for p in sorted(files):
        rel = p.relative_to(ROOT_DIR).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:16]


def run_single_shard(
    domain: str,
    regime: str,
    seed: int,
    n_init: int = 10,
    n_hi_dual: int = 40,
    n_hi_pure: int = 80,
    n_low: int = 600,
    n_cand: int = 800,
    code_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all 6 matched arms on one (domain, regime, seed) instance."""
    t0 = time.perf_counter()
    prov_sha = code_sha256 or compute_code_provenance_sha256()
    bench = build_benchmark(domain, regime, seed)

    # Pre-sample shared X_low (power-of-2 Sobol slice) and fit ONE shared L15ManifoldEncoder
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
    for arm in ALL_ARMS:
        use_shared = arm in ("HardFilter-L15", "L15-Stalactite-SCBO", "MF-Joint-L15")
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
            shared_lowfi_data=((X_low, f_low_ref, G_low_ref) if arm not in ("SCBO", "SAAS-SCBO") else None),
        )
        arm_results[arm] = res

    return {
        "schema_version": 2,
        "code_sha256": prov_sha,
        "domain": domain,
        "regime": regime,
        "seed": int(seed),
        "dim": bench.dim,
        "n_con": bench.n_con,
        "f_infeas_ceiling": bench.f_infeas_ceiling,
        "natural_cost_ratio": bench.natural_cost_ratio,
        "emp_feas_vol": round(emp_feas_vol, 6),
        "shared_l15_fit_sec": round(enc_sec, 3),
        "shared_l15_subspace_dim": int(shared_enc.subspace_dim),
        "shared_l15_val_r2": [round(float(v), 4) for v in shared_enc.val_r2]
        if shared_enc.val_r2 is not None
        else [],
        "budget_contract": {
            "n_init": int(n_init),
            "n_hi_dual": int(n_hi_dual),
            "n_hi_pure": int(n_hi_pure),
            "n_low": int(n_low),
            "n_cand": int(n_cand),
        },
        "total_shard_wall_sec": round(float(time.perf_counter() - t0), 3),
        "arms": arm_results,
    }


def _paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    """Compute paired statistics for `diff = b - a` (positive means `a` has LOWER cost than `b`)."""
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

    mean_d = float(np.mean(diffs))
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))
    out: Dict[str, Any] = {
        "mean_reduction_over_baseline": round(mean_d, 6),
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
        "wilcoxon_p": round(p_val, 6) if p_val is not None else None,
        "win_tie_loss": (
            f"{int(np.sum(diffs > 1e-9))}-{int(np.sum(np.abs(diffs) <= 1e-9))}-{int(np.sum(diffs < -1e-9))}"
        ),
    }
    if wilcoxon_note is not None:
        out["wilcoxon_note"] = wilcoxon_note
    return out


def aggregate_shards(
    shards_dir: Path,
    expected_seeds: Sequence[int] = tuple(range(10)),
    expected_matrix: Sequence[Tuple[str, str]] = tuple(PHASE0_MATRIX),
) -> Dict[str, Any]:
    """Fail-closed cohort verification, equal-cost summary, and IUT K1-K5 Kill-Gate verdict (P0-5 FIX)."""
    files = sorted(shards_dir.glob("shard__*.json"))
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    cohort_issues: List[str] = []
    seen_keys: set[Tuple[str, str, int]] = set()
    code_hashes: set[str] = set()
    budget_signatures: set[str] = set()

    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        key = (obj["domain"], obj["regime"], int(obj["seed"]))
        if key in seen_keys:
            cohort_issues.append(f"duplicate_shard:{key}")
            continue
        seen_keys.add(key)
        code_hashes.add(str(obj.get("code_sha256", "MISSING")))
        budget_signatures.add(json.dumps(obj.get("budget_contract", {}), sort_keys=True))
        grouped.setdefault((obj["domain"], obj["regime"]), []).append(obj)

    if len(code_hashes) != 1 or "MISSING" in code_hashes:
        cohort_issues.append(f"inconsistent_or_missing_code_sha256:{sorted(code_hashes)}")
    if len(budget_signatures) != 1:
        cohort_issues.append(f"inconsistent_budget_contract:{len(budget_signatures)}")

    exp_seed_set = sorted(int(s) for s in expected_seeds)
    for dom, reg in expected_matrix:
        items = grouped.get((dom, reg), [])
        got_seeds = sorted(int(x["seed"]) for x in items)
        if got_seeds != exp_seed_set:
            cohort_issues.append(f"incomplete_cell:{dom}/{reg}:got={got_seeds}")

    cohort_complete = len(cohort_issues) == 0 and len(seen_keys) == len(expected_matrix) * len(exp_seed_set)

    summary_cells: Dict[str, Dict[str, Any]] = {}
    for (dom, reg), items in sorted(grouped.items()):
        items.sort(key=lambda x: int(x["seed"]))
        n_seeds = len(items)
        mean_gnn = float(
            np.mean(
                [
                    x["arms"]["L15-Stalactite-SCBO"]["mean_gate_non_null"]
                    for x in items
                    if x["arms"]["L15-Stalactite-SCBO"]["mean_gate_non_null"] is not None
                ]
            )
        )
        final_gnn = float(
            np.mean(
                [
                    x["arms"]["L15-Stalactite-SCBO"]["final_gate_non_null"]
                    for x in items
                    if x["arms"]["L15-Stalactite-SCBO"]["final_gate_non_null"] is not None
                ]
            )
        )
        cell: Dict[str, Any] = {
            "n_seeds": n_seeds,
            "seeds": [int(x["seed"]) for x in items],
            "emp_feas_vol_mean": round(float(np.mean([x["emp_feas_vol"] for x in items])), 6),
            "l15_subspace_dim_mean": round(
                float(np.mean([x["shared_l15_subspace_dim"] for x in items])), 2
            ),
            "l15_val_r2_mean": round(
                float(np.mean([np.mean(x["shared_l15_val_r2"]) for x in items])), 4
            ),
            "gate_non_null_l15_mean": mean_gnn,
            "gate_non_null_l15_final": final_gnn,
            "by_cost_ratio": {},
        }

        for rkey in COST_RATIO_KEYS:
            arm_tbl: Dict[str, Any] = {}
            for arm in ALL_ARMS:
                snaps = [x["arms"][arm]["cost_snapshots"][rkey] for x in items]
                pen = np.array([s["penalized_best_obj"] for s in snaps], dtype=np.float64)
                util = np.array([s["feasible_utility"] for s in snaps], dtype=np.float64)
                fnd = np.array([s["found_any"] for s in snaps], dtype=np.float64)
                fr = np.array([s["feas_rate"] for s in snaps], dtype=np.float64)
                feas_objs = [s["best_feas_obj"] for s in snaps if s["best_feas_obj"] is not None]
                arm_tbl[arm] = {
                    "penalized_best_obj_mean": round(float(np.mean(pen)), 4),
                    "penalized_best_obj_sd": round(float(np.std(pen, ddof=1)), 4) if n_seeds > 1 else 0.0,
                    "penalized_best_obj_se": round(float(np.std(pen, ddof=1) / math.sqrt(max(n_seeds, 1))), 4)
                    if n_seeds > 1
                    else 0.0,
                    "feasible_utility_mean": round(float(np.mean(util)), 4),
                    "found_any_rate": round(float(np.mean(fnd)), 4),
                    "feas_eval_rate": round(float(np.mean(fr)), 4),
                    "cond_best_feas_mean": round(float(np.mean(feas_objs)), 4) if feas_objs else None,
                    "hi_used_mean": round(float(np.mean([s["hi_used"] for s in snaps])), 1),
                    "low_used_mean": round(float(np.mean([s["low_used"] for s in snaps])), 1),
                }

            l15_pen = np.array(
                [x["arms"]["L15-Stalactite-SCBO"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            scbo_pen = np.array(
                [x["arms"]["SCBO"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            saas_pen = np.array(
                [x["arms"]["SAAS-SCBO"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            l0_pen = np.array(
                [x["arms"]["Layer0-Gated-CK"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            hf_pen = np.array(
                [x["arms"]["HardFilter-L15"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            mf_pen = np.array(
                [x["arms"]["MF-Joint-L15"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )

            c_scbo = _paired_bootstrap_diff(l15_pen, scbo_pen)
            c_saas = _paired_bootstrap_diff(l15_pen, saas_pen)
            cell["by_cost_ratio"][rkey] = {
                "arms": arm_tbl,
                "contrasts": {
                    # Intersection-Union Test (IUT): passes ONLY if BOTH prespecified pure-hi CIs > 0!
                    "vs_both_pure_hi_IUT": {
                        "pass_both_ci95_gt_0": bool(c_scbo["ci95_low"] > 0.0 and c_saas["ci95_low"] > 0.0),
                        "min_ci95_low": min(c_scbo["ci95_low"], c_saas["ci95_low"]),
                    },
                    "vs_SCBO": c_scbo,
                    "vs_SAAS_SCBO": c_saas,
                    "vs_Layer0_Gated_CK": _paired_bootstrap_diff(l15_pen, l0_pen),
                    "vs_HardFilter_L15": _paired_bootstrap_diff(l15_pen, hf_pen),
                    "vs_MF_Joint_L15": _paired_bootstrap_diff(l15_pen, mf_pen),
                },
            }

        summary_cells.setdefault(dom, {})[reg] = cell

    # Automated Pre-Registered K1-K5 Kill-Gate Verdict (strict family counting + IUT + complete cohort!)
    k1_r1_cells, k1_r2_cells = [], []
    k1_r1_families: set[str] = set()
    k1_r2_families: set[str] = set()
    k1_real_wins: List[str] = []
    k2_wins_nonpoly, k2_wins_real = [], []
    k3_wins, k4_wins, k5_checks = [], [], []

    for dom, reg_map in summary_cells.items():
        fam = DOMAIN_FAMILY_MAP.get(dom, dom)
        is_real = dom in ("Rover56D_MF", "StochNet60D_MF")
        for reg, cell in reg_map.items():
            c100 = cell["by_cost_ratio"]["ratio_100"]["contrasts"]
            c40 = cell["by_cost_ratio"]["equal_nhi_40"]["contrasts"]
            a40_scbo = cell["by_cost_ratio"]["equal_nhi_40"]["arms"]["SCBO"]
            if reg.startswith("R1"):
                if c100["vs_both_pure_hi_IUT"]["pass_both_ci95_gt_0"]:
                    k1_r1_cells.append(dom)
                    k1_r1_families.add(fam)
                    if is_real:
                        k1_real_wins.append(f"{dom}:{reg}")
                if c100["vs_Layer0_Gated_CK"]["ci95_low"] > 0.0:
                    (k2_wins_real if is_real else k2_wins_nonpoly).append(f"{dom}:{reg}")
                if c100["vs_MF_Joint_L15"]["ci95_low"] > 0.0:
                    k4_wins.append(f"{dom}:{reg}")
            elif reg.startswith("R2"):
                if c100["vs_both_pure_hi_IUT"]["pass_both_ci95_gt_0"]:
                    k1_r2_cells.append(dom)
                    k1_r2_families.add(fam)
                    if is_real:
                        k1_real_wins.append(f"{dom}:{reg}")
                if c100["vs_Layer0_Gated_CK"]["ci95_low"] > 0.0:
                    (k2_wins_real if is_real else k2_wins_nonpoly).append(f"{dom}:{reg}")
                if c100["vs_HardFilter_L15"]["ci95_low"] > 0.0:
                    k3_wins.append(f"{dom}:{reg}")
                if c100["vs_MF_Joint_L15"]["ci95_low"] > 0.0:
                    k4_wins.append(f"{dom}:{reg}")
            elif reg.startswith("R3"):
                gate_ok = float(cell["gate_non_null_l15_final"]) <= 0.15
                no_sig_deg = float(c40["vs_SCBO"]["ci95_high"]) >= 0.0
                # Prespecified non-inferiority margin: within 0.35 * max(SCBO_SD, 0.5)
                ni_margin = 0.35 * max(float(a40_scbo["penalized_best_obj_sd"]), 0.5)
                ni_ok = float(c40["vs_SCBO"]["ci95_low"]) >= -ni_margin
                k5_checks.append(
                    {
                        "cell": f"{dom}:{reg}",
                        "final_gate_non_null": round(float(cell["gate_non_null_l15_final"]), 6),
                        "gate_ok": gate_ok,
                        "vs_SCBO_eq40_ci": [c40["vs_SCBO"]["ci95_low"], c40["vs_SCBO"]["ci95_high"]],
                        "no_significant_degradation": no_sig_deg,
                        "noninferiority_margin": round(ni_margin, 4),
                        "noninferiority_pass": ni_ok,
                    }
                )

    k1_pass = (len(k1_r1_families) >= 2 and len(k1_r2_families) >= 2 and len(k1_real_wins) >= 1)
    k2_pass = (len(k2_wins_nonpoly) >= 1 and len(k2_wins_real) >= 1)
    k3_pass = len(k3_wins) >= 2
    k4_pass = len(k4_wins) >= 2
    k5_pass = bool(k5_checks) and len(k5_checks) == sum(
        1 for _, r in expected_matrix if r.startswith("R3")
    ) and all(x["gate_ok"] and x["no_significant_degradation"] for x in k5_checks)

    kill_gate = {
        "COHORT_COMPLETE": cohort_complete,
        "cohort_issues": cohort_issues,
        "code_sha256_set": sorted(code_hashes),
        "K1_equal_cost_100_IUT_r1_cells": k1_r1_cells,
        "K1_equal_cost_100_IUT_r2_cells": k1_r2_cells,
        "K1_r1_domain_families": sorted(k1_r1_families),
        "K1_r2_domain_families": sorted(k1_r2_families),
        "K1_real_domain_wins": k1_real_wins,
        "K2_layer15_over_layer0_nonpoly": k2_wins_nonpoly,
        "K2_layer15_over_layer0_real": k2_wins_real,
        "K3_calibration_over_hardfilter_r2_wins": k3_wins,
        "K4_decoy_immunity_over_mfjoint_wins": k4_wins,
        "K5_zero_negative_transfer_r3": k5_checks,
        "K1_PASS": k1_pass,
        "K2_PASS": k2_pass,
        "K3_PASS": k3_pass,
        "K4_PASS": k4_pass,
        "K5_PASS": k5_pass,
    }
    kill_gate["OVERALL_VERDICT"] = (
        "GO"
        if (cohort_complete and k1_pass and k2_pass and k3_pass and k4_pass and k5_pass)
        else ("INCOMPLETE_COHORT" if not cohort_complete else "DIAGNOSE_OR_PIVOT")
    )

    return {
        "n_shards_loaded": len(seen_keys),
        "expected_total_shards": len(expected_matrix) * len(exp_seed_set),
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
        # P0-6 FIX: verify provenance & budget contract before skipping!
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if (
                prev.get("code_sha256") == prov_sha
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
    # P0-6 FIX: unique PID+UUID temp file avoids concurrent rename races!
    tmp = out_dir / f".{out_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    return (
        f"[DONE] {dom}/{reg}/s{seed:02d} wall={res['total_shard_wall_sec']}s "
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
    p_run.add_argument("--n-cand", type=int, default=800)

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
    p_rng.add_argument("--n-cand", type=int, default=800)

    p_agg = sub.add_parser("aggregate")
    p_agg.add_argument("--shards-dir", required=True)
    p_agg.add_argument("--out-json", required=True)
    p_agg.add_argument("--n-seeds", type=int, default=10)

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
        agg = aggregate_shards(
            Path(args.shards_dir),
            expected_seeds=tuple(range(args.n_seeds)),
        )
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
