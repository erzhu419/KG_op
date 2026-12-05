"""Phase 0 Anti-Cheating Kill-Gate Runner & Aggregator for Paper 3 (`Latent_Stalactite_BO`).

Strict single-threaded execution per shard (`OMP/MKL/OpenBLAS/Torch = 1`), designed to run
on `node001-node006` via `scheduleurm` (`submit-cpu-batch`, `vram=0`).

Usage:
  # Run one (domain, regime, seed) shard (all 6 matched arms):
  python3 -m experiments.run_phase0_kill_gate run-shard \
      --domain CoupledTrig50D --regime R1_Aligned --seed 0 --out-dir results/phase0_shards

  # Aggregate all shards and compute automated K1-K5 Kill-Gate verdict:
  python3 -m experiments.run_phase0_kill_gate aggregate \
      --shards-dir results/phase0_shards --out-json experiments/phase0_kill_gate_summary.json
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
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon
from scipy.stats.qmc import Sobol
import torch

torch.set_num_threads(1)

from src.benchmarks import build_benchmark, make_rng
from src.models.l15_stalactite import L15ManifoldEncoder
from src.optimizers.arms import ALL_ARMS, run_arm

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

COST_RATIO_KEYS: Tuple[str, ...] = (
    "ratio_500",
    "ratio_100",
    "ratio_50",
    "ratio_30",
    "ratio_15",
    "equal_nhi_40",
)


def run_single_shard(
    domain: str,
    regime: str,
    seed: int,
    n_init: int = 10,
    n_hi_dual: int = 40,
    n_hi_pure: int = 80,
    n_low: int = 600,
    n_cand: int = 800,
) -> Dict[str, Any]:
    """Run all 6 matched arms on one (domain, regime, seed) instance."""
    t0 = time.perf_counter()
    bench = build_benchmark(domain, regime, seed)

    # Pre-sample shared X_low (power-of-2 Sobol slice) and fit ONE shared L15ManifoldEncoder
    m_pow = max(1, int(math.ceil(math.log2(max(n_low, 2)))))
    X_low = Sobol(d=bench.dim, scramble=True, seed=seed * 23 + 1).random_base2(m_pow)[:n_low].copy()
    f_low_ref, G_low_ref = bench.eval_lowfi_raw(X_low, make_rng(seed * 2027 + 17))
    t_enc = time.perf_counter()
    shared_enc = L15ManifoldEncoder(seed=seed * 97 + 13).fit(X_low, G_low_ref)
    enc_sec = float(time.perf_counter() - t_enc)

    # Diagnostic empirical feasible volume (independent Sobol sample, never seen by any arm)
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
        "schema_version": 1,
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
            "n_init": n_init,
            "n_hi_dual": n_hi_dual,
            "n_hi_pure": n_hi_pure,
            "n_low": n_low,
            "n_cand": n_cand,
        },
        "total_shard_wall_sec": round(float(time.perf_counter() - t0), 3),
        "arms": arm_results,
    }


def _paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42
) -> Dict[str, Any]:
    """Compute paired statistics for `diff = b - a` (positive means `a` has LOWER cost than `b`!)."""
    diffs = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    p_val = 1.0
    if np.any(np.abs(diffs) > 1e-12) and n >= 4:
        try:
            _, p_val = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
            p_val = float(p_val)
        except Exception:
            p_val = 1.0
    return {
        "mean_reduction_over_baseline": round(float(np.mean(diffs)), 4),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 4),
        "wilcoxon_p": round(p_val, 5),
        "win_tie_loss": f"{int(np.sum(diffs > 1e-9))}-{int(np.sum(np.abs(diffs) <= 1e-9))}-{int(np.sum(diffs < -1e-9))}",
    }


def aggregate_shards(shards_dir: Path) -> Dict[str, Any]:
    """Aggregate all shard JSONs into paired equal-cost tables & automated K1-K5 Kill-Gate verdict."""
    files = sorted(shards_dir.glob("shard__*.json"))
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        grouped.setdefault((obj["domain"], obj["regime"]), []).append(obj)

    summary_cells: Dict[str, Dict[str, Any]] = {}
    for (dom, reg), items in sorted(grouped.items()):
        items.sort(key=lambda x: int(x["seed"]))
        n_seeds = len(items)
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
            "gate_non_null_l15_mean": round(
                float(
                    np.mean(
                        [
                            x["arms"]["L15-Stalactite-SCBO"]["mean_gate_non_null"]
                            for x in items
                            if x["arms"]["L15-Stalactite-SCBO"]["mean_gate_non_null"] is not None
                        ]
                    )
                ),
                4,
            ),
            "gate_non_null_l15_final": round(
                float(
                    np.mean(
                        [
                            x["arms"]["L15-Stalactite-SCBO"]["final_gate_non_null"]
                            for x in items
                            if x["arms"]["L15-Stalactite-SCBO"]["final_gate_non_null"] is not None
                        ]
                    )
                ),
                4,
            ),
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

            # Key paired contrasts (LOWER penalized_best_obj is BETTER!)
            l15_pen = np.array(
                [x["arms"]["L15-Stalactite-SCBO"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            scbo_pen = np.array(
                [x["arms"]["SCBO"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            saas_pen = np.array(
                [x["arms"]["SAAS-SCBO"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            best_pure_arm = "SCBO" if float(np.mean(scbo_pen)) <= float(np.mean(saas_pen)) else "SAAS-SCBO"
            best_pure_pen = scbo_pen if best_pure_arm == "SCBO" else saas_pen

            l0_pen = np.array(
                [x["arms"]["Layer0-Gated-CK"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            hf_pen = np.array(
                [x["arms"]["HardFilter-L15"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )
            mf_pen = np.array(
                [x["arms"]["MF-Joint-L15"]["cost_snapshots"][rkey]["penalized_best_obj"] for x in items]
            )

            cell["by_cost_ratio"][rkey] = {
                "arms": arm_tbl,
                "contrasts": {
                    "vs_best_pure_hi": {
                        "baseline": best_pure_arm,
                        **_paired_bootstrap_diff(l15_pen, best_pure_pen),
                    },
                    "vs_SCBO": _paired_bootstrap_diff(l15_pen, scbo_pen),
                    "vs_SAAS_SCBO": _paired_bootstrap_diff(l15_pen, saas_pen),
                    "vs_Layer0_Gated_CK": _paired_bootstrap_diff(l15_pen, l0_pen),
                    "vs_HardFilter_L15": _paired_bootstrap_diff(l15_pen, hf_pen),
                    "vs_MF_Joint_L15": _paired_bootstrap_diff(l15_pen, mf_pen),
                },
            }

        summary_cells.setdefault(dom, {})[reg] = cell

    # Automated Pre-Registered K1-K5 Kill-Gate Verdict
    k1_wins_r1, k1_wins_r2, k1_real_wins = [], [], []
    k2_wins, k3_wins, k4_wins, k5_checks = [], [], [], []
    for dom, reg_map in summary_cells.items():
        is_real = dom in ("Rover56D_MF", "StochNet60D_MF")
        for reg, cell in reg_map.items():
            c100 = cell["by_cost_ratio"]["ratio_100"]["contrasts"]
            c40 = cell["by_cost_ratio"]["equal_nhi_40"]["contrasts"]
            if reg.startswith("R1"):
                if c100["vs_best_pure_hi"]["ci95_low"] > 0.0:
                    k1_wins_r1.append(dom)
                    if is_real:
                        k1_real_wins.append(f"{dom}:{reg}")
                if c100["vs_Layer0_Gated_CK"]["mean_reduction_over_baseline"] > 0.0:
                    k2_wins.append(f"{dom}:{reg}")
                if c100["vs_MF_Joint_L15"]["ci95_low"] > 0.0:
                    k4_wins.append(f"{dom}:{reg}")
            elif reg.startswith("R2"):
                if c100["vs_best_pure_hi"]["ci95_low"] > 0.0:
                    k1_wins_r2.append(dom)
                    if is_real:
                        k1_real_wins.append(f"{dom}:{reg}")
                if c100["vs_Layer0_Gated_CK"]["mean_reduction_over_baseline"] > 0.0:
                    k2_wins.append(f"{dom}:{reg}")
                if c100["vs_HardFilter_L15"]["ci95_low"] > 0.0:
                    k3_wins.append(f"{dom}:{reg}")
                if c100["vs_MF_Joint_L15"]["ci95_low"] > 0.0:
                    k4_wins.append(f"{dom}:{reg}")
            elif reg.startswith("R3"):
                gate_ok = cell["gate_non_null_l15_final"] <= 0.15
                no_deg = c40["vs_SCBO"]["ci95_high"] >= 0.0
                k5_checks.append(
                    {
                        "cell": f"{dom}:{reg}",
                        "final_gate_non_null": cell["gate_non_null_l15_final"],
                        "gate_ok": gate_ok,
                        "vs_SCBO_eq40_ci": [
                            c40["vs_SCBO"]["ci95_low"],
                            c40["vs_SCBO"]["ci95_high"],
                        ],
                        "no_degradation": no_deg,
                    }
                )

    kill_gate = {
        "K1_equal_cost_100_r1_wins": k1_wins_r1,
        "K1_equal_cost_100_r2_wins": k1_wins_r2,
        "K1_real_domain_wins": k1_real_wins,
        "K2_layer15_over_layer0_wins": k2_wins,
        "K3_calibration_over_hardfilter_r2_wins": k3_wins,
        "K4_decoy_immunity_over_mfjoint_wins": k4_wins,
        "K5_zero_negative_transfer_r3": k5_checks,
        "K1_PASS": (len(k1_wins_r1) >= 2 and len(k1_wins_r2) >= 2 and len(k1_real_wins) >= 1),
        "K5_PASS": all(x["gate_ok"] and x["no_degradation"] for x in k5_checks) if k5_checks else False,
    }
    kill_gate["OVERALL_VERDICT"] = (
        "GO" if (kill_gate["K1_PASS"] and kill_gate["K5_PASS"] and len(k3_wins) >= 2) else "DIAGNOSE_OR_PIVOT"
    )

    return {
        "n_shards_loaded": len(files),
        "kill_gate_verdict": kill_gate,
        "cells": summary_cells,
    }


def _exec_item_tuple(payload: Tuple[str, str, int, str, int, int, int, int, int]) -> str:
    dom, reg, seed, out_dir_s, n_init, n_hi_dual, n_hi_pure, n_low, n_cand = payload
    out_dir = Path(out_dir_s)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"shard__{dom}__{reg}__s{seed:02d}.json"
    if out_path.exists():
        return f"[SKIP] {out_path.name}"
    res = run_single_shard(
        domain=dom,
        regime=reg,
        seed=seed,
        n_init=n_init,
        n_hi_dual=n_hi_dual,
        n_hi_pure=n_hi_pure,
        n_low=n_low,
        n_cand=n_cand,
    )
    tmp = out_path.with_suffix(".tmp")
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

    args = parser.parse_args()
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
        agg = aggregate_shards(Path(args.shards_dir))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(agg, indent=2)
        out_p.write_text(payload, encoding="utf-8")
        sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        print(
            f"[AGGREGATED] shards={agg['n_shards_loaded']} verdict={agg['kill_gate_verdict']['OVERALL_VERDICT']} "
            f"sha256={sha} -> {out_p}",
            flush=True,
        )


if __name__ == "__main__":
    main()
