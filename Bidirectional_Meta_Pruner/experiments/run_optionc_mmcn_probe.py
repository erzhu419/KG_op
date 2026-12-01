#!/usr/bin/env python3
"""Option C Regime-III Probe: Middle-Mile Consolidation Network Design (MMCN, 3 grids x 12 = 36 inst).

Tests genuine Regime-III physics (all with full strong-forcing x_{ek} <= min(u_e, d_k) y_e):
  1. Loose LP (> 7%) AND loose HiGHS post-root-cut gap (> 4%) despite strong forcing
  2. Non-trivial fractional LP usage on direct express lanes that integer consolidation rejects
  3. Hard full-domain primal discovery (Cold T_K_2pct >= 10--25s) -> triggers Theorem 4 floor!
  4. Offline 1% witness proof <= 150s on >= 11/12 (avoiding Theorem 1 +inf degeneracy)
  5. High recurring backbone stability (50%--75% arcs fixable) + active tactical frontier (25%--40%)
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import socket
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks.optionc_loose_lp_families import (
    build_mcnf_highs,
    generate_mmcn_instance,
    mcnf_context_vector,
    solve_lp_value,
    solve_milp_traced,
)

MMCN_GRIDS: Tuple[Dict[str, Any], ...] = (
    {
        "grid_index": 0,
        "grid_id": "MMCN_P1_5h_13s_38dir_fr9p5",
        "n_hubs": 5,
        "n_spokes": 13,
        "n_direct_express": 38,
        "n_comm": 38,
        "fixed_ratio": 9.5,
        "cap_tightness": 2.25,
        "seed_base": 30810000,
    },
    {
        "grid_index": 1,
        "grid_id": "MMCN_P2_4h_15s_44dir_fr10p5",
        "n_hubs": 4,
        "n_spokes": 15,
        "n_direct_express": 44,
        "n_comm": 44,
        "fixed_ratio": 10.5,
        "cap_tightness": 2.15,
        "seed_base": 30811000,
    },
)


def build_manifest(n_per_grid: int = 12) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    idx = 0
    for g in MMCN_GRIDS:
        for k in range(n_per_grid):
            rec = dict(g)
            rec["item_index"] = idx
            rec["local_idx"] = k
            rec["seed"] = int(g["seed_base"]) + k
            items.append(rec)
            idx += 1
    return items


def _make_inst(item: Dict[str, Any]):
    return generate_mmcn_instance(
        seed=item["seed"],
        n_hubs=item["n_hubs"],
        n_spokes=item["n_spokes"],
        n_direct_express=item["n_direct_express"],
        n_comm=item["n_comm"],
        fixed_ratio=item["fixed_ratio"],
        cap_tightness=item["cap_tightness"],
        instance_id=f"{item['grid_id']}_k{item['local_idx']:02d}",
    )


def _eval_one(item: Dict[str, Any], time_limit: float = 150.0) -> Dict[str, Any]:
    t0 = time.monotonic()
    inst = _make_inst(item)
    h_lp, meta = build_mcnf_highs(inst, lp_relaxation=True)
    h_milp, _ = build_mcnf_highs(inst, lp_relaxation=False)
    ctx = mcnf_context_vector(inst)

    z_lp, x_lp = solve_lp_value(h_lp)
    y_lp = np.clip(x_lp[: meta["n_bin"]], 0.0, 1.0)
    n_frac = int(np.sum((y_lp > 1e-4) & (y_lp < 1.0 - 1e-4)))
    n_lp_pos = int(np.sum(y_lp > 1e-3))

    cold = solve_milp_traced(h_milp, n_bin=meta["n_bin"], time_limit=time_limit, mip_rel_gap=1e-4)
    u_ref = cold["u_final"]
    r_bd = cold["root_bound"]
    pure_lp_gap = (u_ref - z_lp) / u_ref if (math.isfinite(u_ref) and u_ref > 0) else float("inf")
    root_cut_gap = (u_ref - r_bd) / u_ref if (math.isfinite(u_ref) and u_ref > 0 and math.isfinite(r_bd)) else float("inf")

    return {
        "item_index": item["item_index"],
        "grid_index": item["grid_index"],
        "grid_id": item["grid_id"],
        "local_idx": item["local_idx"],
        "seed": item["seed"],
        "dims": meta,
        "n_frac_lp": n_frac,
        "n_lp_pos": n_lp_pos,
        "z_lp": z_lp,
        "y_lp": y_lp.tolist(),
        "pure_lp_gap": pure_lp_gap,
        "root_cut_gap": root_cut_gap,
        "cold": cold,
        "context_vec": ctx.tolist(),
        "item_wall_sec": float(time.monotonic() - t0),
    }


def run_shard(work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str, time_limit: float) -> None:
    manifest = build_manifest(12)
    items = [it for it in manifest if start_idx <= it["item_index"] < end_idx]
    (work_dir / "items").mkdir(parents=True, exist_ok=True)
    (work_dir / "receipts").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(items)))
    sum_w = 0.0
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        futs = {ex.submit(_eval_one, it, time_limit): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            res = fut.result()
            sum_w += res["item_wall_sec"]
            (work_dir / "items" / f"item_{it['item_index']:03d}.json").write_text(json.dumps(res), encoding="utf-8")
            print(
                f"[{shard_id}] {it['grid_id']} k={it['local_idx']:02d} E={res['dims']['n_bin']} "
                f"lp={res['pure_lp_gap']*100:.2f}% root={res['root_cut_gap']*100:.2f}% "
                f"TK2={res['cold']['T_K_2pct']:.1f}s Tg2={res['cold']['T_global_2pct']:.1f}s Tg1={res['cold']['T_global_1pct']:.1f}s",
                flush=True,
            )
    wall = time.monotonic() - t0
    rec = {
        "shard_id": shard_id,
        "node": socket.gethostname(),
        "n_items": len(items),
        "eff_workers": eff_w,
        "wall_sec": wall,
        "sum_item_wall_sec": sum_w,
        "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
        "core_hours_item_wall_sum": sum_w / 3600.0,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (work_dir / "receipts" / f"{shard_id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


def aggregate(work_dir: Path, out_json: Path) -> None:
    manifest = build_manifest(12)
    loaded = {}
    for it in manifest:
        p = work_dir / "items" / f"item_{it['item_index']:03d}.json"
        if p.exists():
            loaded[it["item_index"]] = json.loads(p.read_text(encoding="utf-8"))
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((work_dir / "receipts").glob("*.json"))]

    summaries = []
    for g in MMCN_GRIDS:
        gid = g["grid_id"]
        sub = [loaded[it["item_index"]] for it in manifest if it["grid_id"] == gid and it["item_index"] in loaded]
        if not sub:
            continue
        E = sub[0]["dims"]["n_bin"]
        ys = np.array([r["cold"]["y_final"] for r in sub if r["cold"]["y_final"] is not None], dtype=np.float64)
        ylps = np.array([r["y_lp"] for r in sub], dtype=np.float64)
        arc_means = np.mean(ys, axis=0)
        ylp_means = np.mean(ylps, axis=0)

        always_1 = int(np.sum(arc_means >= 0.999))
        always_0 = int(np.sum(arc_means <= 0.001))
        lp_pos_but_always0 = int(np.sum((arc_means <= 0.001) & (ylp_means > 1e-2)))
        var_mid = int(np.sum((arc_means > 0.15) & (arc_means < 0.85)))

        # LOO 3-NN warm gap + LOO stability-fixed MILP speedup probe on first 6 instances!
        ctxs = np.array([r["context_vec"] for r in sub], dtype=np.float64)
        z_ctxs = (ctxs - np.mean(ctxs, axis=0)) / np.maximum(np.std(ctxs, axis=0), 1e-6)
        nn_gaps = []
        loo_loc_t_disc = []
        loo_loc_t_cert = []
        loo_loc_ret = []
        loo_loc_lp_lift = []
        for i, rec_i in enumerate(sub):
            inst_i = _make_inst(next(it for it in manifest if it["item_index"] == rec_i["item_index"]))
            dists = np.linalg.norm(z_ctxs - z_ctxs[i], axis=1)
            dists[i] = float("inf")
            peers = np.argsort(dists)[:3]
            best_u = float("inf")
            for pj in peers:
                h_fix, _ = build_mcnf_highs(inst_i, lp_relaxation=True, fixed_y=np.asarray(sub[int(pj)]["cold"]["y_final"], dtype=np.float64))
                uv, _ = solve_lp_value(h_fix)
                best_u = min(best_u, uv)
            l_ref = rec_i["cold"]["l_final"]
            u_ref = rec_i["cold"]["u_final"]
            if math.isfinite(best_u) and math.isfinite(l_ref) and l_ref > 0:
                nn_gaps.append((best_u - l_ref) / l_ref)

            # LOO stable-arc fixing probe (fix arcs that were 100% 0 or 100% 1 across the other 11 instances)
            if i < 6:
                other_ys = np.delete(ys, i, axis=0)
                om = np.mean(other_ys, axis=0)
                lb_b = np.where(om >= 0.999, 1.0, 0.0)
                ub_b = np.where(om <= 0.001, 0.0, 1.0)
                y_i = ys[i]
                ret = bool(np.all(y_i >= lb_b - 1e-6) and np.all(y_i <= ub_b + 1e-6))
                loo_loc_ret.append(1.0 if ret else 0.0)
                h_lp_c, _ = build_mcnf_highs(inst_i, lp_relaxation=True, bin_lb_ub=(lb_b, ub_b))
                z_cut, _ = solve_lp_value(h_lp_c)
                loo_loc_lp_lift.append(100.0 * (z_cut - rec_i["z_lp"]) / u_ref)
                h_m_c, _ = build_mcnf_highs(inst_i, lp_relaxation=False, bin_lb_ub=(lb_b, ub_b))
                c_res = solve_milp_traced(h_m_c, n_bin=E, time_limit=30.0, mip_rel_gap=0.0098)
                # Compute true 2% discovery vs u_ref
                t_d = c_res["T_K_2pct"] if (math.isfinite(c_res["u_final"]) and (c_res["u_final"] - u_ref)/u_ref <= 0.02 + 1e-9) else 30.0
                loo_loc_t_disc.append(min(t_d, 30.0))
                loo_loc_t_cert.append(min(c_res["T_global_1pct"], 30.0))

        summaries.append(
            {
                "grid_id": gid,
                "n_loaded": len(sub),
                "dims": sub[0]["dims"],
                "n_frac_lp_mean": float(np.mean([r["n_frac_lp"] for r in sub])),
                "n_lp_pos_mean": float(np.mean([r["n_lp_pos"] for r in sub])),
                "arc_profile": {
                    "always_1": always_1,
                    "always_0": always_0,
                    "stable_total": always_1 + always_0,
                    "stable_frac_pct": 100.0 * (always_1 + always_0) / E,
                    "lp_pos_but_always0": lp_pos_but_always0,
                    "variable_0p15_0p85": var_mid,
                },
                "pure_lp_gap_mean_pct": 100.0 * float(np.mean([r["pure_lp_gap"] for r in sub])),
                "root_cut_gap_mean_pct": 100.0 * float(np.mean([r["root_cut_gap"] for r in sub])),
                "cold_T_K_2pct_mean_s": float(np.mean([min(r["cold"]["T_K_2pct"], 150.0) for r in sub])),
                "cold_T_K_2pct_med_s": float(np.median([min(r["cold"]["T_K_2pct"], 150.0) for r in sub])),
                "cold_T_global_2pct_mean_s": float(np.mean([min(r["cold"]["T_global_2pct"], 150.0) for r in sub])),
                "cold_T_global_1pct_mean_s": float(np.mean([min(r["cold"]["T_global_1pct"], 150.0) for r in sub])),
                "cold_global_2pct_le_30s": f"{sum(1 for r in sub if r['cold']['T_global_2pct'] <= 30.0)}/{len(sub)}",
                "cold_1pct_witness_le_150s": f"{sum(1 for r in sub if r['cold']['T_global_1pct'] <= 150.0)}/{len(sub)}",
                "loo_nn3_warm_gap_mean_pct": 100.0 * float(np.mean(nn_gaps)),
                "loo_stable_loc_probe_6inst": {
                    "retained_rate": float(np.mean(loo_loc_ret)),
                    "lp_lift_pct_mean": float(np.mean(loo_loc_lp_lift)),
                    "t_disc_2pct_mean_s": float(np.mean(loo_loc_t_disc)),
                    "t_cert_1pct_mean_s": float(np.mean(loo_loc_t_cert)),
                },
            }
        )

    out = {
        "schema_version": "optionc_mmcn_probe_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_loaded": len(loaded),
        "total_core_hours_wall": sum(r["core_hours_eff_workers_wall"] for r in receipts),
        "grid_summaries": summaries,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("run-shard")
    p1.add_argument("--work-dir", type=Path, required=True)
    p1.add_argument("--start-idx", type=int, required=True)
    p1.add_argument("--end-idx", type=int, required=True)
    p1.add_argument("--workers", type=int, default=12)
    p1.add_argument("--shard-id", type=str, required=True)
    p1.add_argument("--time-limit", type=float, default=150.0)
    p2 = sub.add_parser("aggregate")
    p2.add_argument("--work-dir", type=Path, required=True)
    p2.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "run-shard":
        run_shard(args.work_dir, args.start_idx, args.end_idx, args.workers, args.shard_id, args.time_limit)
    else:
        aggregate(args.work_dir, args.out_json)


if __name__ == "__main__":
    main()
