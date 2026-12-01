#!/usr/bin/env python3
"""Option C Gate-0B: Pinpoint Regime-III Strong-Forcing FC-MCNF Sweet Spot (4 grids x 12 = 48 instances, <= 2.0 core-hours).

Targets the exact regime between M1 (3.15% LP gap, 7.7s to 1%) and M2 (13.14% LP gap, >120s to 1%):
  - Pure LP gap >= 5% AND HiGHS post-root-cut gap >= 3.5% (genuine loose LP with full strong-forcing!)
  - Offline 1% witness proof <= 150s on >= 11/12 (ideally 12/12) instances (no Theorem 1 degeneracy!)
  - Cold-start global 2% proof stalls past 20--30s AND non-trivial primal discovery / NN warm gap (>= 5%)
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
    generate_mcnf_instance,
    mcnf_context_vector,
    solve_lp_value,
    solve_milp_traced,
)

GATE0B_GRIDS: Tuple[Dict[str, Any], ...] = (
    {
        "grid_index": 0,
        "grid_id": "MCNF_A_14n_56e_24k_fr16_ct2p0",
        "n_nodes": 14,
        "n_arcs": 56,
        "n_comm": 24,
        "fixed_ratio": 16.0,
        "cap_tightness": 2.0,
        "seed_base": 30600000,
    },
    {
        "grid_index": 1,
        "grid_id": "MCNF_B_15n_60e_26k_fr12_ct2p4",
        "n_nodes": 15,
        "n_arcs": 60,
        "n_comm": 26,
        "fixed_ratio": 12.0,
        "cap_tightness": 2.4,
        "seed_base": 30601000,
    },
    {
        "grid_index": 2,
        "grid_id": "MCNF_C_15n_64e_28k_fr10_ct2p6",
        "n_nodes": 15,
        "n_arcs": 64,
        "n_comm": 28,
        "fixed_ratio": 10.0,
        "cap_tightness": 2.6,
        "seed_base": 30602000,
    },
    {
        "grid_index": 3,
        "grid_id": "MCNF_D_16n_64e_28k_fr10_ct2p4",
        "n_nodes": 16,
        "n_arcs": 64,
        "n_comm": 28,
        "fixed_ratio": 10.0,
        "cap_tightness": 2.4,
        "seed_base": 30603000,
    },
)


def build_manifest(n_per_grid: int = 12) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    idx = 0
    for g in GATE0B_GRIDS:
        for k in range(n_per_grid):
            rec = dict(g)
            rec["item_index"] = idx
            rec["local_idx"] = k
            rec["seed"] = int(g["seed_base"]) + k
            items.append(rec)
            idx += 1
    return items


def _make_inst(item: Dict[str, Any]):
    return generate_mcnf_instance(
        seed=item["seed"],
        n_nodes=item["n_nodes"],
        n_arcs=item["n_arcs"],
        n_comm=item["n_comm"],
        fixed_ratio=item["fixed_ratio"],
        cap_tightness=item["cap_tightness"],
        instance_id=f"{item['grid_id']}_k{item['local_idx']:02d}",
    )


def _eval_one(item: Dict[str, Any], time_limit: float = 150.0) -> Dict[str, Any]:
    t_start = time.monotonic()
    inst = _make_inst(item)
    h_lp, meta = build_mcnf_highs(inst, lp_relaxation=True)
    h_milp, _ = build_mcnf_highs(inst, lp_relaxation=False)
    ctx = mcnf_context_vector(inst)

    z_lp, x_lp = solve_lp_value(h_lp)
    y_lp = x_lp[: meta["n_bin"]]
    n_frac = int(np.sum((y_lp > 1e-4) & (y_lp < 1.0 - 1e-4)))

    cold = solve_milp_traced(h_milp, n_bin=meta["n_bin"], time_limit=time_limit, mip_rel_gap=1e-4)
    u_ref = cold["u_final"]
    r_bd = cold["root_bound"]
    pure_lp_gap = (u_ref - z_lp) / u_ref if (math.isfinite(u_ref) and u_ref > 0) else float("inf")
    root_cut_gap = (u_ref - r_bd) / u_ref if (math.isfinite(u_ref) and u_ref > 0 and math.isfinite(r_bd)) else float("inf")

    # Oracle degree + total-arc LP lift
    z_lp_pm1 = z_lp
    z_lp_ex = z_lp
    if cold["y_final"] is not None:
        y_star = np.asarray(cold["y_final"], dtype=np.float64)
        V, E = inst.n_nodes, inst.n_arcs
        rows_ex, rows_pm1 = [], []
        for v in range(V):
            for arr in (np.where(inst.arc_u == v)[0], np.where(inst.arc_v == v)[0]):
                if len(arr) > 0:
                    s = float(np.sum(y_star[arr]))
                    rows_ex.append((arr.astype(np.int32), s, s))
                    rows_pm1.append((arr.astype(np.int32), max(0.0, s - 1.0), min(float(len(arr)), s + 1.0)))
        all_i = np.arange(E, dtype=np.int32)
        tot = float(np.sum(y_star))
        rows_ex.append((all_i, tot, tot))
        rows_pm1.append((all_i, max(0.0, tot - 2.0), min(float(E), tot + 2.0)))
        h_e, _ = build_mcnf_highs(inst, lp_relaxation=True, extra_aggregate_rows=rows_ex)
        h_p, _ = build_mcnf_highs(inst, lp_relaxation=True, extra_aggregate_rows=rows_pm1)
        z_lp_ex, _ = solve_lp_value(h_e)
        z_lp_pm1, _ = solve_lp_value(h_p)

    return {
        "item_index": item["item_index"],
        "grid_index": item["grid_index"],
        "grid_id": item["grid_id"],
        "local_idx": item["local_idx"],
        "seed": item["seed"],
        "n_cols": meta["n_cols"],
        "n_rows": meta["n_rows"],
        "n_bin": meta["n_bin"],
        "n_frac_lp": n_frac,
        "z_lp": z_lp,
        "pure_lp_gap": pure_lp_gap,
        "root_cut_gap": root_cut_gap,
        "lp_gap_pm1": (u_ref - z_lp_pm1) / u_ref if (math.isfinite(u_ref) and u_ref > 0) else float("inf"),
        "lp_gap_exact": (u_ref - z_lp_ex) / u_ref if (math.isfinite(u_ref) and u_ref > 0) else float("inf"),
        "cold": cold,
        "context_vec": ctx.tolist(),
        "item_wall_sec": time.monotonic() - t_start,
    }


def run_shard(work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str, time_limit: float) -> None:
    manifest = build_manifest(12)
    items = [it for it in manifest if start_idx <= it["item_index"] < end_idx]
    (work_dir / "items").mkdir(parents=True, exist_ok=True)
    (work_dir / "receipts").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_workers = max(1, min(int(workers), len(items)))
    sum_item_wall = 0.0
    with ProcessPoolExecutor(max_workers=eff_workers) as ex:
        futs = {ex.submit(_eval_one, it, time_limit): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            res = fut.result()
            sum_item_wall += res["item_wall_sec"]
            (work_dir / "items" / f"item_{it['item_index']:03d}.json").write_text(json.dumps(res), encoding="utf-8")
            print(
                f"[{shard_id}] item={it['item_index']:02d} {it['grid_id']} "
                f"lp={res['pure_lp_gap']*100:.2f}% root={res['root_cut_gap']*100:.2f}% "
                f"TK2={res['cold']['T_K_2pct']:.2f}s Tg2={res['cold']['T_global_2pct']:.2f}s "
                f"Tg1={res['cold']['T_global_1pct']:.2f}s",
                flush=True,
            )
    wall = time.monotonic() - t0
    receipt = {
        "shard_id": shard_id,
        "node": socket.gethostname(),
        "n_items": len(items),
        "eff_workers": eff_workers,
        "wall_sec": wall,
        "sum_item_wall_sec": sum_item_wall,
        "core_hours_eff_workers_wall": eff_workers * wall / 3600.0,
        "core_hours_item_wall_sum": sum_item_wall / 3600.0,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (work_dir / "receipts" / f"{shard_id}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def aggregate(work_dir: Path, out_json: Path) -> None:
    manifest = build_manifest(12)
    loaded = {}
    for it in manifest:
        p = work_dir / "items" / f"item_{it['item_index']:03d}.json"
        if p.exists():
            loaded[it["item_index"]] = json.loads(p.read_text(encoding="utf-8"))
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((work_dir / "receipts").glob("*.json"))]
    total_ch_wall = sum(r["core_hours_eff_workers_wall"] for r in receipts)
    total_ch_sum = sum(r["core_hours_item_wall_sum"] for r in receipts)

    grid_summaries = []
    for g in GATE0B_GRIDS:
        gid = g["grid_id"]
        sub = [loaded[it["item_index"]] for it in manifest if it["grid_id"] == gid and it["item_index"] in loaded]
        if not sub:
            continue
        ctxs = np.array([r["context_vec"] for r in sub], dtype=np.float64)
        z_ctxs = (ctxs - np.mean(ctxs, axis=0)) / np.maximum(np.std(ctxs, axis=0), 1e-6)
        nn_gaps = []
        # Also check arc stability across the 12 instances (predictability signal!)
        ys = np.array([r["cold"]["y_final"] for r in sub if r["cold"]["y_final"] is not None], dtype=np.float64)
        arc_means = np.mean(ys, axis=0) if len(ys) > 0 else np.array([])
        n_always_1 = int(np.sum(arc_means >= 0.999)) if len(arc_means) else 0
        n_always_0 = int(np.sum(arc_means <= 0.001)) if len(arc_means) else 0
        n_mid = int(np.sum((arc_means > 0.15) & (arc_means < 0.85))) if len(arc_means) else 0

        for idx_i, rec_i in enumerate(sub):
            dists = np.linalg.norm(z_ctxs - z_ctxs[idx_i], axis=1)
            dists[idx_i] = float("inf")
            peers = np.argsort(dists)[:3]
            inst_i = _make_inst(next(it for it in manifest if it["item_index"] == rec_i["item_index"]))
            best_u = float("inf")
            for pj in peers:
                y_peer = sub[int(pj)]["cold"]["y_final"]
                if y_peer is None:
                    continue
                h_fix, _ = build_mcnf_highs(inst_i, lp_relaxation=True, fixed_y=np.asarray(y_peer, dtype=np.float64))
                u_v, _ = solve_lp_value(h_fix)
                best_u = min(best_u, u_v)
            l_ref = rec_i["cold"]["l_final"]
            if math.isfinite(best_u) and math.isfinite(l_ref) and l_ref > 0:
                nn_gaps.append((best_u - l_ref) / l_ref)

        lp_gaps = [r["pure_lp_gap"] for r in sub]
        rt_gaps = [r["root_cut_gap"] for r in sub]
        tk2 = [min(r["cold"]["T_K_2pct"], 150.0) for r in sub]
        tg2 = [min(r["cold"]["T_global_2pct"], 150.0) for r in sub]
        tg1 = [min(r["cold"]["T_global_1pct"], 150.0) for r in sub]
        grid_summaries.append(
            {
                "grid_id": gid,
                "n_loaded": len(sub),
                "dims": {"n_cols": sub[0]["n_cols"], "n_rows": sub[0]["n_rows"], "n_bin": sub[0]["n_bin"]},
                "arc_profile": {"always_1": n_always_1, "always_0": n_always_0, "variable_0p15_0p85": n_mid},
                "pure_lp_gap_mean_pct": 100.0 * float(np.mean(lp_gaps)),
                "pure_lp_gap_min_pct": 100.0 * float(np.min(lp_gaps)),
                "pure_lp_gap_max_pct": 100.0 * float(np.max(lp_gaps)),
                "root_cut_gap_mean_pct": 100.0 * float(np.mean(rt_gaps)),
                "root_cut_gap_max_pct": 100.0 * float(np.max(rt_gaps)),
                "lp_gap_pm1_mean_pct": 100.0 * float(np.mean([r["lp_gap_pm1"] for r in sub])),
                "lp_gap_exact_mean_pct": 100.0 * float(np.mean([r["lp_gap_exact"] for r in sub])),
                "cold_T_K_2pct_mean_s": float(np.mean(tk2)),
                "cold_T_K_2pct_median_s": float(np.median(tk2)),
                "cold_T_global_2pct_mean_s": float(np.mean(tg2)),
                "cold_T_global_2pct_median_s": float(np.median(tg2)),
                "cold_T_global_1pct_mean_s": float(np.mean(tg1)),
                "cold_T_global_1pct_median_s": float(np.median(tg1)),
                "cold_global_2pct_le_15s": f"{sum(1 for r in sub if r['cold']['T_global_2pct'] <= 15.0)}/{len(sub)}",
                "cold_global_2pct_le_30s": f"{sum(1 for r in sub if r['cold']['T_global_2pct'] <= 30.0)}/{len(sub)}",
                "cold_1pct_witness_le_150s": f"{sum(1 for r in sub if r['cold']['T_global_1pct'] <= 150.0)}/{len(sub)}",
                "loo_nn3_warm_gap_mean_pct": 100.0 * float(np.mean(nn_gaps)) if nn_gaps else None,
                "loo_nn3_warm_gap_median_pct": 100.0 * float(np.median(nn_gaps)) if nn_gaps else None,
                "nodes_150s_mean": float(np.mean([r["cold"]["nodes_final"] for r in sub])),
            }
        )

    summary = {
        "schema_version": "optionc_gate0b_mcnf_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_expected": len(manifest),
        "n_loaded": len(loaded),
        "total_core_hours_eff_workers_wall": total_ch_wall,
        "total_core_hours_item_wall_sum": total_ch_sum,
        "receipts": receipts,
        "grid_summaries": grid_summaries,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(grid_summaries, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run-shard")
    p_run.add_argument("--work-dir", type=Path, required=True)
    p_run.add_argument("--start-idx", type=int, required=True)
    p_run.add_argument("--end-idx", type=int, required=True)
    p_run.add_argument("--workers", type=int, default=12)
    p_run.add_argument("--shard-id", type=str, required=True)
    p_run.add_argument("--time-limit", type=float, default=150.0)
    p_agg = sub.add_parser("aggregate")
    p_agg.add_argument("--work-dir", type=Path, required=True)
    p_agg.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "run-shard":
        run_shard(args.work_dir, args.start_idx, args.end_idx, args.workers, args.shard_id, args.time_limit)
    elif args.cmd == "aggregate":
        aggregate(args.work_dir, args.out_json)


if __name__ == "__main__":
    main()
