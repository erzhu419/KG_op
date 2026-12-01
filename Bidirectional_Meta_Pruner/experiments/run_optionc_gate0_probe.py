#!/usr/bin/env python3
"""Option C Gate-0 Bounded Regime-III Structural Probe (<= 3.0 core-hours, 4 grids x 12 instances = 48).

Tests two textbook loose-LP Operations Research MILP families without peeking at any confirmation seeds:
  - C1_clsp_12x12: Multi-item CLSP with setup times & backlogging (12 items x 12 periods, 144 binaries)
  - C2_clsp_15x15: Multi-item CLSP with setup times & backlogging (15 items x 15 periods, 225 binaries)
  - M1_mcnf_14n_56e_24k: Strong-forcing FC-MCNF (14 nodes, 56 arcs, 24 commodities)
  - M2_mcnf_16n_68e_32k: Strong-forcing FC-MCNF (16 nodes, 68 arcs, 32 commodities)

Measures on every fresh instance (single-threaded HiGHS 1.16.0, OMP/MKL/OPENBLAS=1):
  1. Pure continuous LP relaxation gap (U_ref - z_LP) / U_ref
  2. HiGHS post-root-cut gap (U_ref - L_root) / U_ref
  3. Cold-start 2% discovery time T_K_2pct (universal Clarke-Stellato discovery floor)
  4. Cold-start deterministic global 2% proof time T_global_2pct (and <=15s / <=30s delivery rates)
  5. Offline 1% witness proof attainment within 120s (needed for non-degenerate Theorem 1 calibration)
  6. Structural oracle aggregate-cut pure-LP lift (proving strict optimal-face LP bound elevation)
  7. Leave-one-out 11-peer Nearest-Context fixed-y LP completion warm-start gap (measuring primal hardness)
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
    build_clsp_highs,
    build_mcnf_highs,
    clsp_context_vector,
    generate_clsp_instance,
    generate_mcnf_instance,
    mcnf_context_vector,
    solve_lp_value,
    solve_milp_traced,
)

GATE0_GRIDS: Tuple[Dict[str, Any], ...] = (
    {
        "grid_index": 0,
        "grid_id": "C1_clsp_12x12",
        "family": "clsp",
        "n_items": 12,
        "n_periods": 12,
        "utilization": 0.88,
        "setup_cost_scale": 1.0,
        "setup_time_share": 0.22,
        "seed_base": 30500000,
    },
    {
        "grid_index": 1,
        "grid_id": "C2_clsp_15x15",
        "family": "clsp",
        "n_items": 15,
        "n_periods": 15,
        "utilization": 0.88,
        "setup_cost_scale": 1.0,
        "setup_time_share": 0.22,
        "seed_base": 30501000,
    },
    {
        "grid_index": 2,
        "grid_id": "M1_mcnf_14n_56e_24k",
        "family": "mcnf",
        "n_nodes": 14,
        "n_arcs": 56,
        "n_comm": 24,
        "fixed_ratio": 12.0,
        "cap_tightness": 2.6,
        "seed_base": 30502000,
    },
    {
        "grid_index": 3,
        "grid_id": "M2_mcnf_16n_68e_32k",
        "family": "mcnf",
        "n_nodes": 16,
        "n_arcs": 68,
        "n_comm": 32,
        "fixed_ratio": 12.0,
        "cap_tightness": 2.6,
        "seed_base": 30503000,
    },
)


def build_manifest(n_per_grid: int = 12) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    idx = 0
    for g in GATE0_GRIDS:
        for k in range(n_per_grid):
            seed = int(g["seed_base"]) + k
            rec = dict(g)
            rec["item_index"] = idx
            rec["local_idx"] = k
            rec["seed"] = seed
            items.append(rec)
            idx += 1
    return items


def _make_inst(item: Dict[str, Any]):
    if item["family"] == "clsp":
        return generate_clsp_instance(
            seed=item["seed"],
            n_items=item["n_items"],
            n_periods=item["n_periods"],
            utilization=item["utilization"],
            setup_cost_scale=item["setup_cost_scale"],
            setup_time_share=item["setup_time_share"],
            instance_id=f"{item['grid_id']}_k{item['local_idx']:02d}",
        )
    return generate_mcnf_instance(
        seed=item["seed"],
        n_nodes=item["n_nodes"],
        n_arcs=item["n_arcs"],
        n_comm=item["n_comm"],
        fixed_ratio=item["fixed_ratio"],
        cap_tightness=item["cap_tightness"],
        instance_id=f"{item['grid_id']}_k{item['local_idx']:02d}",
    )


def _eval_one(item: Dict[str, Any], time_limit: float = 120.0) -> Dict[str, Any]:
    t_start = time.monotonic()
    inst = _make_inst(item)
    fam = item["family"]

    # 1. Pure continuous LP relaxation
    if fam == "clsp":
        h_lp, meta = build_clsp_highs(inst, lp_relaxation=True)
        h_milp, _ = build_clsp_highs(inst, lp_relaxation=False)
        ctx = clsp_context_vector(inst)
    else:
        h_lp, meta = build_mcnf_highs(inst, lp_relaxation=True)
        h_milp, _ = build_mcnf_highs(inst, lp_relaxation=False)
        ctx = mcnf_context_vector(inst)

    z_lp, x_lp = solve_lp_value(h_lp)
    y_lp = x_lp[: meta["n_bin"]]
    n_frac = int(np.sum((y_lp > 1e-4) & (y_lp < 1.0 - 1e-4)))

    # 2. 120s single-threaded cold reference solve
    cold = solve_milp_traced(h_milp, n_bin=meta["n_bin"], time_limit=time_limit, mip_rel_gap=1e-4)
    u_ref = cold["u_final"]
    l_ref = cold["l_final"]
    r_bd = cold["root_bound"]
    pure_lp_gap = (u_ref - z_lp) / u_ref if (math.isfinite(u_ref) and u_ref > 0) else float("inf")
    root_cut_gap = (u_ref - r_bd) / u_ref if (math.isfinite(u_ref) and u_ref > 0 and math.isfinite(r_bd)) else float("inf")

    # 3. Structural oracle aggregate-cut LP-lift check (pure LP only, +-1 band around integer counts)
    z_lp_agg_exact = z_lp
    z_lp_agg_pm1 = z_lp
    if cold["y_final"] is not None:
        y_star = np.asarray(cold["y_final"], dtype=np.float64)
        rows_exact: List[Tuple[np.ndarray, float, float]] = []
        rows_pm1: List[Tuple[np.ndarray, float, float]] = []
        if fam == "clsp":
            N, T = inst.n_items, inst.n_periods
            ymat = y_star.reshape(N, T)
            # Per-item setup counts + per-period setup counts + total setups
            for i in range(N):
                idxs = np.arange(i * T, (i + 1) * T, dtype=np.int32)
                s = float(np.sum(ymat[i]))
                rows_exact.append((idxs, s, s))
                rows_pm1.append((idxs, max(0.0, s - 1.0), min(float(T), s + 1.0)))
            for t in range(T):
                idxs = np.array([i * T + t for i in range(N)], dtype=np.int32)
                s = float(np.sum(ymat[:, t]))
                rows_exact.append((idxs, s, s))
                rows_pm1.append((idxs, max(0.0, s - 1.0), min(float(N), s + 1.0)))
            all_idxs = np.arange(N * T, dtype=np.int32)
            tot = float(np.sum(ymat))
            rows_exact.append((all_idxs, tot, tot))
            rows_pm1.append((all_idxs, max(0.0, tot - 2.0), min(float(N * T), tot + 2.0)))
            h_e, _ = build_clsp_highs(inst, lp_relaxation=True, extra_aggregate_rows=rows_exact)
            h_p, _ = build_clsp_highs(inst, lp_relaxation=True, extra_aggregate_rows=rows_pm1)
        else:
            V, E = inst.n_nodes, inst.n_arcs
            for v in range(V):
                out_i = np.where(inst.arc_u == v)[0].astype(np.int32)
                if len(out_i) > 0:
                    s = float(np.sum(y_star[out_i]))
                    rows_exact.append((out_i, s, s))
                    rows_pm1.append((out_i, max(0.0, s - 1.0), min(float(len(out_i)), s + 1.0)))
                in_i = np.where(inst.arc_v == v)[0].astype(np.int32)
                if len(in_i) > 0:
                    s = float(np.sum(y_star[in_i]))
                    rows_exact.append((in_i, s, s))
                    rows_pm1.append((in_i, max(0.0, s - 1.0), min(float(len(in_i)), s + 1.0)))
            all_idxs = np.arange(E, dtype=np.int32)
            tot = float(np.sum(y_star))
            rows_exact.append((all_idxs, tot, tot))
            rows_pm1.append((all_idxs, max(0.0, tot - 2.0), min(float(E), tot + 2.0)))
            h_e, _ = build_mcnf_highs(inst, lp_relaxation=True, extra_aggregate_rows=rows_exact)
            h_p, _ = build_mcnf_highs(inst, lp_relaxation=True, extra_aggregate_rows=rows_pm1)
        z_lp_agg_exact, _ = solve_lp_value(h_e)
        z_lp_agg_pm1, _ = solve_lp_value(h_p)

    lp_gap_agg_exact = (u_ref - z_lp_agg_exact) / u_ref if (math.isfinite(u_ref) and u_ref > 0) else float("inf")
    lp_gap_agg_pm1 = (u_ref - z_lp_agg_pm1) / u_ref if (math.isfinite(u_ref) and u_ref > 0) else float("inf")
    total_wall = time.monotonic() - t_start

    return {
        "item_index": item["item_index"],
        "grid_index": item["grid_index"],
        "grid_id": item["grid_id"],
        "family": fam,
        "local_idx": item["local_idx"],
        "seed": item["seed"],
        "n_cols": meta["n_cols"],
        "n_rows": meta["n_rows"],
        "n_bin": meta["n_bin"],
        "n_frac_lp": n_frac,
        "z_lp": z_lp,
        "z_lp_agg_exact": z_lp_agg_exact,
        "z_lp_agg_pm1": z_lp_agg_pm1,
        "pure_lp_gap": pure_lp_gap,
        "root_cut_gap": root_cut_gap,
        "lp_gap_agg_exact": lp_gap_agg_exact,
        "lp_gap_agg_pm1": lp_gap_agg_pm1,
        "lp_lift_exact_pct": max(0.0, pure_lp_gap - lp_gap_agg_exact),
        "lp_lift_pm1_pct": max(0.0, pure_lp_gap - lp_gap_agg_pm1),
        "cold": cold,
        "context_vec": ctx.tolist(),
        "item_wall_sec": total_wall,
    }


def run_shard(work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str, time_limit: float) -> None:
    manifest = build_manifest(12)
    items = [it for it in manifest if start_idx <= it["item_index"] < end_idx]
    items_dir = work_dir / "items"
    receipts_dir = work_dir / "receipts"
    items_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    eff_workers = max(1, min(int(workers), len(items)))
    sum_item_wall = 0.0

    if eff_workers == 1:
        for it in items:
            out_p = items_dir / f"item_{it['item_index']:03d}.json"
            res = _eval_one(it, time_limit=time_limit)
            sum_item_wall += res["item_wall_sec"]
            out_p.write_text(json.dumps(res), encoding="utf-8")
            print(
                f"[{shard_id}] item={it['item_index']:02d} {it['grid_id']} "
                f"lp={res['pure_lp_gap']*100:.2f}% root={res['root_cut_gap']*100:.2f}% "
                f"TK2={res['cold']['T_K_2pct']:.2f}s Tg2={res['cold']['T_global_2pct']:.2f}s "
                f"Tg1={res['cold']['T_global_1pct']:.2f}s lift1={res['lp_lift_pm1_pct']*100:.2f}%",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            futs = {ex.submit(_eval_one, it, time_limit): it for it in items}
            for fut in as_completed(futs):
                it = futs[fut]
                res = fut.result()
                sum_item_wall += res["item_wall_sec"]
                out_p = items_dir / f"item_{it['item_index']:03d}.json"
                out_p.write_text(json.dumps(res), encoding="utf-8")
                print(
                    f"[{shard_id}] item={it['item_index']:02d} {it['grid_id']} "
                    f"lp={res['pure_lp_gap']*100:.2f}% root={res['root_cut_gap']*100:.2f}% "
                    f"TK2={res['cold']['T_K_2pct']:.2f}s Tg2={res['cold']['T_global_2pct']:.2f}s "
                    f"Tg1={res['cold']['T_global_1pct']:.2f}s lift1={res['lp_lift_pm1_pct']*100:.2f}%",
                    flush=True,
                )

    wall = time.monotonic() - t0
    receipt = {
        "shard_id": shard_id,
        "node": socket.gethostname(),
        "start_idx": start_idx,
        "end_idx": end_idx,
        "n_items": len(items),
        "eff_workers": eff_workers,
        "wall_sec": wall,
        "sum_item_wall_sec": sum_item_wall,
        "core_hours_eff_workers_wall": eff_workers * wall / 3600.0,
        "core_hours_item_wall_sum": sum_item_wall / 3600.0,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (receipts_dir / f"{shard_id}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[{shard_id}] DONE wall={wall:.2f}s core_h={receipt['core_hours_eff_workers_wall']:.4f}", flush=True)


def aggregate(work_dir: Path, out_json: Path) -> None:
    manifest = build_manifest(12)
    items_dir = work_dir / "items"
    receipts_dir = work_dir / "receipts"
    loaded: Dict[int, Dict[str, Any]] = {}
    for it in manifest:
        p = items_dir / f"item_{it['item_index']:03d}.json"
        if p.exists():
            loaded[it["item_index"]] = json.loads(p.read_text(encoding="utf-8"))

    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(receipts_dir.glob("*.json"))]
    total_ch_wall = sum(r["core_hours_eff_workers_wall"] for r in receipts)
    total_ch_sum = sum(r["core_hours_item_wall_sum"] for r in receipts)

    grid_summaries: List[Dict[str, Any]] = []
    for g in GATE0_GRIDS:
        gid = g["grid_id"]
        sub = [loaded[it["item_index"]] for it in manifest if it["grid_id"] == gid and it["item_index"] in loaded]
        if not sub:
            continue

        # Leave-one-out 11-peer Nearest-Context fixed-y LP completion warm-start gap (pure LP!)
        ctxs = np.array([r["context_vec"] for r in sub], dtype=np.float64)
        mu = np.mean(ctxs, axis=0)
        sd = np.maximum(np.std(ctxs, axis=0), 1e-6)
        z_ctxs = (ctxs - mu) / sd

        nn_gaps: List[float] = []
        for idx_i, rec_i in enumerate(sub):
            dists = np.linalg.norm(z_ctxs - z_ctxs[idx_i], axis=1)
            dists[idx_i] = float("inf")
            # Try top-3 nearest peers (like a mini retrieval pool!)
            peers = np.argsort(dists)[:3]
            inst_i = _make_inst(next(it for it in manifest if it["item_index"] == rec_i["item_index"]))
            best_nn_u = float("inf")
            for pj in peers:
                y_peer = sub[int(pj)]["cold"]["y_final"]
                if y_peer is None:
                    continue
                y_arr = np.asarray(y_peer, dtype=np.float64)
                if g["family"] == "clsp":
                    h_fix, _ = build_clsp_highs(inst_i, lp_relaxation=True, fixed_y=y_arr)
                else:
                    h_fix, _ = build_mcnf_highs(inst_i, lp_relaxation=True, fixed_y=y_arr)
                u_val, _ = solve_lp_value(h_fix)
                best_nn_u = min(best_nn_u, u_val)
            l_ref = rec_i["cold"]["l_final"]
            if math.isfinite(best_nn_u) and math.isfinite(l_ref) and l_ref > 0:
                nn_gaps.append((best_nn_u - l_ref) / l_ref)

        lp_gaps = [r["pure_lp_gap"] for r in sub]
        rt_gaps = [r["root_cut_gap"] for r in sub]
        lp_ex_gaps = [r["lp_gap_agg_exact"] for r in sub]
        lp_pm1_gaps = [r["lp_gap_agg_pm1"] for r in sub]
        tk2 = [min(r["cold"]["T_K_2pct"], 120.0) for r in sub]
        tg2 = [min(r["cold"]["T_global_2pct"], 120.0) for r in sub]
        tg1 = [min(r["cold"]["T_global_1pct"], 120.0) for r in sub]
        n_g2_15 = sum(1 for r in sub if r["cold"]["T_global_2pct"] <= 15.0)
        n_g2_30 = sum(1 for r in sub if r["cold"]["T_global_2pct"] <= 30.0)
        n_g1_120 = sum(1 for r in sub if r["cold"]["T_global_1pct"] <= 120.0)
        n_tk2_gt3 = sum(1 for r in sub if r["cold"]["T_K_2pct"] > 3.0)
        gap30s = [r["cold"]["gap_at_30s"] for r in sub if math.isfinite(r["cold"]["gap_at_30s"])]
        nodes = [r["cold"]["nodes_final"] for r in sub]

        grid_summaries.append(
            {
                "grid_id": gid,
                "family": g["family"],
                "n_loaded": len(sub),
                "dims": {"n_cols": sub[0]["n_cols"], "n_rows": sub[0]["n_rows"], "n_bin": sub[0]["n_bin"]},
                "pure_lp_gap_mean_pct": 100.0 * float(np.mean(lp_gaps)),
                "pure_lp_gap_min_pct": 100.0 * float(np.min(lp_gaps)),
                "pure_lp_gap_max_pct": 100.0 * float(np.max(lp_gaps)),
                "root_cut_gap_mean_pct": 100.0 * float(np.mean(rt_gaps)),
                "root_cut_gap_max_pct": 100.0 * float(np.max(rt_gaps)),
                "lp_gap_with_pm1_agg_mean_pct": 100.0 * float(np.mean(lp_pm1_gaps)),
                "lp_gap_with_exact_agg_mean_pct": 100.0 * float(np.mean(lp_ex_gaps)),
                "lp_lift_pm1_mean_pct": 100.0 * float(np.mean(lp_gaps) - np.mean(lp_pm1_gaps)),
                "lp_lift_exact_mean_pct": 100.0 * float(np.mean(lp_gaps) - np.mean(lp_ex_gaps)),
                "cold_T_K_2pct_mean_s": float(np.mean(tk2)),
                "cold_T_K_2pct_median_s": float(np.median(tk2)),
                "cold_T_global_2pct_mean_s": float(np.mean(tg2)),
                "cold_T_global_2pct_median_s": float(np.median(tg2)),
                "cold_T_global_1pct_mean_s": float(np.mean(tg1)),
                "cold_T_global_1pct_median_s": float(np.median(tg1)),
                "cold_global_2pct_le_15s": f"{n_g2_15}/{len(sub)}",
                "cold_global_2pct_le_30s": f"{n_g2_30}/{len(sub)}",
                "cold_1pct_witness_le_120s": f"{n_g1_120}/{len(sub)}",
                "cold_T_K_2pct_gt_3s": f"{n_tk2_gt3}/{len(sub)}",
                "cold_gap_at_30s_mean_pct": 100.0 * float(np.mean(gap30s)) if gap30s else None,
                "nodes_120s_mean": float(np.mean(nodes)),
                "loo_nn3_warm_gap_mean_pct": 100.0 * float(np.mean(nn_gaps)) if nn_gaps else None,
                "loo_nn3_warm_gap_median_pct": 100.0 * float(np.median(nn_gaps)) if nn_gaps else None,
                "loo_nn3_warm_gap_min_pct": 100.0 * float(np.min(nn_gaps)) if nn_gaps else None,
            }
        )

    summary = {
        "schema_version": "optionc_gate0_probe_v1",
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
    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--time-limit", type=float, default=5.0)
    p_run = sub.add_parser("run-shard")
    p_run.add_argument("--work-dir", type=Path, required=True)
    p_run.add_argument("--start-idx", type=int, required=True)
    p_run.add_argument("--end-idx", type=int, required=True)
    p_run.add_argument("--workers", type=int, default=12)
    p_run.add_argument("--shard-id", type=str, required=True)
    p_run.add_argument("--time-limit", type=float, default=120.0)
    p_agg = sub.add_parser("aggregate")
    p_agg.add_argument("--work-dir", type=Path, required=True)
    p_agg.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if args.cmd == "smoke":
        m = build_manifest(12)
        for idx in (0, 24):
            res = _eval_one(m[idx], time_limit=args.time_limit)
            print(
                f"SMOKE {res['grid_id']}: cols={res['n_cols']} rows={res['n_rows']} bin={res['n_bin']} "
                f"lp_gap={res['pure_lp_gap']*100:.2f}% root_gap={res['root_cut_gap']*100:.2f}% "
                f"lift_pm1={res['lp_lift_pm1_pct']*100:.2f}% lift_ex={res['lp_lift_exact_pct']*100:.2f}% "
                f"status={res['cold']['status']} wall={res['item_wall_sec']:.2f}s"
            )
    elif args.cmd == "run-shard":
        run_shard(args.work_dir, args.start_idx, args.end_idx, args.workers, args.shard_id, args.time_limit)
    elif args.cmd == "aggregate":
        aggregate(args.work_dir, args.out_json)


if __name__ == "__main__":
    main()
