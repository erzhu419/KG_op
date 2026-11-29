"""Round 5 Wave 2B Runner: 16-Target Spatial-Redistribution OOD Public-Structure Precheck
& Bounded <= 0.25 Core-Hour Dynamic Bidirectional Micro-Verification.

Read-only access ONLY to immutable `round4_tracka_ya` (and `phase1a_tracka_v1` if needed).
Exclusive remote NFS workdir:
  `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round5_dynamic_microcheck`

ZERO confirmation targets touched! Uses ONLY existing Round-4 dev targets:
- Stage 1 (`stage1-precheck`):
  - Calibrates frozen `Y / YP / YA` thresholds on the common verified 1% witness pool
    (`r_cut = 0.01, delta_cut = 0.05`, ZERO extra witness MIPs) from existing `round4_tracka_ya`
    calibration pools (`60` Primary + `25` Mixed), plus reports Round-4 `r_cut = 0.02` reference.
  - Runs the public-structure Spatial-Redistribution OOD precheck on ALL `8` Primary + `8` Mixed
    existing dev targets: exact total-demand conservation check and non-full-domain `R_0(C_OOD)`
    fraction (`>= 6/8` check) for `Y`, `YP`, `YA`.
- Stage 2 (`stage2-shard` / `stage2-single`):
  - Runs `4` existing dev targets (`ya_prim_dev_000, 001`, `ya_mix_dev_000, 001`) x `{ID, Spatial OOD}`
    = `8` scenarios, comparing `Dynamic-RQ` vs `Epoch-Matched Static-RQ` vs `Monolithic Static-RQ`
    under the frozen `30.0s` (`24s` learning + `6s` protected `B_0`) schedule.
  - Verifies live `generator_state_hash` mutation after Epoch 0, `raw_candidate_hash` divergence
    on identical `innovation_id`, cross-boundary probe expansion + programmatic `RegionBoundLedger`
    bound invalidation, pathwise `B_0` protection (`J_out <= J_{B_0, actual}`), frozen scorer
    immutability, and `observed_wall_sec <= 30.2s`.
- Stage 3 (`aggregate`):
  - Exports strict RFC-8259 compact `experiments/round5_dynamic_and_ood_microcheck_summary.json`
    with exact core-hour ledger (`<= 0.25 core-hours` hard cap!).
"""

from __future__ import annotations

import os

# Enforce single-threaded CPU execution BEFORE importing numpy/scipy/torch/highspy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import pickle
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

torch.set_num_threads(1)

from experiments.run_phase1a_tracka_cluster import (
    ALLOWED_CLUSTER_NODES,
    MAX_WORKERS_PER_NODE,
    _cost_to_dict,
    _deterministic_seed,
    _file_sha256,
    _peak_rss_mb,
    _truth_record_from_dict,
    json_safe_float,
    parse_safe_float,
    resolve_source_commit,
    sanitize_json,
    write_json_atomic,
)
from src.benchmarks.track_a_2sp_cflp import (
    TrackACFLPInstance,
    build_structured_context,
    verify_first_stage_lp_recourse,
)
from src.benchmarks.track_a_phase1a_adapter import (
    build_ya_trial_manifest,
    freeze_binary_aggregate_scales_on_train_fold,
    instantiate_phase1a_instance,
    solve_milp_with_discovery,
)
from src.core.config import collect_runtime_metadata, make_rng
from src.core.interfaces import StructuredContext, TruthRecord, VerificationDecision
from src.rendezvous.tracka_dynamic_protocol import (
    DynamicProtocolConfig,
    FrozenScorerSpec,
    apply_spatial_redistribution_ood,
    compare_dynamic_vs_static_provenance,
    evaluate_ex_post_discovery,
    run_dynamic_rq_arm,
    run_epoch_matched_static_rq_arm,
    run_monolithic_static_rq_arm,
)
from src.stalactite.calibration import (
    calibrate_pac_binomial,
    calibrate_split_conformal,
    compute_binary_aggregate_score,
    derive_public_facility_pairs,
)
from src.stalactite.explicit_cuts import (
    BinaryAggregateCutDomain,
    FullDomainCut,
    compute_domain_signature_hash,
)
from src.stalagmite.l1_parametric_law import L1ParametricLaw
from src.stalagmite.l2_neural_cfm import L2NeuralCFM

HARD_CORE_HOUR_CAP: float = 0.25
DEFAULT_SOURCE_YA_DIR: str = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_tracka_ya"
DEFAULT_WORK_DIR: str = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round5_dynamic_microcheck"
MICROCHECK_ARM_NAMES: Tuple[str, ...] = (
    "Dynamic-RQ",
    "Epoch-Matched Static-RQ",
    "Monolithic Static-RQ",
)
MICROCHECK_DEV_ROLE_INDICES: Tuple[int, ...] = (0, 1)  # Fixed pre-registered 2 Primary + 2 Mixed


def _code_hashes() -> Dict[str, str]:
    return {
        "dynamic_protocol_sha256": _file_sha256(
            REPO_ROOT / "src" / "rendezvous" / "tracka_dynamic_protocol.py"
        ),
        "explicit_cuts_sha256": _file_sha256(
            REPO_ROOT / "src" / "stalactite" / "explicit_cuts.py"
        ),
        "monotone_relaxation_sha256": _file_sha256(
            REPO_ROOT / "src" / "stalactite" / "monotone_relaxation.py"
        ),
        "adapter_sha256": _file_sha256(
            REPO_ROOT / "src" / "benchmarks" / "track_a_phase1a_adapter.py"
        ),
        "runner_sha256": _file_sha256(Path(__file__).resolve()),
    }


def _protocol_config(smoke: bool) -> DynamicProtocolConfig:
    if smoke:
        return DynamicProtocolConfig(
            total_horizon_sec=4.5,
            learning_cap_sec=3.5,
            b0_budget_sec=1.0,
            epoch_windows=((0.0, 1.0), (1.0, 2.2), (2.2, 3.5)),
            epoch_lp_quotas=(4, 6, 6),
            epoch_unfiltered_probes=(2, 2, 2),
            max_rejection_draws_per_epoch=32,
            r_cut=0.01,
            r_target=0.02,
            mip_rel_gap=1e-4,
            portfolio_cut_budget_sec=1.5,
            portfolio_gen_budget_sec=2.0,
            portfolio_gen_lp_quota=4,
            nn_lp_quota=4,
        )
    return DynamicProtocolConfig()


def _build_dev_manifest(smoke: bool) -> List[Dict[str, Any]]:
    if smoke:
        return build_ya_trial_manifest(
            n_primary_cal=5,
            n_primary_dev=2,
            n_mixed_cal=5,
            n_mixed_dev=2,
            n_fac=6,
            n_cust=12,
            n_scen=4,
            n_regions=3,
        )
    return build_ya_trial_manifest(
        n_primary_cal=60,
        n_primary_dev=8,
        n_mixed_cal=25,
        n_mixed_dev=8,
        n_fac=24,
        n_cust=48,
        n_scen=32,
        n_regions=6,
    )


def build_microcheck_scenarios(smoke: bool = False) -> List[Dict[str, Any]]:
    """Build exact 8 scenarios: 2 Primary + 2 Mixed existing dev targets x {ID, Spatial OOD}."""
    manifest = _build_dev_manifest(smoke=smoke)
    by_role: Dict[str, List[Dict[str, Any]]] = {}
    for row in manifest:
        by_role.setdefault(str(row["role"]), []).append(row)
    for rows in by_role.values():
        rows.sort(key=lambda r: int(r["role_index"]))

    scenarios: List[Dict[str, Any]] = []
    sc_idx = 0
    for fam_id, dev_role in (("F_primary", "ya_primary_dev"), ("F_mixed", "ya_mixed_dev")):
        role_rows = by_role[dev_role]
        for r_i in MICROCHECK_DEV_ROLE_INDICES:
            sp = role_rows[r_i]
            for cond in ("ID", "Spatial_OOD"):
                scenarios.append(
                    {
                        "scenario_index": sc_idx,
                        "scenario_id": f"{sp['instance_id']}_{cond}",
                        "family_id": fam_id,
                        "condition": cond,
                        "is_ood": bool(cond == "Spatial_OOD"),
                        "base_target_id": str(sp["instance_id"]),
                        "stage1_index": int(sp["stage1_index"]),
                        "role": str(sp["role"]),
                        "role_index": int(sp["role_index"]),
                        "seed": int(sp["seed"]),
                        "spec": dict(sp),
                    }
                )
                sc_idx += 1
    return scenarios


def calibrate_common_verified_pool_y_yp_ya(
    cal_instances: Sequence[TrackACFLPInstance],
    cal_contexts: Sequence[StructuredContext],
    cal_truths: Sequence[TruthRecord],
    cal_pools: Sequence[List[np.ndarray]],
    l1_model: Any,
    *,
    s_ind: float,
    s_pair: float,
    s_total: float,
    r_cut: float = 0.01,
    delta_cut: float = 0.05,
    beta_cal: float = 0.05,
) -> Dict[str, Any]:
    """Calibrate Y, YP, YA jointly on ONE common verified K_{r_cut} witness pool (ZERO witness MIPs).

    Honors GPT-6 Pro §3.2-§3.3:
    - Filters every candidate strictly through `verify_first_stage_lp_recourse` against
      `J(y,e) <= (1 + r_cut) * L_i`.
    - Keeps unknown tasks as `+inf` (NEVER drops tasks).
    - Guarantees `q_YP <= q_YA` on the common verified pool.
    """
    t0 = time.perf_counter()
    n_cal = len(cal_instances)
    scores_Y = np.full(n_cal, np.inf, dtype=np.float64)
    scores_YP = np.full(n_cal, np.inf, dtype=np.float64)
    scores_YA = np.full(n_cal, np.inf, dtype=np.float64)
    eligible_counts: List[int] = []

    for i in range(n_cal):
        inst = cal_instances[i]
        ctx = cal_contexts[i]
        tr = cal_truths[i]
        pool = cal_pools[i]
        l_i = float(tr.dual_bound)
        u_i = float(tr.primal_value)
        if not (math.isfinite(l_i) and l_i >= 0.0):
            eligible_counts.append(0)
            continue

        eff_eps = float(r_cut) * l_i
        obj_budget = l_i + eff_eps
        cands: List[np.ndarray] = []
        if (
            tr.primal_solution is not None
            and math.isfinite(u_i)
            and tr.feasibility_residual <= 1e-6
            and tr.integrality_residual <= 1e-6
            and u_i <= obj_budget
        ):
            cands.append(np.asarray(tr.primal_solution, dtype=np.float64).ravel())
        cands.extend(np.asarray(x, dtype=np.float64).ravel() for x in pool)

        # Deduplicate exact candidates and verify each once via LP recourse
        d_first = 2 * inst.n_fac
        seen: Dict[bytes, bool] = {}
        verified_cands: List[np.ndarray] = []
        for c in cands:
            if c.size != d_first or not np.all(np.isfinite(c)):
                continue
            canon = np.ascontiguousarray(np.where(c == 0.0, 0.0, c), dtype=np.float64)
            kb = canon.tobytes()
            if kb in seen:
                continue
            seen[kb] = True
            ver = verify_first_stage_lp_recourse(inst, canon)
            v_feas = float(ver.metadata.get("feasibility_residual", np.inf))
            v_int = float(ver.metadata.get("integrality_residual", np.inf))
            subj_ok = False
            if ver.subject_payload is not None:
                sv = np.asarray(ver.subject_payload, dtype=np.float64).ravel()
                if sv.shape == canon.shape and np.all(np.isfinite(sv)):
                    subj_ok = bool(np.array_equal(np.where(sv == 0.0, 0.0, sv), canon))
            cons_obj = float(ver.objective_interval[1]) + (1e-7 if eff_eps >= 1e-5 else 0.0)
            if (
                ver.decision == VerificationDecision.VERIFIED_FEASIBLE
                and subj_ok
                and math.isfinite(v_feas)
                and math.isfinite(v_int)
                and v_feas <= 1e-7
                and v_int <= 1e-7
                and float(ver.objective_interval[1]) <= obj_budget
                and cons_obj <= obj_budget
            ):
                verified_cands.append(canon)

        eligible_counts.append(len(verified_cands))
        if not verified_cands:
            continue

        st = l1_model.predict_marginal_stats(ctx)
        q_prob = np.asarray(st["bin_prob"], dtype=np.float64)
        pairs_i = derive_public_facility_pairs(facility_coords=inst.facility_coords)
        m = inst.n_fac

        scores_Y[i] = min(
            compute_binary_aggregate_score(
                x[:m], q_prob, pairs=(), include_total=False, s_ind=1.0, s_pair=1.0, s_total=1.0
            )
            for x in verified_cands
        )
        scores_YP[i] = min(
            compute_binary_aggregate_score(
                x[:m], q_prob, pairs=pairs_i, include_total=False, s_ind=s_ind, s_pair=s_pair, s_total=1.0
            )
            for x in verified_cands
        )
        scores_YA[i] = min(
            compute_binary_aggregate_score(
                x[:m], q_prob, pairs=pairs_i, include_total=True, s_ind=s_ind, s_pair=s_pair, s_total=s_total
            )
            for x in verified_cands
        )

    def _pack(arr: np.ndarray) -> Dict[str, Any]:
        c_sc = calibrate_split_conformal(arr, delta_cut=delta_cut)
        c_pac = calibrate_pac_binomial(arr, delta_cut=delta_cut, beta_cal=beta_cal)
        return {
            "q_hat": json_safe_float(c_sc.q_hat),
            "order_statistic_k": c_sc.order_statistic_k,
            "n_cal": int(c_sc.n_cal),
            "n_finite": int(c_sc.n_finite),
            "n_unknown_inf": int(c_sc.n_infinite),
            "is_full_domain_fallback": bool(c_sc.is_full_domain_fallback),
            "pac_q_hat": json_safe_float(c_pac.q_hat),
            "pac_order_statistic_k": c_pac.order_statistic_k,
        }

    cal_Y = _pack(scores_Y)
    cal_YP = _pack(scores_YP)
    cal_YA = _pack(scores_YA)

    q_yp_f = parse_safe_float(cal_YP["q_hat"])
    q_ya_f = parse_safe_float(cal_YA["q_hat"])
    if math.isfinite(q_yp_f) and math.isfinite(q_ya_f) and q_yp_f > q_ya_f + 1e-12:
        raise AssertionError(
            f"Common-pool calibration invariant violated: q_YP={q_yp_f} > q_YA={q_ya_f}"
        )

    return {
        "r_cut": float(r_cut),
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
        "n_cal": int(n_cal),
        "mean_eligible_pool_size": float(np.mean(eligible_counts)) if eligible_counts else 0.0,
        "q_YP_le_q_YA_ok": bool((not math.isfinite(q_ya_f)) or (q_yp_f <= q_ya_f + 1e-12)),
        "wall_sec": float(time.perf_counter() - t0),
        "Y": cal_Y,
        "YP": cal_YP,
        "YA": cal_YA,
    }


def _evaluate_ood_public_structure_for_family(
    *,
    family_id: str,
    dev_specs: Sequence[Dict[str, Any]],
    l1_model: Any,
    s_ind: float,
    s_pair: float,
    s_total: float,
    thresholds_by_geom: Dict[str, float],
    n_regions: int = 6,
) -> Dict[str, Any]:
    """Run public-structure OOD precheck on all dev targets for one family (ZERO OOD truth access!)."""
    per_target: List[Dict[str, Any]] = []
    non_full_counts = {g: 0 for g in ("Y", "YP", "YA")}
    max_rel_err_all = 0.0

    for sp in dev_specs:
        inst_id = instantiate_phase1a_instance(sp)
        inst_ood = apply_spatial_redistribution_ood(
            inst_id, target_id=str(sp["instance_id"]), n_regions=n_regions
        )
        max_rel_err = float(inst_ood.metadata["ood_max_rel_total_demand_err"])
        max_rel_err_all = max(max_rel_err_all, max_rel_err)

        ctx_ood = build_structured_context(inst_ood)
        full_sig = compute_domain_signature_hash(FullDomainCut(ctx_ood))
        st_ood = l1_model.predict_marginal_stats(ctx_ood)
        pairs_ood = derive_public_facility_pairs(facility_coords=inst_ood.facility_coords)

        geom_rows: Dict[str, Any] = {}
        for g_tag in ("Y", "YP", "YA"):
            q_val = float(thresholds_by_geom[g_tag])
            dom = BinaryAggregateCutDomain(
                context=ctx_ood,
                q_hat=q_val,
                q_prob_bin=np.asarray(st_ood["bin_prob"], dtype=np.float64),
                pairs=() if g_tag == "Y" else pairs_ood,
                include_total=(g_tag == "YA"),
                s_ind=1.0 if g_tag == "Y" else float(s_ind),
                s_pair=1.0 if g_tag == "Y" else float(s_pair),
                s_total=1.0 if g_tag != "YA" else float(s_total),
                empty_binary_fallback="monotone_nearest_union",
            )
            sig = compute_domain_signature_hash(dom)
            non_full = bool(sig != full_sig)
            if non_full:
                non_full_counts[g_tag] += 1
            vf = dom.log_volume_and_fixing()
            geom_rows[g_tag] = {
                "q_hat": json_safe_float(q_val),
                "non_full_domain": non_full,
                "domain_signature_hash": sig,
                "n_fixed_binaries": int(round(vf["n_fixed_binaries"])),
                "n_aggregate_rows": int(round(vf["n_aggregate_rows"])),
                "binary_combinatorial_pruned_fraction": json_safe_float(
                    vf["binary_combinatorial_pruned_fraction"]
                ),
                "binary_combinatorial_log2_reduction": json_safe_float(
                    vf["binary_combinatorial_log2_reduction"]
                ),
            }

        per_target.append(
            {
                "target_id": str(sp["instance_id"]),
                "seed": int(sp["seed"]),
                "ood_region_g": int(inst_ood.metadata["ood_region_g"]),
                "max_rel_total_demand_err": json_safe_float(max_rel_err),
                "geometries": geom_rows,
            }
        )

    n_dev = len(dev_specs)
    summary_by_geom = {}
    for g_tag in ("Y", "YP", "YA"):
        cnt = non_full_counts[g_tag]
        summary_by_geom[g_tag] = {
            "q_hat": json_safe_float(thresholds_by_geom[g_tag]),
            "n_non_full_domain": int(cnt),
            "n_targets": int(n_dev),
            "fraction_non_full_domain": json_safe_float(float(cnt) / float(max(1, n_dev))),
            "passes_ge_6_of_8": bool(cnt >= 6) if n_dev == 8 else bool(cnt >= max(1, math.ceil(0.75 * n_dev))),
            "mean_comb_pruned_fraction": json_safe_float(
                float(
                    np.mean(
                        [
                            parse_safe_float(t["geometries"][g_tag]["binary_combinatorial_pruned_fraction"])
                            for t in per_target
                        ]
                    )
                )
            ),
            "mean_n_fixed_binaries": json_safe_float(
                float(np.mean([t["geometries"][g_tag]["n_fixed_binaries"] for t in per_target]))
            ),
            "mean_n_aggregate_rows": json_safe_float(
                float(np.mean([t["geometries"][g_tag]["n_aggregate_rows"] for t in per_target]))
            ),
        }

    return {
        "family_id": family_id,
        "n_dev_targets": int(n_dev),
        "exact_total_demand_conservation_ok": bool(max_rel_err_all <= 1e-11),
        "max_rel_total_demand_err": json_safe_float(max_rel_err_all),
        "by_geometry": summary_by_geom,
        "per_target": per_target,
    }


# ---------------------------------------------------------------------------
# Stage 1: Common-Pool 1% Calibration + 16-Target Spatial OOD Precheck
# ---------------------------------------------------------------------------


def cmd_stage1_precheck(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    node = socket.gethostname().split(".")[0]
    if not (args.smoke or args.allow_non_cluster_smoke) and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(f"Stage-1 precheck MUST run on node001-node006, got {node}")

    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    source_ya_dir = Path(args.source_ya_dir).resolve()
    manifest = _build_dev_manifest(smoke=args.smoke)
    by_role: Dict[str, List[Dict[str, Any]]] = {}
    for row in manifest:
        by_role.setdefault(str(row["role"]), []).append(row)
    for rows in by_role.values():
        rows.sort(key=lambda r: int(r["role_index"]))

    eff_delta = 0.20 if args.smoke else float(args.delta_cut)
    fam_configs = (
        ("F_primary", "ya_primary_cal", "ya_primary_dev", 0.20, 1.0),
        ("F_mixed", "ya_mixed_cal", "ya_mixed_dev", 0.40, 2.5),
    )

    bundles_out: Dict[str, Any] = {}
    precheck_r1pct: Dict[str, Any] = {}
    precheck_r2pct: Dict[str, Any] = {}
    cal_summary: Dict[str, Any] = {}

    for fam_i, (fam_id, cal_role, dev_role, exp_cap, lam_e) in enumerate(fam_configs):
        cal_specs = by_role[cal_role]
        dev_specs = by_role[dev_role]

        if args.smoke:
            # Tiny self-contained smoke train + cal (disjoint seeds)
            sm_base = 20289000 if fam_id == "F_primary" else 20299000
            trn_insts, trn_ctxs, trn_sols = [], [], []
            for k in range(4):
                sp_tr = {
                    "instance_id": f"r5_sm_trn_{fam_id}_{k:02d}",
                    "seed": sm_base + k,
                    "gamma": 1.35,
                    "lambda_F": 2.5,
                    "xi": 0.03,
                    "expansion_cap_ratio": exp_cap,
                    "lambda_E": lam_e,
                    "demand_multiplier": 1.0,
                    "n_fac": 6,
                    "n_cust": 12,
                    "n_scen": 4,
                    "n_regions": 3,
                }
                itr = instantiate_phase1a_instance(sp_tr)
                rtr, _ = solve_milp_with_discovery(itr, time_limit=5.0, mip_rel_gap=1e-4, random_seed=sp_tr["seed"])
                assert rtr.primal_solution is not None
                trn_insts.append(itr)
                trn_ctxs.append(build_structured_context(itr))
                trn_sols.append(rtr.primal_solution.copy())

            l1 = L1ParametricLaw(max_rank=4, ridge_alpha=1.0, min_std=0.03)
            l1.fit(trn_ctxs, trn_sols, encode_fn=None, rng=make_rng(301 + fam_i))
            l2n = L2NeuralCFM(space_mode="latent_r", latent_r=4, hidden_dim=32, n_epochs=15, ode_solver="heun", ode_steps=6)
            l2n.fit(trn_ctxs, trn_sols, encode_fn=None, rng=make_rng(401 + fam_i))
            ya_scales = freeze_binary_aggregate_scales_on_train_fold(trn_insts, trn_ctxs, trn_sols, max_rank=4)

            cal_insts, cal_ctxs, cal_truths, cal_pools = [], [], [], []
            for sp in cal_specs:
                sp_gen = {**sp, "n_regions": 3}  # 6 fac = 2 * 3 regions
                ic = instantiate_phase1a_instance(sp_gen)
                rc, telc = solve_milp_with_discovery(ic, time_limit=5.0, mip_rel_gap=1e-4, random_seed=int(sp["seed"]))
                cal_insts.append(ic)
                cal_ctxs.append(build_structured_context(ic))
                cal_truths.append(rc)
                cal_pools.append([np.asarray(v, dtype=np.float64) for v in telc["incumbent_pool"]])
            dev_specs_eff = [{**sp, "n_regions": 3} for sp in dev_specs]
            source_bundle_sha = "smoke_in_memory"
        else:
            pkl_path = source_ya_dir / "stage2_cal" / f"{fam_id}_bundle.pkl"
            if not pkl_path.exists():
                raise FileNotFoundError(f"Missing immutable round4_tracka_ya bundle: {pkl_path}")
            source_bundle_sha = _file_sha256(pkl_path)
            with open(pkl_path, "rb") as fh:
                ya_bundle = pickle.load(fh)
            l1 = ya_bundle["models"]["L1"]
            l2n = ya_bundle["models"]["L2N"]
            ya_scales = dict(ya_bundle["YA_scales"])

            cal_insts, cal_ctxs, cal_truths, cal_pools = [], [], [], []
            for sp in cal_specs:
                s1_path = source_ya_dir / "stage1_raw" / f"inst_{int(sp['stage1_index']):03d}.json"
                s1_raw = json.loads(s1_path.read_text(encoding="utf-8"))
                ic = instantiate_phase1a_instance(sp)
                cal_insts.append(ic)
                cal_ctxs.append(build_structured_context(ic))
                cal_truths.append(_truth_record_from_dict(s1_raw["truth_record"]))
                cal_pools.append([np.asarray(v, dtype=np.float64) for v in s1_raw["incumbent_pool"]])
            dev_specs_eff = list(dev_specs)

        s_ind = float(ya_scales["s_ind"])
        s_pair = float(ya_scales["s_pair"])
        s_total = float(ya_scales["s_total"])

        # Common verified 1% pool calibration (r_cut = 0.01, frozen Phase 1B spec)
        cal_1pct = calibrate_common_verified_pool_y_yp_ya(
            cal_insts,
            cal_ctxs,
            cal_truths,
            cal_pools,
            l1,
            s_ind=s_ind,
            s_pair=s_pair,
            s_total=s_total,
            r_cut=0.01,
            delta_cut=eff_delta,
            beta_cal=float(args.beta_cal),
        )
        # Also 2% common-pool cross-reference
        cal_2pct = calibrate_common_verified_pool_y_yp_ya(
            cal_insts,
            cal_ctxs,
            cal_truths,
            cal_pools,
            l1,
            s_ind=s_ind,
            s_pair=s_pair,
            s_total=s_total,
            r_cut=0.02,
            delta_cut=eff_delta,
            beta_cal=float(args.beta_cal),
        )

        thresh_1pct = {
            "Y": parse_safe_float(cal_1pct["Y"]["q_hat"]),
            "YP": parse_safe_float(cal_1pct["YP"]["q_hat"]),
            "YA": parse_safe_float(cal_1pct["YA"]["q_hat"]),
        }
        thresh_2pct = {
            "Y": parse_safe_float(cal_2pct["Y"]["q_hat"]),
            "YP": parse_safe_float(cal_2pct["YP"]["q_hat"]),
            "YA": parse_safe_float(cal_2pct["YA"]["q_hat"]),
        }

        precheck_r1pct[fam_id] = _evaluate_ood_public_structure_for_family(
            family_id=fam_id,
            dev_specs=dev_specs_eff,
            l1_model=l1,
            s_ind=s_ind,
            s_pair=s_pair,
            s_total=s_total,
            thresholds_by_geom=thresh_1pct,
            n_regions=6,
        )
        precheck_r2pct[fam_id] = _evaluate_ood_public_structure_for_family(
            family_id=fam_id,
            dev_specs=dev_specs_eff,
            l1_model=l1,
            s_ind=s_ind,
            s_pair=s_pair,
            s_total=s_total,
            thresholds_by_geom=thresh_2pct,
            n_regions=6,
        )

        cal_summary[fam_id] = {
            "source_ya_bundle_sha256": source_bundle_sha,
            "scales": {"s_ind": s_ind, "s_pair": s_pair, "s_total": s_total},
            "common_pool_r1pct": cal_1pct,
            "common_pool_r2pct": cal_2pct,
        }
        bundles_out[fam_id] = {
            "L1": l1,
            "L2N": l2n,
            "scales": {"s_ind": s_ind, "s_pair": s_pair, "s_total": s_total},
            "thresholds_r1pct": thresh_1pct,
            "thresholds_r2pct": thresh_2pct,
        }

    wall_sec = time.perf_counter() - t0
    pkl_path = work_dir / "precheck_bundles.pkl"
    tmp_pkl = pkl_path.with_name(pkl_path.name + f".tmp.{os.getpid()}")
    with open(tmp_pkl, "wb") as fh:
        pickle.dump(bundles_out, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_pkl.replace(pkl_path)

    payload = {
        "stage": "stage1_precheck",
        "run_id": str(args.run_id),
        "smoke": bool(args.smoke),
        "node": node,
        "source_commit": resolve_source_commit(args.source_commit),
        "code_hashes": _code_hashes(),
        "wall_sec": json_safe_float(wall_sec),
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
        "calibration": cal_summary,
        "ood_public_structure_precheck_r1pct": precheck_r1pct,
        "ood_public_structure_precheck_r2pct": precheck_r2pct,
        "zero_confirmation_targets_touched": True,
        "runtime_metadata": collect_runtime_metadata(),
    }
    write_json_atomic(work_dir / "stage1_precheck.json", payload)
    print(
        json.dumps(
            {
                "stage": "stage1-precheck",
                "wall_sec": round(wall_sec, 4),
                "F_primary_r1pct_non_full": {
                    g: f"{precheck_r1pct['F_primary']['by_geometry'][g]['n_non_full_domain']}/{precheck_r1pct['F_primary']['n_dev_targets']}"
                    for g in ("Y", "YP", "YA")
                },
                "F_mixed_r1pct_non_full": {
                    g: f"{precheck_r1pct['F_mixed']['by_geometry'][g]['n_non_full_domain']}/{precheck_r1pct['F_mixed']['n_dev_targets']}"
                    for g in ("Y", "YP", "YA")
                },
            }
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Stage 2: 8-Scenario Dynamic vs Static Cluster Micro-Verification
# ---------------------------------------------------------------------------


def _serialize_arm_compact(arm_res: Dict[str, Any], ex_post: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Strip numpy arrays and keep compact, strict RFC-8259 audit telemetry."""
    out = {
        "arm_name": arm_res["arm_name"],
        "dynamic_enabled": bool(arm_res["dynamic_enabled"]),
        "online_feedback_active": bool(arm_res["online_feedback_active"]),
        "geometry_tag": arm_res["geometry_tag"],
        "execution_position": arm_res.get("execution_position"),
        "scorer_fingerprint": arm_res["scorer_fingerprint"],
        "scorer_immutable_ok": bool(arm_res["scorer_immutable_ok"]),
        "initial_q_hat": json_safe_float(parse_safe_float(arm_res["initial_q_hat"])),
        "final_q_hat": json_safe_float(parse_safe_float(arm_res["final_q_hat"])),
        "monotone_expansion_count": int(arm_res.get("monotone_expansion_count", 0)),
        "extra_delta_cut_spent": json_safe_float(arm_res.get("extra_delta_cut_spent", 0.0)),
        "expansion_history": sanitize_json(arm_res.get("expansion_history", [])),
        "epoch_state_hashes": list(arm_res.get("epoch_state_hashes", [])),
        "generator_state_hash_mutated_after_ep0": bool(
            arm_res.get("generator_state_hash_mutated_after_ep0", False)
        ),
        "update_events": sanitize_json(arm_res.get("update_events", [])),
        "trigger_events": sanitize_json(arm_res.get("trigger_events", [])),
        "epoch_summaries": sanitize_json(arm_res.get("epoch_summaries", [])),
        "proposal_provenance": sanitize_json(arm_res.get("proposal_provenance", [])),
        "bound_ledger_audit": sanitize_json(arm_res.get("bound_ledger_audit", {})),
        "total_lp_completed": int(arm_res.get("total_lp_completed", 0)),
        "total_unfiltered_probes_completed": int(arm_res.get("total_unfiltered_probes_completed", 0)),
        "total_milp_nodes": int(arm_res.get("total_milp_nodes", 0)),
        "learning_wall_sec": json_safe_float(arm_res["learning_wall_sec"]),
        "observed_wall_sec": json_safe_float(arm_res["observed_wall_sec"]),
        "b0_audit": sanitize_json(arm_res.get("b0_audit", {})),
        "J_learn": json_safe_float(arm_res["J_learn"]),
        "J_b0_actual": json_safe_float(arm_res["J_b0_actual"]),
        "J_out": json_safe_float(arm_res["J_out"]),
        "output_solution_hash": arm_res.get("output_solution_hash"),
        "output_source": arm_res.get("output_source"),
        "b0_pathwise_protected": bool(arm_res["b0_pathwise_protected"]),
        "T_stat_2pct": json_safe_float(arm_res["T_stat_2pct"]),
        "delivered_stat_2pct": bool(arm_res["delivered_stat_2pct"]),
        "stat_cert_epoch": arm_res.get("stat_cert_epoch"),
        "stat_cert_bound_scope": arm_res.get("stat_cert_bound_scope"),
        "stat_cert_before_first_update": bool(arm_res.get("stat_cert_before_first_update", False)),
        "T_global_2pct": json_safe_float(arm_res["T_global_2pct"]),
        "delivered_global_2pct": bool(arm_res["delivered_global_2pct"]),
        "early_stop_stat_wall_sec": json_safe_float(arm_res["early_stop_stat_wall_sec"]),
        "cost_breakdown": _cost_to_dict(arm_res["cost_ledger"]),
    }
    if ex_post is not None:
        out["ex_post_discovery"] = {
            "T_K_2pct": json_safe_float(ex_post["T_K_2pct"]),
            "hit_K_2pct": bool(ex_post["hit_K_2pct"]),
            "rel_gap_to_L_ref": json_safe_float(ex_post["rel_gap_to_L_ref"]),
        }
    else:
        out["ex_post_discovery"] = None
    return sanitize_json(out)


def cmd_stage2_single(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    scenarios = build_microcheck_scenarios(smoke=args.smoke)
    sc_idx = int(args.scenario_index)
    if not (0 <= sc_idx < len(scenarios)):
        raise ValueError(f"scenario_index={sc_idx} out of [0, {len(scenarios)})")
    sc = scenarios[sc_idx]
    work_dir = Path(args.work_dir).resolve()
    source_ya_dir = Path(args.source_ya_dir).resolve()
    cfg = _protocol_config(smoke=args.smoke)

    with open(work_dir / "precheck_bundles.pkl", "rb") as fh:
        bundles = pickle.load(fh)
    fb = bundles[sc["family_id"]]
    l1 = fb["L1"]
    l2n = fb["L2N"]
    s_ind = float(fb["scales"]["s_ind"])
    s_pair = float(fb["scales"]["s_pair"])
    s_total = float(fb["scales"]["s_total"])
    geom = str(args.geometry).upper()
    q_0 = float(fb["thresholds_r1pct"][geom])

    spec_gen = dict(sc["spec"])
    if args.smoke:
        spec_gen["n_regions"] = 3
    inst_id = instantiate_phase1a_instance(spec_gen)
    if sc["is_ood"]:
        inst = apply_spatial_redistribution_ood(
            inst_id, target_id=sc["base_target_id"], n_regions=6
        )
    else:
        inst = inst_id
    ctx = build_structured_context(inst)

    scorer = FrozenScorerSpec.from_l1_and_geometry(
        geometry_tag=geom,
        inst=inst,
        ctx=ctx,
        l1_model=l1,
        q_0=q_0,
        s_ind=s_ind,
        s_pair=s_pair,
        s_total=s_total,
        r_cut=cfg.r_cut,
        r_target=cfg.r_target,
    )

    # Load ex-post L_ref ONLY for ID scenarios (NEVER passed to any online arm!)
    l_ref: Optional[float] = None
    if (not sc["is_ood"]) and (not args.smoke):
        s1_path = source_ya_dir / "stage1_raw" / f"inst_{int(sc['stage1_index']):03d}.json"
        if s1_path.exists():
            s1_raw = json.loads(s1_path.read_text(encoding="utf-8"))
            l_ref = float(_truth_record_from_dict(s1_raw["truth_record"]).dual_bound)

    # Randomized deterministic arm execution order per scenario
    rng_ord = make_rng(_deterministic_seed("r5_dyn_arm_order", sc["scenario_id"], sc["seed"]))
    arm_order = list(MICROCHECK_ARM_NAMES)
    rng_ord.shuffle(arm_order)

    archive_id = f"{sc['family_id']}_r4_cal"
    raw_arms: Dict[str, Dict[str, Any]] = {}
    for pos, arm_name in enumerate(arm_order):
        if arm_name == "Dynamic-RQ":
            res = run_dynamic_rq_arm(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=l2n,
                target_id=sc["scenario_id"],
                archive_id=archive_id,
                base_seed=int(sc["seed"]),
                config=cfg,
            )
        elif arm_name == "Epoch-Matched Static-RQ":
            res = run_epoch_matched_static_rq_arm(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=l2n,
                target_id=sc["scenario_id"],
                archive_id=archive_id,
                base_seed=int(sc["seed"]),
                config=cfg,
            )
        elif arm_name == "Monolithic Static-RQ":
            res = run_monolithic_static_rq_arm(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=l2n,
                target_id=sc["scenario_id"],
                archive_id=archive_id,
                base_seed=int(sc["seed"]),
                config=cfg,
            )
        else:
            raise ValueError(f"Unknown arm {arm_name}")
        res["execution_position"] = int(pos)
        raw_arms[arm_name] = res

    # Post-hoc exogenous innovation provenance comparison: Dynamic-RQ vs Epoch-Matched Static-RQ
    prov_cmp = compare_dynamic_vs_static_provenance(
        raw_arms["Dynamic-RQ"], raw_arms["Epoch-Matched Static-RQ"]
    )

    # Programmatic RegionBoundLedger bound-invalidation verification on live Dynamic-RQ ledger
    dyn_ledger = raw_arms["Dynamic-RQ"]["bound_ledger"]
    live_invalidation_checks: List[Dict[str, Any]] = []
    for ev in dyn_ledger.expansion_events:
        old_ep = int(ev["old_epoch"])
        new_ep = int(ev["new_epoch"])
        raised_val_err = False
        try:
            dyn_ledger.get_bound(old_ep, "restricted_epoch", query_epoch=new_ep)
        except ValueError:
            raised_val_err = True
        b0_ep_tag = len(cfg.epoch_windows)
        b0_global_ok = False
        try:
            g_bd = dyn_ledger.get_bound(b0_ep_tag, "global", query_epoch=new_ep)
            b0_global_ok = math.isfinite(g_bd)
        except (KeyError, ValueError):
            b0_global_ok = False
        live_invalidation_checks.append(
            {
                "old_epoch": old_ep,
                "new_epoch": new_ep,
                "reason": ev["reason"],
                "old_restricted_bound_raised_value_error": raised_val_err,
                "b0_global_bound_valid_after_expansion": b0_global_ok,
            }
        )

    # Verify identical B_0 seed across all 3 arms
    b0_seeds = {a: raw_arms[a]["b0_audit"]["b0_seed"] for a in MICROCHECK_ARM_NAMES}
    b0_seeds_identical = len(set(b0_seeds.values())) == 1

    # Compact arms serialization + ex-post discovery (ID only)
    arms_out: Dict[str, Any] = {}
    for arm_name in MICROCHECK_ARM_NAMES:
        ex_p = (
            evaluate_ex_post_discovery(raw_arms[arm_name], l_ref, horizon_sec=cfg.total_horizon_sec)
            if (l_ref is not None and math.isfinite(l_ref))
            else None
        )
        arms_out[arm_name] = _serialize_arm_compact(raw_arms[arm_name], ex_p)

    # Keep sample matched provenance pair (ep0 identical + ep1 diverged) for crisp audit receipt
    dyn_by_id = {p["innovation_id"]: p for p in arms_out["Dynamic-RQ"]["proposal_provenance"]}
    sta_by_id = {p["innovation_id"]: p for p in arms_out["Epoch-Matched Static-RQ"]["proposal_provenance"]}
    sample_ep0 = None
    sample_post_ep0 = None
    for iid in sorted(set(dyn_by_id.keys()) & set(sta_by_id.keys())):
        dp, sp_p = dyn_by_id[iid], sta_by_id[iid]
        if dp["epoch"] == 0 and sample_ep0 is None:
            sample_ep0 = {
                "innovation_id": iid,
                "dynamic_state_hash": dp["generator_state_hash"],
                "static_state_hash": sp_p["generator_state_hash"],
                "dynamic_raw_hash": dp["raw_candidate_hash"],
                "static_raw_hash": sp_p["raw_candidate_hash"],
                "dynamic_y_hash": dp["y_candidate_hash"],
                "static_y_hash": sp_p["y_candidate_hash"],
            }
        elif dp["epoch"] >= 1 and dp["raw_candidate_hash"] != sp_p["raw_candidate_hash"] and sample_post_ep0 is None:
            sample_post_ep0 = {
                "innovation_id": iid,
                "dynamic_state_hash": dp["generator_state_hash"],
                "static_state_hash": sp_p["generator_state_hash"],
                "dynamic_raw_hash": dp["raw_candidate_hash"],
                "static_raw_hash": sp_p["raw_candidate_hash"],
                "dynamic_y_hash": dp["y_candidate_hash"],
                "static_y_hash": sp_p["y_candidate_hash"],
            }

    scenario_wall = time.perf_counter() - t0
    payload = {
        "scenario": {k: v for k, v in sc.items() if k != "spec"},
        "geometry_tag": geom,
        "q_0": json_safe_float(q_0),
        "ood_region_g": inst.metadata.get("ood_region_g") if sc["is_ood"] else None,
        "node": socket.gethostname().split(".")[0],
        "arm_execution_order": arm_order,
        "ex_post_L_ref": json_safe_float(l_ref) if l_ref is not None else None,
        "b0_seeds_identical_across_arms": b0_seeds_identical,
        "provenance_comparison": prov_cmp,
        "sample_matched_provenance": {
            "epoch0": sample_ep0,
            "post_epoch0_diverged": sample_post_ep0,
        },
        "live_bound_invalidation_checks": live_invalidation_checks,
        "arms": arms_out,
        "scenario_worker_wall_sec": json_safe_float(scenario_wall),
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
    }

    write_json_atomic(Path(args.out_path), payload)
    print(
        json.dumps(
            {
                "stage": "stage2-single",
                "scenario_index": sc_idx,
                "scenario_id": sc["scenario_id"],
                "wall_sec": round(scenario_wall, 3),
                "dyn_state_mutated": raw_arms["Dynamic-RQ"]["generator_state_hash_mutated_after_ep0"],
                "raw_diverged": prov_cmp["post_epoch0_raw_hash_diverged"],
                "y_diverged": prov_cmp["post_epoch0_y_hash_diverged"],
                "expansions": raw_arms["Dynamic-RQ"]["monotone_expansion_count"],
                "b0_protected_all": all(raw_arms[a]["b0_pathwise_protected"] for a in MICROCHECK_ARM_NAMES),
                "max_arm_wall": round(max(raw_arms[a]["observed_wall_sec"] for a in MICROCHECK_ARM_NAMES), 3),
            }
        ),
        flush=True,
    )
    return 0


def cmd_stage2_shard(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not (args.smoke or args.allow_non_cluster_smoke) and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(f"Stage-2 shards MUST run on node001-node006, got {node}")

    scenarios = build_microcheck_scenarios(smoke=args.smoke)
    start = int(args.start)
    end = len(scenarios) if int(args.end) < 0 else int(args.end)
    if not (0 <= start < end <= len(scenarios)):
        raise ValueError(f"Invalid stage2 range [{start}, {end}) for {len(scenarios)} scenarios")

    work_dir = Path(args.work_dir).resolve()
    raw_dir = work_dir / "stage2_raw"
    logs_dir = work_dir / "stage2_logs"
    shards_dir = work_dir / "shards"
    for d in (raw_dir, logs_dir, shards_dir):
        d.mkdir(parents=True, exist_ok=True)

    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE, end - start))
    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["NUMEXPR_NUM_THREADS"] = "1"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["PYTHONPATH"] = str(REPO_ROOT)

    t0 = time.monotonic()
    completed: List[int] = []
    failures: List[Dict[str, Any]] = []

    def _run_one(idx: int) -> Tuple[int, int, str]:
        out_file = raw_dir / f"scen_{idx:02d}.json"
        log_file = logs_dir / f"scen_{idx:02d}.log"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "stage2-single",
            "--run-id",
            str(args.run_id),
            "--work-dir",
            str(work_dir),
            "--source-ya-dir",
            str(args.source_ya_dir),
            "--geometry",
            str(args.geometry),
            "--scenario-index",
            str(idx),
            "--out-path",
            str(out_file),
        ]
        if args.smoke:
            cmd.append("--smoke")
        proc = subprocess.run(cmd, env=child_env, text=True, capture_output=True)
        log_file.write_text(
            f"CMD: {' '.join(cmd)}\nRC: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n",
            encoding="utf-8",
        )
        return idx, proc.returncode, (proc.stderr or proc.stdout)[-800:]

    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = {pool.submit(_run_one, idx): idx for idx in range(start, end)}
        for fut in as_completed(futs):
            idx, rc, tail = fut.result()
            if rc == 0:
                completed.append(idx)
            else:
                failures.append({"scenario_index": idx, "returncode": rc, "tail": tail})

    receipt = {
        "stage": "stage2_shard",
        "node": node,
        "start": start,
        "end": end,
        "workers": eff_workers,
        "completed": sorted(completed),
        "failures": failures,
        "shard_wall_sec": round(time.monotonic() - t0, 4),
    }
    write_json_atomic(shards_dir / f"stage2_{start:02d}_{end:02d}_{node}.json", receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# Stage 3: Aggregate Compact Summary JSON (Strict RFC-8259)
# ---------------------------------------------------------------------------


def cmd_aggregate(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir).resolve()
    s1_path = work_dir / "stage1_precheck.json"
    if not s1_path.exists():
        raise FileNotFoundError(f"Missing stage1_precheck.json at {s1_path}")
    s1 = json.loads(s1_path.read_text(encoding="utf-8"))

    scenarios = build_microcheck_scenarios(smoke=args.smoke)
    cfg = _protocol_config(smoke=args.smoke)
    wall_cap_check = float(cfg.total_horizon_sec) + 0.2
    learn_cap_check = float(cfg.learning_cap_sec) + 0.2

    scen_records: List[Dict[str, Any]] = []
    stage2_worker_wall_sum = 0.0
    max_observed_wall = 0.0
    max_learning_wall = 0.0
    all_b0_protected = True
    all_b0_seeds_identical = True
    all_scorers_immutable = True
    all_within_wall_cap = True
    all_within_learn_cap = True
    n_state_mutated = 0
    n_ep0_bit_identical = 0
    n_post_ep0_raw_diverged = 0
    n_post_ep0_y_diverged = 0
    live_expansion_scenarios: List[str] = []
    live_annealing_scenarios: List[str] = []
    all_live_invalidations_ok = True

    per_scenario_compact: List[Dict[str, Any]] = []
    for sc in scenarios:
        p = work_dir / "stage2_raw" / f"scen_{int(sc['scenario_index']):02d}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing stage2 scenario output: {p}")
        rec = json.loads(p.read_text(encoding="utf-8"))
        scen_records.append(rec)
        stage2_worker_wall_sum += parse_safe_float(rec["scenario_worker_wall_sec"])

        all_b0_seeds_identical = all_b0_seeds_identical and bool(rec["b0_seeds_identical_across_arms"])
        pc = rec["provenance_comparison"]
        if pc["epoch0_bit_identical_ok"]:
            n_ep0_bit_identical += 1
        if pc["post_epoch0_state_mutation_ok"]:
            n_state_mutated += 1
        if pc["post_epoch0_raw_divergence_ok"]:
            n_post_ep0_raw_diverged += 1
        if int(pc["post_epoch0_y_hash_diverged"]) > 0:
            n_post_ep0_y_diverged += 1

        dyn_arm = rec["arms"]["Dynamic-RQ"]
        if int(dyn_arm["monotone_expansion_count"]) > 0:
            live_expansion_scenarios.append(str(sc["scenario_id"]))
            for trig in dyn_arm.get("trigger_events", []):
                if trig.get("action") in ("anneal_full_domain", "infeasible_full_domain"):
                    live_annealing_scenarios.append(str(sc["scenario_id"]))
        for chk in rec.get("live_bound_invalidation_checks", []):
            if not (
                chk["old_restricted_bound_raised_value_error"]
                and chk["b0_global_bound_valid_after_expansion"]
            ):
                all_live_invalidations_ok = False

        arm_briefs: Dict[str, Any] = {}
        for aname in MICROCHECK_ARM_NAMES:
            ad = rec["arms"][aname]
            obs_w = parse_safe_float(ad["observed_wall_sec"])
            lrn_w = parse_safe_float(ad["learning_wall_sec"])
            max_observed_wall = max(max_observed_wall, obs_w)
            max_learning_wall = max(max_learning_wall, lrn_w)
            if obs_w > wall_cap_check:
                all_within_wall_cap = False
            if lrn_w > learn_cap_check:
                all_within_learn_cap = False
            if not bool(ad["b0_pathwise_protected"]):
                all_b0_protected = False
            if not bool(ad["scorer_immutable_ok"]):
                all_scorers_immutable = False
            arm_briefs[aname] = {
                "execution_position": ad["execution_position"],
                "observed_wall_sec": ad["observed_wall_sec"],
                "learning_wall_sec": ad["learning_wall_sec"],
                "b0_wall_sec": ad["b0_audit"].get("b0_observed_wall_sec"),
                "b0_status": ad["b0_audit"].get("b0_status"),
                "J_learn": ad["J_learn"],
                "J_b0_actual": ad["J_b0_actual"],
                "J_out": ad["J_out"],
                "output_source": ad["output_source"],
                "b0_pathwise_protected": ad["b0_pathwise_protected"],
                "T_stat_2pct": ad["T_stat_2pct"],
                "delivered_stat_2pct": ad["delivered_stat_2pct"],
                "stat_cert_epoch": ad["stat_cert_epoch"],
                "stat_cert_before_first_update": ad["stat_cert_before_first_update"],
                "T_global_2pct": ad["T_global_2pct"],
                "delivered_global_2pct": ad["delivered_global_2pct"],
                "ex_post_discovery": ad["ex_post_discovery"],
                "total_lp_completed": ad["total_lp_completed"],
                "total_unfiltered_probes_completed": ad["total_unfiltered_probes_completed"],
                "total_milp_nodes": ad["total_milp_nodes"],
                "initial_q_hat": ad["initial_q_hat"],
                "final_q_hat": ad["final_q_hat"],
                "monotone_expansion_count": ad["monotone_expansion_count"],
                "epoch_state_hashes": ad["epoch_state_hashes"],
                "generator_state_hash_mutated_after_ep0": ad["generator_state_hash_mutated_after_ep0"],
                "trigger_actions": [
                    {"epoch": t.get("epoch"), "action": t.get("action"), "reason": t.get("reason")}
                    for t in ad.get("trigger_events", [])
                ],
                "invalidated_restricted_epochs": ad["bound_ledger_audit"].get(
                    "invalidated_restricted_epochs", {}
                ),
            }

        per_scenario_compact.append(
            {
                "scenario_index": int(sc["scenario_index"]),
                "scenario_id": str(sc["scenario_id"]),
                "family_id": str(sc["family_id"]),
                "condition": str(sc["condition"]),
                "base_target_id": str(sc["base_target_id"]),
                "seed": int(sc["seed"]),
                "ood_region_g": rec["ood_region_g"],
                "geometry_tag": rec["geometry_tag"],
                "q_0": rec["q_0"],
                "node": rec["node"],
                "arm_execution_order": rec["arm_execution_order"],
                "ex_post_L_ref": rec["ex_post_L_ref"],
                "provenance_comparison": pc,
                "sample_matched_provenance": rec["sample_matched_provenance"],
                "live_bound_invalidation_checks": rec["live_bound_invalidation_checks"],
                "arms": arm_briefs,
                "scenario_worker_wall_sec": rec["scenario_worker_wall_sec"],
            }
        )

    stage1_wall = parse_safe_float(s1["wall_sec"])
    total_worker_wall = stage1_wall + stage2_worker_wall_sum
    total_core_hours = total_worker_wall / 3600.0
    n_sc = len(scenarios)

    summary = {
        "governance_audit": {
            "run_id": str(args.run_id),
            "suite": "round5_dynamic_and_ood_microcheck_smoke" if args.smoke else "round5_dynamic_and_ood_microcheck",
            "smoke": bool(args.smoke),
            "geometry_tag": str(args.geometry).upper(),
            "source_commit": resolve_source_commit(args.source_commit),
            "code_hashes": _code_hashes(),
            "zero_confirmation_targets_touched": True,
            "n_ood_precheck_dev_targets": (
                int(s1["ood_public_structure_precheck_r1pct"]["F_primary"]["n_dev_targets"])
                + int(s1["ood_public_structure_precheck_r1pct"]["F_mixed"]["n_dev_targets"])
            ),
            "n_microcheck_scenarios": n_sc,
            "n_microcheck_arm_runs": n_sc * len(MICROCHECK_ARM_NAMES),
            "aggregated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "compute_ledger": {
            "hard_core_hour_cap": HARD_CORE_HOUR_CAP,
            "stage1_precheck_wall_sec": json_safe_float(stage1_wall),
            "stage1_core_hours": json_safe_float(stage1_wall / 3600.0),
            "stage2_microcheck_worker_wall_sec": json_safe_float(stage2_worker_wall_sum),
            "stage2_core_hours": json_safe_float(stage2_worker_wall_sum / 3600.0),
            "total_actual_worker_wall_sec": json_safe_float(total_worker_wall),
            "total_core_hours": json_safe_float(total_core_hours),
            "within_0p25_core_hour_cap": bool(total_core_hours <= HARD_CORE_HOUR_CAP),
        },
        "calibration_common_pool": s1["calibration"],
        "ood_public_structure_precheck_r1pct": s1["ood_public_structure_precheck_r1pct"],
        "ood_public_structure_precheck_r2pct": s1["ood_public_structure_precheck_r2pct"],
        "dynamic_microcheck_contracts": {
            "n_scenarios": n_sc,
            "n_arm_runs": n_sc * len(MICROCHECK_ARM_NAMES),
            "epoch0_bit_identical_scenarios": f"{n_ep0_bit_identical}/{n_sc}",
            "all_epoch0_bit_identical": bool(n_ep0_bit_identical == n_sc),
            "post_epoch0_state_hash_mutated_scenarios": f"{n_state_mutated}/{n_sc}",
            "all_post_epoch0_state_hash_mutated": bool(n_state_mutated == n_sc),
            "post_epoch0_raw_hash_diverged_scenarios": f"{n_post_ep0_raw_diverged}/{n_sc}",
            "all_post_epoch0_raw_hash_diverged": bool(n_post_ep0_raw_diverged == n_sc),
            "post_epoch0_y_hash_diverged_scenarios": f"{n_post_ep0_y_diverged}/{n_sc}",
            "live_expansion_count": len(live_expansion_scenarios),
            "live_expansion_scenarios": live_expansion_scenarios,
            "live_annealing_scenarios": sorted(set(live_annealing_scenarios)),
            "all_live_expansions_invalidated_prior_bounds_ok": bool(all_live_invalidations_ok),
            "all_runs_b0_pathwise_protected": bool(all_b0_protected),
            "all_scenarios_b0_seeds_identical": bool(all_b0_seeds_identical),
            "all_runs_scorer_immutable": bool(all_scorers_immutable),
            "max_observed_wall_sec": json_safe_float(max_observed_wall),
            "max_learning_wall_sec": json_safe_float(max_learning_wall),
            "wall_cap_check_sec": json_safe_float(wall_cap_check),
            "all_runs_within_wall_cap": bool(all_within_wall_cap),
            "all_runs_within_learning_cap": bool(all_within_learn_cap),
        },
        "per_scenario_table": per_scenario_compact,
    }

    out_path = Path(args.summary_out).resolve()
    write_json_atomic(out_path, summary)
    # Strict RFC-8259 check rejecting NaN/Infinity
    def _reject_const(c: str) -> Any:
        raise ValueError(f"Non-RFC8259 constant: {c}")

    json.loads(out_path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "stage": "aggregate",
                "summary_out": str(out_path),
                "bytes": int(out_path.stat().st_size),
                "sha256": sha,
                "total_core_hours": summary["compute_ledger"]["total_core_hours"],
                "within_cap": summary["compute_ledger"]["within_0p25_core_hour_cap"],
                "contracts": summary["dynamic_microcheck_contracts"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--run-id", default="round5_dynamic_microcheck_v1")
        p.add_argument("--source-commit", default=None)
        p.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
        p.add_argument("--source-ya-dir", default=DEFAULT_SOURCE_YA_DIR)
        p.add_argument("--geometry", default="YA", choices=("Y", "YP", "YA"))
        p.add_argument("--smoke", action="store_true")
        p.add_argument("--allow-non-cluster-smoke", action="store_true")

    p1 = sub.add_parser("stage1-precheck")
    _add_common(p1)
    p1.add_argument("--delta-cut", type=float, default=0.05)
    p1.add_argument("--beta-cal", type=float, default=0.05)

    p2s = sub.add_parser("stage2-single")
    _add_common(p2s)
    p2s.add_argument("--scenario-index", type=int, required=True)
    p2s.add_argument("--out-path", required=True)

    p2 = sub.add_parser("stage2-shard")
    _add_common(p2)
    p2.add_argument("--start", type=int, default=0)
    p2.add_argument("--end", type=int, default=-1)
    p2.add_argument("--workers", type=int, default=4)

    pa = sub.add_parser("aggregate")
    _add_common(pa)
    pa.add_argument(
        "--summary-out",
        default=str(REPO_ROOT / "experiments" / "round5_dynamic_and_ood_microcheck_summary.json"),
    )

    args = parser.parse_args()
    if args.cmd == "stage1-precheck":
        return cmd_stage1_precheck(args)
    if args.cmd == "stage2-single":
        return cmd_stage2_single(args)
    if args.cmd == "stage2-shard":
        return cmd_stage2_shard(args)
    if args.cmd == "aggregate":
        return cmd_aggregate(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
