"""Frozen Phase 1B Track A Confirmation Manifest Specification & Generator (GPT-6 Pro §§6–7).

Generates `experiments/phase1b_tracka_frozen_manifest.json` (< 250 KB, strict RFC-8259 zero NaNs,
SHA-256 hashed) with:
- 2 economic regimes of the same 2-stage stochastic CFLP generator (`F_primary`, `F_mixed`,
  I=24, J=48, S=32, n_regions=6, gamma=1.35, lambda_F=2.5, xi=0.03).
- 4 independent fresh outer archives per regime (`M_src = 120 = 60 train + 60 cal` each ->
  `960` fresh archive seeds; zero bootstrap reuse!).
- 72 fresh ID targets per regime (`144` ID + `144` paired spatial-redistribution OOD targets,
  ZERO target filtering or cherry-picking!).
- Programmatic 100% seed disjointness verification against Pilot-48, Sweep-18, Phase 1A v1,
  Round 4 YA trial, and local smoke seeds (`1,104` pairwise-distinct fresh confirmation seeds).
- Exact 10-arm specification, frozen L1/L2N/calibration/dynamic protocol specs, fixed 3-hypothesis
  Holm family (`H1, H2, H3` on `Y = min(T_{stat,2%}, 30)`), separate OOD non-inferiority audit,
  and hard `130.0 core-hours` cap.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_phase1a_tracka_cluster import (
    _file_sha256,
    resolve_source_commit,
    sanitize_json,
    write_json_atomic,
)
from src.benchmarks.track_a_phase1a_adapter import (
    build_phase1a_tracka_manifest,
    build_ya_trial_manifest,
)
from src.benchmarks.track_a_pilot_generator import (
    build_exp_sweep_18_manifest,
    build_pilot_48_manifest,
    compute_manifest_hash,
)
from src.rendezvous.tracka_dynamic_protocol import (
    ANNEAL_REJECTION_THRESHOLD,
    FROZEN_EPOCH_LP_QUOTAS,
    FROZEN_EPOCH_UNFILTERED_PROBES,
    FROZEN_EPOCH_WINDOWS,
    FROZEN_MIP_REL_GAP,
    FROZEN_R_CUT,
    FROZEN_R_TARGET,
    IMPROVEMENT_REL_MARGIN,
    LEARNING_CAP_SEC,
    PROTECTED_B0_SEC,
    SPATIAL_OOD_IN_REGION_WEIGHT,
    SPATIAL_OOD_N_REGIONS,
    SPATIAL_OOD_OUT_REGION_WEIGHT,
    TOTAL_HORIZON_SEC,
    select_spatial_ood_region,
)

# ---------------------------------------------------------------------------
# Frozen Phase 1B Seed Namespace (100% disjoint from all 2026xxxx..2029xxxx cohorts!)
# ---------------------------------------------------------------------------

PHASE1B_N_ARCHIVES_PER_REGIME: int = 4
PHASE1B_N_TRAIN_PER_ARCHIVE: int = 60
PHASE1B_N_CAL_PER_ARCHIVE: int = 60
PHASE1B_M_SRC_PER_ARCHIVE: int = PHASE1B_N_TRAIN_PER_ARCHIVE + PHASE1B_N_CAL_PER_ARCHIVE
PHASE1B_N_ID_TARGETS_PER_REGIME: int = 72
PHASE1B_HARD_CORE_HOUR_CAP: float = 130.0
PHASE1B_REF_TIME_LIMIT_SEC: float = 60.0
PHASE1B_MAX_MANIFEST_BYTES: int = 250_000

PHASE1B_REGIME_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "regime_id": "F_primary",
        "prefix": "p1b_prim",
        "description": "Primary economic regime of 2-stage stochastic CFLP (e_bar=0.20*K, lambda_E=1.0)",
        "n_fac": 24,
        "n_cust": 48,
        "n_scen": 32,
        "n_regions": 6,
        "gamma": 1.35,
        "lambda_F": 2.5,
        "xi": 0.03,
        "expansion_cap_ratio": 0.20,
        "lambda_E": 1.0,
        "archive_seed_base": 20300000,  # arch a: train=base+1000*a+[0..59], cal=base+1000*a+[500..559]
        "id_target_seed_base": 20308000,  # 72 fresh targets: 20308000..20308071
    },
    {
        "regime_id": "F_mixed",
        "prefix": "p1b_mix",
        "description": "Mixed-expansion economic regime of the SAME 2-stage stochastic CFLP generator (e_bar=0.40*K, lambda_E=2.5)",
        "n_fac": 24,
        "n_cust": 48,
        "n_scen": 32,
        "n_regions": 6,
        "gamma": 1.35,
        "lambda_F": 2.5,
        "xi": 0.03,
        "expansion_cap_ratio": 0.40,
        "lambda_E": 2.5,
        "archive_seed_base": 20310000,  # arch a: train=base+1000*a+[0..59], cal=base+1000*a+[500..559]
        "id_target_seed_base": 20318000,  # 72 fresh targets: 20318000..20318071
    },
)

KNOWN_SMOKE_SEEDS: Tuple[int, ...] = (
    20289000,
    20289001,
    20289002,
    20289003,
    20299000,
    20299001,
    20299002,
    20299003,
)


def collect_prior_cohort_seeds() -> Dict[str, Any]:
    """Collect exact seed sets & manifest hashes for ALL prior Track A cohorts."""
    pilot48 = build_pilot_48_manifest()
    sweep18 = build_exp_sweep_18_manifest()
    phase1a = build_phase1a_tracka_manifest()
    ya_trial = build_ya_trial_manifest()

    cohorts = {
        "pilot_48": {
            "n_manifest_rows": len(pilot48),
            "seeds": sorted({int(r["seed"]) for r in pilot48}),
            "manifest_hash": compute_manifest_hash(pilot48),
        },
        "sweep_18": {
            "n_manifest_rows": len(sweep18),
            "seeds": sorted({int(r["seed"]) for r in sweep18}),
            "manifest_hash": compute_manifest_hash(sweep18),
        },
        "phase1a_tracka_v1": {
            "n_manifest_rows": len(phase1a),
            "seeds": sorted({int(r["seed"]) for r in phase1a}),
            "manifest_hash": compute_manifest_hash(phase1a),
        },
        "round4_tracka_ya": {
            "n_manifest_rows": len(ya_trial),
            "seeds": sorted({int(r["seed"]) for r in ya_trial}),
            "manifest_hash": compute_manifest_hash(ya_trial),
        },
        "local_smoke_reserved": {
            "n_manifest_rows": len(KNOWN_SMOKE_SEEDS),
            "seeds": list(KNOWN_SMOKE_SEEDS),
            "manifest_hash": hashlib.sha256(
                json.dumps(list(KNOWN_SMOKE_SEEDS)).encode("utf-8")
            ).hexdigest(),
        },
    }
    return cohorts


def _detect_wave2a_r_star(explicit_r_star: Optional[str] = None) -> Dict[str, Any]:
    """Optionally read frozen R_star if Wave 2A screening summary already exists locally."""
    if explicit_r_star is not None:
        val = str(explicit_r_star).upper()
        if val not in ("Y", "YP", "YA", "PENDING_WAVE2A_SCREEN_LOCK"):
            raise ValueError(f"Invalid r_star={explicit_r_star!r}")
        return {
            "r_star_geometry": val,
            "lock_status": "locked_explicit_arg" if val in ("Y", "YP", "YA") else "pending_wave2a_screen_lock",
            "wave2a_screen_summary_sha256": None,
        }

    screen_path = REPO_ROOT / "experiments" / "round5_tracka_y_yp_ya_screen_summary.json"
    if screen_path.exists():
        try:
            data = json.loads(screen_path.read_text(encoding="utf-8"))
            for key in ("selected_R_star", "R_star", "frozen_R_star", "winner"):
                cand = data.get(key)
                if isinstance(cand, str) and cand.upper() in ("Y", "YP", "YA"):
                    return {
                        "r_star_geometry": cand.upper(),
                        "lock_status": "locked_from_wave2a_screen",
                        "wave2a_screen_summary_sha256": _file_sha256(screen_path),
                    }
            sel_block = data.get("selection") or data.get("r_star_selection") or {}
            if isinstance(sel_block, dict):
                for key in ("selected_R_star", "R_star", "winner", "geometry"):
                    cand = sel_block.get(key)
                    if isinstance(cand, str) and cand.upper() in ("Y", "YP", "YA"):
                        return {
                            "r_star_geometry": cand.upper(),
                            "lock_status": "locked_from_wave2a_screen",
                            "wave2a_screen_summary_sha256": _file_sha256(screen_path),
                        }
        except Exception:
            pass

    return {
        "r_star_geometry": "PENDING_WAVE2A_SCREEN_LOCK",
        "lock_status": "pending_wave2a_screen_lock",
        "wave2a_screen_summary_sha256": None,
    }


def build_phase1b_arms_spec(r_star_geometry: str) -> List[Dict[str, Any]]:
    """Build exact 10-arm specification per GPT-6 Pro §6.2."""
    r_label = r_star_geometry if r_star_geometry in ("Y", "YP", "YA") else "Rstar"
    dedup_y = bool(r_star_geometry == "Y")
    return [
        {
            "arm_index": 1,
            "arm_id": "Online-Cold",
            "category": "cold_baseline",
            "uses_archive": False,
            "archive_subset": "none",
            "uses_cut_region": False,
            "uses_generator": False,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "validity_kind": "deterministic",
            "description": "Full-domain single-threaded HiGHS cold start (30s horizon).",
        },
        {
            "arm_index": 2,
            "arm_id": "FullDom-Q60-LPComp",
            "category": "generative_single_leg_matched_train",
            "uses_archive": True,
            "archive_subset": "train_60_only",
            "uses_cut_region": False,
            "uses_generator": True,
            "generator_id": "L2N_Q60_y_marginal_LPComp",
            "lp_quota": 16,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "validity_kind": "deterministic",
            "description": "Full-domain + L2N trained on 60 train tasks + 16 LP completions + full-domain MILP (isolates region effect).",
        },
        {
            "arm_index": 3,
            "arm_id": "FullDom-Q120-LPComp",
            "category": "generative_single_leg_equal_archive",
            "uses_archive": True,
            "archive_subset": "all_120_source_isolated",
            "strictly_isolated_from_cal_and_q60": True,
            "uses_cut_region": False,
            "uses_generator": True,
            "generator_id": "L2N_Q120_y_marginal_LPComp",
            "lp_quota": 16,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "validity_kind": "deterministic",
            "description": "Full-domain + L2N trained on all 120 source tasks (equal acquisition budget; zero leakage into L1 or Q60) + 16 LP completions + full-domain MILP.",
        },
        {
            "arm_index": 4,
            "arm_id": "NearestContext-LPComp",
            "category": "nonparametric_retrieval_baseline",
            "uses_archive": True,
            "archive_subset": "all_120_source_isolated",
            "uses_cut_region": False,
            "uses_generator": False,
            "lp_quota": 16,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "validity_kind": "deterministic",
            "description": "Nearest-context archive retrieval (equivariant canonical facility mapping) + 16 LP completions + full-domain MILP.",
        },
        {
            "arm_index": 5,
            "arm_id": "Rstar-Cut-Only",
            "category": "region_single_leg",
            "uses_archive": True,
            "archive_subset": "train_60_plus_cal_60",
            "uses_cut_region": True,
            "cut_geometry": r_label,
            "uses_generator": False,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "validity_kind": "finite_sample",
            "description": "Frozen single-winner R* Cut-Only restricted MILP (30s horizon, split-conformal n=60, k=58, r_cut=0.01).",
        },
        {
            "arm_index": 6,
            "arm_id": "Monolithic-Static-RstarQ",
            "category": "static_control_monolithic",
            "uses_archive": True,
            "archive_subset": "train_60_plus_cal_60",
            "uses_cut_region": True,
            "cut_geometry": r_label,
            "uses_generator": True,
            "generator_id": "L2N_Q60_y_marginal_LPComp",
            "lp_quota": 16,
            "unfiltered_probe_quota": 6,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": LEARNING_CAP_SEC,
            "b0_protected_sec": PROTECTED_B0_SEC,
            "validity_kind": "finite_sample",
            "description": "Fixed R_0=R*, Q_0=Q60 continuous 24s learning run (16 LP completions incl. 6 unfiltered probes) + protected 6s B_0.",
        },
        {
            "arm_index": 7,
            "arm_id": "EpochMatched-Static-RstarQ",
            "category": "static_control_epoch_matched",
            "uses_archive": True,
            "archive_subset": "train_60_plus_cal_60",
            "uses_cut_region": True,
            "cut_geometry": r_label,
            "uses_generator": True,
            "generator_id": "L2N_Q60_y_marginal_LPComp",
            "epoch_windows_sec": [list(w) for w in FROZEN_EPOCH_WINDOWS],
            "epoch_lp_quotas": list(FROZEN_EPOCH_LP_QUOTAS),
            "epoch_unfiltered_probes": list(FROZEN_EPOCH_UNFILTERED_PROBES),
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": LEARNING_CAP_SEC,
            "b0_protected_sec": PROTECTED_B0_SEC,
            "validity_kind": "finite_sample",
            "description": "Exact 0-4s / 4-12s / 12-24s windows, restarts, 4+6+6 LP quota (2 unfiltered probes/epoch) + protected 6s B_0 WITHOUT updating R or Q.",
        },
        {
            "arm_index": 8,
            "arm_id": "Dynamic-RstarQ",
            "category": "dynamic_bidirectional_primary",
            "uses_archive": True,
            "archive_subset": "train_60_plus_cal_60",
            "uses_cut_region": True,
            "cut_geometry": r_label,
            "uses_generator": True,
            "generator_id": "L2N_Q60_y_marginal_LPComp_online",
            "epoch_windows_sec": [list(w) for w in FROZEN_EPOCH_WINDOWS],
            "epoch_lp_quotas": list(FROZEN_EPOCH_LP_QUOTAS),
            "epoch_unfiltered_probes": list(FROZEN_EPOCH_UNFILTERED_PROBES),
            "online_feedback_active": True,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": LEARNING_CAP_SEC,
            "b0_protected_sec": PROTECTED_B0_SEC,
            "validity_kind": "finite_sample",
            "description": "Frozen Dynamic-R*Q: frozen scorer, online L2N.update_online, cross-boundary probe expansion, 75%-rejection annealing, RegionBoundLedger invalidation, protected 6s B_0.",
        },
        {
            "arm_index": 9,
            "arm_id": "CutGen-Portfolio",
            "category": "static_portfolio_control",
            "uses_archive": True,
            "archive_subset": "train_60_plus_cal_60",
            "uses_cut_region": True,
            "cut_geometry": r_label,
            "uses_generator": True,
            "generator_id": "L2N_Q60_y_marginal_LPComp",
            "cut_half_sec": 12.0,
            "gen_half_sec": 12.0,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": LEARNING_CAP_SEC,
            "b0_protected_sec": PROTECTED_B0_SEC,
            "validity_kind": "finite_sample",
            "description": "Fixed half-half learning budget: 12s R* Cut-Only + 12s Full-Domain Q60+LPComp + protected 6s B_0.",
        },
        {
            "arm_index": 10,
            "arm_id": "Y-Cut-Only-Baseline",
            "category": "structural_geometry_anchor",
            "uses_archive": True,
            "archive_subset": "train_60_plus_cal_60",
            "uses_cut_region": True,
            "cut_geometry": "Y",
            "uses_generator": False,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "validity_kind": "finite_sample",
            "deduplicate_if_r_star_is_Y": True,
            "active_in_schedule": not dedup_y,
            "description": "Retained if R* != Y as structural binary-only anchor; merged/deduplicated with Arm 5 if R* == Y.",
        },
    ]


def build_phase1b_tracka_manifest(
    *,
    r_star_geometry: Optional[str] = None,
    source_commit: Optional[str] = None,
) -> Dict[str, Any]:
    """Build complete frozen Phase 1B Track A manifest with programmatic seed disjointness check."""
    prior_cohorts = collect_prior_cohort_seeds()
    r_star_info = _detect_wave2a_r_star(explicit_r_star=r_star_geometry)
    src_commit = resolve_source_commit(source_commit)

    regimes_out: Dict[str, Any] = {}
    all_archive_seeds: List[int] = []
    all_id_target_seeds: List[int] = []

    for rspec in PHASE1B_REGIME_SPECS:
        rid = str(rspec["regime_id"])
        prefix = str(rspec["prefix"])
        arch_base = int(rspec["archive_seed_base"])
        id_base = int(rspec["id_target_seed_base"])

        archives: List[Dict[str, Any]] = []
        for a_idx in range(PHASE1B_N_ARCHIVES_PER_REGIME):
            trn_start = arch_base + 1000 * a_idx
            cal_start = trn_start + 500
            train_items = [
                [f"{prefix}_a{a_idx}_trn_{k:02d}", int(trn_start + k)]
                for k in range(PHASE1B_N_TRAIN_PER_ARCHIVE)
            ]
            cal_items = [
                [f"{prefix}_a{a_idx}_cal_{k:02d}", int(cal_start + k)]
                for k in range(PHASE1B_N_CAL_PER_ARCHIVE)
            ]
            all_archive_seeds.extend(s for _, s in train_items)
            all_archive_seeds.extend(s for _, s in cal_items)
            archives.append(
                {
                    "archive_index": int(a_idx),
                    "archive_id": f"{rid}_arch_{a_idx}",
                    "m_src": PHASE1B_M_SRC_PER_ARCHIVE,
                    "n_train": PHASE1B_N_TRAIN_PER_ARCHIVE,
                    "n_cal": PHASE1B_N_CAL_PER_ARCHIVE,
                    "train_seed_range": [int(trn_start), int(trn_start + PHASE1B_N_TRAIN_PER_ARCHIVE - 1)],
                    "cal_seed_range": [int(cal_start), int(cal_start + PHASE1B_N_CAL_PER_ARCHIVE - 1)],
                    # Compact [instance_id, seed] pairs keep manifest < 250 KB while enumerating every seed!
                    "train_items": train_items,
                    "cal_items": cal_items,
                }
            )

        id_targets: List[List[Any]] = []
        ood_targets: List[List[Any]] = []
        ood_region_hist = {str(g): 0 for g in range(SPATIAL_OOD_N_REGIONS)}
        for t_idx in range(PHASE1B_N_ID_TARGETS_PER_REGIME):
            t_seed = int(id_base + t_idx)
            id_tid = f"{prefix}_id_{t_idx:03d}"
            g = select_spatial_ood_region(id_tid, n_regions=SPATIAL_OOD_N_REGIONS)
            ood_tid = f"{prefix}_ood_{t_idx:03d}"
            ood_region_hist[str(g)] += 1
            all_id_target_seeds.append(t_seed)
            id_targets.append([id_tid, t_seed])
            # [ood_target_id, paired_id_target_id, base_seed, ood_region_g]
            ood_targets.append([ood_tid, id_tid, t_seed, int(g)])

        regimes_out[rid] = {
            "regime_id": rid,
            "description": rspec["description"],
            "instance_params": {
                "n_fac": int(rspec["n_fac"]),
                "n_cust": int(rspec["n_cust"]),
                "n_scen": int(rspec["n_scen"]),
                "n_regions": int(rspec["n_regions"]),
                "gamma": float(rspec["gamma"]),
                "lambda_F": float(rspec["lambda_F"]),
                "xi": float(rspec["xi"]),
                "expansion_cap_ratio": float(rspec["expansion_cap_ratio"]),
                "lambda_E": float(rspec["lambda_E"]),
            },
            "n_outer_archives": PHASE1B_N_ARCHIVES_PER_REGIME,
            "m_src_per_archive": PHASE1B_M_SRC_PER_ARCHIVE,
            "n_id_targets": PHASE1B_N_ID_TARGETS_PER_REGIME,
            "n_ood_targets": PHASE1B_N_ID_TARGETS_PER_REGIME,
            "ood_region_histogram": ood_region_hist,
            "archives": archives,
            "id_target_schema": ["instance_id", "seed"],
            "id_targets": id_targets,
            "ood_target_schema": ["ood_instance_id", "paired_id_instance_id", "base_seed", "ood_region_g"],
            "ood_targets": ood_targets,
        }

    # --- Programmatic 100% Seed Disjointness & Internal Uniqueness Audit ---
    all_fresh_seeds = all_archive_seeds + all_id_target_seeds
    if len(all_archive_seeds) != 960:
        raise AssertionError(f"Expected 960 archive seeds, got {len(all_archive_seeds)}")
    if len(all_id_target_seeds) != 144:
        raise AssertionError(f"Expected 144 ID target seeds, got {len(all_id_target_seeds)}")
    if len(set(all_fresh_seeds)) != len(all_fresh_seeds):
        raise AssertionError("Internal duplicate seed detected across Phase 1B archives/targets!")

    fresh_set: Set[int] = set(all_fresh_seeds)
    disjointness_audit: Dict[str, Any] = {
        "n_phase1b_archive_seeds": len(all_archive_seeds),
        "n_phase1b_id_target_seeds": len(all_id_target_seeds),
        "n_phase1b_unique_fresh_seeds": len(fresh_set),
        "n_phase1b_paired_ood_targets": 144,
        "internal_pairwise_distinct_ok": True,
        "prior_cohorts": {},
        "all_disjoint_ok": True,
    }
    for cname, cinfo in prior_cohorts.items():
        cset = set(cinfo["seeds"])
        overlap = sorted(fresh_set.intersection(cset))
        if overlap:
            raise AssertionError(
                f"Phase 1B seed overlap with {cname}: {len(overlap)} seeds (e.g. {overlap[:5]})"
            )
        disjointness_audit["prior_cohorts"][cname] = {
            "n_unique_seeds": len(cset),
            "manifest_hash": cinfo["manifest_hash"],
            "overlap_count": 0,
            "disjoint_ok": True,
        }

    arms_spec = build_phase1b_arms_spec(r_star_info["r_star_geometry"])
    active_arms = [a for a in arms_spec if a.get("active_in_schedule", True)]
    worst_case_online_core_hours = (
        PHASE1B_N_ID_TARGETS_PER_REGIME
        * len(PHASE1B_REGIME_SPECS)
        * 2  # ID + paired OOD
        * PHASE1B_N_ARCHIVES_PER_REGIME
        * len(arms_spec)
        * TOTAL_HORIZON_SEC
        / 3600.0
    )

    manifest_body: Dict[str, Any] = {
        "manifest_version": "phase1b_tracka_frozen_v1",
        "protocol_authority": "GPT-6 Pro Round-4 Review §§4, 6.1-6.4, 7 (2026-11-29)",
        "problem_identity": {
            "benchmark": "Track A Two-Stage Stochastic CFLP (I=24, J=48, S=32)",
            "regime_scope_honesty": (
                "F_primary and F_mixed are two economic regimes of the SAME 2-stage stochastic "
                "CFLP generator (differing only in expansion_cap_ratio and lambda_E), NOT two "
                "unrelated OR problem classes."
            ),
            "n_regimes": len(PHASE1B_REGIME_SPECS),
            "n_outer_archives_per_regime": PHASE1B_N_ARCHIVES_PER_REGIME,
            "m_src_per_archive": PHASE1B_M_SRC_PER_ARCHIVE,
            "n_train_per_archive": PHASE1B_N_TRAIN_PER_ARCHIVE,
            "n_cal_per_archive": PHASE1B_N_CAL_PER_ARCHIVE,
            "n_fresh_archive_seeds_total": 960,
            "n_fresh_id_targets_per_regime": PHASE1B_N_ID_TARGETS_PER_REGIME,
            "n_fresh_id_targets_total": 144,
            "n_paired_spatial_ood_targets_total": 144,
            "outer_archives_independent_not_bootstrap": True,
            "cross_design": "All 72 targets per regime are evaluated against all 4 independent outer archives.",
        },
        "r_star_lock": {
            **r_star_info,
            "selection_rule": (
                "Selected once on existing 16 dev targets (Round 5 Wave 2A <=1 core-hour screen) by "
                "equal-weighted pooled 30s capped mean T_{stat,2%} across F_primary and F_mixed; "
                "if relative improvement over a simpler geometry is < 5%, pick simpler in order Y -> YP -> YA. "
                "NEVER switch winner on Phase 1B confirmation targets."
            ),
        },
        "models_and_calibration": {
            "primary_scorer": {
                "model": "L1ParametricLaw",
                "max_rank": 8,
                "ridge_alpha": 1.0,
                "min_std": 0.03,
                "oof_scale_tail_quantile": 0.90,
                "oof_scale_floors": {"s_ind": 0.15, "s_pair": 0.15, "s_total": 0.50},
                "frozen_before_online_search": True,
                "online_refit_forbidden": True,
            },
            "primary_generator": {
                "model": "L2NeuralCFM (y-marginal + metered fixed-y LP completion)",
                "space_mode": "latent_r",
                "latent_r": 6,
                "hidden_dim": 64,
                "n_epochs": 120,
                "ode_solver": "heun",
                "ode_steps": 16,
                "online_update_method": "L2NeuralCFM.update_online (lightweight flow center/scale adapter on verified feasible candidates)",
            },
            "calibration": {
                "delta_cut": 0.05,
                "primary_method": "split_conformal",
                "n_cal": PHASE1B_N_CAL_PER_ARCHIVE,
                "split_conformal_order_statistic_k": 58,
                "pac_diagnostic_method": "pac_binomial",
                "pac_beta_cal": 0.05,
                "pac_order_statistic_k": 60,
                "empty_binary_fallback": "monotone_nearest_union",
                "r_cut": FROZEN_R_CUT,
                "r_target": FROZEN_R_TARGET,
                "stat_gap_threshold": round(1.0 - (1.0 + FROZEN_R_CUT) / (1.0 + FROZEN_R_TARGET), 11),
                "stat_ratio_U_over_L": round((1.0 + FROZEN_R_TARGET) / (1.0 + FROZEN_R_CUT), 11),
                "never_drop_unknown_inf_tasks": True,
            },
        },
        "dynamic_protocol": {
            "total_horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": LEARNING_CAP_SEC,
            "protected_b0_sec": PROTECTED_B0_SEC,
            "learning_cannot_borrow_b0": True,
            "epoch_windows_sec": [list(w) for w in FROZEN_EPOCH_WINDOWS],
            "epoch_lp_quotas": list(FROZEN_EPOCH_LP_QUOTAS),
            "epoch_unfiltered_probes": list(FROZEN_EPOCH_UNFILTERED_PROBES),
            "improvement_rel_margin": IMPROVEMENT_REL_MARGIN,
            "anneal_rejection_rate_threshold": ANNEAL_REJECTION_THRESHOLD,
            "bound_invalidation_enforced_by": "RegionBoundLedger(region_epoch, bound_scope)",
            "exogenous_innovation_key": "(target_id, archive_id, epoch, proposal_idx)",
            "b0_protection_claim": "J_out <= J_{B_0, actual} (NOT dominance over 30s Online-Cold)",
            "no_L_ref_or_truth_access_online": True,
            "no_cached_pre_update_proposals": True,
            "mip_rel_gap": FROZEN_MIP_REL_GAP,
            "reference_solve_time_limit_sec": PHASE1B_REF_TIME_LIMIT_SEC,
        },
        "active_ood_protocol": {
            "transform_name": "spatial_redistribution_v1",
            "n_regions": SPATIAL_OOD_N_REGIONS,
            "region_selection_formula": "g = int(hashlib.sha256(id_target_id.encode('utf-8')).hexdigest(), 16) % 6",
            "in_region_weight": SPATIAL_OOD_IN_REGION_WEIGHT,
            "out_region_weight": SPATIAL_OOD_OUT_REGION_WEIGHT,
            "renormalization_formula": "d'_sj = d_sj * w_j * (sum_k d_sk) / (sum_k d_sk * w_k)",
            "exact_per_scenario_total_demand_conserved": True,
            "confirmation_target_filtering_forbidden": True,
            "id_stat_certificate_applicable_on_ood": False,
            "ood_reporting": "Report all 144 OOD targets in full plus descriptive active-binding stratification.",
        },
        "arms_spec": arms_spec,
        "n_arms_max": len(arms_spec),
        "n_arms_active": len(active_arms),
        "statistical_inference_plan": {
            "independent_unit": "72 fresh base ID targets per regime (4 outer archives averaged per target; NOT 288 independent units)",
            "primary_endpoint": "Y = min(T_{stat,2%}, 30.0) on ID targets (undelivered censored at 30.0s, delivery rate reported separately)",
            "target_level_paired_contrast": "D_{f,i}^{(j)} = (1/4) sum_{a=1}^4 [min(T_{b_j,fia}, 30) - min(T_{D,fia}, 30)]",
            "pooled_estimand": "Delta_j = 0.5 * (mean(D_{Primary}^{(j)}) + mean(D_{Mixed}^{(j)}))",
            "inference_method": "Paired studentized test / stratified target-level bootstrap keeping 4-archive paired vector intact; per-regime & per-archive stability reported separately.",
            "holm_family": {
                "fwer_alpha": 0.05,
                "adjustment": "Holm step-down across (p_1, p_2, p_3)",
                "practical_value_threshold_rel_improvement": 0.10,
                "hypotheses": [
                    {
                        "id": "H1",
                        "question": "Does Dynamic-R*Q outperform strong generative single-leg baselines?",
                        "dynamic_arm": "Dynamic-RstarQ",
                        "comparator_arms": ["FullDom-Q120-LPComp", "NearestContext-LPComp"],
                        "combination_rule": "intersection_union: p_1 = max(p_{1,Q120}, p_{1,NN})",
                    },
                    {
                        "id": "H2",
                        "question": "Does Dynamic-R*Q outperform the frozen region single-leg baseline?",
                        "dynamic_arm": "Dynamic-RstarQ",
                        "comparator_arms": ["Rstar-Cut-Only"],
                        "combination_rule": "single: p_2",
                    },
                    {
                        "id": "H3",
                        "question": "Does dynamic feedback outperform static structured controls and fixed half-half portfolio?",
                        "dynamic_arm": "Dynamic-RstarQ",
                        "comparator_arms": [
                            "Monolithic-Static-RstarQ",
                            "EpochMatched-Static-RstarQ",
                            "CutGen-Portfolio",
                        ],
                        "combination_rule": "intersection_union: p_3 = max(p_{3,mono}, p_{3,matched}, p_{3,portfolio})",
                    },
                ],
            },
            "secondary_endpoints": [
                "T_K_2pct (ex-post discovery audit)",
                "T_global_2pct",
                "mip_node_count",
                "binary_combinatorial_pruned_fraction",
                "pac_k60_diagnostic",
                "early_stop_stat_wall_sec vs observed_wall_sec",
            ],
            "ood_secondary_non_inferiority_audit": {
                "separate_from_holm3": True,
                "T_stat_2pct_marked_NA_on_OOD": True,
                "max_capped_TK_overhead_vs_cold": 0.10,
                "max_quality_hit_rate_drop_pp": 5.0,
                "inference_unit": "target-level paired intervals on base targets",
                "audit_metrics": ["T_K_2pct", "original_model_feasibility", "b0_pathwise_protection", "T_global_2pct"],
            },
            "stopping_rule_on_dynamic_failure": (
                "Per GPT-6 Pro §7.4: if H3 fails or most targets achieve T_{stat,2%} before first update, "
                "do NOT cite update counts as evidence of dynamic gain, do NOT add feedback/classifier/OOD "
                "search grids, adopt the winning static structured method as primary, and explicitly retract "
                "dynamic superiority claims."
            ),
        },
        "compute_and_cluster_policy": {
            "hard_core_hour_cap": PHASE1B_HARD_CORE_HOUR_CAP,
            "worst_case_online_core_hours_10arm": round(worst_case_online_core_hours, 4),
            "offline_and_ref_margin_core_hours": round(
                PHASE1B_HARD_CORE_HOUR_CAP - worst_case_online_core_hours, 4
            ),
            "cluster_nodes": ["node001", "node002", "node003", "node004", "node005", "node006"],
            "vram": 0,
            "single_thread_worker_env": {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "torch_num_threads": 1,
            },
            "cluster_python": "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python",
            "cost_accounting": "Actual worker receipts (never zero-fill missing sections); distinguish early-stop vs full trace wall.",
        },
        "seed_disjointness_audit": disjointness_audit,
        "regimes": regimes_out,
    }

    canonical_body = json.dumps(
        sanitize_json(manifest_body), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    content_sha256 = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()

    out = {
        "provenance": {
            "manifest_content_sha256": content_sha256,
            "source_commit": src_commit,
            "dynamic_protocol_sha256": _file_sha256(
                REPO_ROOT / "src" / "rendezvous" / "tracka_dynamic_protocol.py"
            ),
            "manifest_spec_sha256": _file_sha256(Path(__file__).resolve()),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        },
        **manifest_body,
    }
    return sanitize_json(out)


def verify_phase1b_manifest_disjointness(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Independently re-verify 100% seed disjointness, counts, pairing, and RFC-8259 validity."""
    # Strict RFC-8259 check (zero NaNs/Infinities)
    encoded = json.dumps(manifest, separators=(",", ":"), allow_nan=False).encode("utf-8")
    n_bytes = len(encoded)
    if n_bytes >= PHASE1B_MAX_MANIFEST_BYTES:
        raise AssertionError(
            f"Phase 1B manifest size {n_bytes} bytes exceeds {PHASE1B_MAX_MANIFEST_BYTES} bytes cap!"
        )

    prior = collect_prior_cohort_seeds()
    archive_seeds: List[int] = []
    id_seeds: List[int] = []
    ood_count = 0

    regimes = manifest.get("regimes", {})
    if sorted(regimes.keys()) != ["F_mixed", "F_primary"]:
        raise AssertionError(f"Expected regimes ['F_mixed', 'F_primary'], got {sorted(regimes.keys())}")

    for rid, rdata in regimes.items():
        archives = rdata["archives"]
        if len(archives) != PHASE1B_N_ARCHIVES_PER_REGIME:
            raise AssertionError(f"{rid}: expected 4 archives, got {len(archives)}")
        for arch in archives:
            trn = arch["train_items"]
            cal = arch["cal_items"]
            if len(trn) != 60 or len(cal) != 60:
                raise AssertionError(f"{rid} {arch['archive_id']}: expected 60+60, got {len(trn)}+{len(cal)}")
            archive_seeds.extend(int(s) for _, s in trn)
            archive_seeds.extend(int(s) for _, s in cal)

        ids = rdata["id_targets"]
        oods = rdata["ood_targets"]
        if len(ids) != 72 or len(oods) != 72:
            raise AssertionError(f"{rid}: expected 72 ID + 72 OOD, got {len(ids)} + {len(oods)}")
        id_map = {str(tid): int(seed) for tid, seed in ids}
        id_seeds.extend(id_map.values())
        for ood_tid, pair_id, base_seed, g in oods:
            ood_count += 1
            if pair_id not in id_map:
                raise AssertionError(f"{rid}: OOD target {ood_tid} references unknown ID target {pair_id}")
            if int(base_seed) != id_map[pair_id]:
                raise AssertionError(f"{rid}: OOD target {ood_tid} seed mismatch vs {pair_id}")
            exp_g = select_spatial_ood_region(pair_id, n_regions=SPATIAL_OOD_N_REGIONS)
            if int(g) != exp_g:
                raise AssertionError(f"{rid}: OOD region mismatch on {ood_tid}: {g} != {exp_g}")

    if len(archive_seeds) != 960:
        raise AssertionError(f"Expected 960 archive seeds, got {len(archive_seeds)}")
    if len(id_seeds) != 144 or ood_count != 144:
        raise AssertionError(f"Expected 144 ID & 144 OOD, got {len(id_seeds)} & {ood_count}")

    all_fresh = archive_seeds + id_seeds
    if len(set(all_fresh)) != 1104:
        raise AssertionError(f"Expected 1104 pairwise-distinct fresh seeds, got {len(set(all_fresh))}")

    fresh_set = set(all_fresh)
    overlaps = {}
    for cname, cinfo in prior.items():
        ov = sorted(fresh_set.intersection(set(cinfo["seeds"])))
        overlaps[cname] = len(ov)
        if ov:
            raise AssertionError(f"Seed overlap with {cname}: {ov[:5]}")

    return {
        "n_bytes": n_bytes,
        "under_250kb": n_bytes < PHASE1B_MAX_MANIFEST_BYTES,
        "n_archive_seeds": len(archive_seeds),
        "n_id_targets": len(id_seeds),
        "n_ood_targets": ood_count,
        "n_unique_fresh_seeds": len(fresh_set),
        "prior_overlaps": overlaps,
        "all_disjoint_ok": all(v == 0 for v in overlaps.values()),
    }


def write_frozen_phase1b_manifest(
    out_path: Path,
    *,
    r_star_geometry: Optional[str] = None,
    source_commit: Optional[str] = None,
) -> Dict[str, Any]:
    manifest = build_phase1b_tracka_manifest(
        r_star_geometry=r_star_geometry,
        source_commit=source_commit,
    )
    audit = verify_phase1b_manifest_disjointness(manifest)
    # Write compact RFC-8259 JSON (separators=(",", ":") keeps well under 250 KB!)
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_text = json.dumps(manifest, separators=(",", ":"), allow_nan=False) + "\n"
    raw_bytes = raw_text.encode("utf-8")
    if len(raw_bytes) >= PHASE1B_MAX_MANIFEST_BYTES:
        raise AssertionError(f"Serialized manifest {len(raw_bytes)} bytes >= {PHASE1B_MAX_MANIFEST_BYTES}")
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_bytes(raw_bytes)
    tmp.replace(out_path)
    file_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    # Strict re-parse check rejecting NaN/Infinity
    def _reject_const(c: str) -> Any:
        raise ValueError(f"Non-RFC8259 constant encountered: {c}")

    json.loads(out_path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    return {
        "path": str(out_path),
        "bytes": int(out_path.stat().st_size),
        "file_sha256": file_sha,
        "manifest_content_sha256": manifest["provenance"]["manifest_content_sha256"],
        "r_star_geometry": manifest["r_star_lock"]["r_star_geometry"],
        "audit": audit,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "experiments" / "phase1b_tracka_frozen_manifest.json"),
        help="Output path for frozen Phase 1B JSON manifest.",
    )
    parser.add_argument(
        "--r-star",
        default=None,
        help="Optional explicit frozen R_star geometry (Y, YP, or YA).",
    )
    parser.add_argument("--source-commit", default=None)
    args = parser.parse_args()

    receipt = write_frozen_phase1b_manifest(
        Path(args.out),
        r_star_geometry=args.r_star,
        source_commit=args.source_commit,
    )
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
