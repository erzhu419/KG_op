"""Phase 1A Track B: Honest Paper 1 Residual Arena (`DynamicInventoryNetworkDES`, H=48, d=96).

Strictly read-only wrapper over frozen Paper 1 (`SC-OLH-KG/v2_or`) evaluating the exact
7-row residual ablation table under matched Model B binomial gate-power likelihood and
shared 3-slot terminal certification (`verify_and_deploy_shortlist`):

  1. Cold-Cascade-KG
  2. Full-CA-TS
  3. Full-Warm-Cascade-KG
  4. Paper1-Backend + R(C)
  5. Paper1-Backend + Q(.|C)
  6. Paper1-Backend + Static(R, Q)
  7. Paper1-Backend + Joint-Dynamic(R, Q)

Non-negotiable scientific contracts enforced here:
- Complete programmatic exclusion audit scanning ALL 16 manifests in `v2_or/manifests/*.json`
  to assert 100% seed AND forecast/task-hash disjointness from Paper 1.
- Strictly pre-decision public context `phi(C)` reading ONLY `(demand_forecast, capacity,
  initial_stock, H)` — NEVER touching `problem._law`.
- Both fairness views: `equal_total_archive` (Paper 1 uses all `M_src`; Paper 2 splits
  `M_trn / M_cal`) and `equal_train_subset` (both fit on `M_trn`; Paper 2 holds `M_cal`
  strictly for split-conformal calibration).
- Zero leakage from `M_cal` into `DebiasedSpectralMetaPrior`, `R(C)` predictor, or `Q(.|C)`.
- Genuine online multi-step bidirectional updates in Arm 7 with explicit causal telemetry
  (`online_update_count`, `expansion_count`, `post_update_proposal_shift`).
- Strict risk separation (`delta_cut`, `delta_verify`, `source_reference_witness_error`),
  `NOT_CERTIFIED` never turned into `PROVEN_INFEASIBLE`, `MetricAvailability.NOT_AVAILABLE`
  for global optimum, and explicit `reference_quality_retention` labeling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.fft import dct, idct
from scipy.stats import norm

from src.core.config import enforce_single_thread_env, hash_array, hash_dict, make_rng
from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    CutGeometry,
    DeploymentOutcome,
    MetricAvailability,
    ProtectedReferenceRule,
    RiskAccounts,
    SamplingSemantics,
    StalagmiteModel,
    StructuredContext,
    ValidityKind,
    VerificationDecision,
    VerificationResult,
    VerificationScope,
)
from src.stalactite.calibration import CalibrationResult, calibrate_split_conformal
from src.stalactite.explicit_cuts import FullDomainCut, MixedBoxCutDomain
from src.stalactite.monotone_relaxation import MonotoneRegionTracker
from src.stalagmite.l1_parametric_law import L1ParametricLaw
from src.stalagmite.l2_analytic_gmm import L2AnalyticGMM
from src.stalagmite.l2_neural_cfm import L2NeuralCFM


# ---------------------------------------------------------------------------
# Read-only Paper 1 (`SC-OLH-KG/v2_or`) import resolver & integrity hash
# ---------------------------------------------------------------------------

BMP_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_P1_PARENT = BMP_ROOT.parent / "SC-OLH-KG"

TRACKB_HORIZON = 48
TRACKB_POLICY_DIM = 2 * TRACKB_HORIZON  # d = 96 continuous in [0, 1]^96
TRACKB_NUM_CHANNELS = 2
TRACKB_DCT_MODES = 16  # 8 regular + 8 expediting orthogonal DCT-II modes

TRACKB_SOURCE_SEED = 20310000
TRACKB_TARGET_ID_SEED = 20315000
TRACKB_TARGET_OOD_SEED = 20316000
TRACKB_N_SOURCE_MAX = 120
TRACKB_M_SRC_GRID = (20, 120)
TRACKB_N_TARGETS_ID = 8
TRACKB_N_TARGETS_OOD = 8
TRACKB_OOD_SHIFT_SCALE = 1.6

# Expected Paper 1 inventory seeds across all 16 manifests (audited programmatically below)
EXPECTED_PAPER1_INVENTORY_SEEDS = (1101, 2101, 5101, 6101, 8101, 2611201, 4611201)


def resolve_paper1_v2_or_parent(explicit_parent: Optional[Path | str] = None) -> Path:
    """Locate the read-only parent directory containing `v2_or/`."""
    candidates: List[Path] = []
    if explicit_parent is not None:
        candidates.append(Path(explicit_parent))
    env_parent = os.environ.get("BMP_PAPER1_V2_OR_PARENT")
    if env_parent:
        candidates.append(Path(env_parent))
    candidates.append(DEFAULT_LOCAL_P1_PARENT)

    for cand in candidates:
        v2_dir = cand / "v2_or"
        if v2_dir.is_dir() and (v2_dir / "contracts.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate read-only Paper 1 `v2_or/` directory. "
        f"Checked: {[str(c) for c in candidates]}"
    )


def ensure_paper1_importable(explicit_parent: Optional[Path | str] = None) -> Path:
    """Ensure read-only `v2_or` is on `sys.path` and return its parent Path."""
    parent = resolve_paper1_v2_or_parent(explicit_parent)
    parent_str = str(parent)
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
    return parent


def compute_paper1_v2_or_sha256(explicit_parent: Optional[Path | str] = None) -> str:
    """Deterministic SHA-256 over all read-only `.py` files in `v2_or/`."""
    parent = resolve_paper1_v2_or_parent(explicit_parent)
    v2_dir = parent / "v2_or"
    h = hashlib.sha256()
    for p in sorted(v2_dir.rglob("*.py")):
        rel = p.relative_to(parent).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Public task hashing & complete 16-manifest Paper 1 exclusion audit
# ---------------------------------------------------------------------------


def compute_public_inventory_task_hash(problem: Any) -> str:
    """Hash ONLY public pre-decision inventory task attributes (never `_law`)."""
    payload = {
        "H": int(problem.H),
        "d": int(problem.d),
        "capacity": round(float(problem.capacity), 8),
        "initial_stock": round(float(problem.initial_stock), 8),
        "demand_forecast_sha256": hash_array(
            np.round(np.asarray(problem.demand_forecast, dtype=np.float64), 8)
        ),
    }
    return hash_dict(payload)


def scan_paper1_manifests_exclusion(
    explicit_parent: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Scan ALL manifests in `v2_or/manifests/*.json` and extract touched seeds & task hashes."""
    parent = ensure_paper1_importable(explicit_parent)
    from v2_or.simulators.inventory_des import sample_inventory_tasks

    manifests_dir = parent / "v2_or" / "manifests"
    manifest_paths = sorted(manifests_dir.glob("*.json"))
    if len(manifest_paths) < 16:
        raise RuntimeError(
            f"Expected at least 16 Paper 1 manifests in {manifests_dir}, found {len(manifest_paths)}"
        )

    all_family_seeds: set[int] = set()
    inventory_seeds: set[int] = set()
    inventory_configs_seen: set[Tuple[int, int, Tuple[int, ...], float]] = set()
    inventory_task_hashes: set[str] = set()
    manifest_names: List[str] = []

    for mp in manifest_paths:
        manifest_names.append(mp.name)
        data = json.loads(mp.read_text(encoding="utf-8"))
        for fam in data.get("families", []):
            kind = fam.get("kind")
            for role_key in ("source_config", "target_config"):
                cfg = fam.get(role_key, {})
                if "seed" not in cfg:
                    continue
                seed_val = int(cfg["seed"])
                all_family_seeds.add(seed_val)
                if kind == "inventory":
                    inventory_seeds.add(seed_val)
                    sig = (
                        int(cfg["n_tasks"]),
                        seed_val,
                        tuple(int(h) for h in cfg["horizons"]),
                        round(float(cfg.get("shift_scale", 1.0)), 6),
                    )
                    if sig not in inventory_configs_seen:
                        inventory_configs_seen.add(sig)
                        tasks = sample_inventory_tasks(
                            n_tasks=sig[0],
                            seed=sig[1],
                            horizons=sig[2],
                            shift_scale=sig[3],
                        )
                        for t in tasks:
                            inventory_task_hashes.add(compute_public_inventory_task_hash(t))

    return {
        "n_manifests_scanned": len(manifest_paths),
        "manifest_names": manifest_names,
        "paper1_inventory_seeds": sorted(inventory_seeds),
        "paper1_all_family_seeds": sorted(all_family_seeds),
        "n_paper1_inventory_configs": len(inventory_configs_seen),
        "n_paper1_inventory_task_hashes": len(inventory_task_hashes),
        "paper1_inventory_task_hashes": sorted(inventory_task_hashes),
        "v2_or_code_sha256": compute_paper1_v2_or_sha256(parent),
    }


def build_trackb_task_pools(
    *,
    n_source: int = TRACKB_N_SOURCE_MAX,
    n_target_id: int = TRACKB_N_TARGETS_ID,
    n_target_ood: int = TRACKB_N_TARGETS_OOD,
    source_seed: int = TRACKB_SOURCE_SEED,
    target_id_seed: int = TRACKB_TARGET_ID_SEED,
    target_ood_seed: int = TRACKB_TARGET_OOD_SEED,
    horizon: int = TRACKB_HORIZON,
    ood_shift_scale: float = TRACKB_OOD_SHIFT_SCALE,
    explicit_parent: Optional[Path | str] = None,
) -> Tuple[List[Any], List[Any], List[Any], Dict[str, Any]]:
    """Build fresh Track B source + ID target + OOD target pools and assert 100% Paper 1 disjointness."""
    parent = ensure_paper1_importable(explicit_parent)
    from v2_or.simulators.inventory_des import sample_inventory_tasks

    p1_audit = scan_paper1_manifests_exclusion(parent)
    p1_inv_seeds = set(p1_audit["paper1_inventory_seeds"])
    p1_all_seeds = set(p1_audit["paper1_all_family_seeds"])
    p1_hashes = set(p1_audit["paper1_inventory_task_hashes"])

    trackb_seeds = {int(source_seed), int(target_id_seed), int(target_ood_seed)}
    if len(trackb_seeds) != 3:
        raise AssertionError(f"Track B pool seeds must be pairwise distinct, got {trackb_seeds}")
    seed_overlap = trackb_seeds & p1_all_seeds
    if seed_overlap:
        raise AssertionError(
            f"Paper 1 exclusion violation: Track B seeds overlap Paper 1 seeds: {sorted(seed_overlap)}"
        )

    source_tasks = sample_inventory_tasks(
        n_tasks=int(n_source),
        seed=int(source_seed),
        horizons=(int(horizon),),
        shift_scale=1.0,
    )
    target_id_tasks = sample_inventory_tasks(
        n_tasks=int(n_target_id),
        seed=int(target_id_seed),
        horizons=(int(horizon),),
        shift_scale=1.0,
    )
    target_ood_tasks = sample_inventory_tasks(
        n_tasks=int(n_target_ood),
        seed=int(target_ood_seed),
        horizons=(int(horizon),),
        shift_scale=float(ood_shift_scale),
    )

    # Give unambiguous split-tagged task IDs without modifying task physics or forecast
    for i, t in enumerate(source_tasks):
        t.task_id = f"tb_src_H{horizon}_{i:03d}"
    for i, t in enumerate(target_id_tasks):
        t.task_id = f"tb_tgt_id_H{horizon}_{i:03d}"
    for i, t in enumerate(target_ood_tasks):
        t.task_id = f"tb_tgt_ood_H{horizon}_{i:03d}"

    src_hashes = {compute_public_inventory_task_hash(t) for t in source_tasks}
    id_hashes = {compute_public_inventory_task_hash(t) for t in target_id_tasks}
    ood_hashes = {compute_public_inventory_task_hash(t) for t in target_ood_tasks}

    assert len(src_hashes) == len(source_tasks), "Duplicate source task hash"
    assert len(id_hashes) == len(target_id_tasks), "Duplicate ID target task hash"
    assert len(ood_hashes) == len(target_ood_tasks), "Duplicate OOD target task hash"
    assert src_hashes.isdisjoint(id_hashes), "Source/ID target overlap"
    assert src_hashes.isdisjoint(ood_hashes), "Source/OOD target overlap"
    assert id_hashes.isdisjoint(ood_hashes), "ID/OOD target overlap"

    all_tb_hashes = src_hashes | id_hashes | ood_hashes
    hash_overlap = all_tb_hashes & p1_hashes
    if hash_overlap:
        raise AssertionError(
            f"Paper 1 exclusion violation: {len(hash_overlap)} Track B task hashes collide with Paper 1!"
        )

    exclusion_receipt = {
        "exclusion_audit_passed": True,
        "n_paper1_manifests_scanned": p1_audit["n_manifests_scanned"],
        "paper1_inventory_seeds": p1_audit["paper1_inventory_seeds"],
        "expected_paper1_inventory_seeds_present": set(EXPECTED_PAPER1_INVENTORY_SEEDS).issubset(
            p1_inv_seeds
        ),
        "n_paper1_inventory_task_hashes": p1_audit["n_paper1_inventory_task_hashes"],
        "v2_or_code_sha256": p1_audit["v2_or_code_sha256"],
        "trackb_source_seed": int(source_seed),
        "trackb_target_id_seed": int(target_id_seed),
        "trackb_target_ood_seed": int(target_ood_seed),
        "horizon": int(horizon),
        "policy_dim": int(2 * horizon),
        "ood_shift_scale": float(ood_shift_scale),
        "n_source": len(source_tasks),
        "n_target_id": len(target_id_tasks),
        "n_target_ood": len(target_ood_tasks),
        "seed_overlap_count": 0,
        "task_hash_overlap_with_paper1_count": 0,
        "internal_split_hash_overlap_count": 0,
        "source_pool_sha256": hash_dict({"hashes": sorted(src_hashes)}),
        "target_id_pool_sha256": hash_dict({"hashes": sorted(id_hashes)}),
        "target_ood_pool_sha256": hash_dict({"hashes": sorted(ood_hashes)}),
    }
    return source_tasks, target_id_tasks, target_ood_tasks, exclusion_receipt


# ---------------------------------------------------------------------------
# Strictly pre-decision public context phi(C) & orthogonal DCT residual codec
# ---------------------------------------------------------------------------


def encode_policy_dct_residual(
    problem: Any,
    x_norm: np.ndarray,
    k_modes: int = TRACKB_DCT_MODES,
) -> np.ndarray:
    """Encode `x in [0, 1]^{2H}` into 2-channel orthogonal DCT-II residual relative to public anchor.

    Uses ONLY public `problem.domain_heuristic_anchor()` (derived from public `demand_forecast`
    and `capacity`) and `x_norm`. Exact linear map with `z = 0 <-> x = anchor`.
    """
    x = np.clip(np.asarray(x_norm, dtype=np.float64).reshape(-1), 0.0, 1.0)
    anchor = np.asarray(problem.domain_heuristic_anchor(), dtype=np.float64).reshape(-1)
    if x.size != anchor.size:
        raise ValueError(f"Policy size {x.size} != anchor size {anchor.size}")
    delta = x - anchor

    k_tot = max(int(k_modes), 2)
    k_half = k_tot // 2
    k_rem = k_tot - k_half

    d0 = delta[0::2]
    d1 = delta[1::2]
    c0 = dct(d0, type=2, norm="ortho") / math.sqrt(max(d0.size, 1))
    c1 = dct(d1, type=2, norm="ortho") / math.sqrt(max(d1.size, 1))

    out0 = np.zeros(k_half, dtype=np.float64)
    out1 = np.zeros(k_rem, dtype=np.float64)
    out0[: min(k_half, c0.size)] = c0[: min(k_half, c0.size)]
    out1[: min(k_rem, c1.size)] = c1[: min(k_rem, c1.size)]
    return np.concatenate([out0, out1], axis=0)


def decode_policy_dct_residual(
    problem: Any,
    z_dct: np.ndarray,
) -> np.ndarray:
    """Reconstruct policy `x in [0, 1]^{2H}` from 2-channel DCT-II residual `z_dct`."""
    z = np.asarray(z_dct, dtype=np.float64).reshape(-1)
    anchor = np.asarray(problem.domain_heuristic_anchor(), dtype=np.float64).reshape(-1)
    d = int(anchor.size)
    n0 = (d + 1) // 2
    n1 = d // 2

    k_half = max(z.size // 2, 1)
    p0 = z[:k_half]
    p1 = z[k_half:]

    pad0 = np.zeros(n0, dtype=np.float64)
    t0 = min(p0.size, n0)
    pad0[:t0] = p0[:t0] * math.sqrt(max(n0, 1))
    rec0 = idct(pad0, type=2, norm="ortho")

    delta = np.empty(d, dtype=np.float64)
    delta[0::2] = rec0[:n0]
    if n1 > 0:
        pad1 = np.zeros(n1, dtype=np.float64)
        t1 = min(p1.size, n1)
        pad1[:t1] = p1[:t1] * math.sqrt(max(n1, 1))
        delta[1::2] = idct(pad1, type=2, norm="ortho")[:n1]

    return np.clip(anchor + delta, 0.0, 1.0)


def extract_public_context(
    problem: Any,
    k_modes: int = TRACKB_DCT_MODES,
) -> StructuredContext:
    """Extract strictly pre-decision public context `phi(C)` for `DynamicInventoryNetworkDES`.

    Reads EXCLUSIVELY public fields:
      - `problem.demand_forecast`
      - `problem.capacity`
      - `problem.initial_stock`
      - `problem.H`
      - `problem.alpha` (public SLA level, NOT private `sla_max_shortage_rate`)
      - `problem.task_id`
    NEVER accesses `problem._law` or any stochastic simulation output!
    """
    forecast = np.asarray(problem.demand_forecast, dtype=np.float64).reshape(-1)
    H = int(problem.H)
    if forecast.size != H:
        raise ValueError(f"demand_forecast length {forecast.size} != H {H}")
    cap = float(problem.capacity)
    init_stock = float(problem.initial_stock)
    alpha = float(problem.alpha)

    f_cap = forecast / max(cap, 1e-8)
    f_mean = float(np.mean(f_cap))
    f_std = float(np.std(f_cap))
    f_min = float(np.min(f_cap))
    f_max = float(np.max(f_cap))
    f_q25 = float(np.quantile(f_cap, 0.25))
    f_q75 = float(np.quantile(f_cap, 0.75))
    peak_loc = float(np.argmax(f_cap)) / float(max(H - 1, 1))
    trough_loc = float(np.argmin(f_cap)) / float(max(H - 1, 1))
    peak_ratio = f_max / max(f_mean, 1e-8)
    init_ratio = init_stock / max(cap, 1e-8)
    diff_rms = float(np.sqrt(np.mean(np.diff(f_cap, prepend=f_cap[0]) ** 2)))

    # First 12 orthogonal DCT-II modes of normalized demand forecast capture phase & promo bump
    f_dct_full = dct(f_cap - f_mean, type=2, norm="ortho") / math.sqrt(max(H, 1))
    f_dct = np.zeros(12, dtype=np.float64)
    n_copy = min(12, f_dct_full.size)
    f_dct[:n_copy] = f_dct_full[:n_copy]

    global_features = np.concatenate(
        [
            np.array(
                [
                    f_mean,
                    f_std,
                    f_min,
                    f_max,
                    f_q25,
                    f_q75,
                    peak_loc,
                    trough_loc,
                    peak_ratio,
                    init_ratio,
                    diff_rms,
                    alpha,
                    float(H) / 48.0,
                ],
                dtype=np.float64,
            ),
            f_dct,
        ],
        axis=0,
    )

    # Item features aligned with the k_modes DCT coordinates (each mode knows its channel,
    # frequency index, and corresponding demand forecast DCT amplitude).
    k_tot = int(k_modes)
    k_half = k_tot // 2
    item_rows: List[np.ndarray] = []
    for m_idx in range(k_tot):
        is_exp = 1.0 if m_idx >= k_half else 0.0
        freq_idx = (m_idx - k_half) if m_idx >= k_half else m_idx
        freq_norm = float(freq_idx) / float(max(k_half - 1, 1))
        dem_mode = float(f_dct_full[freq_idx]) if freq_idx < f_dct_full.size else 0.0
        dem_mode_abs = abs(dem_mode)
        item_rows.append(
            np.array(
                [
                    is_exp,
                    freq_norm,
                    dem_mode,
                    dem_mode_abs,
                    f_mean,
                    f_std,
                    peak_loc,
                    init_ratio,
                ],
                dtype=np.float64,
            )
        )
    item_features = np.stack(item_rows, axis=0)

    # DCT residual box bounds: since delta in [-1, 1], normalized orthogonal DCT coeff lies in [-1, 1]
    lb = np.full(k_tot, -1.0, dtype=np.float64)
    ub = np.full(k_tot, 1.0, dtype=np.float64)
    var_types = np.array(["cont"] * k_tot, dtype=object)

    pub_hash = compute_public_inventory_task_hash(problem)
    return StructuredContext(
        instance_id=str(problem.task_id),
        global_features=global_features,
        item_features=item_features,
        variable_types=var_types,
        bounds=(lb, ub),
        semantic_coordinate_map=f"inventory_dct_residual_H{H}_K{k_tot}_2ch",
        metadata={
            "instance_hash": pub_hash,
            "horizon": H,
            "policy_dim": int(problem.d),
            "k_modes": k_tot,
            "public_only": True,
        },
    )


# ---------------------------------------------------------------------------
# Source Archive Reference Witness Selection & Error Metering
# ---------------------------------------------------------------------------


@dataclass
class SourceTaskWitnessRecord:
    """Audited source-task reference witness extracted from legacy trajectories."""

    task_id: str
    task_hash: str
    status: str  # "verified_reference_witness" | "anchor_verified_witness" | "unknown_unverified"
    witness_x: Optional[np.ndarray]
    witness_z_dct: Optional[np.ndarray]
    witness_mean_obj: float
    witness_viol_rate: float
    witness_calls_used: int
    witness_wall_sec: float
    # Post-hoc audit of witness true safety (reported strictly in source_reference_witness_error)
    audit_mc_obj: Optional[float] = None
    audit_mc_viol_prob: Optional[float] = None
    audit_is_feasible: Optional[bool] = None
    best_archive_audit_obj: Optional[float] = None


def select_and_verify_source_reference_witness(
    problem: Any,
    task_records: Sequence[Any],
    *,
    seed: int,
    k_modes: int = TRACKB_DCT_MODES,
    n_verify_per_cand: int = 112,
    top_k_candidates: int = 3,
    audit_witness: bool = True,
    n_audit_eval: int = 2000,
) -> SourceTaskWitnessRecord:
    """Select and finite-sample verify a reference-quality witness strictly from legacy logs + anchor.

    Metered via `witness_calls_used` and `witness_wall_sec`. Never drops unverified tasks:
    if no candidate passes exact binomial verification at FWER <= 0.05 across shortlisted slots,
    returns `status="unknown_unverified"` so conformal calibration assigns score `+np.inf`.
    """
    ensure_paper1_importable()
    from v2_or.verification.gated_verifier_v2 import exact_binomial_gate

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Rank archive records using purely observed legacy stats (Deb feasibility-first margin)
    z_a = float(norm.ppf(1.0 - float(problem.alpha)))

    def _rank_key(rec: Any) -> Tuple[int, float, float]:
        sd = (
            math.sqrt(max(float(rec.ssq_con) / float(rec.n_reps - 1), 1e-10))
            if int(rec.n_reps) > 1
            else 0.05
        )
        margin = float(rec.mean_con) + z_a * sd
        if int(rec.violation_count) == 0 and margin <= 0.0:
            return (0, float(rec.mean_obj), margin)
        if int(rec.violation_count) == 0:
            return (1, margin, float(rec.mean_obj))
        return (2, margin, float(rec.mean_obj))

    ranked = sorted(list(task_records), key=_rank_key)
    candidates: List[Tuple[str, np.ndarray]] = []
    seen_keys: set[bytes] = set()
    for r in ranked:
        x_arr = np.clip(np.asarray(r.x_norm, dtype=np.float64), 0.0, 1.0)
        key = np.round(x_arr, 5).tobytes()
        if key not in seen_keys:
            seen_keys.add(key)
            candidates.append(("archive_candidate", x_arr))
        if len(candidates) >= int(top_k_candidates):
            break

    # Always append public status-quo anchor as final backup slot
    anc = problem.domain_heuristic_anchor()
    anc_key = np.round(anc, 5).tobytes()
    if anc_key not in seen_keys:
        candidates.append(("anchor_backup", anc))

    n_slots = len(candidates)
    delta_per_slot = 0.05 / float(max(n_slots, 1))
    calls_used = 0

    verified_hits: List[Tuple[float, float, str, np.ndarray]] = []
    for role, x_cand in candidates:
        samps = problem.simulate_replications(
            x_cand, int(n_verify_per_cand), rng, split="verification"
        )
        calls_used += int(n_verify_per_cand)
        ok, _pval, v_rate, _vobs, _kcrit = exact_binomial_gate(
            samps[:, 1], alpha=float(problem.alpha), delta_slot=delta_per_slot
        )
        if ok:
            verified_hits.append((float(np.mean(samps[:, 0])), float(v_rate), role, x_cand))

    wall_sec = time.perf_counter() - t0
    task_hash = compute_public_inventory_task_hash(problem)

    if verified_hits:
        verified_hits.sort(key=lambda tup: (tup[0], tup[1]))
        best_obj, best_vr, best_role, best_x = verified_hits[0]
        status = (
            "verified_reference_witness"
            if best_role == "archive_candidate"
            else "anchor_verified_witness"
        )
        z_dct = encode_policy_dct_residual(problem, best_x, k_modes=k_modes)
    else:
        best_x = None
        z_dct = None
        best_obj = float("inf")
        best_vr = 1.0
        status = "unknown_unverified"

    audit_obj: Optional[float] = None
    audit_viol: Optional[float] = None
    audit_feas: Optional[bool] = None
    if audit_witness and best_x is not None:
        aud = problem.audit_ground_truth(
            best_x, n_eval=int(n_audit_eval), seed=int(seed) + 900_001, split="audit"
        )
        audit_obj = float(aud["mc_objective_mean"])
        audit_viol = float(aud["mc_violation_prob"])
        audit_feas = bool(aud["is_truly_feasible"])

    return SourceTaskWitnessRecord(
        task_id=str(problem.task_id),
        task_hash=task_hash,
        status=status,
        witness_x=best_x,
        witness_z_dct=z_dct,
        witness_mean_obj=float(best_obj),
        witness_viol_rate=float(best_vr),
        witness_calls_used=int(calls_used),
        witness_wall_sec=float(wall_sec),
        audit_mc_obj=audit_obj,
        audit_mc_viol_prob=audit_viol,
        audit_is_feasible=audit_feas,
    )


# ---------------------------------------------------------------------------
# Context-Conditioned Conformal Predictor R(C) in DCT Residual Space
# ---------------------------------------------------------------------------


class ContextConditionedDCTBoxPredictor:
    """Ridge context-to-DCT predictor fitted strictly on `M_trn`, calibrated strictly on `M_cal`."""

    def __init__(
        self,
        *,
        ridge_lambda: float = 2.0,
        scale_floor: float = 0.02,
        n_oof_folds: int = 5,
    ) -> None:
        self.ridge_lambda = float(ridge_lambda)
        self.scale_floor = float(scale_floor)
        self.n_oof_folds = int(n_oof_folds)

        self._fitted: bool = False
        self._phi_mean: np.ndarray = np.empty(0)
        self._phi_std: np.ndarray = np.empty(0)
        self._weights: np.ndarray = np.empty((0, 0))
        self._bias: np.ndarray = np.empty(0)
        self._sigma_cont: np.ndarray = np.empty(0)
        self.fit_wall_sec: float = 0.0

    @staticmethod
    def _phi_vec(ctx: StructuredContext) -> np.ndarray:
        return np.asarray(ctx.global_features, dtype=np.float64).ravel()

    def _fit_ridge(
        self, X: np.ndarray, Y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        n, p = X.shape
        x_mean = np.mean(X, axis=0)
        y_mean = np.mean(Y, axis=0)
        Xc = X - x_mean[None, :]
        Yc = Y - y_mean[None, :]
        lhs = Xc.T @ Xc + self.ridge_lambda * np.eye(p, dtype=np.float64)
        W = np.linalg.solve(lhs, Xc.T @ Yc)  # (p, k)
        b = y_mean - x_mean @ W
        return W, b

    def fit(
        self,
        train_contexts: Sequence[StructuredContext],
        train_z_targets: Sequence[np.ndarray],
    ) -> CostBreakdown:
        t0 = time.perf_counter()
        if len(train_contexts) != len(train_z_targets) or len(train_contexts) == 0:
            raise ValueError("train_contexts and train_z_targets must be non-empty equal length")

        X_raw = np.stack([self._phi_vec(c) for c in train_contexts], axis=0)
        Y = np.stack([np.asarray(z, dtype=np.float64).ravel() for z in train_z_targets], axis=0)
        n, k_dim = Y.shape

        self._phi_mean = np.mean(X_raw, axis=0)
        self._phi_std = np.maximum(np.std(X_raw, axis=0), 1e-6)
        X = (X_raw - self._phi_mean[None, :]) / self._phi_std[None, :]

        W, b = self._fit_ridge(X, Y)
        self._weights = W
        self._bias = b

        # Out-of-fold residual scale strictly on M_trn (prevents overconfident training residuals)
        if n >= 4:
            n_folds = min(self.n_oof_folds, n)
            oof_res = np.zeros_like(Y)
            idx_all = np.arange(n)
            for fold in range(n_folds):
                val_mask = (idx_all % n_folds) == fold
                tr_mask = ~val_mask
                if int(np.sum(tr_mask)) < 2:
                    continue
                Wf, bf = self._fit_ridge(X[tr_mask], Y[tr_mask])
                oof_res[val_mask] = Y[val_mask] - (X[val_mask] @ Wf + bf[None, :])
            sigma = np.sqrt(np.mean(oof_res ** 2, axis=0))
        else:
            res = Y - (X @ W + b[None, :])
            sigma = np.sqrt(np.mean(res ** 2, axis=0))

        self._sigma_cont = np.maximum(sigma, self.scale_floor)
        self._fitted = True
        self.fit_wall_sec = time.perf_counter() - t0
        return CostBreakdown(wall_sec=self.fit_wall_sec, offline_fit_sec=self.fit_wall_sec)

    def predict_center_and_scale(self, ctx: StructuredContext) -> Tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("ContextConditionedDCTBoxPredictor must be fitted first")
        x_norm = (self._phi_vec(ctx) - self._phi_mean) / self._phi_std
        mu = x_norm @ self._weights + self._bias
        return np.asarray(mu, dtype=np.float64), self._sigma_cont.copy()

    def nonconformity_score(self, ctx: StructuredContext, z_witness: Optional[np.ndarray]) -> float:
        """L_inf standardized DCT residual score; returns +np.inf if witness is missing."""
        if z_witness is None:
            return float(np.inf)
        z = np.asarray(z_witness, dtype=np.float64).ravel()
        if not np.all(np.isfinite(z)):
            return float(np.inf)
        mu, sig = self.predict_center_and_scale(ctx)
        return float(np.max(np.abs(z - mu) / np.maximum(sig, self.scale_floor)))

    def calibrate(
        self,
        cal_contexts: Sequence[StructuredContext],
        cal_witness_zs: Sequence[Optional[np.ndarray]],
        *,
        delta_cut: float = 0.05,
    ) -> Tuple[CalibrationResult, List[float]]:
        """Calibrate split-conformal threshold strictly on held-out `M_cal` (never dropping +inf)."""
        if len(cal_contexts) != len(cal_witness_zs):
            raise ValueError("cal_contexts and cal_witness_zs must have equal length")
        scores = [
            self.nonconformity_score(c, z) for c, z in zip(cal_contexts, cal_witness_zs)
        ]
        cal_res = calibrate_split_conformal(scores, delta_cut=float(delta_cut))
        return cal_res, scores

    def build_cut_domain(
        self,
        ctx: StructuredContext,
        q_hat: float,
    ) -> CutDomain:
        """Construct explicit `CutDomain` in DCT residual space (`FullDomainCut` when `q_hat = +inf`)."""
        if math.isinf(float(q_hat)):
            return FullDomainCut(
                context=ctx,
                protected_reference_rule=ProtectedReferenceRule.POINT_ARCHIVE_REF,
            )
        mu, sig = self.predict_center_and_scale(ctx)
        return MixedBoxCutDomain(
            context=ctx,
            q_hat=float(q_hat),
            q_prob_bin=None,
            mu_cont=mu,
            sigma_cont=sig,
            a_b=1.0,
            a_c=1.0,
            scale_floor=self.scale_floor,
            protected_reference_rule=ProtectedReferenceRule.POINT_ARCHIVE_REF,
        )


def build_stalagmite_generator(
    gen_name: Literal["L1", "L2A", "L2N"],
    *,
    latent_r: int = 8,
    n_epochs: int = 120,
    ode_steps: int = 12,
) -> StalagmiteModel:
    """Instantiate a single-threaded Stalagmite conditional generator (`L1`, `L2A`, or `L2N`)."""
    enforce_single_thread_env()
    if gen_name == "L1":
        return L1ParametricLaw(
            max_rank=8,
            ridge_alpha=1.5,
            online_shrinkage=0.50,
            max_rejection_factor=24,
        )
    if gen_name == "L2A":
        return L2AnalyticGMM(
            n_components=3,
            cov_reg=5e-3,
            eig_floor=1e-4,
            max_ctx_dim=8,
            em_iters=35,
            online_shrinkage=0.50,
            max_rejection_factor=24,
        )
    if gen_name == "L2N":
        return L2NeuralCFM(
            space_mode="latent_r",
            latent_r=int(latent_r),
            hidden_dim=64,
            n_epochs=int(n_epochs),
            lr=3e-3,
            ode_solver="heun",
            ode_steps=int(ode_steps),
            online_shrinkage=0.50,
            max_rejection_factor=24,
        )
    raise ValueError(f"Unknown generator name {gen_name!r}")


# ---------------------------------------------------------------------------
# Frozen Paper 1 Backend + Honest 7-Row Residual Arm Executor
# ---------------------------------------------------------------------------


@dataclass
class TrackBArmRunResult:
    """Complete metered, audited result for one Track B arm on one target task & seed."""

    arm_name: str
    generator_name: Optional[str]
    fairness_view: str
    m_src: int
    m_trn: int
    m_cal: int
    slice_name: str  # "ID" | "OOD"
    task_id: str
    task_hash: str
    seed: int
    n0_init: int
    n_online_steps: int
    batch_reps: int
    search_calls_used: int
    verification_calls_used: int
    total_target_calls: int
    wall_time_sec: float
    # Terminal certification & 4-state mapping
    certified: bool
    decision_state: str  # "certified_deployment" | "abstention"
    verification_decision: str  # VerificationDecision value ("VERIFIED_FEASIBLE" or "NOT_CERTIFIED")
    deployment_outcome: str  # DeploymentOutcome value
    selected_role: str
    selected_slot: Optional[int]
    # Post-hoc independent Monte Carlo audit (`n_eval = 4000`)
    anchor_audit_obj: float
    anchor_audit_viol_prob: float
    anchor_audit_viol_ci95_lo: float
    anchor_audit_viol_ci95_hi: float
    deployed_audit_obj: Optional[float]
    deployed_audit_viol_prob: Optional[float]
    deployed_audit_viol_ci95_lo: Optional[float]
    deployed_audit_viol_ci95_hi: Optional[float]
    deployed_is_truly_feasible: Optional[bool]
    deployed_safety_class: Optional[str]
    primary_audit_obj: float
    primary_audit_viol_prob: float
    # Operational realized cost (deployed if certified, else status-quo anchor)
    realized_obj: float
    certified_cost_saving_vs_anchor: float
    false_certification: bool
    # Risk & Paper 1 backend diagnostics
    delta_cut: float
    delta_verify: float
    q_hat_initial: Optional[float]
    q_hat_final: Optional[float]
    initial_log_volume_ratio: Optional[float]
    final_log_volume_ratio: Optional[float]
    sampling_semantics_counts: Dict[str, int]
    posterior_beta_con: float
    posterior_sure_lambda_con: float
    posterior_source_released: bool
    n_unique_policies_evaluated: int
    n_replication_queries: int
    # Genuine dynamic feedback telemetry (strictly 0 for static/Paper 1 arms)
    online_update_count: int
    expansion_count: int
    post_update_proposal_shift_mean: float
    post_update_proposal_shift_max: float
    expansion_reasons: List[str]
    # Cost breakdown
    proposal_generation_sec: float
    projection_sec: float
    online_update_sec: float
    # Explicit non-fabricated global metric availability
    global_optimum_availability: str = MetricAvailability.NOT_AVAILABLE.value
    reference_retention_label: str = "reference_quality_retention"
    # Selected policy summary for optional diagnostics (not dumped in aggregate JSON)
    deployed_policy_in_initial_R: Optional[bool] = None
    deployed_policy_in_final_R: Optional[bool] = None
    primary_policy_in_initial_R: Optional[bool] = None
    primary_policy_in_final_R: Optional[bool] = None


def _draw_from_cut_domain_policies(
    problem: Any,
    cut_domain: CutDomain,
    n: int,
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], str, float]:
    """Sample `n` DCT vectors from `cut_domain` and decode to `[0, 1]^d` policies."""
    if n <= 0:
        return [], cut_domain.sampling_semantics.value, 0.0
    sr = cut_domain.sample(n, rng)
    pols = [decode_policy_dct_residual(problem, z) for z in sr.samples]
    return pols, sr.sampling_semantics.value, float(sr.wall_sec)


def _draw_from_generator_policies(
    problem: Any,
    ctx: StructuredContext,
    generator: StalagmiteModel,
    n: int,
    rng: np.random.Generator,
    *,
    cut_domain: Optional[CutDomain] = None,
) -> Tuple[List[np.ndarray], str, float, float, Optional[float]]:
    """Sample `n` DCT vectors from `generator` (optionally conditioned on `cut_domain`) and decode."""
    if n <= 0:
        return [], SamplingSemantics.BASE_GENERATOR.value, 0.0, 0.0, None
    mode = "rejection" if (cut_domain is not None and cut_domain.geometry != CutGeometry.FULL_DOMAIN) else "base"
    sr = generator.sample(ctx, n=n, rng=rng, cut_domain=cut_domain, mode=mode)
    pols = [decode_policy_dct_residual(problem, z) for z in sr.samples]
    proj_sec = float(sr.metadata.get("projection_sec", 0.0))
    return pols, sr.sampling_semantics.value, float(sr.wall_sec), proj_sec, sr.accepted_ratio


def _project_policy_to_cut_domain(
    problem: Any,
    x_norm: np.ndarray,
    cut_domain: CutDomain,
    k_modes: int = TRACKB_DCT_MODES,
) -> Tuple[np.ndarray, float]:
    """Project a policy's DCT residual onto `cut_domain` and decode back to `[0, 1]^d`."""
    if cut_domain.geometry == CutGeometry.FULL_DOMAIN:
        return np.clip(np.asarray(x_norm, dtype=np.float64), 0.0, 1.0), 0.0
    z = encode_policy_dct_residual(problem, x_norm, k_modes=k_modes)
    pr = cut_domain.project_continuous(z)
    return decode_policy_dct_residual(problem, pr.x_proj), float(pr.wall_sec)


def _select_safe_target_records_for_online_update(
    obs_recs: Sequence[Any],
    alpha: float = 0.05,
    max_records: int = 8,
) -> Tuple[List[Any], bool]:
    """Select empirically safe low-cost target observations for online `Q` updates.

    Returns `(selected_records, has_strictly_safe)`.
    """
    if not obs_recs:
        return [], False
    z_safe = 1.28  # ~90% one-sided empirical safety margin
    strict: List[Tuple[float, Any]] = []
    zero_v: List[Tuple[float, float, Any]] = []
    all_r: List[Tuple[float, float, Any]] = []
    for r in obs_recs:
        sd = (
            math.sqrt(max(float(r.ssq_con) / float(r.n_reps - 1), 1e-8))
            if int(r.n_reps) > 1
            else 0.03
        )
        margin = float(r.mean_con) + z_safe * sd
        all_r.append((margin, float(r.mean_obj), r))
        if int(r.violation_count) == 0:
            zero_v.append((float(r.mean_obj), margin, r))
            if margin <= 0.0:
                strict.append((float(r.mean_obj), r))
    if strict:
        strict.sort(key=lambda t: t[0])
        return [r for _, r in strict[:max_records]], True
    if zero_v:
        zero_v.sort(key=lambda t: (t[0], t[1]))
        return [r for _, _, r in zero_v[:max_records]], True
    all_r.sort(key=lambda t: (t[0], t[1]))
    return [r for _, _, r in all_r[: min(4, len(all_r))]], False


def run_trackb_arm(
    problem: Any,
    *,
    arm_name: str,
    prior: Any | None,
    fairness_view: str,
    m_src: int,
    m_trn: int,
    m_cal: int,
    slice_name: str,
    seed: int,
    box_predictor: Optional[ContextConditionedDCTBoxPredictor] = None,
    q_hat_init: Optional[float] = None,
    generator: Optional[StalagmiteModel] = None,
    generator_name: Optional[str] = None,
    n0_init: int = 8,
    n_online_steps: int = 20,
    batch_reps: int = 2,
    pool_size: int = 160,
    delta_cut: float = 0.05,
    delta_verify: float = 0.05,
    baseline_budget_share: float = 0.25,
    dynamic_update_every: int = 5,
    k_modes: int = TRACKB_DCT_MODES,
    anchor_audit: Optional[Dict[str, Any]] = None,
    n_audit_eval: int = 4000,
    explicit_parent: Optional[Path | str] = None,
) -> TrackBArmRunResult:
    """Execute one of the 7 Track B arms on `problem` under identical budget & shared terminal verifier."""
    if abs(float(delta_verify) - 0.05) > 1e-12:
        raise ValueError(
            f"Track B requires delta_verify == 0.05 for strict gate parity with frozen Paper 1 "
            f"run_tls_olh_kg (got delta_verify={delta_verify})"
        )
    enforce_single_thread_env()
    ensure_paper1_importable(explicit_parent)

    from v2_or.acquisition.verification_kg import (
        build_balanced_warmstart_points,
        build_cold_dct_initial_points,
        generate_dynamic_candidate_pool,
        run_tls_olh_kg,
        score_gate_power_vkg,
    )
    from v2_or.contracts import SufficientStatsRecord
    from v2_or.models.tempered_hvd_posterior import TemperedHierarchicalHVDModel
    from v2_or.priors.debiased_spectral_prior import (
        dct_profile_to_policy,
        sample_smooth_dct_delta,
    )
    from v2_or.verification.gated_verifier_v2 import (
        DEFAULT_SLOT_BUDGETS,
        build_feasible_aware_shortlist,
        verify_and_deploy_shortlist,
    )

    fresh_gate_cap = int(sum(DEFAULT_SLOT_BUDGETS))
    expected_search_calls = int((n0_init + n_online_steps) * batch_reps)

    # Fresh copy of problem call counters and strict budget enforcement
    problem.search_calls = 0
    problem.verification_calls = 0
    problem.audit_calls = 0
    problem.attempted_calls = {}
    problem.call_limits = {
        "search": expected_search_calls,
        "verification": fresh_gate_cap,
        "audit": 3 * int(n_audit_eval) + 4000,
    }

    ctx = extract_public_context(problem, k_modes=k_modes)
    pub_hash = compute_public_inventory_task_hash(problem)

    # Status-quo anchor audit (shared across arms on same target if passed in)
    if anchor_audit is None:
        anchor_audit = problem.audit_ground_truth(
            problem.domain_heuristic_anchor(),
            n_eval=int(n_audit_eval),
            seed=20261116 + int(abs(hash(problem.task_id)) % 100_000),
            split="audit",
        )

    # Helper to construct initial CutDomain & tracker (even for diagnostic membership checks)
    has_R = arm_name in (
        "Paper1-Backend + R(C)",
        "Paper1-Backend + Static(R, Q)",
        "Paper1-Backend + Joint-Dynamic(R, Q)",
    )
    has_Q = arm_name in (
        "Paper1-Backend + Q(.|C)",
        "Paper1-Backend + Static(R, Q)",
        "Paper1-Backend + Joint-Dynamic(R, Q)",
    )
    is_dynamic_RQ = arm_name == "Paper1-Backend + Joint-Dynamic(R, Q)"
    is_R_relax_enabled = arm_name in (
        "Paper1-Backend + R(C)",
        "Paper1-Backend + Joint-Dynamic(R, Q)",
    )

    if has_R and (box_predictor is None or q_hat_init is None):
        raise ValueError(f"Arm {arm_name!r} requires box_predictor and q_hat_init")
    if has_Q and generator is None:
        raise ValueError(f"Arm {arm_name!r} requires a fitted Stalagmite generator")

    # Reset generator online state before run (zero cross-task leakage!)
    if generator is not None and hasattr(generator, "reset_online"):
        generator.reset_online(ctx.instance_id)

    # ------------------------------------------------------------------
    # Pure Paper 1 Arms (1, 2, 3): call frozen `run_tls_olh_kg` directly!
    # ------------------------------------------------------------------
    if arm_name in ("Cold-Cascade-KG", "Full-CA-TS", "Full-Warm-Cascade-KG"):
        if arm_name == "Cold-Cascade-KG":
            res = run_tls_olh_kg(
                problem,
                None,
                n_online_steps=n_online_steps,
                n0_init=n0_init,
                batch_reps=batch_reps,
                seed=seed,
                model_mode="target_only",
                acquisition_type="gate_power_vkg",
                init_mode="cold_dct",
                proposal_mode="local_dct_only",
                use_source_basis=False,
                use_source_coef_prior=False,
                use_source_hvd_prior=False,
                nomination_mode="binomial_gate_power",
                pool_size=pool_size,
                method_label=arm_name,
                gate_mode="exact_binomial",
            )
        elif arm_name == "Full-CA-TS":
            res = run_tls_olh_kg(
                problem,
                prior,
                n_online_steps=n_online_steps,
                n0_init=n0_init,
                batch_reps=batch_reps,
                seed=seed,
                model_mode="tempered_sure_release",
                acquisition_type="gate_power_ts",
                init_mode="balanced_warmstart",
                proposal_mode="adaptive_release",
                use_source_basis=True,
                use_source_coef_prior=True,
                use_source_hvd_prior=True,
                nomination_mode="binomial_gate_power",
                pool_size=pool_size,
                method_label=arm_name,
                gate_mode="exact_binomial",
            )
        else:  # Full-Warm-Cascade-KG
            res = run_tls_olh_kg(
                problem,
                prior,
                n_online_steps=n_online_steps,
                n0_init=n0_init,
                batch_reps=batch_reps,
                seed=seed,
                model_mode="tempered_sure_release",
                acquisition_type="gate_power_vkg",
                init_mode="balanced_warmstart",
                proposal_mode="adaptive_release",
                use_source_basis=True,
                use_source_coef_prior=True,
                use_source_hvd_prior=True,
                nomination_mode="binomial_gate_power",
                pool_size=pool_size,
                method_label=arm_name,
                gate_mode="exact_binomial",
            )

        mech = res.mechanism_receipt or {}
        receipt = res.receipt
        return _finalize_and_audit_result(
            problem=problem,
            arm_name=arm_name,
            generator_name=None,
            fairness_view=fairness_view,
            m_src=m_src,
            m_trn=m_trn,
            m_cal=m_cal,
            slice_name=slice_name,
            task_hash=pub_hash,
            seed=seed,
            n0_init=n0_init,
            n_online_steps=n_online_steps,
            batch_reps=batch_reps,
            search_calls_used=int(res.search_calls_used),
            verification_calls_used=int(res.verification_calls_used),
            wall_time_sec=float(res.wall_time_sec),
            receipt=receipt,
            anchor_audit=anchor_audit,
            n_audit_eval=n_audit_eval,
            delta_cut=delta_cut,
            delta_verify=delta_verify,
            initial_domain=None,
            final_domain=None,
            q_hat_initial=None,
            q_hat_final=None,
            sampling_semantics_counts={"paper1_native": int(n_online_steps + 1)},
            posterior_beta_con=float(res.posterior_beta_con),
            posterior_sure_lambda_con=float(mech.get("final_sure_lambda_con", 0.0)),
            posterior_source_released=bool(mech.get("final_source_released", False)),
            n_unique_policies_evaluated=int(res.n_unique_policies_evaluated),
            n_replication_queries=int(res.n_replication_queries),
            online_update_count=0,
            expansion_count=0,
            post_update_shifts=[],
            expansion_reasons=[],
            proposal_generation_sec=0.0,
            projection_sec=0.0,
            online_update_sec=0.0,
            k_modes=k_modes,
        )

    # ------------------------------------------------------------------
    # Paper 2 Arms (4, 5, 6, 7): Frozen Paper 1 Backend + R(C) / Q(.|C)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    rng_init = np.random.default_rng(seed)
    rng_search = np.random.default_rng(seed + 100_003)
    verif_seed = seed + 200_007

    calls_start = problem.search_calls
    model = TemperedHierarchicalHVDModel(
        prior,
        mode="tempered_sure_release",
        use_source_basis=True,
        use_source_coef_prior=True,
        use_source_hvd_prior=True,
        variance_estimator="within_ssq",
        use_empirical_r_perp=True,
        n0_freeze=n0_init,
    )

    initial_domain: Optional[CutDomain] = None
    tracker: Optional[MonotoneRegionTracker] = None
    if has_R:
        assert box_predictor is not None and q_hat_init is not None
        initial_domain = box_predictor.build_cut_domain(ctx, float(q_hat_init))
        tracker = MonotoneRegionTracker(
            initial_domain=initial_domain,
            initial_q_hat=float(q_hat_init),
        )

    sampling_semantics_counts: Dict[str, int] = {}
    proposal_gen_sec = 0.0
    projection_sec = 0.0
    online_update_sec = 0.0
    online_update_count = 0
    post_update_shifts: List[float] = []
    expansion_reasons: List[str] = []

    def _bump_sem(sem: str) -> None:
        sampling_semantics_counts[sem] = sampling_semantics_counts.get(sem, 0) + 1

    # ---- Initial Design (`n0_init` policies, slot 0 is always public anchor) ----
    anchor = problem.domain_heuristic_anchor()
    init_points: List[np.ndarray] = [anchor.copy()]
    n_rem_init = max(int(n0_init) - 1, 0)
    # Reserve baseline_budget_share (25%) of remaining init points for untouched B_0 cold exploration
    n_b0_init = max(1, int(math.floor(baseline_budget_share * n_rem_init))) if n_rem_init >= 2 else 0
    n_learn_init = max(n_rem_init - n_b0_init, 0)

    if n_learn_init > 0:
        if has_Q and has_R:
            assert generator is not None and tracker is not None
            pols, sem, g_sec, p_sec, _ = _draw_from_generator_policies(
                problem, ctx, generator, n_learn_init, rng_init, cut_domain=tracker.current_domain
            )
            init_points.extend(pols)
            _bump_sem(sem)
            proposal_gen_sec += g_sec
            projection_sec += p_sec
        elif has_Q:
            assert generator is not None
            pols, sem, g_sec, p_sec, _ = _draw_from_generator_policies(
                problem, ctx, generator, n_learn_init, rng_init, cut_domain=None
            )
            init_points.extend(pols)
            _bump_sem(sem)
            proposal_gen_sec += g_sec
            projection_sec += p_sec
        elif has_R:
            assert tracker is not None
            # Mix context-conditioned R(C) center + R(C) box draws (or Paper 1 warmstart if FullDomain)
            if tracker.current_domain.geometry != CutGeometry.FULL_DOMAIN:
                assert box_predictor is not None
                mu_dct, _ = box_predictor.predict_center_and_scale(ctx)
                init_points.append(decode_policy_dct_residual(problem, mu_dct))
                if n_learn_init > 1:
                    pols, sem, g_sec = _draw_from_cut_domain_policies(
                        problem, tracker.current_domain, n_learn_init - 1, rng_init
                    )
                    init_points.extend(pols)
                    _bump_sem(sem)
                    proposal_gen_sec += g_sec
            else:
                warm = build_balanced_warmstart_points(problem, prior, n_learn_init + 1, rng_init)[1:]
                init_points.extend(warm)
                _bump_sem(SamplingSemantics.BOX_UNIFORM.value)

    if n_b0_init > 0:
        cold_extra = build_cold_dct_initial_points(problem, n_b0_init + 1, rng_init)[1:]
        init_points.extend(cold_extra)

    init_points = init_points[: int(n0_init)]

    initial_records: List[Any] = []
    for x0 in init_points:
        exp0 = problem.nominal_exposure(x0)
        samp0 = problem.simulate_replications(x0, batch_reps, rng_init, split="search")
        rec0 = SufficientStatsRecord.from_samples(x0, samp0, exp0)
        initial_records.append(rec0)
        model.observe(rec0)

    sq_est_obj = float(initial_records[0].mean_obj) if initial_records else None

    # ---- Online Sequential Search Loop (`n_online_steps`) ----
    n_rep_queries = 0
    last_rejection_acc_ratio: Optional[float] = None
    d = int(problem.d)
    n_ch = int(problem.num_control_channels)

    for step in range(int(n_online_steps)):
        # 1. Genuine online feedback updates for Arm 7 (Joint-Dynamic) or monotone fallback for Arm 4 (+R)
        if step > 0 and (step % max(int(dynamic_update_every), 1) == 0):
            obs_now = model.unique_records
            safe_recs, has_safe = _select_safe_target_records_for_online_update(
                obs_now, alpha=float(problem.alpha), max_records=8
            )

            # 1a. Monotone expansion of R^(k) when target evidence conflicts with current localization
            if is_R_relax_enabled and tracker is not None and box_predictor is not None:
                if tracker.current_domain.geometry != CutGeometry.FULL_DOMAIN:
                    trigger_reason: Optional[str] = None
                    target_q_needed: Optional[float] = None

                    # Conflict A: best empirically safe target policy lies outside R^(k)
                    if has_safe and safe_recs:
                        best_safe_z = encode_policy_dct_residual(
                            problem, safe_recs[0].x_norm, k_modes=k_modes
                        )
                        if not tracker.current_domain.contains(best_safe_z):
                            s_best = box_predictor.nonconformity_score(ctx, best_safe_z)
                            trigger_reason = "best_safe_target_outside_R"
                            target_q_needed = max(1.35 * tracker.current_q_hat, 1.05 * s_best)

                    # Conflict B: no safe policy found inside R^(k) yet, or severe rejection exhaustion
                    if trigger_reason is None:
                        safe_in_R = False
                        if has_safe:
                            for sr_rec in safe_recs:
                                z_sr = encode_policy_dct_residual(
                                    problem, sr_rec.x_norm, k_modes=k_modes
                                )
                                if tracker.current_domain.contains(z_sr):
                                    safe_in_R = True
                                    break
                        if not safe_in_R and step >= max(int(dynamic_update_every), 4):
                            trigger_reason = "no_safe_discovery_inside_R"
                            target_q_needed = (
                                float(np.inf)
                                if tracker.expansion_count >= 1
                                else 1.60 * tracker.current_q_hat
                            )
                        elif (
                            last_rejection_acc_ratio is not None
                            and last_rejection_acc_ratio < 0.05
                        ):
                            trigger_reason = "rejection_exhaustion_conflict"
                            target_q_needed = (
                                float(np.inf)
                                if tracker.expansion_count >= 1
                                else 1.50 * tracker.current_q_hat
                            )

                    if trigger_reason is not None and target_q_needed is not None:
                        if tracker.expansion_count >= 2 or math.isinf(target_q_needed):
                            tracker.fallback_to_full_domain(reason=trigger_reason)
                        else:
                            tracker.widen_threshold(target_q_needed, reason=trigger_reason)
                        expansion_reasons.append(f"step{step}:{trigger_reason}")

            # 1b. Online generator update Q^(k) -> Q^(k+1) ONLY in Arm 7 (Joint-Dynamic)
            if is_dynamic_RQ and generator is not None and safe_recs:
                t_upd = time.perf_counter()
                probe_seed = int(seed + 500_000 + step * 31)
                cur_dom = tracker.current_domain if tracker is not None else None
                pre_pols, _, _, _, _ = _draw_from_generator_policies(
                    problem,
                    ctx,
                    generator,
                    6,
                    np.random.default_rng(probe_seed),
                    cut_domain=cur_dom,
                )
                z_list = [
                    encode_policy_dct_residual(problem, r.x_norm, k_modes=k_modes)
                    for r in safe_recs
                ]
                obj_list = [float(r.mean_obj) for r in safe_recs]
                generator.update_online(ctx, z_list, obj_list)
                post_pols, _, _, _, _ = _draw_from_generator_policies(
                    problem,
                    ctx,
                    generator,
                    6,
                    np.random.default_rng(probe_seed),
                    cut_domain=cur_dom,
                )
                shift_val = float(
                    np.mean(
                        [
                            float(np.linalg.norm(pa - pb))
                            for pa, pb in zip(post_pols, pre_pols)
                        ]
                    )
                )
                online_update_sec += time.perf_counter() - t_upd
                online_update_count += 1
                post_update_shifts.append(shift_val)

        # 2. Build candidate pool of size `pool_size` using frozen Paper 1 posterior & VKG
        obs_recs = model.unique_records
        cands: List[np.ndarray] = [r.x_norm.copy() for r in obs_recs]
        rem_slots = max(int(pool_size) - len(cands), 0)

        # Protected untouched baseline B_0 global/local exploration slots (25% of remaining)
        n_b0_pool = max(16, int(math.floor(baseline_budget_share * rem_slots)))
        n_b0_pool = min(n_b0_pool, rem_slots)
        n_learn_pool = max(rem_slots - n_b0_pool, 0)

        cur_dom = tracker.current_domain if tracker is not None else None

        if n_learn_pool > 0:
            # Select target elites for local perturbations
            scored_obs = sorted(
                obs_recs,
                key=lambda r: (
                    0
                    if (
                        r.mean_con
                        + 2.05 * math.sqrt(max(r.ssq_con / max(r.n_reps - 1, 1), 1e-8))
                    )
                    <= 0.01
                    else 1,
                    r.mean_obj
                    if (
                        r.mean_con
                        + 2.05 * math.sqrt(max(r.ssq_con / max(r.n_reps - 1, 1), 1e-8))
                    )
                    <= 0.01
                    else r.mean_con,
                ),
            )
            elites = [r.x_norm for r in scored_obs[: min(4, len(scored_obs))]]

            if has_Q:
                # Contextual Q(.|C) supplies 40% of learning slots (conditioned on R^(k) if has_R)
                # + 60% local multi-scale perturbations around target elites (projected to R^(k) if has_R)
                n_q_draw = max(16, (n_learn_pool * 2) // 5)
                n_q_draw = min(n_q_draw, n_learn_pool)
                assert generator is not None
                q_pols, sem, g_sec, p_sec, acc_r = _draw_from_generator_policies(
                    problem,
                    ctx,
                    generator,
                    n_q_draw,
                    rng_search,
                    cut_domain=cur_dom if has_R else None,
                )
                cands.extend(q_pols)
                _bump_sem(sem)
                proposal_gen_sec += g_sec
                projection_sec += p_sec
                last_rejection_acc_ratio = acc_r

                n_loc = n_learn_pool - len(q_pols)
                for idx in range(n_loc):
                    parent = elites[0] if (idx % 2 == 0) else elites[(idx // 2) % len(elites)]
                    radius = (0.025, 0.06, 0.12)[idx % 3]
                    delta = sample_smooth_dct_delta(
                        rng_search, d, radius=radius, k_modes=12, num_channels=n_ch
                    )
                    child = np.clip(parent + delta, 0.0, 1.0)
                    if has_R and cur_dom is not None and cur_dom.geometry != CutGeometry.FULL_DOMAIN:
                        child, ps = _project_policy_to_cut_domain(
                            problem, child, cur_dom, k_modes=k_modes
                        )
                        projection_sec += ps
                    cands.append(child)
            else:
                # Arm 4 (`Paper1-Backend + R(C)`): R(C) box draws (35%) + R(C)-projected local search (65%)
                assert cur_dom is not None
                if cur_dom.geometry != CutGeometry.FULL_DOMAIN:
                    n_r_draw = max(12, n_learn_pool // 3)
                    n_r_draw = min(n_r_draw, n_learn_pool)
                    r_pols, sem, g_sec = _draw_from_cut_domain_policies(
                        problem, cur_dom, n_r_draw, rng_search
                    )
                    cands.extend(r_pols)
                    _bump_sem(sem)
                    proposal_gen_sec += g_sec

                    n_loc = n_learn_pool - len(r_pols)
                    for idx in range(n_loc):
                        parent = elites[0] if (idx % 2 == 0) else elites[(idx // 2) % len(elites)]
                        radius = (0.025, 0.06, 0.12)[idx % 3]
                        delta = sample_smooth_dct_delta(
                            rng_search, d, radius=radius, k_modes=12, num_channels=n_ch
                        )
                        child = np.clip(parent + delta, 0.0, 1.0)
                        child, ps = _project_policy_to_cut_domain(
                            problem, child, cur_dom, k_modes=k_modes
                        )
                        projection_sec += ps
                        cands.append(child)
                else:
                    # FullDomain fallback: match Paper 1's own adaptive pool cleanly!
                    enable_tpl = bool(
                        prior is not None
                        and prior.is_fitted
                        and not getattr(model, "is_source_released_", False)
                    )
                    p1_cands, _ = generate_dynamic_candidate_pool(
                        problem,
                        model,
                        prior,
                        rng_search,
                        pool_size=len(cands) + n_learn_pool,
                        enable_source_templates=enable_tpl,
                    )
                    cands.extend(p1_cands[len(obs_recs) : len(obs_recs) + n_learn_pool])
                    _bump_sem(SamplingSemantics.BOX_UNIFORM.value)

        # Fill protected B_0 full-domain exploratory slots (never pruned by R(C)!)
        while len(cands) < int(pool_size):
            if len(cands) % 3 == 0:
                delta = sample_smooth_dct_delta(
                    rng_search, d, radius=0.22, k_modes=12, num_channels=n_ch
                )
                cands.append(np.clip(anchor + delta, 0.0, 1.0))
            elif len(cands) % 3 == 1:
                prof = rng_search.normal(0.0, 0.25 / np.arange(1, 13), size=12)
                cands.append(dct_profile_to_policy(prof, d, num_channels=n_ch))
            else:
                parent = obs_recs[int(rng_search.integers(0, len(obs_recs)))].x_norm
                delta = sample_smooth_dct_delta(
                    rng_search, d, radius=0.10, k_modes=12, num_channels=n_ch
                )
                cands.append(np.clip(parent + delta, 0.0, 1.0))

        cands = cands[: int(pool_size)]

        # Compute public nominal exposures (cached for observed points)
        obs_exp_map = {model._policy_key(r.x_norm): r.exposure for r in obs_recs}
        exps = [
            obs_exp_map[model._policy_key(x)]
            if model._policy_key(x) in obs_exp_map
            else problem.nominal_exposure(x)
            for x in cands
        ]

        # Score candidate pool with FROZEN Paper 1 `score_gate_power_vkg` (matched Model B!)
        pred = model.predict_joint(cands, exps)
        sq_ref_step = (
            0.5 * float(sq_est_obj) + 0.5 * float(pred.mean_obj[0])
            if (sq_est_obj is not None and len(pred.mean_obj) > 0)
            else sq_est_obj
        )
        scores = score_gate_power_vkg(
            pred,
            alpha=problem.alpha,
            batch_reps=batch_reps,
            status_quo_obj=sq_ref_step,
            common_target_screen=False,
        )
        chosen_idx = int(np.argmax(scores))
        x_next = cands[chosen_idx]
        if model._policy_key(x_next) in model._records_by_key:
            n_rep_queries += 1
        samp = problem.simulate_replications(x_next, batch_reps, rng_search, split="search")
        rec = SufficientStatsRecord.from_samples(x_next, samp, exps[chosen_idx])
        model.observe(rec)

    # ---- Shared Terminal 3-Slot Cascade Certification (`verify_and_deploy_shortlist`) ----
    eval_recs = model.unique_records
    term_cands = [r.x_norm.copy() for r in eval_recs]
    term_exps = [r.exposure for r in eval_recs]
    term_pred = model.predict_joint(term_cands, term_exps)
    sq_ref_term = (
        0.5 * float(sq_est_obj) + 0.5 * float(term_pred.mean_obj[0])
        if (sq_est_obj is not None and len(term_pred.mean_obj) > 0)
        else sq_est_obj
    )
    shortlist = build_feasible_aware_shortlist(
        candidate_pool=term_cands,
        mean_obj=term_pred.mean_obj,
        mean_con=term_pred.mean_con,
        std_con=term_pred.std_con,
        ucb_aleat_var_con=term_pred.ucb_aleatoric_var_con,
        r_perp_con=term_pred.r_perp_con,
        initial_records=eval_recs,
        alpha=problem.alpha,
        nomination_mode="binomial_gate_power",
        reference_obj=sq_ref_term,
        familywise_delta=float(delta_verify),
    )
    receipt = verify_and_deploy_shortlist(
        problem,
        shortlist,
        seed=verif_seed,
        familywise_delta=float(delta_verify),
        gate_mode="exact_binomial",
    )
    wall_sec = time.perf_counter() - t0
    search_used = int(problem.search_calls - calls_start)

    # Clean up online adapter state so generator remains pristine for any subsequent call
    if generator is not None and hasattr(generator, "reset_online"):
        generator.reset_online(ctx.instance_id)

    final_domain = tracker.current_domain if tracker is not None else None
    q_hat_final = float(tracker.current_q_hat) if tracker is not None else None
    exp_count = int(tracker.expansion_count) if tracker is not None else 0

    return _finalize_and_audit_result(
        problem=problem,
        arm_name=arm_name,
        generator_name=generator_name,
        fairness_view=fairness_view,
        m_src=m_src,
        m_trn=m_trn,
        m_cal=m_cal,
        slice_name=slice_name,
        task_hash=pub_hash,
        seed=seed,
        n0_init=n0_init,
        n_online_steps=n_online_steps,
        batch_reps=batch_reps,
        search_calls_used=search_used,
        verification_calls_used=int(receipt.verification_calls_used),
        wall_time_sec=float(wall_sec),
        receipt=receipt,
        anchor_audit=anchor_audit,
        n_audit_eval=n_audit_eval,
        delta_cut=delta_cut,
        delta_verify=delta_verify,
        initial_domain=initial_domain,
        final_domain=final_domain,
        q_hat_initial=float(q_hat_init) if (has_R and q_hat_init is not None) else None,
        q_hat_final=q_hat_final,
        sampling_semantics_counts=sampling_semantics_counts,
        posterior_beta_con=float(model.beta_con_),
        posterior_sure_lambda_con=float(model.sure_lambda_con_),
        posterior_source_released=bool(model.is_source_released_),
        n_unique_policies_evaluated=len(model.unique_records),
        n_replication_queries=int(n_rep_queries),
        online_update_count=int(online_update_count),
        expansion_count=exp_count,
        post_update_shifts=post_update_shifts,
        expansion_reasons=expansion_reasons,
        proposal_generation_sec=float(proposal_gen_sec),
        projection_sec=float(projection_sec),
        online_update_sec=float(online_update_sec),
        k_modes=k_modes,
    )


def _finalize_and_audit_result(
    *,
    problem: Any,
    arm_name: str,
    generator_name: Optional[str],
    fairness_view: str,
    m_src: int,
    m_trn: int,
    m_cal: int,
    slice_name: str,
    task_hash: str,
    seed: int,
    n0_init: int,
    n_online_steps: int,
    batch_reps: int,
    search_calls_used: int,
    verification_calls_used: int,
    wall_time_sec: float,
    receipt: Any,
    anchor_audit: Dict[str, Any],
    n_audit_eval: int,
    delta_cut: float,
    delta_verify: float,
    initial_domain: Optional[CutDomain],
    final_domain: Optional[CutDomain],
    q_hat_initial: Optional[float],
    q_hat_final: Optional[float],
    sampling_semantics_counts: Dict[str, int],
    posterior_beta_con: float,
    posterior_sure_lambda_con: float,
    posterior_source_released: bool,
    n_unique_policies_evaluated: int,
    n_replication_queries: int,
    online_update_count: int,
    expansion_count: int,
    post_update_shifts: List[float],
    expansion_reasons: List[str],
    proposal_generation_sec: float,
    projection_sec: float,
    online_update_sec: float,
    k_modes: int,
) -> TrackBArmRunResult:
    """Run independent post-hoc Monte Carlo audit and assemble strict 4-state contract result."""
    audit_seed_base = 700_000 + int(seed) * 17
    prim_aud = problem.audit_ground_truth(
        receipt.primary_policy,
        n_eval=int(n_audit_eval),
        seed=audit_seed_base,
        split="audit",
    )

    anc_obj = float(anchor_audit["mc_objective_mean"])
    if receipt.certified and receipt.deployed_policy is not None:
        dep_aud = problem.audit_ground_truth(
            receipt.deployed_policy,
            n_eval=int(n_audit_eval),
            seed=audit_seed_base + 1,
            split="audit",
        )
        dep_obj = float(dep_aud["mc_objective_mean"])
        dep_vp = float(dep_aud["mc_violation_prob"])
        dep_lo = float(dep_aud["mc_viol_ci95_lo"])
        dep_hi = float(dep_aud["mc_viol_ci95_hi"])
        dep_feas = bool(dep_aud["is_truly_feasible"])
        dep_cls = str(dep_aud["safety_audit_class"])
        ver_decision = VerificationDecision.VERIFIED_FEASIBLE.value
        dep_outcome = DeploymentOutcome.DEPLOY_CERTIFIED.value
        realized_obj = dep_obj
        cert_saving = anc_obj - dep_obj
        false_cert = bool(not dep_feas)
    else:
        # Strict 4-state contract: NOT_CERTIFIED is NEVER turned into PROVEN_INFEASIBLE!
        dep_obj = None
        dep_vp = None
        dep_lo = None
        dep_hi = None
        dep_feas = None
        dep_cls = None
        ver_decision = VerificationDecision.NOT_CERTIFIED.value
        dep_outcome = DeploymentOutcome.ABSTAIN.value
        realized_obj = anc_obj
        cert_saving = 0.0
        false_cert = False

    init_lvr = (
        float(initial_domain.log_volume_and_fixing()["log_volume_ratio"])
        if initial_domain is not None
        else None
    )
    final_lvr = (
        float(final_domain.log_volume_and_fixing()["log_volume_ratio"])
        if final_domain is not None
        else None
    )

    dep_in_init: Optional[bool] = None
    dep_in_final: Optional[bool] = None
    prim_in_init: Optional[bool] = None
    prim_in_final: Optional[bool] = None
    if initial_domain is not None:
        z_prim = encode_policy_dct_residual(problem, receipt.primary_policy, k_modes=k_modes)
        prim_in_init = bool(initial_domain.contains(z_prim))
        if final_domain is not None:
            prim_in_final = bool(final_domain.contains(z_prim))
        if receipt.deployed_policy is not None:
            z_dep = encode_policy_dct_residual(problem, receipt.deployed_policy, k_modes=k_modes)
            dep_in_init = bool(initial_domain.contains(z_dep))
            if final_domain is not None:
                dep_in_final = bool(final_domain.contains(z_dep))

    return TrackBArmRunResult(
        arm_name=str(arm_name),
        generator_name=generator_name,
        fairness_view=str(fairness_view),
        m_src=int(m_src),
        m_trn=int(m_trn),
        m_cal=int(m_cal),
        slice_name=str(slice_name),
        task_id=str(problem.task_id),
        task_hash=str(task_hash),
        seed=int(seed),
        n0_init=int(n0_init),
        n_online_steps=int(n_online_steps),
        batch_reps=int(batch_reps),
        search_calls_used=int(search_calls_used),
        verification_calls_used=int(verification_calls_used),
        total_target_calls=int(search_calls_used + verification_calls_used),
        wall_time_sec=float(wall_time_sec),
        certified=bool(receipt.certified),
        decision_state=str(receipt.decision_state),
        verification_decision=ver_decision,
        deployment_outcome=dep_outcome,
        selected_role=str(receipt.selected_role),
        selected_slot=receipt.selected_slot,
        anchor_audit_obj=anc_obj,
        anchor_audit_viol_prob=float(anchor_audit["mc_violation_prob"]),
        anchor_audit_viol_ci95_lo=float(anchor_audit["mc_viol_ci95_lo"]),
        anchor_audit_viol_ci95_hi=float(anchor_audit["mc_viol_ci95_hi"]),
        deployed_audit_obj=dep_obj,
        deployed_audit_viol_prob=dep_vp,
        deployed_audit_viol_ci95_lo=dep_lo,
        deployed_audit_viol_ci95_hi=dep_hi,
        deployed_is_truly_feasible=dep_feas,
        deployed_safety_class=dep_cls,
        primary_audit_obj=float(prim_aud["mc_objective_mean"]),
        primary_audit_viol_prob=float(prim_aud["mc_violation_prob"]),
        realized_obj=float(realized_obj),
        certified_cost_saving_vs_anchor=float(cert_saving),
        false_certification=bool(false_cert),
        delta_cut=float(delta_cut),
        delta_verify=float(delta_verify),
        q_hat_initial=q_hat_initial,
        q_hat_final=q_hat_final,
        initial_log_volume_ratio=init_lvr,
        final_log_volume_ratio=final_lvr,
        sampling_semantics_counts=dict(sampling_semantics_counts),
        posterior_beta_con=float(posterior_beta_con),
        posterior_sure_lambda_con=float(posterior_sure_lambda_con),
        posterior_source_released=bool(posterior_source_released),
        n_unique_policies_evaluated=int(n_unique_policies_evaluated),
        n_replication_queries=int(n_replication_queries),
        online_update_count=int(online_update_count),
        expansion_count=int(expansion_count),
        post_update_proposal_shift_mean=(
            float(np.mean(post_update_shifts)) if post_update_shifts else 0.0
        ),
        post_update_proposal_shift_max=(
            float(np.max(post_update_shifts)) if post_update_shifts else 0.0
        ),
        expansion_reasons=list(expansion_reasons),
        proposal_generation_sec=float(proposal_generation_sec),
        projection_sec=float(projection_sec),
        online_update_sec=float(online_update_sec),
        deployed_policy_in_initial_R=dep_in_init,
        deployed_policy_in_final_R=dep_in_final,
        primary_policy_in_initial_R=prim_in_init,
        primary_policy_in_final_R=prim_in_final,
    )


def json_safe_value(v: Any) -> Any:
    """Convert floats/numpy scalars into strict RFC-8259 JSON (no NaN/Inf literals)."""
    if isinstance(v, (np.floating, float)):
        fv = float(v)
        if math.isnan(fv):
            return None
        if math.isinf(fv):
            return "inf" if fv > 0 else "-inf"
        return fv
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return [json_safe_value(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {str(k): json_safe_value(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe_value(x) for x in v]
    return v
