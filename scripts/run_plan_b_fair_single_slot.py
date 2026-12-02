#!/usr/bin/env python3
"""Experiment B1 — Fair Single-Slot Control Suite across all 86 tasks (172 streams).

Eliminates single-slot nomination asymmetry across the sealed four-domain panel
(`v2_or_eckg_sure_confirm_v1` + `v2_or_metaprior_opsd_confirm_v1` `GP-FTA-ECKG`)
without modifying `SC-OLH-KG/v2_or` or any existing `paper_artifacts/*` directory:

- Arm B1a (`Frozen-F_N Fair Single-Slot Re-Nomination Replay`, 172 streams x {K=253, K=260}):
  Reconstructs each stream's `GP-FTA-ECKG` terminal evaluated set `D_N` and posterior
  `F_N` (verifying archive-checked deterministic reconstruction of primary nominee, shortlist,
  and sufficient statistics), re-nominates
  a true single-slot primary under `(K=253, k*=6, delta=0.05)` and `(K=260, k*=7, delta=0.05)`
  via `_safeguarded_single_slot_nominator` (`a_0 >= 0.55` against status-quo reference `j_ref`,
  with NO `J_1` backup discounting), verifies on the exact coupled `split="verification"` stream,
  and audits certified deployments on exact paired `audit_seed`s.

- Arm B1b (`Thresholded Closed-Loop Co-Designed Single-Slot KG`, 344 cells = 172 streams x {K=253, K=260}):
  Identical closed-loop protocol to `scripts/run_codesigned_single_slot_equal_budget.py`
  EXCEPT replacing unthresholded `_codesigned_single_slot_nominator` with
  `_safeguarded_single_slot_nominator` (`a_0 >= 0.55` safeguarded single-slot rule),
  enforcing strict `b1b_search -> b1b_verify -> b1b_audit` barriers.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

# Force 1 thread per worker BEFORE importing NumPy / SciPy.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
from dataclasses import asdict
import fcntl
from functools import lru_cache, partial
import hashlib
import json
import math
from pathlib import Path
import pickle
import tempfile
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.stats import binom, t as student_t

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT / "SC-OLH-KG"
if not SC.is_dir():
    SC = ROOT
if str(SC) not in sys.path:
    sys.path.insert(0, str(SC))

ART = SC / "paper_artifacts"
OUT = ART / "v2_or_plan_b_fair_single_slot_v1"

SEALED_V2_OR_SHA256 = "fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b"
SEALED_GIT_HEAD_V2_OR_SHA256 = "278f6f6669ae44feccf35a6a12a815e1bd976f8c5cf80b614b500de4237e09e3"
SEALED_CAMPAIGN_MANIFEST_SHA256 = {
    "v2_or_eckg_sure_confirm_v1": "249842acb4e0a34a1c671123dc83d02e526c409e5f4bda3bd27d625a97a5037b",
    "v2_or_metaprior_opsd_confirm_v1": "5e08ec244f983164b822eeb0d879dfe22e92f8f52822f8e673f43c11abba3496",
}
CAMPAIGNS = ("v2_or_eckg_sure_confirm_v1", "v2_or_metaprior_opsd_confirm_v1")
FAMILIES = (
    "Inventory_CrossHorizon",
    "Queueing_CrossHorizon",
    "OPSD_EuroGrid",
    "Traffic_Ingolstadt",
)
B1A_ARMS = (
    ("B1a-FairFrozen-K253", 253, 6),
    ("B1a-FairFrozen-K260", 260, 7),
)
B1B_ARMS = (
    ("B1b-FairCoDesigned-K253", 253, 6),
    ("B1b-FairCoDesigned-K260", 260, 7),
)
PRIOR_CODESIGNED_ARM_BY_K = {
    253: "CoDesigned-SingleSlotKG-K253",
    260: "CoDesigned-SingleSlotKG-K260",
}

ALPHA = 0.05
DELTA = 0.05
OLD_K = 112
COUPLED_MAX_K = 260
COUPLED_EXT_PREFIX = COUPLED_MAX_K - OLD_K  # 148 draws (positions 113..260)
REPLAY_MAX_K = 386
REPLAY_EXT_BLOCK_K = REPLAY_MAX_K - OLD_K  # 274 draws (preserves vectorized simulator RNG layout)
EXT_SEED_TAG = 20261122

STAGES = (
    "b1a_search",
    "b1a_verify",
    "b1a_audit",
    "b1b_search",
    "b1b_verify",
    "b1b_audit",
    "reduce",
)
STAGE_PREREQ = {
    "b1a_verify": "b1a_search",
    "b1a_audit": "b1a_verify",
    "b1b_verify": "b1b_search",
    "b1b_audit": "b1b_verify",
}
PRE_AUDIT_KEYS = frozenset({
    "campaign", "family", "target_task_idx", "task_id", "rep_seed", "seed", "verif_seed",
    "arm", "K", "k_star", "cell_id",
})
_VALIDATED_STAGE_SEALS: dict[Path, dict[str, Any]] = {}
_VALIDATED_STAGE_CELLS: dict[Path, dict[int, tuple[dict[str, Any], str]]] = {}


def _pin_single_thread_env() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_output_path(path: Path) -> Path:
    root = OUT.resolve()
    resolved = path.resolve()
    if root != OUT.parent.resolve() / OUT.name or resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"Output path must be inside {OUT}: {path}")
    return resolved


def save_json(path: Path, payload: Any) -> None:
    path = _require_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _require_output_path(path.with_suffix(f".{os.getpid()}.{time.time_ns()}.tmp"))
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify_v2_or_sealed_sha(*, _selftest: bool = False) -> str:
    import subprocess
    from v2_or.dispatch.campaign_runner import compute_v2_or_code_sha256

    sha = compute_v2_or_code_sha256()
    if _selftest and sha == SEALED_GIT_HEAD_V2_OR_SHA256:
        print(f"B1 selftest is using local worktree v2_or SHA-256 {sha}")
    elif sha != SEALED_V2_OR_SHA256:
        raise RuntimeError(
            f"v2_or sealed execution SHA violated: expected {SEALED_V2_OR_SHA256}, got {sha}"
        )
    for camp in CAMPAIGNS:
        man_sha = _load_manifest(camp).get("sealed_execution_code_sha256")
        if man_sha != SEALED_V2_OR_SHA256:
            raise RuntimeError(f"Manifest {camp} sealed SHA mismatch: {man_sha} != {SEALED_V2_OR_SHA256}")
    if (ROOT / ".git").exists():
        dirty = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--", "SC-OLH-KG/v2_or"],
            text=True,
        ).strip()
        if dirty:
            raise RuntimeError(f"SC-OLH-KG/v2_or has uncommitted changes:\n{dirty}")
    return sha


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip()
    if s in {"True", "true", "1"}:
        return True
    if s in {"False", "false", "0", ""}:
        return False
    raise ValueError(f"Cannot parse boolean from {val!r}")


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() == "none":
        return None
    return float(s)


class _FreezeSearch(Exception):
    pass


def _safeguarded_single_slot_nominate_with_diag(
    K: int,
    *,
    candidate_pool,
    mean_obj,
    mean_con,
    std_con,
    ucb_aleat_var_con,
    r_perp_con,
    initial_records=(),
    alpha: float = 0.05,
    epistemic_beta: float = 1.28,
    nomination_mode: str = "binomial_gate_power",
    reference_obj: float | None = None,
    slot_budgets: tuple[int, int, int] = (112, 128, 140),
    familywise_delta: float = 0.05,
) -> tuple[list[tuple[str, np.ndarray]], dict[str, Any]]:
    """Safeguarded single-slot nominee mirroring lines 380-395 of `gated_verifier_v2.py`."""
    del initial_records, epistemic_beta, nomination_mode, slot_budgets
    from v2_or.verification.gated_verifier_v2 import posterior_binomial_gate_power

    mf = np.asarray(mean_obj, dtype=float).reshape(-1)
    mg = np.asarray(mean_con, dtype=float).reshape(-1)
    sg = np.asarray(std_con, dtype=float).reshape(-1)
    uv = np.maximum(np.asarray(ucb_aleat_var_con, dtype=float).reshape(-1), 1e-8)
    rp = np.maximum(np.asarray(r_perp_con, dtype=float).reshape(-1), 0.0)
    spread_f = max(float(np.std(mf)), 1e-8)
    ptp_f = max(float(np.ptp(mf)), spread_f)
    eps_f = 1e-4 * spread_f

    j_ref = (
        max(float(reference_obj), float(np.min(mf)) + 0.20 * spread_f)
        if (reference_obj is not None and np.isfinite(reference_obj))
        else float(np.quantile(mf, 0.85) + 0.25 * spread_f)
    )
    a0 = posterior_binomial_gate_power(
        mg,
        sg,
        uv,
        n_samples=int(K),
        alpha=float(alpha),
        delta_slot=float(familywise_delta),
        r_perp_con=rp,
    )

    high_pow = np.where(a0 >= 0.55)[0]
    if high_pow.size > 0:
        pos_saving = np.where(mf[high_pow] < j_ref - eps_f)[0]
        if pos_saving.size > 0:
            sub_hp = high_pow[pos_saving]
            net_util = (j_ref - mf[sub_hp]) * a0[sub_hp]
            primary_i = int(sub_hp[np.argmax(net_util)])
            branch = "high_pow_pos_saving"
        else:
            primary_i = int(high_pow[np.argmin(mf[high_pow])])
            branch = "high_pow_min_obj"
    elif float(np.max(a0)) >= 0.10:
        j_hi = max(j_ref, float(np.quantile(mf, 0.85)) + 0.25 * spread_f)
        net_util = np.maximum(j_hi - mf, 0.0) * a0
        if float(np.max(net_util)) > 0.0:
            primary_i = int(np.argmax(net_util))
            branch = "mid_pow_j_hi_util"
        else:
            primary_i = int(np.argmax(a0))
            branch = "mid_pow_max_a0"
    else:
        primary_i = int(np.argmax(a0 - 0.02 * (mf - float(np.min(mf))) / ptp_f))
        branch = "low_pow_penalized_a0"

    shortlist = [("posterior_primary", np.asarray(candidate_pool[primary_i], dtype=float).copy())]
    diag = {
        "primary_idx": int(primary_i),
        "a0_vec": a0,
        "a0_primary": float(a0[primary_i]),
        "mf_primary": float(mf[primary_i]),
        "j_ref": float(j_ref),
        "high_pow_count": int(high_pow.size),
        "branch": branch,
    }
    return shortlist, diag


def _safeguarded_single_slot_nominator(
    K: int,
    *,
    candidate_pool,
    mean_obj,
    mean_con,
    std_con,
    ucb_aleat_var_con,
    r_perp_con,
    initial_records=(),
    alpha: float = 0.05,
    epistemic_beta: float = 1.28,
    nomination_mode: str = "binomial_gate_power",
    reference_obj: float | None = None,
    slot_budgets: tuple[int, int, int] = (112, 128, 140),
    familywise_delta: float = 0.05,
) -> list[tuple[str, np.ndarray]]:
    """Safeguarded single-slot primary nominator (`a_0 >= 0.55` against `j_ref`, no `J_1` discount)."""
    shortlist, _ = _safeguarded_single_slot_nominate_with_diag(
        K,
        candidate_pool=candidate_pool,
        mean_obj=mean_obj,
        mean_con=mean_con,
        std_con=std_con,
        ucb_aleat_var_con=ucb_aleat_var_con,
        r_perp_con=r_perp_con,
        initial_records=initial_records,
        alpha=alpha,
        epistemic_beta=epistemic_beta,
        nomination_mode=nomination_mode,
        reference_obj=reference_obj,
        slot_budgets=slot_budgets,
        familywise_delta=familywise_delta,
    )
    return shortlist


def _unthresholded_codesigned_nominate_with_diag(
    K: int,
    *,
    candidate_pool,
    mean_obj,
    mean_con,
    std_con,
    ucb_aleat_var_con,
    r_perp_con,
    alpha: float = 0.05,
    reference_obj: float | None = None,
    familywise_delta: float = 0.05,
) -> dict[str, Any]:
    """Diagnostic mirror of prior unthresholded `_codesigned_single_slot_nominator`."""
    from v2_or.verification.gated_verifier_v2 import posterior_binomial_gate_power

    mf = np.asarray(mean_obj, dtype=float).reshape(-1)
    mg = np.asarray(mean_con, dtype=float).reshape(-1)
    sg = np.asarray(std_con, dtype=float).reshape(-1)
    uv = np.maximum(np.asarray(ucb_aleat_var_con, dtype=float).reshape(-1), 1e-8)
    rp = np.maximum(np.asarray(r_perp_con, dtype=float).reshape(-1), 0.0)
    spread_f = max(float(np.std(mf)), 1e-8)
    j_ref = (
        max(float(reference_obj), float(np.min(mf)) + 0.20 * spread_f)
        if (reference_obj is not None and np.isfinite(reference_obj))
        else float(np.quantile(mf, 0.85) + 0.25 * spread_f)
    )
    a0 = posterior_binomial_gate_power(
        mg,
        sg,
        uv,
        n_samples=int(K),
        alpha=float(alpha),
        delta_slot=float(familywise_delta),
        r_perp_con=rp,
    )
    gains = a0 * np.maximum(j_ref - mf, 0.0)
    best_idx = int(np.argmax(gains)) if float(np.max(gains)) > 0.0 else int(np.argmax(a0))
    return {
        "primary_idx": best_idx,
        "policy": np.asarray(candidate_pool[best_idx], dtype=float).copy(),
        "a0_primary": float(a0[best_idx]),
        "mf_primary": float(mf[best_idx]),
    }


@lru_cache(maxsize=8)
def _cached_prior(family: str):
    p = ART / "v2_or_u3_confirm_v1/source_bundles" / family / "prior_default.pkl"
    with p.open("rb") as fh:
        return pickle.load(fh)


def load_prior(family: str):
    return copy.deepcopy(_cached_prior(family))


@lru_cache(maxsize=4)
def _load_manifest(campaign: str) -> dict[str, Any]:
    return read_json(ART / campaign / "sealed_manifest.json")


def build_target_problem(campaign: str, family: str, target_task_idx: int):
    """Instantiate a fresh target problem instance with zero shared mutable state."""
    from v2_or.dispatch.campaign_runner import build_family_tasks

    spec = next(f for f in _load_manifest(campaign)["families"] if f["name"] == family)
    if spec["kind"] == "opsd":
        cfg = spec["target_config"]
        spec = dict(
            spec,
            target_config=dict(
                cfg,
                markets=[cfg["markets"][target_task_idx]],
                horizons=[cfg["horizons"][target_task_idx % len(cfg["horizons"])]],
            ),
        )
        return build_family_tasks(spec, "target")[0]
    return build_family_tasks(spec, "target")[target_task_idx]


@lru_cache(maxsize=1)
def _load_reference_tables() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[tuple[str, int, int, int], dict[str, Any]],
]:
    slot0_by_job: dict[str, dict[str, Any]] = {}
    for camp in CAMPAIGNS:
        cert_csv = ART / camp / "per_slot_certificates.csv"
        with cert_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row["method_name"] != "GP-FTA-ECKG" or int(row["slot_index"]) != 0:
                    continue
                if camp == CAMPAIGNS[1] and row["family"] != "OPSD_EuroGrid":
                    continue
                slot0_by_job[row["job_id"]] = {
                    "slot0_certified": _parse_bool(row["certified"]),
                    "slot0_observed_violations": int(row["observed_violations"]),
                    "slot0_sample_mean_obj": float(row["sample_mean_obj"]),
                    "slot0_sample_mean_con": float(row["sample_mean_con"]),
                }

    eb_csv = ART / "equal_budget_single_slot_replay/paired_equal_budget_rows.csv"
    eb_by_job: dict[str, dict[str, Any]] = {}
    with eb_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            pos = [int(x) for x in row["positions386"].split()] if row["positions386"].strip() else []
            eb_by_job[row["job_id"]] = {
                "count112": int(row["count112"]),
                "count386": int(row["count386"]),
                "positions386": pos,
                "positions260": [p for p in pos if p <= 260],
                "count253": sum(p <= 253 for p in pos),
                "count260": sum(p <= 260 for p in pos),
                "pass253": sum(p <= 253 for p in pos) <= 6,
                "pass260": sum(p <= 260 for p in pos) <= 7,
                "anchor_loss": float(row["anchor_loss"]),
                "anchor_risk": float(row["anchor_risk"]),
                "primary_loss": float(row["primary_loss"]),
                "primary_risk": float(row["primary_risk"]),
                "primary_audit_class": row["primary_audit_class"],
                "cascade_pass": bool(int(row["cascade_pass"])),
                "cascade_slot": None if row["cascade_slot"] == "" else int(row["cascade_slot"]),
                "cascade_verif_calls": int(row["cascade_verif_calls"]),
                "cascade_loss": float(row["cascade_loss"]),
                "cascade_risk": _opt_float(row["cascade_risk"]),
                "cascade_audit_class": row["cascade_audit_class"],
            }

    cd_csv = ART / "codesigned_single_slot_equal_budget/paired_codesigned_rows.csv"
    cd_by_key: dict[tuple[str, int, int, int], dict[str, Any]] = {}
    with cd_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["family"], int(row["target_task_idx"]), int(row["rep_seed"]), int(row["K"]))
            cd_by_key[key] = {
                "arm": row["arm"],
                "K": int(row["K"]),
                "k_star": int(row["k_star"]),
                "total_calls": int(row["total_calls"]),
                "observed_violations": int(row["observed_violations"]),
                "certified": _parse_bool(row["certified"]),
                "status_quo_loss": float(row["status_quo_loss"]),
                "deployed_mc_viol_prob": _opt_float(row["deployed_mc_viol_prob"]),
                "safety_audit_class": row["safety_audit_class"],
                "verif_law_viol_prob": _opt_float(row["verif_law_viol_prob"]),
            }

    if len(slot0_by_job) != 172 or len(eb_by_job) != 172 or len(cd_by_key) != 344:
        raise ValueError(
            f"Unexpected reference table sizes: slot0={len(slot0_by_job)}, eb={len(eb_by_job)}, cd={len(cd_by_key)}"
        )
    return slot0_by_job, eb_by_job, cd_by_key


def _build_pre_audit_streams() -> list[dict[str, Any]]:
    """Derive stream identities from the sealed manifests and public task configuration."""
    from v2_or.dispatch.campaign_runner import build_family_tasks

    streams: list[dict[str, Any]] = []
    for camp in CAMPAIGNS:
        for family in _load_manifest(camp)["families"]:
            name = family["name"]
            if camp == CAMPAIGNS[1] and name != "OPSD_EuroGrid":
                continue
            cfg = family["target_config"]
            if family["kind"] == "opsd":
                # The Grid task ID needs only the public configuration, without opening the trajectory dataset.
                horizons = cfg["horizons"]
                task_ids = [f"opsd_{market}_d{horizons[i % len(horizons)]}" for i, market in enumerate(cfg["markets"])]
            else:
                task_ids = [task.task_id for task in build_family_tasks(family, "target")]
            seeds = [int(seed) for seed in family["target_eval_seeds"]]
            if len(seeds) != 2 or len(set(seeds)) != 2:
                raise ValueError(f"Expected two distinct replication seeds for {camp}/{name}")
            for idx, task_id in enumerate(task_ids):
                for rep_seed in seeds:
                    seed = rep_seed + 10_007 * idx
                    streams.append({
                        "campaign": camp, "family": name, "target_task_idx": idx, "task_id": task_id,
                        "rep_seed": rep_seed, "seed": seed, "verif_seed": seed + 200_007,
                        "cell_id": f"sv_{name}_N60_t{idx:02d}_s{rep_seed}_GP-FTA-ECKG",
                    })

    streams.sort(key=lambda r: (r["family"], r["target_task_idx"], r["rep_seed"]))
    if len(streams) != 172:
        raise ValueError(f"Expected 172 base streams, got {len(streams)}")
    return streams


def build_b1a_roster(*, include_audit: bool = False) -> list[dict[str, Any]]:
    """Build the frozen roster, with truth comparators attached only for audit and reduction."""
    pre_audit = _build_pre_audit_streams()
    if not include_audit:
        return pre_audit

    slot0_by_job, eb_by_job, cd_by_key = _load_reference_tables()
    base_streams: list[dict[str, Any]] = []

    for camp in CAMPAIGNS:
        ledger_path = ART / camp / "per_run_ledger.csv"
        manifest = _load_manifest(camp)
        fam_map = {f["name"]: f for f in manifest["families"]}
        with ledger_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row["method_name"] != "GP-FTA-ECKG":
                    continue
                if camp == CAMPAIGNS[1] and row["family"] != "OPSD_EuroGrid":
                    continue
                job_id = row["job_id"]
                fam = row["family"]
                fspec = fam_map[fam]
                t_idx = int(row["target_task_idx"])
                rep_seed = int(row["rep_seed"])
                cell_seed = int(row["seed"])
                verif_seed = int(row["verif_seed"])
                audit_seed = int(row["audit_seed"])
                assert cell_seed == rep_seed + 10_007 * t_idx, f"Seed mismatch for {job_id}"
                assert verif_seed == cell_seed + 200_007, f"Verif seed mismatch for {job_id}"
                assert audit_seed == int(fspec.get("audit_seed_base", 20261116)) + 997 * t_idx

                s0 = slot0_by_job[job_id]
                eb = eb_by_job[job_id]
                assert s0["slot0_observed_violations"] == eb["count112"]
                assert s0["slot0_certified"] == (eb["count112"] <= 1)

                casc_cert = _parse_bool(row["certified"])
                casc_loss = float(row["status_quo_loss"])
                casc_calls = int(row["total_target_calls"])
                casc_viol = _opt_float(row["deployed_mc_viol_prob"])
                casc_class = row.get("safety_audit_class", "")
                casc_vlaw = _opt_float(row.get("verif_law_mc_viol_prob"))
                casc_slot = None if row["selected_slot"] == "" else int(row["selected_slot"])
                assert casc_cert == eb["cascade_pass"]
                assert abs(casc_loss - eb["cascade_loss"]) < 1e-12

                # Unguarded cascade U: stops immediately at 112 verif calls (248 total) whenever Slot 0 passes;
                # otherwise executes the identical Slot 1 -> Slot 2 fallback sequence as guarded cascade G.
                if s0["slot0_certified"]:
                    u_cert = True
                    u_loss = float(eb["primary_loss"])
                    u_calls = 136 + OLD_K
                    u_viol: float | None = float(eb["primary_risk"])
                    u_class = str(eb["primary_audit_class"])
                else:
                    u_cert = casc_cert
                    u_loss = casc_loss
                    u_calls = casc_calls
                    u_viol = casc_viol
                    u_class = casc_class

                mech = json.loads(row["mechanism_receipt_json"])
                cd253 = cd_by_key[(fam, t_idx, rep_seed, 253)]
                cd260 = cd_by_key[(fam, t_idx, rep_seed, 260)]

                base_streams.append({
                    "job_id": job_id,
                    "cell_id": job_id,
                    "campaign": camp,
                    "family": fam,
                    "target_task_idx": t_idx,
                    "task_id": row["task_id"],
                    "rep_seed": rep_seed,
                    "seed": cell_seed,
                    "verif_seed": verif_seed,
                    "n_audit": int(fspec.get("audit_replications", 2000)),
                    "audit_seed": audit_seed,
                    "anchor_mc_obj": float(row["anchor_mc_obj"]),
                    "slot0_cert": s0,
                    "eb_ref": eb,
                    "mech_ref": mech,
                    "cascade_sq_loss": casc_loss,
                    "cascade_certified": casc_cert,
                    "cascade_selected_slot": casc_slot,
                    "cascade_total_calls": casc_calls,
                    "cascade_audit_viol": casc_viol,
                    "cascade_safety_class": casc_class,
                    "cascade_verif_law_viol": casc_vlaw,
                    "unguarded_sq_loss": u_loss,
                    "unguarded_certified": u_cert,
                    "unguarded_total_calls": u_calls,
                    "unguarded_audit_viol": u_viol,
                    "unguarded_safety_class": u_class,
                    "prior_codesigned_by_K": {253: cd253, 260: cd260},
                })

    base_streams.sort(key=lambda r: (r["family"], r["target_task_idx"], r["rep_seed"]))
    if len(base_streams) != 172:
        raise ValueError(f"Expected 172 base streams, got {len(base_streams)}")
    for idx, (s, identity) in enumerate(zip(base_streams, pre_audit)):
        if any(s[field] != value for field, value in identity.items()):
            raise ValueError(f"Audit roster differs from the frozen roster at stream {idx}")
        s["stream_idx"] = idx
    return base_streams


def build_b1b_roster(base_streams: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Build deterministic 344-cell roster (172 streams x {K=253, K=260}) for Arm B1b."""
    if base_streams is None:
        base_streams = build_b1a_roster()
    cells: list[dict[str, Any]] = []
    for s in base_streams:
        for arm_name, K, k_star in B1B_ARMS:
            cell = {
                **{k: v for k, v in s.items() if k != "prior_codesigned_by_K"},
                "arm": arm_name,
                "K": int(K),
                "k_star": int(k_star),
                "cell_id": f"{s['family']}_t{s['target_task_idx']:02d}_s{s['rep_seed']}_{arm_name}",
            }
            if "eb_ref" in s:
                eb = s["eb_ref"]
                s_pass = eb[f"pass{K}"]
                cell["prior_codesigned_ref"] = s["prior_codesigned_by_K"][K]
                cell["frozen_casc_prim_ref"] = {
                    "certified": bool(s_pass),
                    "sq_loss": float(eb["primary_loss"] if s_pass else eb["anchor_loss"]),
                    "total_calls": 136 + int(K),
                    "audit_viol": float(eb["primary_risk"]) if s_pass else None,
                    "safety_class": str(eb["primary_audit_class"]) if s_pass else "abstained",
                }
            cells.append(copy.deepcopy(cell))
    if len(cells) != 344:
        raise ValueError(f"Expected 344 B1b cells, got {len(cells)}")
    if "eb_ref" in base_streams[0]:
        for idx, c in enumerate(cells):
            c["cell_idx"] = idx
    return cells


def stage_item_count(stage: str) -> int:
    if stage in {"b1a_search", "b1a_verify", "b1a_audit"}:
        return 172
    if stage in {"b1b_search", "b1b_verify", "b1b_audit"}:
        return 344
    if stage == "reduce":
        return 1
    raise ValueError(f"Unknown stage {stage!r}")


def cell_path(stage: str, idx: int) -> Path:
    if stage not in STAGES[:-1] or not 0 <= idx < stage_item_count(stage):
        raise ValueError(f"Invalid cell index {idx} for stage {stage!r}")
    return _require_output_path(OUT / "stages" / stage / f"{idx:03d}.json")


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _require_fields(payload: Any, fields: dict[str, Any], label: str) -> None:
    if not isinstance(payload, dict):
        raise ValueError(f"Expected an object at {label}")
    for field, predicate in fields.items():
        if field not in payload or not predicate(payload[field]):
            raise ValueError(f"Invalid or missing {field!r} at {label}")


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_bool(value: Any) -> bool:
    return type(value) is bool


def _is_policy(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(_is_number(v) and 0.0 <= v <= 1.0 for v in value)


def _same_policy(left: Any, right: Any) -> bool:
    return np.array_equal(np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64))


def _optional_number(value: Any) -> bool:
    return value is None or _is_number(value)


def _read_json_with_sha(path: Path) -> tuple[Any, str, int]:
    raw = _require_output_path(path).read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest(), len(raw)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(_require_output_path(path).read_bytes()).hexdigest()


def _validate_audit_fields(data: dict[str, Any], label: str) -> None:
    _require_fields(data, {
        "certified": _is_bool, "status_quo_loss": _is_number, "deployed_mc_obj": _optional_number,
        "deployed_mc_viol_prob": _optional_number, "verif_law_viol_prob": _optional_number,
        "safety_audit_class": lambda v: isinstance(v, str) and bool(v),
    }, label)
    if data["certified"]:
        if data["deployed_mc_obj"] is None or data["deployed_mc_viol_prob"] is None or data["safety_audit_class"] == "abstained":
            raise ValueError(f"Certified audit missing deployed metrics at {label}")
        if not math.isclose(float(data["status_quo_loss"]), float(data["deployed_mc_obj"]), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Certified audit status_quo_loss differs from deployed_mc_obj at {label}")
        if not (0.0 <= float(data["deployed_mc_viol_prob"]) <= 1.0):
            raise ValueError(f"Certified audit deployed_mc_viol_prob out of [0, 1] at {label}")
        if data["verif_law_viol_prob"] is not None and not (0.0 <= float(data["verif_law_viol_prob"]) <= 1.0):
            raise ValueError(f"Certified audit verif_law_viol_prob out of [0, 1] at {label}")
    else:
        if (
            data["deployed_mc_obj"] is not None
            or data["deployed_mc_viol_prob"] is not None
            or data["verif_law_viol_prob"] is not None
            or data["safety_audit_class"] != "abstained"
        ):
            raise ValueError(f"Abstained audit carries unexpected deployed metrics at {label}")


def _validate_verify_fields(data: dict[str, Any], K: int, k_star: int, label: str) -> None:
    _require_fields(data, {
        "observed_violations": lambda v: _is_count(v) and v <= K,
        "certified": _is_bool, "deployed_policy": lambda v: v is None or _is_policy(v),
    }, label)
    if data["certified"] != (data["observed_violations"] <= k_star) or data["certified"] != (data["deployed_policy"] is not None):
        raise ValueError(f"Inconsistent verification decision at {label}")


def _get_upstream_cell(
    up_stage: str,
    idx: int,
    label: str,
    upstream_cache: dict[tuple[str, int], tuple[dict[str, Any], str]] | None,
) -> tuple[dict[str, Any], str]:
    if upstream_cache is not None and (up_stage, idx) in upstream_cache:
        return upstream_cache[(up_stage, idx)]
    up_path = cell_path(up_stage, idx)
    if not up_path.is_file():
        raise ValueError(f"Missing upstream {up_stage} receipt {up_path} for {label}")
    doc, sha, _ = _read_json_with_sha(up_path)
    return doc, sha


def _validate_cell(
    stage: str,
    idx: int,
    item: dict[str, Any],
    data: Any,
    *,
    upstream_cache: dict[tuple[str, int], tuple[dict[str, Any], str]] | None = None,
) -> dict[str, Any]:
    label = f"{stage}/{idx:03d} ({item['cell_id']})"
    if (not isinstance(data, dict) or type(data.get("idx")) is not int or data["idx"] != idx
            or data.get("cell_id") != item["cell_id"] or data.get("stage") != stage
            or data.get("truth_used") is not stage.endswith("_audit")
            or data.get("execution_code_sha256") != SEALED_V2_OR_SHA256):
        raise ValueError(f"Invalid cell identity or execution provenance at {label}")
    _require_fields(data, {"wall_seconds": _is_number}, label)
    if stage.startswith("b1a_") and (data.get("job_id") != item["cell_id"]
                                       or type(data.get("stream_idx")) is not int or data["stream_idx"] != idx):
        raise ValueError(f"Invalid B1a stream identity at {label}")

    if stage == "b1a_search":
        _require_fields(data, {
            "archived_sv_checked": lambda v: v is True, "archived_sv_had_eval_records": _is_bool,
            "search_calls": lambda v: v == 136, "n_unique_evaluated": _is_count,
            "verif_seed": lambda v: v == item["verif_seed"], "cascade_primary_policy": _is_policy,
            "fair_nominees": lambda v: isinstance(v, dict) and v.keys() == {"253", "260"},
        }, label)
        for arm, K, k_star in B1A_ARMS:
            _require_fields(data["fair_nominees"][str(K)], {
                "arm": lambda v: v == arm, "K": lambda v: v == K, "k_star": lambda v: v == k_star,
                "policy": _is_policy, "changed_vs_cascade_primary": _is_bool,
                "nomination_branch": lambda v: isinstance(v, str), "high_pow_count": _is_count,
                **dict.fromkeys(("j_ref", "l2_vs_cascade_primary", "a0_cascade_primary", "a0_cascade_primary_slot0_112",
                                 "a0_fair_primary", "mf_cascade_primary", "mf_fair_primary"), _is_number),
            }, label)
            nominee = data["fair_nominees"][str(K)]
            if nominee["changed_vs_cascade_primary"] == _same_policy(nominee["policy"], data["cascade_primary_policy"]):
                raise ValueError(f"Inconsistent nominee identity at {label}, K={K}")
    elif stage in {"b1a_verify", "b1a_audit"}:
        _require_fields(data, {"arms": lambda v: isinstance(v, dict) and v.keys() == {"253", "260"}}, label)
        s_rec, expected_s_sha = _get_upstream_cell("b1a_search", idx, label, upstream_cache)
        _require_fields(data, {"search_receipt_sha256": lambda v: v == expected_s_sha}, label)
        v_rec = None
        if stage == "b1a_verify":
            _require_fields(data, {
                "verif_seed": lambda v: v == item["verif_seed"], "same_nominee_253_and_260": _is_bool,
                **dict.fromkeys(("simulator_verification_calls_raw", "reconstruct_112_calls", "coupled_ext_148_calls"), _is_count),
            }, label)
            expected_same = _same_policy(s_rec["fair_nominees"]["253"]["policy"], s_rec["fair_nominees"]["260"]["policy"])
            if data["same_nominee_253_and_260"] != expected_same:
                raise ValueError(f"Inconsistent same_nominee_253_and_260 vs search receipt at {label}")
            n_policies = 1 if data["same_nominee_253_and_260"] else 2
            if (data["simulator_verification_calls_raw"], data["reconstruct_112_calls"], data["coupled_ext_148_calls"]) != (
                n_policies * REPLAY_MAX_K, n_policies * OLD_K, n_policies * COUPLED_EXT_PREFIX,
            ):
                raise ValueError(f"Inconsistent verification fees at {label}")
        else:
            v_rec, expected_v_sha = _get_upstream_cell("b1a_verify", idx, label, upstream_cache)
            _require_fields(data, {
                "verify_receipt_sha256": lambda v: v == expected_v_sha,
                **dict.fromkeys(("audit_calls_executed", "verif_law_audit_calls_executed"), _is_count),
            }, label)
            if v_rec.get("search_receipt_sha256") != expected_s_sha:
                raise ValueError(f"Upstream verify receipt search_receipt_sha256 mismatch at {label}")
        for arm, K, k_star in B1A_ARMS:
            K_str = str(K)
            arm_data = data["arms"][K_str]
            _require_fields(arm_data, {"arm": lambda v: v == arm, "K": lambda v: v == K}, label)
            if stage == "b1a_audit":
                _validate_audit_fields(arm_data, label)
                if arm_data["certified"] != v_rec["arms"][K_str]["certified"]:
                    raise ValueError(f"Audit certification differs from verify receipt at {label}, K={K}")
                continue
            _validate_verify_fields(arm_data, K, k_star, label)
            if arm_data["certified"] and not _same_policy(arm_data["deployed_policy"], s_rec["fair_nominees"][K_str]["policy"]):
                raise ValueError(f"Verified deployment differs from search nominee at {label}, K={K}")
            _require_fields(arm_data, {
                "k_star": lambda v: v == k_star, "configured_verification_calls": lambda v: v == K,
                "sample_mean_112": lambda v: isinstance(v, list) and len(v) == 2 and all(map(_is_number, v)),
                "coupled_violation_positions260": lambda v: isinstance(v, list) and all(
                    _is_count(p) and 1 <= p <= COUPLED_MAX_K for p in v) and v == sorted(set(v)),
            }, label)
            prefix = [p for p in arm_data["coupled_violation_positions260"] if p <= K]
            if arm_data.get("violation_positions") != prefix or arm_data["observed_violations"] != len(prefix):
                raise ValueError(f"Inconsistent violation positions at {label}, K={K}")
        if stage == "b1a_verify" and data["same_nominee_253_and_260"]:
            a253, a260 = data["arms"]["253"], data["arms"]["260"]
            if (
                a253["coupled_violation_positions260"] != a260["coupled_violation_positions260"]
                or a253["sample_mean_112"] != a260["sample_mean_112"]
            ):
                raise ValueError(f"Shared verification stream disagrees between K=253 and K=260 at {label}")
        if stage == "b1a_audit":
            a253, a260 = data["arms"]["253"], data["arms"]["260"]
            v253, v260 = v_rec["arms"]["253"], v_rec["arms"]["260"]
            if (
                a253["certified"]
                and a260["certified"]
                and _same_policy(v253["deployed_policy"], v260["deployed_policy"])
            ):
                for sk in (
                    "status_quo_loss", "deployed_mc_obj", "deployed_mc_viol_prob",
                    "safety_audit_class", "verif_law_viol_prob",
                ):
                    if a253[sk] != a260[sk]:
                        raise ValueError(f"Shared B1a audit disagrees on {sk!r} between K=253 and K=260 at {label}")
            elif not a253["certified"] and not a260["certified"]:
                if a253["status_quo_loss"] != a260["status_quo_loss"]:
                    raise ValueError(f"Abstained B1a anchor loss disagrees between K=253 and K=260 at {label}")
                if data["audit_calls_executed"] != 0 or data["verif_law_audit_calls_executed"] != 0:
                    raise ValueError(f"Abstained B1a audit must execute zero audit calls at {label}")
    else:
        _require_fields(data, {"arm": lambda v: v == item["arm"]}, label)
        if stage != "b1b_audit":
            _require_fields(data, {field: lambda v, f=field: v == item[f] for field in ("K", "k_star")}, label)
        if stage == "b1b_search":
            _require_fields(data, {
                "search_calls": lambda v: v == 136, "verif_seed": lambda v: v == item["verif_seed"],
                "shortlist": lambda v: isinstance(v, list) and len(v) == 1 and isinstance(v[0], (list, tuple))
                and len(v[0]) == 2 and v[0][0] == "posterior_primary" and _is_policy(v[0][1]),
                "nom_diag": lambda v: isinstance(v, dict),
            }, label)
            _require_fields(data["nom_diag"], {
                "changed_vs_unthresh_codesigned": _is_bool, "high_pow_count": _is_count,
                "unthresh_policy": _is_policy,
                "n_unique_evaluated": _is_count, "nomination_branch": lambda v: isinstance(v, str),
                **dict.fromkeys(("j_ref", "l2_vs_unthresh_codesigned", "a0_unthresh_primary", "a0_fair_primary",
                                 "mf_unthresh_primary", "mf_fair_primary"), _is_number),
            }, label)
            diag = data["nom_diag"]
            if diag["changed_vs_unthresh_codesigned"] == _same_policy(diag["unthresh_policy"], data["shortlist"][0][1]):
                raise ValueError(f"Inconsistent nominee identity at {label}")
        elif stage == "b1b_verify":
            s_rec, expected_s_sha = _get_upstream_cell("b1b_search", idx, label, upstream_cache)
            _require_fields(data, {
                "search_receipt_sha256": lambda v: v == expected_s_sha,
                "verification_calls": lambda v: v == item["K"],
            }, label)
            _validate_verify_fields(data, item["K"], item["k_star"], label)
            if data["certified"] and not _same_policy(data["deployed_policy"], s_rec["shortlist"][0][1]):
                raise ValueError(f"Verified deployment differs from search nominee at {label}")
        else:
            _, expected_s_sha = _get_upstream_cell("b1b_search", idx, label, upstream_cache)
            v_rec, expected_v_sha = _get_upstream_cell("b1b_verify", idx, label, upstream_cache)
            _validate_audit_fields(data, label)
            _require_fields(data, {
                "search_receipt_sha256": lambda v: v == expected_s_sha,
                "verify_receipt_sha256": lambda v: v == expected_v_sha,
                **dict.fromkeys(("audit_calls", "verif_law_audit_calls"), _is_count),
            }, label)
            if v_rec.get("search_receipt_sha256") != expected_s_sha:
                raise ValueError(f"Upstream verify receipt search_receipt_sha256 mismatch at {label}")
            if data["certified"] != v_rec["certified"]:
                raise ValueError(f"Audit certification differs from verify receipt at {label}")
    return data


def _read_cell_with_sha(
    stage: str,
    idx: int,
    item: dict[str, Any],
    *,
    upstream_cache: dict[tuple[str, int], tuple[dict[str, Any], str]] | None = None,
) -> tuple[dict[str, Any], str, int]:
    data, sha, n_bytes = _read_json_with_sha(cell_path(stage, idx))
    _validate_cell(stage, idx, item, data, upstream_cache=upstream_cache)
    return data, sha, n_bytes


def _read_cell(stage: str, idx: int, item: dict[str, Any]) -> dict[str, Any]:
    return _read_cell_with_sha(stage, idx, item)[0]


@lru_cache(maxsize=2)
def _barrier_roster(artifact_root: Path, is_b1a: bool) -> tuple[dict[str, Any], ...]:
    base = build_b1a_roster()
    return tuple(base if is_b1a else build_b1b_roster(base))


def _stage_snapshot(directory: Path, names: set[str]) -> dict[str, list[Any]]:
    files = {path.name: _require_output_path(path) for path in directory.glob("*.json")}
    if names != files.keys():
        missing, extra = names - files.keys(), files.keys() - names
        raise RuntimeError(f"Stage barrier {directory.name!r} incomplete: {len(missing)} missing, {len(extra)} extra")
    snapshot = {}
    for name, path in sorted(files.items()):
        if not path.is_file():
            raise RuntimeError(f"Expected a regular cell receipt at {path}")
        raw = path.read_bytes()
        snapshot[name] = [len(raw), hashlib.sha256(raw).hexdigest()]
    return snapshot


def _stage_chain(stage: str) -> tuple[str, ...]:
    if stage not in STAGES[:-1]:
        raise ValueError(f"Invalid barrier stage {stage!r}")
    chain = [stage]
    cur = stage
    while cur in STAGE_PREREQ:
        cur = STAGE_PREREQ[cur]
        chain.append(cur)
    return tuple(reversed(chain))


def _load_validated_chain(
    stages: tuple[str, ...],
    *,
    force: bool = False,
) -> dict[tuple[str, int], tuple[dict[str, Any], str]]:
    """Validate an ordered stage chain via single-read parse+hash and return the validated in-memory snapshot."""
    cache: dict[tuple[str, int], tuple[dict[str, Any], str]] = {}
    checked_snapshots: list[tuple[str, Path, set[str], dict[str, list[Any]]]] = []
    prereq_complete_sha: str | None = None
    for stage in stages:
        if stage not in STAGES[:-1]:
            raise ValueError(f"Invalid barrier stage {stage!r}")
        roster = _barrier_roster(ART, stage.startswith("b1a_"))
        n_req = stage_item_count(stage)
        if len(roster) != n_req:
            raise RuntimeError(f"Expected {n_req} inputs for {stage}, got {len(roster)}")
        directory = _require_output_path(OUT / "stages" / stage)
        names = {f"{i:03d}.json" for i in range(n_req)}
        snapshot = _stage_snapshot(directory, names)
        marker = _require_output_path(OUT / "stages" / f"{stage}_complete.json")
        seal = {
            "stage": stage, "count": n_req, "execution_code_sha256": SEALED_V2_OR_SHA256,
            "prereq_complete_sha256": prereq_complete_sha,
            "cell_ids": [item["cell_id"] for item in roster], "files": snapshot,
        }
        stored = read_json(marker) if marker.is_file() else None
        if not force and stored == seal and _VALIDATED_STAGE_SEALS.get(marker) == seal and marker in _VALIDATED_STAGE_CELLS:
            for idx, entry in _VALIDATED_STAGE_CELLS[marker].items():
                cache[(stage, idx)] = entry
        else:
            parsed_snapshot: dict[str, list[Any]] = {}
            stage_cells: dict[int, tuple[dict[str, Any], str]] = {}
            for idx, item in enumerate(roster):
                doc, sha, n_bytes = _read_cell_with_sha(stage, idx, item, upstream_cache=cache)
                cache[(stage, idx)] = (doc, sha)
                stage_cells[idx] = (doc, sha)
                parsed_snapshot[f"{idx:03d}.json"] = [n_bytes, sha]
            if parsed_snapshot != snapshot:
                raise RuntimeError(f"Cell files changed while validating {stage!r}")
            if stored != seal:
                save_json(marker, seal)
            _VALIDATED_STAGE_SEALS[marker] = seal
            _VALIDATED_STAGE_CELLS[marker] = stage_cells
        checked_snapshots.append((stage, directory, names, snapshot))
        seal_bytes = (json.dumps(seal, indent=2, allow_nan=False) + "\n").encode("utf-8")
        prereq_complete_sha = hashlib.sha256(seal_bytes).hexdigest()
    for stage, directory, names, snapshot in checked_snapshots:
        if _stage_snapshot(directory, names) != snapshot:
            raise RuntimeError(f"Cell files changed while validating {stage!r}")
    return cache


def check_barrier(stage: str, *, force: bool = False) -> dict[tuple[str, int], tuple[dict[str, Any], str]]:
    return _load_validated_chain(_stage_chain(stage), force=force)


def _assert_eval_records_match_mechanism(
    eval_recs: list[Any],
    x_cascade_primary: np.ndarray,
    mech_ref: dict[str, Any],
    job_id: str,
) -> None:
    """Verify archive-checked terminal D_N sufficient statistics against sealed mechanism_receipt."""
    var_all = mech_ref["variance"]["all"]
    assert len(eval_recs) == int(var_all["n_policies"]), (
        f"Unique policy count mismatch on {job_id}: {len(eval_recs)} vs {var_all['n_policies']}"
    )
    dof_all = sum(int(r.n_reps) - 1 for r in eval_recs)
    assert dof_all == int(var_all["pooled"]["dof"]), (
        f"Pooled DOF mismatch on {job_id}: {dof_all} vs {var_all['pooled']['dof']}"
    )
    obj_var_all = sum(float(r.ssq_obj) for r in eval_recs) / float(dof_all)
    con_var_all = sum(float(r.ssq_con) for r in eval_recs) / float(dof_all)
    assert np.isclose(obj_var_all, float(var_all["pooled"]["obj_var"]), rtol=1e-10, atol=1e-10), (
        f"Pooled obj_var mismatch on {job_id}: {obj_var_all} vs {var_all['pooled']['obj_var']}"
    )
    assert np.isclose(con_var_all, float(var_all["pooled"]["con_var"]), rtol=1e-10, atol=1e-10), (
        f"Pooled con_var mismatch on {job_id}: {con_var_all} vs {var_all['pooled']['con_var']}"
    )

    matches = [r for r in eval_recs if np.array_equal(r.x_norm, x_cascade_primary)]
    assert len(matches) == 1, f"Expected 1 matching primary record in D_N on {job_id}, got {len(matches)}"
    rec_p = matches[0]
    var_p = mech_ref["variance"]["primary"]["pooled"]
    dof_p = int(rec_p.n_reps) - 1
    assert dof_p == int(var_p["dof"]) and dof_p >= 1
    assert np.isclose(float(rec_p.ssq_obj) / float(dof_p), float(var_p["obj_var"]), rtol=1e-10, atol=1e-10)
    assert np.isclose(float(rec_p.ssq_con) / float(dof_p), float(var_p["con_var"]), rtol=1e-10, atol=1e-10)


def _assert_archived_value(actual: Any, expected: Any, field: str, *, partial_record: bool = False) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or not expected.keys() <= actual.keys() or (
            not partial_record and actual.keys() != expected.keys()
        ):
            raise ValueError(f"Frozen state field set mismatch at {field}")
        for key, value in expected.items():
            _assert_archived_value(actual[key], value, f"{field}.{key}", partial_record=partial_record)
    elif isinstance(expected, list):
        if not isinstance(actual, (list, tuple, np.ndarray)) or len(actual) != len(expected):
            raise ValueError(f"Frozen state sequence length mismatch at {field}")
        if field.endswith(".x_norm"):
            np.testing.assert_array_equal(np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64), err_msg=field)
        else:
            for i, (a, e) in enumerate(zip(actual, expected)):
                _assert_archived_value(a, e, f"{field}[{i}]", partial_record=partial_record)
    elif field.endswith(".eckg_summary.mean_step_wall_ms"):
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0.0 for v in (actual, expected)):
            raise ValueError(f"Invalid execution timing at {field}")
    elif type(expected) is float:
        if not isinstance(actual, (float, np.floating)) or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Frozen state numeric mismatch at {field}: {actual!r} vs {expected!r}")
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"Frozen state mismatch at {field}: {actual!r} vs {expected!r}")


def _expected_campaign_manifest_sha256(campaign: str) -> str:
    """Return the original manifest SHA-256 recorded by campaign_runner.py:810 into archived sv_*.json."""
    if campaign not in SEALED_CAMPAIGN_MANIFEST_SHA256:
        raise ValueError(f"Unknown sealed campaign {campaign!r}")
    expected = SEALED_CAMPAIGN_MANIFEST_SHA256[campaign]
    jobs_path = ART / campaign / "stages/search_and_verify/jobs.json"
    if jobs_path.is_file():
        desc_sha = read_json(jobs_path).get("manifest_sha256")
        if desc_sha != expected:
            raise ValueError(
                f"Descriptor manifest_sha256 disagrees with sealed {campaign}: {desc_sha} vs {expected}"
            )
    return expected


def _load_sv_receipt(stream: dict[str, Any], *, _selftest_allow_missing: bool = False) -> dict[str, Any] | None:
    job_id = stream["cell_id"]
    items_dir = ART / stream["campaign"] / "stages/search_and_verify/items"
    sv_path = items_dir / f"{job_id}.json"
    if not sv_path.is_file():
        if _selftest_allow_missing and not items_dir.is_dir():
            return None
        raise FileNotFoundError(f"Expected sealed sv item at {sv_path}")
    sv_data = read_json(sv_path)
    expected_manifest_sha = _expected_campaign_manifest_sha256(stream["campaign"])
    if (
        sv_data["truth_used"] is not False or sv_data["job_id"] != job_id
        or sv_data["execution_code_sha256"] != SEALED_V2_OR_SHA256
        or sv_data.get("manifest_sha256") != expected_manifest_sha
        or sv_data["verif_seed"] != stream["verif_seed"]
    ):
        raise ValueError(f"Invalid verification archive provenance: {sv_path}")
    return sv_data


def run_b1a_search_cell(
    idx: int, stream: dict[str, Any], *, _selftest_allow_missing_sv: bool = False,
) -> dict[str, Any]:
    """Reconstruct archive-checked GP-FTA-ECKG terminal state (D_N, F_N) and compute fair single-slot nominees."""
    _pin_single_thread_env()
    from v2_or.acquisition import verification_kg as kg
    from v2_or.verification.gated_verifier_v2 import posterior_binomial_gate_power

    job_id = stream["cell_id"]
    sv_data = _load_sv_receipt(stream, _selftest_allow_missing=_selftest_allow_missing_sv)
    archived_record_fields = [
        field for field in ("evaluated_records", "terminal_records", "eval_recs", "unique_records")
        if sv_data is not None and field in sv_data
    ]

    problem = build_target_problem(stream["campaign"], stream["family"], stream["target_task_idx"])
    problem.search_calls = 0
    problem.verification_calls = 0
    problem.audit_calls = 0
    prior = load_prior(stream["family"])

    orig_build = kg.build_feasible_aware_shortlist
    terminal_capture: dict[str, Any] = {}
    frozen: dict[str, Any] = {}

    def _spy_terminal_shortlist(**kwargs):
        sl = orig_build(**kwargs)
        # Online step 59 evaluates EC-KG at search_calls == 134; ONLY terminal nomination runs at 136.
        if int(problem.search_calls) == 136:
            terminal_capture.clear()
            terminal_capture.update(kwargs)
            terminal_capture["cascade_shortlist"] = sl
        return sl

    def _freeze_verify(prob, shortlist, **kwargs):
        del prob
        frozen["shortlist"] = [(role, np.asarray(x, dtype=float).copy()) for role, x in shortlist]
        frozen["verif_seed"] = int(kwargs["seed"])
        # Supply the archived search-and-verify selection solely to compute the deployed-policy variance summary.
        deployed = None if sv_data is None else sv_data["deployed_policy"]
        return SimpleNamespace(
            primary_policy=frozen["shortlist"][0][1],
            deployed_policy=None if deployed is None else np.asarray(deployed, dtype=np.float64),
            verification_calls_used=0,
            certified=deployed is not None,
            selected_role="",
        )

    with patch.object(kg, "build_feasible_aware_shortlist", _spy_terminal_shortlist), patch.object(
        kg, "verify_and_deploy_shortlist", _freeze_verify
    ):
        result = kg.run_tls_olh_kg(
            problem,
            prior,
            n_online_steps=60,
            n0_init=8,
            batch_reps=2,
            seed=int(stream["seed"]),
            model_mode="tempered_sure_release",
            acquisition_type="eligible_cascade_kg",
            nomination_mode="cascade_bellman_3slot",
            init_mode="balanced_warmstart",
            use_source_basis=True,
            use_source_coef_prior=True,
            use_source_hvd_prior=True,
            proposal_mode="adaptive_release",
            pool_size=160,
            method_label="GP-FTA-ECKG",
        )

    assert problem.search_calls == 136 and problem.verification_calls == 0 and problem.audit_calls == 0
    assert frozen["verif_seed"] == int(stream["verif_seed"]) == int(stream["seed"]) + 200_007
    assert "cascade_shortlist" in terminal_capture

    cascade_sl = frozen["shortlist"]
    x_cascade_primary = np.asarray(cascade_sl[0][1], dtype=float)
    eval_recs = list(terminal_capture["initial_records"])

    if sv_data is not None:
        np.testing.assert_array_equal(
            x_cascade_primary, np.asarray(sv_data["primary_policy"], dtype=np.float64), err_msg=job_id,
        )
        if [role for role, _ in cascade_sl] != sv_data["shortlist_roles"] or len(cascade_sl) != len(sv_data["shortlist_policies"]):
            raise ValueError(f"Frozen shortlist length or roles differ on {job_id}")
        for (_, x_rec), x_arch in zip(cascade_sl, sv_data["shortlist_policies"]):
            np.testing.assert_array_equal(x_rec, np.asarray(x_arch, dtype=np.float64), err_msg=job_id)
        archived_checks = {
            "n_unique_policies_evaluated": result.n_unique_policies_evaluated,
            "n_replication_queries": result.n_replication_queries,
            "posterior_beta_con": result.posterior_beta_con,
            "posterior_tau_shift_con": result.posterior_tau_shift_con,
            "empirical_var_ratio_vs_within": result.untempered_inflation_factor,
            "mechanism_receipt": result.mechanism_receipt,
        }
        for field, actual in archived_checks.items():
            _assert_archived_value(actual, sv_data[field], f"{job_id}.{field}")
        _assert_eval_records_match_mechanism(eval_recs, x_cascade_primary, sv_data["mechanism_receipt"], job_id)
        for field in archived_record_fields:
            _assert_archived_value(
                [asdict(record) for record in eval_recs], sv_data[field], f"{job_id}.{field}", partial_record=True,
            )

    term_cands = list(terminal_capture["candidate_pool"])
    mf = np.asarray(terminal_capture["mean_obj"], dtype=float).reshape(-1)
    mg = np.asarray(terminal_capture["mean_con"], dtype=float).reshape(-1)
    sg = np.asarray(terminal_capture["std_con"], dtype=float).reshape(-1)
    uv = np.maximum(np.asarray(terminal_capture["ucb_aleat_var_con"], dtype=float).reshape(-1), 1e-8)
    rp = np.maximum(np.asarray(terminal_capture["r_perp_con"], dtype=float).reshape(-1), 0.0)
    sq_rt = float(terminal_capture["reference_obj"])

    casc_matches = [i for i, c in enumerate(term_cands) if np.allclose(c, x_cascade_primary, rtol=0.0, atol=1e-12)]
    assert len(casc_matches) >= 1
    casc_idx = int(casc_matches[0])

    a0_slot0_112 = posterior_binomial_gate_power(
        mg, sg, uv, n_samples=OLD_K, alpha=ALPHA, delta_slot=0.50 * DELTA, r_perp_con=rp
    )

    fair_nominees: dict[str, Any] = {}
    for arm_name, K, k_star in B1A_ARMS:
        sl_k, diag_k = _safeguarded_single_slot_nominate_with_diag(
            K,
            candidate_pool=term_cands,
            mean_obj=mf,
            mean_con=mg,
            std_con=sg,
            ucb_aleat_var_con=uv,
            r_perp_con=rp,
            initial_records=eval_recs,
            alpha=ALPHA,
            reference_obj=sq_rt,
            familywise_delta=DELTA,
        )
        x_fair = sl_k[0][1]
        a0_vec_k = diag_k["a0_vec"]
        changed = not np.array_equal(x_fair, x_cascade_primary)
        fair_nominees[str(K)] = {
            "arm": arm_name,
            "K": int(K),
            "k_star": int(k_star),
            "policy": x_fair.tolist(),
            "primary_idx": int(diag_k["primary_idx"]),
            "cascade_primary_idx": casc_idx,
            "changed_vs_cascade_primary": bool(changed),
            "l2_vs_cascade_primary": float(np.linalg.norm(x_fair - x_cascade_primary)),
            "a0_cascade_primary": float(a0_vec_k[casc_idx]),
            "a0_cascade_primary_slot0_112": float(a0_slot0_112[casc_idx]),
            "a0_fair_primary": float(diag_k["a0_primary"]),
            "mf_cascade_primary": float(mf[casc_idx]),
            "mf_fair_primary": float(diag_k["mf_primary"]),
            "j_ref": float(diag_k["j_ref"]),
            "high_pow_count": int(diag_k["high_pow_count"]),
            "nomination_branch": str(diag_k["branch"]),
        }

    return {
        "stream_idx": int(idx),
        "job_id": job_id,
        "campaign": stream["campaign"],
        "family": stream["family"],
        "target_task_idx": int(stream["target_task_idx"]),
        "rep_seed": int(stream["rep_seed"]),
        "seed": int(stream["seed"]),
        "verif_seed": int(frozen["verif_seed"]),
        "archived_sv_checked": bool(sv_data is not None),
        "archived_sv_had_eval_records": bool(archived_record_fields),
        "search_calls": int(problem.search_calls),
        "verification_calls": int(problem.verification_calls),
        "audit_calls": int(problem.audit_calls),
        "n_unique_evaluated": len(eval_recs),
        "sq_ref_term": sq_rt,
        "cascade_primary_policy": x_cascade_primary.tolist(),
        "fair_nominees": fair_nominees,
        "truth_used": False,
    }


def _simulate_coupled_260_stream(problem, policy: np.ndarray, vseed: int) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Simulate coupled 260-draw verification stream matching `equal_budget_single_slot_replay`."""
    draws_112 = problem.simulate_replications(
        policy, OLD_K, np.random.default_rng(int(vseed)), split="verification"
    )
    rng_ext = np.random.default_rng(np.random.SeedSequence([int(vseed), EXT_SEED_TAG, REPLAY_MAX_K]))
    # Keep REPLAY_EXT_BLOCK_K=274 so simulators that draw macro shocks across reps first
    # preserve bit-for-bit identical common random numbers on positions 113..260.
    draws_ext_full = problem.simulate_replications(
        policy, REPLAY_EXT_BLOCK_K, rng_ext, split="verification"
    )
    draws_ext_148 = draws_ext_full[:COUPLED_EXT_PREFIX]
    pos_112 = (np.flatnonzero(draws_112[:, 1] > 0.0) + 1).tolist()
    pos_ext_148 = (np.flatnonzero(draws_ext_148[:, 1] > 0.0) + 1 + OLD_K).tolist()
    return draws_112, draws_ext_148, pos_112 + pos_ext_148


def _assert_matches_equal_budget_replay(
    mean_112: list[float],
    pos_260: list[int],
    stream: dict[str, Any],
) -> None:
    s0 = stream["slot0_cert"]
    eb = stream["eb_ref"]
    np.testing.assert_allclose(
        mean_112,
        [s0["slot0_sample_mean_obj"], s0["slot0_sample_mean_con"]],
        rtol=1e-9,
        atol=1e-10,
    )
    pos_112 = [p for p in pos_260 if p <= OLD_K]
    assert len(pos_112) == int(s0["slot0_observed_violations"]) == int(eb["count112"])
    assert pos_260 == eb["positions260"], (
        f"Coupled 260-draw positions mismatch vs equal_budget_single_slot_replay on {stream['job_id']}: "
        f"{pos_260} vs {eb['positions260']}"
    )


def run_b1a_verify_cell(idx: int, stream: dict[str, Any]) -> dict[str, Any]:
    """Verify B1a fair single-slot nominees on coupled `split='verification'` draws."""
    chain = check_barrier("b1a_search")
    s_rec, s_sha = chain[("b1a_search", idx)]
    return _verify_b1a_frozen_search(idx, stream, s_rec, search_receipt_sha256=s_sha)


def _verify_b1a_frozen_search(
    idx: int,
    stream: dict[str, Any],
    s_rec: dict[str, Any],
    *,
    search_receipt_sha256: str | None = None,
) -> dict[str, Any]:
    _pin_single_thread_env()
    assert s_rec["truth_used"] is False and s_rec["job_id"] == stream["cell_id"]

    problem = build_target_problem(stream["campaign"], stream["family"], stream["target_task_idx"])
    problem.search_calls = 0
    problem.verification_calls = 0
    problem.audit_calls = 0

    vseed = int(s_rec["verif_seed"])
    x_253 = np.asarray(s_rec["fair_nominees"]["253"]["policy"], dtype=float)
    x_260 = np.asarray(s_rec["fair_nominees"]["260"]["policy"], dtype=float)
    same_253_260 = _same_policy(x_253, x_260)

    d112_253, _, pos260_for_253 = _simulate_coupled_260_stream(problem, x_253, vseed)
    reconstruct_calls = OLD_K
    coupled_ext_evaluated_calls = COUPLED_EXT_PREFIX

    if same_253_260:
        d112_260, pos260_for_260 = d112_253, pos260_for_253
    else:
        d112_260, _, pos260_for_260 = _simulate_coupled_260_stream(problem, x_260, vseed)
        reconstruct_calls += OLD_K
        coupled_ext_evaluated_calls += COUPLED_EXT_PREFIX

    obs_253 = sum(p <= 253 for p in pos260_for_253)
    cert_253 = bool(obs_253 <= 6)
    obs_260 = sum(p <= 260 for p in pos260_for_260)
    cert_260 = bool(obs_260 <= 7)

    assert problem.search_calls == 0 and problem.audit_calls == 0
    out = {
        "stream_idx": int(idx),
        "job_id": stream["cell_id"],
        "verif_seed": vseed,
        "same_nominee_253_and_260": same_253_260,
        "simulator_verification_calls_raw": int(problem.verification_calls),
        "reconstruct_112_calls": reconstruct_calls,
        "coupled_ext_148_calls": coupled_ext_evaluated_calls,
        "arms": {
            "253": {
                "arm": B1A_ARMS[0][0],
                "K": 253,
                "k_star": 6,
                "configured_verification_calls": 253,
                "observed_violations": int(obs_253),
                "sample_mean_112": d112_253.mean(axis=0).tolist(),
                "coupled_violation_positions260": pos260_for_253,
                "violation_positions": [p for p in pos260_for_253 if p <= 253],
                "certified": cert_253,
                "deployed_policy": x_253.tolist() if cert_253 else None,
            },
            "260": {
                "arm": B1A_ARMS[1][0],
                "K": 260,
                "k_star": 7,
                "configured_verification_calls": 260,
                "observed_violations": int(obs_260),
                "sample_mean_112": d112_260.mean(axis=0).tolist(),
                "coupled_violation_positions260": pos260_for_260,
                "violation_positions": list(pos260_for_260),
                "certified": cert_260,
                "deployed_policy": x_260.tolist() if cert_260 else None,
            },
        },
        "truth_used": False,
    }
    if search_receipt_sha256 is not None:
        out["search_receipt_sha256"] = search_receipt_sha256
    return out


def run_b1a_audit_cell(idx: int, stream: dict[str, Any]) -> dict[str, Any]:
    """Audit certified B1a deployments on exact `audit_seed` (strictly after `b1a_verify`)."""
    _pin_single_thread_env()
    chain = check_barrier("b1a_verify")
    s_rec, s_sha = chain[("b1a_search", idx)]
    v_rec, v_sha = chain[("b1a_verify", idx)]
    if v_rec.get("search_receipt_sha256") != s_sha:
        raise ValueError(f"B1a verification receipt search_receipt_sha256 mismatch on {stream['cell_id']}")

    problem = None
    audit_cache: list[tuple[np.ndarray, dict[str, Any], float | None]] = []
    audit_calls_exec = 0
    verif_law_calls_exec = 0
    out_arms: dict[str, Any] = {}

    for K_str in ("253", "260"):
        va = v_rec["arms"][K_str]
        if bool(va["certified"]) != (int(va["observed_violations"]) <= int(va["k_star"])):
            raise ValueError(f"B1a verification certification flag inconsistent with violations on {stream['cell_id']}, K={K_str}")
        sa = s_rec["fair_nominees"][K_str]
        unchanged = _same_policy(sa["policy"], s_rec["cascade_primary_policy"])
        if unchanged:
            _assert_matches_equal_budget_replay(va["sample_mean_112"], va["coupled_violation_positions260"], stream)
            assert va["observed_violations"] == stream["eb_ref"][f"count{K_str}"]
            assert va["certified"] == stream["eb_ref"][f"pass{K_str}"]
        if not va["certified"]:
            out_arms[K_str] = {
                "arm": va["arm"],
                "K": int(va["K"]),
                "certified": False,
                "status_quo_loss": float(stream["anchor_mc_obj"]),
                "deployed_mc_obj": None,
                "deployed_mc_viol_prob": None,
                "safety_audit_class": "abstained",
                "verif_law_viol_prob": None,
                "arm_audit_calls": 0,
                "arm_verif_law_calls": 0,
            }
            continue

        x_dep = np.asarray(va["deployed_policy"], dtype=float)
        if not _same_policy(x_dep, sa["policy"]):
            raise ValueError(f"Verified deployment differs from the frozen nominee on {stream['cell_id']}, K={K_str}")
        cached = next(
            ((aud_d, vl_p) for x_prev, aud_d, vl_p in audit_cache if _same_policy(x_dep, x_prev)),
            None,
        )
        if cached is not None:
            aud, ver_law = cached
        else:
            if problem is None:
                problem = build_target_problem(stream["campaign"], stream["family"], stream["target_task_idx"])
                problem.search_calls = 0
                problem.verification_calls = 0
                problem.audit_calls = 0
            aud = problem.audit_ground_truth(
                x_dep, n_eval=int(stream["n_audit"]), seed=int(stream["audit_seed"]), split="audit"
            )
            audit_calls_exec += int(aud["n_audit_samples"])
            ver_law = None
            if stream["family"] == "OPSD_EuroGrid":
                vl = problem.audit_ground_truth(
                    x_dep,
                    n_eval=int(stream["n_audit"]),
                    seed=int(stream["audit_seed"]) + 500_009,
                    split="verification",
                )
                ver_law = float(vl["mc_violation_prob"])
                verif_law_calls_exec += int(vl["n_audit_samples"])
            audit_cache.append((x_dep, aud, ver_law))

        if unchanged:
            eb = stream["eb_ref"]
            assert np.isclose(float(aud["mc_objective_mean"]), float(eb["primary_loss"]), rtol=1e-10, atol=1e-10)
            assert np.isclose(float(aud["mc_violation_prob"]), float(eb["primary_risk"]), rtol=1e-10, atol=1e-10)
            assert str(aud["safety_audit_class"]) == str(eb["primary_audit_class"])

        out_arms[K_str] = {
            "arm": va["arm"],
            "K": int(va["K"]),
            "certified": True,
            "status_quo_loss": float(aud["mc_objective_mean"]),
            "deployed_mc_obj": float(aud["mc_objective_mean"]),
            "deployed_mc_viol_prob": float(aud["mc_violation_prob"]),
            "safety_audit_class": str(aud["safety_audit_class"]),
            "verif_law_viol_prob": ver_law,
            "arm_audit_calls": int(aud["n_audit_samples"]),
            "arm_verif_law_calls": int(stream["n_audit"]) if stream["family"] == "OPSD_EuroGrid" else 0,
        }

    return {
        "stream_idx": int(idx),
        "job_id": stream["job_id"],
        "search_receipt_sha256": s_sha,
        "verify_receipt_sha256": v_sha,
        "audit_seed": int(stream["audit_seed"]),
        "audit_calls_executed": audit_calls_exec,
        "verif_law_audit_calls_executed": verif_law_calls_exec,
        "arms": out_arms,
        "truth_used": True,
    }


def run_b1b_search_cell(idx: int, cell: dict[str, Any]) -> dict[str, Any]:
    """Closed-loop co-designed single-slot KG with safeguarded `a_0 >= 0.55` nomination."""
    _pin_single_thread_env()
    from v2_or.acquisition import verification_kg as kg

    problem = build_target_problem(cell["campaign"], cell["family"], cell["target_task_idx"])
    problem.search_calls = 0
    problem.verification_calls = 0
    problem.audit_calls = 0
    prior = load_prior(cell["family"])
    K = int(cell["K"])
    frozen: dict[str, Any] = {}

    def _nom_with_capture(**kwargs):
        sl, diag_fair = _safeguarded_single_slot_nominate_with_diag(
            K,
            candidate_pool=kwargs["candidate_pool"],
            mean_obj=kwargs["mean_obj"],
            mean_con=kwargs["mean_con"],
            std_con=kwargs["std_con"],
            ucb_aleat_var_con=kwargs["ucb_aleat_var_con"],
            r_perp_con=kwargs["r_perp_con"],
            initial_records=kwargs.get("initial_records", ()),
            alpha=float(kwargs.get("alpha", ALPHA)),
            reference_obj=kwargs.get("reference_obj"),
            familywise_delta=DELTA,
        )
        diag_unthresh = _unthresholded_codesigned_nominate_with_diag(
            K,
            candidate_pool=kwargs["candidate_pool"],
            mean_obj=kwargs["mean_obj"],
            mean_con=kwargs["mean_con"],
            std_con=kwargs["std_con"],
            ucb_aleat_var_con=kwargs["ucb_aleat_var_con"],
            r_perp_con=kwargs["r_perp_con"],
            alpha=float(kwargs.get("alpha", ALPHA)),
            reference_obj=kwargs.get("reference_obj"),
            familywise_delta=DELTA,
        )
        x_fair = sl[0][1]
        x_unthresh = diag_unthresh["policy"]
        frozen["nom_diag"] = {
            "n_unique_evaluated": len(kwargs["candidate_pool"]),
            "j_ref": float(diag_fair["j_ref"]),
            "high_pow_count": int(diag_fair["high_pow_count"]),
            "nomination_branch": str(diag_fair["branch"]),
            "a0_fair_primary": float(diag_fair["a0_primary"]),
            "mf_fair_primary": float(diag_fair["mf_primary"]),
            "a0_unthresh_primary": float(diag_unthresh["a0_primary"]),
            "mf_unthresh_primary": float(diag_unthresh["mf_primary"]),
            "unthresh_policy": x_unthresh.tolist(),
            "changed_vs_unthresh_codesigned": not _same_policy(x_fair, x_unthresh),
            "l2_vs_unthresh_codesigned": float(np.linalg.norm(x_fair - x_unthresh)),
        }
        return sl

    def _freeze_verify(prob, shortlist, **kwargs):
        del prob
        frozen["shortlist"] = [(role, np.asarray(x, dtype=float).tolist()) for role, x in shortlist]
        frozen["verif_seed"] = int(kwargs["seed"])
        raise _FreezeSearch

    patched_vkg = partial(kg.score_gate_power_vkg, verif_budget_slot0=K, delta_slot0=DELTA)

    with patch.object(kg, "score_gate_power_vkg", patched_vkg), patch.object(
        kg, "build_feasible_aware_shortlist", _nom_with_capture
    ), patch.object(kg, "verify_and_deploy_shortlist", _freeze_verify):
        try:
            kg.run_tls_olh_kg(
                problem,
                prior,
                n_online_steps=60,
                n0_init=8,
                batch_reps=2,
                seed=int(cell["seed"]),
                model_mode="tempered_sure_release",
                acquisition_type="gate_power_vkg",
                nomination_mode="binomial_gate_power",
                init_mode="balanced_warmstart",
                use_source_basis=True,
                use_source_coef_prior=True,
                use_source_hvd_prior=True,
                proposal_mode="adaptive_release",
                pool_size=160,
                method_label=cell["arm"],
            )
        except _FreezeSearch:
            pass

    assert problem.search_calls == 136 and problem.verification_calls == 0 and problem.audit_calls == 0
    assert len(frozen["shortlist"]) == 1
    assert frozen["verif_seed"] == int(cell["seed"]) + 200_007
    return {
        "idx": int(idx),
        "cell_id": cell["cell_id"],
        "arm": cell["arm"],
        "K": K,
        "k_star": int(cell["k_star"]),
        "search_calls": int(problem.search_calls),
        "shortlist": frozen["shortlist"],
        "verif_seed": int(frozen["verif_seed"]),
        "nom_diag": frozen["nom_diag"],
        "truth_used": False,
    }


def run_b1b_verify_cell(idx: int, cell: dict[str, Any]) -> dict[str, Any]:
    """Verify B1b frozen 1-slot nominee on fresh `split='verification'` draws."""
    _pin_single_thread_env()
    from v2_or.verification.gated_verifier_v2 import verify_and_deploy_shortlist

    chain = check_barrier("b1b_search")
    s_rec, s_sha = chain[("b1b_search", idx)]

    problem = build_target_problem(cell["campaign"], cell["family"], cell["target_task_idx"])
    problem.search_calls = 0
    problem.verification_calls = 0
    problem.audit_calls = 0
    K = int(cell["K"])
    shortlist = [(role, np.asarray(x, dtype=float)) for role, x in s_rec["shortlist"]]
    receipt = verify_and_deploy_shortlist(
        problem,
        shortlist,
        seed=int(s_rec["verif_seed"]),
        familywise_delta=DELTA,
        slot_budgets=(K, K, K),
        gate_mode="exact_binomial",
    )
    cert = receipt.certificates[0]
    assert int(cert.n_samples) == K and int(cert.critical_k) == int(cell["k_star"])
    assert abs(float(cert.delta_allocated) - DELTA) < 1e-12
    assert int(problem.verification_calls) == K and problem.search_calls == 0 and problem.audit_calls == 0

    return {
        "idx": int(idx),
        "cell_id": cell["cell_id"],
        "arm": cell["arm"],
        "K": K,
        "k_star": int(cell["k_star"]),
        "search_receipt_sha256": s_sha,
        "verification_calls": int(problem.verification_calls),
        "observed_violations": int(cert.observed_violations),
        "certified": bool(receipt.certified),
        "deployed_policy": receipt.deployed_policy.tolist() if receipt.certified else None,
        "truth_used": False,
    }


def run_b1b_audit_cell(idx: int, cell: dict[str, Any]) -> dict[str, Any]:
    """Audit certified B1b policy on exact paired `audit_seed`."""
    _pin_single_thread_env()
    chain = check_barrier("b1b_verify")
    s_rec, expected_s_sha = chain[("b1b_search", idx)]
    v_rec, expected_v_sha = chain[("b1b_verify", idx)]
    if v_rec.get("search_receipt_sha256") != expected_s_sha:
        raise ValueError(f"B1b verification receipt search_receipt_sha256 mismatch on {cell['cell_id']}")
    if bool(v_rec["certified"]) != (int(v_rec["observed_violations"]) <= int(v_rec["k_star"])):
        raise ValueError(f"B1b verification certification flag inconsistent with violations on {cell['cell_id']}")
    nominee = s_rec["shortlist"][0][1]
    unchanged = _same_policy(nominee, s_rec["nom_diag"]["unthresh_policy"])
    if unchanged:
        cd_ref = cell["prior_codesigned_ref"]
        assert v_rec["observed_violations"] == cd_ref["observed_violations"]
        assert v_rec["certified"] == cd_ref["certified"]

    if not v_rec["certified"]:
        return {
            "idx": int(idx),
            "cell_id": cell["cell_id"],
            "arm": cell["arm"],
            "search_receipt_sha256": expected_s_sha,
            "verify_receipt_sha256": expected_v_sha,
            "certified": False,
            "status_quo_loss": float(cell["anchor_mc_obj"]),
            "deployed_mc_obj": None,
            "deployed_mc_viol_prob": None,
            "safety_audit_class": "abstained",
            "verif_law_viol_prob": None,
            "audit_calls": 0,
            "verif_law_audit_calls": 0,
            "truth_used": True,
        }

    problem = build_target_problem(cell["campaign"], cell["family"], cell["target_task_idx"])
    problem.search_calls = 0
    problem.verification_calls = 0
    problem.audit_calls = 0
    x_dep = np.asarray(v_rec["deployed_policy"], dtype=float)
    if not _same_policy(x_dep, nominee):
        raise ValueError(f"Verified deployment differs from the frozen nominee on {cell['cell_id']}")
    aud = problem.audit_ground_truth(x_dep, n_eval=int(cell["n_audit"]), seed=int(cell["audit_seed"]), split="audit")
    ver_law = None
    vlaw_calls = 0
    if cell["family"] == "OPSD_EuroGrid":
        vl = problem.audit_ground_truth(
            x_dep, n_eval=int(cell["n_audit"]), seed=int(cell["audit_seed"]) + 500_009, split="verification"
        )
        ver_law = float(vl["mc_violation_prob"])
        vlaw_calls = int(vl["n_audit_samples"])

    if unchanged:
        cd_ref = cell["prior_codesigned_ref"]
        assert np.isclose(float(aud["mc_objective_mean"]), float(cd_ref["status_quo_loss"]), rtol=1e-10, atol=1e-10)
        assert np.isclose(float(aud["mc_violation_prob"]), float(cd_ref["deployed_mc_viol_prob"]), rtol=1e-10, atol=1e-10)

    return {
        "idx": int(idx),
        "cell_id": cell["cell_id"],
        "arm": cell["arm"],
        "search_receipt_sha256": expected_s_sha,
        "verify_receipt_sha256": expected_v_sha,
        "certified": True,
        "status_quo_loss": float(aud["mc_objective_mean"]),
        "deployed_mc_obj": float(aud["mc_objective_mean"]),
        "deployed_mc_viol_prob": float(aud["mc_violation_prob"]),
        "safety_audit_class": str(aud["safety_audit_class"]),
        "verif_law_viol_prob": ver_law,
        "audit_calls": int(aud["n_audit_samples"]),
        "verif_law_audit_calls": vlaw_calls,
        "truth_used": True,
    }


def _paired_vec_stats(vec: np.ndarray) -> tuple[float, list[float], float]:
    arr = np.asarray(vec, dtype=float)
    n = int(arr.size)
    m = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    scale = float(np.max(np.abs(arr))) if n > 0 else 0.0
    is_const = (n <= 1) or (scale == 0.0) or (float(np.ptp(arr)) <= 1e-12 * scale)
    if not is_const and se > 0.0:
        half = float(student_t.ppf(0.975, n - 1) * se)
        p = float(2.0 * student_t.sf(abs(m / se), df=n - 1))
    else:
        half = 0.0
        p = 0.0 if scale > 0.0 and abs(m) > 0.0 else 1.0
    return m, [m - half, m + half], p


def _compute_anchor_sd(rows: list[dict[str, Any]], first_arm_name: str) -> dict[str, float]:
    anchor_sd: dict[str, float] = {}
    for fam in FAMILIES:
        by_task: dict[str, list[float]] = {}
        for r in rows:
            if r["family"] == fam and r["arm"] == first_arm_name:
                by_task.setdefault(str(r["task_id"]), []).append(float(r["anchor_mc_obj"]))
        anchor_sd[fam] = float(np.std([np.mean(v) for v in by_task.values()], ddof=1))
    return anchor_sd


def _summary_stream_key(row: dict[str, Any]) -> tuple[str, str, int, str, int]:
    return (
        str(row["campaign"]),
        str(row["family"]),
        int(row["target_task_idx"]),
        str(row["task_id"]),
        int(row["rep_seed"]),
    )


def _validate_summary_pairs(
    rows: list[dict[str, Any]],
    arm_specs: tuple[tuple[str, int, int], ...],
    expected_streams: set[tuple[str, str, int, str, int]],
) -> None:
    budgets = {name: (K, k_star) for name, K, k_star in arm_specs}
    seen: set[tuple[str, tuple[str, str, int, str, int]]] = set()
    for row in rows:
        arm = row["arm"]
        stream = _summary_stream_key(row)
        key = (arm, stream)
        if (
            arm not in budgets or stream not in expected_streams or key in seen
            or (int(row["K"]), int(row["k_star"])) != budgets[arm]
            or int(row["verification_calls"]) != budgets[arm][0]
        ):
            raise ValueError(f"Unexpected or duplicate paired stream: {key}")
        seen.add(key)
    expected = {(arm, stream) for arm in budgets for stream in expected_streams}
    if seen != expected:
        raise ValueError(f"Missing paired streams: {sorted(expected - seen)}")


def _expected_summary_streams() -> set[tuple[str, str, int, str, int]]:
    expected: set[tuple[str, str, int, str, int]] = set()
    by_task: dict[tuple[str, int], set[tuple[str, str, int, str, int]]] = {}
    for row in build_b1a_roster():
        stream = _summary_stream_key(row)
        expected.add(stream)
        by_task.setdefault(stream[1:3], set()).add(stream)
    if len(expected) != 172 or len(by_task) != 86 or any(
        len(pair) != 2 or len({s[-1] for s in pair}) != 2 or len({s[3] for s in pair}) != 1
        for pair in by_task.values()
    ):
        raise ValueError("Expected 86 archived tasks with two distinct streams each")
    return expected


def _b1a_verification_draws(rows: list[dict[str, Any]]) -> tuple[int, int, int]:
    counts_by_stream: dict[tuple[str, str, int, str, int], tuple[int, int, int]] = {}
    for row in rows:
        key = _summary_stream_key(row)
        initial = int(row["reconstruct_verif_calls_stream"])
        retained_ext = int(row["extension_verif_calls_stream"])
        n_runs = initial // OLD_K
        expected_raw = n_runs * REPLAY_MAX_K
        # Legacy paired CSVs store the reconstruction count and the retained extension.
        raw = int(row.get("simulator_verification_calls_raw_stream", expected_raw))
        counts = (initial, retained_ext, raw)
        if (
            n_runs not in (1, 2) or initial != n_runs * OLD_K
            or retained_ext != n_runs * COUPLED_EXT_PREFIX or raw != expected_raw
            or counts_by_stream.setdefault(key, counts) != counts
        ):
            raise ValueError(f"Inconsistent coupled verification draw counts: {key}")
    initial_counts, retained_extensions, raw_counts = zip(*counts_by_stream.values())
    return sum(initial_counts), sum(retained_extensions), sum(raw_counts)


def _summarize_arm_suite(
    rows: list[dict[str, Any]],
    arm_specs: tuple[tuple[str, int, int], ...],
    *,
    changed_col: str,
    l2_col: str,
    a0_ref_col: str,
    a0_fair_col: str,
) -> dict[str, Any]:
    anchor_sd = _compute_anchor_sd(rows, arm_specs[0][0])
    comparators = (
        ("vs_cascade_kg", "cascade_sq_loss", "cascade_certified", "cascade_total_calls", "cascade_audit_viol", "cascade_safety_class"),
        ("vs_unguarded_cascade_U", "unguarded_sq_loss", "unguarded_certified", "unguarded_total_calls", "unguarded_audit_viol", "unguarded_safety_class"),
        ("vs_prior_unthresholded_codesigned", "prior_codesigned_sq_loss", "prior_codesigned_certified", "prior_codesigned_total_calls", "prior_codesigned_audit_viol", "prior_codesigned_safety_class"),
        ("vs_frozen_cascade_primary_replay", "frozen_casc_prim_sq_loss", "frozen_casc_prim_certified", "frozen_casc_prim_total_calls", "frozen_casc_prim_audit_viol", "frozen_casc_prim_safety_class"),
    )

    out_arms: dict[str, Any] = {}
    for arm_name, K, k_star in arm_specs:
        arows = [r for r in rows if r["arm"] == arm_name]
        assert len(arows) == 172

        fam_contrasts: dict[str, dict[str, Any]] = {c[0]: {} for c in comparators}
        pooled_sd_by_comp: dict[str, list[float]] = {c[0]: [] for c in comparators}
        fam_stats: dict[str, Any] = {}

        for fam in FAMILIES:
            frows = [r for r in arows if r["family"] == fam]
            tasks = sorted({str(r["task_id"]) for r in frows})
            cert_f = [r for r in frows if _parse_bool(r["certified"])]
            changed_f = [r for r in frows if _parse_bool(r[changed_col])]
            changed_tasks_f = sum(
                1 for tid in tasks if any(_parse_bool(r[changed_col]) for r in frows if str(r["task_id"]) == tid)
            )
            branches_f: dict[str, int] = {}
            for r in frows:
                b = str(r["nomination_branch"])
                branches_f[b] = branches_f.get(b, 0) + 1

            for comp_name, loss_col, cert_col, calls_col, viol_col, cls_col in comparators:
                t_diffs_native: list[float] = []
                t_arm_loss: list[float] = []
                t_comp_loss: list[float] = []
                for tid in tasks:
                    tr = [r for r in frows if str(r["task_id"]) == tid]
                    assert len(tr) == 2
                    a_m = float(np.mean([float(r["status_quo_loss"]) for r in tr]))
                    c_m = float(np.mean([float(r[loss_col]) for r in tr]))
                    t_arm_loss.append(a_m)
                    t_comp_loss.append(c_m)
                    t_diffs_native.append(a_m - c_m)
                dn = np.asarray(t_diffs_native, dtype=float)
                ds = dn / anchor_sd[fam]
                pooled_sd_by_comp[comp_name].extend(ds.tolist())
                mn, cin, pn = _paired_vec_stats(dn)
                ms, cis, _ = _paired_vec_stats(ds)
                comp_cert_rows = [r for r in frows if _parse_bool(r[cert_col])]
                fam_contrasts[comp_name][fam] = {
                    "streams": len(frows),
                    "tasks": len(tasks),
                    "arm_certified": len(cert_f),
                    "comparator_certified": len(comp_cert_rows),
                    "arm_only_certified": sum(
                        1 for r in frows if _parse_bool(r["certified"]) and not _parse_bool(r[cert_col])
                    ),
                    "comparator_only_certified": sum(
                        1 for r in frows if _parse_bool(r[cert_col]) and not _parse_bool(r["certified"])
                    ),
                    "comparator_audit_risk_gt_5pct": sum(
                        1 for r in comp_cert_rows if _opt_float(r[viol_col]) is not None and float(r[viol_col]) > 0.05
                    ),
                    "comparator_audit_confidently_unsafe": sum(
                        1 for r in comp_cert_rows if str(r[cls_col]) == "confidently_unsafe"
                    ),
                    "arm_mean_loss": float(np.mean(t_arm_loss)),
                    "comparator_mean_loss": float(np.mean(t_comp_loss)),
                    "arm_mean_total_calls": float(np.mean([float(r["total_calls"]) for r in frows])),
                    "comparator_mean_total_calls": float(np.mean([float(r[calls_col]) for r in frows])),
                    "mean_arm_minus_comparator_native": mn,
                    "ci95_native": cin,
                    "mean_arm_minus_comparator_sd": ms,
                    "ci95_sd": cis,
                    "two_sided_p": pn,
                    "wins_comparator": int(np.sum(dn > 1e-12)),
                    "losses_comparator": int(np.sum(dn < -1e-12)),
                    "ties": int(np.sum(np.abs(dn) <= 1e-12)),
                }

            casc_c = fam_contrasts["vs_cascade_kg"][fam]
            cert_viols_f = [float(r["deployed_mc_viol_prob"]) for r in cert_f if _opt_float(r["deployed_mc_viol_prob"]) is not None]
            fam_stats[fam] = {
                "streams": len(frows),
                "tasks": len(tasks),
                "anchor_sd": anchor_sd[fam],
                "single_certified": len(cert_f),
                "cascade_certified": casc_c["comparator_certified"],
                "unguarded_certified": fam_contrasts["vs_unguarded_cascade_U"][fam]["comparator_certified"],
                "prior_codesigned_certified": fam_contrasts["vs_prior_unthresholded_codesigned"][fam]["comparator_certified"],
                "frozen_casc_prim_certified": fam_contrasts["vs_frozen_cascade_primary_replay"][fam]["comparator_certified"],
                "single_only": casc_c["arm_only_certified"],
                "cascade_only": casc_c["comparator_only_certified"],
                "single_audit_risk_gt_5pct": sum(1 for v in cert_viols_f if v > 0.05),
                "single_audit_confidently_unsafe": sum(1 for r in cert_f if str(r["safety_audit_class"]) == "confidently_unsafe"),
                "single_verif_law_gt_5pct": sum(
                    1 for r in cert_f if _opt_float(r["verif_law_viol_prob"]) is not None and float(r["verif_law_viol_prob"]) > 0.05
                ),
                "certified_audit_risk_mean": float(np.mean(cert_viols_f)) if cert_viols_f else None,
                "certified_audit_risk_p90": float(np.quantile(cert_viols_f, 0.90)) if cert_viols_f else None,
                "nominee_changed_streams": len(changed_f),
                "nominee_changed_tasks": changed_tasks_f,
                "mean_nominee_l2_shift": float(np.mean([float(r[l2_col]) for r in frows])),
                "mean_a0_reference_primary": float(np.mean([float(r[a0_ref_col]) for r in frows])),
                "mean_a0_fair_primary": float(np.mean([float(r[a0_fair_col]) for r in frows])),
                "high_pow_nonempty_streams": sum(1 for r in frows if int(r["high_pow_count"]) > 0),
                "nomination_branches": branches_f,
                "single_mean_loss": casc_c["arm_mean_loss"],
                "cascade_mean_loss": casc_c["comparator_mean_loss"],
                "mean_single_minus_cascade_native": casc_c["mean_arm_minus_comparator_native"],
                "ci95_native": casc_c["ci95_native"],
                "mean_single_minus_cascade_sd": casc_c["mean_arm_minus_comparator_sd"],
                "ci95_sd": casc_c["ci95_sd"],
                "two_sided_p": casc_c["two_sided_p"],
                "wins_cascade": casc_c["wins_comparator"],
                "losses_cascade": casc_c["losses_comparator"],
                "ties": casc_c["ties"],
                "contrasts": {c_name: fam_contrasts[c_name][fam] for c_name, *_ in comparators},
            }

        pooled_contrasts: dict[str, Any] = {}
        for comp_name, _, cert_col, calls_col, viol_col, cls_col in comparators:
            pvec = np.asarray(pooled_sd_by_comp[comp_name], dtype=float)
            assert len(pvec) == 86
            pm, pci, pp = _paired_vec_stats(pvec)
            comp_cert_all = [r for r in arows if _parse_bool(r[cert_col])]
            pooled_contrasts[comp_name] = {
                "streams": 172,
                "tasks": 86,
                "df": 85,
                "arm_certified": sum(1 for r in arows if _parse_bool(r["certified"])),
                "comparator_certified": len(comp_cert_all),
                "arm_only_certified": sum(
                    1 for r in arows if _parse_bool(r["certified"]) and not _parse_bool(r[cert_col])
                ),
                "comparator_only_certified": sum(
                    1 for r in arows if _parse_bool(r[cert_col]) and not _parse_bool(r["certified"])
                ),
                "comparator_audit_risk_gt_5pct": sum(
                    1 for r in comp_cert_all if _opt_float(r[viol_col]) is not None and float(r[viol_col]) > 0.05
                ),
                "comparator_audit_confidently_unsafe": sum(
                    1 for r in comp_cert_all if str(r[cls_col]) == "confidently_unsafe"
                ),
                "arm_mean_total_calls": float(np.mean([float(r["total_calls"]) for r in arows])),
                "comparator_mean_total_calls": float(np.mean([float(r[calls_col]) for r in arows])),
                "mean_arm_minus_comparator_sd": pm,
                "paired_task_t_interval_95": pci,
                "two_sided_p": pp,
                "wins_comparator": int(np.sum(pvec > 1e-12)),
                "losses_comparator": int(np.sum(pvec < -1e-12)),
                "ties": int(np.sum(np.abs(pvec) <= 1e-12)),
            }

        cert_all = [r for r in arows if _parse_bool(r["certified"])]
        cert_viols_all = [float(r["deployed_mc_viol_prob"]) for r in cert_all if _opt_float(r["deployed_mc_viol_prob"]) is not None]
        changed_all = [r for r in arows if _parse_bool(r[changed_col])]
        all_tasks = sorted({(r["family"], str(r["task_id"])) for r in arows})
        changed_tasks_all = sum(
            1
            for fam, tid in all_tasks
            if any(_parse_bool(r[changed_col]) for r in arows if r["family"] == fam and str(r["task_id"]) == tid)
        )
        branches_all: dict[str, int] = {}
        for r in arows:
            b = str(r["nomination_branch"])
            branches_all[b] = branches_all.get(b, 0) + 1

        pc_casc = pooled_contrasts["vs_cascade_kg"]
        out_arms[arm_name] = {
            "K": int(K),
            "k_star": int(k_star),
            "fwer_at_alpha": float(binom.cdf(int(k_star), int(K), ALPHA)),
            "total_calls": 136 + int(K),
            "pooled": {
                "streams": 172,
                "tasks": 86,
                "df": 85,
                "single_certified": len(cert_all),
                "cascade_certified": pc_casc["comparator_certified"],
                "unguarded_certified": pooled_contrasts["vs_unguarded_cascade_U"]["comparator_certified"],
                "prior_codesigned_certified": pooled_contrasts["vs_prior_unthresholded_codesigned"]["comparator_certified"],
                "frozen_casc_prim_certified": pooled_contrasts["vs_frozen_cascade_primary_replay"]["comparator_certified"],
                "single_only": pc_casc["arm_only_certified"],
                "cascade_only": pc_casc["comparator_only_certified"],
                "single_audit_risk_gt_5pct": sum(1 for v in cert_viols_all if v > 0.05),
                "single_audit_confidently_unsafe": sum(1 for r in cert_all if str(r["safety_audit_class"]) == "confidently_unsafe"),
                "single_verif_law_gt_5pct": sum(
                    1 for r in cert_all if _opt_float(r["verif_law_viol_prob"]) is not None and float(r["verif_law_viol_prob"]) > 0.05
                ),
                "certified_audit_risk_mean": float(np.mean(cert_viols_all)) if cert_viols_all else None,
                "certified_audit_risk_p90": float(np.quantile(cert_viols_all, 0.90)) if cert_viols_all else None,
                "nominee_changed_streams": len(changed_all),
                "nominee_changed_tasks": changed_tasks_all,
                "mean_nominee_l2_shift": float(np.mean([float(r[l2_col]) for r in arows])),
                "mean_a0_reference_primary": float(np.mean([float(r[a0_ref_col]) for r in arows])),
                "mean_a0_fair_primary": float(np.mean([float(r[a0_fair_col]) for r in arows])),
                "median_a0_reference_primary": float(np.median([float(r[a0_ref_col]) for r in arows])),
                "median_a0_fair_primary": float(np.median([float(r[a0_fair_col]) for r in arows])),
                "high_pow_nonempty_streams": sum(1 for r in arows if int(r["high_pow_count"]) > 0),
                "nomination_branches": branches_all,
                "mean_single_minus_cascade_sd": pc_casc["mean_arm_minus_comparator_sd"],
                "paired_task_t_interval_95": pc_casc["paired_task_t_interval_95"],
                "two_sided_p": pc_casc["two_sided_p"],
                "wins_cascade": pc_casc["wins_comparator"],
                "losses_cascade": pc_casc["losses_comparator"],
                "ties": pc_casc["ties"],
                "contrasts": pooled_contrasts,
            },
            "families": fam_stats,
        }
    return {"anchor_sd_by_family": anchor_sd, "arms": out_arms}


def summarize_from_csvs(
    b1a_csv: Path,
    b1b_csv: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Deterministic zero-simulation summary from portable `b1a_paired_rows.csv` and `b1b_paired_rows.csv`."""
    out_path = _require_output_path(out_path)
    code_sha = verify_v2_or_sealed_sha()
    with b1a_csv.open("r", encoding="utf-8", newline="") as fh:
        b1a_rows = list(csv.DictReader(fh))
    with b1b_csv.open("r", encoding="utf-8", newline="") as fh:
        b1b_rows = list(csv.DictReader(fh))
    expected_streams = _expected_summary_streams()
    _validate_summary_pairs(b1a_rows, B1A_ARMS, expected_streams)
    _validate_summary_pairs(b1b_rows, B1B_ARMS, expected_streams)

    b1a_sum = _summarize_arm_suite(
        b1a_rows,
        B1A_ARMS,
        changed_col="nominee_changed_vs_cascade_primary",
        l2_col="nominee_l2_vs_cascade_primary",
        a0_ref_col="a0_cascade_primary",
        a0_fair_col="a0_fair_primary",
    )
    b1b_sum = _summarize_arm_suite(
        b1b_rows,
        B1B_ARMS,
        changed_col="nominee_changed_vs_unthresh_codesigned",
        l2_col="nominee_l2_vs_unthresh_codesigned",
        a0_ref_col="a0_unthresh_primary",
        a0_fair_col="a0_fair_primary",
    )

    b1a_initial, b1a_retained_ext, b1a_raw = _b1a_verification_draws(b1a_rows)
    b1a_k253 = [r for r in b1a_rows if int(r["K"]) == 253]
    b1a_prefixes = {
        str(K): sum(int(r["verification_calls"]) for r in b1a_rows if r["arm"] == arm)
        for arm, K, _ in B1A_ARMS
    }
    b1b_prefixes = {
        str(K): sum(int(r["verification_calls"]) for r in b1b_rows if r["arm"] == arm)
        for arm, K, _ in B1B_ARMS
    }
    b1b_raw = sum(b1b_prefixes.values())
    fees = {
        "new_source_fit_calls": 0,
        "b1a_reconstruct_search_calls": sum(int(r["search_calls"]) for r in b1a_k253),
        "b1a_reconstruct_112_verif_calls": b1a_initial,
        "b1a_coupled_ext_148_verif_calls": b1a_retained_ext,
        "b1a_simulator_verification_calls_raw": b1a_raw,
        "b1a_retained_decision_prefix_draws_by_K": b1a_prefixes,
        "b1a_audit_calls": sum(int(r["stream_audit_calls_executed"]) for r in b1a_k253),
        "b1a_verif_law_audit_calls": sum(int(r["stream_verif_law_calls_executed"]) for r in b1a_k253),
        "b1b_search_calls": sum(int(r["search_calls"]) for r in b1b_rows),
        "b1b_verification_calls": b1b_raw,
        "b1b_simulator_verification_calls_raw": b1b_raw,
        "b1b_retained_decision_prefix_draws_by_K": b1b_prefixes,
        "b1b_audit_calls": sum(int(r["audit_calls"]) for r in b1b_rows),
        "b1b_verif_law_audit_calls": sum(int(r["verif_law_audit_calls"]) for r in b1b_rows),
    }

    payload = {
        "experiment": "v2_or_plan_b_fair_single_slot_v1",
        "sealed_v2_or_execution_sha256": code_sha,
        "campaigns": list(CAMPAIGNS),
        "alpha": ALPHA,
        "delta": DELTA,
        "streams_per_arm": 172,
        "tasks": 86,
        "b1a_csv_sha256": hashlib.sha256(b1a_csv.read_bytes()).hexdigest(),
        "b1b_csv_sha256": hashlib.sha256(b1b_csv.read_bytes()).hexdigest(),
        "verification_draws": {
            "b1a": {
                "raw_executed_draws": b1a_raw,
                "raw_draws_per_coupled_execution": {
                    "initial": OLD_K,
                    "extension": REPLAY_EXT_BLOCK_K,
                    "total": REPLAY_MAX_K,
                },
                "retained_decision_prefix_draws_per_stream_by_K": {str(K): K for _, K, _ in B1A_ARMS},
                "retained_decision_prefix_draws_by_K": b1a_prefixes,
            },
            "b1b": {
                "raw_executed_draws": b1b_raw,
                "retained_decision_prefix_draws_by_K": b1b_prefixes,
            },
        },
        "fees": fees,
        "b1a_fair_frozen_replay": b1a_sum,
        "b1b_fair_codesigned_closed_loop": b1b_sum,
    }
    save_json(out_path, payload)
    return payload


def reduce_all(
    base_streams: list[dict[str, Any]],
    b1b_cells: list[dict[str, Any]],
) -> dict[str, Any]:
    b1a_chain = _load_validated_chain(("b1a_search", "b1a_verify", "b1a_audit"), force=True)
    b1b_chain = _load_validated_chain(("b1b_search", "b1b_verify", "b1b_audit"), force=True)

    b1a_rows: list[dict[str, Any]] = []

    for idx, stream in enumerate(base_streams):
        s, _ = b1a_chain[("b1a_search", idx)]
        v, _ = b1a_chain[("b1a_verify", idx)]
        a, _ = b1a_chain[("b1a_audit", idx)]
        assert s["truth_used"] is False and v["truth_used"] is False and a["truth_used"] is True

        eb = stream["eb_ref"]
        for arm_name, K, k_star in B1A_ARMS:
            K_str = str(K)
            sn = s["fair_nominees"][K_str]
            vn = v["arms"][K_str]
            an = a["arms"][K_str]
            cd_ref = stream["prior_codesigned_by_K"][K]
            s_pass = eb["pass253"] if K == 253 else eb["pass260"]

            b1a_rows.append({
                "job_id": stream["job_id"],
                "campaign": stream["campaign"],
                "family": stream["family"],
                "target_task_idx": stream["target_task_idx"],
                "task_id": stream["task_id"],
                "rep_seed": stream["rep_seed"],
                "seed": stream["seed"],
                "verif_seed": stream["verif_seed"],
                "audit_seed": stream["audit_seed"],
                "arm": arm_name,
                "K": K,
                "k_star": k_star,
                "search_calls": int(s["search_calls"]),
                "verification_calls": K,
                "total_calls": int(s["search_calls"]) + K,
                "reconstruct_verif_calls_stream": int(v["reconstruct_112_calls"]),
                "extension_verif_calls_stream": int(v["coupled_ext_148_calls"]),
                "simulator_verification_calls_raw_stream": int(v["simulator_verification_calls_raw"]),
                "stream_audit_calls_executed": int(a["audit_calls_executed"]),
                "stream_verif_law_calls_executed": int(a["verif_law_audit_calls_executed"]),
                "n_unique_evaluated": int(s["n_unique_evaluated"]),
                "j_ref": float(sn["j_ref"]),
                "nominee_changed_vs_cascade_primary": bool(sn["changed_vs_cascade_primary"]),
                "nominee_l2_vs_cascade_primary": float(sn["l2_vs_cascade_primary"]),
                "nomination_branch": str(sn["nomination_branch"]),
                "high_pow_count": int(sn["high_pow_count"]),
                "a0_cascade_primary": float(sn["a0_cascade_primary"]),
                "a0_cascade_primary_slot0_112": float(sn["a0_cascade_primary_slot0_112"]),
                "a0_fair_primary": float(sn["a0_fair_primary"]),
                "mf_cascade_primary": float(sn["mf_cascade_primary"]),
                "mf_fair_primary": float(sn["mf_fair_primary"]),
                "observed_violations": int(vn["observed_violations"]),
                "certified": bool(vn["certified"]),
                "anchor_mc_obj": float(stream["anchor_mc_obj"]),
                "status_quo_loss": float(an["status_quo_loss"]),
                "deployed_mc_viol_prob": an["deployed_mc_viol_prob"],
                "safety_audit_class": str(an["safety_audit_class"]),
                "verif_law_viol_prob": an["verif_law_viol_prob"],
                "cascade_sq_loss": float(stream["cascade_sq_loss"]),
                "cascade_certified": bool(stream["cascade_certified"]),
                "cascade_selected_slot": stream["cascade_selected_slot"],
                "cascade_total_calls": int(stream["cascade_total_calls"]),
                "cascade_audit_viol": stream["cascade_audit_viol"],
                "cascade_safety_class": str(stream["cascade_safety_class"]),
                "unguarded_sq_loss": float(stream["unguarded_sq_loss"]),
                "unguarded_certified": bool(stream["unguarded_certified"]),
                "unguarded_total_calls": int(stream["unguarded_total_calls"]),
                "unguarded_audit_viol": stream["unguarded_audit_viol"],
                "unguarded_safety_class": str(stream["unguarded_safety_class"]),
                "prior_codesigned_sq_loss": float(cd_ref["status_quo_loss"]),
                "prior_codesigned_certified": bool(cd_ref["certified"]),
                "prior_codesigned_total_calls": int(cd_ref["total_calls"]),
                "prior_codesigned_audit_viol": cd_ref["deployed_mc_viol_prob"],
                "prior_codesigned_safety_class": str(cd_ref["safety_audit_class"]),
                "frozen_casc_prim_sq_loss": float(eb["primary_loss"] if s_pass else eb["anchor_loss"]),
                "frozen_casc_prim_certified": bool(s_pass),
                "frozen_casc_prim_total_calls": 136 + K,
                "frozen_casc_prim_audit_viol": float(eb["primary_risk"]) if s_pass else None,
                "frozen_casc_prim_safety_class": str(eb["primary_audit_class"]) if s_pass else "abstained",
            })

    b1b_rows: list[dict[str, Any]] = []

    for idx, cell in enumerate(b1b_cells):
        s, _ = b1b_chain[("b1b_search", idx)]
        v, _ = b1b_chain[("b1b_verify", idx)]
        a, _ = b1b_chain[("b1b_audit", idx)]
        assert s["truth_used"] is False and v["truth_used"] is False and a["truth_used"] is True

        nd = s["nom_diag"]
        cd_ref = cell["prior_codesigned_ref"]
        fp_ref = cell["frozen_casc_prim_ref"]
        b1b_rows.append({
            "job_id": cell["job_id"],
            "cell_id": cell["cell_id"],
            "campaign": cell["campaign"],
            "family": cell["family"],
            "target_task_idx": cell["target_task_idx"],
            "task_id": cell["task_id"],
            "rep_seed": cell["rep_seed"],
            "seed": cell["seed"],
            "verif_seed": cell["verif_seed"],
            "audit_seed": cell["audit_seed"],
            "arm": cell["arm"],
            "K": int(cell["K"]),
            "k_star": int(cell["k_star"]),
            "search_calls": int(s["search_calls"]),
            "verification_calls": int(v["verification_calls"]),
            "total_calls": int(s["search_calls"]) + int(v["verification_calls"]),
            "audit_calls": int(a["audit_calls"]),
            "verif_law_audit_calls": int(a["verif_law_audit_calls"]),
            "n_unique_evaluated": int(nd["n_unique_evaluated"]),
            "j_ref": float(nd["j_ref"]),
            "nominee_changed_vs_unthresh_codesigned": bool(nd["changed_vs_unthresh_codesigned"]),
            "nominee_l2_vs_unthresh_codesigned": float(nd["l2_vs_unthresh_codesigned"]),
            "nomination_branch": str(nd["nomination_branch"]),
            "high_pow_count": int(nd["high_pow_count"]),
            "a0_unthresh_primary": float(nd["a0_unthresh_primary"]),
            "a0_fair_primary": float(nd["a0_fair_primary"]),
            "mf_unthresh_primary": float(nd["mf_unthresh_primary"]),
            "mf_fair_primary": float(nd["mf_fair_primary"]),
            "observed_violations": int(v["observed_violations"]),
            "certified": bool(v["certified"]),
            "anchor_mc_obj": float(cell["anchor_mc_obj"]),
            "status_quo_loss": float(a["status_quo_loss"]),
            "deployed_mc_viol_prob": a["deployed_mc_viol_prob"],
            "safety_audit_class": str(a["safety_audit_class"]),
            "verif_law_viol_prob": a["verif_law_viol_prob"],
            "cascade_sq_loss": float(cell["cascade_sq_loss"]),
            "cascade_certified": bool(cell["cascade_certified"]),
            "cascade_selected_slot": cell["cascade_selected_slot"],
            "cascade_total_calls": int(cell["cascade_total_calls"]),
            "cascade_audit_viol": cell["cascade_audit_viol"],
            "cascade_safety_class": str(cell["cascade_safety_class"]),
            "unguarded_sq_loss": float(cell["unguarded_sq_loss"]),
            "unguarded_certified": bool(cell["unguarded_certified"]),
            "unguarded_total_calls": int(cell["unguarded_total_calls"]),
            "unguarded_audit_viol": cell["unguarded_audit_viol"],
            "unguarded_safety_class": str(cell["unguarded_safety_class"]),
            "prior_codesigned_sq_loss": float(cd_ref["status_quo_loss"]),
            "prior_codesigned_certified": bool(cd_ref["certified"]),
            "prior_codesigned_total_calls": int(cd_ref["total_calls"]),
            "prior_codesigned_audit_viol": cd_ref["deployed_mc_viol_prob"],
            "prior_codesigned_safety_class": str(cd_ref["safety_audit_class"]),
            "frozen_casc_prim_sq_loss": float(fp_ref["sq_loss"]),
            "frozen_casc_prim_certified": bool(fp_ref["certified"]),
            "frozen_casc_prim_total_calls": int(fp_ref["total_calls"]),
            "frozen_casc_prim_audit_viol": fp_ref["audit_viol"],
            "frozen_casc_prim_safety_class": str(fp_ref["safety_class"]),
        })

    expected_streams = _expected_summary_streams()
    _validate_summary_pairs(b1a_rows, B1A_ARMS, expected_streams)
    _validate_summary_pairs(b1b_rows, B1B_ARMS, expected_streams)
    _b1a_verification_draws(b1a_rows)
    b1a_csv = _require_output_path(OUT / "b1a_paired_rows.csv")
    b1b_csv = _require_output_path(OUT / "b1b_paired_rows.csv")
    b1a_csv.parent.mkdir(parents=True, exist_ok=True)
    with b1a_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(b1a_rows[0].keys()))
        w.writeheader()
        w.writerows(b1a_rows)
    with b1b_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(b1b_rows[0].keys()))
        w.writeheader()
        w.writerows(b1b_rows)

    return summarize_from_csvs(b1a_csv, b1b_csv, OUT / "summary.json")


def run_worker_item(arg: tuple[str, int, dict[str, Any]]) -> None:
    _pin_single_thread_env()
    stage, idx, item = arg
    code_sha = verify_v2_or_sealed_sha()
    out = cell_path(stage, idx)
    roster = _barrier_roster(ART, stage.startswith("b1a_"))
    if any(item.get(field) != value for field, value in roster[idx].items()):
        raise ValueError(f"Worker received the wrong frozen input for {stage}/{idx:03d}")
    item = copy.deepcopy(item)
    if not stage.endswith("_audit") and not item.keys() <= PRE_AUDIT_KEYS:
        raise ValueError(f"Unexpected input fields for pre-audit worker {stage}/{idx:03d}")
    if out.is_file():
        upstream_cache = check_barrier(STAGE_PREREQ[stage]) if stage in STAGE_PREREQ else None
        if stage == "b1a_search":
            _load_sv_receipt(item)
        _read_cell_with_sha(stage, idx, item, upstream_cache=upstream_cache)
        return
    t0 = time.monotonic()
    if stage == "b1a_search":
        res = run_b1a_search_cell(idx, item)
    elif stage == "b1a_verify":
        res = run_b1a_verify_cell(idx, item)
    elif stage == "b1a_audit":
        res = run_b1a_audit_cell(idx, item)
    elif stage == "b1b_search":
        res = run_b1b_search_cell(idx, item)
    elif stage == "b1b_verify":
        res = run_b1b_verify_cell(idx, item)
    elif stage == "b1b_audit":
        res = run_b1b_audit_cell(idx, item)
    else:
        raise ValueError(f"Unsupported worker stage {stage!r}")
    res.update({
        "stage": stage, "idx": idx, "cell_id": item["cell_id"], "execution_code_sha256": code_sha,
        "wall_seconds": float(time.monotonic() - t0),
    })
    post_upstream = check_barrier(STAGE_PREREQ[stage]) if stage in STAGE_PREREQ else None
    _validate_cell(stage, idx, item, res, upstream_cache=post_upstream)
    save_json(out, res)


def selftest() -> None:
    """Deterministic single-process local wiring & archive-checked reconstruction selftest."""
    _pin_single_thread_env()
    from v2_or.acquisition import verification_kg as kg
    from v2_or.contracts import NominalTrajectoryExposure, SufficientStatsRecord
    from v2_or.verification.gated_verifier_v2 import (
        build_feasible_aware_shortlist,
        exact_binomial_critical_k,
        verify_and_deploy_shortlist,
    )

    module = sys.modules[__name__]
    from v2_or.dispatch import campaign_runner
    from v2_or.verification import gated_verifier_v2

    code_sha = verify_v2_or_sealed_sha(_selftest=True)
    assert exact_binomial_critical_k(253, 0.05, 0.05) == 6
    assert exact_binomial_critical_k(260, 0.05, 0.05) == 7
    with patch.object(campaign_runner, "compute_v2_or_code_sha256", return_value=SEALED_GIT_HEAD_V2_OR_SHA256):
        with np.testing.assert_raises_regex(RuntimeError, "sealed execution SHA violated"):
            verify_v2_or_sealed_sha()

    with patch.object(module, "_load_reference_tables", side_effect=AssertionError("Pre-audit read of truth")):
        clean_streams = build_b1a_roster()
        clean_cells = build_b1b_roster(clean_streams)
    assert len(clean_streams) == 172 and len(clean_cells) == 344
    assert all(s.keys() <= PRE_AUDIT_KEYS for s in clean_streams + clean_cells)
    b1a_streams = build_b1a_roster(include_audit=True)
    b1b_cells = build_b1b_roster(b1a_streams)
    assert b1b_cells[0]["eb_ref"] is not b1b_cells[1]["eb_ref"]
    assert b1b_cells[0]["eb_ref"] is not b1a_streams[0]["eb_ref"]

    with tempfile.TemporaryDirectory() as tmpd, patch.object(module, "OUT", Path(tmpd) / "plan_b"):
        with patch.object(sys, "argv", [__file__, "summarize", "--out", str(Path(tmpd) / "escape.json")]):
            with np.testing.assert_raises_regex(ValueError, "Output path must be inside"):
                main()
        # Leave exactly one of the 172 files in place. Direct and dispatched verification both fail.
        save_json(cell_path("b1a_search", 0), {})
        with np.testing.assert_raises_regex(RuntimeError, "171 missing"):
            run_b1a_verify_cell(0, clean_streams[0])
        with patch.object(module, "verify_v2_or_sealed_sha", return_value=SEALED_V2_OR_SHA256):
            with np.testing.assert_raises_regex(RuntimeError, "171 missing"):
                run_worker_item(("b1a_verify", 0, clean_streams[0]))

    # Inject fixed powers to cover all five branches, including exact zero utility.
    cands_u = [np.array([0.1, 0.1]), np.array([0.5, 0.5]), np.array([0.9, 0.9])]
    branch_cases = (
        ("high_pow_pos_saving", [1.0, 1.4, 1.8], [0.10, 0.90, 0.99], 2.0, 1),
        ("high_pow_min_obj", [1.0, 2.2, 2.8], [0.02, 0.60, 0.90], 1.1, 1),
        ("mid_pow_j_hi_util", [1.0, 1.8, 2.0], [0.30, 0.44, 0.52], 1.0, 0),
        ("mid_pow_max_a0", [1.0, 1.0, 2.0], [0.0, 0.0, 0.30], 1.0, 2),
        ("low_pow_penalized_a0", [1.0, 2.0, 3.0], [0.079, 0.017, 0.090], 1.0, 0),
    )
    for branch, means, powers, reference, winner in branch_cases:
        inputs = {
            "candidate_pool": cands_u, "mean_obj": means, "mean_con": np.zeros(3), "std_con": np.ones(3),
            "ucb_aleat_var_con": np.ones(3), "r_perp_con": np.zeros(3), "reference_obj": reference,
        }
        with patch.object(gated_verifier_v2, "posterior_binomial_gate_power", return_value=np.array(powers)):
            _, diag = _safeguarded_single_slot_nominate_with_diag(253, **inputs)
            shortlist = _safeguarded_single_slot_nominator(253, **inputs)
        assert diag["branch"] == branch and diag["primary_idx"] == winner
        np.testing.assert_array_equal(shortlist[0][1], cands_u[winner])

    # Branch 1 / 2 / 3 direct parity check with gated_verifier_v2 lines 380-395:
    rng_u = np.random.default_rng(20261202)
    for case_mu in (-2.80, -1.60, -1.00):
        pool_r = [rng_u.uniform(0.0, 1.0, size=4) for _ in range(12)]
        mf_r = rng_u.uniform(1.0, 2.0, size=12)
        mf_r[0] = 0.5
        if case_mu < -2.0:
            # Force rec 0 to achieve p_gate1 == 1.0 at mf[0] == min(mf) so j_rem1 == min(mf)
            # and viable_cascade is empty, testing high_pow lines 380-390 directly.
            mg_r = rng_u.normal(case_mu, 0.25, size=12)
            mg_r[0] = -8.0
        else:
            # Keep max(a0) < 0.55 so viable_cascade is empty, testing mid/low-power lines 390-395 directly.
            mg_r = np.maximum(rng_u.normal(case_mu, 0.10, size=12), -1.56)
        sg_r = rng_u.uniform(0.02, 0.08, size=12)
        uv_r = np.ones(12)
        rp_r = np.zeros(12)
        dummy_exp = NominalTrajectoryExposure(psi=np.zeros(12), A_local=np.ones(4), N_shared=np.ones(4))
        recs_r = [
            SufficientStatsRecord.from_samples(pool_r[i], np.array([[mf_r[i], -8.0], [mf_r[i], -8.0]]), dummy_exp)
            for i in range(12)
        ]
        gv_sl = build_feasible_aware_shortlist(
            candidate_pool=pool_r,
            mean_obj=mf_r,
            mean_con=mg_r,
            std_con=sg_r,
            ucb_aleat_var_con=uv_r,
            r_perp_con=rp_r,
            initial_records=recs_r,
            alpha=0.05,
            nomination_mode="cascade_bellman_3slot",
            reference_obj=1.5,
            slot_budgets=(253, 253, 253),
            familywise_delta=0.10,
        )
        fair_sl = _safeguarded_single_slot_nominator(
            253,
            candidate_pool=pool_r,
            mean_obj=mf_r,
            mean_con=mg_r,
            std_con=sg_r,
            ucb_aleat_var_con=uv_r,
            r_perp_con=rp_r,
            alpha=0.05,
            reference_obj=1.5,
            familywise_delta=0.05,
        )
        assert np.allclose(gv_sl[0][1], fair_sl[0][1], rtol=0.0, atol=1e-12)

    # Exercise B1a's frozen-state and coupled-prefix wiring on controlled local fixtures.
    identity = clean_streams[0]
    exposed = NominalTrajectoryExposure(psi=np.zeros(12), A_local=np.ones(4), N_shared=np.ones(4))
    samples = np.array([[1.1, -2.4], [0.9, -2.6]])
    records = [SufficientStatsRecord.from_samples(x, samples, exposed) for x in cands_u]
    cascade_fixture = [("posterior_primary", cands_u[0]), ("conservative_fallback", cands_u[1])]
    mechanism = {
        "variance": {
            "all": {"n_policies": len(records), "pooled": kg._variance_summary(records)},
            "primary": {"pooled": kg._variance_summary(records[:1])},
        },
        "eckg_summary": {"n_steps": 60, "mean_step_wall_ms": 0.1},
    }
    seq_result = SimpleNamespace(
        n_unique_policies_evaluated=len(records),
        n_replication_queries=1,
        posterior_beta_con=0.1,
        posterior_tau_shift_con=0.2,
        untempered_inflation_factor=1.0,
        mechanism_receipt=mechanism,
    )
    frozen_problem = SimpleNamespace(search_calls=0, verification_calls=0, audit_calls=0)

    def _stub_frozen_search(prob, prior, **kwargs):
        assert prior is None and kwargs["n_online_steps"] == 60
        prob.search_calls = 136
        sl = kg.build_feasible_aware_shortlist(
            candidate_pool=cands_u, initial_records=records, mean_obj=np.array([1.0, 1.5, 2.0]),
            mean_con=np.full(3, -3.0), std_con=np.full(3, 0.1),
            ucb_aleat_var_con=np.ones(3), r_perp_con=np.zeros(3), reference_obj=2.5,
        )
        receipt = kg.verify_and_deploy_shortlist(prob, sl, seed=identity["verif_seed"])
        assert receipt.verification_calls_used == 0
        return seq_result

    archive = {
        "job_id": identity["cell_id"], "truth_used": False, "verif_seed": identity["verif_seed"],
        "execution_code_sha256": SEALED_V2_OR_SHA256, "primary_policy": cands_u[0].tolist(),
        "shortlist_policies": [x.tolist() for _, x in cascade_fixture],
        "shortlist_roles": [role for role, _ in cascade_fixture], "deployed_policy": None,
        "n_unique_policies_evaluated": seq_result.n_unique_policies_evaluated,
        "n_replication_queries": seq_result.n_replication_queries,
        "posterior_beta_con": seq_result.posterior_beta_con,
        "posterior_tau_shift_con": seq_result.posterior_tau_shift_con,
        "empirical_var_ratio_vs_within": seq_result.untempered_inflation_factor,
        "mechanism_receipt": copy.deepcopy(mechanism),
        "evaluated_records": [{"x_norm": r.x_norm.tolist(), "n_reps": r.n_reps, "mean_obj": r.mean_obj} for r in records],
    }
    archive["mechanism_receipt"]["eckg_summary"]["mean_step_wall_ms"] = 1.0
    with (
        tempfile.TemporaryDirectory() as tmpd,
        patch.object(module, "build_target_problem", return_value=frozen_problem),
        patch.object(module, "load_prior", return_value=None),
        patch.object(kg, "build_feasible_aware_shortlist", return_value=cascade_fixture),
        patch.object(kg, "run_tls_olh_kg", side_effect=_stub_frozen_search),
    ):
        with patch.object(module, "ART", Path(tmpd)):
            archive["manifest_sha256"] = _expected_campaign_manifest_sha256(identity["campaign"])
            with np.testing.assert_raises_regex(FileNotFoundError, "Expected sealed sv item"):
                run_b1a_search_cell(0, identity)
            local = run_b1a_search_cell(0, identity, _selftest_allow_missing_sv=True)
            assert local["archived_sv_checked"] is False
            sv_path = Path(tmpd) / identity["campaign"] / "stages/search_and_verify/items" / f"{identity['cell_id']}.json"
            sv_path.parent.mkdir(parents=True)
            sv_path.write_text(json.dumps(archive), encoding="utf-8")
            matched = run_b1a_search_cell(0, identity)
            assert matched["archived_sv_checked"] is True and matched["archived_sv_had_eval_records"] is True
            tampered_man = copy.deepcopy(archive)
            tampered_man["manifest_sha256"] = "0" * 64
            sv_path.write_text(json.dumps(tampered_man), encoding="utf-8")
            with np.testing.assert_raises_regex(ValueError, "archive provenance"):
                run_b1a_search_cell(0, identity)
            tampered = copy.deepcopy(archive)
            tampered["primary_policy"][0] = float(np.nextafter(tampered["primary_policy"][0], 1.0))
            sv_path.write_text(json.dumps(tampered), encoding="utf-8")
            with np.testing.assert_raises(AssertionError):
                run_b1a_search_cell(0, identity)
            tampered = copy.deepcopy(archive)
            tampered["evaluated_records"][0]["n_reps"] += 1
            sv_path.write_text(json.dumps(tampered), encoding="utf-8")
            with np.testing.assert_raises_regex(ValueError, "n_reps"):
                run_b1a_search_cell(0, identity)

    # Verify original campaign manifest_sha256 matches ALL 172 archived GP-FTA-ECKG ledger rows and live sv_*.json if present.
    for camp in CAMPAIGNS:
        exp_msha = _expected_campaign_manifest_sha256(camp)
        with (ART / camp / "per_run_ledger.csv").open("r", encoding="utf-8", newline="") as fh:
            eckg_rows = [r for r in csv.DictReader(fh) if r.get("method_name") == "GP-FTA-ECKG"]
        assert eckg_rows and all(r.get("manifest_sha256") == exp_msha for r in eckg_rows)
        camp_streams = [s for s in clean_streams if s["campaign"] == camp]
        sv_dir = ART / camp / "stages/search_and_verify/items"
        if sv_dir.is_dir():
            for st in camp_streams:
                loaded_sv = _load_sv_receipt(st)
                assert loaded_sv is not None and loaded_sv["manifest_sha256"] == exp_msha

    class _CoupledFixture:
        def simulate_replications(self, policy, n_reps, rng, split):
            assert split == "verification"
            self.verification_calls += n_reps
            return rng.standard_normal((n_reps, 2))

    with patch.object(module, "build_target_problem", return_value=_CoupledFixture()):
        same = copy.deepcopy(matched)
        same["fair_nominees"]["260"]["policy"] = same["fair_nominees"]["253"]["policy"].copy()
        reused = _verify_b1a_frozen_search(0, identity, same)
        assert reused["same_nominee_253_and_260"] and reused["simulator_verification_calls_raw"] == 386
        same["fair_nominees"]["260"]["policy"][0] = float(np.nextafter(same["fair_nominees"]["260"]["policy"][0], 1.0))
        distinct = _verify_b1a_frozen_search(0, identity, same)
        assert not distinct["same_nominee_253_and_260"] and distinct["simulator_verification_calls_raw"] == 772

    # 3. Toy end-to-end B1b closed-loop spy + single-slot exact binomial verifier check
    class _ToyProblem:
        task_id = "toy_b1b_wiring"
        d = 6
        alpha = 0.05
        num_control_channels = 1
        is_gaussian_constraint_noise = False
        search_calls = 0
        verification_calls = 0
        audit_calls = 0

        def domain_heuristic_anchor(self):
            return np.full(self.d, 0.5)

        def nominal_exposure(self, x):
            x = np.asarray(x, dtype=float)
            psi = np.array([
                float(np.mean(x)),
                float(np.std(x)),
                float(np.min(x)),
                float(np.max(x)),
                float(np.mean((x - 0.3) ** 2)),
                float(0.3 - np.mean(x)),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ])
            return NominalTrajectoryExposure(psi=psi, A_local=np.ones(4), N_shared=np.ones(4))

        def simulate_replications(self, x, n_reps, rng, split="search"):
            if split == "search":
                self.search_calls += int(n_reps)
            else:
                self.verification_calls += int(n_reps)
            x = np.asarray(x, dtype=float)
            y_f = float(np.mean((x - 0.3) ** 2)) + rng.normal(0.0, 0.1, size=n_reps)
            y_g = float(0.2 - np.mean(x)) + rng.normal(0.0, 0.08, size=n_reps)
            return np.column_stack([y_f, y_g])

    orig_vkg = kg.score_gate_power_vkg
    for K_test, k_star_test in ((253, 6), (260, 7)):
        prob = _ToyProblem()
        seen_vkg: list[tuple[int, float]] = []
        seen_nom: list[tuple[int, float]] = []
        frozen_toy: dict[str, Any] = {}

        def _spy_vkg(*args, **kwargs):
            seen_vkg.append((int(kwargs["verif_budget_slot0"]), float(kwargs["delta_slot0"])))
            return orig_vkg(*args, **kwargs)

        def _spy_nom(K_arg: int, **kwargs):
            seen_nom.append((int(K_arg), float(kwargs.get("familywise_delta", DELTA))))
            return _safeguarded_single_slot_nominator(K_arg, **kwargs)

        def _freeze_toy(p, sl, **kwargs):
            del p
            frozen_toy["sl"] = sl
            frozen_toy["vseed"] = int(kwargs["seed"])
            raise _FreezeSearch

        with patch.object(
            kg, "score_gate_power_vkg", partial(_spy_vkg, verif_budget_slot0=K_test, delta_slot0=DELTA)
        ), patch.object(
            kg, "build_feasible_aware_shortlist", partial(_spy_nom, K_test, familywise_delta=DELTA)
        ), patch.object(kg, "verify_and_deploy_shortlist", _freeze_toy):
            try:
                kg.run_tls_olh_kg(
                    prob,
                    None,
                    n_online_steps=2,
                    n0_init=4,
                    batch_reps=2,
                    seed=777,
                    model_mode="target_only",
                    acquisition_type="gate_power_vkg",
                    nomination_mode="binomial_gate_power",
                    init_mode="cold_dct",
                    proposal_mode="local_dct_only",
                    pool_size=24,
                    method_label=f"toy_K{K_test}",
                )
            except _FreezeSearch:
                pass

        assert seen_vkg == [(K_test, DELTA), (K_test, DELTA)]
        assert seen_nom == [(K_test, DELTA)]
        assert prob.search_calls == 12 and prob.verification_calls == 0 and prob.audit_calls == 0
        assert len(frozen_toy["sl"]) == 1 and frozen_toy["vseed"] == 777 + 200_007

        rcpt_toy = verify_and_deploy_shortlist(
            prob,
            frozen_toy["sl"],
            seed=frozen_toy["vseed"],
            familywise_delta=DELTA,
            slot_budgets=(K_test, K_test, K_test),
            gate_mode="exact_binomial",
        )
        assert prob.verification_calls == K_test
        assert rcpt_toy.certificates[0].critical_k == k_star_test
        assert abs(rcpt_toy.certificates[0].delta_allocated - DELTA) < 1e-12

    # 4. Zero-simulation summarize smoke check in temporary directory (touches nothing in paper_artifacts)
    with tempfile.TemporaryDirectory() as tmpd:
        tmp_dir = Path(tmpd)
        synth_b1a = []
        synth_b1b = []
        for s in b1a_streams:
            eb = s["eb_ref"]
            for arm_name, K, k_star in B1A_ARMS:
                cd_ref = s["prior_codesigned_by_K"][K]
                s_pass = eb["pass253"] if K == 253 else eb["pass260"]
                synth_b1a.append({
                    "job_id": s["job_id"],
                    "campaign": s["campaign"],
                    "family": s["family"],
                    "target_task_idx": s["target_task_idx"],
                    "task_id": s["task_id"],
                    "rep_seed": s["rep_seed"],
                    "seed": s["seed"],
                    "verif_seed": s["verif_seed"],
                    "audit_seed": s["audit_seed"],
                    "arm": arm_name,
                    "K": K,
                    "k_star": k_star,
                    "search_calls": 136,
                    "verification_calls": K,
                    "total_calls": 136 + K,
                    "reconstruct_verif_calls_stream": 112,
                    "extension_verif_calls_stream": 148,
                    "stream_audit_calls_executed": 0,
                    "stream_verif_law_calls_executed": 0,
                    "n_unique_evaluated": 50,
                    "j_ref": s["anchor_mc_obj"],
                    "nominee_changed_vs_cascade_primary": False,
                    "nominee_l2_vs_cascade_primary": 0.0,
                    "nomination_branch": "high_pow_pos_saving",
                    "high_pow_count": 5,
                    "a0_cascade_primary": 0.8,
                    "a0_cascade_primary_slot0_112": 0.6,
                    "a0_fair_primary": 0.8,
                    "mf_cascade_primary": eb["primary_loss"],
                    "mf_fair_primary": eb["primary_loss"],
                    "observed_violations": eb["count253"] if K == 253 else eb["count260"],
                    "certified": s_pass,
                    "anchor_mc_obj": s["anchor_mc_obj"],
                    "status_quo_loss": eb["primary_loss"] if s_pass else eb["anchor_loss"],
                    "deployed_mc_viol_prob": eb["primary_risk"] if s_pass else None,
                    "safety_audit_class": eb["primary_audit_class"] if s_pass else "abstained",
                    "verif_law_viol_prob": None,
                    "cascade_sq_loss": s["cascade_sq_loss"],
                    "cascade_certified": s["cascade_certified"],
                    "cascade_selected_slot": s["cascade_selected_slot"],
                    "cascade_total_calls": s["cascade_total_calls"],
                    "cascade_audit_viol": s["cascade_audit_viol"],
                    "cascade_safety_class": s["cascade_safety_class"],
                    "unguarded_sq_loss": s["unguarded_sq_loss"],
                    "unguarded_certified": s["unguarded_certified"],
                    "unguarded_total_calls": s["unguarded_total_calls"],
                    "unguarded_audit_viol": s["unguarded_audit_viol"],
                    "unguarded_safety_class": s["unguarded_safety_class"],
                    "prior_codesigned_sq_loss": cd_ref["status_quo_loss"],
                    "prior_codesigned_certified": cd_ref["certified"],
                    "prior_codesigned_total_calls": cd_ref["total_calls"],
                    "prior_codesigned_audit_viol": cd_ref["deployed_mc_viol_prob"],
                    "prior_codesigned_safety_class": cd_ref["safety_audit_class"],
                    "frozen_casc_prim_sq_loss": eb["primary_loss"] if s_pass else eb["anchor_loss"],
                    "frozen_casc_prim_certified": s_pass,
                    "frozen_casc_prim_total_calls": 136 + K,
                    "frozen_casc_prim_audit_viol": eb["primary_risk"] if s_pass else None,
                    "frozen_casc_prim_safety_class": eb["primary_audit_class"] if s_pass else "abstained",
                })
        for c in b1b_cells:
            cd_ref = c["prior_codesigned_ref"]
            fp_ref = c["frozen_casc_prim_ref"]
            synth_b1b.append({
                "job_id": c["job_id"],
                "cell_id": c["cell_id"],
                "campaign": c["campaign"],
                "family": c["family"],
                "target_task_idx": c["target_task_idx"],
                "task_id": c["task_id"],
                "rep_seed": c["rep_seed"],
                "seed": c["seed"],
                "verif_seed": c["verif_seed"],
                "audit_seed": c["audit_seed"],
                "arm": c["arm"],
                "K": c["K"],
                "k_star": c["k_star"],
                "search_calls": 136,
                "verification_calls": c["K"],
                "total_calls": 136 + c["K"],
                "audit_calls": 0,
                "verif_law_audit_calls": 0,
                "n_unique_evaluated": 50,
                "j_ref": c["anchor_mc_obj"],
                "nominee_changed_vs_unthresh_codesigned": False,
                "nominee_l2_vs_unthresh_codesigned": 0.0,
                "nomination_branch": "high_pow_pos_saving",
                "high_pow_count": 5,
                "a0_unthresh_primary": 0.8,
                "a0_fair_primary": 0.8,
                "mf_unthresh_primary": cd_ref["status_quo_loss"],
                "mf_fair_primary": cd_ref["status_quo_loss"],
                "observed_violations": cd_ref["observed_violations"],
                "certified": cd_ref["certified"],
                "anchor_mc_obj": c["anchor_mc_obj"],
                "status_quo_loss": cd_ref["status_quo_loss"],
                "deployed_mc_viol_prob": cd_ref["deployed_mc_viol_prob"],
                "safety_audit_class": cd_ref["safety_audit_class"],
                "verif_law_viol_prob": cd_ref["verif_law_viol_prob"],
                "cascade_sq_loss": c["cascade_sq_loss"],
                "cascade_certified": c["cascade_certified"],
                "cascade_selected_slot": c["cascade_selected_slot"],
                "cascade_total_calls": c["cascade_total_calls"],
                "cascade_audit_viol": c["cascade_audit_viol"],
                "cascade_safety_class": c["cascade_safety_class"],
                "unguarded_sq_loss": c["unguarded_sq_loss"],
                "unguarded_certified": c["unguarded_certified"],
                "unguarded_total_calls": c["unguarded_total_calls"],
                "unguarded_audit_viol": c["unguarded_audit_viol"],
                "unguarded_safety_class": c["unguarded_safety_class"],
                "prior_codesigned_sq_loss": cd_ref["status_quo_loss"],
                "prior_codesigned_certified": cd_ref["certified"],
                "prior_codesigned_total_calls": cd_ref["total_calls"],
                "prior_codesigned_audit_viol": cd_ref["deployed_mc_viol_prob"],
                "prior_codesigned_safety_class": cd_ref["safety_audit_class"],
                "frozen_casc_prim_sq_loss": fp_ref["sq_loss"],
                "frozen_casc_prim_certified": fp_ref["certified"],
                "frozen_casc_prim_total_calls": fp_ref["total_calls"],
                "frozen_casc_prim_audit_viol": fp_ref["audit_viol"],
                "frozen_casc_prim_safety_class": fp_ref["safety_class"],
            })
        p_a = tmp_dir / "b1a.csv"
        p_b = tmp_dir / "b1b.csv"
        p_s = tmp_dir / "summary.json"
        for p_f, r_list in ((p_a, synth_b1a), (p_b, synth_b1b)):
            with p_f.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(r_list[0].keys()))
                w.writeheader()
                w.writerows(r_list)
        with patch.object(module, "OUT", tmp_dir), patch.object(module, "verify_v2_or_sealed_sha", return_value=code_sha):
            sm = summarize_from_csvs(p_a, p_b, p_s)
        prefixes = {"253": 172 * 253, "260": 172 * 260}
        assert sm["fees"]["b1a_retained_decision_prefix_draws_by_K"] == prefixes
        assert sm["fees"]["b1a_simulator_verification_calls_raw"] == 172 * (112 + 274)
        assert sm["fees"]["b1b_simulator_verification_calls_raw"] == sum(prefixes.values())
        bad_pair = [*synth_b1a[:2], synth_b1a[0], *synth_b1a[3:]]
        try:
            _validate_summary_pairs(bad_pair, B1A_ARMS, _expected_summary_streams())
        except ValueError as exc:
            assert "duplicate paired stream" in str(exc)
        else:
            raise AssertionError("Summary accepted a duplicate in place of an expected stream")
        # Identity sanity checks against Table 6 published values when nominees are unchanged:
        p253_a = sm["b1a_fair_frozen_replay"]["arms"]["B1a-FairFrozen-K253"]["pooled"]
        p253_b = sm["b1b_fair_codesigned_closed_loop"]["arms"]["B1b-FairCoDesigned-K253"]["pooled"]
        assert abs(p253_a["mean_single_minus_cascade_sd"] - 0.12407246) < 1e-6
        assert abs(p253_a["contrasts"]["vs_unguarded_cascade_U"]["mean_arm_minus_comparator_sd"] - 0.10956280) < 1e-6
        assert abs(p253_b["mean_single_minus_cascade_sd"] - 0.20125887) < 1e-6
        assert abs(p253_b["contrasts"]["vs_unguarded_cascade_U"]["mean_arm_minus_comparator_sd"] - 0.18674921) < 1e-6
        assert abs(p253_b["contrasts"]["vs_prior_unthresholded_codesigned"]["mean_arm_minus_comparator_sd"]) < 1e-12

    # 5. Zero-SE paired t-test edge cases + upstream SHA-256 receipt linkage across B1a and B1b
    m_pos, ci_pos, p_pos = _paired_vec_stats(np.full(24, 0.25))
    assert abs(m_pos - 0.25) < 1e-12 and ci_pos == [0.25, 0.25] and p_pos == 0.0
    m_neg, ci_neg, p_neg = _paired_vec_stats(np.full(24, -0.10))
    assert abs(m_neg + 0.10) < 1e-12 and np.allclose(ci_neg, [-0.10, -0.10], rtol=0.0, atol=1e-12) and p_neg == 0.0
    m_zero, ci_zero, p_zero = _paired_vec_stats(np.zeros(24))
    assert m_zero == 0.0 and ci_zero == [0.0, 0.0] and p_zero == 1.0
    # Scale-invariant nonconstant small vector: 21 zeros + 3 values of 1e-14 (t_23=1.81265, p=0.0829599).
    small_nc = np.array([0.0] * 21 + [1e-14] * 3, dtype=float)
    _, ci_s1, p_s1 = _paired_vec_stats(small_nc)
    _, ci_s10, p_s10 = _paired_vec_stats(10.0 * small_nc)
    exp_p_nc = float(2.0 * student_t.sf(math.sqrt(3.0 * 23.0 / 21.0), df=23))
    assert math.isclose(p_s1, exp_p_nc, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(p_s1, p_s10, rel_tol=1e-12, abs_tol=1e-12)
    assert ci_s1[0] < 0.0 < ci_s1[1] and ci_s10[0] < 0.0 < ci_s10[1]

    with tempfile.TemporaryDirectory() as tmpd, patch.object(module, "OUT", Path(tmpd) / "linkage"):
        _VALIDATED_STAGE_SEALS.clear()
        _VALIDATED_STAGE_CELLS.clear()
        pol0 = [0.2, 0.3]
        pol1 = [0.4, 0.5]
        # Construct complete synthetic B1a and B1b stage chains to test barrier, cache reuse, and linkage tamper.
        for i, st in enumerate(b1a_streams):
            s_doc = {
                "stage": "b1a_search", "idx": i, "cell_id": st["cell_id"], "stream_idx": i, "job_id": st["cell_id"],
                "execution_code_sha256": SEALED_V2_OR_SHA256, "wall_seconds": 0.1, "truth_used": False,
                "archived_sv_checked": True, "archived_sv_had_eval_records": False, "search_calls": 136,
                "n_unique_evaluated": 8, "verif_seed": st["verif_seed"], "cascade_primary_policy": pol0,
                "fair_nominees": {
                    str(K): {
                        "arm": arm, "K": K, "k_star": ks, "policy": pol0, "changed_vs_cascade_primary": False,
                        "nomination_branch": "high_pow_pos_saving", "high_pow_count": 1, "j_ref": 1.0,
                        "l2_vs_cascade_primary": 0.0, "a0_cascade_primary": 0.8, "a0_cascade_primary_slot0_112": 0.6,
                        "a0_fair_primary": 0.8, "mf_cascade_primary": 0.9, "mf_fair_primary": 0.9,
                    }
                    for arm, K, ks in B1A_ARMS
                },
            }
            save_json(cell_path("b1a_search", i), s_doc)
            s_sha = _file_sha256(cell_path("b1a_search", i))
            v_doc = {
                "stage": "b1a_verify", "idx": i, "cell_id": st["cell_id"], "stream_idx": i, "job_id": st["cell_id"],
                "execution_code_sha256": SEALED_V2_OR_SHA256, "wall_seconds": 0.1, "truth_used": False,
                "search_receipt_sha256": s_sha, "verif_seed": st["verif_seed"], "same_nominee_253_and_260": True,
                "simulator_verification_calls_raw": REPLAY_MAX_K, "reconstruct_112_calls": OLD_K,
                "coupled_ext_148_calls": COUPLED_EXT_PREFIX,
                "arms": {
                    str(K): {
                        "arm": arm, "K": K, "k_star": ks, "configured_verification_calls": K,
                        "observed_violations": 1, "sample_mean_112": [0.9, -0.5],
                        "coupled_violation_positions260": [10], "violation_positions": [10],
                        "certified": True, "deployed_policy": pol0,
                    }
                    for arm, K, ks in B1A_ARMS
                },
            }
            save_json(cell_path("b1a_verify", i), v_doc)
            v_sha = _file_sha256(cell_path("b1a_verify", i))
            a_doc = {
                "stage": "b1a_audit", "idx": i, "cell_id": st["cell_id"], "stream_idx": i, "job_id": st["cell_id"],
                "execution_code_sha256": SEALED_V2_OR_SHA256, "wall_seconds": 0.1, "truth_used": True,
                "search_receipt_sha256": s_sha, "verify_receipt_sha256": v_sha,
                "audit_calls_executed": 100, "verif_law_audit_calls_executed": 0,
                "arms": {
                    str(K): {
                        "arm": arm, "K": K, "certified": True, "status_quo_loss": 0.9,
                        "deployed_mc_obj": 0.9, "deployed_mc_viol_prob": 0.01,
                        "safety_audit_class": "safe", "verif_law_viol_prob": None,
                    }
                    for arm, K, _ in B1A_ARMS
                },
            }
            save_json(cell_path("b1a_audit", i), a_doc)
        check_barrier("b1a_audit")

        # Tamper 0: shared certified B1a policy audited once cannot report contradictory losses (0.900 vs 0.910).
        a0_orig = read_json(cell_path("b1a_audit", 0))
        a0_bad_shared = copy.deepcopy(a0_orig)
        a0_bad_shared["arms"]["260"]["status_quo_loss"] = 0.91
        a0_bad_shared["arms"]["260"]["deployed_mc_obj"] = 0.91
        save_json(cell_path("b1a_audit", 0), a0_bad_shared)
        with np.testing.assert_raises_regex(ValueError, "Shared B1a audit disagrees"):
            check_barrier("b1a_audit")
        with patch.object(module, "verify_v2_or_sealed_sha", return_value=SEALED_V2_OR_SHA256):
            with np.testing.assert_raises_regex(ValueError, "Shared B1a audit disagrees"):
                run_worker_item(("b1a_audit", 0, b1a_streams[0]))
        save_json(cell_path("b1a_audit", 0), a0_orig)
        check_barrier("b1a_audit")

        # Tamper 1: missing search_receipt_sha256 on 1 of 172 B1a verify cells fails barrier AND audit cache reuse.
        v0_orig = read_json(cell_path("b1a_verify", 0))
        v0_no_sha = copy.deepcopy(v0_orig)
        del v0_no_sha["search_receipt_sha256"]
        save_json(cell_path("b1a_verify", 0), v0_no_sha)
        with np.testing.assert_raises_regex(ValueError, "search_receipt_sha256"):
            check_barrier("b1a_verify")
        with patch.object(module, "verify_v2_or_sealed_sha", return_value=SEALED_V2_OR_SHA256):
            with np.testing.assert_raises_regex(ValueError, "search_receipt_sha256"):
                run_worker_item(("b1a_audit", 0, b1a_streams[0]))
        save_json(cell_path("b1a_verify", 0), v0_orig)
        check_barrier("b1a_audit")

        # Tamper 2b: shared verification stream claiming 8 violations by 253 and 1 by 260 is impossible -> rejected!
        v0_shared_bad = copy.deepcopy(v0_orig)
        v0_shared_bad["arms"]["253"]["coupled_violation_positions260"] = [1, 2, 3, 4, 5, 6, 7, 8]
        v0_shared_bad["arms"]["253"]["violation_positions"] = [1, 2, 3, 4, 5, 6, 7, 8]
        v0_shared_bad["arms"]["253"]["observed_violations"] = 8
        v0_shared_bad["arms"]["253"]["certified"] = False
        v0_shared_bad["arms"]["253"]["deployed_policy"] = None
        save_json(cell_path("b1a_verify", 0), v0_shared_bad)
        with np.testing.assert_raises_regex(ValueError, "Shared verification stream disagrees"):
            check_barrier("b1a_verify")
        save_json(cell_path("b1a_verify", 0), v0_orig)
        check_barrier("b1a_audit")

        # Tamper 2: modifying B1a verify cell 0 without updating audit invalidates audit barrier & cache reuse.
        v0_mut = copy.deepcopy(v0_orig)
        v0_mut["arms"]["253"]["observed_violations"] = 7
        v0_mut["arms"]["253"]["coupled_violation_positions260"] = [1, 2, 3, 4, 5, 6, 7]
        v0_mut["arms"]["253"]["violation_positions"] = [1, 2, 3, 4, 5, 6, 7]
        v0_mut["arms"]["253"]["certified"] = False
        v0_mut["arms"]["253"]["deployed_policy"] = None
        v0_mut["arms"]["260"]["coupled_violation_positions260"] = [1, 2, 3, 4, 5, 6, 7]
        v0_mut["arms"]["260"]["violation_positions"] = [1, 2, 3, 4, 5, 6, 7]
        v0_mut["arms"]["260"]["observed_violations"] = 7
        save_json(cell_path("b1a_verify", 0), v0_mut)
        with np.testing.assert_raises_regex(ValueError, "verify_receipt_sha256"):
            check_barrier("b1a_audit")
        with patch.object(module, "verify_v2_or_sealed_sha", return_value=SEALED_V2_OR_SHA256):
            with np.testing.assert_raises_regex(ValueError, "verify_receipt_sha256"):
                run_worker_item(("b1a_audit", 0, b1a_streams[0]))

        # B1b linkage check (all 344 cells): mutating search or verify invalidates verify/audit barrier & cache reuse.
        for i, c in enumerate(b1b_cells):
            s_doc = {
                "stage": "b1b_search", "idx": i, "cell_id": c["cell_id"], "arm": c["arm"], "K": c["K"], "k_star": c["k_star"],
                "execution_code_sha256": SEALED_V2_OR_SHA256, "wall_seconds": 0.1, "truth_used": False,
                "search_calls": 136, "verif_seed": c["verif_seed"], "shortlist": [["posterior_primary", pol0]],
                "nom_diag": {
                    "changed_vs_unthresh_codesigned": False, "high_pow_count": 1, "unthresh_policy": pol0,
                    "n_unique_evaluated": 8, "nomination_branch": "high_pow_pos_saving", "j_ref": 1.0,
                    "l2_vs_unthresh_codesigned": 0.0, "a0_unthresh_primary": 0.8, "a0_fair_primary": 0.8,
                    "mf_unthresh_primary": 0.9, "mf_fair_primary": 0.9,
                },
            }
            save_json(cell_path("b1b_search", i), s_doc)
            s_sha = _file_sha256(cell_path("b1b_search", i))
            v_doc = {
                "stage": "b1b_verify", "idx": i, "cell_id": c["cell_id"], "arm": c["arm"], "K": c["K"], "k_star": c["k_star"],
                "execution_code_sha256": SEALED_V2_OR_SHA256, "wall_seconds": 0.1, "truth_used": False,
                "search_receipt_sha256": s_sha, "verification_calls": c["K"], "observed_violations": 1,
                "certified": True, "deployed_policy": pol0,
            }
            save_json(cell_path("b1b_verify", i), v_doc)
            v_sha = _file_sha256(cell_path("b1b_verify", i))
            a_doc = {
                "stage": "b1b_audit", "idx": i, "cell_id": c["cell_id"], "arm": c["arm"],
                "execution_code_sha256": SEALED_V2_OR_SHA256, "wall_seconds": 0.1, "truth_used": True,
                "search_receipt_sha256": s_sha, "verify_receipt_sha256": v_sha,
                "certified": True, "status_quo_loss": 0.9, "deployed_mc_obj": 0.9,
                "deployed_mc_viol_prob": 0.01, "safety_audit_class": "safe", "verif_law_viol_prob": None,
                "audit_calls": 100, "verif_law_audit_calls": 0,
            }
            save_json(cell_path("b1b_audit", i), a_doc)
        check_barrier("b1b_audit")
        s0_b = read_json(cell_path("b1b_search", 0))
        s0_b_mut = copy.deepcopy(s0_b)
        s0_b_mut["shortlist"] = [["posterior_primary", pol1]]
        s0_b_mut["nom_diag"]["changed_vs_unthresh_codesigned"] = True
        save_json(cell_path("b1b_search", 0), s0_b_mut)
        with np.testing.assert_raises_regex(ValueError, "search_receipt_sha256"):
            check_barrier("b1b_verify")
        with patch.object(module, "verify_v2_or_sealed_sha", return_value=SEALED_V2_OR_SHA256):
            with np.testing.assert_raises_regex(ValueError, "search_receipt_sha256"):
                run_worker_item(("b1b_verify", 0, clean_cells[0]))
        save_json(cell_path("b1b_search", 0), s0_b)
        v0_b = read_json(cell_path("b1b_verify", 0))
        v0_b_mut = copy.deepcopy(v0_b)
        v0_b_mut["observed_violations"] = v0_b_mut["k_star"] + 1
        v0_b_mut["certified"] = False
        v0_b_mut["deployed_policy"] = None
        save_json(cell_path("b1b_verify", 0), v0_b_mut)
        with np.testing.assert_raises_regex(ValueError, "verify_receipt_sha256"):
            check_barrier("b1b_audit")
        with patch.object(module, "verify_v2_or_sealed_sha", return_value=SEALED_V2_OR_SHA256):
            with np.testing.assert_raises_regex(ValueError, "verify_receipt_sha256"):
                run_worker_item(("b1b_audit", 0, b1b_cells[0]))

        # Tamper 3 (TOCTOU): replacing b1b_search/000.json mid-verification must NOT attach new policy's hash to old result.
        save_json(cell_path("b1b_verify", 0), v0_b)
        cell_path("b1b_verify", 0).unlink()
        s0_orig_sha = _file_sha256(cell_path("b1b_search", 0))

        def _swap_during_verify(prob, shortlist, **kwargs):
            # Overwrite search receipt on disk with pol1 while worker is verifying pol0!
            save_json(cell_path("b1b_search", 0), s0_b_mut)
            prob.verification_calls = int(clean_cells[0]["K"])
            return SimpleNamespace(
                certified=False,
                deployed_policy=None,
                certificates=[SimpleNamespace(
                    n_samples=int(clean_cells[0]["K"]),
                    critical_k=int(clean_cells[0]["k_star"]),
                    delta_allocated=DELTA,
                    observed_violations=int(clean_cells[0]["k_star"]) + 2,
                )],
            )

        dummy_p = SimpleNamespace(search_calls=0, verification_calls=0, audit_calls=0)
        with (
            patch.object(module, "build_target_problem", return_value=dummy_p),
            patch.object(gated_verifier_v2, "verify_and_deploy_shortlist", side_effect=_swap_during_verify),
        ):
            r_toctou = run_b1b_verify_cell(0, clean_cells[0])
            # Hash MUST bind the bytes parsed before verification (s0_orig_sha), NOT the replacement on disk!
            assert r_toctou["search_receipt_sha256"] == s0_orig_sha
            assert r_toctou["search_receipt_sha256"] != _file_sha256(cell_path("b1b_search", 0))

        # Tamper 4: mutating cell 343's search receipt to truth_used=True and re-linking verify 343 fails cell-0 audit barrier!
        save_json(cell_path("b1b_search", 0), s0_b)
        save_json(cell_path("b1b_verify", 0), v0_b)
        check_barrier("b1b_verify")
        s343 = read_json(cell_path("b1b_search", 343))
        v343 = read_json(cell_path("b1b_verify", 343))
        save_json(cell_path("b1b_search", 343), {**s343, "truth_used": True})
        save_json(cell_path("b1b_verify", 343), {**v343, "search_receipt_sha256": _file_sha256(cell_path("b1b_search", 343))})
        with np.testing.assert_raises_regex(ValueError, "Invalid cell identity or execution provenance"):
            check_barrier("b1b_verify")
        _VALIDATED_STAGE_SEALS.clear()
        _VALIDATED_STAGE_CELLS.clear()

    print(f"B1 selftest v2_or SHA-256 verified: {code_sha}")
    print(
        "Plan B Experiment B1 fair single-slot wiring selftest PASSED "
        "(172 B1a streams, 344 B1b cells, frozen-state and coupled-draw fixtures, five nomination branches, "
        "B1b spy, summarize parity, zero-SE t-test, upstream SHA-256 receipt linkage, path/SHA/barrier checks)!"
    )


def main() -> None:
    _pin_single_thread_env()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest")

    p_run = sub.add_parser("run")
    p_run.add_argument("stage", choices=STAGES)
    p_run.add_argument("--start", type=int, default=0)
    p_run.add_argument("--end", type=int, default=None)
    p_run.add_argument("--workers", type=int, default=1)

    p_seal = sub.add_parser("seal")
    p_seal.add_argument("stage", choices=STAGES[:-1])

    p_sum = sub.add_parser("summarize")
    p_sum.add_argument("--b1a-csv", type=Path, default=OUT / "b1a_paired_rows.csv")
    p_sum.add_argument("--b1b-csv", type=Path, default=OUT / "b1b_paired_rows.csv")
    p_sum.add_argument("--out", type=Path, default=OUT / "summary.json")

    args = parser.parse_args()

    if args.cmd == "selftest":
        selftest()
        return

    if args.cmd == "summarize":
        summarize_from_csvs(args.b1a_csv, args.b1b_csv, args.out)
        return

    verify_v2_or_sealed_sha()
    if args.cmd == "seal":
        check_barrier(args.stage, force=True)
        return

    base_streams = build_b1a_roster(include_audit=args.stage == "reduce" or args.stage.endswith("_audit"))
    b1b_cells = build_b1b_roster(base_streams)

    if args.stage == "reduce":
        reduce_all(base_streams, b1b_cells)
        return

    if args.stage in STAGE_PREREQ:
        check_barrier(STAGE_PREREQ[args.stage])

    n_total = stage_item_count(args.stage)
    start = max(0, int(args.start))
    end = n_total if args.end is None else min(n_total, int(args.end))
    if start > end:
        raise ValueError(f"Invalid slice --start {start} --end {end} for stage {args.stage} (n={n_total})")

    roster_seq = base_streams if args.stage.startswith("b1a_") else b1b_cells
    items = [(args.stage, i, roster_seq[i]) for i in range(start, end)]
    if not items:
        return

    if int(args.workers) <= 1:
        for it in items:
            run_worker_item(it)
    else:
        with ProcessPoolExecutor(max_workers=min(len(items), int(args.workers))) as pool:
            list(pool.map(run_worker_item, items))

    if args.stage in {"b1a_audit", "b1b_audit"}:
        all_done = all(cell_path("b1a_audit", i).is_file() for i in range(172)) and all(
            cell_path("b1b_audit", i).is_file() for i in range(344)
        )
        if all_done:
            lock_path = _require_output_path(OUT / "stages" / "reduce.lock")
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            with lock_path.open("a", encoding="utf-8") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                reduce_all(base_streams, b1b_cells)


if __name__ == "__main__":
    main()
