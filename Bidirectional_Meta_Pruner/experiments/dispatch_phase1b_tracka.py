"""Phase 1B Track A Cluster Dispatcher & Live 130.0 Core-Hour Admission Gate (Round-6 R5-3).

Strictly enforces AGENTS.md & GPT-6 Pro Round-5 §3.2 cluster governance:
- Explicit 6-node pool: `node001..node006`, CPU-only (`vram=0`), `submit-cpu-batch`.
- Single-threaded worker environment: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
  `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`,
  `CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(1)`.
- Remote cluster Python:
  `/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python`.
- Strict Paper 1 (`SC-OLH-KG`) isolation verified via read-only `stat` checks.
- Live `Phase1BAdmissionGate(hard_cap_core_hours=130.0)`:
  - Tracks `spent_core_hours + reserved_core_hours (+ mandatory_overhead_buffer) <= 130.0`
    BEFORE submitting ANY shard!
  - Explicitly budgets Stage 1A archive (960 x 60s max = 16.0h), Stage 1B target refs
    (288 x 60s max = 4.8h), Stage 2 fit/cal (8 x 180s max = 0.4h), Stage 3 online
    (11,520 x 30s max = 96.0h), startup/teardown overhead (2.8h), and failure/tail buffer
    (8.0h) -> total worst-case reservation 128.0h <= 130.0h (2.0h unallocated headroom).
  - Preserves actual wall costs of failed shards (NEVER drops or zeros failed costs).
  - Immediately halts further shard admission if any `budget_contract_failed` occurs or if
    `spent + reserved > 130.0`.
- Verifies `experiments/phase1b_tracka_launch_binding.json` (historic manifest hashes + every
  live core module SHA-256 on disk) BEFORE sync or shard submission!
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

BMP_ROOT = Path(__file__).resolve().parents[1]
KG_OP_ROOT = BMP_ROOT.parent
if str(BMP_ROOT) not in sys.path:
    sys.path.insert(0, str(BMP_ROOT))

SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
SCHEDULER_PY = SCHEDULEURM_SKILL / "scheduler.py"
TRANSPORT_PY = SCHEDULEURM_SKILL / "transport_exec.py"

REMOTE_HOST = "zhengliang01@202.197.46.16"
SSH_CMD = ["ssh", "-o", "ConnectTimeout=30", "-o", "BatchMode=yes", "-J", "jtl110gpu"]

REMOTE_BMP_ROOT = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster"
REMOTE_REPO_DIR = f"{REMOTE_BMP_ROOT}/Bidirectional_Meta_Pruner"
REMOTE_WORK_DIR = f"{REMOTE_BMP_ROOT}/phase1b_tracka_v1"
REMOTE_BASE_LIBDIR = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-py310/lib"
REMOTE_BMP_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python"

PAPER1_ENV_PATH = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017"
PAPER1_WORK_PATH = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"

EXPLICIT_NODES: Tuple[str, ...] = ("node001", "node002", "node003", "node004", "node005", "node006")
HARD_CAP_CORE_HOURS: float = 130.0
DEFAULT_BINDING_PATH: Path = BMP_ROOT / "experiments" / "phase1b_tracka_launch_binding.json"
DEFAULT_LEDGER_PATH: Path = BMP_ROOT / "experiments" / ".phase1b_admission_gate_ledger.json"

STAGE1_ARCHIVE_ITEMS: int = 960
STAGE1_TARGET_REF_ITEMS: int = 288
STAGE2_ARCHIVE_ITEMS: int = 8
STAGE3_TARGET_BLOCKS: int = 1152
STAGE3_ARM_RUNS_TOTAL: int = 11520

# Explicit worst-case per-stage reservation breakdown (sums to 128.0 <= 130.0 core-hours!)
BUDGET_STAGE1_ARCHIVE_MAX_CH: float = 16.0    # 960 * 60s / 3600 (empirical ~6.13h from P1A)
BUDGET_STAGE1_TARGET_REF_MAX_CH: float = 4.8  # 288 * 60s / 3600 (empirical ~1.88h from P1A)
BUDGET_STAGE2_FIT_CAL_MAX_CH: float = 0.4     # 8 * 180s / 3600 (empirical ~0.03h from P1A)
BUDGET_STAGE3_ONLINE_MAX_CH: float = 96.0     # 11,520 * 30s / 3600 theoretical full-horizon max
BUDGET_STARTUP_TEARDOWN_CH: float = 2.8       # shard startup + HiGHS teardown tails + aggregate
BUDGET_FAILURE_BUFFER_CH: float = 8.0         # explicit nonzero failure/tail reserve

PROTECTED_RUN_IDS = {
    "pilot_48_run_v1",
    "pilot18_exp_sweep_v1",
    "phase1a_tracka_v1",
    "round4_tracka_ya",
    "round5_y_yp_ya_screen",
    "round5_dynamic_microcheck",
}


class AdmissionGateRejectedError(RuntimeError):
    """Raised BEFORE any shard submission when `spent + reserved > hard_cap` or health fails."""


def _reject_rfc8259_const(c: str) -> Any:
    raise ValueError(f"Non-RFC-8259 constant: {c!r}")


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _validate_hard_cap_core_hours(hard_cap_core_hours: float) -> float:
    cap = float(hard_cap_core_hours)
    if not (math.isfinite(cap) and 0.0 < cap <= HARD_CAP_CORE_HOURS):
        raise ValueError(
            f"hard_cap_core_hours must be finite in (0, {HARD_CAP_CORE_HOURS}], got {hard_cap_core_hours}"
        )
    return cap


def build_phase1b_budget_admission_plan(
    hard_cap_core_hours: float = HARD_CAP_CORE_HOURS,
) -> Dict[str, Any]:
    """Return the transparent, conservative worst-case core-hour admission budget plan."""
    cap = _validate_hard_cap_core_hours(hard_cap_core_hours)
    total_reserved = (
        BUDGET_STAGE1_ARCHIVE_MAX_CH
        + BUDGET_STAGE1_TARGET_REF_MAX_CH
        + BUDGET_STAGE2_FIT_CAL_MAX_CH
        + BUDGET_STAGE3_ONLINE_MAX_CH
        + BUDGET_STARTUP_TEARDOWN_CH
        + BUDGET_FAILURE_BUFFER_CH
    )
    headroom = cap - total_reserved
    return {
        "hard_cap_core_hours": cap,
        "gate_policy": "reject_before_submit_if_spent_plus_reserved_gt_hard_cap",
        "cluster_execution_policy": {
            "nodes": list(EXPLICIT_NODES),
            "vram": 0,
            "single_thread_worker_env": {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": "",
                "torch_num_threads": 1,
            },
            "cluster_python": REMOTE_BMP_PYTHON,
            "scheduler_command": "submit-cpu-batch",
        },
        "worst_case_reservation_breakdown_core_hours": {
            "stage1_archive_960_x_60s_max": BUDGET_STAGE1_ARCHIVE_MAX_CH,
            "stage1_target_ref_288_x_60s_max": BUDGET_STAGE1_TARGET_REF_MAX_CH,
            "stage2_fit_cal_8_x_180s_max": BUDGET_STAGE2_FIT_CAL_MAX_CH,
            "stage3_online_11520_x_30s_max": BUDGET_STAGE3_ONLINE_MAX_CH,
            "startup_teardown_overhead_reserve": BUDGET_STARTUP_TEARDOWN_CH,
            "failure_and_tail_buffer_reserve": BUDGET_FAILURE_BUFFER_CH,
            "total_worst_case_reserved": round(total_reserved, 6),
            "unallocated_headroom": round(headroom, 6),
            "within_hard_cap": bool(total_reserved <= cap + 1e-12),
        },
        "empirical_expected_core_hours_reference_only": {
            "stage1_archive_960_at_23s_p1a_mean": round(960 * 23.0 / 3600.0, 4),
            "stage1_target_ref_288_at_23p5s_p1a_mean": round(288 * 23.5 / 3600.0, 4),
            "stage2_fit_cal_8_at_15s_p1a_mean": round(8 * 15.0 / 3600.0, 4),
            "note": "Admission gate ALWAYS reserves worst-case bounds before submit and reconciles to actual receipts on settle.",
        },
    }


class Phase1BAdmissionGate:
    """Live core-hour budget admission gate (`spent + reserved <= 130.0 core-hours`).

    Enforces GPT-6 Pro Round-5 §3.2:
    - Rejects admission BEFORE submitting any shard whenever
      `spent_core_hours + reserved_core_hours + additional_core_hours + mandatory_overhead_buffer > hard_cap_core_hours`.
    - Preserves actual wall costs of failed shards in `spent_core_hours` (NEVER drops/zeros).
    - Halts admission immediately if any `budget_contract_failed` violation has been recorded.
    """

    def __init__(
        self,
        *,
        hard_cap_core_hours: float = HARD_CAP_CORE_HOURS,
        ledger_path: Optional[Path] = None,
        mandatory_overhead_buffer_core_hours: float = 0.0,
    ) -> None:
        cap = _validate_hard_cap_core_hours(hard_cap_core_hours)
        buf = float(mandatory_overhead_buffer_core_hours)
        if not (math.isfinite(buf) and buf >= 0.0):
            raise ValueError(f"mandatory_overhead_buffer_core_hours must be >= 0, got {buf}")

        self.hard_cap_core_hours: float = cap
        self.mandatory_overhead_buffer_core_hours: float = buf
        self.ledger_path: Optional[Path] = Path(ledger_path).resolve() if ledger_path else None
        self.spent_core_hours: float = 0.0
        self.active_reservations: Dict[str, Dict[str, Any]] = {}
        self.settled_receipts: List[Dict[str, Any]] = []
        self.rejected_attempts: List[Dict[str, Any]] = []
        self.budget_contract_failures_seen: int = 0

        if self.ledger_path is not None:
            with self._ledger_lock():
                if self.ledger_path.exists():
                    self._load_ledger()

    @contextmanager
    def _ledger_lock(self) -> Iterator[None]:
        """Serialize concurrent ledger read-modify-write transactions with an exclusive flock."""
        if self.ledger_path is None:
            yield
            return
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.ledger_path.with_suffix(self.ledger_path.suffix + ".lock")
        with lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    @property
    def reserved_core_hours(self) -> float:
        return float(
            sum(float(v["reserved_core_hours"]) for v in self.active_reservations.values())
        )

    @property
    def committed_core_hours(self) -> float:
        return float(
            self.spent_core_hours
            + self.reserved_core_hours
            + self.mandatory_overhead_buffer_core_hours
        )

    @property
    def remaining_admissible_core_hours(self) -> float:
        return max(0.0, self.hard_cap_core_hours - self.committed_core_hours)

    def _load_ledger(self) -> None:
        assert self.ledger_path is not None
        data = json.loads(
            self.ledger_path.read_text(encoding="utf-8"),
            parse_constant=_reject_rfc8259_const,
        )
        loaded_cap = _validate_hard_cap_core_hours(float(data["hard_cap_core_hours"]))
        self.hard_cap_core_hours = min(self.hard_cap_core_hours, loaded_cap)
        self.mandatory_overhead_buffer_core_hours = float(
            data.get("mandatory_overhead_buffer_core_hours", self.mandatory_overhead_buffer_core_hours)
        )
        self.spent_core_hours = float(data["spent_core_hours"])
        self.active_reservations = dict(data.get("active_reservations", {}))
        self.settled_receipts = list(data.get("settled_receipts", []))
        self.rejected_attempts = list(data.get("rejected_attempts", []))
        self.budget_contract_failures_seen = int(data.get("budget_contract_failures_seen", 0))

    def _save_ledger(self) -> None:
        if self.ledger_path is None:
            return
        _write_json_atomic(self.ledger_path, self.snapshot())

    def snapshot(self) -> Dict[str, Any]:
        return {
            "hard_cap_core_hours": self.hard_cap_core_hours,
            "mandatory_overhead_buffer_core_hours": self.mandatory_overhead_buffer_core_hours,
            "spent_core_hours": round(self.spent_core_hours, 8),
            "reserved_core_hours": round(self.reserved_core_hours, 8),
            "committed_core_hours": round(self.committed_core_hours, 8),
            "remaining_admissible_core_hours": round(self.remaining_admissible_core_hours, 8),
            "within_hard_cap": bool(self.committed_core_hours <= self.hard_cap_core_hours + 1e-12),
            "budget_contract_failures_seen": int(self.budget_contract_failures_seen),
            "admission_halted_due_to_budget_contract_failure": bool(
                self.budget_contract_failures_seen > 0
            ),
            "active_reservations": dict(self.active_reservations),
            "settled_receipts": list(self.settled_receipts),
            "rejected_attempts": list(self.rejected_attempts),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }

    def can_admit(self, additional_core_hours: float) -> Tuple[bool, Dict[str, Any]]:
        add = float(additional_core_hours)
        if not (math.isfinite(add) and add >= 0.0):
            return False, {
                "allowed": False,
                "reason": f"invalid_additional_core_hours:{additional_core_hours}",
            }
        if self.budget_contract_failures_seen > 0:
            return False, {
                "allowed": False,
                "reason": "halted_due_to_prior_budget_contract_failure",
                "budget_contract_failures_seen": int(self.budget_contract_failures_seen),
            }
        projected = self.committed_core_hours + add
        ok = bool(projected <= self.hard_cap_core_hours + 1e-12)
        return ok, {
            "allowed": ok,
            "reason": "ok" if ok else "spent_plus_reserved_exceeds_hard_cap",
            "spent_core_hours": self.spent_core_hours,
            "reserved_core_hours": self.reserved_core_hours,
            "mandatory_overhead_buffer_core_hours": self.mandatory_overhead_buffer_core_hours,
            "additional_core_hours": add,
            "projected_total_core_hours": projected,
            "hard_cap_core_hours": self.hard_cap_core_hours,
            "excess_core_hours": max(0.0, projected - self.hard_cap_core_hours),
        }

    def check_and_reserve(
        self,
        *,
        reservation_id: str,
        stage: str,
        estimated_core_hours: float,
        n_items: int = 0,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically verify admission and record reservation BEFORE submitting any cluster shard."""
        rid = str(reservation_id).strip()
        if not rid:
            raise ValueError("reservation_id must be non-empty")

        with self._ledger_lock():
            if self.ledger_path is not None and self.ledger_path.exists():
                self._load_ledger()
            if rid in self.active_reservations:
                raise ValueError(f"Duplicate active reservation_id={rid!r}")

            ok, diag = self.can_admit(estimated_core_hours)
            if not ok:
                rej = {
                    "reservation_id": rid,
                    "stage": str(stage),
                    "n_items": int(n_items),
                    "attempted_core_hours": float(estimated_core_hours),
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    **diag,
                }
                self.rejected_attempts.append(rej)
                self._save_ledger()
                raise AdmissionGateRejectedError(
                    f"Phase 1B Admission Gate REJECTED {rid} ({stage}): {diag['reason']} "
                    f"(spent={self.spent_core_hours:.4f}h + reserved={self.reserved_core_hours:.4f}h "
                    f"+ buffer={self.mandatory_overhead_buffer_core_hours:.4f}h "
                    f"+ requested={float(estimated_core_hours):.4f}h "
                    f"= {diag.get('projected_total_core_hours', float('nan')):.4f}h "
                    f"> cap={self.hard_cap_core_hours:.4f}h)"
                )

            ticket = {
                "reservation_id": rid,
                "stage": str(stage),
                "n_items": int(n_items),
                "reserved_core_hours": float(estimated_core_hours),
                "reserved_utc": datetime.now(timezone.utc).isoformat(),
                "metadata": dict(metadata) if metadata is not None else {},
            }
            self.active_reservations[rid] = ticket
            self._save_ledger()
            return ticket

    def settle_reservation(
        self,
        *,
        reservation_id: str,
        actual_spent_core_hours: float,
        status: str = "complete",
        n_budget_contract_failures: int = 0,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Settle an active reservation using ACTUAL worker receipts (preserves failed wall costs!)."""
        rid = str(reservation_id)
        spent = float(actual_spent_core_hours)
        if not (math.isfinite(spent) and spent >= 0.0):
            raise ValueError(f"actual_spent_core_hours must be finite >= 0, got {actual_spent_core_hours}")
        n_bf = int(n_budget_contract_failures)
        if n_bf < 0:
            raise ValueError(f"n_budget_contract_failures must be >= 0, got {n_bf}")

        with self._ledger_lock():
            if self.ledger_path is not None and self.ledger_path.exists():
                self._load_ledger()
            if rid not in self.active_reservations:
                raise KeyError(f"Unknown active reservation_id={rid!r}")

            ticket = self.active_reservations.pop(rid)
            self.spent_core_hours += spent
            self.budget_contract_failures_seen += n_bf
            receipt = {
                "reservation_id": rid,
                "stage": ticket["stage"],
                "n_items": ticket["n_items"],
                "reserved_core_hours": ticket["reserved_core_hours"],
                "actual_spent_core_hours": spent,
                "status": str(status),
                "n_budget_contract_failures": n_bf,
                "notes": notes,
                "settled_utc": datetime.now(timezone.utc).isoformat(),
            }
            self.settled_receipts.append(receipt)
            self._save_ledger()
            return receipt

    @staticmethod
    def estimate_stage_shard_core_hours(
        stage: str,
        n_items: int,
        *,
        per_item_limit_sec: Optional[float] = None,
        overhead_per_item_sec: Optional[float] = None,
    ) -> float:
        """Compute conservative worst-case core-hours reservation for a stage shard incl. overhead."""
        n = int(n_items)
        if n <= 0:
            raise ValueError(f"n_items must be >= 1, got {n_items}")
        st = str(stage)
        defaults: Dict[str, Tuple[float, float]] = {
            "stage1-archive": (60.0, 0.5),
            "stage1-target-ref": (60.0, 0.5),
            "stage2-fit-cal": (180.0, 2.0),
            # Each Stage-3 target block runs 10 arms x 30s = 300s + ~0.5s overhead per arm
            "stage3-eval": (300.0, 5.0),
            "aggregate": (300.0, 30.0),
        }
        if st not in defaults:
            raise ValueError(f"Unknown stage {stage!r}; expected one of {sorted(defaults)}")
        base_lim, base_ov = defaults[st]
        lim = float(base_lim if per_item_limit_sec is None else per_item_limit_sec)
        ov = float(base_ov if overhead_per_item_sec is None else overhead_per_item_sec)
        return float(n) * (lim + ov) / 3600.0


# ---------------------------------------------------------------------------
# Pre-Dispatch Launch Binding Cryptographic Verification
# ---------------------------------------------------------------------------


def verify_launch_binding_before_dispatch(
    binding_path: Path = DEFAULT_BINDING_PATH,
) -> Dict[str, Any]:
    """Verify `phase1b_tracka_launch_binding.json` matches historic manifest AND live disk modules."""
    from experiments.run_phase1b_tracka_cluster import (
        EXPECTED_HISTORIC_MANIFEST_CONTENT_SHA256,
        EXPECTED_HISTORIC_MANIFEST_FILE_SHA256,
        HISTORIC_MANIFEST_PATH,
    )

    bpath = Path(binding_path).resolve()
    if not bpath.exists():
        raise FileNotFoundError(f"Launch binding receipt not found: {bpath}")
    data = json.loads(bpath.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)

    # 1. Verify historic manifest hashes
    hm = data["historic_manifest_binding"]
    if hm["manifest_file_sha256"] != EXPECTED_HISTORIC_MANIFEST_FILE_SHA256:
        raise AssertionError("Launch binding historic manifest file SHA-256 mismatch!")
    if hm["manifest_content_sha256"] != EXPECTED_HISTORIC_MANIFEST_CONTENT_SHA256:
        raise AssertionError("Launch binding historic manifest content SHA-256 mismatch!")
    live_m_sha = hashlib.sha256(HISTORIC_MANIFEST_PATH.read_bytes()).hexdigest()
    if live_m_sha != EXPECTED_HISTORIC_MANIFEST_FILE_SHA256:
        raise AssertionError("Historic manifest on disk was modified! Refusing dispatch!")

    # 2. Verify EVERY core module SHA-256 on disk matches launch binding receipt!
    mismatches: List[str] = []
    mod_map = data["finalized_core_module_hashes"]["module_sha256"]
    for rel, expected_sha in sorted(mod_map.items()):
        disk_p = BMP_ROOT / rel
        if not disk_p.exists():
            mismatches.append(f"{rel}: missing")
            continue
        live_sha = hashlib.sha256(disk_p.read_bytes()).hexdigest()
        if live_sha != expected_sha:
            mismatches.append(f"{rel}: disk={live_sha} != binding={expected_sha}")
    if mismatches:
        raise AssertionError(
            "Launch binding module hash mismatch (re-run --write-launch-binding after code edits!):\n"
            + "\n".join(mismatches)
        )

    # 3. Verify 11,520-key dry-run & 130h cap receipt
    dr = data["dry_run_11520_receipt"]
    if (
        dr["n_unique_arm_run_keys"] != 11520
        or dr["n_unique_output_paths"] != 11520
        or dr["n_duplicate_keys"] != 0
        or dr["n_missing_keys"] != 0
        or dr["n_path_collisions"] != 0
        or dr["online_cold_randomized_in_all_blocks"] is not True
    ):
        raise AssertionError(f"Launch binding dry-run receipt failed verification: {dr}")

    bcap = data["budget_contract_and_admission_gate"]
    if (
        float(bcap["hard_cap_core_hours"]) != HARD_CAP_CORE_HOURS
        or not bcap["worst_case_reservation_breakdown_core_hours"]["within_hard_cap"]
    ):
        raise AssertionError("Launch binding 130 core-hour budget plan invalid!")

    return {
        "verified": True,
        "binding_path": str(bpath),
        "binding_bytes": bpath.stat().st_size,
        "binding_file_sha256": hashlib.sha256(bpath.read_bytes()).hexdigest(),
        "n_modules_verified": len(mod_map),
        "canonical_11520_keys_sha256": dr["canonical_11520_keys_sha256"],
    }


# ---------------------------------------------------------------------------
# Cluster Helpers (NEVER run during local unit tests unless explicitly invoked)
# ---------------------------------------------------------------------------


def _load_scheduler_module():
    if str(SCHEDULEURM_SKILL) not in sys.path:
        sys.path.insert(0, str(SCHEDULEURM_SKILL))
    import scheduler  # type: ignore

    return scheduler


def _paper1_stat(scheduler_mod: Any, probe_node: str) -> str:
    _, out, _ = scheduler_mod.run_on(
        probe_node,
        f"stat -c '%Y %n' {shlex.quote(PAPER1_ENV_PATH)} {shlex.quote(PAPER1_WORK_PATH)}",
        timeout=20,
        check=True,
    )
    return out.strip()


def _remote_env_prefix() -> List[str]:
    return [
        "env",
        "CUDA_VISIBLE_DEVICES=",
        "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "OPENBLAS_NUM_THREADS=1",
        "NUMEXPR_NUM_THREADS=1",
        "VECLIB_MAXIMUM_THREADS=1",
        f"LD_LIBRARY_PATH={REMOTE_BASE_LIBDIR}",
    ]


def _resolve_remote_work_dir(run_id: str, remote_run_dir: Optional[str]) -> str:
    clean = str(run_id).strip()
    if not clean or "/" in clean or ".." in clean:
        raise ValueError(f"Invalid run_id={run_id!r}")
    if clean in PROTECTED_RUN_IDS:
        raise RuntimeError(f"Refusing to overwrite protected completed cohort run_id={clean!r}")
    return remote_run_dir if remote_run_dir else f"{REMOTE_BMP_ROOT}/{clean}"


def _submit_batch_with_admission_gate(
    *,
    gate: Phase1BAdmissionGate,
    reservation_id: str,
    stage: str,
    items: int,
    estimated_core_hours: float,
    cmd_parts: List[str],
    signature: str,
    description: str,
    ram_mb: int,
    dry_run: bool,
    dispatch_now: bool,
) -> int:
    # Step 1: Verify admission gate BEFORE touching scheduler.py!
    if dry_run:
        ok, diag = gate.can_admit(estimated_core_hours)
        if not ok:
            raise AdmissionGateRejectedError(f"Dry-run admission REJECTED: {diag}")
    else:
        gate.check_and_reserve(
            reservation_id=reservation_id,
            stage=stage,
            estimated_core_hours=estimated_core_hours,
            n_items=items,
            metadata={"signature": signature},
        )

    cmd_template = shlex.join(cmd_parts)
    sub_cmd = [
        sys.executable,
        str(SCHEDULER_PY),
        "submit-cpu-batch",
        "--items",
        str(items),
        "--cmd-template",
        cmd_template,
        "--cwd",
        REMOTE_REPO_DIR,
        "--nodes",
        ",".join(EXPLICIT_NODES),
        "--signature",
        signature,
        "--description",
        description,
        "--ram-mb",
        str(ram_mb),
        "--project",
        "KG_op",
        "--skip-launch-staging",
        "--env-spec",
        "none",
        "--json",
    ]
    if dry_run:
        sub_cmd.append("--dry-run")

    proc = subprocess.run(sub_cmd, text=True, capture_output=True)
    print(proc.stdout, end="", flush=True)
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr, flush=True)
    if proc.returncode != 0:
        return proc.returncode

    if not dry_run and dispatch_now:
        disp = subprocess.run(
            [sys.executable, str(SCHEDULER_PY), "dispatch"],
            text=True,
            capture_output=True,
        )
        print(disp.stdout, end="", flush=True)
        if disp.stderr:
            print(disp.stderr, end="", file=sys.stderr, flush=True)
        return disp.returncode
    return 0


def cmd_verify_binding(args: argparse.Namespace) -> int:
    res = verify_launch_binding_before_dispatch(Path(args.binding_path))
    print(json.dumps(res, indent=2), flush=True)
    return 0


def cmd_budget_status(args: argparse.Namespace) -> int:
    gate = Phase1BAdmissionGate(
        hard_cap_core_hours=float(args.hard_cap),
        ledger_path=Path(args.ledger_path),
    )
    out = {
        "budget_plan": build_phase1b_budget_admission_plan(float(args.hard_cap)),
        "live_gate_snapshot": gate.snapshot(),
    }
    print(json.dumps(out, indent=2), flush=True)
    return 0


def cmd_sync_repo(args: argparse.Namespace) -> int:
    verify_launch_binding_before_dispatch(Path(args.binding_path))
    scheduler = _load_scheduler_module()
    pre_stat = _paper1_stat(scheduler, args.probe_node)

    rel_files: List[str] = []
    for root_name in ("src", "experiments"):
        base = BMP_ROOT / root_name
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" not in p.parts:
                rel_files.append(p.relative_to(BMP_ROOT).as_posix())
    for extra in (
        "experiments/phase1b_tracka_frozen_manifest.json",
        "experiments/phase1b_tracka_launch_binding.json",
    ):
        if (BMP_ROOT / extra).exists():
            rel_files.append(extra)

    transport = [sys.executable, str(TRANSPORT_PY)]
    listing = "\n".join(sorted(set(rel_files))) + "\n"
    subprocess.run(
        transport
        + [
            "--bulk",
            "--",
            "rsync",
            "-a",
            "--files-from=-",
            "-e",
            shlex.join(SSH_CMD),
            f"{BMP_ROOT}/",
            f"{REMOTE_HOST}:{REMOTE_REPO_DIR}/",
        ],
        input=listing,
        text=True,
        check=True,
    )

    verify_py = (
        "import json, socket, torch, highspy; torch.set_num_threads(1); "
        "import experiments.run_phase1b_tracka_cluster as r1b; "
        "import experiments.dispatch_phase1b_tracka as d1b; "
        "assert d1b.verify_launch_binding_before_dispatch()['verified']; "
        "assert torch.get_num_threads() == 1; "
        "print(json.dumps({'node': socket.gethostname().split('.')[0], 'ok': True, 'torch_threads': torch.get_num_threads()}))"
    )
    node_checks = {}
    for node in EXPLICIT_NODES:
        cmd = shlex.join(
            _remote_env_prefix() + [f"PYTHONPATH={REMOTE_REPO_DIR}", REMOTE_BMP_PYTHON, "-c", verify_py]
        )
        _, out, _ = scheduler.run_on(node, cmd, timeout=45, check=True)
        node_checks[node] = json.loads(out.strip().splitlines()[-1])

    post_stat = _paper1_stat(scheduler, args.probe_node)
    if pre_stat != post_stat:
        raise AssertionError(f"Paper 1 stat changed! pre={pre_stat!r} post={post_stat!r}")

    print(
        json.dumps(
            {
                "action": "sync-repo",
                "status": "passed",
                "n_files_synced": len(set(rel_files)),
                "node_checks": node_checks,
                "paper1_untouched": True,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def cmd_submit_stage(args: argparse.Namespace) -> int:
    verify_launch_binding_before_dispatch(Path(args.binding_path))
    remote_work_dir = _resolve_remote_work_dir(args.run_id, args.remote_run_dir)
    gate = Phase1BAdmissionGate(
        hard_cap_core_hours=float(args.hard_cap),
        ledger_path=Path(args.ledger_path),
    )

    stage_cfg = {
        "submit-stage1-archive": (
            "stage1-archive",
            "stage1-archive-shard",
            STAGE1_ARCHIVE_ITEMS,
            16384,
        ),
        "submit-stage1-target-refs": (
            "stage1-target-ref",
            "stage1-target-ref-shard",
            STAGE1_TARGET_REF_ITEMS,
            16384,
        ),
        "submit-stage2": (
            "stage2-fit-cal",
            "stage2-fit-cal",
            STAGE2_ARCHIVE_ITEMS,
            16384,
        ),
        "submit-stage3": (
            "stage3-eval",
            "stage3-eval-shard",
            STAGE3_TARGET_BLOCKS,
            16384,
        ),
    }
    gate_stage, runner_subcmd, default_items, default_ram = stage_cfg[args.action]
    n_items = int(args.items if args.items is not None else default_items)
    ram_mb = int(args.ram_mb if args.ram_mb is not None else default_ram)
    est_ch = Phase1BAdmissionGate.estimate_stage_shard_core_hours(gate_stage, n_items)

    cmd_parts = _remote_env_prefix() + [
        "PYTHONPATH=.",
        REMOTE_BMP_PYTHON,
        "-u",
        "experiments/run_phase1b_tracka_cluster.py",
        runner_subcmd,
        "--run-id",
        str(args.run_id),
        "--work-dir",
        remote_work_dir,
        "--start",
        "{start}",
        "--end",
        "{end}",
        "--workers",
        "{workers}",
    ]
    res_id = args.reservation_id or f"{args.run_id}/{gate_stage}/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    return _submit_batch_with_admission_gate(
        gate=gate,
        reservation_id=res_id,
        stage=gate_stage,
        items=n_items,
        estimated_core_hours=est_ch,
        cmd_parts=cmd_parts,
        signature=f"BMP_paper2/{args.run_id}/{gate_stage}/{{start}}-{{end}}",
        description=f"BMP P1B {gate_stage} {args.run_id} {{node}} [{{start}},{{end}})",
        ram_mb=ram_mb,
        dry_run=bool(args.dry_run),
        dispatch_now=bool(args.dispatch_now),
    )


def cmd_settle_stage(args: argparse.Namespace) -> int:
    gate = Phase1BAdmissionGate(
        hard_cap_core_hours=float(args.hard_cap),
        ledger_path=Path(args.ledger_path),
    )
    receipt = gate.settle_reservation(
        reservation_id=str(args.reservation_id),
        actual_spent_core_hours=float(args.actual_core_hours),
        status=str(args.status),
        n_budget_contract_failures=int(args.budget_contract_failures),
        notes=args.notes,
    )
    print(json.dumps({"settled": receipt, "gate": gate.snapshot()}, indent=2), flush=True)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    pv = sub.add_parser("verify-binding")
    pv.add_argument("--binding-path", default=str(DEFAULT_BINDING_PATH))

    pb = sub.add_parser("budget-status")
    pb.add_argument("--hard-cap", type=float, default=HARD_CAP_CORE_HOURS)
    pb.add_argument("--ledger-path", default=str(DEFAULT_LEDGER_PATH))

    ps = sub.add_parser("sync-repo")
    ps.add_argument("--binding-path", default=str(DEFAULT_BINDING_PATH))
    ps.add_argument("--probe-node", default="node002")

    for act in (
        "submit-stage1-archive",
        "submit-stage1-target-refs",
        "submit-stage2",
        "submit-stage3",
    ):
        p = sub.add_parser(act)
        p.add_argument("--run-id", default="phase1b_tracka_v1")
        p.add_argument("--remote-run-dir", default=None)
        p.add_argument("--binding-path", default=str(DEFAULT_BINDING_PATH))
        p.add_argument("--ledger-path", default=str(DEFAULT_LEDGER_PATH))
        p.add_argument("--hard-cap", type=float, default=HARD_CAP_CORE_HOURS)
        p.add_argument("--reservation-id", default=None)
        p.add_argument("--items", type=int, default=None)
        p.add_argument("--ram-mb", type=int, default=None)
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--dispatch-now", action="store_true")

    pset = sub.add_parser("settle-stage")
    pset.add_argument("--ledger-path", default=str(DEFAULT_LEDGER_PATH))
    pset.add_argument("--hard-cap", type=float, default=HARD_CAP_CORE_HOURS)
    pset.add_argument("--reservation-id", required=True)
    pset.add_argument("--actual-core-hours", type=float, required=True)
    pset.add_argument("--status", default="complete")
    pset.add_argument("--budget-contract-failures", type=int, default=0)
    pset.add_argument("--notes", default=None)

    args = parser.parse_args(argv)
    if args.action == "verify-binding":
        return cmd_verify_binding(args)
    if args.action == "budget-status":
        return cmd_budget_status(args)
    if args.action == "sync-repo":
        return cmd_sync_repo(args)
    if args.action == "settle-stage":
        return cmd_settle_stage(args)
    return cmd_submit_stage(args)


if __name__ == "__main__":
    raise SystemExit(main())
