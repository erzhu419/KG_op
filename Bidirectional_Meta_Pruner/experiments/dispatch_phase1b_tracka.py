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
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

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


HEALTH_GATE_HALT_STATUSES = frozenset({"failed_health_gate", "budget_contract_failed"})
STAGE_RECEIPT_GLOB_BY_STAGE: Dict[str, str] = {
    "stage1-archive": "stage1_archive_*.json",
    "stage1-target-ref": "stage1_target_ref_*.json",
    "stage2-fit-cal": "stage2_fit_cal_*.json",
    "stage3-eval": "stage3_eval_*.json",
}
STAGE_WORKER_NAME_BY_GATE_STAGE: Dict[str, str] = {
    "stage1-archive": "stage1-archive-shard",
    "stage1-target-ref": "stage1-target-ref-shard",
    "stage2-fit-cal": "stage2-fit-cal",
    "stage3-eval": "stage3-eval-shard",
}
FAILURE_LATCH_FILENAME = "budget_contract_failure_latch.json"


def _extract_receipt_billable_core_hours(data: Mapping[str, Any]) -> float:
    """Extract authoritative billable core-hours from a worker shard receipt (R6-P1-3)."""
    if "billable_core_hours" in data and data["billable_core_hours"] is not None:
        val = float(data["billable_core_hours"])
        if not (math.isfinite(val) and val >= 0.0):
            raise ValueError(f"Invalid billable_core_hours={val!r} in worker receipt")
        return val
    eff_w = max(1, int(data.get("eff_workers", 1)))
    shard_ch = max(0.0, float(data.get("shard_wall_sec", 0.0))) * float(eff_w) / 3600.0
    fallback_candidates = [
        shard_ch,
        float(data.get("sum_arm_core_hours", 0.0)),
        float(data.get("sum_item_core_hours", 0.0)),
        float(data.get("sum_stage2_core_hours", 0.0)),
    ]
    return float(max(x for x in fallback_candidates if math.isfinite(x) and x >= 0.0))


class Phase1BAdmissionGate:
    """Live core-hour budget admission gate (`H_settled + H_outstanding + H_new + H_buffer <= 130.0`).

    Enforces GPT-6 Pro Round-5 §3.2 & Round-6 R6-P1-2 / R6-P1-3:
    - Rejects admission BEFORE submitting any shard whenever
      `spent_core_hours + reserved_core_hours + additional_core_hours + mandatory_overhead_buffer > hard_cap_core_hours`.
    - Automatically ingests run-scoped worker failure latch & shard/block receipts from `work_dir`
      under an exclusive flock BEFORE admitting any new shard.
    - Preserves actual wall costs of failed shards (incl. worker exceptions, startup & teardown)
      via `settle_reservation_from_receipts` and NEVER releases a reservation at 0.0 when receipts
      are missing.
    - Immediately halts all further shard admissions on ANY `budget_contract_failed` event or
      `failed_health_gate` settlement/receipt.
    """

    def __init__(
        self,
        *,
        hard_cap_core_hours: float = HARD_CAP_CORE_HOURS,
        ledger_path: Optional[Path] = None,
        mandatory_overhead_buffer_core_hours: float = 0.0,
        work_dir: Optional[Path] = None,
    ) -> None:
        cap = _validate_hard_cap_core_hours(hard_cap_core_hours)
        buf = float(mandatory_overhead_buffer_core_hours)
        if not (math.isfinite(buf) and buf >= 0.0):
            raise ValueError(f"mandatory_overhead_buffer_core_hours must be >= 0, got {buf}")

        self.hard_cap_core_hours: float = cap
        self.mandatory_overhead_buffer_core_hours: float = buf
        self.ledger_path: Optional[Path] = Path(ledger_path).resolve() if ledger_path else None
        self.work_dir: Optional[Path] = Path(work_dir).resolve() if work_dir else None
        self.spent_core_hours: float = 0.0
        self.active_reservations: Dict[str, Dict[str, Any]] = {}
        self.settled_receipts: List[Dict[str, Any]] = []
        self.rejected_attempts: List[Dict[str, Any]] = []
        self.budget_contract_failures_seen: int = 0
        self.health_gate_halted: bool = False
        self.ingested_failure_sources: List[Dict[str, Any]] = []
        self.consumed_receipt_files: Dict[str, str] = {}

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
        self.health_gate_halted = bool(
            data.get("health_gate_halted", False)
            or data.get("admission_halted_due_to_budget_contract_failure", False)
            or self.budget_contract_failures_seen > 0
        )
        self.ingested_failure_sources = list(data.get("ingested_failure_sources", []))
        self.consumed_receipt_files = dict(data.get("consumed_receipt_files", {}))
        if self.work_dir is None and data.get("work_dir"):
            self.work_dir = Path(str(data["work_dir"])).resolve()

    def _save_ledger(self) -> None:
        if self.ledger_path is None:
            return
        _write_json_atomic(self.ledger_path, self.snapshot())

    def snapshot(self) -> Dict[str, Any]:
        halted = bool(self.budget_contract_failures_seen > 0 or self.health_gate_halted)
        return {
            "hard_cap_core_hours": self.hard_cap_core_hours,
            "mandatory_overhead_buffer_core_hours": self.mandatory_overhead_buffer_core_hours,
            "work_dir": str(self.work_dir) if self.work_dir is not None else None,
            "spent_core_hours": round(self.spent_core_hours, 8),
            "reserved_core_hours": round(self.reserved_core_hours, 8),
            "committed_core_hours": round(self.committed_core_hours, 8),
            "remaining_admissible_core_hours": round(self.remaining_admissible_core_hours, 8),
            "within_hard_cap": bool(self.committed_core_hours <= self.hard_cap_core_hours),
            "budget_contract_failures_seen": int(self.budget_contract_failures_seen),
            "health_gate_halted": halted,
            "admission_halted_due_to_budget_contract_failure": halted,
            "ingested_failure_sources": list(self.ingested_failure_sources),
            "consumed_receipt_files": dict(self.consumed_receipt_files),
            "active_reservations": dict(self.active_reservations),
            "settled_receipts": list(self.settled_receipts),
            "rejected_attempts": list(self.rejected_attempts),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }

    def _ingest_work_dir_failures_unlocked(self, eff_work_dir: Optional[Path]) -> Dict[str, Any]:
        """Scan `eff_work_dir` failure latch, shard receipts, and block receipts for health-gate trips (R6-P1-2)."""
        if eff_work_dir is None:
            return {"scanned": False, "n_detected_budget_failures": 0, "sources": []}
        wd = Path(eff_work_dir).resolve()
        if not wd.exists():
            return {"scanned": False, "n_detected_budget_failures": 0, "sources": []}

        detected_sources: List[Dict[str, Any]] = []
        max_latch_bf = 0
        shard_bf_sum = 0
        block_bf_sum = 0
        health_trip_seen = False

        # 1. Persistent run-scoped failure latch
        latch_p = wd / "shard_receipts" / FAILURE_LATCH_FILENAME
        if latch_p.exists():
            ldata = json.loads(latch_p.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)
            l_bf = int(
                ldata.get(
                    "total_budget_contract_failures",
                    ldata.get("n_budget_contract_failed", 0),
                )
            )
            if bool(ldata.get("latch_tripped", False)) or l_bf > 0 or bool(ldata.get("failed_keys")):
                eff_l_bf = max(l_bf, len(ldata.get("failed_keys", [])), 1)
                max_latch_bf = max(max_latch_bf, eff_l_bf)
                health_trip_seen = True
                detected_sources.append(
                    {
                        "kind": "failure_latch",
                        "path": str(latch_p),
                        "n_budget_contract_failed": eff_l_bf,
                        "status": "latch_tripped",
                    }
                )

        # 2. All worker shard receipts
        sdir = wd / "shard_receipts"
        if sdir.exists():
            for sp in sorted(sdir.glob("*.json")):
                if sp.name == FAILURE_LATCH_FILENAME:
                    continue
                sdata = json.loads(sp.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)
                s_bf = int(sdata.get("n_budget_contract_failed", 0))
                s_status = str(sdata.get("status", ""))
                if s_bf > 0 or s_status in HEALTH_GATE_HALT_STATUSES:
                    eff_s_bf = max(s_bf, 1)
                    shard_bf_sum += eff_s_bf
                    health_trip_seen = True
                    detected_sources.append(
                        {
                            "kind": "shard_receipt",
                            "path": str(sp),
                            "stage": sdata.get("stage"),
                            "n_budget_contract_failed": eff_s_bf,
                            "status": s_status,
                        }
                    )

        # 3. Stage-3 block receipts (`stage3_blocks/` is canonical; check legacy alias too)
        for bdir_name in ("stage3_blocks", "stage3_block_receipts"):
            bdir = wd / bdir_name
            if not bdir.exists():
                continue
            for bp in sorted(bdir.rglob("*.json")):
                bdata = json.loads(bp.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)
                b_bf = int(bdata.get("n_budget_contract_failed", 0))
                b_status = str(bdata.get("status", ""))
                if b_bf > 0 or b_status in HEALTH_GATE_HALT_STATUSES:
                    eff_b_bf = max(b_bf, 1)
                    block_bf_sum += eff_b_bf
                    health_trip_seen = True
                    detected_sources.append(
                        {
                            "kind": "block_receipt",
                            "path": str(bp),
                            "n_budget_contract_failed": eff_b_bf,
                            "status": b_status,
                        }
                    )

        total_detected = max(max_latch_bf, shard_bf_sum, block_bf_sum)
        if health_trip_seen:
            self.health_gate_halted = True
            self.budget_contract_failures_seen = max(
                self.budget_contract_failures_seen, total_detected, 1
            )
            seen_paths = {s.get("path") for s in self.ingested_failure_sources}
            for src in detected_sources:
                if src["path"] not in seen_paths:
                    self.ingested_failure_sources.append(src)
                    seen_paths.add(src["path"])
        return {
            "scanned": True,
            "n_detected_budget_failures": int(total_detected),
            "health_trip_seen": bool(health_trip_seen),
            "sources": detected_sources,
        }

    def ingest_worker_receipts(self, work_dir: Optional[Path] = None) -> Dict[str, Any]:
        """Thread/process-safe ingestion of worker receipts & failure latch into the gate ledger."""
        eff_wd = Path(work_dir).resolve() if work_dir is not None else self.work_dir
        with self._ledger_lock():
            if self.ledger_path is not None and self.ledger_path.exists():
                self._load_ledger()
            res = self._ingest_work_dir_failures_unlocked(eff_wd)
            if res.get("health_trip_seen"):
                self._save_ledger()
            return res

    def can_admit(
        self,
        additional_core_hours: float,
        *,
        work_dir: Optional[Path] = None,
        _skip_ingest: bool = False,
    ) -> Tuple[bool, Dict[str, Any]]:
        add = float(additional_core_hours)
        if not (math.isfinite(add) and add >= 0.0):
            return False, {
                "allowed": False,
                "reason": f"invalid_additional_core_hours:{additional_core_hours}",
            }
        if not _skip_ingest:
            eff_wd = Path(work_dir).resolve() if work_dir is not None else self.work_dir
            if eff_wd is not None:
                self._ingest_work_dir_failures_unlocked(eff_wd)
        if self.budget_contract_failures_seen > 0 or self.health_gate_halted:
            return False, {
                "allowed": False,
                "reason": "halted_due_to_prior_budget_contract_failure",
                "budget_contract_failures_seen": int(self.budget_contract_failures_seen),
                "health_gate_halted": True,
                "ingested_failure_sources": list(self.ingested_failure_sources),
            }
        projected = self.committed_core_hours + add
        ok = bool(projected <= self.hard_cap_core_hours)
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
        work_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Atomically ingest worker failure receipts/latch, verify admission, and record reservation BEFORE submitting any cluster shard."""
        rid = str(reservation_id).strip()
        if not rid:
            raise ValueError("reservation_id must be non-empty")

        with self._ledger_lock():
            if self.ledger_path is not None and self.ledger_path.exists():
                self._load_ledger()
            eff_wd = Path(work_dir).resolve() if work_dir is not None else self.work_dir
            self._ingest_work_dir_failures_unlocked(eff_wd)
            if rid in self.active_reservations:
                raise ValueError(f"Duplicate active reservation_id={rid!r}")

            ok, diag = self.can_admit(estimated_core_hours, _skip_ingest=True)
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
        source_receipt_paths: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Settle an active reservation using ACTUAL worker receipts (preserves failed wall costs!)."""
        rid = str(reservation_id)
        spent = float(actual_spent_core_hours)
        if not (math.isfinite(spent) and spent >= 0.0):
            raise ValueError(f"actual_spent_core_hours must be finite >= 0, got {actual_spent_core_hours}")
        n_bf = int(n_budget_contract_failures)
        if n_bf < 0:
            raise ValueError(f"n_budget_contract_failures must be >= 0, got {n_bf}")
        st_str = str(status)
        eff_n_bf = max(n_bf, 1) if st_str in HEALTH_GATE_HALT_STATUSES else n_bf

        with self._ledger_lock():
            if self.ledger_path is not None and self.ledger_path.exists():
                self._load_ledger()
            if rid not in self.active_reservations:
                raise KeyError(f"Unknown active reservation_id={rid!r}")

            ticket = self.active_reservations.pop(rid)
            self.spent_core_hours += spent
            self.budget_contract_failures_seen += eff_n_bf
            if eff_n_bf > 0 or st_str in HEALTH_GATE_HALT_STATUSES:
                self.health_gate_halted = True
            receipt = {
                "reservation_id": rid,
                "stage": ticket["stage"],
                "n_items": ticket["n_items"],
                "reserved_core_hours": ticket["reserved_core_hours"],
                "actual_spent_core_hours": spent,
                "status": st_str,
                "n_budget_contract_failures": eff_n_bf,
                "source_receipt_paths": list(source_receipt_paths) if source_receipt_paths else [],
                "notes": notes,
                "settled_utc": datetime.now(timezone.utc).isoformat(),
            }
            self.settled_receipts.append(receipt)
            self._save_ledger()
            return receipt

    def settle_reservation_from_receipts(
        self,
        *,
        reservation_id: str,
        work_dir: Optional[Path] = None,
        receipt_paths: Optional[Sequence[Path]] = None,
        expected_n_receipts: int = 1,
        allow_partial_failure_settlement: bool = False,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Receipt-driven settlement barrier with ownership, anti-reuse, and item-coverage checks.

        Reads actual worker shard receipts from disk under `_ledger_lock()`, verifies:
        1) Every receipt exists, matches the reservation's stage, and has NOT already been consumed
           by another reservation (zero double-billing / cross-reservation reuse).
        2) Total disjoint item coverage across the supplied receipts satisfies `ticket["n_items"]`
           (unless `allow_partial_failure_settlement=True` for an explicitly failed partial shard),
           so a single shard receipt can NEVER prematurely release a multi-shard reservation!
        3) Missing or incomplete receipts raise `FileNotFoundError`/`ValueError` while keeping
           `reservation_id` ACTIVE in `active_reservations`.
        4) Complete `billable_core_hours` (incl. worker exceptions, startup & teardown) and any
           `n_budget_contract_failed` / `failed_health_gate` trips are recorded atomically.
        """
        rid = str(reservation_id)
        eff_wd = Path(work_dir).resolve() if work_dir is not None else self.work_dir

        with self._ledger_lock():
            if self.ledger_path is not None and self.ledger_path.exists():
                self._load_ledger()
            if rid not in self.active_reservations:
                raise KeyError(f"Unknown active reservation_id={rid!r}")
            ticket = self.active_reservations[rid]
            stage = str(ticket["stage"])
            expected_worker_stage = STAGE_WORKER_NAME_BY_GATE_STAGE.get(stage)
            expected_items = int(ticket.get("n_items", 0))

            resolved_paths: List[Path] = []
            if receipt_paths is not None:
                for rp in receipt_paths:
                    p = Path(rp).resolve()
                    if not p.exists():
                        raise FileNotFoundError(
                            f"Cannot settle {rid!r}: missing worker receipt {p}; reservation kept ACTIVE."
                        )
                    resolved_paths.append(p)
            else:
                if eff_wd is None:
                    raise ValueError(
                        f"Cannot settle {rid!r} from receipts without work_dir or receipt_paths."
                    )
                pattern = STAGE_RECEIPT_GLOB_BY_STAGE.get(stage, "*.json")
                sdir = eff_wd / "shard_receipts"
                if sdir.exists():
                    resolved_paths = [
                        p
                        for p in sorted(sdir.glob(pattern))
                        if p.name != FAILURE_LATCH_FILENAME
                        and str(p.resolve()) not in self.consumed_receipt_files
                    ]

            if len(resolved_paths) < max(1, int(expected_n_receipts)):
                raise FileNotFoundError(
                    f"Cannot settle {rid!r} ({stage}): found {len(resolved_paths)} unconsumed worker receipts, "
                    f"expected >= {max(1, int(expected_n_receipts))}; reservation kept ACTIVE."
                )

            # Deduplicate supplied paths and enforce anti-reuse ownership check
            unique_paths: List[Path] = []
            seen_local: set[str] = set()
            for rp in resolved_paths:
                rps = str(rp.resolve())
                if rps in seen_local:
                    raise ValueError(
                        f"Cannot settle {rid!r}: duplicate receipt path {rps}; reservation kept ACTIVE."
                    )
                if rps in self.consumed_receipt_files:
                    owner = self.consumed_receipt_files[rps]
                    raise ValueError(
                        f"Cannot settle {rid!r}: receipt {rps} was already consumed by {owner!r}; "
                        "reservation kept ACTIVE."
                    )
                seen_local.add(rps)
                unique_paths.append(rp.resolve())

            total_billable_ch = 0.0
            total_bf = 0
            total_failures = 0
            any_health_halt = False
            covered_indices: set[int] = set()

            for rp in unique_paths:
                rdata = json.loads(rp.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)
                r_stage = str(rdata.get("stage", ""))
                if expected_worker_stage is not None and r_stage != expected_worker_stage:
                    raise ValueError(
                        f"Cannot settle {rid!r} ({stage}): receipt {rp.name} has stage={r_stage!r}, "
                        f"expected {expected_worker_stage!r}; reservation kept ACTIVE."
                    )
                if "start" not in rdata or "end" not in rdata:
                    raise ValueError(
                        f"Cannot settle {rid!r}: receipt {rp.name} is missing mandatory integer "
                        "'start'/'end' shard range bounds; reservation kept ACTIVE."
                    )
                s_lo, s_hi = int(rdata["start"]), int(rdata["end"])
                if s_lo < 0 or s_hi <= s_lo:
                    raise ValueError(
                        f"Cannot settle {rid!r}: invalid shard range [{s_lo}, {s_hi}) in {rp.name}; "
                        "reservation kept ACTIVE."
                    )
                shard_set = set(range(s_lo, s_hi))
                overlap = covered_indices & shard_set
                if overlap:
                    raise ValueError(
                        f"Cannot settle {rid!r}: overlapping shard range in {rp.name} "
                        f"({len(overlap)} overlapping indices); reservation kept ACTIVE."
                    )
                covered_indices.update(shard_set)

                total_billable_ch += _extract_receipt_billable_core_hours(rdata)
                r_bf = int(rdata.get("n_budget_contract_failed", 0))
                r_fail = int(rdata.get("n_failures", 0))
                r_status = str(rdata.get("status", ""))
                total_bf += r_bf
                total_failures += r_fail
                if r_bf > 0 or r_status in HEALTH_GATE_HALT_STATUSES:
                    any_health_halt = True

            total_covered_items = len(covered_indices)
            if (
                expected_items > 0
                and total_covered_items < expected_items
                and not (allow_partial_failure_settlement and (total_failures > 0 or any_health_halt))
            ):
                raise ValueError(
                    f"Cannot settle {rid!r} ({stage}): receipts cover only {total_covered_items} of "
                    f"{expected_items} reserved items; reservation kept ACTIVE."
                )

            # Also ingest latch/block receipts inside eff_wd (capture prev_bf first to avoid double-counting)
            prev_bf = int(self.budget_contract_failures_seen)
            self._ingest_work_dir_failures_unlocked(eff_wd)
            if self.health_gate_halted:
                any_health_halt = True

            if any_health_halt:
                eff_status = "failed_health_gate"
                eff_bf = max(total_bf, 1)
            elif total_failures > 0:
                eff_status = "failed"
                eff_bf = total_bf
            else:
                eff_status = "complete"
                eff_bf = 0

            self.active_reservations.pop(rid)
            self.spent_core_hours += total_billable_ch
            self.budget_contract_failures_seen = max(
                self.budget_contract_failures_seen,
                prev_bf + eff_bf,
            )
            if any_health_halt:
                self.health_gate_halted = True
            for rp in unique_paths:
                self.consumed_receipt_files[str(rp)] = rid

            settled = {
                "reservation_id": rid,
                "stage": stage,
                "n_items": ticket["n_items"],
                "n_items_covered_by_receipts": int(total_covered_items),
                "reserved_core_hours": ticket["reserved_core_hours"],
                "actual_spent_core_hours": total_billable_ch,
                "status": eff_status,
                "n_failures": int(total_failures),
                "n_budget_contract_failures": int(eff_bf),
                "source_receipt_paths": [str(p) for p in unique_paths],
                "notes": notes,
                "settled_utc": datetime.now(timezone.utc).isoformat(),
            }
            self.settled_receipts.append(settled)
            self._save_ledger()
            return settled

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


def _sync_remote_receipts_for_gate(remote_work_dir: str, local_mirror_dir: Path) -> Path:
    """Fail-closed sync of remote `shard_receipts/` & `stage3_blocks/` BEFORE admission check.

    Explicitly checks remote directory existence via SSH first; ONLY skips rsync when a remote
    directory is verified absent (first stage before any worker runs). Whenever a remote receipt
    directory exists, requires exact `rsync` returncode == 0 (never ignoring exit 23/24!).
    """
    mirror_root = Path(local_mirror_dir).resolve()
    mirror_root.mkdir(parents=True, exist_ok=True)
    for sub_name in ("shard_receipts", "stage3_blocks"):
        remote_sub = f"{remote_work_dir}/{sub_name}"
        probe = subprocess.run(
            SSH_CMD
            + [
                REMOTE_HOST,
                f"if [ -d {shlex.quote(remote_sub)} ]; then echo EXISTS; else echo MISSING; fi",
            ],
            text=True,
            capture_output=True,
        )
        if probe.returncode != 0:
            raise RuntimeError(
                f"Failed probing remote {remote_sub} before admission gate "
                f"(rc={probe.returncode}): {probe.stderr}"
            )
        state = probe.stdout.strip().splitlines()[-1] if probe.stdout.strip() else ""
        if state == "MISSING":
            continue
        if state != "EXISTS":
            raise RuntimeError(
                f"Unexpected remote probe output for {remote_sub}: {probe.stdout!r}"
            )
        dest = mirror_root / sub_name
        dest.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            [
                "rsync",
                "-az",
                "-e",
                shlex.join(SSH_CMD),
                f"{REMOTE_HOST}:{remote_sub}/",
                f"{dest}/",
            ],
            text=True,
            capture_output=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Fail-closed: rsync of remote {remote_sub} failed before admission gate "
                f"(rc={proc.returncode}): {proc.stderr}"
            )
    return mirror_root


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
    work_dir: Optional[Path] = None,
) -> int:
    # Step 1: Ingest worker failure receipts/latch & verify admission gate BEFORE touching scheduler.py!
    if dry_run:
        if work_dir is not None or gate.work_dir is not None:
            gate.ingest_worker_receipts(work_dir)
        ok, diag = gate.can_admit(estimated_core_hours, work_dir=work_dir)
        if not ok:
            raise AdmissionGateRejectedError(f"Dry-run admission REJECTED: {diag}")
    else:
        gate.check_and_reserve(
            reservation_id=reservation_id,
            stage=stage,
            estimated_core_hours=estimated_core_hours,
            n_items=items,
            metadata={"signature": signature},
            work_dir=work_dir,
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
    _validate_hard_cap_core_hours(float(args.hard_cap))
    verify_launch_binding_before_dispatch(Path(args.binding_path))
    remote_work_dir = _resolve_remote_work_dir(args.run_id, args.remote_run_dir)
    local_work_dir: Optional[Path] = (
        Path(args.work_dir).resolve() if getattr(args, "work_dir", None) else None
    )
    if local_work_dir is None and not bool(getattr(args, "skip_remote_sync", False)):
        mirror_dir = Path(args.ledger_path).resolve().parent / f".receipts_mirror_{args.run_id}"
        local_work_dir = _sync_remote_receipts_for_gate(remote_work_dir, mirror_dir)

    gate = Phase1BAdmissionGate(
        hard_cap_core_hours=float(args.hard_cap),
        ledger_path=Path(args.ledger_path),
        work_dir=local_work_dir,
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
        work_dir=local_work_dir,
    )


def cmd_settle_stage(args: argparse.Namespace) -> int:
    wd = Path(args.work_dir).resolve() if getattr(args, "work_dir", None) else None
    gate = Phase1BAdmissionGate(
        hard_cap_core_hours=float(args.hard_cap),
        ledger_path=Path(args.ledger_path),
        work_dir=wd,
    )
    receipt_paths = [Path(p) for p in (getattr(args, "receipt_path", None) or [])]
    if receipt_paths or wd is not None:
        receipt = gate.settle_reservation_from_receipts(
            reservation_id=str(args.reservation_id),
            work_dir=wd,
            receipt_paths=receipt_paths if receipt_paths else None,
            expected_n_receipts=int(getattr(args, "expected_receipts", 1)),
            allow_partial_failure_settlement=bool(
                getattr(args, "allow_partial_failure_settlement", False)
            ),
            notes=args.notes,
        )
    else:
        manual_reason = getattr(args, "manual_override_reason", None)
        if not manual_reason or args.actual_core_hours is None or float(args.actual_core_hours) <= 0.0:
            raise ValueError(
                "CLI settle-stage requires --work-dir/--receipt-path (receipt-driven settlement). "
                "Zero-cost or receipt-free manual settlement is forbidden without explicit "
                "--manual-override-reason AND --actual-core-hours > 0."
            )
        receipt = gate.settle_reservation(
            reservation_id=str(args.reservation_id),
            actual_spent_core_hours=float(args.actual_core_hours),
            status=str(args.status),
            n_budget_contract_failures=int(args.budget_contract_failures),
            notes=f"manual_override:{manual_reason}" + (f" | {args.notes}" if args.notes else ""),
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
        p.add_argument("--work-dir", default=None)
        p.add_argument("--skip-remote-sync", action="store_true")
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
    pset.add_argument("--work-dir", default=None)
    pset.add_argument("--receipt-path", action="append", default=None)
    pset.add_argument("--expected-receipts", type=int, default=1)
    pset.add_argument("--allow-partial-failure-settlement", action="store_true")
    pset.add_argument("--actual-core-hours", type=float, default=None)
    pset.add_argument("--manual-override-reason", default=None)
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
