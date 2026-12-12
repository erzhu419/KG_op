#!/usr/bin/env python3
"""Double-anonymous fail-closed reviewer reproduction & verification entry point.

Audits all packaged inputs strictly fail-closed using explicit ValueError checks
(never Python `assert`, so PYTHONOPTIMIZE=1 / `-O` cannot bypass validation):
  - Verifies pinned SHA-256 digest and 2,131 unique paths of the anonymized Study 2 manifest;
  - Recomputes Study 2 Table 2 (all 13/13 primary component estimates, t, df=47/Welch df,
    relative-precision p-values, 4 Holm-adjusted p-values, 10,000-resample bootstrap floor
    0.0004, and all 4/4 secondary contrasts);
  - Recomputes Study 2 Table 3 & Tables EC.9-EC.10 (exact 10-arm set equality per family,
    all 288 blocks, all 20/20 archive-specific ID means, per-archive ID n=48 & OOD n=12
    Clopper-Pearson 95% CIs, fixing intensities, and EB+B0 = 191/0/0/97);
  - Audits Study 2 Table EC.8 across all 6/6 offline calibration diagnostics;
  - Recomputes Study 2 Table EC.11 across exact archive set {0, 1} from unrounded IEEE-754
    offline cost scalars and per-archive ID means (both 50% and 100% allocations);
  - Reconciles all 229/229 individual compute receipts against summary & stage subtotals;
  - Audits ALL Study 1 tables cell-by-cell under `[COPIED SEALED SUMMARY CHECK]`
    (Table 1 Panels A & B + 144-target recomputed p=0.4419, Table EC.3 all 10 arms incl.
    N_BE_full, Table EC.4 all 8 archives, Table EC.5 all 8 rows, Table EC.6 all 8 rows incl.
    Ep.0 cert rates, and Table EC.7 all 4 CFLP grids);
  - Reconstructs the two paired contrasts in eight new calibration blocks.
  - Emits 10 CSV tables to `output_tables/` and lazily imports `generate_figures.py` to
    generate 4 PDF and 4 PNG files in `output_figures/`.

Pass `--verify-only` in strictly read-only environments to execute every check in memory
without importing Matplotlib or writing any files. Zero external paths.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

PKG_DIR = Path(__file__).resolve().parent
DATA = PKG_DIR / "data"
OUT_TABLES = PKG_DIR / "output_tables"
OUT_FIGURES = PKG_DIR / "output_figures"

EXPECTED_MANIFEST_SHA256 = "51042150103b46ade40d85f88f7fe2c41d825ef191ef1607aeaf263f8b7f4bb8"

REQUIRED_FILES = [
    "protocols.json",
    "prospective.json",
    "prospective_protocol.md",
    "block_protocol.md",
    "blocks.json.gz",
    "diagnostics.json",
    "discovery.json",
    "probe_timing.json",
    "sioux_topology.json",
    "calibration_indices.json",
    "witness_padding.json",
    "first_receipts.json",
    "optionc_study2_global_holm_summary.json",
    "optionc_study2b_mmcn_confirmation_summary.json",
    "optionc_study2a_mcnf_confirmation_summary.json",
    "optionc_study2_breakeven_audit.json",
    "optionc_study2_confirmation_gate.json",
    "phase1b_tracka_confirmation_summary.json",
    "phase1b_tracka_v2_diagnostics.json",
    "phase1b_tracka_v2_reporting_addendum.json",
    "path2a_dev_gate_summary.json",
    "study2_receipts_229.json",
    "study2_receipt_summary.json",
    "study2_per_archive_id_means.json",
    "study2_execution_SHA256SUMS.txt",
    "stage2_diag/mmcn_p1_archive_0_diag.json",
    "stage2_diag/mmcn_p1_archive_1_diag.json",
    "stage2_diag/mmcn_p1_archive_2_diag.json",
    "stage2_diag/mcnf_b_archive_0_diag.json",
    "stage2_diag/mcnf_b_archive_1_diag.json",
    "stage2_diag/mcnf_b_archive_2_diag.json",
]

SHA_LINE_RE = re.compile(r"^([0-9a-f]{64})  (\S+)$")


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"FAIL-CLOSED: {msg}")


def load_json(rel_path: str) -> Any:
    p = DATA / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"FAIL-CLOSED: Missing required data file: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def write_csv(filename: str, fieldnames: list[str], rows: list[dict[str, Any]], verify_only: bool) -> Path | None:
    if verify_only:
        return None
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    path = OUT_TABLES / filename
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def check_close(val: float, expected: float, tol: float, label: str) -> float:
    err = abs(float(val) - float(expected))
    require(err <= tol, f"Mismatch on {label}: got {val!r}, expected {expected!r} (diff={err:.3e} > tol={tol:.3e})")
    return err


def check_rel_close(val: float, expected: float, rel_tol: float, abs_tol: float, label: str) -> float:
    err = abs(float(val) - float(expected))
    limit = max(abs_tol, rel_tol * abs(float(expected)))
    require(err <= limit, f"Rel mismatch on {label}: got {val!r}, expected {expected!r} (diff={err:.3e} > limit={limit:.3e})")
    return err


def clopper_pearson_95(k: int, n: int) -> tuple[float, float]:
    require(0 <= k <= n and n > 0, f"Invalid Clopper-Pearson counts k={k}, n={n}")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def paired_margin_test(ya: np.ndarray, yb: np.ndarray, m: float = 0.0) -> dict[str, float]:
    d = (1.0 - m) * yb - ya
    n = int(d.size)
    mu = float(np.mean(d))
    se = float(np.std(d, ddof=1) / math.sqrt(n))
    t_stat = mu / se
    p_one = float(stats.t.sf(t_stat, df=n - 1))
    return {
        "n": n,
        "df": n - 1,
        "mean_a": float(np.mean(ya)),
        "mean_b": float(np.mean(yb)),
        "saving": float(np.mean(yb - ya)),
        "margin_mean": mu,
        "se": se,
        "t": t_stat,
        "p": p_one,
    }


def welch_one_sided(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    diff = float(np.mean(x) - np.mean(y))
    vx = float(np.var(x, ddof=1))
    vy = float(np.var(y, ddof=1))
    nx, ny = int(x.size), int(y.size)
    se2 = vx / nx + vy / ny
    t_stat = diff / math.sqrt(se2)
    df = (se2 ** 2) / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
    p_one = float(stats.t.sf(t_stat, df=df))
    crit = float(stats.t.ppf(0.975, df=df))
    ci = (diff - crit * math.sqrt(se2), diff + crit * math.sqrt(se2))
    return {
        "mean_a": float(np.mean(x)),
        "mean_b": float(np.mean(y)),
        "diff": diff,
        "se": math.sqrt(se2),
        "t": t_stat,
        "df": df,
        "p": p_one,
        "ci95": ci,
    }


def holm_adjust(raw_p: dict[str, float]) -> dict[str, float]:
    keys = sorted(raw_p.keys(), key=lambda k: raw_p[k])
    m = len(keys)
    adj: dict[str, float] = {}
    running = 0.0
    for idx, k in enumerate(keys):
        val = min(1.0, (m - idx) * raw_p[k])
        running = max(running, val)
        adj[k] = running
    return adj


def bootstrap_paired_one_sided_p(d: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> float:
    n = d.size
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    return float((np.sum(boot_means <= 0.0) + 1) / (n_boot + 1))


def bootstrap_welch_one_sided_p(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = 10000) -> float:
    ix = rng.integers(0, x.size, size=(n_boot, x.size))
    iy = rng.integers(0, y.size, size=(n_boot, y.size))
    boot_diffs = x[ix].mean(axis=1) - y[iy].mean(axis=1)
    return float((np.sum(boot_diffs <= 0.0) + 1) / (n_boot + 1))


def check_required_files_and_manifest() -> None:
    print("=== 0. Fail-Closed Input & Pinned 2,131-File SHA-256 Manifest Gate ===")
    missing = [rel for rel in REQUIRED_FILES if not (DATA / rel).is_file()]
    require(not missing, f"Missing required files in data/: {missing}")

    require(hashlib.sha256((DATA / "prospective_protocol.md").read_bytes()).hexdigest() ==
            "d9c7c990dd9ffb7ae688bf5f73ec088534edfe1d01287a71e6a5485c5933d963", "Prospective protocol excerpt")
    require(hashlib.sha256((DATA / "block_protocol.md").read_bytes()).hexdigest() ==
            "8461b2f64238ca751734e41611d3d3e4bbdefeab4a5f97a3ad5948c853bc28dd", "Eight-block protocol")
    raw = (DATA / "protocols.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == "3413f0d0224d1e060934e0e5ba011e829173b2e9840230a11893db1ec8205b77",
            "Internal protocol extracts changed")
    from datetime import datetime
    plans = json.loads(raw)
    study1 = json.loads((DATA / "phase1b_tracka_confirmation_summary.json").read_bytes())
    lock = json.loads((DATA / "optionc_study2_confirmation_gate.json").read_bytes())
    study2 = json.loads((DATA / "optionc_study2_global_holm_summary.json").read_bytes())
    stamp = datetime.fromisoformat
    abort = plans["study1_interruption"]
    ledger = study1["compute_ledger"]
    require(plans["study1_initial"]["test"] == plans["study1_launch"]["test"]
            and (abort["failures"], abort["protected_attempts"]) == (10, 478)
            and abs(ledger["total_core_hours"] - ledger["shard_receipts_billable_core_hours"]
                    - abort["charged_h"]) < 1e-7, "Study 1 amendment or charge mismatch")
    require(plans["study1"]["manifest_content_sha256"] == study1["manifest_content_sha256"]
            and stamp(plans["study1"]["recorded_utc"]) < stamp(plans["study1_initial"]["recorded_utc"])
            < stamp(abort["settled_utc"]) < stamp(plans["study1_launch"]["recorded_utc"])
            < stamp(study1["aggregated_utc"]), "Study 1 plan / summary mismatch")
    require(lock["targets_untouched_before_lock"] is True
            and plans["study2"]["recorded_utc"] == plans["study2_analysis"]["recorded_utc"]
            and stamp(plans["study2"]["recorded_utc"]) < stamp(lock["generated_utc"])
            < stamp(study2["generated_utc"]), "Study 2 plan / lock mismatch")
    manifest_path = DATA / "study2_execution_SHA256SUMS.txt"
    manifest_bytes = manifest_path.read_bytes()
    actual_sha = hashlib.sha256(manifest_bytes).hexdigest()
    require(
        actual_sha == EXPECTED_MANIFEST_SHA256,
        f"Manifest digest mismatch: got {actual_sha}, expected {EXPECTED_MANIFEST_SHA256}",
    )

    sha_lines = manifest_bytes.decode("utf-8").splitlines()
    require(len(sha_lines) == 2131, f"Expected 2131 manifest entries, got {len(sha_lines)}")
    paths: list[str] = []
    for i, ln in enumerate(sha_lines):
        m = SHA_LINE_RE.match(ln)
        require(m is not None, f"Malformed SHA-256 line at index {i + 1}")
        paths.append(m.group(2))
    require(len(set(paths)) == 2131, f"Duplicate paths detected in manifest ({len(set(paths))} unique != 2131)")
    print(f"  Verified all {len(REQUIRED_FILES)} packaged data files, pinned manifest SHA-256, and 2,131 unique entries [PASS]")


def verify_table2_study2_holm_and_bootstrap(verify_only: bool) -> float:
    print("\n=== 1. Recomputing Table 2 (All 13 Primary Components, df=47, Global Holm, 10k Bootstrap & Secondary) ===")
    mm = load_json("optionc_study2b_mmcn_confirmation_summary.json")
    mc = load_json("optionc_study2a_mcnf_confirmation_summary.json")
    holm_ref = load_json("optionc_study2_global_holm_summary.json")

    def vec(doc: dict[str, Any], arm: str, field: str = "y_primary") -> np.ndarray:
        arr = np.asarray(doc["target_id_vectors"][arm][field], dtype=float)
        require(arr.size == 48, f"Expected 48 target observations for {arm}.{field}, got {arr.size}")
        return arr

    h1 = {
        "vs_Cold": paired_margin_test(vec(mm, "OptSet-Coord-EB"), vec(mm, "Cold-Start"), 0.25),
        "vs_NN": paired_margin_test(vec(mm, "OptSet-Coord-EB"), vec(mm, "Nearest-Context"), 0.25),
        "vs_OptSetLP": paired_margin_test(vec(mm, "OptSet-Coord-EB"), vec(mm, "OptSet-LPThresh"), 0.25),
    }
    h2 = {
        "vs_CS_Cold": paired_margin_test(vec(mm, "OptSet-Coord-EB"), vec(mm, "CS-Cold"), 0.25),
        "vs_CS_Warm": paired_margin_test(vec(mm, "OptSet-Coord-EB"), vec(mm, "CS-WarmLocPred"), 0.25),
        "disc_vs_CS_Cold": paired_margin_test(vec(mm, "OptSet-Coord-EB", "t_disc_lref"), vec(mm, "CS-Cold", "t_disc_uref"), 0.0),
        "disc_vs_CS_Warm": paired_margin_test(vec(mm, "OptSet-Coord-EB", "t_disc_lref"), vec(mm, "CS-WarmLocPred", "t_disc_uref"), 0.0),
    }
    h3 = {
        "Equiv_vs_Cold": paired_margin_test(vec(mm, "OptSet-Coord-Equiv"), vec(mm, "Cold-Start"), 0.25),
        "Equiv_vs_NN": paired_margin_test(vec(mm, "OptSet-Coord-Equiv"), vec(mm, "Nearest-Context"), 0.25),
        "Equiv_vs_OptSetLP": paired_margin_test(vec(mm, "OptSet-Coord-Equiv"), vec(mm, "OptSet-LPThresh"), 0.25),
        "Equiv_vs_CS_Warm": paired_margin_test(vec(mm, "OptSet-Coord-Equiv"), vec(mm, "CS-WarmLocPred"), 0.25),
    }
    s_mm_cs = vec(mm, "CS-WarmLocPred") - vec(mm, "OptSet-Coord-EB")
    s_mc_cs = vec(mc, "CS-WarmLocPred") - vec(mc, "OptSet-Coord-EB")
    s_mm_nn = vec(mm, "Nearest-Context") - vec(mm, "OptSet-Coord-EB")
    s_mc_nn = vec(mc, "Nearest-Context") - vec(mc, "OptSet-Coord-EB")
    hcross = {
        "saving_vs_CS_Warm": welch_one_sided(s_mm_cs, s_mc_cs),
        "saving_vs_NN": welch_one_sided(s_mm_nn, s_mc_nn),
    }

    for hid, group in (("H_III_1", h1), ("H_III_2", h2), ("H_III_3", h3)):
        ref_group = holm_ref["components"][hid]
        require(set(group.keys()) == set(ref_group.keys()), f"Component key mismatch in {hid}")
        for cname, c in group.items():
            ref = ref_group[cname]
            require(c["n"] == int(ref["n_targets"]) == 48, f"{hid}.{cname} n_targets mismatch")
            require(c["df"] == int(ref["df"]) == 47, f"{hid}.{cname} df mismatch: calc={c['df']}, ref={ref['df']}")
            check_close(c["mean_a"], ref["mean_a"], 1e-10, f"{hid}.{cname} mean_a")
            check_close(c["mean_b"], ref["mean_b"], 1e-10, f"{hid}.{cname} mean_b")
            check_close(c["saving"], ref["mean_saving_sec"], 1e-10, f"{hid}.{cname} saving")
            check_close(c["t"], ref["t_stat"], 1e-10, f"{hid}.{cname} t_stat")
            check_rel_close(c["p"], ref["p_one_sided_t"], 1e-9, 1e-30, f"{hid}.{cname} p_one_sided_t")

    ref_hc = holm_ref["components"]["H_cross"]
    require(set(hcross.keys()) == set(ref_hc.keys()), "Component key mismatch in H_cross")
    for cname, c in hcross.items():
        ref = ref_hc[cname]
        require(int(ref["n_profile_III"]) == 48 and int(ref["n_profile_II"]) == 48, f"H_cross.{cname} n mismatch")
        check_close(c["mean_a"], ref["mean_saving_profile_III"], 1e-10, f"H_cross.{cname} mean_III")
        check_close(c["mean_b"], ref["mean_saving_profile_II"], 1e-10, f"H_cross.{cname} mean_II")
        check_close(c["diff"], ref["interaction_diff_s"], 1e-10, f"H_cross.{cname} diff")
        check_close(c["t"], ref["t_stat"], 1e-10, f"H_cross.{cname} t_stat")
        check_close(c["df"], ref["df"], 1e-10, f"H_cross.{cname} df")
        check_rel_close(c["p"], ref["p_one_sided_t"], 1e-9, 1e-30, f"H_cross.{cname} p_one_sided_t")

    raw_iut = {
        "H_III_1": max(c["p"] for c in h1.values()),
        "H_III_2": max(c["p"] for c in h2.values()),
        "H_III_3": max(c["p"] for c in h3.values()),
        "H_cross": max(c["p"] for c in hcross.values()),
    }
    adj_t = holm_adjust(raw_iut)
    max_holm_err = 0.0
    for hid in ("H_III_1", "H_III_2", "H_III_3", "H_cross"):
        ref_p = holm_ref["global_holm_fwer_0.05_t"][hid]["holm_adj_p"]
        max_holm_err = max(max_holm_err, check_rel_close(adj_t[hid], ref_p, 1e-9, 1e-30, f"Holm {hid}"))

    rng = np.random.default_rng(20261201)
    raw_boot = {
        "H_III_1": max(
            bootstrap_paired_one_sided_p(0.75 * vec(mm, "Cold-Start") - vec(mm, "OptSet-Coord-EB"), rng),
            bootstrap_paired_one_sided_p(0.75 * vec(mm, "Nearest-Context") - vec(mm, "OptSet-Coord-EB"), rng),
            bootstrap_paired_one_sided_p(0.75 * vec(mm, "OptSet-LPThresh") - vec(mm, "OptSet-Coord-EB"), rng),
        ),
        "H_III_2": max(
            bootstrap_paired_one_sided_p(0.75 * vec(mm, "CS-Cold") - vec(mm, "OptSet-Coord-EB"), rng),
            bootstrap_paired_one_sided_p(0.75 * vec(mm, "CS-WarmLocPred") - vec(mm, "OptSet-Coord-EB"), rng),
            bootstrap_paired_one_sided_p(vec(mm, "CS-Cold", "t_disc_uref") - vec(mm, "OptSet-Coord-EB", "t_disc_lref"), rng),
            bootstrap_paired_one_sided_p(vec(mm, "CS-WarmLocPred", "t_disc_uref") - vec(mm, "OptSet-Coord-EB", "t_disc_lref"), rng),
        ),
        "H_III_3": max(
            bootstrap_paired_one_sided_p(0.75 * vec(mm, "Cold-Start") - vec(mm, "OptSet-Coord-Equiv"), rng),
            bootstrap_paired_one_sided_p(0.75 * vec(mm, "Nearest-Context") - vec(mm, "OptSet-Coord-Equiv"), rng),
            bootstrap_paired_one_sided_p(0.75 * vec(mm, "OptSet-LPThresh") - vec(mm, "OptSet-Coord-Equiv"), rng),
            bootstrap_paired_one_sided_p(0.75 * vec(mm, "CS-WarmLocPred") - vec(mm, "OptSet-Coord-Equiv"), rng),
        ),
        "H_cross": max(
            bootstrap_welch_one_sided_p(s_mm_cs, s_mc_cs, rng),
            bootstrap_welch_one_sided_p(s_mm_nn, s_mc_nn, rng),
        ),
    }
    adj_boot = holm_adjust(raw_boot)
    for hid in ("H_III_1", "H_III_2", "H_III_3", "H_cross"):
        ref_bp = holm_ref["global_holm_fwer_0.05_boot"][hid]["holm_adj_p"]
        check_close(adj_boot[hid], ref_bp, 1e-12, f"Bootstrap Holm {hid}")

    check_close(hcross["saving_vs_CS_Warm"]["df"], 83.7, 0.05, "Welch df CS-Warm")
    check_close(hcross["saving_vs_CS_Warm"]["ci95"][0], 11.69, 0.01, "Welch CI95 lo CS-Warm")
    check_close(hcross["saving_vs_CS_Warm"]["ci95"][1], 15.94, 0.01, "Welch CI95 hi CS-Warm")
    check_close(hcross["saving_vs_NN"]["df"], 76.6, 0.05, "Welch df NN")
    check_close(hcross["saving_vs_NN"]["ci95"][0], 12.46, 0.01, "Welch CI95 lo NN")
    check_close(hcross["saving_vs_NN"]["ci95"][1], 17.08, 0.01, "Welch CI95 hi NN")

    sec = {
        "Sec_1_MMCN_OptSetEB_vs_WitnessEB": paired_margin_test(vec(mm, "OptSet-Coord-EB"), vec(mm, "Witness-Coord-EB"), 0.0),
        "Sec_2_MMCN_OptSetEB_vs_LP1e4": paired_margin_test(vec(mm, "OptSet-Coord-EB"), vec(mm, "LP-Thresh-1e-4"), 0.0),
        "Sec_3_MCNF_CSWarm_vs_OptSetEB": paired_margin_test(vec(mc, "CS-WarmLocPred"), vec(mc, "OptSet-Coord-EB"), 0.0),
        "Sec_4_MCNF_NN_vs_OptSetEB": paired_margin_test(vec(mc, "Nearest-Context"), vec(mc, "OptSet-Coord-EB"), 0.0),
    }
    ref_sec_map = {
        "Sec_1_MMCN_OptSetEB_vs_WitnessEB": "MMCN_OptSetEB_vs_WitnessEB",
        "Sec_2_MMCN_OptSetEB_vs_LP1e4": "MMCN_OptSetEB_vs_UncalLP1e4",
        "Sec_3_MCNF_CSWarm_vs_OptSetEB": "MCNF_CSWarm_vs_OptSetEB",
        "Sec_4_MCNF_NN_vs_OptSetEB": "MCNF_NN_vs_OptSetEB",
    }
    for k, rk in ref_sec_map.items():
        r = holm_ref["secondary_mechanistic_contrasts"][rk]
        require(sec[k]["df"] == int(r["df"]) == 47, f"{k} df mismatch")
        check_close(sec[k]["mean_a"], r["mean_a"], 1e-10, f"{k} mean_a")
        check_close(sec[k]["mean_b"], r["mean_b"], 1e-10, f"{k} mean_b")
        check_close(sec[k]["saving"], r["mean_saving_sec"], 1e-10, f"{k} saving")
        check_close(sec[k]["t"], r["t_stat"], 1e-10, f"{k} t")
        check_rel_close(sec[k]["p"], r["p_one_sided_t"], 1e-9, 1e-30, f"{k} p")

    rel_red_wit = 100.0 * sec["Sec_1_MMCN_OptSetEB_vs_WitnessEB"]["saving"] / sec["Sec_1_MMCN_OptSetEB_vs_WitnessEB"]["mean_b"]
    check_close(rel_red_wit, 38.50275792, 1e-4, "Sec 1 relative reduction %")

    rows: list[dict[str, Any]] = []
    for hid, group in [("H_III_1", h1), ("H_III_2", h2), ("H_III_3", h3)]:
        for cname, c in group.items():
            rows.append({
                "hypothesis": hid,
                "contrast": cname,
                "mean_a": f"{c['mean_a']:.6f}",
                "mean_b": f"{c['mean_b']:.6f}",
                "saving_or_diff": f"{c['saving']:.6f}",
                "t_stat": f"{c['t']:.6f}",
                "df": f"{c['df']:.2f}",
                "p_one_sided": f"{c['p']:.6e}",
                "holm_adj_p_t": f"{adj_t[hid]:.6e}",
                "holm_adj_p_boot_10k": f"{adj_boot[hid]:.6f}",
            })
    for cname, c in hcross.items():
        rows.append({
            "hypothesis": "H_cross",
            "contrast": cname,
            "mean_a": f"{c['mean_a']:.6f}",
            "mean_b": f"{c['mean_b']:.6f}",
            "saving_or_diff": f"{c['diff']:.6f}",
            "t_stat": f"{c['t']:.6f}",
            "df": f"{c['df']:.2f}",
            "p_one_sided": f"{c['p']:.6e}",
            "holm_adj_p_t": f"{adj_t['H_cross']:.6e}",
            "holm_adj_p_boot_10k": f"{adj_boot['H_cross']:.6f}",
        })
    for cname, c in sec.items():
        rows.append({
            "hypothesis": "Secondary",
            "contrast": cname,
            "mean_a": f"{c['mean_a']:.6f}",
            "mean_b": f"{c['mean_b']:.6f}",
            "saving_or_diff": f"{c['saving']:.6f}",
            "t_stat": f"{c['t']:.6f}",
            "df": f"{c['df']:.2f}",
            "p_one_sided": f"{c['p']:.6e}",
            "holm_adj_p_t": "",
            "holm_adj_p_boot_10k": "",
        })
    write_csv(
        "table2_study2_holm_and_secondary.csv",
        ["hypothesis", "contrast", "mean_a", "mean_b", "saving_or_diff", "t_stat", "df", "p_one_sided", "holm_adj_p_t", "holm_adj_p_boot_10k"],
        rows,
        verify_only,
    )
    print(f"  All 13/13 primary components (incl. df=47 & Welch df) + 4 Holm + 10k bootstrap (0.0004) + 4/4 secondary checks PASSED (max Holm diff={max_holm_err:.2e})")
    return max_holm_err


def verify_table3_and_ec9_ec10(verify_only: bool) -> None:
    print("\n=== 2. Recomputing Table 3 & Tables EC.9-EC.10 (Exact 10-Arm Sets, 20/20 Archive Means, CP95% & Fixing) ===")
    mm = load_json("optionc_study2b_mmcn_confirmation_summary.json")
    mc = load_json("optionc_study2a_mcnf_confirmation_summary.json")
    pa = load_json("study2_per_archive_id_means.json")

    require(pa["n_blocks_total"] == 288, f"Expected 288 total Study 2 blocks, got {pa['n_blocks_total']}")

    expected_fix = {
        "mmcn_p1": {
            "LP-Thresh-1e-4": 73.9,
            "OptSet-LPThresh": 0.0,
            "Witness-Coord-EB": 46.8,
            "OptSet-Coord-Equiv": 73.8,
            "OptSet-Coord-EB": 68.9,
        },
        "mcnf_b": {
            "LP-Thresh-1e-4": 11.4,
            "OptSet-LPThresh": 0.0,
            "Witness-Coord-EB": 2.5,
            "OptSet-Coord-Equiv": 2.7,
            "OptSet-Coord-EB": 2.4,
        },
    }

    expected_arch_id_y = {
        "mmcn_p1": {
            "Cold-Start": (20.93, 20.99),
            "Nearest-Context": (18.43, 19.80),
            "LP-Thresh-1e-4": (8.26, 8.28),
            "OptSet-LPThresh": (20.94, 20.99),
            "CS-Cold": (21.17, 21.29),
            "CS-WarmLocPred": (19.66, 18.33),
            "Witness-Coord-EB": (11.50, 13.68),
            "OptSet-Coord-Equiv": (5.62, 8.18),
            "OptSet-Coord-EB": (5.30, 10.18),
            "OptSet-Coord-EB+B0": (10.22, 14.96),
        },
        "mcnf_b": {
            "Cold-Start": (23.32, 23.38),
            "Nearest-Context": (22.90, 23.26),
            "LP-Thresh-1e-4": (17.34, 17.40),
            "OptSet-LPThresh": (23.30, 23.39),
            "CS-Cold": (23.88, 22.84),
            "CS-WarmLocPred": (24.32, 23.51),
            "Witness-Coord-EB": (26.91, 26.51),
            "OptSet-Coord-Equiv": (26.38, 26.91),
            "OptSet-Coord-EB": (26.97, 25.98),
            "OptSet-Coord-EB+B0": (28.55, 28.89),
        },
    }

    t3_rows: list[dict[str, Any]] = []
    tot_eb_b0 = [0, 0, 0, 0]

    for fam, doc, ood_a, ood_b, ec_csv in [
        ("mmcn_p1", mm, "test_ood_corridor_surge", "test_ood_cost_shift", "table_ec9_mmcn_full.csv"),
        ("mcnf_b", mc, "test_ood_demand_shift", "test_ood_cost_shift", "table_ec10_mcnf_full.csv"),
    ]:
        fam_pa = pa["families"][fam]
        arm_order = fam_pa["arm_order"]
        expected_arms = set(expected_arch_id_y[fam].keys())
        require(
            len(arm_order) == 10 and set(arm_order) == expected_arms,
            f"{fam} arm_order must contain the exact 10 unique expected arms, got {arm_order}",
        )
        for sp in ("test_id", ood_a, ood_b):
            require(set(fam_pa["by_split"][sp]["archive_0"].keys()) == expected_arms, f"{fam} {sp} arch0 arm set mismatch")
            require(set(fam_pa["by_split"][sp]["archive_1"].keys()) == expected_arms, f"{fam} {sp} arch1 arm set mismatch")
            require(set(doc["by_split"][sp]["arms"].keys()) == expected_arms, f"{fam} {sp} summary arm set mismatch")

        ec_rows: list[dict[str, Any]] = []

        for arm in arm_order:
            split_totals: dict[str, dict[str, Any]] = {}
            for sp in ("test_id", ood_a, ood_b):
                a0 = fam_pa["by_split"][sp]["archive_0"][arm]
                a1 = fam_pa["by_split"][sp]["archive_1"][arm]
                sum_arm = doc["by_split"][sp]["arms"][arm]

                n_tot = a0["n_blocks"] + a1["n_blocks"]
                require(n_tot == sum_arm["n_blocks"], f"{fam} {sp} {arm} n_blocks mismatch")
                y_pool = 0.5 * (a0["y_primary_mean_s"] + a1["y_primary_mean_s"])
                check_close(y_pool, sum_arm["y_primary_mean_s"], 1e-9, f"{fam} {sp} {arm} y_primary")
                tdu_pool = 0.5 * (a0["t_disc_uref_mean_s"] + a1["t_disc_uref_mean_s"])
                check_close(tdu_pool, sum_arm["t_disc_uref_mean_s"], 1e-9, f"{fam} {sp} {arm} t_disc_uref")

                g_tot = a0["n_good"] + a1["n_good"]
                b_tot = a0["n_bad"] + a1["n_bad"]
                am_tot = a0["n_ambig"] + a1["n_ambig"]
                u_tot = a0["n_uncertified"] + a1["n_uncertified"]
                require(g_tot + b_tot + am_tot + u_tot == n_tot, f"{fam} {sp} {arm} partition mismatch")
                require(b_tot == sum_arm["B30"]["n_bad"], f"{fam} {sp} {arm} n_bad mismatch")
                require(am_tot == sum_arm["B30"]["n_ambig"], f"{fam} {sp} {arm} n_ambig mismatch")
                check_close(g_tot / n_tot, sum_arm["B30"]["delivered_good_rate"], 1e-12, f"{fam} {sp} {arm} good_rate")

                per_arch_ref = {int(entry["archive_id"]): entry for entry in sum_arm["per_archive_safety_B30"]}
                require(set(per_arch_ref.keys()) == {0, 1}, f"{fam} {sp} {arm} per_archive_safety_B30 archive set mismatch")
                for aid, ad in ((0, a0), (1, a1)):
                    cp_lo, cp_hi = clopper_pearson_95(ad["n_bad"], ad["n_blocks"])
                    ref_entry = per_arch_ref[aid]
                    require(ad["n_good"] == ref_entry["n_good"], f"{fam} {sp} {arm} arch{aid} n_good mismatch")
                    require(ad["n_bad"] == ref_entry["n_bad"], f"{fam} {sp} {arm} arch{aid} n_bad mismatch")
                    require(ad["n_ambig"] == ref_entry["n_ambig"], f"{fam} {sp} {arm} arch{aid} n_ambig mismatch")
                    check_close(cp_lo, ref_entry["cp95_bad"][0], 1e-12, f"{fam} {sp} {arm} arch{aid} cp95_lo")
                    check_close(cp_hi, ref_entry["cp95_bad"][1], 1e-12, f"{fam} {sp} {arm} arch{aid} cp95_hi")

                split_totals[sp] = {
                    "y_pool": y_pool,
                    "se": sum_arm["y_primary_se_target"],
                    "tdu": tdu_pool,
                    "floor": sum_arm["thm4_capped_floor_uref_s"],
                    "a0": a0,
                    "a1": a1,
                    "g": g_tot,
                    "b": b_tot,
                    "am": am_tot,
                    "u": u_tot,
                }
                if arm == "OptSet-Coord-EB+B0":
                    tot_eb_b0[0] += g_tot
                    tot_eb_b0[1] += b_tot
                    tot_eb_b0[2] += am_tot
                    tot_eb_b0[3] += u_tot

            id_a0 = split_totals["test_id"]["a0"]
            id_a1 = split_totals["test_id"]["a1"]
            exp_y0, exp_y1 = expected_arch_id_y[fam][arm]
            check_close(round(id_a0["y_primary_mean_s"], 2), exp_y0, 1e-9, f"{fam} {arm} arch0 ID Y")
            check_close(round(id_a1["y_primary_mean_s"], 2), exp_y1, 1e-9, f"{fam} {arm} arch1 ID Y")

            fix_mean = None
            if id_a0["n_fixed_binaries_mean"] is not None:
                fix_mean = 0.5 * (id_a0["n_fixed_binaries_mean"] + id_a1["n_fixed_binaries_mean"])
                check_close(round(fix_mean, 1), expected_fix[fam][arm], 1e-9, f"{fam} {arm} fix_mean")

            for sp in ("test_id", ood_a, ood_b):
                if fam == "mcnf_b" and sp == "test_id" and arm == "LP-Thresh-1e-4":
                    require(split_totals[sp]["am"] == 2, "MCNF LP-Thresh-1e-4 ID must have 2 AMBIGUOUS")
                else:
                    require(split_totals[sp]["am"] == 0, f"{fam} {sp} {arm} must have 0 AMBIGUOUS")

            cp0 = clopper_pearson_95(id_a0["n_bad"], id_a0["n_blocks"])
            cp1 = clopper_pearson_95(id_a1["n_bad"], id_a1["n_blocks"])
            t3_rows.append({
                "family": fam,
                "arm": arm,
                "id_y_s": f"{split_totals['test_id']['y_pool']:.4f}",
                "fix_arcs_mean": "" if fix_mean is None else f"{fix_mean:.3f}",
                "id_good": split_totals["test_id"]["g"],
                "id_bad": split_totals["test_id"]["b"],
                "id_ambig": split_totals["test_id"]["am"],
                "id_unc": split_totals["test_id"]["u"],
                "ood_a_good": split_totals[ood_a]["g"],
                "ood_a_bad": split_totals[ood_a]["b"],
                "ood_b_good": split_totals[ood_b]["g"],
                "ood_b_bad": split_totals[ood_b]["b"],
            })
            ec_rows.append({
                "arm": arm,
                "id_y_s": f"{split_totals['test_id']['y_pool']:.4f}",
                "id_se_s": f"{split_totals['test_id']['se']:.4f}",
                "t_disc_uref_s": f"{split_totals['test_id']['tdu']:.4f}",
                "thm4_floor_s": f"{split_totals['test_id']['floor']:.4f}",
                "arch0_id_y_s": f"{id_a0['y_primary_mean_s']:.6f}",
                "arch0_id_good": id_a0["n_good"],
                "arch0_id_bad": id_a0["n_bad"],
                "arch0_id_cp95_pct": f"[{100*cp0[0]:.2f}, {100*cp0[1]:.2f}]",
                "arch1_id_y_s": f"{id_a1['y_primary_mean_s']:.6f}",
                "arch1_id_good": id_a1["n_good"],
                "arch1_id_bad": id_a1["n_bad"],
                "arch1_id_cp95_pct": f"[{100*cp1[0]:.2f}, {100*cp1[1]:.2f}]",
                "ood_a_y_s": f"{split_totals[ood_a]['y_pool']:.4f}",
                "ood_a_good": split_totals[ood_a]["g"],
                "ood_a_bad": split_totals[ood_a]["b"],
                "ood_b_y_s": f"{split_totals[ood_b]['y_pool']:.4f}",
                "ood_b_good": split_totals[ood_b]["g"],
                "ood_b_bad": split_totals[ood_b]["b"],
            })

        require(len(ec_rows) == 10, f"Expected 10 rows in {ec_csv}")
        write_csv(ec_csv, list(ec_rows[0].keys()), ec_rows, verify_only)

    require(len(t3_rows) == 20, "Expected 20 rows in table3_study2_safety_and_fixing.csv")
    write_csv("table3_study2_safety_and_fixing.csv", list(t3_rows[0].keys()), t3_rows, verify_only)
    require(tuple(tot_eb_b0) == (191, 0, 0, 97), f"EB+B0 total mismatch: {tot_eb_b0}")
    print("  Verified exact 10-arm sets, all 288 blocks, all 20/20 archive ID means, ID (n=48) & OOD (n=12) CP95% CIs, fixing means, and EB+B0 = (191, 0, 0, 97) [PASS]")


def verify_table_ec8_six_diagnostics(verify_only: bool) -> None:
    print("\n=== 3. Verifying Table EC.8 (All Six Study 2 Offline Calibration Diagnostics) ===")
    expected = [
        ("mmcn_p1", 0, 94.3, 94.2, 5.321, 3.30, 3.30, -1.0, 43, 56, 0, 33, 0.00899, 0, 0.00000, 10),
        ("mmcn_p1", 1, 94.0, 93.9, 6.198, 5.80, 5.00, -1.0, 32, 72, 0, 30, 0.00737, 1, 0.00340, 1),
        ("mmcn_p1", 2, 94.3, 94.4, 4.417, 3.80, 4.40, -1.0, 35, 73, 0, 34, 0.00530, 0, 0.00199, 2),
        ("mcnf_b",  0, 76.6, 76.9, 2.632, 2.50, 2.90, -1.0, 25, 56, 71, 20, 0.00354, 0, 0.00517, 1),
        ("mcnf_b",  1, 80.3, 80.5, 3.092, 3.30, 2.90, -1.0, 41, 51, 64, 23, 0.00233, 0, 0.00550, 1),
        ("mcnf_b",  2, 77.5, 77.9, 3.104, 2.90, 2.50, -1.0, 22, 49, 82, 25, 0.00443, 0, 0.00593, 0),
    ]
    rows: list[dict[str, Any]] = []
    for fam, aid, eq_a, eb_a, gw, geb, geq, th, lpf, lpex, lpu, ebi, kc, n0c, kw, n0w in expected:
        d = load_json(f"stage2_diag/{fam}_archive_{aid}_diag.json")
        require(int(d["archive_id"]) == aid, f"{fam} diag archive_id mismatch")
        check_close(round(100.0 * d["equiv_oof_acc"], 1), eq_a, 1e-9, f"{fam} a{aid} eq_acc")
        check_close(round(100.0 * d["eb_oof_acc"], 1), eb_a, 1e-9, f"{fam} a{aid} eb_acc")
        check_close(round(d["gamma_witness_eb"], 3), gw, 1e-9, f"{fam} a{aid} g_wit")
        check_close(d["gamma_optset_eb"], geb, 1e-9, f"{fam} a{aid} g_eb")
        check_close(d["gamma_optset_equiv"], geq, 1e-9, f"{fam} a{aid} g_eq")
        check_close(d["theta_optset_lp"], th, 1e-9, f"{fam} a{aid} theta_lp")
        lp_p = d["optset_probe_audit"]["lp"]["probe_status_counts"]
        require((lp_p["found"], lp_p["proven_excluded"], lp_p["unresolved"]) == (lpf, lpex, lpu), f"{fam} a{aid} LP probe counts mismatch")
        require(int(d["optset_probe_audit"]["eb"]["n_probe_improved_over_witness"]) == ebi, f"{fam} a{aid} EB probe improvement mismatch")
        check_close(round(d["cs_cold_kappa"], 5), kc, 1e-9, f"{fam} a{aid} k_cold")
        require(int(d["cs_cold_n_zero"]) == n0c, f"{fam} a{aid} n0_cold mismatch")
        check_close(round(d["cs_warm_kappa"], 5), kw, 1e-9, f"{fam} a{aid} k_warm")
        require(int(d["cs_warm_n_zero"]) == n0w, f"{fam} a{aid} n0_warm mismatch")

        rows.append({
            "family": fam,
            "archive_id": aid,
            "equiv_oof_acc_pct": f"{100.0 * d['equiv_oof_acc']:.2f}",
            "eb_oof_acc_pct": f"{100.0 * d['eb_oof_acc']:.2f}",
            "gamma_witness_eb": f"{d['gamma_witness_eb']:.4f}",
            "gamma_optset_eb": f"{d['gamma_optset_eb']:.2f}",
            "gamma_optset_equiv": f"{d['gamma_optset_equiv']:.2f}",
            "theta_optset_lp": f"{d['theta_optset_lp']:.1f}",
            "lp_probes_F_Ex_Unr": f"{lpf}/{lpex}/{lpu}",
            "eb_probes_imp_of_60": f"{ebi}/60",
            "kappa_cold": f"{d['cs_cold_kappa']:.5f}",
            "n0_cold": n0c,
            "kappa_warm": f"{d['cs_warm_kappa']:.5f}",
            "n0_warm": n0w,
        })
    write_csv("table_ec8_study2_calibration_diagnostics.csv", list(rows[0].keys()), rows, verify_only)
    print("  Verified all 6/6 stage2_diag JSONs (including MMCN_P1 Archive 2 EB probes = 34/60) [PASS]")


def verify_table_ec11_unrounded_breakeven(verify_only: bool) -> None:
    print("\n=== 4. Recomputing Table EC.11 (Exact Archive Set {0, 1}, Full IEEE-754 Unrounded Costs & Savings) ===")
    be = load_json("optionc_study2_breakeven_audit.json")
    pa = load_json("study2_per_archive_id_means.json")
    ec_costs = pa["exact_cost_scalars_mmcn_p1"]

    for aid in (0, 1):
        m_id = pa["families"]["mcnf_b"]["by_split"]["test_id"][f"archive_{aid}"]
        for arm in ("OptSet-Coord-EB", "OptSet-Coord-Equiv", "Witness-Coord-EB", "CS-WarmLocPred"):
            require(m_id["Cold-Start"]["y_primary_mean_s"] - m_id[arm]["y_primary_mean_s"] < 0.0, f"MCNF a{aid} {arm} vs Cold expected negative")
            require(m_id["Nearest-Context"]["y_primary_mean_s"] - m_id[arm]["y_primary_mean_s"] < 0.0, f"MCNF a{aid} {arm} vs NN expected negative")

    archives = be["families"]["mmcn_p1"]["archives"]
    archive_ids = [int(a["archive_id"]) for a in archives]
    require(len(archive_ids) == 2 and set(archive_ids) == {0, 1}, f"Expected exact MMCN archives {{0, 1}}, got {archive_ids}")

    expected_ec11 = {
        0: {
            "OptSet-EB (50%)": (284.6, 4771.6, 18.2, 305.5, 187.5),
            "OptSet-EB (100%)": (412.0, 4899.0, 26.4, 313.6, 197.3),
            "OptSet-Equiv (50%)": (258.5, 4745.6, 16.9, 310.1, 190.2),
            "Witness-EB (50%)": (127.4, 4614.4, 13.5, 489.6, 332.7),
            "CS-WarmLocPred (50%)": (2506.6, 6993.6, 1985.2, 5538.9, None),
            "CS-WarmLocPred (100%)": (2695.9, 7183.0, 2135.1, 5688.9, None),
            "Probes_vs_Witness": 25.4,
        },
        1: {
            "OptSet-EB (50%)": (320.9, 5216.9, 29.7, 482.6, 278.6),
            "OptSet-EB (100%)": (448.2, 5344.3, 41.5, 494.4, 291.8),
            "OptSet-Equiv (50%)": (353.1, 5249.1, 27.6, 409.8, 233.4),
            "Witness-EB (50%)": (127.4, 5023.4, 17.4, 687.1, 406.2),
            "CS-WarmLocPred (50%)": (3054.3, 7950.3, 1146.5, 2984.4, 3669.5),
            "CS-WarmLocPred (100%)": (3243.7, 8139.7, 1217.6, 3055.4, 3797.8),
            "Probes_vs_Witness": 55.3,
        },
    }

    s2a = float(ec_costs["s2a_dual_loc_train_sec_avg_exact"])
    s2b = float(ec_costs["s2b_dual_lstm_fit_sec_avg_exact"])
    rows: list[dict[str, Any]] = []

    choices = []
    receipts = load_json("first_receipts.json")["blocks"]
    pooled_eb_minus_equiv = 0.
    pooled_extra_bad = 0
    for a_be in archives:
        aid = int(a_be["archive_id"])
        arch_costs = ec_costs["archives"][f"archive_{aid}"]
        diag = load_json(f"stage2_diag/mmcn_p1_archive_{aid}_diag.json")
        cal = diag["cal_service_wall_sec"]

        s1_120 = float(arch_costs["s1_120_refs_sec_exact"])
        s1_60 = float(arch_costs["s1_60_trn_refs_sec_exact"])
        s1b_warm = float(arch_costs["s1b_60_trn_warm_sec_exact"])
        free_probe_net = (s1_120-s1_60+.5*s2a)/48
        check_close(round(free_probe_net, 1), [48.0, 51.8][aid], 1e-9,
                    f"EC.11 a{aid} additional cost per target at zero probe price")

        check_close(round(s1_120, 2), a_be["s1_120_refs_sec"], 1e-9, f"a{aid} s1_120")
        check_close(round(s1_60, 2), a_be["s1_60_trn_refs_sec"], 1e-9, f"a{aid} s1_60")
        check_close(round(s1b_warm, 2), a_be["s1b_60_trn_warm_sec"], 1e-9, f"a{aid} s1b_warm")
        check_close(round(s2a, 2), a_be["s2a_dual_loc_train_sec_avg"], 1e-9, f"a{aid} s2a")
        check_close(round(s2b, 2), a_be["s2b_dual_lstm_fit_sec_avg"], 1e-9, f"a{aid} s2b")

        mm_id = pa["families"]["mmcn_p1"]["by_split"]["test_id"][f"archive_{aid}"]
        y_cold = mm_id["Cold-Start"]["y_primary_mean_s"]
        y_nn = mm_id["Nearest-Context"]["y_primary_mean_s"]
        y_wit = mm_id["Witness-Coord-EB"]["y_primary_mean_s"]

        scenarios = [
            ("OptSet-EB (50%)", "OptSet-Coord-EB", 0.5 * s2a + float(cal["optset_eb"])),
            ("OptSet-EB (100%)", "OptSet-Coord-EB", 1.0 * s2a + float(cal["optset_eb"])),
            ("OptSet-Equiv (50%)", "OptSet-Coord-Equiv", 0.5 * s2a + float(cal["optset_equiv"])),
            ("Witness-EB (50%)", "Witness-Coord-EB", 0.5 * s2a),
            ("CS-WarmLocPred (50%)", "CS-WarmLocPred", 0.5 * s2a + 0.5 * s2b + s1b_warm + float(cal["cs_warm"])),
            ("CS-WarmLocPred (100%)", "CS-WarmLocPred", 1.0 * s2a + 1.0 * s2b + s1b_warm + float(cal["cs_warm"])),
        ]
        for label, arm, c_inc in scenarios:
            c_full = c_inc + s1_120
            c_net_nn = c_full - s1_60
            sc = y_cold - mm_id[arm]["y_primary_mean_s"]
            sn = y_nn - mm_id[arm]["y_primary_mean_s"]
            n_inc = c_inc / sc
            n_full = c_full / sc
            n_net_nn = (c_net_nn / sn) if sn > 0.0 else None

            exp_cinc, exp_cfull, exp_inc, exp_full, exp_nn = expected_ec11[aid][label]
            check_close(round(c_inc, 1), exp_cinc, 1e-9, f"EC.11 a{aid} {label} c_inc")
            check_close(round(c_full, 1), exp_cfull, 1e-9, f"EC.11 a{aid} {label} c_full")
            check_close(round(n_inc, 1), exp_inc, 1e-9, f"EC.11 a{aid} {label} inc")
            check_close(round(n_full, 1), exp_full, 1e-9, f"EC.11 a{aid} {label} full")
            if exp_nn is None:
                require(n_net_nn is None, f"EC.11 a{aid} {label} net_nn expected None")
            else:
                require(n_net_nn is not None, f"EC.11 a{aid} {label} net_nn expected finite")
                check_close(round(n_net_nn, 1), exp_nn, 1e-9, f"EC.11 a{aid} {label} net_nn")

            rows.append({
                "archive_id": aid,
                "scenario": label,
                "c_inc_s": f"{c_inc:.6f}",
                "c_full_s": f"{c_full:.6f}",
                "saving_vs_cold_unrounded_s": f"{sc:.8f}",
                "saving_vs_nn_unrounded_s": f"{sn:.8f}",
                "n_be_inc_vs_cold": f"{n_inc:.1f}",
                "n_be_full_vs_cold": f"{n_full:.1f}",
                "n_be_net_vs_nn": "" if n_net_nn is None else f"{n_net_nn:.1f}",
            })

        # Cost projections conditional on one archive, with half of joint training.
        y_eb = mm_id["OptSet-Coord-EB"]["y_primary_mean_s"]
        y_eq = mm_id["OptSet-Coord-Equiv"]["y_primary_mean_s"]
        c_eq = s1_120 + .5*s2a + float(cal["optset_equiv"])
        inc = .5*s2a + float(cal["optset_eb"])
        c_eb = s1_120 + inc
        require(y_cold > y_nn > y_eb and c_eb > s1_60 > 0, "Three-policy slopes or setup")
        n_rc = s1_60/(y_cold-y_nn)
        n_er = (c_eb-s1_60)/(y_nn-y_eb)
        n_ec = c_eb/(y_cold-y_eb)
        n_sunk = inc/(y_nn-y_eb)
        n_qc = c_eq/(y_cold-y_eq)
        require(n_er < n_ec < n_rc and round(n_rc, 1) == [924.7, 2134.0][aid],
                "Retrieval must be above the fresh-build envelope")
        require((math.floor(n_ec)+1, math.floor(n_sunk)+1) == [(306, 22), (483, 34)][aid],
                "First whole horizons for fresh and prepaid references")
        require((n_ec < n_qc and y_eb < y_eq) if aid == 0 else
                (n_qc < n_ec and y_eq < y_eb and math.floor(n_qc)+1 == 410),
                "Change in the best policy after admitting Equiv")
        subset = [b["arms"] for b in receipts if b["archive"] == aid and
                  b["network"] == "mmcn_p1" and b["split"] == "test_id"]
        def audited_count(arm):
            return sum(x[2] is not None and x[2][4] != "deterministic_global"
                       for x in (b[arm] for b in subset))
        m = audited_count("OptSet-Coord-EB")
        require(len(subset) == 48 and m == 48-aid and
                audited_count("Cold-Start") == audited_count("Nearest-Context") == 0,
                "Non-global first receipts")
        rho = m/48
        v_star = (y_nn-y_eb-(c_eb-s1_60)/n_rc)/rho
        require(round(v_star, 3) == [10.461, 8.543][aid], "Continuous audit-price boundary")
        def losses(n, v, paid):
            return [y_cold, y_nn+(0 if paid else s1_60)/n,
                    y_eb+rho*v+(inc if paid else c_eb)/n]
        check_close(losses(n_rc, v_star, False)[2], y_cold, 1e-10, "Triple tie")
        for n, paid, before in ((n_ec, False, 0), (n_sunk, True, 1)):
            for j, winner in enumerate((before, 2)):
                values = losses(math.floor(n)+j, 0, paid)
                require(all(values[winner] < z for i,z in enumerate(values) if i != winner),
                        "Adjacent integer horizons")
        # Exact integer intervals of strict minimum total loss C + N*Y.
        # Distinct slopes and no ties at integer switch points in these two archives.
        labels = ("cold", "retrieval", "eb", "equiv", "witness")
        means = [y_cold, y_nn, y_eb, y_eq, y_wit]
        setup = [0., s1_60, c_eb, c_eq, s1_120+.5*s2a]
        # Reprice only BAD receipts, with no additional audit charge.
        arms = ("Cold-Start", "Nearest-Context", "OptSet-Coord-EB",
                "OptSet-Coord-Equiv", "Witness-Coord-EB")
        bad = [sum(b[arm][3] == "BAD" for b in subset) for arm in arms]
        require(bad == [0, 0, 0, 2 if aid == 0 else 0, 0], "Five-policy ID BAD counts")
        pooled_eb_minus_equiv += len(subset)*(y_eb-y_eq)
        pooled_extra_bad += bad[3]-bad[2]
        require(len(set(means)) == len(labels) and s1_120 > s1_60, "Five-policy inputs")
        detail = {}
        for count, sunk in ((0, 0.), (60, s1_60), (120, s1_120)):
            fees = [max(0., c-sunk) for c in setup]
            losses48 = [y+c/48 for y,c in zip(means, fees)]
            intervals = []
            for name, rate, fee, loss in zip(labels, means, fees, losses48):
                detail[f"loss48_{name}_sunk{count}_s"] = loss
                lower = max([0.] + [(fee-c)/(y-rate) for y,c in zip(means, fees) if y > rate])
                upper = min([math.inf] + [(c-fee)/(rate-y) for y,c in zip(means, fees) if y < rate])
                start = math.floor(lower)+1
                if start < upper:
                    intervals.append((start, upper, name))
            intervals.sort()
            require(intervals[0][0] == 1 and intervals[-1][1] == math.inf and
                    all(math.ceil(a[1]) == b[0] for a,b in zip(intervals, intervals[1:])),
                    "Nonunique integer horizon")
            path = " ".join(f"{k}={name}" for k,_,name in intervals)
            expected = {0: ("1=cold 306=eb", "1=cold 410=equiv"),
                        60: ("1=retrieval 188=eb", "1=retrieval 234=equiv"),
                        120: ("1=retrieval 19=witness 23=equiv 82=eb",
                              "1=retrieval 21=witness 42=equiv")}
            require(path == expected[count][aid], "Five-policy switches")
            detail[f"five_first_jobs_sunk{count}"] = path
            top = labels[losses48.index(min(losses48))]
            require(top == {0:"cold", 60:"retrieval", 120:"equiv"}[count], "48-job decision")
            detail[f"five_winner48_sunk{count}"] = top
            if aid == 0:
                # The common reference charge cancels for EB vs Equiv, but
                # whether it was prepaid changes the five-way decision.
                tie = 30 + 48*(losses48[2]-losses48[3])/(bad[3]-bad[2])
                require(round(tie, 3) == 35.370, "Archive 0 BAD price tie at N=48")
                at36 = [loss + (36-30)*n_bad/48 for loss, n_bad in zip(losses48, bad)]
                winner = labels.index({0:"cold", 60:"retrieval", 120:"eb"}[count])
                require(all(at36[winner] < z for i, z in enumerate(at36) if i != winner),
                        "Archive 0 five-policy decision at BAD price 36")

        # To win at any integer horizon retrieval must win at the first whole
        # N above n_rc. Each rival considered here has higher setup cost.
        rates = [rho, audited_count("OptSet-Coord-Equiv")/48, audited_count("Witness-Coord-EB")/48]
        require(all(c > s1_60 for c in setup[2:]) and min(rates) > 0, "Audit-price inputs")
        for kind, n in (("real", n_rc), ("integer", math.floor(n_rc)+1)):
            limits = [(y_nn-y-(c-s1_60)/n)/r for y,c,r in zip(means[2:], setup[2:], rates)]
            detail[f"three_audit_boundary_{kind}_s"] = limits[0]
            detail[f"five_audit_boundary_{kind}_s"] = max(limits)
            require(round(max(limits), 3) == [10.461 if kind == "real" else 10.462, 10.350][aid],
                    "Five-policy audit fee threshold")
        choices.append(dict(archive=aid, cold_s=y_cold, retrieval_s=y_nn, eb_s=y_eb,
                            setup_retrieval_s=s1_60, setup_eb_s=c_eb, eb_no_references_s=inc,
                            n_retrieval_cold=n_rc, n_eb_retrieval=n_er, n_eb_cold=n_ec,
                            n_eb_retrieval_prepaid_references=n_sunk, n_equiv_cold=n_qc,
                            eb_audits_per_job=rho, continuous_audit_price_boundary_s=v_star, **detail))

        sw = y_wit - mm_id["OptSet-Coord-EB"]["y_primary_mean_s"]
        probes_payback = float(cal["optset_eb"]) / sw
        check_close(round(probes_payback, 1), expected_ec11[aid]["Probes_vs_Witness"], 1e-9, f"EC.11 a{aid} probes_vs_wit")

    # Pooled ID blocks with equal offline charges, unlike the archive-specific fees.
    require(round(30 + pooled_eb_minus_equiv/pooled_extra_bad, 3) == 70.329,
            "Pooled equal-cost EB vs Equiv BAD price tie")
    write_csv("table_policy_horizons.csv", list(choices[0]), choices, verify_only)
    require(len(rows) == 12, "Expected 12 rows in table_ec11_study2_breakeven.csv")
    write_csv("table_ec11_study2_breakeven.csv", list(rows[0].keys()), rows, verify_only)
    print("  Verified exact archive set {0, 1} & all Table EC.11 costs/crossovers from unrounded IEEE-754 inputs (4,771.6 / 5,688.9 / 3,797.8) [PASS]")


def verify_229_receipts_ledger(verify_only: bool) -> None:
    print("\n=== 5. Cross-Checking All 229 Individual Receipts Against study2_receipt_summary.json ===")
    r229_doc = load_json("study2_receipts_229.json")
    rcpt_sum = load_json("study2_receipt_summary.json")
    mm = load_json("optionc_study2b_mmcn_confirmation_summary.json")
    mc = load_json("optionc_study2a_mcnf_confirmation_summary.json")
    holm = load_json("optionc_study2_global_holm_summary.json")

    receipts = r229_doc["receipts"]
    embedded = mm["receipts"] + mc["receipts"]
    require(int(r229_doc["n_receipts"]) == 229 and len(receipts) == 229, "Expected 229 receipts in study2_receipts_229.json")
    require(len(embedded) == 229, f"Expected 229 embedded receipts, got {len(embedded)}")
    require(receipts == embedded, "study2_receipts_229.json disagrees with embedded family receipts")

    pre_stages = {"stage1_sources", "stage1b_trn_warm", "stage2a_train_loc", "stage2b_fit_lstm", "stage2c_cal_all", "stage2d_finalize"}
    by_stage: dict[str, dict[str, float | int]] = {}
    pre_eff = post_eff = tot_eff = tot_item = 0.0
    for r in receipts:
        st = r["stage"]
        status = r["status"]
        key = f"{st}__{status}"
        eh = float(r["core_hours_eff_workers_wall"])
        ih = float(r["core_hours_item_wall_sum"])
        tot_eff += eh
        tot_item += ih
        if st in pre_stages:
            pre_eff += eh
        else:
            post_eff += eh
        entry = by_stage.setdefault(key, {"n": 0, "eff_h": 0.0, "item_h": 0.0})
        entry["n"] = int(entry["n"]) + 1
        entry["eff_h"] = float(entry["eff_h"]) + eh
        entry["item_h"] = float(entry["item_h"]) + ih

    require(int(rcpt_sum["n_receipts"]) == 229, f"Receipt summary n_receipts={rcpt_sum['n_receipts']} != 229")
    check_close(rcpt_sum["pre_gate_eff_h"], pre_eff, 1e-9, "pre_gate_eff_h")
    check_close(rcpt_sum["post_gate_eff_h"], post_eff, 1e-9, "post_gate_eff_h")
    check_close(rcpt_sum["total_eff_h"], tot_eff, 1e-9, "total_eff_h")
    check_close(rcpt_sum["total_item_h"], tot_item, 1e-9, "total_item_h")
    check_close(holm["total_paid_core_hours_combined"], tot_eff, 1e-6, "holm total_paid_core_hours_combined")
    check_close(holm["total_item_wall_core_hours_combined"], tot_item, 1e-6, "holm total_item_wall_core_hours_combined")
    require(pre_eff <= 28.10 and tot_eff <= 60.0, "Budget cap exceeded")

    require(set(rcpt_sum["by_stage"].keys()) == set(by_stage.keys()), "Stage key set mismatch in receipt summary")
    rows: list[dict[str, Any]] = []
    for k in sorted(by_stage.keys()):
        calc = by_stage[k]
        ref = rcpt_sum["by_stage"][k]
        require(int(ref["n"]) == int(calc["n"]), f"Stage {k} count mismatch")
        check_close(ref["eff_h"], calc["eff_h"], 1e-9, f"Stage {k} eff_h")
        check_close(ref["item_h"], calc["item_h"], 1e-9, f"Stage {k} item_h")
        rows.append({
            "stage_status": k,
            "n_receipts": calc["n"],
            "paid_allocated_core_hours": f"{calc['eff_h']:.8f}",
            "item_wall_core_hours": f"{calc['item_h']:.8f}",
        })
    write_csv("study2_229_receipt_ledger.csv", list(rows[0].keys()), rows, verify_only)
    print(f"  Reconciled 229/229 individual receipts == summary: pre_gate={pre_eff:.5f}h, post_gate={post_eff:.5f}h, total_paid={tot_eff:.8f}h, item_wall={tot_item:.5f}h [PASS]")


def verify_study1_copied_sealed_summaries(verify_only: bool) -> None:
    print("\n=== 6. [COPIED SEALED SUMMARY CHECK] Verifying ALL Study 1 Tables Cell-by-Cell (Table 1 & EC.3-EC.7) ===")
    s1 = load_json("phase1b_tracka_confirmation_summary.json")
    s1d = load_json("phase1b_tracka_v2_diagnostics.json")
    s1a = load_json("phase1b_tracka_v2_reporting_addendum.json")
    lp = load_json("path2a_dev_gate_summary.json")

    # --- Table 1 Panel A: all 6 confirmatory paired contrasts (incl. first-arm mean) + H1/H2/H3 Holm IUT ---
    hf = s1["primary_holm_tests"]["holm_family_results"]
    pw = s1["primary_holm_tests"]["pairwise_welch_satterthwaite"]
    t1_panel_a = [
        ("FullDom-Q120-LPComp", 6.609, 7.175, 0.566, 0.410, 1.38, 141.7, 0.0850),
        ("NearestContext-LPComp", 6.609, 5.414, -1.195, 0.439, -2.72, 142.0, 0.9963),
        ("Rstar-Cut-Only", 6.609, 5.144, -1.465, 0.319, -4.59, 141.4, 1.0000),
        ("Monolithic-Static-RstarQ", 6.609, 8.429, 1.820, 0.260, 6.99, 142.0, 0.0),
        ("EpochMatched-Static-RstarQ", 6.609, 6.701, 0.092, 0.100, 0.92, 133.2, 0.1795),
        ("CutGen-Portfolio", 6.609, 5.782, -0.827, 0.322, -2.57, 134.7, 0.9944),
    ]
    for ck, ya, yb, dlt, se, ts, nu, pv in t1_panel_a:
        r = pw[ck]
        check_close(round(r["pooled_capped_mean_dynamic"], 3), ya, 1e-9, f"T1A {ck} mean_a")
        check_close(round(r["pooled_capped_mean_comparator"], 3), yb, 1e-9, f"T1A {ck} mean_b")
        check_close(round(r["delta_hat"], 3), dlt, 1e-9, f"T1A {ck} delta")
        check_close(round(r["se_welch_satterthwaite"], 3), se, 1e-9, f"T1A {ck} se")
        check_close(round(r["T_stat"], 2), ts, 1e-9, f"T1A {ck} T")
        check_close(round(r["df_nu"], 1), nu, 1e-9, f"T1A {ck} df")
        p_calc = float(stats.t.sf(r["T_stat"], df=r["df_nu"]))
        if pv > 0.0:
            check_close(round(r["p_value_one_sided"], 4), pv, 1e-9, f"T1A {ck} p")
            check_close(p_calc, r["p_value_one_sided"], 1e-6, f"T1A {ck} p_calc")
        else:
            require(float(r["p_value_one_sided"]) < 1e-10 and p_calc < 1e-10, f"T1A {ck} p expected <1e-10")
    check_close(hf["H1"]["iut_p_value"], 0.99633201, 1e-6, "S1 H1 p_IUT")
    check_close(hf["H2"]["iut_p_value"], 0.99999517, 1e-6, "S1 H2 p_IUT")
    check_close(hf["H3"]["iut_p_value"], 0.9944, 5e-4, "S1 H3 p_IUT")
    require(not hf["H1"]["confirmed_stat_and_practical"] and not hf["H2"]["confirmed_stat_and_practical"] and not hf["H3"]["confirmed_stat_and_practical"], "S1 H1-H3 expected unconfirmed")

    # --- Table 1 Panel B: all 4 exploratory contrasts (means, delta, se, T, df, exact t.sf + stored p, % reductions) ---
    ex = s1a["R8_P1_2_direct_exploratory_paired_contrasts"]
    extra_by_pair = {
        (x["arm_a"], x["arm_b"]): x
        for x in s1d["extra_welch_satterthwaite_contrasts"]["ID_Y_stat_2pct"]
    }
    for ck, pair_key, ya, yb, dlt, se, ts, nu, rel_pct, exp_p in [
        ("ID_Y_stat_YA_vs_Cold", ("Rstar-Cut-Only", "Online-Cold"), 5.144, 12.154, 7.010, 0.461, 15.19, 141.9, 57.7, 7.525271247512815e-32),
        ("ID_Y_stat_YA_vs_Y", ("Rstar-Cut-Only", "Y-Cut-Only-Baseline"), 5.144, 11.727, 6.583, 0.431, 15.26, 138.2, 56.1, 9.823908719257476e-32),
        (None, ("NearestContext-LPComp", "Online-Cold"), 5.414, 12.154, 6.740, 0.393, 17.14, 141.6, 55.5, 1.1946457232415136e-36),
    ]:
        require(pair_key in extra_by_pair, f"Missing extra contrast {pair_key}")
        ex_row = extra_by_pair[pair_key]
        check_close(round(ex_row["pooled_mean_a"], 3), ya, 1e-9, f"T1B {pair_key} mean_a")
        check_close(round(ex_row["pooled_mean_b"], 3), yb, 1e-9, f"T1B {pair_key} mean_b")
        check_close(round(ex_row["pooled_delta_b_minus_a"], 3), dlt, 1e-9, f"T1B {pair_key} delta")
        check_close(round(ex_row["se"], 3), se, 1e-9, f"T1B {pair_key} se")
        check_close(round(ex_row["t_stat"], 2), ts, 1e-9, f"T1B {pair_key} T")
        check_close(round(ex_row["df"], 1), nu, 1e-9, f"T1B {pair_key} df")
        check_close(round(ex_row["pooled_rel_reduction_pct"], 1), rel_pct, 1e-9, f"T1B {pair_key} rel_pct")
        check_close(round(100.0 * ex_row["pooled_delta_b_minus_a"] / ex_row["pooled_mean_b"], 1), rel_pct, 1e-9, f"T1B {pair_key} rel_pct_calc")
        p_sf = float(stats.t.sf(ex_row["t_stat"], df=ex_row["df"]))
        check_rel_close(ex_row["p_one_sided_a_faster"], exp_p, 1e-6, 1e-45, f"T1B {pair_key} stored_p")
        check_rel_close(p_sf, ex_row["p_one_sided_a_faster"], 1e-3, 1e-45, f"T1B {pair_key} t_sf_vs_stored_p")
        if ck is not None:
            r = ex[ck]
            check_close(round(r["pooled_mean_arm_a"], 3), ya, 1e-9, f"T1B {ck} a")
            check_close(round(r["pooled_mean_arm_b"], 3), yb, 1e-9, f"T1B {ck} b")
            check_close(round(r["delta_hat"], 3), dlt, 1e-9, f"T1B {ck} d")
            check_close(round(r["se_welch_satterthwaite"], 3), se, 1e-9, f"T1B {ck} se")
            check_close(round(r["T_stat"], 2), ts, 1e-9, f"T1B {ck} T")
            check_close(round(r["df_nu"], 1), nu, 1e-9, f"T1B {ck} df")
            check_rel_close(float(stats.t.sf(r["T_stat"], df=r["df_nu"])), exp_p, 1e-3, 1e-45, f"T1B {ck} t_sf_p")

    ya_nn = ex["ID_Y_stat_YA_vs_NN"]
    check_close(round(ya_nn["pooled_mean_arm_a"], 3), 5.144, 1e-9, "T1B YA_vs_NN a")
    check_close(round(ya_nn["pooled_mean_arm_b"], 3), 5.414, 1e-9, "T1B YA_vs_NN b")
    check_close(round(ya_nn["delta_hat"], 3), 0.270, 1e-9, "T1B YA_vs_NN d")
    check_close(round(ya_nn["se_welch_satterthwaite"], 3), 0.350, 1e-9, "T1B YA_vs_NN se")
    check_close(round(ya_nn["T_stat"], 2), 0.77, 1e-9, "T1B YA_vs_NN T")
    check_close(round(ya_nn["df_nu"], 1), 118.7, 1e-9, "T1B YA_vs_NN df")
    check_close(round(ya_nn["p_two_sided"], 4), 0.4419, 1e-9, "T1B YA_vs_NN p2")
    diffs_dict = ya_nn["target_level_paired_diffs_144"]
    d_prim = np.asarray([v for k, v in diffs_dict.items() if k.startswith("F_primary|")], dtype=float)
    d_mix = np.asarray([v for k, v in diffs_dict.items() if k.startswith("F_mixed|")], dtype=float)
    require(d_prim.size == 72 and d_mix.size == 72, "Expected 72 Primary + 72 Mixed target paired diffs")
    delta_recomp = 0.5 * (float(np.mean(d_prim)) + float(np.mean(d_mix)))
    v_p = float(np.var(d_prim, ddof=1)) / (4.0 * 72.0)
    v_m = float(np.var(d_mix, ddof=1)) / (4.0 * 72.0)
    se_recomp = math.sqrt(v_p + v_m)
    t_recomp = delta_recomp / se_recomp
    nu_recomp = ((v_p + v_m) ** 2) / ((v_p ** 2) / 71.0 + (v_m ** 2) / 71.0)
    p2_recomp = float(2.0 * stats.t.sf(abs(t_recomp), df=nu_recomp))
    check_close(delta_recomp, ya_nn["delta_hat"], 1e-6, "S1 YA vs NN delta")
    check_close(se_recomp, ya_nn["se_welch_satterthwaite"], 1e-6, "S1 YA vs NN se")
    check_close(t_recomp, ya_nn["T_stat"], 1e-5, "S1 YA vs NN T")
    check_close(nu_recomp, ya_nn["df_nu"], 1e-4, "S1 YA vs NN df")
    check_close(p2_recomp, ya_nn["p_two_sided"], 1e-6, "S1 YA vs NN p_two_sided")

    # --- Table EC.3: all 10 arms x Primary & Mixed (incl. N_BE_full vs Cold) ---
    ec3_expected = [
        ("Online-Cold", 14.55, 100.0, 100.0, 14.54, 14.62, None, 9.76, 100.0, 100.0, 8.46, 9.42, None),
        ("Y-Cut-Only-Baseline", 13.79, 100.0, 19.8, 13.46, 13.48, 3758, 9.66, 100.0, 22.2, 8.03, 8.26, 31622),
        ("Rstar-Cut-Only", 6.34, 100.0, 0.0, 2.65, 2.40, 346, 3.95, 100.0, 0.0, 1.92, 1.91, 548),
        ("FullDom-Q60-LPComp", 7.78, 99.7, 99.7, 2.21, 3.39, "Not dom.", 6.25, 99.7, 99.7, 1.34, 2.37, "Not dom."),
        ("FullDom-Q120-LPComp", 8.40, 99.3, 99.3, 2.54, 3.92, "Not dom.", 5.95, 99.3, 99.3, 1.37, 1.95, "Not dom."),
        ("NearestContext-LPComp", 6.05, 100.0, 100.0, 0.76, 1.30, 334, 4.78, 100.0, 100.0, 0.67, 0.77, 639),
        ("Monolithic-Static-RstarQ", 9.84, 91.3, 5.6, 1.30, 1.65, "Not dom.", 7.02, 99.0, 27.8, 0.94, 1.25, "Not dom."),
        ("EpochMatched-Static-RstarQ", 7.25, 91.0, 5.2, 1.20, 1.51, "Not dom.", 6.16, 94.8, 27.4, 0.92, 1.13, "Not dom."),
        ("Dynamic-RstarQ", 7.15, 91.3, 8.3, 1.17, 1.53, "Not dom.", 6.07, 95.5, 30.2, 0.84, 1.12, "Not dom."),
        ("CutGen-Portfolio", 7.23, 94.4, 87.2, 2.36, 2.47, "Not dom.", 4.33, 98.3, 89.6, 1.87, 1.88, "Not dom."),
    ]
    pcd = s1d["per_cell_arm_diagnostics"]
    nbe_p = s1d["service_separated_N_BE_id_only"]["F_primary"]["arms"]
    nbe_m = s1d["service_separated_N_BE_id_only"]["F_mixed"]["arms"]
    for ak, py, ps, pg, ptk, potk, pnbe, my, ms, mg, mtk, motk, mnbe in ec3_expected:
        pid, pood = pcd["F_primary__ID"][ak], pcd["F_primary__Spatial_OOD"][ak]
        mid, mood = pcd["F_mixed__ID"][ak], pcd["F_mixed__Spatial_OOD"][ak]
        check_close(round(pid["Y_stat_mean"], 2), py, 1e-9, f"EC.3 prim {ak} Y")
        check_close(round(100.0 * pid["deliv_stat_rate"], 1), ps, 1e-9, f"EC.3 prim {ak} stat%")
        check_close(round(100.0 * pid["deliv_g_rate"], 1), pg, 1e-9, f"EC.3 prim {ak} glob%")
        check_close(round(pid["T_K_capped_mean"], 2), ptk, 1e-9, f"EC.3 prim {ak} idTK")
        check_close(round(pood["T_K_capped_mean"], 2), potk, 1e-9, f"EC.3 prim {ak} oodTK")
        check_close(round(mid["Y_stat_mean"], 2), my, 1e-9, f"EC.3 mix {ak} Y")
        check_close(round(100.0 * mid["deliv_stat_rate"], 1), ms, 1e-9, f"EC.3 mix {ak} stat%")
        check_close(round(100.0 * mid["deliv_g_rate"], 1), mg, 1e-9, f"EC.3 mix {ak} glob%")
        check_close(round(mid["T_K_capped_mean"], 2), mtk, 1e-9, f"EC.3 mix {ak} idTK")
        check_close(round(mood["T_K_capped_mean"], 2), motk, 1e-9, f"EC.3 mix {ak} oodTK")
        if pnbe is not None:
            require(nbe_p[ak]["N_BE_stat_quality_vs_cold"] == pnbe, f"EC.3 prim {ak} N_BE mismatch")
            require(nbe_m[ak]["N_BE_stat_quality_vs_cold"] == mnbe, f"EC.3 mix {ak} N_BE mismatch")

    # --- Table EC.4: ALL 8 outer archives across ALL 8 numeric columns ---
    ec4_expected = [
        ("F_primary_arch_0", 0.9503, 1.3447, 1.3832, 0.9241, 1.1707, 1.4873, 1.5742, 45.0),
        ("F_primary_arch_1", 0.9359, 1.4216, 1.7273, 0.9460, 1.4368, 1.3873, 2.0426, 24.4),
        ("F_primary_arch_2", 0.9343, 1.2386, 1.3882, 0.9410, 1.3619, 1.4647, 1.6868, 11.9),
        ("F_primary_arch_3", 0.9337, 1.1471, 1.2523, 0.9436, 1.2756, 1.5560, 1.4633, 24.8),
        ("F_mixed_arch_0", 0.9353, 1.2613, 1.4160, 0.9135, 1.1811, 1.5295, 1.4898, 12.5),
        ("F_mixed_arch_1", 0.9206, 1.3983, 1.4938, 0.9280, 1.1568, 1.3781, 1.6176, 24.4),
        ("F_mixed_arch_2", 0.9434, 1.2682, 1.5996, 0.9244, 1.3410, 1.5850, 1.7007, 12.1),
        ("F_mixed_arch_3", 0.9177, 1.1691, 1.2443, 0.9031, 1.4121, 1.5060, 1.6509, 24.1),
    ]
    archs = s1a["R8_P1_4_eight_archive_calibration_and_isolation"]["archives"]
    require(set(archs.keys()) == {x[0] for x in ec4_expected}, "EC.4 archive key set mismatch")
    for aid, qy, qya, qpac, si, sp, st, qp, cal in ec4_expected:
        a = archs[aid]
        check_close(round(a["q_hat_Y"], 4), qy, 1e-9, f"EC.4 {aid} q_hat_Y")
        check_close(round(a["q_hat_YA"], 4), qya, 1e-9, f"EC.4 {aid} q_hat_YA")
        check_close(round(a["q_hat_YA_pac"], 4), qpac, 1e-9, f"EC.4 {aid} q_hat_YA_pac")
        check_close(round(a["scales"]["s_ind"], 4), si, 1e-9, f"EC.4 {aid} s_ind")
        check_close(round(a["scales"]["s_pair"], 4), sp, 1e-9, f"EC.4 {aid} s_pair")
        check_close(round(a["scales"]["s_total"], 4), st, 1e-9, f"EC.4 {aid} s_total")
        q_pair = float(a["q_hat_YA"]) * float(a["scales"]["s_pair"])
        require(q_pair > 1.0, f"EC.4 {aid} q_pair expected > 1")
        check_close(round(q_pair, 4), qp, 1e-9, f"EC.4 {aid} q_pair")
        check_close(round(a["stage2_total_wall_sec"], 1), cal, 1e-9, f"EC.4 {aid} cal_sec")

    # --- Table EC.5: ALL 8 cell x arm rows (BOTH Agg-Loc YA AND Nearest-Context) ---
    ec5_expected = [
        ("F_primary__ID", "Rstar-Cut-Only", 288, 288, 0.031, 0.196, 0.575),
        ("F_primary__ID", "NearestContext-LPComp", 287, 288, 0.038, 0.214, 1.231),
        ("F_primary__Spatial_OOD", "Rstar-Cut-Only", 288, 288, 0.041, 0.277, 0.896),
        ("F_primary__Spatial_OOD", "NearestContext-LPComp", 284, 288, 0.069, 0.358, 1.603),
        ("F_mixed__ID", "Rstar-Cut-Only", 288, 288, 0.028, 0.124, 0.367),
        ("F_mixed__ID", "NearestContext-LPComp", 288, 288, 0.037, 0.124, 0.972),
        ("F_mixed__Spatial_OOD", "Rstar-Cut-Only", 288, 288, 0.026, 0.149, 0.307),
        ("F_mixed__Spatial_OOD", "NearestContext-LPComp", 288, 288, 0.028, 0.111, 0.415),
    ]
    gaps_blk = s1a["R8_P1_3_exact_gap_counts_and_maxima"]
    for cell, ak, c1, c2, mg, p95, mxg in ec5_expected:
        require(cell in gaps_blk and ak in gaps_blk[cell], f"EC.5 missing record {cell}/{ak}")
        r = gaps_blk[cell][ak]
        require(int(r["total_denom"]) == 288, f"EC.5 {cell}/{ak} denom != 288")
        require(int(r["count_gap_le_0p01"]) == c1, f"EC.5 {cell}/{ak} <=1% count mismatch")
        require(int(r["count_gap_le_0p02"]) == c2, f"EC.5 {cell}/{ak} <=2% count mismatch")
        check_close(round(100.0 * r["mean_gap"], 3), mg, 1e-9, f"EC.5 {cell}/{ak} mean_gap%")
        check_close(round(100.0 * r["p95_gap"], 3), p95, 1e-9, f"EC.5 {cell}/{ak} p95_gap%")
        check_close(round(100.0 * r["max_gap"], 3), mxg, 1e-9, f"EC.5 {cell}/{ak} max_gap%")

    # --- Table EC.6: ALL 8 Primary & Mixed rows incl. Cert Ep. 0 (<4s) ---
    ec6_expected = [
        ("F_primary__ID", "Rstar-Cut-Only", 0, 29.43, 0.0, None, None, 0.0),
        ("F_primary__ID", "Monolithic-Static-RstarQ", 25, 4.91, 0.0, None, None, 0.0),
        ("F_primary__ID", "EpochMatched-Static-RstarQ", 26, 0.09, 3.0, (3.08, 6.02, 7.99), 62.8, 0.0),
        ("F_primary__ID", "Dynamic-RstarQ", 25, 0.14, 3.0, (3.09, 6.00, 8.01), 64.2, 3.1),
        ("F_mixed__ID", "Rstar-Cut-Only", 0, 44.85, 0.0, None, None, 0.0),
        ("F_mixed__ID", "Monolithic-Static-RstarQ", 3, 11.28, 0.0, None, None, 0.0),
        ("F_mixed__ID", "EpochMatched-Static-RstarQ", 15, 0.95, 3.0, (3.30, 6.37, 8.53), 67.7, 0.0),
        ("F_mixed__ID", "Dynamic-RstarQ", 13, 0.86, 3.0, (3.30, 6.38, 8.51), 68.1, 4.9),
    ]
    ep_blk = s1a["zero_recompute_epoch_milp_audit_breakdown"]
    for cell, ak, undel, nodes, rest, ep_w, cert_ep0, mon_exp in ec6_expected:
        ep = ep_blk[cell][ak]
        dg = pcd[cell][ak]
        require(int(ep["n_undelivered_stat"]) == undel, f"EC.6 {cell} {ak} undel")
        check_close(round(dg["milp_nodes_mean"], 2), nodes, 1e-9, f"EC.6 {cell} {ak} nodes")
        check_close(round(ep["mean_milp_restarts_per_run"], 1), rest, 1e-9, f"EC.6 {cell} {ak} restarts")
        check_close(round(100.0 * dg["monotone_exp_rate"], 1), mon_exp, 1e-9, f"EC.6 {cell} {ak} mon_exp")
        if ep_w is not None:
            check_close(round(ep["mean_ep0_milp_wall"], 2), ep_w[0], 1e-9, f"EC.6 {cell} {ak} ep0")
            check_close(round(ep["mean_ep1_milp_wall"], 2), ep_w[1], 1e-9, f"EC.6 {cell} {ak} ep1")
            check_close(round(ep["mean_ep2_milp_wall"], 2), ep_w[2], 1e-9, f"EC.6 {cell} {ak} ep2")
            check_close(round(100.0 * dg["stat_before_upd_rate"], 1), cert_ep0, 1e-9, f"EC.6 {cell} {ak} cert_ep0%")

    # --- Table EC.7: ALL 4 native CFLP grids G1-G4 across ALL displayed columns ---
    ec7_expected = [
        ("G1_scale36_prim_xi0p01", (36, 72, 32), (1.35, 2.5), 0.21, 0.36, 0.17, 0.34, 70, 20.50, 22.18, "12/12", "7/12", "12/12", "12/12", 503),
        ("G2_scale36_sub_g2p2_lF2p5", (36, 72, 32), (2.20, 2.5), 0.81, 1.30, 0.75, 1.18, 156, 16.55, 16.55, "12/12", "12/12", "11/12", "12/12", 999),
        ("G3_scale24_sub_g2p2_lF5p0", (24, 48, 32), (2.20, 5.0), 0.96, 1.23, 0.92, 1.20, 95, 4.96, 4.96, "12/12", "12/12", "12/12", "12/12", 2942),
        ("G4_scale36_sub_g2p2_lF5p0", (36, 72, 32), (2.20, 5.0), 0.60, 0.87, 0.54, 0.81, 123, 15.57, 15.57, "11/12", "12/12", "12/12", "12/12", 1131),
    ]
    require(int(lp["n_loaded_items"]) == 48 and len(lp["grid_summaries"]) == 4, "EC.7 expected 48 items across 4 grids")
    grids_by_id = {g["grid_id"]: g for g in lp["grid_summaries"]}
    require(set(grids_by_id.keys()) == {x[0] for x in ec7_expected}, "EC.7 grid_id set mismatch")
    items_by_grid: dict[str, list[dict[str, Any]]] = {}
    for it in lp["per_item_compact"]:
        items_by_grid.setdefault(it["grid_id"], []).append(it)
    for gid, dims, glf, lpm, lpx, rtm, rtx, one_p, tk, tg, gc, gw, w60, w180, nds in ec7_expected:
        g = grids_by_id[gid]
        pr = g["params"]
        ts = g["timing_and_structure"]
        require((pr["n_fac"], pr["n_cust"], pr["n_scen"]) == dims, f"EC.7 {gid} dims")
        check_close(pr["gamma"], glf[0], 1e-9, f"EC.7 {gid} gamma")
        check_close(pr["lambda_F"], glf[1], 1e-9, f"EC.7 {gid} lambda_F")
        check_close(round(100.0 * ts["pure_lp_gap_to_Uref"]["mean"], 2), lpm, 1e-9, f"EC.7 {gid} pure_lp mean")
        check_close(round(100.0 * ts["pure_lp_gap_to_Uref"]["max"], 2), lpx, 1e-9, f"EC.7 {gid} pure_lp max")
        check_close(round(100.0 * ts["root_bound_gap_to_Uref"]["mean"], 2), rtm, 1e-9, f"EC.7 {gid} root mean")
        check_close(round(100.0 * ts["root_bound_gap_to_Uref"]["max"], 2), rtx, 1e-9, f"EC.7 {gid} root max")
        g_items = items_by_grid[gid]
        require(len(g_items) == 12, f"EC.7 {gid} item count != 12")
        sum_1open = sum(int(it["cold_ref_180s"]["pairs_open_0_1_2"][1]) for it in g_items)
        require(sum_1open == one_p, f"EC.7 {gid} 1-open pair sum mismatch: got {sum_1open}, expected {one_p}")
        check_close(round(ts["T_K_2pct_cold"]["mean"], 2), tk, 1e-9, f"EC.7 {gid} cold T_K")
        check_close(round(ts["T_global_2pct_cold"]["mean"], 2), tg, 1e-9, f"EC.7 {gid} cold T_glob")
        require(g["global_2pct_proved_30s_cold"] == gc and g["global_2pct_proved_30s_warm"] == gw, f"EC.7 {gid} glob 30s")
        require(g["offline_witness_1pct_by_60s"] == w60 and g["offline_witness_1pct_by_180s"] == w180, f"EC.7 {gid} wit 60/180")
        require(round(ts["mip_nodes_180s"]["mean"]) == nds, f"EC.7 {gid} mean nodes")
    max_lp = max(g["timing_and_structure"]["pure_lp_gap_to_Uref"]["max"] * 100.0 for g in lp["grid_summaries"])

    rows = [
        {"tier": "CopiedSealed_Holm", "contrast": "H1_Dynamic_vs_Q120_and_NN", "delta_s": "", "p_value": f"{hf['H1']['iut_p_value']:.6f}", "status": "Not_confirmed"},
        {"tier": "CopiedSealed_Holm", "contrast": "H2_Dynamic_vs_AggLoc_YA", "delta_s": "", "p_value": f"{hf['H2']['iut_p_value']:.6f}", "status": "Not_confirmed"},
        {"tier": "CopiedSealed_Holm", "contrast": "H3_Dynamic_vs_Static_and_Portfolio", "delta_s": "", "p_value": f"{hf['H3']['iut_p_value']:.6f}", "status": "Not_confirmed"},
        {"tier": "Recomputed_144_Diffs", "contrast": "AggLoc_YA_vs_NearestContext", "delta_s": f"{delta_recomp:+.6f}", "p_value": f"{p2_recomp:.6f}", "status": "No_detected_diff"},
        {"tier": "CopiedSealed_Diag", "contrast": "48_Inst_Max_Pure_LP_Gap_Pct", "delta_s": f"{max_lp:.4f}", "p_value": "", "status": "Tight_LP_le_1.30pct"},
    ]
    write_csv("table1_study1_copied_sealed_summary.csv", list(rows[0].keys()), rows, verify_only)
    print(f"  [COPIED SEALED SUMMARY CHECK] ALL Study 1 tables verified cell-by-cell: Table 1 (10 rows + 144-target p={p2_recomp:.4f}), EC.3 (10 arms + N_BE), EC.4 (8 archives), EC.5 (8 rows), EC.6 (8 rows + Ep.0%), EC.7 (4 grids, max LP={max_lp:.2f}%) [PASS]")


def regenerate_figures(verify_only: bool, pilots: dict) -> list[Path]:
    if verify_only:
        print("\n=== 7. Skipping Figure Generation & Matplotlib Import (--verify-only mode) ===")
        return []
    print("\n=== 7. Regenerating Figures 1-4 from package data ===")
    import generate_figures  # Lazy import so --verify-only requires zero Matplotlib cache/writes

    files = generate_figures.main(data_dir=DATA, out_dir=OUT_FIGURES)
    from generate_paired_figure import draw
    files.extend(draw(DATA, OUT_FIGURES, pilots))
    require(len(files) == 8, f"Expected 8 figure files (4 PDF + 4 PNG), got {len(files)}")
    for f in files:
        require(f.is_file() and f.stat().st_size > 10_000, f"Missing or empty figure {f}")
    print(f"  Generated all 8 figure files in {OUT_FIGURES.relative_to(PKG_DIR)}/ (Fig. 1a: illustrative schematic; Figs. 2-4: data-driven) [PASS]")
    return files


def pilot_rank_certificate(packet: dict, method: str, whole_records=None) -> dict:
    """Bound the inner-set rank using only numerically ordered evidence.

    Skipping a suspect bound here does not simulate a different query order.
    Actual feasibility and dual validity are assumptions, not verified by the packet.
    """
    from verify_prospective import GRID
    refs = packet["ref"]
    upper = [row["idx_wit"] for row in refs]
    lower = [0]*len(upper)
    if method == "partial":
        probes = packet["partial"][0]["trace"]
    else:
        records = range(len(refs)) if method == "full" else whole_records
        probes = [p for i in records for p in packet["paired"][i]["full"]["probes"]]
    dropped, found, excluded = 0, 0, 0
    for probe in probes:
        i, j = probe["i"], probe["grid_idx"]
        limit = 1.01*refs[i]["l_ref"]
        lo, hi = probe["l_best"], probe["u_best"]
        status = probe["probe_status"]
        require(not probe["overdue"] and status in ("proven_excluded", "found"),
                "Unexpected unresolved pilot probe")
        require(all(v is not None and math.isfinite(v) for v in (lo, hi)), "Missing probe bound")
        if lo > hi:
            require(status == "proven_excluded" and lo-hi == math.ulp(hi) and hi > limit,
                    "Unexpected bound inversion")
            dropped += 1
        elif status == "found":
            require(0 < hi <= limit, "Candidate above cost cutoff")
            upper[i] = min(upper[i], j)
            found += 1
        else:
            require(lo > limit, "Insufficient exclusion bound")
            lower[i] = max(lower[i], j+1)
            excluded += 1
    require(all(l <= u for l, u in zip(lower, upper)), "Inconsistent pilot endpoints")
    k = packet["cutoff"]["k"]
    q = sorted(upper)[k-1]
    require(sorted(lower)[k-1] == q and GRID[q] == 3.3, "Inner-set rank not pinned")
    n_below = sum(u <= q for u in upper)
    n_above = sum(l >= q for l in lower)
    if method == "whole":
        require(dropped == 0 and found+excluded == 26 and (n_below, n_above) == (60, 3),
                "Unexpected whole-record evidence")
    else:
        expected = {"full": (1, 53, 102, 60, 4), "partial": (0, 7, 14, 58, 3)}
        require((dropped, found, excluded, n_below, n_above) == expected[method],
                "Unexpected rank certificate counts")
    # Withhold all evidence for a record, keeping n and k fixed.
    # For an interior cutoff each affected endpoint may lose one supporting vote.
    require(0 < q < len(GRID)-1, "Expected an interior rank")
    removable = min(n_below-k, n_above-(len(refs)-k+1))
    require(removable == int(method == "full"), "Record sensitivity")
    keep_rank = []
    for i in range(len(refs)):
        lo, hi = lower.copy(), upper.copy()
        lo[i], hi[i] = 0, len(GRID)-1
        if sorted(lo)[k-1] == sorted(hi)[k-1] == q:
            keep_rank.append(i)
    require(len(keep_rank) == {"full": 60, "whole": 57, "partial": 0}[method],
            "Single-record evidence sensitivity")
    return dict(rank=k, index=q, gamma=GRID[q], ignored_inversions=dropped,
                single_record_losses_tolerated=len(keep_rank),
                arbitrary_records_withheld=removable,
                included_witnesses=found, included_exclusions=excluded,
                upper_at_most=n_below, lower_at_least=n_above)


def pilot_prices(pilot: dict) -> dict:
    """Descriptive repricing of one calibration and the same 48 target blocks."""
    arms, cal = pilot["arms"], pilot["calibration"]
    n = 48
    shared = cal["shared_s"]
    require(round(shared/n, 3) == 52.069 and shared/n > 30, "Common charge vs score ceiling")
    require(pilot["full_vs_partial"]["common_masks"] == pilot["full_vs_partial"]["same_grade"] == n,
            "Different bisection masks or grades")
    shift = cal["posthoc"]["transitions"][0]
    require(shift["absolute_tolerance"] == 2.9103830456733704e-11 and shift["gamma"] == 3.3,
            "First cost sensitivity transition")

    # Reject every restricted first receipt, with no restart and no audit surcharge.
    global_only = {"grid_proxy": 30+shared/n}
    floors = {}
    for key, loss, count, first in (("direct", 107.079, 44, 165), ("full", 86.559, 41, 114),
                                    ("partial", 82.633, 41, 106)):
        row = arms[key]
        require(row["issued"] == {"restricted_conformal": n} and
                (row["retained"], row["checked"]) == (count, n), "Pilot scope or vector count")
        cost = shared+row["policy_s"]
        global_only[key] = 30+cost/n
        # Necessary horizon for strict benefit over the most expensive zero-setup score.
        floors[key] = math.floor(cost/(30-row["score_s"]))+1
        require(round(global_only[key], 3) == loss and floors[key] == first, "Pilot price limits")
    require(round(global_only["grid_proxy"], 3) == 82.069 and
            global_only["grid_proxy"] < global_only["partial"], "Global-only proxy reversal")

    full, partial = arms["full"]["policy_s"], arms["partial"]["policy_s"]
    replay = pilot["posthoc_whole_records"]["full"]
    gap = replay["cost_s"]-partial
    share = (full-replay["cost_s"])/(full-partial)
    require(round(100*share, 2) == 96.88 and round(gap/n, 3) == .123, "Savings decomposition")
    # Both contrasts use the same target order and the same fixed acquisition charges.
    d = pilot["direct_minus"]
    dp, df = (np.asarray(d[key]["score"]["paired_s"]) for key in ("partial", "full"))
    require(dp.shape == df.shape == (n,), "Target pairs")
    intervals = {}
    for label, diffs, other, expected in (
        ("whole_bisection", dp-df+gap/n, replay["loss_s"], (.070, -.166, .307)),
        ("grid_proxy", dp-partial/n, pilot["posthoc_witness_proxy"]["loss_s"], (.895, -.185, 1.974)),
    ):
        avg = float(np.mean(diffs))
        check_close(avg, other-arms["partial"]["loss_s"], 1e-10, "Paired saving")
        radius = float(stats.t.ppf(.975, n-1)*stats.sem(diffs))
        limits = [avg-radius, avg+radius]
        require(tuple(round(x, 3) for x in [avg, *limits]) == expected, "Nominal target interval")
        intervals[label] = dict(saving_s=avg, nominal_target_95_s=limits)
    return dict(common_per_job_s=shared/n, global_first_loss_s=global_only,
                first_possible_against_30=floors, whole_stopping_share=share,
                shared_service_saving_s=gap/n, partial_vs=intervals)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail-closed double-anonymous replication verifier.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Run all fail-closed assertions in memory without importing Matplotlib or writing output_tables/ or output_figures/.",
    )
    args = parser.parse_args()

    check_required_files_and_manifest()
    max_holm_err = verify_table2_study2_holm_and_bootstrap(args.verify_only)
    verify_table3_and_ec9_ec10(args.verify_only)
    verify_table_ec8_six_diagnostics(args.verify_only)
    verify_table_ec11_unrounded_breakeven(args.verify_only)
    verify_229_receipts_ledger(args.verify_only)
    verify_study1_copied_sealed_summaries(args.verify_only)
    from verify_calibration import verify as audit_calibration
    from verify_first_receipts import verify as audit_receipts
    from verify_probe_timing import verify as audit_timing
    from verify_rank_ratio import verify as audit_ratio
    from verify_diagnostics import verify as audit_pilots
    from verify_discovery import verify as audit_discovery
    from verify_shift import verify as audit_shift
    from verify_fixed_replies import verify as audit_fixed
    from verify_prospective import verify_file as audit_prospective
    prospective = audit_prospective()
    # A post hoc price comparison reuses the measured trace at the same cutoff.
    # There is no separately timed fourth policy.
    roles, pilot = prospective["arms"], prospective["calibration"]
    require(pilot["initial_idx"] == roles["direct"]["idx"] == 11, "Common initial mask policy")
    proxy_loss = roles["direct"]["score_s"] + pilot["shared_s"]/48
    compare = dict(loss_s=proxy_loss)
    for k, switch in (("full", 143), ("partial", 19)):
        saving = roles["direct"]["score_s"] - roles[k]["score_s"]
        extra_bad = roles[k]["quality"]["BAD"] - roles["direct"]["quality"]["BAD"]
        require(saving > 0 and extra_bad == 1 and
                math.floor(roles[k]["policy_s"]/saving)+1 == switch, "Witness comparison")
        delta = proxy_loss - roles[k]["loss_s"]
        compare[k] = dict(saving_s=delta, first_horizon=switch,
                          tie_bad_price_s=30+48*delta/extra_bad)
    check_close(round(compare["partial"]["tie_bad_price_s"], 2), 72.94, 1e-8,
                "Extra incorrect claim at fixed common cutoff")
    prospective["posthoc_witness_proxy"] = compare
    from verify_calibration import resolve_rank
    archive = load_json("prospective.json")
    initial = [row["idx_wit"] for row in archive["ref"]]
    replay = {}
    for method, count in (("direct", 3), ("full", 7)):
        items = [b[method] for b in archive["paired"]]
        q, read = resolve_rank(initial, 58, lambda i: items[i]["idx"])
        require(q == roles[method]["idx"] and len(read) == count, "Recovered cutoff")
        cost = math.fsum(items[i]["wall_sec"] for i in read)
        calls = sum(len(items[i]["probes"]) for i in read) if method == "full" else len(read)
        loss = roles[method]["score_s"]+(pilot["shared_s"]+cost)/48
        replay[method] = dict(records=read, calls=calls, cost_s=cost, loss_s=loss,
                              minus_partial_s=loss-roles["partial"]["loss_s"])
    require(replay["full"]["calls"] == 26 and
            round(replay["full"]["minus_partial_s"], 3) == .070, "Whole-value sensitivity")
    # Relax only the comparison of the already recorded cost excesses.
    # The cutoff changes, so the original service scores cannot be reused.
    eps = pilot["posthoc"]["transitions"][0]["absolute_tolerance"]

    def hypothetical_direct(i):
        arm = archive["paired"][i]["direct"]
        s = arm["solve"]
        raw = s["raw"]
        if (s["status"] == "invalid_witness" and s["anomalies"] == ["cost_cutoff"]
                and raw["cost"]-raw["cutoff"] <= eps):
            return min(arm["idx"], raw["idx"])
        return arm["idx"]

    q, read = resolve_rank(initial, 58, hypothetical_direct)
    require(q == 9 and len(read) == 7, "First direct tolerance transition with stopping")
    replay["direct"]["cost_sensitivity"] = dict(absolute_tolerance=eps, idx=q, records=read)
    prospective["posthoc_whole_records"] = replay
    prospective["posthoc_prices"] = pilot_prices(prospective)
    prospective["inner_set_certificate"] = {
        k: pilot_rank_certificate(archive, k, replay["full"]["records"])
        for k in ("full", "whole", "partial")
    }
    unverified = [r for r in archive["target"] if not r["verified_1pct"]]
    require(len(unverified) == 1 and all(a["witness_retained"] and
            a["primary_quality_label"] == "AMBIGUOUS" for a in unverified[0]["arms"].values()),
            "Unverified target reference and masks")
    prospective["target_vectors_verified_1pct"] = len(archive["target"])-len(unverified)

    print("  Prospective acquisition and service, 60 calibration and 48 new targets:", compare)

    discovery, shift = audit_discovery(), audit_shift()
    print("  Study 2 discovery times and Study 1 shift:", discovery["n_times"], shift["status"])
    folds = audit_calibration()
    receipts = audit_receipts()
    timing, ratio, pilots = audit_timing(), audit_ratio(), audit_pilots()
    fixed = audit_fixed()
    print("  Rank certificates after single losses:", fixed["pilot_single_losses"])
    print("  EC.12-15 and transfer, rankings:", timing["unchanged_ranks"], ratio["cases"])
    print("  Follow-up paid hours:", pilots["compute"]["extra_h"])
    print("  EB grid and rank sensitivity, records used:", [r["records_used"] for r in folds.values()])
    print("  Study 2 first receipts:", receipts["quality"], receipts["cs_stops"])
    if not args.verify_only:
        (OUT_TABLES / "posthoc_checks.json").write_text(
            json.dumps({"discovery": discovery, "shift": shift, "calibration": folds, "first_receipts": receipts,
                        "probe_timing": timing, "query_ratio": ratio, "diagnostics": pilots, "prospective": prospective,
                        "fixed_replies": fixed}, indent=2, allow_nan=False) + "\n")
    from verify_blocks import verify_file as verify_new_blocks
    blocks = verify_new_blocks(include_diagnostics=True)
    pilot_refs = archive["ref"]
    shared = sum(r["shared_sec"] for r in pilot_refs)/60
    wall = sum(r["ref_wall_sec"] for r in pilot_refs)/60
    require(len(pilot_refs) == 60 and all(r["verified_1pct"] for r in pilot_refs)
            and round(wall, 3) == 41.648 and round(shared, 3) == 41.655, "Pilot time basis")
    print("  Pilot seconds per reference and mean shared charge per record:", wall, shared)
    block_rows = []
    for block in blocks["blocks"]:
        for key, arm in block["arms"].items():
            dif = block["contrasts"].get(key, {})
            row = dict(block=block["block"], policy=key, shared_per_target_s=block["shared_per_target_s"],
                       idx=arm["idx"], calls=arm["calls"], acquisition_per_target_s=arm["acq_s"]/48,
                       service_s=arm["service_s"], loss_s=arm["loss_s"], masks=arm["masks"],
                       retained=arm["retained"], checked=arm["checked"],
                       good=arm["quality"].get("GOOD", 0), bad=arm["quality"].get("BAD", 0),
                       ambiguous=arm["quality"].get("AMBIGUOUS", 0),
                       uncertified=arm["quality"].get("UNCERTIFIED", 0),
                       acquisition_minus_partial_s=dif.get("acquisition_s"),
                       service_minus_partial_s=dif.get("service_s"),
                       total_minus_partial_s=dif.get("saving_s"),
                       common_masks_with_partial=dif.get("common_masks"))
            block_rows.append(row)
    write_csv("table_eight_blocks.csv", list(block_rows[0]), block_rows, args.verify_only)
    if not args.verify_only:
        (OUT_TABLES / "block_checks.json").write_text(
            json.dumps(blocks, indent=2, allow_nan=False) + "\n")
    print("  Eight-block replay verified. Both contrasts pass:", blocks["joint_repeatable_saving"])
    fig_files = regenerate_figures(args.verify_only, pilots)

    if args.verify_only:
        print(
            f"\nALL FAIL-CLOSED IN-MEMORY VERIFICATION CHECKS PASSED (--verify-only): "
            f"13/13 primary components (df=47/Welch), exact 10-arm & {{0,1}} archive sets, "
            f"20/20 archive ID means, 229/229 receipts, 6/6 calibration diagnostics, "
            f"Study 1 Tables 1 & EC.3-EC.7 cell-by-cell, pinned 2,131-entry manifest, "
            f"max Holm diff = {max_holm_err:.2e}."
        )
    else:
        tbl_files = sorted(OUT_TABLES.glob("*.csv"))
        require(len(tbl_files) == 10, f"Expected 10 CSV tables, got {len(tbl_files)}")
        print(
            f"\nALL FAIL-CLOSED REPLICATION CHECKS PASSED: "
            f"{len(tbl_files)} CSV tables emitted to output_tables/, "
            f"{len(fig_files)} figure files emitted to output_figures/, "
            f"13/13 primary components (df=47/Welch), exact 10-arm & {{0,1}} archive sets, "
            f"20/20 archive ID means, 229/229 receipts, 6/6 calibration diagnostics, "
            f"Study 1 Tables 1 & EC.3-EC.7 cell-by-cell, pinned 2,131-entry manifest, "
            f"max Holm diff = {max_holm_err:.2e}."
        )


if __name__ == "__main__":
    main()
