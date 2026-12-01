#!/usr/bin/env python3
"""Double-anonymous fail-closed reviewer reproduction & verification entry point.

Audits all packaged inputs strictly fail-closed, recomputes Study 2 primary/secondary
tests (all 13 component estimates/t/p, 4 Holm-adjusted p-values, 10,000-resample
target-level bootstrap), per-archive ID/OOD Clopper-Pearson intervals, fixing
intensities, all 20 archive-specific ID means, all 6 calibration diagnostics,
Table EC.11 unrounded IEEE-754 50%/100% break-even crossovers, and all 229 individual
receipts, verifies copied sealed Study 1 Tables 1 and EC.3-EC.7, emits 8 CSV tables to
`output_tables/`, and invokes `generate_figures.py` to generate Figures 1-3 in
`output_figures/`.

Pass `--verify-only` to run every fail-closed check in memory without writing files.
Zero external paths. Any missing, duplicated, or inconsistent input exits non-zero.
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

import generate_figures

PKG_DIR = Path(__file__).resolve().parent
DATA = PKG_DIR / "data"
OUT_TABLES = PKG_DIR / "output_tables"
OUT_FIGURES = PKG_DIR / "output_figures"

EXPECTED_MANIFEST_SHA256 = "089fdfd675217f1a7109d6ff363179aa24c923bdc0bc978b1c768bbd6e5759b6"

REQUIRED_FILES = [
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


def assert_close(val: float, expected: float, tol: float, label: str) -> float:
    err = abs(float(val) - float(expected))
    assert err <= tol, f"FAIL-CLOSED mismatch on {label}: got {val!r}, expected {expected!r} (diff={err:.3e} > tol={tol:.3e})"
    return err


def assert_rel_close(val: float, expected: float, rel_tol: float, abs_tol: float, label: str) -> float:
    err = abs(float(val) - float(expected))
    limit = max(abs_tol, rel_tol * abs(float(expected)))
    assert err <= limit, f"FAIL-CLOSED rel mismatch on {label}: got {val!r}, expected {expected!r} (diff={err:.3e} > limit={limit:.3e})"
    return err


def clopper_pearson_95(k: int, n: int) -> tuple[float, float]:
    assert 0 <= k <= n and n > 0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def paired_margin_test(ya: np.ndarray, yb: np.ndarray, m: float = 0.0) -> dict[str, float]:
    d = (1.0 - m) * yb - ya
    n = d.size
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
    nx, ny = x.size, y.size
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
    assert not missing, f"FAIL-CLOSED: Missing required files in data/: {missing}"

    manifest_path = DATA / "study2_execution_SHA256SUMS.txt"
    manifest_bytes = manifest_path.read_bytes()
    actual_sha = hashlib.sha256(manifest_bytes).hexdigest()
    assert actual_sha == EXPECTED_MANIFEST_SHA256, (
        f"FAIL-CLOSED: Manifest digest mismatch: got {actual_sha}, expected {EXPECTED_MANIFEST_SHA256}"
    )

    sha_lines = manifest_bytes.decode("utf-8").splitlines()
    assert len(sha_lines) == 2131, f"FAIL-CLOSED: Expected 2131 manifest entries, got {len(sha_lines)}"
    paths: list[str] = []
    for i, ln in enumerate(sha_lines):
        m = SHA_LINE_RE.match(ln)
        assert m is not None, f"FAIL-CLOSED: Malformed SHA-256 line at index {i + 1}"
        paths.append(m.group(2))
    assert len(set(paths)) == 2131, (
        f"FAIL-CLOSED: Duplicate paths detected in manifest ({len(set(paths))} unique != 2131)"
    )
    print(f"  Verified all {len(REQUIRED_FILES)} packaged data files, pinned manifest SHA-256, and 2,131 unique entries [PASS]")


def verify_table2_study2_holm_and_bootstrap(verify_only: bool) -> float:
    print("\n=== 1. Recomputing Table 2 (All 13 Primary Components, Global Holm, 10k Bootstrap & Secondary) ===")
    mm = load_json("optionc_study2b_mmcn_confirmation_summary.json")
    mc = load_json("optionc_study2a_mcnf_confirmation_summary.json")
    holm_ref = load_json("optionc_study2_global_holm_summary.json")

    def vec(doc: dict[str, Any], arm: str, field: str = "y_primary") -> np.ndarray:
        arr = np.asarray(doc["target_id_vectors"][arm][field], dtype=float)
        assert arr.size == 48, f"Expected 48 target observations, got {arr.size}"
        return arr

    # All 13 primary component contrasts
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

    # Strictly verify ALL 11 paired primary component estimates, t-stats, and p-values (relative tolerance for tiny p)
    for hid, group in (("H_III_1", h1), ("H_III_2", h2), ("H_III_3", h3)):
        ref_group = holm_ref["components"][hid]
        assert set(group.keys()) == set(ref_group.keys())
        for cname, c in group.items():
            ref = ref_group[cname]
            assert_close(c["mean_a"], ref["mean_a"], 1e-10, f"{hid}.{cname} mean_a")
            assert_close(c["mean_b"], ref["mean_b"], 1e-10, f"{hid}.{cname} mean_b")
            assert_close(c["saving"], ref["mean_saving_sec"], 1e-10, f"{hid}.{cname} saving")
            assert_close(c["t"], ref["t_stat"], 1e-10, f"{hid}.{cname} t_stat")
            assert_rel_close(c["p"], ref["p_one_sided_t"], 1e-9, 1e-30, f"{hid}.{cname} p_one_sided_t")

    # Strictly verify BOTH H_cross Welch interaction components
    ref_hc = holm_ref["components"]["H_cross"]
    assert set(hcross.keys()) == set(ref_hc.keys())
    for cname, c in hcross.items():
        ref = ref_hc[cname]
        assert_close(c["mean_a"], ref["mean_saving_profile_III"], 1e-10, f"H_cross.{cname} mean_III")
        assert_close(c["mean_b"], ref["mean_saving_profile_II"], 1e-10, f"H_cross.{cname} mean_II")
        assert_close(c["diff"], ref["interaction_diff_s"], 1e-10, f"H_cross.{cname} diff")
        assert_close(c["t"], ref["t_stat"], 1e-10, f"H_cross.{cname} t_stat")
        assert_close(c["df"], ref["df"], 1e-10, f"H_cross.{cname} df")
        assert_rel_close(c["p"], ref["p_one_sided_t"], 1e-9, 1e-30, f"H_cross.{cname} p_one_sided_t")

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
        max_holm_err = max(max_holm_err, assert_rel_close(adj_t[hid], ref_p, 1e-9, 1e-30, f"Holm {hid}"))

    # 10,000-resample target-level bootstrap check (deterministic seed)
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
        assert_close(adj_boot[hid], ref_bp, 1e-12, f"Bootstrap Holm {hid}")

    assert_close(hcross["saving_vs_CS_Warm"]["df"], 83.7, 0.05, "Welch df CS-Warm")
    assert_close(hcross["saving_vs_CS_Warm"]["ci95"][0], 11.69, 0.01, "Welch CI95 lo CS-Warm")
    assert_close(hcross["saving_vs_CS_Warm"]["ci95"][1], 15.94, 0.01, "Welch CI95 hi CS-Warm")
    assert_close(hcross["saving_vs_NN"]["df"], 76.6, 0.05, "Welch df NN")
    assert_close(hcross["saving_vs_NN"]["ci95"][0], 12.46, 0.01, "Welch CI95 lo NN")
    assert_close(hcross["saving_vs_NN"]["ci95"][1], 17.08, 0.01, "Welch CI95 hi NN")

    # All 4 secondary contrasts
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
        assert_close(sec[k]["mean_a"], r["mean_a"], 1e-10, f"{k} mean_a")
        assert_close(sec[k]["mean_b"], r["mean_b"], 1e-10, f"{k} mean_b")
        assert_close(sec[k]["saving"], r["mean_saving_sec"], 1e-10, f"{k} saving")
        assert_close(sec[k]["t"], r["t_stat"], 1e-10, f"{k} t")
        assert_rel_close(sec[k]["p"], r["p_one_sided_t"], 1e-9, 1e-30, f"{k} p")

    rel_red_wit = 100.0 * sec["Sec_1_MMCN_OptSetEB_vs_WitnessEB"]["saving"] / sec["Sec_1_MMCN_OptSetEB_vs_WitnessEB"]["mean_b"]
    assert_close(rel_red_wit, 38.50275792, 1e-4, "Sec 1 relative reduction %")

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
    print(f"  All 13/13 primary component estimates/t/p + 4 Holm + 10k bootstrap (floor 0.0004) + 4/4 secondary checks PASSED (max Holm diff={max_holm_err:.2e})")
    return max_holm_err


def verify_table3_and_ec9_ec10(verify_only: bool) -> None:
    print("\n=== 2. Recomputing Table 3 & Tables EC.9-EC.10 (All 20 Per-Archive ID Means, CP95% CIs & Fixing) ===")
    mm = load_json("optionc_study2b_mmcn_confirmation_summary.json")
    mc = load_json("optionc_study2a_mcnf_confirmation_summary.json")
    pa = load_json("study2_per_archive_id_means.json")

    assert pa["n_blocks_total"] == 288, f"Expected 288 total Study 2 blocks, got {pa['n_blocks_total']}"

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
        assert len(arm_order) == 10
        ec_rows: list[dict[str, Any]] = []

        for arm in arm_order:
            split_totals: dict[str, dict[str, Any]] = {}
            for sp in ("test_id", ood_a, ood_b):
                a0 = fam_pa["by_split"][sp]["archive_0"][arm]
                a1 = fam_pa["by_split"][sp]["archive_1"][arm]
                sum_arm = doc["by_split"][sp]["arms"][arm]

                n_tot = a0["n_blocks"] + a1["n_blocks"]
                assert n_tot == sum_arm["n_blocks"]
                y_pool = 0.5 * (a0["y_primary_mean_s"] + a1["y_primary_mean_s"])
                assert_close(y_pool, sum_arm["y_primary_mean_s"], 1e-9, f"{fam} {sp} {arm} y_primary")
                tdu_pool = 0.5 * (a0["t_disc_uref_mean_s"] + a1["t_disc_uref_mean_s"])
                assert_close(tdu_pool, sum_arm["t_disc_uref_mean_s"], 1e-9, f"{fam} {sp} {arm} t_disc_uref")

                g_tot = a0["n_good"] + a1["n_good"]
                b_tot = a0["n_bad"] + a1["n_bad"]
                am_tot = a0["n_ambig"] + a1["n_ambig"]
                u_tot = a0["n_uncertified"] + a1["n_uncertified"]
                assert g_tot + b_tot + am_tot + u_tot == n_tot
                assert b_tot == sum_arm["B30"]["n_bad"]
                assert am_tot == sum_arm["B30"]["n_ambig"]
                assert_close(g_tot / n_tot, sum_arm["B30"]["delivered_good_rate"], 1e-12, f"{fam} {sp} {arm} good_rate")

                per_arch_ref = {entry["archive_id"]: entry for entry in sum_arm["per_archive_safety_B30"]}
                for aid, ad in ((0, a0), (1, a1)):
                    cp_lo, cp_hi = clopper_pearson_95(ad["n_bad"], ad["n_blocks"])
                    ref_entry = per_arch_ref[aid]
                    assert ad["n_good"] == ref_entry["n_good"]
                    assert ad["n_bad"] == ref_entry["n_bad"]
                    assert ad["n_ambig"] == ref_entry["n_ambig"]
                    assert_close(cp_lo, ref_entry["cp95_bad"][0], 1e-12, f"{fam} {sp} {arm} arch{aid} cp95_lo")
                    assert_close(cp_hi, ref_entry["cp95_bad"][1], 1e-12, f"{fam} {sp} {arm} arch{aid} cp95_hi")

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
            assert_close(round(id_a0["y_primary_mean_s"], 2), exp_y0, 1e-9, f"{fam} {arm} arch0 ID Y")
            assert_close(round(id_a1["y_primary_mean_s"], 2), exp_y1, 1e-9, f"{fam} {arm} arch1 ID Y")

            fix_mean = None
            if id_a0["n_fixed_binaries_mean"] is not None:
                fix_mean = 0.5 * (id_a0["n_fixed_binaries_mean"] + id_a1["n_fixed_binaries_mean"])
                assert_close(round(fix_mean, 1), expected_fix[fam][arm], 1e-9, f"{fam} {arm} fix_mean")

            for sp in ("test_id", ood_a, ood_b):
                if fam == "mcnf_b" and sp == "test_id" and arm == "LP-Thresh-1e-4":
                    assert split_totals[sp]["am"] == 2
                else:
                    assert split_totals[sp]["am"] == 0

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

        write_csv(ec_csv, list(ec_rows[0].keys()), ec_rows, verify_only)

    write_csv("table3_study2_safety_and_fixing.csv", list(t3_rows[0].keys()), t3_rows, verify_only)
    assert tuple(tot_eb_b0) == (191, 0, 0, 97), f"EB+B0 total mismatch: {tot_eb_b0}"
    print("  Verified all 288 blocks, all 20/20 archive-specific ID means, all per-archive ID (n=48) & OOD (n=12) CP95% CIs, fixing means, and EB+B0 = (191, 0, 0, 97) [PASS]")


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
        assert d["archive_id"] == aid
        assert_close(round(100.0 * d["equiv_oof_acc"], 1), eq_a, 1e-9, f"{fam} a{aid} eq_acc")
        assert_close(round(100.0 * d["eb_oof_acc"], 1), eb_a, 1e-9, f"{fam} a{aid} eb_acc")
        assert_close(round(d["gamma_witness_eb"], 3), gw, 1e-9, f"{fam} a{aid} g_wit")
        assert_close(d["gamma_optset_eb"], geb, 1e-9, f"{fam} a{aid} g_eb")
        assert_close(d["gamma_optset_equiv"], geq, 1e-9, f"{fam} a{aid} g_eq")
        assert_close(d["theta_optset_lp"], th, 1e-9, f"{fam} a{aid} theta_lp")
        lp_p = d["optset_probe_audit"]["lp"]["probe_status_counts"]
        assert (lp_p["found"], lp_p["proven_excluded"], lp_p["unresolved"]) == (lpf, lpex, lpu)
        assert d["optset_probe_audit"]["eb"]["n_probe_improved_over_witness"] == ebi
        assert_close(round(d["cs_cold_kappa"], 5), kc, 1e-9, f"{fam} a{aid} k_cold")
        assert d["cs_cold_n_zero"] == n0c
        assert_close(round(d["cs_warm_kappa"], 5), kw, 1e-9, f"{fam} a{aid} k_warm")
        assert d["cs_warm_n_zero"] == n0w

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
    print("\n=== 4. Recomputing Table EC.11 (Full IEEE-754 Unrounded Costs & Savings, 50% & 100%) ===")
    be = load_json("optionc_study2_breakeven_audit.json")
    pa = load_json("study2_per_archive_id_means.json")
    ec_costs = pa["exact_cost_scalars_mmcn_p1"]

    for aid in (0, 1):
        m_id = pa["families"]["mcnf_b"]["by_split"]["test_id"][f"archive_{aid}"]
        for arm in ("OptSet-Coord-EB", "OptSet-Coord-Equiv", "Witness-Coord-EB", "CS-WarmLocPred"):
            assert m_id["Cold-Start"]["y_primary_mean_s"] - m_id[arm]["y_primary_mean_s"] < 0.0
            assert m_id["Nearest-Context"]["y_primary_mean_s"] - m_id[arm]["y_primary_mean_s"] < 0.0

    # Expected displayed Table EC.11 cells (c_inc, c_full, inc, full, net_nn)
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

    for a_be in be["families"]["mmcn_p1"]["archives"]:
        aid = int(a_be["archive_id"])
        arch_costs = ec_costs["archives"][f"archive_{aid}"]
        diag = load_json(f"stage2_diag/mmcn_p1_archive_{aid}_diag.json")
        cal = diag["cal_service_wall_sec"]

        s1_120 = float(arch_costs["s1_120_refs_sec_exact"])
        s1_60 = float(arch_costs["s1_60_trn_refs_sec_exact"])
        s1b_warm = float(arch_costs["s1b_60_trn_warm_sec_exact"])

        # Cross-check exact scalars against hundredth-rounded breakeven audit JSON
        assert_close(round(s1_120, 2), a_be["s1_120_refs_sec"], 1e-9, f"a{aid} s1_120")
        assert_close(round(s1_60, 2), a_be["s1_60_trn_refs_sec"], 1e-9, f"a{aid} s1_60")
        assert_close(round(s1b_warm, 2), a_be["s1b_60_trn_warm_sec"], 1e-9, f"a{aid} s1b_warm")
        assert_close(round(s2a, 2), a_be["s2a_dual_loc_train_sec_avg"], 1e-9, f"a{aid} s2a")
        assert_close(round(s2b, 2), a_be["s2b_dual_lstm_fit_sec_avg"], 1e-9, f"a{aid} s2b")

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
            assert_close(round(c_inc, 1), exp_cinc, 1e-9, f"EC.11 a{aid} {label} c_inc")
            assert_close(round(c_full, 1), exp_cfull, 1e-9, f"EC.11 a{aid} {label} c_full")
            assert_close(round(n_inc, 1), exp_inc, 1e-9, f"EC.11 a{aid} {label} inc")
            assert_close(round(n_full, 1), exp_full, 1e-9, f"EC.11 a{aid} {label} full")
            if exp_nn is None:
                assert n_net_nn is None
            else:
                assert n_net_nn is not None
                assert_close(round(n_net_nn, 1), exp_nn, 1e-9, f"EC.11 a{aid} {label} net_nn")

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

        sw = y_wit - mm_id["OptSet-Coord-EB"]["y_primary_mean_s"]
        probes_payback = float(cal["optset_eb"]) / sw
        assert_close(round(probes_payback, 1), expected_ec11[aid]["Probes_vs_Witness"], 1e-9, f"EC.11 a{aid} probes_vs_wit")

    write_csv("table_ec11_study2_breakeven.csv", list(rows[0].keys()), rows, verify_only)
    print("  Verified all Table EC.11 costs & crossovers from unrounded IEEE-754 inputs (Arch 0 C_full=4,771.6, CS-Warm 100%=5,688.9; Arch 1 Net vs NN=3,797.8) [PASS]")


def verify_229_receipts_ledger(verify_only: bool) -> None:
    print("\n=== 5. Cross-Checking All 229 Individual Receipts Against study2_receipt_summary.json ===")
    r229_doc = load_json("study2_receipts_229.json")
    rcpt_sum = load_json("study2_receipt_summary.json")
    mm = load_json("optionc_study2b_mmcn_confirmation_summary.json")
    mc = load_json("optionc_study2a_mcnf_confirmation_summary.json")
    holm = load_json("optionc_study2_global_holm_summary.json")

    receipts = r229_doc["receipts"]
    embedded = mm["receipts"] + mc["receipts"]
    assert r229_doc["n_receipts"] == 229 and len(receipts) == 229
    assert len(embedded) == 229
    assert receipts == embedded, "FAIL-CLOSED: study2_receipts_229.json disagrees with embedded family receipts"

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

    assert rcpt_sum["n_receipts"] == 229
    assert_close(rcpt_sum["pre_gate_eff_h"], pre_eff, 1e-9, "pre_gate_eff_h")
    assert_close(rcpt_sum["post_gate_eff_h"], post_eff, 1e-9, "post_gate_eff_h")
    assert_close(rcpt_sum["total_eff_h"], tot_eff, 1e-9, "total_eff_h")
    assert_close(rcpt_sum["total_item_h"], tot_item, 1e-9, "total_item_h")
    assert_close(holm["total_paid_core_hours_combined"], tot_eff, 1e-6, "holm total_paid_core_hours_combined")
    assert_close(holm["total_item_wall_core_hours_combined"], tot_item, 1e-6, "holm total_item_wall_core_hours_combined")
    assert pre_eff <= 28.10 and tot_eff <= 60.0

    assert set(rcpt_sum["by_stage"].keys()) == set(by_stage.keys())
    rows: list[dict[str, Any]] = []
    for k in sorted(by_stage.keys()):
        calc = by_stage[k]
        ref = rcpt_sum["by_stage"][k]
        assert int(ref["n"]) == int(calc["n"]), f"Stage {k} count mismatch"
        assert_close(ref["eff_h"], calc["eff_h"], 1e-9, f"Stage {k} eff_h")
        assert_close(ref["item_h"], calc["item_h"], 1e-9, f"Stage {k} item_h")
        rows.append({
            "stage_status": k,
            "n_receipts": calc["n"],
            "paid_allocated_core_hours": f"{calc['eff_h']:.8f}",
            "item_wall_core_hours": f"{calc['item_h']:.8f}",
        })
    write_csv("study2_229_receipt_ledger.csv", list(rows[0].keys()), rows, verify_only)
    print(f"  Reconciled 229/229 individual receipts == summary: pre_gate={pre_eff:.5f}h, post_gate={post_eff:.5f}h, total_paid={tot_eff:.8f}h, item_wall={tot_item:.5f}h [PASS]")


def verify_study1_copied_sealed_summaries(verify_only: bool) -> None:
    print("\n=== 6. [COPIED SEALED SUMMARY CHECK] Verifying Study 1 (Table 1 & Tables EC.3-EC.7) ===")
    s1 = load_json("phase1b_tracka_confirmation_summary.json")
    s1d = load_json("phase1b_tracka_v2_diagnostics.json")
    s1a = load_json("phase1b_tracka_v2_reporting_addendum.json")
    lp = load_json("path2a_dev_gate_summary.json")

    # Table 1 Panel A
    hf = s1["primary_holm_tests"]["holm_family_results"]
    assert_close(hf["H1"]["iut_p_value"], 0.99633201, 1e-6, "S1 H1 p_IUT")
    assert_close(hf["H2"]["iut_p_value"], 0.99999517, 1e-6, "S1 H2 p_IUT")
    assert_close(hf["H3"]["iut_p_value"], 0.9944, 5e-4, "S1 H3 p_IUT")
    assert not hf["H1"]["confirmed_stat_and_practical"]
    assert not hf["H2"]["confirmed_stat_and_practical"]
    assert not hf["H3"]["confirmed_stat_and_practical"]

    # Table 1 Panel B: directly recompute Welch-Satterthwaite YA vs NN from packaged 144 paired target differences
    ex = s1a["R8_P1_2_direct_exploratory_paired_contrasts"]
    ya_nn = ex["ID_Y_stat_YA_vs_NN"]
    diffs_dict = ya_nn["target_level_paired_diffs_144"]
    d_prim = np.asarray([v for k, v in diffs_dict.items() if k.startswith("F_primary|")], dtype=float)
    d_mix = np.asarray([v for k, v in diffs_dict.items() if k.startswith("F_mixed|")], dtype=float)
    assert d_prim.size == 72 and d_mix.size == 72
    delta_recomp = 0.5 * (float(np.mean(d_prim)) + float(np.mean(d_mix)))
    v_p = float(np.var(d_prim, ddof=1)) / (4.0 * 72.0)
    v_m = float(np.var(d_mix, ddof=1)) / (4.0 * 72.0)
    se_recomp = math.sqrt(v_p + v_m)
    t_recomp = delta_recomp / se_recomp
    nu_recomp = ((v_p + v_m) ** 2) / ((v_p ** 2) / 71.0 + (v_m ** 2) / 71.0)
    p2_recomp = float(2.0 * stats.t.sf(abs(t_recomp), df=nu_recomp))
    assert_close(delta_recomp, ya_nn["delta_hat"], 1e-6, "S1 YA vs NN delta")
    assert_close(se_recomp, ya_nn["se_welch_satterthwaite"], 1e-6, "S1 YA vs NN se")
    assert_close(t_recomp, ya_nn["T_stat"], 1e-5, "S1 YA vs NN T")
    assert_close(nu_recomp, ya_nn["df_nu"], 1e-4, "S1 YA vs NN df")
    assert_close(p2_recomp, ya_nn["p_two_sided"], 1e-6, "S1 YA vs NN p_two_sided")

    # Table EC.3: all 10 arms x Primary & Mixed ID Y, Stat/Glob delivery %, ID/OOD T_K
    ec3_expected = [
        # (key, prim_Y, prim_stat%, prim_glob%, prim_idTK, prim_oodTK, mix_Y, mix_stat%, mix_glob%, mix_idTK, mix_oodTK)
        ("Online-Cold", 14.55, 100.0, 100.0, 14.54, 14.62, 9.76, 100.0, 100.0, 8.46, 9.42),
        ("Y-Cut-Only-Baseline", 13.79, 100.0, 19.8, 13.46, 13.48, 9.66, 100.0, 22.2, 8.03, 8.26),
        ("Rstar-Cut-Only", 6.34, 100.0, 0.0, 2.65, 2.40, 3.95, 100.0, 0.0, 1.92, 1.91),
        ("FullDom-Q60-LPComp", 7.78, 99.7, 99.7, 2.21, 3.39, 6.25, 99.7, 99.7, 1.34, 2.37),
        ("FullDom-Q120-LPComp", 8.40, 99.3, 99.3, 2.54, 3.92, 5.95, 99.3, 99.3, 1.37, 1.95),
        ("NearestContext-LPComp", 6.05, 100.0, 100.0, 0.76, 1.30, 4.78, 100.0, 100.0, 0.67, 0.77),
        ("Monolithic-Static-RstarQ", 9.84, 91.3, 5.6, 1.30, 1.65, 7.02, 99.0, 27.8, 0.94, 1.25),
        ("EpochMatched-Static-RstarQ", 7.25, 91.0, 5.2, 1.20, 1.51, 6.16, 94.8, 27.4, 0.92, 1.13),
        ("Dynamic-RstarQ", 7.15, 91.3, 8.3, 1.17, 1.53, 6.07, 95.5, 30.2, 0.84, 1.12),
        ("CutGen-Portfolio", 7.23, 94.4, 87.2, 2.36, 2.47, 4.33, 98.3, 89.6, 1.87, 1.88),
    ]
    pcd = s1d["per_cell_arm_diagnostics"]
    for ak, py, ps, pg, ptk, potk, my, ms, mg, mtk, motk in ec3_expected:
        pid = pcd["F_primary__ID"][ak]
        pood = pcd["F_primary__Spatial_OOD"][ak]
        mid = pcd["F_mixed__ID"][ak]
        mood = pcd["F_mixed__Spatial_OOD"][ak]
        assert_close(round(pid["Y_stat_mean"], 2), py, 1e-9, f"EC.3 prim {ak} Y")
        assert_close(round(100.0 * pid["deliv_stat_rate"], 1), ps, 1e-9, f"EC.3 prim {ak} stat%")
        assert_close(round(100.0 * pid["deliv_g_rate"], 1), pg, 1e-9, f"EC.3 prim {ak} glob%")
        assert_close(round(pid["T_K_capped_mean"], 2), ptk, 1e-9, f"EC.3 prim {ak} idTK")
        assert_close(round(pood["T_K_capped_mean"], 2), potk, 1e-9, f"EC.3 prim {ak} oodTK")
        assert_close(round(mid["Y_stat_mean"], 2), my, 1e-9, f"EC.3 mix {ak} Y")
        assert_close(round(100.0 * mid["deliv_stat_rate"], 1), ms, 1e-9, f"EC.3 mix {ak} stat%")
        assert_close(round(100.0 * mid["deliv_g_rate"], 1), mg, 1e-9, f"EC.3 mix {ak} glob%")
        assert_close(round(mid["T_K_capped_mean"], 2), mtk, 1e-9, f"EC.3 mix {ak} idTK")
        assert_close(round(mood["T_K_capped_mean"], 2), motk, 1e-9, f"EC.3 mix {ak} oodTK")

    # Table EC.4: all 8 outer archives q_pair >= 1.463 (0/8 < 1)
    archs = s1a["R8_P1_4_eight_archive_calibration_and_isolation"]["archives"]
    assert len(archs) == 8
    q_pairs = [float(a["q_hat_YA"]) * float(a["scales"]["s_pair"]) for a in archs.values()]
    assert all(qp > 1.0 for qp in q_pairs)
    assert_close(min(q_pairs), 1.4633, 5e-4, "S1 min q_pair")
    assert_close(max(q_pairs), 2.0426, 5e-4, "S1 max q_pair")

    # Table EC.5: Agg-Loc (YA) <= 1% on 1152/1152 runs across all 4 cells
    ya_le1 = sum(int(s1a["R8_P1_3_exact_gap_counts_and_maxima"][c]["Rstar-Cut-Only"]["count_gap_le_0p01"]) for c in ("F_primary__ID", "F_primary__Spatial_OOD", "F_mixed__ID", "F_mixed__Spatial_OOD"))
    assert ya_le1 == 1152

    # Table EC.6: epoch scheduling, undelivered, mean nodes, restarts, Ep 0/1/2 wall, monotone expansion
    ec6_expected = [
        ("F_primary__ID", "Rstar-Cut-Only", 0, 29.43, 0.0, None, 0.0),
        ("F_primary__ID", "Monolithic-Static-RstarQ", 25, 4.91, 0.0, None, 0.0),
        ("F_primary__ID", "EpochMatched-Static-RstarQ", 26, 0.09, 3.0, (3.08, 6.02, 7.99), 0.0),
        ("F_primary__ID", "Dynamic-RstarQ", 25, 0.14, 3.0, (3.09, 6.00, 8.01), 3.1),
        ("F_mixed__ID", "Rstar-Cut-Only", 0, 44.85, 0.0, None, 0.0),
        ("F_mixed__ID", "Monolithic-Static-RstarQ", 3, 11.28, 0.0, None, 0.0),
        ("F_mixed__ID", "EpochMatched-Static-RstarQ", 15, 0.95, 3.0, (3.30, 6.37, 8.53), 0.0),
        ("F_mixed__ID", "Dynamic-RstarQ", 13, 0.86, 3.0, (3.30, 6.38, 8.51), 4.9),
    ]
    ep_blk = s1a["zero_recompute_epoch_milp_audit_breakdown"]
    for cell, ak, undel, nodes, rest, ep_w, mon_exp in ec6_expected:
        ep = ep_blk[cell][ak]
        dg = pcd[cell][ak]
        assert int(ep["n_undelivered_stat"]) == undel, f"EC.6 {cell} {ak} undel"
        assert_close(round(dg["milp_nodes_mean"], 2), nodes, 1e-9, f"EC.6 {cell} {ak} nodes")
        assert_close(round(ep["mean_milp_restarts_per_run"], 1), rest, 1e-9, f"EC.6 {cell} {ak} restarts")
        assert_close(round(100.0 * dg["monotone_exp_rate"], 1), mon_exp, 1e-9, f"EC.6 {cell} {ak} mon_exp")
        if ep_w is not None:
            assert_close(round(ep["mean_ep0_milp_wall"], 2), ep_w[0], 1e-9, f"EC.6 {cell} {ak} ep0")
            assert_close(round(ep["mean_ep1_milp_wall"], 2), ep_w[1], 1e-9, f"EC.6 {cell} {ak} ep1")
            assert_close(round(ep["mean_ep2_milp_wall"], 2), ep_w[2], 1e-9, f"EC.6 {cell} {ak} ep2")

    # Table EC.7: 48-instance diagnostic across 4 grids, max pure LP gap <= 1.30%
    assert lp["n_loaded_items"] == 48 and len(lp["grid_summaries"]) == 4
    max_lp = max(g["timing_and_structure"]["pure_lp_gap_to_Uref"]["max"] * 100.0 for g in lp["grid_summaries"])
    assert_close(max_lp, 1.30, 0.01, "S1 max pure LP gap %")

    rows = [
        {"tier": "CopiedSealed_Holm", "contrast": "H1_Dynamic_vs_Q120_and_NN", "delta_s": "", "p_value": f"{hf['H1']['iut_p_value']:.6f}", "status": "Not_confirmed"},
        {"tier": "CopiedSealed_Holm", "contrast": "H2_Dynamic_vs_AggLoc_YA", "delta_s": "", "p_value": f"{hf['H2']['iut_p_value']:.6f}", "status": "Not_confirmed"},
        {"tier": "CopiedSealed_Holm", "contrast": "H3_Dynamic_vs_Static_and_Portfolio", "delta_s": "", "p_value": f"{hf['H3']['iut_p_value']:.6f}", "status": "Not_confirmed"},
        {"tier": "Recomputed_144_Diffs", "contrast": "AggLoc_YA_vs_NearestContext", "delta_s": f"{delta_recomp:+.6f}", "p_value": f"{p2_recomp:.6f}", "status": "No_detected_diff"},
        {"tier": "CopiedSealed_Diag", "contrast": "48_Inst_Max_Pure_LP_Gap_Pct", "delta_s": f"{max_lp:.4f}", "p_value": "", "status": "Tight_LP_le_1.30pct"},
    ]
    write_csv("table1_study1_copied_sealed_summary.csv", list(rows[0].keys()), rows, verify_only)
    print(f"  [COPIED SEALED SUMMARY CHECK] Study 1 Tables 1 & EC.3-EC.7 verified (YA vs NN 144-target recomputed p={p2_recomp:.4f}, 10-arm EC.3, 8-row EC.6, 0/8 q_pair<1, 1152/1152 <=1% gap, max LP gap={max_lp:.2f}%) [PASS]")


def regenerate_figures(verify_only: bool) -> list[Path]:
    if verify_only:
        print("\n=== 7. Skipping Figure File Writes (--verify-only mode) ===")
        return []
    print("\n=== 7. Regenerating Figures 1-3 via Package-Relative generate_figures.py ===")
    files = generate_figures.main(data_dir=DATA, out_dir=OUT_FIGURES)
    assert len(files) == 6, f"Expected 6 figure files (3 PDF + 3 PNG), got {len(files)}"
    for f in files:
        assert f.is_file() and f.stat().st_size > 10_000, f"FAIL-CLOSED: Missing or empty figure {f}"
    print(f"  Generated all 6 figure files in {OUT_FIGURES.relative_to(PKG_DIR)}/ (Fig. 1a: illustrative schematic; Figs. 2-3: data-driven) [PASS]")
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail-closed double-anonymous replication verifier.")
    parser.add_argument("--verify-only", action="store_true", help="Run all assertions in memory without writing output_tables/ or output_figures/.")
    args = parser.parse_args()

    check_required_files_and_manifest()
    max_holm_err = verify_table2_study2_holm_and_bootstrap(args.verify_only)
    verify_table3_and_ec9_ec10(args.verify_only)
    verify_table_ec8_six_diagnostics(args.verify_only)
    verify_table_ec11_unrounded_breakeven(args.verify_only)
    verify_229_receipts_ledger(args.verify_only)
    verify_study1_copied_sealed_summaries(args.verify_only)
    fig_files = regenerate_figures(args.verify_only)

    if args.verify_only:
        print(
            f"\nALL FAIL-CLOSED IN-MEMORY VERIFICATION CHECKS PASSED (--verify-only): "
            f"13/13 primary components, 20/20 archive ID means, 229/229 receipts, "
            f"6/6 calibration diagnostics, Study 1 Tables 1 & EC.3-EC.7, "
            f"pinned 2,131-entry manifest, max Holm diff = {max_holm_err:.2e}."
        )
    else:
        tbl_files = sorted(OUT_TABLES.glob("*.csv"))
        assert len(tbl_files) == 8, f"Expected 8 CSV tables, got {len(tbl_files)}"
        print(
            f"\nALL FAIL-CLOSED REPLICATION CHECKS PASSED: "
            f"{len(tbl_files)} CSV tables emitted to output_tables/, "
            f"{len(fig_files)} figure files emitted to output_figures/, "
            f"13/13 primary components, 20/20 archive ID means, 229/229 receipts, "
            f"6/6 calibration diagnostics, Study 1 Tables 1 & EC.3-EC.7, "
            f"pinned 2,131-entry manifest, max Holm diff = {max_holm_err:.2e}."
        )


if __name__ == "__main__":
    main()
