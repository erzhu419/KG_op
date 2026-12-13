"""Single-process public network smoke check, one recurring draw per family.

The LP optimum is exact to solver tolerance. Its distance from a time-limited
incumbent is an upper estimate of the integrality gap. The regime labels are
descriptive candidates for this draw only.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

START = monotonic()
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import highspy
import numpy as np

from src.benchmarks.optionc_loose_lp_families import build_mcnf_highs
from src.benchmarks.public_or_topologies import (
    MANIFEST_SHA256, generate_public_mcnf_instance, list_public_topologies, verify_raw_manifest,
)
from src.benchmarks.solver_backends import available_backends, solve_mcnf_unified
from src.stalactite.mcnf_localization import extract_mcnf_predecision_features

SEED = 1000
COLD = dict(time_limit=8.0, mip_rel_gap=0.005)
CROSS = dict(time_limit=10.0, mip_rel_gap=1e-4)
FAST = ("canad_r02.1", "canad_r04.5", "sndlib_abilene", "sndlib_pdh")
OUTPUT = Path(__file__).with_name("public_or_smoke_summary.json")


def _finite(x):
    return float(x) if math.isfinite(x) else None


def _compare(family, inst):
    h, s = (solve_mcnf_unified(inst, backend, **CROSS) for backend in ("highs", "scip"))
    if any(r.y_final is None or not 0 < r.u_final < math.inf for r in (h, s)):
        raise AssertionError(f"{family} missing incumbent ({h.status}, {s.status})")
    error = abs(h.u_final - s.u_final) / abs(h.u_final)
    tolerance = 1e-4 if h.status == s.status == "Optimal" else 1e-3
    print(f"{family:23} {h.u_final:14.5f} {h.wall_sec:6.3f}s  "
          f"{s.u_final:14.5f} {s.wall_sec:6.3f}s  {error:9.3g}", flush=True)
    if error > tolerance:
        raise AssertionError(f"{family} relative error {error} exceeds {tolerance} "
                             f"({h.status}, {s.status})")

    def metrics(r):
        return dict(status=r.status, wall_sec=r.wall_sec, l_final=_finite(r.l_final),
                    u_final=r.u_final, rel_gap=_finite(r.rel_gap))

    return dict(family=family, highs=metrics(h), scip=metrics(s),
                relative_error=error, tolerance=tolerance)


def _characterize(family, inst):
    # Capture actual model dimensions without a second LP construction.
    dimensions = {}

    def build(*args, **kwargs):
        model, meta = build_mcnf_highs(*args, **kwargs)
        dimensions.update(n_cols=meta["n_cols"], n_rows=meta["n_rows"])
        return model, meta

    features = extract_mcnf_predecision_features(inst, build_fn=build)
    arcs = features.arc_features
    if arcs.shape != (inst.n_arcs, 35) or not np.isfinite(arcs).all():
        raise ValueError(f"Invalid arc features for {family}")
    y = features.y_lp
    n_frac = int(np.count_nonzero((y > 1e-4) & (y < 1 - 1e-4)))
    cold = solve_mcnf_unified(inst, "highs", **COLD)
    if cold.status not in ("Optimal", "Time limit reached"):
        raise RuntimeError(f"Unexpected HiGHS termination for {family} ({cold.status})")
    u = _finite(cold.u_final)
    lp_gap = (u - features.z_lp) / u if u else None
    if cold.status != "Optimal" or lp_gap is None:
        regime = "hard_timeout"
    elif lp_gap <= 0.02:
        regime = "easy_tight"
    else:
        regime = "medium_consolidatable"
    return dict(family=family, n_nodes=inst.n_nodes, n_arcs=inst.n_arcs, n_comm=inst.n_comm,
                **dimensions, lp_obj=features.z_lp, lp_sec=features.lp_wall_sec,
                n_frac_lp=n_frac, frac_lp_ratio=n_frac / inst.n_arcs,
                cold_wall_sec=cold.wall_sec, cold_status=cold.status,
                l_final=_finite(cold.l_final), u_final=u, cold_gap_pct=_finite(cold.rel_gap),
                lp_gap_pct=lp_gap, outsource_frac=_finite(cold.outsource_total / inst.comm_dem.sum()),
                regime=regime)


def _print_row(row):
    def percent(key):
        value = row[key]
        return f"{100 * value:7.3f}" if value is not None else "      -"

    print(f"{row['family']:23} {row['n_nodes']:2} {row['n_arcs']:3} {row['n_comm']:2} "
          f"{row['lp_sec']:6.3f} {row['n_frac_lp']:4} {percent('frac_lp_ratio')} "
          f"{row['cold_wall_sec']:6.3f} {row['cold_status']:18} "
          f"{percent('cold_gap_pct')} {percent('lp_gap_pct')} {percent('outsource_frac')} "
          f"{row['regime']}", flush=True)


def main():
    manifest = verify_raw_manifest()
    bindings = available_backends()
    if bindings["pyscipopt"]:
        import pyscipopt
        scip = f"PySCIPOpt {pyscipopt.__version__}"
    elif bindings["ortools_scip"]:
        from ortools.linear_solver import pywraplp
        scip = "OR-Tools " + pywraplp.Solver.CreateSolver("SCIP").SolverVersion()
    else:
        raise RuntimeError("SCIP required for public network smoke check")
    highs = highspy.Highs().version()
    print(f"Verified {len(manifest)} sources. HiGHS {highs}, {scip}. Seed {SEED}, one thread.")
    instances = {f: generate_public_mcnf_instance(f, SEED) for f in list_public_topologies()}
    print("Family                       HiGHS obj    time         SCIP obj    time    rel.err")
    cross = [_compare(f, instances[f]) for f in FAST]
    print("Family                   V   E  K   LP s frac   frac% cold s status             "
          "   gap%  LPgap%    out% candidate")
    rows = []
    for family, inst in instances.items():
        row = _characterize(family, inst)
        _print_row(row)
        rows.append(row)
    elapsed = monotonic() - START
    summary = dict(seed=SEED, threads=1, verified_sources=len(manifest),
                   manifest_sha256=MANIFEST_SHA256, highs=highs, scip=scip,
                   cold_settings=COLD, cross_settings=CROSS, total_wall_sec=elapsed,
                   gap_units="Both *_pct fields are ratios with incumbent denominator. "
                             "Multiply by 100 for the printed percentages.",
                   regimes="Time limit -> hard_timeout. Otherwise LP gap <= 2% -> easy_tight, "
                           "larger -> medium_consolidatable.",
                   topologies=rows, cross_solver=cross)
    OUTPUT.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.name} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
