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


def _evidence(result):
    return dict(time_limit=result.time_limit,
                terminal_in_budget=result.wall_sec <= result.time_limit,
                in_budget_l_final=_finite(result.in_budget_l_final),
                in_budget_u_final=_finite(result.in_budget_u_final),
                in_budget_rel_gap=_finite(result.in_budget_rel_gap),
                certified_gap_ok=result.certified_gap_ok,
                certified_in_budget=result.certified_in_budget,
                has_preterminal_events=result.has_preterminal_events,
                n_primal_callbacks=result.n_primal_callbacks,
                n_dual_callbacks=result.n_dual_callbacks)


def _compare(family, inst):
    h, s = (solve_mcnf_unified(inst, backend, **CROSS) for backend in ("highs", "scip"))
    if any(not 0 < r.in_budget_u_final < math.inf for r in (h, s)):
        raise AssertionError(f"{family} missing in-budget incumbent ({h.status}, {s.status})")
    error = abs(h.in_budget_u_final - s.in_budget_u_final) / h.in_budget_u_final
    tolerance = 1e-4 if h.certified_in_budget and s.certified_in_budget else 1e-3
    print(f"{family:23} {h.in_budget_u_final:14.5f} {h.wall_sec:6.3f}s  "
          f"{s.in_budget_u_final:14.5f} {s.wall_sec:6.3f}s  {error:9.3g}", flush=True)
    if error > tolerance:
        raise AssertionError(f"{family} relative error {error} exceeds {tolerance} "
                             f"({h.status}, {s.status})")

    def metrics(r):
        return dict(status=r.status, wall_sec=r.wall_sec, l_final=_finite(r.l_final),
                    u_final=_finite(r.u_final), rel_gap=_finite(r.rel_gap),
                    scip_binding=r.scip_binding, **_evidence(r))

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
    u = _finite(cold.in_budget_u_final)
    lp_gap = (u - features.z_lp) / u if u else None
    if cold.status != "Optimal" or lp_gap is None:
        regime = "hard_timeout"
    elif not cold.certified_in_budget:
        regime = "uncertified"
    elif lp_gap <= 0.02:
        regime = "easy_tight"
    else:
        regime = "medium_consolidatable"
    return dict(family=family, n_nodes=inst.n_nodes, n_arcs=inst.n_arcs, n_comm=inst.n_comm,
                **dimensions, lp_obj=features.z_lp, lp_sec=features.lp_wall_sec,
                n_frac_lp=n_frac, frac_lp_ratio=n_frac / inst.n_arcs,
                cold_wall_sec=cold.wall_sec, cold_status=cold.status,
                l_final=_finite(cold.l_final), u_final=_finite(cold.u_final),
                cold_gap_pct=_finite(cold.rel_gap), **_evidence(cold),
                lp_gap_pct=lp_gap, outsource_frac=_finite(cold.outsource_total / inst.comm_dem.sum()),
                regime=regime)


def _print_row(row):
    def percent(key):
        value = row[key]
        return f"{100 * value:7.3f}" if value is not None else "      -"

    print(f"{row['family']:23} {row['n_nodes']:2} {row['n_arcs']:3} {row['n_comm']:2} "
          f"{row['lp_sec']:6.3f} {row['n_frac_lp']:4} {percent('frac_lp_ratio')} "
          f"{row['cold_wall_sec']:6.3f} {row['cold_status']:18} "
          f"{percent('in_budget_rel_gap')} {percent('lp_gap_pct')} {percent('outsource_frac')} "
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
    graphs = {(inst.n_nodes, frozenset(zip(inst.arc_u, inst.arc_v))) for inst in instances.values()}
    print(f"{len(instances)} entries, {len(graphs)} distinct directed graphs.")
    print("In-budget incumbents and charged wall time")
    print("Family                       HiGHS obj    time         SCIP obj    time    rel.err")
    cross = [_compare(f, instances[f]) for f in FAST]
    binding = cross[0]["scip"]["scip_binding"]
    if binding == "pyscipopt" and not any(
            row["scip"]["n_primal_callbacks"] and row["scip"]["n_dual_callbacks"] for row in cross):
        raise AssertionError("No paired preterminal SCIP primal and dual callbacks")
    print("Family                   V   E  K   LP s frac   frac% cold s status             "
          "   gap%  LPgap%    out% candidate")
    rows = []
    for family, inst in instances.items():
        row = _characterize(family, inst)
        _print_row(row)
        rows.append(row)
    elapsed = monotonic() - START
    summary = dict(seed=SEED, threads=1, verified_sources=len(manifest),
                   manifest_sha256=MANIFEST_SHA256, highs=highs, scip=scip, scip_binding=binding,
                   registry_entries=len(instances), distinct_directed_graphs=len(graphs),
                   cold_settings=COLD, cross_settings=CROSS, total_wall_sec=elapsed,
                   timing="Wall seconds include construction and any overrun. Native status, "
                          "l_final, u_final, rel_gap, cold_gap_pct and outsource_frac describe "
                          "the terminal snapshot. Certificates, cross-solver comparisons and "
                          "LP gaps use only evidence observed by the deadline.",
                   gap_units="The *_pct fields are ratios with incumbent denominator. "
                             "Multiply by 100 for the printed percentages.",
                   regimes="Time limit or missing in-budget incumbent -> hard_timeout. "
                           "Optimal without an in-budget certificate -> uncertified. "
                           "Otherwise LP gap <= 2% -> easy_tight, larger -> medium_consolidatable.",
                   topologies=rows, cross_solver=cross)
    OUTPUT.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.name} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
