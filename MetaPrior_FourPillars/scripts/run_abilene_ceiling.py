#!/usr/bin/env python3
"""Run the complete zero-simulator Abilene source audit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import warnings

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.optimize import OptimizeWarning

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metaprior_abilene import data_and_bounds as ab
from metaprior_sivar.metrics import cvar

BOOTSTRAPS = 2000
SEED = 419
GATE = .15


def risk(values):
    return cvar(values, tau=.05)


def summarize(loss, rows, candidate=None):
    proxies = {p: risk(loss[p][rows]) for p in ab.PROXIES}
    best = min(proxies, key=proxies.get)
    baseline = proxies[best]
    if baseline <= 0:
        raise ValueError("relative improvement needs positive baseline risk")
    bounds = {k: risk(loss[k][rows]) for k in ab.BOUNDS}
    result = dict(epochs=len(loss[best][rows]), proxy_cvar=proxies, best_proxy=best,
                  P_best=baseline, bound_cvar=bounds)
    result.update({f"ceiling_{k}": 1 - v / baseline for k, v in bounds.items()})
    if candidate is not None:
        value = risk(loss[candidate][rows])
        result.update(policy=candidate, policy_cvar=value, gain=1 - value / baseline,
                      margin=.85 * baseline - value)
    return result


def bootstrap(loss, blocks, candidate=None, repeats=BOOTSTRAPS):
    """Paired percentile limits. Re-select the best proxy, never the policy."""
    rng = np.random.default_rng(SEED)
    bounds = ("lp", "lp_const", "unsplittable")
    draws = np.empty((repeats, len(bounds) + int(candidate is not None)))
    for i in range(repeats):
        rows = blocks[rng.integers(len(blocks), size=len(blocks))].ravel()
        p = min(risk(loss[k][rows]) for k in ab.PROXIES)
        draws[i, :len(bounds)] = [1 - risk(loss[k][rows]) / p for k in bounds]
        if candidate:
            draws[i, -1] = .85 * p - risk(loss[candidate][rows])
    result = dict(blocks=len(blocks), epochs_per_block=blocks.shape[1],
                  replicates=repeats, seed=SEED)
    for j, k in enumerate(bounds):
        result[f"ceiling_{k}_ucl95"] = float(np.quantile(draws[:, j], .95))
    if candidate:
        result["margin_lcl95"] = float(np.quantile(draws[:, -1], .05))
    return result


def distribution(values):
    return dict(zip(("median", "p90", "p95", "max"),
                    np.percentile(values, [50, 90, 95, 100]).tolist()))


def forward_test(loss, blocks):
    split = len(blocks) // 2
    training, held = blocks[:split], blocks[split:]
    # Both candidates are causal stateful policies. Pick once on earlier
    # complete blocks and freeze the choice, retaining its own route history.
    scores = {k: risk(loss[k][training.ravel()]) for k in ab.CANDIDATES}
    winner = min(scores, key=scores.get)
    test = summarize(loss, held.ravel(), winner)
    limits = bootstrap(loss, held, winner)
    test.update(selection_cvar=scores, selection_blocks=split, held_blocks=len(held),
                bootstrap=limits, pass_gain_15pct=test["gain"] > GATE,
                pass_positive_margin_lcl=limits["margin_lcl95"] > 0)
    test["pass_feasible_gate"] = test["pass_gain_15pct"] and test["pass_positive_margin_lcl"]
    return test


def audit_model(runs, cap, model):
    start = perf_counter()
    router = ab.Routing(cap, model)
    series = {k: [] for k in ab.BOUNDS + ab.PROXIES + ab.CANDIDATES}
    changes = {k: [] for k in ab.PROXIES + ab.CANDIDATES}
    starts, windows, days = [], [], []
    offset = certified = 0
    lp_seconds = routing_seconds = 0.
    for times, epochs in runs:
        tick = perf_counter()
        bounds, count = ab.epoch_bounds(epochs, cap, model)
        lp_seconds += perf_counter() - tick
        certified += count
        if len(times) <= ab.HISTORY:
            continue
        tick = perf_counter()
        peaks, churn = router.evaluate_run(epochs)
        routing_seconds += perf_counter() - tick
        for k, values in bounds.items():
            series[k].append(values[ab.HISTORY:])
        for k, values in peaks.items():
            if np.any(values + 1e-9 < series["unsplittable"][-1]):
                raise ArithmeticError(f"unsplittable lower bound exceeds {k}")
            series[k].append(values)
            changes[k].append(churn[k])
        eligible = times[ab.HISTORY:]
        starts.extend(eligible)
        rows = np.arange(offset, offset + len(eligible))
        windows.extend(rows[s] for s in ab.blocks(len(rows)))
        # All four official source runs comprise whole days after warm-up.
        # Check before reshaping so resampling can never cross a gap.
        if len(rows) % ab.HISTORY:
            raise ValueError("daily bootstrap needs complete source days")
        days.extend(rows.reshape(-1, ab.HISTORY))
        offset += len(rows)
        print(f"{model} through {ab.iso(times[-1])}: {offset} eligible epochs "
              f"({perf_counter() - start:.1f}s)", flush=True)

    loss = {k: np.concatenate(v) for k, v in series.items()}
    windows = np.asarray(windows)
    overall = summarize(loss, slice(None))
    overall["utilization"] = {k: distribution(loss[k])
                              for k in dict.fromkeys(("ospf_inv_cap", overall["best_proxy"]))}
    overall["bootstrap"] = bootstrap(loss, np.asarray(days))
    overall["route_changes"] = {k: distribution(np.concatenate(v)) for k, v in changes.items()}
    forward = forward_test(loss, windows)
    forward["start"] = ab.iso(starts[windows[forward["selection_blocks"], 0]])
    detail = []
    for i, rows in enumerate(windows):
        held = i >= forward["selection_blocks"]
        entry = summarize(loss, rows, forward["policy"] if held else None)
        entry.update(start=ab.iso(starts[rows[0]]), end_exclusive=ab.iso(starts[rows[-1]] + 900),
                     held_forward=held)
        detail.append(entry)
    verdict = ("PASS_CEILING_15PCT" if overall["ceiling_lp_const"] > GATE
               else "RETIRE_CEILING_BELOW_15PCT")
    return dict(verdict=verdict, all_eligible=overall, feasible_forward=forward,
                blocks_16h=detail, fixed_lp_certified_by_restricted_solution=certified,
                resources=len(router.paths.capacities), admissible_paths=len(router.paths.owner),
                runtime_s=dict(bounds=lp_seconds, routing=routing_seconds,
                               total=perf_counter() - start))


def audit(data_dir):
    start = perf_counter()
    data = ab.load_source(data_dir)
    load_seconds = perf_counter() - start
    ab.verify_outages(data_dir / "abilene-rm.txt", data.gaps)
    runs = list(ab.epoch_runs(data.timestamps_epoch_s, data.demands))
    gaps = [dict(start=ab.iso(a), end_exclusive=ab.iso(b), missing_matrices=(b-a)//300)
            for a, b in data.gaps]
    for gap in gaps:
        print("Verified gap", gap, flush=True)
    counts = dict(total_matrices=data.total_matrices, source_matrices=len(data.demands),
                  gaps=len(gaps), source_runs=len(runs),
                  source_epochs=sum(len(t) for t, _ in runs),
                  source_blocks_16h=sum(len(t)//ab.BLOCK for t, _ in runs),
                  eligible_epochs=sum(max(0, len(t) - ab.HISTORY) for t, _ in runs),
                  eligible_blocks_16h=sum(max(0, len(t) - ab.HISTORY)//ab.BLOCK for t, _ in runs))
    models = {model: audit_model(runs, data.cap_matrix, model)
              for model in ("directed", "undirected")}
    links = [{"endpoints": [data.node_names[i], data.node_names[j]],
              "capacity_mbit_s": float(data.cap_matrix[i, j])}
             for i, j in zip(*np.nonzero(np.triu(data.cap_matrix)))]
    return dict(verdict=models["directed"]["verdict"], primary="directed", models=models,
                topology=dict(nodes=data.node_names, links=links),
                counts=counts, gaps=gaps, documented_outages_verified=True,
                source_end_exclusive=ab.iso(ab.CUTOFF), sha256=data.sha256,
                source_runs=[dict(start=ab.iso(t[0]), end_exclusive=ab.iso(t[-1]+900),
                                  epochs=len(t)) for t, _ in runs],
                rules=dict(
                    risk="Empirical RU CVaR, tau=0.05, epoch maximum over three 5-min peaks.",
                    scaling="Raw Mbit/s. Uniform positive demand scaling preserves relative gains.",
                    cuts="4094 outgoing directed cuts in both models.",
                    unsplittable="Additional feasibility bound only. Take the maximum of the "
                                 "fixed LP and largest individual OD rate divided by the largest "
                                 "installed capacity for each epoch before computing CVaR.",
                    paths="Simple paths within min hops + 2. Ties use hop count then node order.",
                    routing="chg16 starts at inverse-capacity OSPF, carries state across blocks, "
                            "resets after gaps and changes at most 16 ODs per epoch. "
                            "Unconstrained greedy restarts at inverse-capacity OSPF each epoch. "
                            "Mean and p95 also try largest-fraction LP rounding and retain "
                            "the lower forecast peak after descent.",
                    history="96 past epochs in the same run. Mean and p95 over 288 matrices.",
                    candidates="Minimize previous hour peak or peak on equal blend of previous "
                               "epoch with trailing p95. Select once on first half of complete blocks.",
                    inference="Paired one-sided percentile bootstrap. Daily blocks for all eligible "
                              "epochs, 16h blocks for held-forward. Recompute min proxy per draw.",
                    threshold=GATE, verdict="All-eligible fixed LP ceiling strictly above threshold. "
                    "The feasible gate separately requires gain above threshold and a positive "
                    "lower confidence limit on 0.85 P_best minus policy CVaR."),
                runtime_s=dict(load=load_seconds, total=perf_counter() - start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # SciPy passes this option through to HiGHS.
    ab.LP_OPTIONS["threads"] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        report = audit(args.data_dir)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for model, result in report["models"].items():
        print(model, result["verdict"], result["all_eligible"], result["feasible_forward"])
    print(report["counts"], report["runtime_s"])


if __name__ == "__main__":
    main()
