"""Summarize checksummed dev shards with class and DAG-component clustering."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy.optimize import brentq
from scipy.stats import nct, t

from metaprior_mmlib.categorical_transfer import METHODS
from metaprior_mmlib.controls import HORIZONS, PENALTIES, amortized_budget, lock_penalties
from metaprior_mmlib.dev_gate import INVARIANT, REGIMES, SOURCE_DEPTHS, atomic_write, read_shard
from metaprior_mmlib.manifest import DEFAULT_OUT, MODES, dev_templates, guard

CONTROLS = ("FullBudgetCold", "DirectSAA", "DirectAdaptiveRace", "QuantileRegression",
            "DirectESRegression", "NominalSchedule")
N_CONFIRM = 78
JOINT_TARGET = 1 - .2/17
BOOTSTRAPS = 10000


def _validate(shards):
    if not shards:
        raise ValueError("no *.dev.json shards found")
    first = shards[0]
    config = {key: first[key] for key in ("mode", "smoke", "seed", "producer",
                                          "penalties", "tuning")}
    if first["mode"] not in MODES or first["penalties"] != lock_penalties([first["tuning"]["losses"]]):
        raise ValueError("invalid mode or penalty lock")
    if first["smoke"]:
        budgets, regimes, rs, rt = (256,), (0,), (16,), (8,)
    else:
        budgets, regimes, rs = tuple(INVARIANT), range(len(REGIMES)), SOURCE_DEPTHS
        rt = (4,) if first["mode"] == "fast_gate" else (2, 4, 8)
    depths = {f"Depth_{s}_{r}" for s in rs for r in rt}
    policies = {*CONTROLS, *METHODS, *depths, "Primary", "KnownScale", "IncrementalCold",
                "TimedPrimary", "TimedRace", "OracleMomentDiagnostic", "PrecedenceCP",
                "BalancedDesign", *(f"Race_H{h}" for h in HORIZONS)}
    seen = set()
    for row in shards:
        guard(row)
        if row["filename"] in seen:
            raise ValueError("duplicate template in dev summaries")
        seen.add(row["filename"])
        if any(row[key] != v for key, v in config.items()):
            raise ValueError("incompatible runs or penalty locks")
        cells = [(d["bs"], d["regime"]) for d in row["decisions"]]
        if (sorted(cells) != sorted((b, r) for b in budgets for r in regimes)
                or any(set(d["policies"]) != policies for d in row["decisions"])
                or set(row["archives"]) != {f"{b}_{s}" for b in budgets for s in rs}):
            raise ValueError(f"incomplete or unexpected design in {row['filename']}")
    return config, budgets, regimes, sorted(policies)


def _stats(units):
    x = np.array(list(units.values()))
    n, mean = len(x), float(x.mean())
    sd = float(x.std(ddof=1)) if n >= 2 else None
    upper = mean + t.ppf(.95, n-1)*sd/math.sqrt(n) if n >= 2 else None
    return dict(n=n, mean=mean, sd=sd, upper_95=upper, values=units)


def _aggregate(shards, name, *, bs=None, regime=None, rival_bs=None):
    """Pool the relevant cells within each template before averaging siblings."""
    rows = [[d["policies"][name] if rival_bs is None else d["share_contrasts"][str(rival_bs)]
             for d in shard["decisions"]
             if (bs is None or d["bs"] == bs) and (regime is None or d["regime"] == regime)]
            for shard in shards]
    fields = ["conservative", "ordinary"]
    if rival_bs is None:
        fields.extend(["cvar", "calls", "congestion"])
    if all("unrefined_cvar" in p for group in rows for p in group):
        fields.extend(["unrefined_cvar", "score"])
    classes, component = defaultdict(list), {}
    for shard, group in zip(shards, rows):
        cid = shard["class_id"]
        classes[cid].append(np.mean([[p[k] for k in fields] for p in group], axis=0))
        component[cid] = shard["dag_component_id"]
    means = {cid: np.mean(v, axis=0) for cid, v in classes.items()}
    clusters = defaultdict(list)
    for cid, v in means.items():
        clusters[component[cid]].append(v)
    by_component = {c: np.mean(v, axis=0) for c, v in clusters.items()}
    result = dict(zip(fields[2:], np.mean(list(means.values()), axis=0)[2:].tolist()))
    if rival_bs is None:
        result["fallbacks"] = sum(p["fallback"] for group in rows for p in group)
    if "unrefined_cvar" in result:
        result["ranking_gain"] = result["unrefined_cvar"] - result["cvar"]
    for unit, values in (("class", means), ("component", by_component)):
        result[unit] = {key: _stats({str(i): float(v[j]) for i, v in sorted(values.items())})
                        for j, key in enumerate(fields[:2])}
    return result


def _project(distance):
    # P(upper limit < margin) under a Gaussian class model with fixed effect
    # (margin - true difference) / class SD. Saturate numerical extremes.
    nc = np.clip(math.sqrt(N_CONFIRM)*distance, -100, 100)
    return float(nct.sf(t.ppf(.95, N_CONFIRM-1), N_CONFIRM-1, nc))


def _gates(policies, by_regime, best, complete):
    conditions = ([(f"Depth_{s}_4", 0., None) for s in SOURCE_DEPTHS]
                  + [("KnownScale", 0., None), (best, 0., None)]
                  + [(name, -.010, None) for name in (*CONTROLS, "TimedRace")]
                  + [("DirectAdaptiveRace", .005, r) for r in (1, 2)]
                  + [("IncrementalCold", 0., None)])
    single, joint = [brentq(lambda x: _project(x) - target, 0, 2)
                     for target in (.8, JOINT_TARGET)]
    rows = []
    for i, (name, margin, regime) in enumerate(conditions, 1):
        source = policies if regime is None else by_regime.get(str(regime), {})
        data = source.get(name)
        row = dict(id=i, policy=name, regime=regime, margin=margin, available=data is not None,
                   point_pass=None, upper_pass=None, p=None, holm=None, bootstrap_upper_95=None,
                   power=None, sigma_class=None)
        rows.append(row)
        if data is None:
            continue
        row.update({k: data[k] for k in ("class", "component")})
        stat = data["class"]["conservative"]
        n, sigma = stat["n"], stat["sd"]
        row.update(sigma_class=sigma, point_pass=stat["mean"] < margin)
        if n < 2:
            continue
        row["upper_pass"] = bool(stat["upper_95"] < margin)
        values = np.array(list(stat["values"].values()))
        # Same class resamples for every condition, preserving pairing.
        boot = np.random.default_rng(419).choice(values, size=(BOOTSTRAPS, n)).mean(axis=1)
        row["bootstrap_upper_95"] = float(np.quantile(boot, .95))
        if not sigma:
            continue
        gap = margin - stat["mean"]
        row["p"] = float(t.cdf(-math.sqrt(n)*gap/sigma, n-1))
        row["power"] = dict(alternative=margin-.010, at_alternative=_project(.010/sigma),
                            at_dev_mean=_project(gap/sigma), distance_80=single*sigma,
                            distance_joint_80=joint*sigma)
    # Retain the full 17-test family even if a degenerate comparison lacks a p-value.
    adjusted = 0.
    for rank, row in enumerate(sorted(rows, key=lambda r: r["p"] if r["p"] is not None else 1.)):
        if row["p"] is not None:
            adjusted = max(adjusted, min(1., (17-rank)*row["p"]))
            row["holm"] = adjusted
    projection = dict(confirm_classes=N_CONFIRM, standardized_80=single,
                      standardized_joint_80=joint, marginal_joint_target=JOINT_TARGET,
                      max_sd_80=.010/single, max_sd_joint_80=.010/joint)
    for key in ("at_alternative", "at_dev_mean"):
        bound = None
        if all(r["power"] for r in rows):
            bound = max(0., 1 - sum(1-r["power"][key] for r in rows))
        projection["joint_lower_" + key] = bound
    family = dict(all_points=all(r["point_pass"] for r in rows) if complete else None,
                  all_uppers=all(r["upper_pass"] for r in rows) if complete else None)
    return rows, projection, family


def _diagnostics(shards):
    alias = [s["aliasing"] for s in shards]
    diagnostics = {k: float(np.mean([a[k] for a in alias])) for k in alias[0]}
    diagnostics["max_canonical_correlation"] = max(a["max_canonical_correlation"] for a in alias)
    archives = {}
    for key in sorted(shards[0]["archives"], key=lambda s: tuple(map(int, s.split("_")))):
        data = [s["archives"][key] for s in shards]
        counts = {k: sum(d[k] for d in data) for k in ("feasible_rectangles", "estimable_rectangles",
                                                       "reversing_rectangles", "common_to_all",
                                                       "reversing_all")}
        total, est = counts["feasible_rectangles"], counts["estimable_rectangles"]
        archives[key] = dict(**counts, fraction_estimable=est/total if total else None,
                             fraction_reversing=counts["reversing_rectangles"]/est if est else None,
                             fraction_estimable_all=counts["common_to_all"]/total if total else None,
                             fraction_reversing_all=(counts["reversing_all"]/counts["common_to_all"]
                                                     if counts["common_to_all"] else None),
                             mean_source_rank=float(np.mean([d["source_ranks"] for d in data])))
    return diagnostics, archives


def _timing(decisions, shards):
    primary = [d["policies"]["TimedPrimary"]["elapsed_seconds"] for d in decisions]
    return dict(decisions=len(decisions), wall_p95_ms=math.ceil(1000*np.quantile(primary, .95)),
                mean_cap_ms=float(np.mean([d["wall_cap_ms"] for d in decisions])),
                preprocessing_seconds=float(np.mean([s["preprocessing_seconds"] for s in shards])),
                mean_seconds={name: float(np.mean([d["policies"][name]["elapsed_seconds"]
                                                   for d in decisions]))
                              for name in ("TimedPrimary", "TimedRace")})


def _congestion(decisions, names):
    """Descriptive only. Group by congestion of the chosen action within regime."""
    results = {}
    for regime in sorted({d["regime"] for d in decisions}):
        selected = [d["policies"] for d in decisions if d["regime"] == regime]
        threshold = float(np.median([r["Primary"]["congestion"] for r in selected]))
        table = {}
        for name in names:
            scored = [r[name] for r in selected if "score" in r[name]]
            if scored:
                table[name] = {}
                for high, key in ((False, "low"), (True, "high")):
                    group = [p for p in scored if (p["congestion"] > threshold) == high]
                    table[name][key] = dict(n=len(group), score=(
                        float(np.mean([p["score"] for p in group])) if group else None))
        results[str(regime)] = dict(threshold=threshold, policies=table)
    return results


def summarize(shards):
    config, budgets, regimes, names = _validate(shards)
    decisions = [d for s in shards for d in s["decisions"]]
    classes = len({s["class_id"] for s in shards})
    components = len({s["dag_component_id"] for s in shards})
    complete = (not config["smoke"] and len(shards) == len(dev_templates())
                and config["tuning"]["templates"] == len(shards)
                and config["tuning"]["classes"] == classes)
    policies = {name: _aggregate(shards, name) for name in names}
    by_budget = {str(b): {name: _aggregate(shards, name, bs=b) for name in names} for b in budgets}
    shares = {f"{b} − {r}": _aggregate(shards, "Primary", bs=b, rival_bs=r)
              for b in budgets for r in budgets if b < r}
    by_regime = {str(r): {name: _aggregate(shards, name, regime=r) for name in names}
                 for r in regimes}
    best = min((k for k in names if k.startswith("Depth_")),
               key=lambda k: (policies[k]["cvar"], *map(int, k.split("_")[1:])))
    gates, power, family = _gates(policies, by_regime, best, complete)
    horizons = {}
    for h in HORIZONS:
        key = f"Race_H{h}"
        horizons[str(h)] = dict(pooled=policies[key],
                                by_budget={str(b): dict(**by_budget[str(b)][key],
                                                        budget=amortized_budget(b, h))
                                           for b in budgets})
    break_even = {}
    for b, table in [("pooled", policies), *by_budget.items()]:
        break_even[b] = next((str(h) for h in HORIZONS
                              if table[f"Race_H{h}"]["class"]["conservative"]["mean"] <= 0), None)
    aliasing, archives = _diagnostics(shards)
    return dict(**config, templates=len(shards), classes=classes, components=components,
                complete_dev=complete, best_constant=best, gates=gates, power=power, family=family,
                policies=policies, by_budget=by_budget, by_regime=by_regime, share_contrasts=shares,
                horizons=horizons, break_even=break_even, aliasing=aliasing, archives=archives,
                timing=_timing(decisions, shards), congestion=_congestion(decisions, names))


def _format(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render(s):
    lines = ["# MMLIB100 development results", "",
             f"Mode `{s['mode']}` with {s['templates']}/150 templates, {s['classes']}/30 classes "
             f"and {s['components']}/8 DAG components. Seed {s['seed']}.", ""]

    def table(headings, rows):
        lines.extend(["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)])
        for row in rows:
            lines.append("| " + " | ".join(map(_format, row)) + " |")
        lines.append("")

    if s["smoke"]:
        lines.append("**Smoke test only.** The 64-site pool uses target depth 8 for transfer "
                     "and depth 56 for the full-budget controls, with 64 paths per truth panel. "
                     "This reduced design supports no inference.")
    elif not s["complete_dev"]:
        lines.append("**Partial development run.** All available estimates are provisional.")
    else:
        point = "clear" if s["family"]["all_points"] else "fail to clear"
        upper = "clear" if s["family"]["all_uppers"] else "fail to clear"
        lines.append(f"The development point checks {point} the joint gate. "
                     f"The upper limits {upper} the joint gate.")
    lines.extend(["", "## Development penalty locks", ""])
    tuning, locked = s["tuning"], s["penalties"]
    lines.extend([f"The lock uses {tuning['templates']} templates across {tuning['classes']} "
                  "classes. Equal validation losses favor the larger penalty.", ""])
    loss = tuning["losses"]
    table(["Penalty", "Mean MSE", "Quantile pinball", "ES squared error", "Selected for"],
          [(p, loss["mean"][i], loss["quantile"][i],
            loss["es"][PENALTIES.index(locked["quantile"])][i],
            ", ".join(k for k, v in locked.items() if v == p)) for i, p in enumerate(PENALTIES)])
    lines.extend(["## Seventeen development checks", "",
                  "Differences are primary minus comparator in units of each template's minimum "
                  "nominal duration. Check 14 uses the timed primary. Negative favors transfer. "
                  "Each template averages its applicable regimes and source budgets equally. "
                  "Classes average siblings, and DAG components average their member classes. "
                  "The main analysis weights classes equally. Component estimates weight components equally.",
                  "", f"Check 7 uses {s['best_constant']}, selected by class-average final CVaR "
                  "with smaller source then target depth breaking ties. The fast grid only tests "
                  "target depth four. The full grid tests depths two, four and eight.",
                  "", f"U is the one-sided 95% Student upper limit on conservative differences. "
                  f"Boot U uses {BOOTSTRAPS:,} class bootstrap resamples. Holm adjusts the 17 "
                  "individual one-sided tests. The conjunction requires every class U below its margin. "
                  "Development checks are exploratory. Dashes indicate unavailable quantities.", ""])
    checks = []
    for r in s["gates"]:
        label = r["policy"] + (f" (regime {r['regime']})" if r["regime"] is not None else "")
        row = [r["id"], label, r["margin"]]
        for unit in ("class", "component"):
            if r["available"]:
                c, o = r[unit]["conservative"], r[unit]["ordinary"]
                row.extend((c["mean"], o["mean"], c["sd"], c["upper_95"]))
            else:
                row.extend([None]*4)
        checks.append(row + [r["bootstrap_upper_95"], r["holm"], r["upper_pass"]])
    table(["ID", "Comparator", "Margin", "Class Δ", "Ordinary", "Class SD", "U",
           "DAG Δ", "Ordinary", "DAG SD", "DAG U", "Boot U", "Holm p", "U passes"], checks)

    p = s["power"]
    lines.extend(["## Projected power for 78 held-out classes", "",
                  "A one-sided .05 noncentral t calculation assumes independent Gaussian class "
                  "differences with the development SD. The planning alternative places the true "
                  "difference .010 below each margin, one extra day on a 100-day project. "
                  "This is a sensitivity assumption. The development mean is a separate extrapolation.",
                  "", f"Single and sufficient joint 80% power require standardized distances "
                  f"{p['standardized_80']:.4f} and {p['standardized_joint_80']:.4f} below each "
                  f"margin. The latter targets marginal power {JOINT_TARGET:.5f} by the union bound. "
                  f"At the planning alternative the respective maximum class SDs are "
                  f"{p['max_sd_80']:.5f} and {p['max_sd_joint_80']:.5f}.",
                  "", "The joint power lower bounds are "
                  f"{_format(p['joint_lower_at_alternative'])} at the planning alternatives and "
                  f"{_format(p['joint_lower_at_dev_mean'])} at the development means.", ""])
    table(["ID", "Alternative", "Power there", "Power at dev mean", "Gap for 80%", "Gap for joint 80%"],
          [[r["id"]] + [(r["power"] or {}).get(k) for k in
                       ("alternative", "at_alternative", "at_dev_mean", "distance_80", "distance_joint_80")]
           for r in s["gates"]])

    lines.extend(["## Policies and finalist ranking", "",
                  "Calls are per decision. Zero-call schedules leave all 4,096 paths unused. "
                  "The oracle uses hidden truth only for diagnosis. A positive ranking gain means "
                  "fresh paired finalist ranking reduced CVaR relative to the unrefined choice.", ""])
    table(["Policy", "Calls", "CVaR", "Unrefined CVaR", "Gain", "Class Δ", "Ordinary",
           "DAG Δ", "Ordinary", "Fallbacks"],
          [(name, v["calls"], v["cvar"], v.get("unrefined_cvar"), v.get("ranking_gain"),
            v["class"]["conservative"]["mean"], v["class"]["ordinary"]["mean"],
            v["component"]["conservative"]["mean"], v["component"]["ordinary"]["mean"],
            v["fallbacks"]) for name, v in s["policies"].items()])
    timing = s["timing"]
    lines.extend(["## Wall-time diagnostic", "",
                  f"Common preprocessing averaged {timing['preprocessing_seconds']:.3f} s per "
                  f"template. Each of the {timing['decisions']} races received the warmed primary's "
                  f"time rounded up to milliseconds, averaging {timing['mean_cap_ms']:.2f} ms. "
                  f"The rounded 95th percentile "
                  f"of measured primary times was {timing['wall_p95_ms']} ms.", "",
                  "## Reuse and delayed-menu access", "",
                  "The infinite horizon charges only the target budget, covering both a sunk "
                  "archive and delayed menu access. Break-even is the first tested horizon "
                  "with nonpositive class-average conservative difference. Results can be nonmonotone.", ""])
    table(["Source budget", "H", "Race budget", "Calls", "Class Δ", "Ordinary", "DAG Δ"],
          [(b, h, v["budget"], v["calls"], v["class"]["conservative"]["mean"],
            v["class"]["ordinary"]["mean"], v["component"]["conservative"]["mean"])
           for h, group in s["horizons"].items() for b, v in group["by_budget"].items()])
    table(["Source budget", "First break-even H"], list(s["break_even"].items()))
    lines.extend(["## Aliasing and sign reversals", "",
                  "Design values average templates except for the maximum canonical correlation. "
                  "Smoke uses a subset of active groups for canonical correlations.", ""])
    table(["Design quantity", "Value"], list(s["aliasing"].items()))
    lines.extend(["Rectangle counts pool templates. Two or more source tasks must observe all four "
                  "corners to estimate a contrast. Reversals are conditional on estimability.", ""])
    table(["Budget_depth", "Mean rank", "Feasible", "Estimable", "Reversing",
           "Estimable in all 12", "Reversing among these"],
          [(k, a["mean_source_rank"], a["feasible_rectangles"], a["fraction_estimable"],
            a["fraction_reversing"], a["fraction_estimable_all"], a["fraction_reversing_all"])
           for k, a in s["archives"].items()])
    lines.extend(["## Depth and regime diagnostics", "",
                  "Depth labels give source and target replication counts. Each Δ compares "
                  "the primary to that depth within the indicated source budget.", ""])
    depths = [k for k in s["policies"] if k.startswith("Depth_")]
    table(["Source budget", "Primary CVaR", *depths],
          [[b, group["Primary"]["cvar"]] + [group[k]["class"]["conservative"]["mean"] for k in depths]
           for b, group in s["by_budget"].items()])
    if s["share_contrasts"]:
        lines.extend(["The next contrasts compare primary decisions at two archive budgets "
                      "in the same regime. Negative values favor the smaller archive.", ""])
        table(["Source budgets", "Class Δ", "Ordinary", "DAG Δ", "Ordinary"],
              [(k, v["class"]["conservative"]["mean"], v["class"]["ordinary"]["mean"],
                v["component"]["conservative"]["mean"], v["component"]["ordinary"]["mean"])
               for k, v in s["share_contrasts"].items()])
    lines.extend(["The fitted score is measured at the unrefined first choice. Congestion is the "
                  "selected schedule's nominal duration minus its precedence length, divided by D. "
                  "The descriptive low group includes the regime median of primary congestion.", ""])
    table(["Regime", "(ζ, p)", "Primary CVaR", "Median congestion", "Low score", "High score"],
          [(r, REGIMES[int(r)], s["by_regime"][r]["Primary"]["cvar"], group["threshold"],
            group["policies"]["Primary"]["low"]["score"], group["policies"]["Primary"]["high"]["score"])
           for r, group in s["congestion"].items()])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    out = parser.parse_args().out_dir
    summary = summarize([read_shard(path) for path in sorted(out.glob("*.dev.json"))])
    report = render(summary)
    atomic_write(out / "mmlib_dev_summary.json", json.dumps(summary, indent=2, allow_nan=False))
    atomic_write(out / "mmlib_dev_report.md", report)
    print(f"Wrote development summary for {summary['templates']} templates to {out}")


if __name__ == "__main__":
    main()
