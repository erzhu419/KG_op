"""Descriptive, paired inference. One independent block contributes one loss per cell."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from math import sqrt
from typing import Iterable

import numpy as np
from scipy.stats import binomtest, t

from .benchmarks import MEAN_MODELS
from .shards import encode, validate
from .theory import affinity_error_bounds, theorem1, theorem2


@lru_cache(maxsize=128)
def _critical(n: int) -> tuple[float, float]:
    return tuple(t.ppf([0.975, 0.95], n - 1))


def interval(values: Iterable[float]) -> dict:
    sample = np.asarray(list(values), float)
    n = len(sample)
    mean = float(sample.mean())
    result = dict(mean=mean, ci95=None, ucb95=None)
    if n > 1:
        two, one = _critical(n)
        se = sample.std(ddof=1) / sqrt(n)
        result.update(ci95=[mean - two * se, mean + two * se], ucb95=mean + one * se)
    return result


def _comparisons(loss: dict[str, np.ndarray], margin: float, *, all_pairs: bool = False) -> dict:
    candidates = loss if all_pairs else ("GammaEB", "Protected", "dct_decay", "raw_oak_depnorm")
    results = {}
    for method in candidates:
        if method not in loss:
            continue
        paired = {}
        for ref in sorted(loss):
            if ref == method:
                continue
            delta = loss[method] - loss[ref]
            info = interval(delta)
            ucb = interval(delta - margin * loss[ref])["ucb95"] if margin else info["ucb95"]
            info.update(p95=float(np.quantile(delta, 0.95)), harm_ucb95=ucb,
                        noninferior=None if ucb is None else bool(ucb < 0))
            paired[ref] = info
        results[method] = paired
    return results


def _theorem1(rows: list[dict]) -> dict:
    cell = rows[0]["cell"]
    tau = int(cell["polarity"] == "signed")
    ref = theorem1(cell["n_s"], cell["r_s"], cell["b"], tau)
    data = [row["theorem1"] for row in rows]
    valid = all(all(abs(row[k] - v) < 1e-12 for k, v in ref.items()) for row in data)
    errors = sum(1 - r["recovered"] for r in data)
    ci = binomtest(errors, len(data)).proportion_ci()
    return dict(**ref, analytic_ok=valid, recovery=1 - errors / len(data),
                supplemental_affinity=affinity_error_bounds(cell["n_s"], ref["t"], ref["rho"], tau),
                statistic_recovery=float(np.mean([r["statistic_recovered"] for r in data])),
                screen_recall=float(np.mean([r["screened"] for r in data])),
                error_ci95=[ci.low, ci.high],
                compatible=bool(ci.high >= ref["error_lower"] and ci.low <= ref["error_upper"]))


def _theorem3(rows: list[dict], method: str) -> dict:
    data = [row["protected"][method] for row in rows]
    kl = np.array([d["kl"] for d in data])
    bounds = np.array([d["bounds"] for d in data])
    # First average over independent blocks, then minimize over fixed experts.
    gaps = kl[:, None] - bounds
    limiting = int(np.argmax(gaps.mean(axis=0)))
    # Simultaneous intervals remain valid after selecting the largest mean gap.
    n, count = gaps.shape
    means = gaps.mean(axis=0)
    gap = dict(mean=float(means.max()), ci95=None, ucb95=None)
    if n > 1:
        se = gaps.std(axis=0, ddof=1) / sqrt(n)
        two, one = t.ppf([1 - .025 / count, 1 - .05 / count], n - 1)
        gap.update(ci95=[(means - two * se).max(), (means + two * se).max()],
                   ucb95=(means + one * se).max())
    max_mgf = max(d["max_mgf"] for d in data)
    max_curvature = max(d["max_curvature"] for d in data)
    return dict(mean_kl=float(kl.mean()), oracle=float(bounds.mean(axis=0).min()),
                gap=gap, expert=limiting,
                max_mgf=max_mgf, max_curvature=max_curvature,
                analytic_ok=max_mgf <= 1 + 1e-12 and max_curvature <= 1e-12,
                empirical_ok=bool(gaps.mean(axis=0).max() <= 0))


def _theorem2(cell: dict, pairs: dict[int, dict]) -> dict:
    worlds = list(pairs.values())
    if any(set(w) != {"plus", "minus"} or w["plus"]["archive_hash"] != w["minus"]["archive_hash"]
           for w in worlds):
        raise ValueError("unpaired sign worlds or mismatched source archive")
    first = worlds[0]["plus"]
    info = {}
    for key in ("contrast", "raw"):
        ref = theorem2(cell["N"], cell["r"], cell["b"], raw=key == "raw")
        records = [v["theorem2"][key] for w in worlds for v in w.values()]
        valid = all(all(abs(row[k] - value) < 1e-12 for k, value in ref.items()) for row in records)
        mistakes = sum(row["mistake"] for row in records)
        ci = binomtest(mistakes, len(records)).proportion_ci()
        info[key] = dict(**ref, analytic_ok=valid, observed_error=mistakes / len(records),
                         error_ci95=[ci.low, ci.high], compatible=bool(ci.low <= ref["error"] <= ci.high))
    for metric, key in (("mse", "risks"), ("mse_clipped", "risks_clipped")):
        risk = {}
        for method in first[metric]:
            label = "raw" if method in ("JointRaw", "BayesRaw") else "contrast"
            lower = info[label]["lower"]
            losses = [interval(w[world][metric][method] for w in worlds)
                      for world in ("plus", "minus")]
            total = sum(sqrt(v["mean"]) for v in losses)
            # Two one-sided 97.5% limits yield a conservative joint 95% upper limit.
            upper = sum(sqrt(v["ci95"][1]) for v in losses) if len(worlds) > 1 else None
            risk[method] = dict(experiment=label, joint_rmse=total, gap=total - lower,
                                upper95=upper, flag=None if upper is None else bool(upper < lower))
        info[key] = risk
    return dict(cell=cell, blocks=len(worlds), archive_match=True, **info)


def summarize(shards: Iterable[dict], margin: float = 0.) -> dict:
    """Never treat replications, evaluation sites, worlds or budget cells as blocks."""
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("harm margin must be a nonnegative fraction of reference MSE")
    groups = defaultdict(list)
    worlds = defaultdict(lambda: defaultdict(dict))
    seen, mode = set(), set()
    maxima = {}
    for shard in shards:
        validate(shard)
        experiment, block = shard["experiment"], shard["block"]
        if (experiment, block) in seen:
            raise ValueError("duplicate experiment and block")
        seen.add((experiment, block))
        mode.add(shard["smoke"])
        for row in shard["rows"]:
            cell = row["cell"]
            groups[experiment, encode(cell)].append(row)
            if "theorem2" in row:
                key = tuple(sorted((k, v) for k, v in cell.items() if k != "world"))
                worlds[key][block][cell["world"]] = row
                by_r = maxima.setdefault(str(cell["r"]), {})
                for k, v in row["quadrature"].items():
                    by_r[k] = max(v, by_r.get(k, 0.))
    if len(mode) != 1:
        raise ValueError("supply either smoke or full shards, in a nonempty directory")
    cells = []
    for (experiment, _), rows in sorted(groups.items()):
        first = rows[0]
        info = dict(experiment=experiment, cell=first["cell"], blocks=len(rows))
        for metric in ("mse", "mse_clipped"):
            loss = {m: np.array([row[metric][m] for row in rows]) for m in first[metric]}
            info["r" + metric] = {m: sqrt(v.mean()) for m, v in loss.items()}
            info["paired_" + metric] = _comparisons(
                loss, margin, all_pairs=experiment == "allocation_sqrt2b")
        if "theorem1" in first:
            info["theorem1"] = _theorem1(rows)
        if "protected" in first:
            info["theorem3"] = {m: _theorem3(rows, m) for m in first["protected"]}
            info["q"] = np.mean([row["q"] for row in rows], axis=0).tolist()
        if "screen_recall" in first:
            for key in ("screen_recall", "screen_ranks"):
                info[key] = {k: np.mean([row[key][k] for row in rows], axis=0).tolist()
                             for k in ("main", "pair")}
        if "regret" in first:
            info["regret"] = {}
            for mean in MEAN_MODELS:
                costs = {m: np.array([row["regret"][m][mean] for row in rows])
                         for m in first["regret"]}
                info["regret"][mean] = dict(mean={k: float(v.mean()) for k, v in costs.items()},
                                            paired=_comparisons(costs, margin))
        cells.append(info)
    return dict(shards=len(seen), smoke=mode.pop(), harm_fraction=margin, cells=cells,
                theorem2=[_theorem2(dict(k), v) for k, v in sorted(worlds.items())],
                max_quadrature_error=maxima)


def _paired_table(label: str, scores: dict, comparisons: dict) -> list[str]:
    lines = []
    for method, references in comparisons.items():
        for ref, diff in references.items():
            ci = diff["ci95"]
            interval_text = f"[{ci[0]:.4g}, {ci[1]:.4g}]" if ci else "—"
            upper = f"{diff['harm_ucb95']:.4g}" if ci else "—"
            lines.append(f"| {label} | {method} | {scores[method]:.4g} | {ref} | {scores[ref]:.4g} "
                         f"| {diff['mean']:.4g} {interval_text} | {upper} |")
    return lines


def report(summary: dict) -> str:
    kind = "smoke" if summary["smoke"] else "full"
    lines = [f"# Phase 0 · {kind}", "",
             f"{summary['shards']} experiment shards. Each interval uses independent blocks.",
             "Paired differences subtract the reference loss. Intervals are pointwise.",
             f"The one-sided harm contrast allows {summary['harm_fraction']:.1%} of reference loss.",
             "One block gives no t interval. These diagnostics do not establish a safety guarantee.",
             "", "## Theorem diagnostics", ""]
    if any("theorem1" in g for g in summary["cells"]):
        lines.extend([
            "T1 gives a positive lower bound only for J < log(1770/2) and an upper bound",
            "below one only for J > 128 log(1769). These ranges are disjoint.",
            "The supplemental affinity interval bounds uniform-prior MAP error separately.",
            "The weak random-sign optimum maximizes the leading coefficient as b approaches zero.",
            "",
        ])
    for group in summary["cells"]:
        if "theorem1" in group:
            ref, c = group["theorem1"], group["cell"]
            affinity = ref["supplemental_affinity"]
            optimum = (f" r_star_weak_random_sign={ref['r_star_weak_random_sign']:.3f}"
                       if "r_star_weak_random_sign" in ref else "")
            lines.append(f"- T1 {c['polarity']} B={c['B']} r={c['r_s']} b={c['b']} "
                         f"J={ref['J']:.4g} weak coefficient={ref['weak_information']:.5g}{optimum} "
                         f"recovery={ref['recovery']:.3f} "
                         f"error bounds=[{ref['error_lower']:.4g}, {ref['error_upper']:.4g}] "
                         f"compatible={ref['compatible']} "
                         f"supplemental affinity=[{affinity['lower']:.4g}, {affinity['upper']:.5g}]")
    for info in summary["theorem2"]:
        c = info["cell"]
        alerts = [f"{k}/{m}" for k in ("risks", "risks_clipped")
                  for m, check in info[k].items() if check["flag"]]
        status = str(alerts) if info["blocks"] > 1 else "insufficient blocks"
        lines.append(f"- T2 N={c['N']} r={c['r']} b={c['b']} "
                     f"contrast bound={info['contrast']['lower']:.5g} raw bound={info['raw']['lower']:.5g} "
                     f"contrast sign error={info['contrast']['error']:.5g} "
                     f"FixedZeroBaseline joint RMSE={info['risks']['FixedZeroBaseline']['joint_rmse']:.5g} "
                     f"flags={status}")
    seq = [v for g in summary["cells"] for v in g.get("theorem3", {}).values()]
    if seq:
        lines += [f"- T3 maximum conditional MGF {max(v['max_mgf'] for v in seq):.10g}, "
                  f"largest empirical expected KL gap {max(v['gap']['mean'] for v in seq):.5g}.",
                  "- Protected fresh-site scores use prefix averages. T3 concerns expected sequential KL."]
    if summary["max_quadrature_error"]:
        for r, errors in summary["max_quadrature_error"].items():
            lines.append(f"- At r={r}, maximum absolute log evidence gap {errors['log_Z']:.6g} "
                         f"and mode to mean gap {errors['mean']:.6g}.")
    lines.extend(["", "## Paired losses on fresh sites", "",
                  "mse uses forecasts as delivered. mse_clipped applies the same range to every method.",
                  "The two RMSE columns take square roots after averaging block losses."])
    for group in summary["cells"]:
        name = group["experiment"] + " " + ", ".join(f"{k}={v}" for k, v in group["cell"].items())
        lines.extend(["", f"### {name} ({group['blocks']} blocks)", ""])
        if "screen_recall" in group:
            recall = group["screen_recall"]
            lines.extend([f"Mean support recall was {recall['main']:.3f} for mains "
                          f"and {recall['pair']:.3f} for pairs.", ""])
        lines.extend(["| Loss | Method | RMSE | Reference | Ref. RMSE | Δ MSE [95% CI] | Harm UCB |",
                      "|---|---|---:|---|---:|---:|---:|"])
        for metric in ("mse", "mse_clipped"):
            lines.extend(_paired_table(metric, group["r" + metric], group["paired_" + metric]))

    if any("regret" in g for g in summary["cells"]):
        lines.extend(["", "## Gaussian 95% VaR regret", "",
                      "fitted_full_d is the primary ridge mean. All methods share each mean fit."])
        for group in summary["cells"]:
            if "regret" in group:
                cell = group["cell"]
                lines.extend(["", f"### {cell['kind']} at fraction {cell['rho']}", "",
                              "| Mean model | Method | Regret | Reference | Ref. regret | Δ regret [95% CI] | Harm UCB |",
                              "|---|---|---:|---|---:|---:|---:|"])
                for mean in MEAN_MODELS:
                    value = group["regret"][mean]
                    lines.extend(_paired_table(mean, value["mean"], value["paired"]))
    return "\n".join(lines)
