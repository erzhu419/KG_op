"""Descriptive, paired inference. One independent block contributes one loss per cell."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from math import sqrt
from typing import Iterable

import numpy as np
from scipy.stats import binomtest, t

from .shards import encode
from .theory import theorem1, theorem2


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


def _comparisons(loss: dict[str, np.ndarray], margin: float) -> dict:
    candidates = ("GammaEB", "Protected", "DecodedGamma", "dct_decay")
    references = ("TargetOnlyOAK", "Signed1SlopeGamma", "Signed2SlopeGamma",
                  "GlobalWarmCold", "GlobalProtected", "SKIMFA_Gamma",
                  "LogVarGaussian_OAK", "BasisGammaRidge", "PooledConstBaseline",
                  "DSP_Het_Gamma", "raw_oak", "dct_flat", "dct_permuted")
    results = {}
    for method in candidates:
        if method not in loss:
            continue
        paired = {}
        for ref in references:
            if ref not in loss:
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
    risk = {}
    for method in first["mse"]:
        label = "raw" if method in ("JointRaw", "BayesRaw") else "contrast"
        lower = info[label]["lower"]
        losses = [interval(w[world]["mse"][method] for w in worlds) for world in ("plus", "minus")]
        total = sum(sqrt(v["mean"]) for v in losses)
        # Two one-sided 97.5% limits yield a conservative joint 95% upper limit.
        upper = sum(sqrt(v["ci95"][1]) for v in losses) if len(worlds) > 1 else None
        risk[method] = dict(experiment=label, joint_rmse=total, gap=total - lower,
                            upper95=upper, flag=None if upper is None else bool(upper < lower))
    return dict(cell=cell, blocks=len(worlds), archive_match=True, risks=risk, **info)


def summarize(shards: Iterable[dict], margin: float = 0.) -> dict:
    """Never treat replications, evaluation sites, worlds or budget cells as blocks."""
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("harm margin must be a nonnegative fraction of reference MSE")
    groups = defaultdict(list)
    worlds = defaultdict(lambda: defaultdict(dict))
    seen, mode = set(), set()
    maxima = {}
    for shard in shards:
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
        loss = {name: np.array([row["mse"][name] for row in rows]) for name in first["mse"]}
        info = dict(experiment=experiment, cell=first["cell"], blocks=len(rows),
                    rmse={k: sqrt(v.mean()) for k, v in loss.items()},
                    paired_mse=_comparisons(loss, margin))
        if "theorem1" in first:
            info["theorem1"] = _theorem1(rows)
        if "protected" in first:
            info["theorem3"] = {m: _theorem3(rows, m) for m in first["protected"]}
            info["q"] = np.mean([row["q"] for row in rows], axis=0).tolist()
        if "regret" in first:
            info["regret"] = {}
            for mean in ("fitted", "oracle"):
                costs = {m: np.array([row["regret"][m][mean] for row in rows]) for m in loss}
                info["regret"][mean] = dict(mean={k: float(v.mean()) for k, v in costs.items()},
                                            paired=_comparisons(costs, margin))
        cells.append(info)
    return dict(shards=len(seen), smoke=mode.pop(), harm_fraction=margin, cells=cells,
                theorem2=[_theorem2(dict(k), v) for k, v in sorted(worlds.items())],
                max_quadrature_error=maxima)


def report(summary: dict) -> str:
    kind = "smoke" if summary["smoke"] else "full"
    lines = [f"# Phase 0 · {kind}", "",
             f"{summary['shards']} experiment shards. Each interval uses independent blocks.",
             "Paired differences subtract the reference MSE. Intervals are pointwise.",
             f"The one-sided harm contrast allows {summary['harm_fraction']:.1%} of reference MSE.",
             "One block gives no t interval. These diagnostics do not establish a safety guarantee.", "",
             "| Experiment and cell | Blocks | Method | RMSE | Reference | Δ MSE [95% CI] | Harm UCB |",
             "|---|---:|---|---:|---|---:|---:|"]
    for group in summary["cells"]:
        name = group["experiment"] + " " + ", ".join(f"{k}={v}" for k, v in group["cell"].items())
        for method, refs in group["paired_mse"].items():
            for ref, diff in refs.items():
                if ref not in ("TargetOnlyOAK", "GlobalWarmCold", "Signed2SlopeGamma", "dct_flat"):
                    continue
                ci = diff["ci95"]
                text = f"[{ci[0]:.4g}, {ci[1]:.4g}]" if ci else "—"
                upper = f"{diff['harm_ucb95']:.4g}" if ci else "—"
                lines.append(f"| {name} | {group['blocks']} | {method} | {group['rmse'][method]:.4g} "
                             f"| {ref} | {diff['mean']:.4g} {text} | {upper} |")
    lines.extend(["", "## Theorem diagnostics", ""])
    for group in summary["cells"]:
        if "theorem1" in group:
            ref, c = group["theorem1"], group["cell"]
            lines.append(f"- T1 {c['polarity']} B={c['B']} r={c['r_s']} b={c['b']} "
                         f"J={ref['J']:.4g} recovery={ref['recovery']:.3f} "
                         f"r*={ref['r_star']:.3f} compatible={ref['compatible']}")
    for info in summary["theorem2"]:
        c = info["cell"]
        alerts = [m for m, check in info["risks"].items() if check["flag"]]
        status = str(alerts) if info["blocks"] > 1 else "insufficient blocks"
        lines.append(f"- T2 N={c['N']} r={c['r']} b={c['b']} "
                     f"contrast bound={info['contrast']['lower']:.5g} raw bound={info['raw']['lower']:.5g} "
                     f"contrast sign error={info['contrast']['error']:.5g} flags={status}")
    seq = [v for g in summary["cells"] for v in g.get("theorem3", {}).values()]
    if seq:
        lines += [f"- T3 maximum conditional MGF {max(v['max_mgf'] for v in seq):.10g}, "
                  f"largest empirical expected KL gap {max(v['gap']['mean'] for v in seq):.5g}.",
                  "- Protected fresh-site scores use prefix averages. T3 concerns expected sequential KL."]
    if summary["max_quadrature_error"]:
        for r, errors in summary["max_quadrature_error"].items():
            lines.append(f"- At r={r}, maximum absolute log evidence gap {errors['log_Z']:.6g} "
                         f"and mode to mean gap {errors['mean']:.6g}.")
    if any("regret" in g for g in summary["cells"]):
        lines.extend(["", "## Gaussian 95% VaR regret", "",
                      "| Contamination | Fraction | Method | Fitted mean | Oracle mean |",
                      "|---|---:|---|---:|---:|"])
        for g in summary["cells"]:
            if "regret" in g:
                for m in ("GammaEB", "Protected", "TargetOnlyOAK", "Signed2SlopeGamma"):
                    value = g["regret"]
                    lines.append(f"| {g['cell']['kind']} | {g['cell']['rho']} | {m} | "
                                 f"{value['fitted']['mean'][m]:.4g} | {value['oracle']['mean'][m]:.4g} |")
    return "\n".join(lines)
