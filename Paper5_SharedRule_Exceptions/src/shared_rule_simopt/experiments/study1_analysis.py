"""Validate Study 1 summaries, project dry-run costs and analyze paired risks.

Only the four primary A cells need root ledgers. The profile uses the method
timers in the summaries, excluding tuning, process startup and ledger I/O.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction as Q
import json
from math import fsum, isclose, isfinite
from pathlib import Path

import numpy as np

from shared_rule_simopt.baselines.study1_baselines import _vector_plan, enumerate_fair
from shared_rule_simopt.discovery._bounds import upper_float
from shared_rule_simopt.experiments import study1_runner as runner
from shared_rule_simopt.experiments.study1_prereg import (
    BOOTSTRAP_NAMESPACE, CELL_DIGEST, DELTA, SeedChannel, generate_study1_cells,
)
from shared_rule_simopt.theory.certificates import exact_tilt_wald_risk, exact_v1_survivor_risk


TILT = "TwoStageGapTilt"
POOLED = "PooledPlusLocalOverride"
CONTEXTUAL = "ContextualRS"
ABLATIONS = (TILT, "TiltLevelsLinear", "V1LevelsExponential", runner.V1,
             "DirectBinaryMinimax", POOLED, CONTEXTUAL, "TunedCUSUM", "CleanOnly", "FitOnly")
GUARDS = ("CovariateGuardLocalizer", "RandomPartitionLocalizer",
          "SingletonPresenceSweep", "SingletonPresenceSweep-always")
FORCED = ("ForcedFitOnly", "ForcedInspection")
QUANTILES = (0.00625, 0.99375)
RARE_TAIL = Q(1, 20 * 4 * 4)


def _summaries(directory: Path) -> list[dict]:
    rows = []
    for cell in generate_study1_cells():
        path = directory / (cell["id"] + ".json")
        row = json.loads(path.read_bytes())
        expected = dict(cell=cell, status="complete", failures=0, matrix=CELL_DIGEST,
                        missing_solvers=[])
        for field, value in expected.items():
            if row.get(field) != value:
                raise ValueError(f"{path}: invalid {field}")
        mode = row.get("mode")
        if mode not in ("dry", "eval") or row.get("namespace") != runner.NAMESPACES[mode]:
            raise ValueError(f"{path}: invalid mode or namespace")
        if not row.get("method_commit"):
            raise ValueError(f"{path}: missing method_commit")
        if rows:
            for field in ("namespace", "method_commit", "hashes", "method_hashes"):
                if row.get(field) != rows[0].get(field):
                    raise ValueError(f"{path}: inconsistent {field}")
        n = row.get("roots")
        if type(n) is not int or n <= 0 or (mode == "eval" and n != cell["roots"]):
            raise ValueError(f"{path}: invalid root count")
        if mode == "dry" and rows and n != rows[0]["roots"]:
            raise ValueError(f"{path}: dry root override must be uniform")
        if not row.get("methods") or (cell["panel"] in "ABCDF" and CONTEXTUAL not in row["methods"]):
            raise ValueError(f"{path}: missing method results")
        rows.append(row)
    return rows


def _timing(row: dict, clock: str) -> float:
    times = [result["means"][clock] for result in row["methods"].values()]
    if any(not isfinite(t) or t < 0 for t in times):
        raise ValueError(f"Invalid {clock} in {row['cell']['id']}")
    return fsum(times)


def _profile(rows: list[dict], cores: int) -> dict:
    cells, panels = {}, defaultdict(list)
    contextual = []
    for row in rows:
        cell = row["cell"]
        key = cell["id"]
        cpu, wall = _timing(row, "cpu_seconds"), _timing(row, "wall_seconds")
        item = dict(panel=cell["panel"], roots=row["roots"], eval_roots=cell["roots"],
                    mean_cpu_seconds=cpu, mean_wall_seconds=wall,
                    projected_cpu_seconds=cpu * cell["roots"])
        method = row["methods"].get(CONTEXTUAL)
        if method:
            item["contextual_mean_cpu_seconds"] = method["means"]["cpu_seconds"]
            contextual.append((method, row["roots"]))
        cells[key] = item
        panels[cell["panel"]].append(item)

    by_panel = {}
    for panel, group in panels.items():
        n = sum(g["roots"] for g in group)
        by_panel[panel] = dict(
            cells=len(group), roots=n, eval_roots=sum(g["eval_roots"] for g in group),
            mean_cpu_seconds=fsum(g["mean_cpu_seconds"] * g["roots"] for g in group) / n,
            mean_wall_seconds=fsum(g["mean_wall_seconds"] * g["roots"] for g in group) / n,
            projected_cpu_seconds=fsum(g["projected_cpu_seconds"] for g in group),
        )
    means = [m["means"]["cpu_seconds"] for m, _ in contextual]
    root_mean = (fsum(m["means"]["cpu_seconds"] * n for m, n in contextual)
                 / sum(n for _, n in contextual))
    # Older summaries retain only cell averages. Distinguish the largest
    # average from the maximum over all individual observed roots.
    maxima = [m["max_cpu_seconds"] for m, _ in contextual if "max_cpu_seconds" in m]
    projected = {key: item["projected_cpu_seconds"] for key, item in cells.items()}
    slowest = sorted(projected, key=lambda key: (-projected[key], key))[:15]
    cpu_hours = fsum(projected.values()) / 3600
    return dict(
        cells=cells, panels=by_panel, cores=cores,
        contextual_rs=dict(mean_cpu_seconds=root_mean, mean_cell_cpu_seconds=fsum(means) / len(means),
                           max_cell_mean_cpu_seconds=max(means),
                           max_cpu_seconds=max(maxima) if len(maxima) == len(means) else None),
        slowest_15=[dict(id=key, **cells[key]) for key in slowest],
        projected_roots=sum(c["eval_roots"] for c in cells.values()),
        projected_cpu_hours=cpu_hours, projected_wall_hours=cpu_hours / cores,
    )


def _snake_order(profile: dict) -> dict:
    """Allocate successive rows of five in alternating directions, then flatten by shard."""
    times = {key: c["projected_cpu_seconds"] for key, c in profile["cells"].items()}
    buckets = [[] for _ in range(5)]
    for i, key in enumerate(sorted(times, key=lambda k: (-times[k], k))):
        row, column = divmod(i, len(buckets))
        buckets[column if row % 2 == 0 else -1 - column].append(key)
    return dict(cell_ids=[key for chunk in buckets for key in chunk],
                projected_cpu_seconds=times,
                bucket_totals=[fsum(times[k] for k in chunk) for chunk in buckets])


def _primary_roots(directory: Path, row: dict) -> dict:
    """Read complete paired observations once for both contrasts at this size."""
    key, n = row["cell"]["id"], row["roots"]
    data = {name: dict(risks=[], errors=0) for name in (TILT, POOLED, CONTEXTUAL)}
    with (directory / f"{key}.jsonl").open("rb") as stream:
        for index, line in enumerate(stream):
            record = json.loads(line)
            checksum = record.pop("checksum", None)
            if (index >= n or record.get("root_id") != index or record.get("cell_id") != key
                    or record.get("status") != "complete" or not line.endswith(b"\n")
                    or any(record.get(k) != row[k] for k in ("namespace", "method_commit", "run_id"))
                    or checksum != runner._digest(record)):
                raise ValueError(f"{key}: corrupt or incompatible ledger at root {index}")
            for name, values in data.items():
                method = record["methods"][name]
                risk = method["risk"]
                if method.get("status") != "complete" or not isfinite(risk) or risk < 0:
                    raise ValueError(f"{key}: invalid {name} at root {index}")
                values["risks"].append(risk)
                values["errors"] += int(method["mistakes"] > 0)
    for name, values in data.items():
        if len(values["risks"]) != n:
            raise ValueError(f"{key}: ledger root count differs from summary")
        mean = fsum(values["risks"]) / n
        if not isclose(mean, row["methods"][name]["means"]["risk"], rel_tol=1e-12):
            raise ValueError(f"{key}: {name} risk differs from summary")
        values["risks"] = np.asarray(values["risks"], dtype=float)
    return data


def _bootstrap(contrast: str, differences: list[np.ndarray], reps: int) -> list[float]:
    """Resample independent strata, retaining both methods on every sampled root."""
    rng = SeedChannel(BOOTSTRAP_NAMESPACE, contrast, 0).rng()
    samples = np.zeros(reps)
    for d in differences:
        # Bound temporary memory even for the 2,048-root evaluation strata.
        for start in range(0, reps, 256):
            batch = samples[start:start + 256]
            indices = rng.integers(len(d), size=(len(batch), len(d)))
            batch += 0.5 * d[indices].mean(axis=1)
    return np.quantile(samples, QUANTILES).tolist()


def _means(clean: np.ndarray, flip: np.ndarray) -> dict:
    a, b = fsum(clean) / len(clean), fsum(flip) / len(flip)
    return dict(clean=a, one_flip=b, mean=0.5 * (a + b), worst=max(a, b))


def _contrast(contrast: str, m: int, other: str, strata: list[dict], reps: int) -> dict:
    arms = {name: _means(*(s[name]["risks"] for s in strata)) for name in (TILT, other)}
    differences = [s[TILT]["risks"] - s[other]["risks"] for s in strata]
    interval = _bootstrap(contrast, differences, reps)
    events = []
    for label, data in zip(("clean", "one_flip"), strata, strict=True):
        for name in arms:
            n, k = len(data[name]["risks"]), data[name]["errors"]
            # The denominator is the number of independent roots. The first
            # bound covers any mistake, the second a specified unseen event.
            upper = runner._upper(k, n, RARE_TAIL)
            unseen = runner._upper(0, n, RARE_TAIL)
            events.append(dict(method=name, stratum=label, k=k, n=n, upper=upper,
                               coordinate_loss_upper=upper * m**2, vector_loss_upper=upper * m**3,
                               unseen_upper=unseen, unseen_coordinate_loss=unseen * m**2,
                               unseen_vector_loss=unseen * m**3))
    # Charge both arms in each equally weighted stratum for the sensitivity
    # check. A one-coordinate scenario is weaker than a full-vector bound.
    rare = dict(tail=str(RARE_TAIL), coordinate_loss=m**2, vector_loss=m**3, events=events)
    for case in ("coordinate", "vector"):
        allowance = 0.5 * fsum(e[f"unseen_{case}_loss"] for e in events)
        rare[case] = dict(allowance=allowance, adjusted_upper=interval[1] + allowance,
                          preserves_negative_sign=interval[1] + allowance < 0)
    return dict(M=m, x=m**3, method=TILT, comparator=other, arms=arms,
                **_means(*differences), ci=interval, rare_tail=rare)


def _contrasts(directory: Path, anchors: list[dict], reps: int) -> dict:
    results = {}
    for m in (64, 128):
        pair = sorted((row for row in anchors if row["cell"]["M"] == m),
                      key=lambda row: row["cell"]["flips"])
        strata = [_primary_roots(directory, row) for row in pair]
        for other in (POOLED, CONTEXTUAL):
            key = f"C{len(results) + 1}"
            results[key] = _contrast(key, m, other, strata, reps)
    return results


def _cell_info(row: dict) -> dict:
    """Keep the locked allocation distinct from the observed denominator n."""
    info = row["cell"].copy()
    info["eval_roots"] = info.pop("roots")
    info["n"] = row["roots"]
    return info


def _analytical_result(arm: dict) -> dict:
    return {key: arm[key] for key in (*runner.ANALYTICAL_FIELDS, "nonterminating_roots")}


def _analytical_arms(rows: list[dict]) -> list[dict]:
    """Verify the v1.1 amendment against the design, including for profiles."""
    results = []
    for row in rows:
        cell = row["cell"]
        expected = {runner.V1} if cell["panel"] == "D" and cell.get("noise") == "unequal" else set()
        declared = {name for name, arm in row["methods"].items()
                    if arm.get("status") == runner.ANALYTICAL_STATUS}
        if declared != expected:
            raise ValueError(f"{cell['id']}: unexpected analytical arm selection")
        for name in declared:
            arm = row["methods"][name]
            reference = runner._analytical_v1(None)
            reference["nonterminating_roots"] = row["roots"]
            details = _analytical_result(arm)
            if (runner._encode(details) != runner._encode(_analytical_result(reference))
                    or "risk" in arm["means"] or "blocks" in arm["means"]):
                raise ValueError(f"{cell['id']}: inconsistent analytical result for {name}")
            results.append(dict(cell_id=cell["id"], method=name, **details))
    return results


def _economic(row: dict, names=None) -> dict:
    methods = {}
    for name in names or row["methods"]:
        arm = row["methods"][name]
        if arm.get("status") == runner.ANALYTICAL_STATUS:
            methods[name] = _analytical_result(arm)
            continue
        means = arm["means"]
        methods[name] = {k: means[k] for k in (
            "risk", "sampling_cost", "terminal_loss", "blocks", "physical_observations", "mistakes",
        )}
        for key in ("false_changes", "misses"):
            if key in means:
                methods[name][key] = means[key]
        if name in FORCED:
            methods[name]["auxiliary"] = True
    return dict(**_cell_info(row), methods=methods)


def _anchor(row: dict) -> dict:
    result = _economic(row, ABLATIONS)
    m, flips = result["M"], result["flips"]
    for check in (exact_v1_survivor_risk, exact_tilt_wald_risk):
        value = check(m, DELTA, m**3, flips=flips)
        result[check.__name__] = dict(
            risk=value.risk, sampling_cost=float(value.sampling_cost),
            terminal_loss=float(value.terminal_loss), tail_bound=upper_float(value.tail_bound),
            risk_upper=upper_float(value.risk_upper),
        )
    return result


def _vector(row: dict) -> dict:
    cell, n = row["cell"], row["roots"]
    _, _, weight, lower = _vector_plan(cell["M"], Q(cell["price"]), Q(cell["error"]))
    methods = {}
    for fn in runner.VECTOR:
        arm = row["methods"][fn.__name__]
        cost, k = arm["means"]["cost"], arm["totals"]["family_error"]
        methods[fn.__name__] = dict(
            expected_cost=cost, cost_to_lower_bound=cost / lower,
            family_errors=k, family_error=k / n,
            family_error_ci95=[1 - runner._upper(n - k, n, Q(1, 40)),
                               runner._upper(k, n, Q(1, 40))],
        )
    return dict(**_cell_info(row), lp_lower_bound=lower, dual_weight=float(weight), methods=methods)


def _guard(row: dict) -> dict:
    result = _economic(row, (runner.V1, *GUARDS))
    for name in GUARDS:
        arm = row["methods"][name]
        counts, statuses = arm["totals"], arm["guard_statuses"]
        if sum(statuses.values()) != row["roots"]:
            raise ValueError(f"{result['id']}: incomplete guard statuses for {name}")
        result["methods"][name].update(
            guard_statuses=statuses, accepted_mistakes=counts["accepted_mistake"],
            cap_breaches=counts["cap_breach"], outside_discoveries=counts["outside"],
            fallback_blocks=counts["fallback_blocks"],
            mean_fallback_blocks=counts["fallback_blocks"] / row["roots"],
        )
    return result


def _screen(row: dict) -> dict:
    cell, n = row["cell"], row["roots"]
    test = cell["test"]
    counts = row["methods"][test]["totals"]
    if counts["denominator"] != n:
        raise ValueError(f"{cell['id']}: FWER denominator must equal the number of roots")
    k = counts["primary_fwer"]
    upper = runner._upper(k, n, Q(1, 80))
    result = dict(**_cell_info(row), k=k, rate=k / n, upper=upper,
                  screen_pass=upper <= 0.06 if n == 8192 else None)
    if test == "fair":
        exact = enumerate_fair()
        if exact != Q(3, 128):
            raise ArithmeticError("Seven-sign fair enumeration failed")
        result["exact"] = str(exact)
    if test == "clip":
        result["diagnostics"] = {key: counts[key] for key in
                                 ("invalid_uncorrected", "moment_corrected")}
    return result


def _panels(rows: list[dict], anchors: list[dict]) -> dict:
    panels = {p: {"cells": []} for p in "ABCDEFG"}
    panels["A"]["anchors"] = [_anchor(row) for row in anchors]
    panels["D"]["boundary"] = []
    for row in rows:
        cell = row["cell"]
        panel = cell["panel"]
        if panel == "E":
            item = _vector(row)
        elif panel == "F":
            item = _guard(row)
        elif panel == "G":
            item = _screen(row)
        else:
            item = _economic(row)
            if panel == "C":
                item["correlation"] = {"pair28": 0.5, "pair52": 0, "pair76": -0.5}.get(cell["noise"])
            if panel == "D":
                item["stress"] = ("boundary" if cell["y"] in ("63/64", "65/64")
                                  else "excess_flips" if cell["flips"] > 1 else cell["noise"])
            if panel in "AD" and cell["M"] == 64 and cell["y"] in ("63/64", "1", "65/64"):
                fork = _economic(row, FORCED)
                fork["auxiliary"] = True
                fork["inspection_minus_fit"] = (fork["methods"]["ForcedInspection"]["risk"]
                                                 - fork["methods"]["ForcedFitOnly"]["risk"])
                panels["D"]["boundary"].append(fork)
        panels[panel]["cells"].append(item)
    panels["D"]["boundary"].sort(key=lambda item: (Q(item["y"]), item["flips"]))
    return panels


def analyze(input_dir: Path, *, profile_only: bool = False, bootstrap_reps: int = 20_000,
            cores: int = 30) -> dict:
    """Read a complete dry or evaluation campaign without changing its files."""
    if cores < 1 or bootstrap_reps < 1:
        raise ValueError("Require positive core and bootstrap replicate counts")
    rows = _summaries(input_dir)
    first = rows[0]
    report = dict(
        mode=first["mode"], namespace=first["namespace"], method_commit=first["method_commit"],
        matrix=CELL_DIGEST, cell_count=len(rows), roots=sum(row["roots"] for row in rows),
        failures=0, minimum_ties=sum(row["minimum_ties"] for row in rows),
        analytical_nonterminating_arms=_analytical_arms(rows),
        branch_counts=runner.verify_branch_counts(), profile=_profile(rows, cores),
    )
    if not profile_only:
        anchors = [row for row in rows if row["cell"]["panel"] == "A"
                   and Q(row["cell"]["x"]) == row["cell"]["M"]**3]
        report.update(
            bootstrap=dict(namespace=BOOTSTRAP_NAMESPACE, reps=bootstrap_reps, confidence=0.9875,
                           quantiles=QUANTILES, adjustment="Bonferroni"),
            contrasts=_contrasts(input_dir, anchors, bootstrap_reps),
            panels=_panels(rows, anchors),
        )
    return report


def _markdown(report: dict) -> str:
    p = report["profile"]
    c = p["contextual_rs"]
    branches = report["branch_counts"]
    peak = c["max_cpu_seconds"]
    peak_text = (f"The slowest individual root took {peak:.6g} CPU seconds."
                 if peak is not None else "Individual peak times are unavailable.")
    lines = [
        f"# Study 1 {report['mode']} report", "",
        f"{report['cell_count']} cells, {report['roots']:,} roots, {report['minimum_ties']:,} "
        f"tied minima and {report['failures']} failures. "
        f"Namespace `{report['namespace']}` and commit `{report['method_commit']}`.",
        "",
        f"Frozen v1 declines, fits and sweeps are {branches['A']} in A and {branches['B']} in B. "
        f"Panel F has {branches['F'][0]} admissions and {branches['F'][1]} bypasses.",
        "",
    ]

    def table(headers, rows):
        def line(parts):
            return "| " + " | ".join(f"{v:.6g}" if isinstance(v, float) else str(v)
                                     for v in parts) + " |"

        lines.extend((line(headers), line(["---"] * len(headers))))
        lines.extend(line(row) for row in rows)
        lines.append("")

    analytical = report["analytical_nonterminating_arms"]
    lines.extend([
        "## Analytical non-termination (`analytical_nonterminating_arms`)", "",
        "Under amendment v1.1 the fixed linear bet has negative log drift in both directions "
        "on weak coordinates. A positive probability of never stopping gives **infinite expected "
        "risk**. Each listed root received the status `analytically_nonterminating` for v1 "
        "without executing its path. The other eleven arms ran normally.", "",
    ])
    table(["Cell", "Method", "Analytical roots", "Expected risk", "Nominal gap", "Minimum gap"],
          ((a["cell_id"], a["method"], a["nonterminating_roots"], a["analytical_expected_risk"],
            a["delta_nominal"], a["delta_true_min"]) for a in analytical))
    # Both cells have the same certificate, verified in _analytical_arms.
    cert = analytical[0]["drift_certificate"]
    table(["Quantity at the minimum gap", "Lower bound", "Upper bound"],
          [("Critical gap", *cert["delta_crit"]), ("Plus log drift", *cert["log_drift_plus"]),
           ("Minus log drift", *cert["log_drift_minus"])])
    lines.extend([
        "## Evaluation projection", "",
        f"At {p['projected_roots']:,} roots the method timers project "
        f"**{p['projected_cpu_hours']:.3f} CPU hours** and "
        f"**{p['projected_wall_hours']:.3f} hours on {p['cores']} cores** under ideal scaling. "
        "The projection excludes tuning, startup and ledger I/O.", "",
        f"ContextualRS averages {c['mean_cpu_seconds']:.6g} CPU seconds per root across cells. "
        f"The largest cell mean is {c['max_cell_mean_cpu_seconds']:.6g} seconds. {peak_text}",
        "",
    ])
    table(["Panel", "Cells", "Roots", "CPU s/root", "Wall s/root", "Projected CPU h"],
          ((key, item["cells"], item["roots"], item["mean_cpu_seconds"],
            item["mean_wall_seconds"], item["projected_cpu_seconds"] / 3600)
           for key, item in p["panels"].items()))
    lines.extend(["### Slowest 15 projected cells", ""])
    table(["Cell", "Panel", "CPU s/root", "Evaluation roots", "Projected CPU h"],
          ((a["id"], a["panel"], a["mean_cpu_seconds"], a["eval_roots"],
            a["projected_cpu_seconds"] / 3600) for a in p["slowest_15"]))
    if "panels" not in report:
        return "\n".join(lines)

    panels = report["panels"]
    lines.extend(["## Primary paired differences", ""])
    if report["mode"] == "dry":
        lines.extend(["Dry results are for validation only.", ""])
    lines.extend([
        f"TwoStageGapTilt minus each comparator, with {report['bootstrap']['reps']:,} "
        "stratified paired replicates and two-sided Bonferroni 98.75% intervals. "
        "Clean and one-flip strata have equal weight.", "",
    ])
    table(["ID", "M", "Comparator", "Clean", "One flip", "Worse", "Mean", "Lower", "Upper"],
          ((key, r["M"], r["comparator"], r["clean"], r["one_flip"], r["worst"],
            r["mean"], *r["ci"]) for key, r in report["contrasts"].items()))
    lines.extend(["### Rare errors", "",
                  "Each arm and stratum uses a one-sided Clopper–Pearson tail of 1/320. "
                  "For a specified error with zero observations, the sensitivity adds the "
                  "allowances for both arms and averages across strata. The scenarios charge "
                  "x/M or x per unseen event. Treat intervals as descriptive when rare events "
                  "are undersampled.", ""])
    table(["ID", "Unseen probability bound", "Upper with x/M", "Upper with x"],
          ((key, r["rare_tail"]["events"][0]["unseen_upper"],
            r["rare_tail"]["coordinate"]["adjusted_upper"],
            r["rare_tail"]["vector"]["adjusted_upper"])
           for key, r in report["contrasts"].items()))
    anchors = panels["A"]["anchors"]
    lines.extend(["## Panel A anchors at x = M³", ""])
    table(["M", "Flips", "v1 mean", "v1 survivor", "v1 residual bound", "Tilt mean", "Tilt Wald"],
          ((a["M"], a["flips"], a["methods"][runner.V1]["risk"],
            a["exact_v1_survivor_risk"]["risk"], a["exact_v1_survivor_risk"]["tail_bound"],
            a["methods"][TILT]["risk"], a["exact_tilt_wald_risk"]["risk"]) for a in anchors))
    lines.extend(["### Mean risk by method", ""])
    table(["Method", *(f"{a['M']} / {a['flips']} flip" for a in anchors)],
          ((name, *(a["methods"][name]["risk"] for a in anchors)) for name in ABLATIONS))
    lines.extend(["## Panel B tilted risk by library", "",
                  "Each pair of columns shows clean and r-flip means at the indicated y.", ""])
    libraries = defaultdict(dict)
    for a in panels["B"]["cells"]:
        key = a["M"], a["K"], a["geometry"], a["r"]
        libraries[key][a["y"], a["flips"]] = a["methods"][TILT]["risk"]
    table(["M", "K", "Geometry", "r", "¼ clean", "¼ flipped", "1 clean", "1 flipped",
           "4 clean", "4 flipped"],
          ((*key, *(values[y, k] for y in ("1/4", "1", "4") for k in (0, key[3])))
           for key, values in libraries.items()))
    lines.extend(["## Panel C tilted costs and risk", ""])
    table(["Noise", "Correlation", "x", "Flips", "Blocks", "Physical observations", "Risk"],
          ((a["noise"], a["correlation"] if a["correlation"] is not None else "—",
            a["x"], a["flips"], arm["blocks"], arm["physical_observations"], arm["risk"])
           for a in panels["C"]["cells"] for arm in [a["methods"][TILT]]))
    lines.extend(["## Panel D auxiliary boundary comparisons", ""])
    table(["Cell", "y", "Flips", "Forced fit", "Forced inspection", "Difference"],
          ((a["id"], a["y"], a["flips"], *(a["methods"][name]["risk"] for name in FORCED),
            a["inspection_minus_fit"]) for a in panels["D"]["boundary"]))
    lines.extend(["### Stress controls", ""])
    table(["Cell", "Stress", "x", "Flips", "v1 risk", "Tilt risk"],
          ((a["id"], a["stress"], a["x"], a["flips"],
            "inf (analytical)" if v1.get("status") == runner.ANALYTICAL_STATUS else v1["risk"],
            a["methods"][TILT]["risk"]) for a in panels["D"]["cells"] if a["stress"] != "boundary"
           for v1 in [a["methods"][runner.V1]]))
    lines.extend(["## Panel E vector menu choice", ""])
    table(["Price", "Target", "Expected cost", "Cost / LP bound", "Errors / roots", "95% lower", "95% upper"],
          ((a["price"], a["error"], arm["expected_cost"], arm["cost_to_lower_bound"],
            f"{arm['family_errors']}/{a['n']}", *arm["family_error_ci95"])
           for a in panels["E"]["cells"] for arm in [a["methods"]["panel_e_menu_choice"]]))
    lines.extend(["## Panel F paid diagnostics", ""])
    guards = panels["F"]["cells"]
    table(["Method", "Mean blocks", "Accepted mistakes", "Cap breaches", "Outside", "Fallback blocks"],
          ((name, fsum(a["methods"][name]["blocks"] for a in guards) / len(guards),
            *(sum(a["methods"][name][field] for a in guards) if name in GUARDS else "—"
              for field in ("accepted_mistakes", "cap_breaches", "outside_discoveries", "fallback_blocks")))
           for name in (runner.V1, *GUARDS)))
    screens = panels["G"]["cells"]
    lines.extend(["## Panel G lifetime error", ""])
    table(["Test", "k / n", "Rate", "Upper (tail 1/80)", "Screen at 8,192 roots"],
          ((s["test"], f"{s['k']}/{s['n']}", s["rate"], s["upper"],
            {None: "Pending", True: "Pass", False: "Fail"}[s["screen_pass"]]) for s in screens))
    clip = screens[-1]["diagnostics"]
    lines.append(f"Fair enumeration gives {screens[0]['exact']}. The invalid uncorrected clip "
                 f"crossed in {clip['invalid_uncorrected']} roots and the moment correction "
                 f"in {clip['moment_corrected']}. Both are diagnostic counts only.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--order-out", type=Path)
    parser.add_argument("--bootstrap-reps", type=int, default=20_000)
    parser.add_argument("--cores", type=int, default=30)
    args = parser.parse_args(argv)
    try:
        report = analyze(args.input_dir, profile_only=args.profile_only,
                         bootstrap_reps=args.bootstrap_reps, cores=args.cores)
        for path in (args.output_json, args.output_md, args.order_out):
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
        runner._save(args.output_json, report)
        if args.order_out:
            runner._save(args.order_out, _snake_order(report["profile"]))
        if args.output_md:
            args.output_md.write_text(_markdown(report), encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
