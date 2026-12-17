#!/usr/bin/env python3
"""Rebuild the manuscript figures from the archived reports and finite calculations.

Use --archive-root or PAPER5_ARCHIVE_ROOT for a relocated archive. The three
directory options can also point to individually relocated report directories.
No simulation, resampling, or tuning is performed. The table generator uses
figure_data() to record the same unrounded numbers in verify_numbers.json.
"""
import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
OUTPUT = PAPER / "figures"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PAPER.parent / "src"))
from shared_rule_simopt.theory import certificates as theory  # noqa: E402

GAP = Fraction(1, 5)
PORTFOLIOS = {"B": "Buffer", "E": "Expedite", "P": "Priority"}
TRANSFER = "BestDevRule"
FIT = "FitOnly"
INSPECT_TRANSFER = "BestDevRule-Inspect-VA"
INSPECT_FIT = "SharedRule-Inspect-VA"
METHODS = {
    "Transfer + VA": INSPECT_TRANSFER,
    "Refit + VA": INSPECT_FIT,
    "Contextual R&S": "ContextualRS-DES",
    "Pooled Override": "PooledPlusLocalOverride-DES",
    "Local VA": "DirectLocal-VA",
    "Local Betting": "DirectLocal-Betting",
}
PRICES = {
    "total": "Normalized cost",
    "all_in": "Normalized + controller CPU",
    "measured_cpu": "Fixed-policy measured CPU repricing",
}


class ArchiveParser(argparse.ArgumentParser):
    def parse_args(self, *args, **kwargs):
        opts = super().parse_args(*args, **kwargs)
        root = opts.archive_root.expanduser()
        for key, folder in (
            ("study1_dir", "study1_prod_1712dd6c/eval_summary"),
            ("dev_dir", "study2_dev_17f64152"),
            ("confirm_dir", "study2_confirm_17f64152"),
        ):
            path = (getattr(opts, key) or root / folder).expanduser()
            if not path.is_dir():
                self.error(f"Missing report directory {path}. Set --{key.replace('_', '-')}.")
            setattr(opts, key, path)
        return opts


def archive_parser(description):
    sibling = PAPER.parents[2] / "paper5-archive"
    default = sibling if sibling.is_dir() else Path.home() / ".local/state/kg-op/paper5-archive"
    parser = ArchiveParser(description=description,
                           formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--archive-root", type=Path, help="Paper 5 archive",
                        default=os.environ.get("PAPER5_ARCHIVE_ROOT", default))
    parser.add_argument("--study1-dir", type=Path, help="Study 1 eval_summary directory")
    parser.add_argument("--dev-dir", type=Path, help="Study 2 development directory")
    parser.add_argument("--confirm-dir", type=Path, help="Study 2 confirmation directory")
    return parser


def check_equal(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-7):
        raise ValueError(f"{label} mismatch: {actual} vs {expected}")


def theorem_two(m, x, cap):
    kappa = theory.binary_kl(GAP) / GAP**2
    return x / m * np.maximum(0, 0.5 * np.exp(-kappa * cap / m) - cap / x)


def study_one(report):
    """Retain conditional risks in [clean, one flip] order throughout."""
    rows = report["panels"]["A"]["anchors"]
    anchors = {(r["M"], r["flips"]): r for r in rows}
    sizes = sorted({m for m, _ in anchors})
    if len(rows) != len(anchors) or set(anchors) != {(m, f) for m in sizes for f in range(2)}:
        raise ValueError("Each Study 1 anchor must have one clean and one one-flip record")
    benchmarks, empirical = {}, {}
    for m in sizes:
        pair = [anchors[m, f] for f in range(2)]
        x = m**3
        if any(int(r["x"]) != x or r["noise"] != "binary" or r["geometry"] != "opposite"
               or r["r"] != 1 for r in pair):
            raise ValueError("Unexpected binary anchor design")
        cert = theory.finite_certificate(m)
        local = theory.direct_binary_minimax_certificate(m, GAP, x)
        protected = theory.gap_tilt_certificate(m, GAP, x)
        tilt = [theory.exact_tilt_wald_risk(m, GAP, x, flips=f).risk for f in range(2)]
        pooled = [theory.exact_pooled_override_binary_risk(m, flips=f).risk for f in range(2)]
        # The archived survivor recursion encloses the linear risk. Check both
        # endpoints because the untruncated infinite sum is not a point value.
        linear = [r["exact_v1_survivor_risk"]["risk"] for r in pair]
        upper = [r["exact_v1_survivor_risk"]["risk_upper"] for r in pair]
        for f, row in enumerate(pair):
            check_equal(tilt[f], row["exact_tilt_wald_risk"]["risk"], "Wald risk")
            check_equal(protected.n_fit, row["methods"]["FitOnly"]["blocks"], "Fit length")
            if not 0 <= upper[f] - linear[f] < 1e-8 or round(upper[f], 3) != round(linear[f], 3):
                raise ValueError("Insufficient precision for the linear inspector")
        check_equal(theorem_two(m, x, cert.cap), cert.one_flip_lower, "Theorem 2")
        benchmarks[str(m)] = {
            "x": x, "delta": float(GAP), "cap": cert.cap,
            "theorem_two": cert.one_flip_lower,
            "corollary": float(theory.sharper_adaptation_lower_bound(m, GAP, x, cert.cap)),
            "local": local.v_loc, "uniform": protected.upper_bound,
            "fit_blocks": protected.n_fit, "tilt": tilt, "linear": linear,
            "linear_upper": upper, "pooled": pooled,
            "pooled_average": sum(pooled) / len(pooled),
            "tilt_average": sum(tilt) / len(tilt),
        }
        empirical[str(m)] = {
            label: [r["methods"][method]["risk"] for r in pair]
            for label, method in (("tilt", "TwoStageGapTilt"), ("linear", "TwoStageExceptionSolver-v1"),
                                  ("tuned", "PooledPlusLocalOverride"), ("contextual", "ContextualRS"))
        }
        risks = dict(empirical[str(m)], wald=tilt, pooled_fixed=pooled)
        benchmarks[str(m)]["risk_ratios"] = {
            name: [value / local.v_loc for value in values] for name, values in risks.items()
        }
    short = theory.exact_tilt_short_fit_m16()
    # The shortened-fit corollary fixes integer exit barriers at upper 9 and lower 21.
    short_fit = {"blocks": short[0].n_fit, "tilt": [r.risk for r in short],
                 "false_change_bound": float(16 * ((1 - GAP) / (1 + GAP))**21)}
    comparisons = [p < t for row in benchmarks.values() for p, t in zip(row["pooled"], row["tilt"])]
    return {"theory": benchmarks, "short_fit": short_fit, "study1": empirical,
            "conditional_pooled_wins": sum(comparisons), "conditional_comparisons": len(comparisons)}


def development(audit, primary):
    """Site is the sampling unit. Maximize over direction before aggregating."""
    if len(audit["sites"]) != audit["n_sites"] or primary["batch_size"] != 4:
        raise ValueError("Development audit and primary design disagree")
    result = {}
    for code in PORTFOLIOS:
        sites = [s for s in audit["sites"] if s["intervention"] == code]
        summary = audit["summary"][code]
        if (len(sites) != summary["eligible"] or len({s["network"] for s in sites}) != len(sites)
                or any(s["sd_D"] <= 0 for s in sites)):
            raise ValueError(f"Invalid support data for {code}")
        ratios = {kind: [s[f"w_{kind}_over_sd"] for s in sites] for kind in ("orig", "tight")}
        med = {k: float(np.median(v)) for k, v in ratios.items()}
        reduction = 100 * (1 - med["tight"] / med["orig"])
        check_equal(reduction, summary["median_reduction_pct"], "Support reduction")
        power = {}
        for h in sorted(sites[0]["power_ceilings_b4"], key=int):
            ceilings = [s["power_ceilings_b4"][h] for s in sites]
            maxima = [max(c["tight_minus"], c["tight_plus"]) for c in ceilings]
            power[h] = {"median": float(np.median(maxima)),
                        "p90": float(np.percentile(maxima, 90)), "max": max(maxima)}
        result[code] = {"sites": len(sites), "support": ratios, "median": med,
                        "reduction_pct": reduction, "power": power}
    return result


def interaction(report, scenario):
    result = {}
    for code in PORTFOLIOS:
        cell, = [r for r in report["cells"].values()
                 if r["scenario"] == dict(scenario, intervention=code)]
        methods = cell["methods"]
        t, f, ti, fi = (methods[m]["mean_total_cost"]
                        for m in (TRANSFER, FIT, INSPECT_TRANSFER, INSPECT_FIT))
        before, after = f - t, fi - ti
        row = {"before": before, "after": after, "J": after - before,
               "after_nominal": methods[INSPECT_TRANSFER]["nominal_VA_minus_method_ci"]}
        if code == scenario["intervention"]:
            # In this cell all certified decisions equal fit only, including
            # payments. The archived descriptive contrast is therefore F - T.
            same_fit = report["descriptive"]["Certified"]["FitOnly"]
            if (cell["certified_equals_fit_only_roots"] != cell["roots"] or
                    same_fit["roots_with_disagreement"] or any(same_fit["d"])):
                raise ValueError("Cannot identify the fit-only confidence interval")
            contrast = report["descriptive"]["Certified"][TRANSFER]
            matched = report["primary"]["contrasts"]["BestDevRule+VA"]
            row["marginal_level"] = matched["simultaneous_level"]
            for tag, item in (("before", contrast), ("after", matched)):
                check_equal(row[tag], item["delta_hat"], tag)
                row[tag + "_nominal"] = item["nominal_ci"]
                row[tag + "_bonferroni"] = item["simultaneous_ci"]
        if before < 0:
            row["absorbed_pct"] = 100 * (1 - after / before)
        result[code] = row
    return result


def pricing(report, cell):
    """Use the action orientation and unrounded confirmation estimates."""
    methods = cell["methods"]
    base = methods[TRANSFER]["mean_operating_cost"]
    check_equal(base, methods["AlwaysChange"]["mean_operating_cost"], "Transfer orientation")
    raw = {k: a for k, a in report["adjudications"].items()
           if k.endswith("|B|1") and a["mean_D"] < 0}
    material = {k: a for k, a in raw.items() if a["mean_Z"] > 0}
    actions = methods[INSPECT_TRANSFER]["patch_accounting"]["patches_by_root"]
    if len(actions) != cell["roots"] or any(set(v) != material.keys() for v in actions.values()):
        raise ValueError("Material sites differ from inspected transfer patches")
    ceiling = cell["F"] * math.fsum(-a["mean_D"] for a in material.values())
    opportunity = cell["F"] * math.fsum(-a["mean_D"] for a in raw.values())
    check_equal(ceiling, base - methods[INSPECT_TRANSFER]["mean_operating_cost"], "Material ceiling")
    costs = {}
    for label, name in METHODS.items():
        arm = methods[name]
        gross = base - arm["mean_operating_cost"]
        check_equal(gross, base - arm["mean_total_cost"] + arm["mean_paid_cost"], label)
        differences = {k: methods[INSPECT_FIT][f"mean_{k}_cost"] - arm[f"mean_{k}_cost"]
                       for k in PRICES}
        # At most the material ceiling can come from the material sites.
        lower = max(0.0, gross - ceiling) if name != INSPECT_TRANSFER else 0.0
        costs[label] = {"gross": gross, "paid": arm["mean_paid_cost"], "differences": differences,
                        "submaterial_lower": lower, "submaterial_fraction_lower": lower / (opportunity - ceiling)}
    return {"raw_sites": sorted(raw), "material_sites": sorted(material),
            "material_ceiling": ceiling, "raw_opportunity": opportunity,
            "submaterial_opportunity": opportunity - ceiling, "methods": costs}


def figure_data(args):
    def read(directory, filename):
        return json.loads((directory / filename).read_bytes())

    study1 = read(args.study1_dir, "study1_eval_report.json")
    dev = read(args.dev_dir, "study2_dev_freeze_manifest.json")
    audit = read(args.dev_dir, "study2_dev_power_audit_17f64152.json")
    confirm = read(args.confirm_dir, "study2_confirm_report.json")
    if (dev["dev_freeze_digest"] != confirm["dev_freeze_digest"] or
            not dev["commit_sha"] == audit["commit_sha"] == confirm["commit_sha"]):
        raise ValueError("Study 2 reports do not match the development freeze")
    primary = confirm["cells"][dev["primary_cell"]]
    scenario = primary["scenario"]
    return {**study_one(study1), "scenario": scenario,
            "development": development(audit, scenario),
            "interaction": interaction(confirm, scenario), "pricing": pricing(confirm, primary)}


INK, SLATE, GREY = "#1c2936", "#465565", "#c5ccd3"
BLUE, TEAL, ORANGE, PLUM = "#0069a5", "#007d63", "#bd4c00", "#865480"
COLORS = (BLUE, ORANGE, TEAL)
HATCHES = ("", "////", "..")
FS = 9
# Mathtext scales first-level subscripts by 0.7. Keep even those above 8.5 pt.
SUBSCRIPT_BASE = 12.25


def style(plt):
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
        "font.serif": ["Tinos", "Liberation Serif", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": FS, "text.color": INK,
        "axes.labelcolor": INK, "axes.labelsize": 10, "axes.labelpad": 5,
        "axes.titlesize": 11, "axes.titlepad": 8, "axes.titleweight": "bold",
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.edgecolor": SLATE, "axes.linewidth": 0.7, "axes.axisbelow": True,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "hatch.linewidth": 0.55,
        "grid.color": "#d9dfe4", "grid.linewidth": 0.5,
        "legend.frameon": False, "legend.fontsize": FS, "legend.handletextpad": 0.55,
        "legend.borderaxespad": 0, "legend.columnspacing": 1.25, "legend.labelspacing": 0.55,
        "savefig.facecolor": "white", "savefig.bbox": None,
    })


def save(fig, stem, title):
    from matplotlib.text import Text
    # Keep the requested print width. Tight bounding boxes rescale type when
    # placed at a fixed width and can conceal off-page annotations.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in fig.findobj(Text):
        if item.get_visible() and item.get_text() and item.get_in_layout():
            box = item.get_window_extent(renderer)
            if box.width and box.height and not (fig.bbox.contains(*box.p0) and fig.bbox.contains(*box.p1)):
                raise ValueError(f"Off-page text in {stem}: {item.get_text()}")
    for ext in ("pdf", "png"):
        path = OUTPUT / f"{stem}.{ext}"
        metadata = {"Title": title}
        if ext == "pdf":
            metadata.update(CreationDate=None, ModDate=None)
        fig.savefig(path, dpi=220, metadata=metadata)
        print(f"{path.name}  {path.stat().st_size:,} bytes")


def log_ticks(axis, ticks, fmt="{:,.0f}"):
    from matplotlib.ticker import NullLocator
    axis.set_ticks(ticks, labels=[fmt.format(x) for x in ticks])
    axis.set_minor_locator(NullLocator())


def signed(value):
    return f"{value:+,.0f}".replace("-", "−")


def frontier(plt, data):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.5))
    fig.subplots_adjust(left=.115, right=.976, bottom=.31, top=.89, wspace=.265)
    for ax, letter, m in zip(axes, "ab", (64, 128)):
        row = data["theory"][str(m)]
        x, cap, bound = row["x"], row["cap"], row["corollary"]
        ax.set_title(rf"({letter})  $M = {m}$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(axis="y")
        # Include the cap exactly in each curve. The logarithmic axes show
        # both the low-budget frontier and the far larger linear policy.
        limits = (8, row["linear"][0] * 1.45)
        grid = sorted([*np.geomspace(*limits, 220).tolist(), cap])
        sharper = [float(theory.sharper_adaptation_lower_bound(m, GAP, x, r)) for r in grid]
        lower = theorem_two(m, x, np.asarray(grid))
        ax.plot(grid, sharper, color=BLUE, lw=1.8, label="Corollary 1")
        ax.plot(grid, np.ma.masked_less_equal(lower, 0), color=SLATE, lw=1.35,
                ls=(0, (5, 2)), label="Theorem 2")
        ax.axvline(cap, color=INK, lw=.9, ls=(0, (1.4, 2)))
        ax.plot(cap, bound, marker="o", color=BLUE, ms=5, mec="white", mew=.65)
        ax.annotate(f"Clean cap {cap:.2f}\nLower bound {bound:,.1f}", (cap, bound),
                    xytext=(25, 2), textcoords="offset points", va="center", color=BLUE,
                    linespacing=1.18, bbox=dict(fc="white", ec="none", pad=.6),
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=.65, shrinkB=4))
        # A uniform bound is a feasible budget pair, not a binary observation.
        for key, color, marker, label in (
                ("local", INK, "D", "Local Minimax"),
                ("uniform", TEAL, "s", "Tilt uniform upper bound"),
                ("tilt", TEAL, "o", "Tilt Inspector (binary)"),
                ("linear", ORANGE, "^", "Linear Inspector (binary)")):
            is_bound = key in ("local", "uniform")
            point = (row[key], row[key]) if is_bound else row[key]
            ax.plot(*point, marker=marker, ls="none", ms=5.4, mew=1.1, mec=color,
                    mfc="white" if is_bound else color, label=label)
            if not is_bound:
                is_tilt = key == "tilt"
                ax.annotate(f"({point[0]:,.2f}, {point[1]:,.2f})",
                            (.985, point[1]) if (is_tilt and m == 128) else (.978, point[1]),
                            xycoords=ax.get_yaxis_transform(),
                            xytext=(0, -16) if (is_tilt and m == 128) else ((0, -13) if is_tilt else (0, 7)),
                            textcoords="offset points",
                            color=color, ha="right", va="top" if (is_tilt and m == 128) else ("center" if is_tilt else "bottom"),
                            bbox=dict(fc="white", ec="none", pad=.8), zorder=6)
        log_ticks(ax.xaxis, (10, 30, 100, 300, 1000))
        ticks = (50, 100, 300, 1000, 3000) if m == 64 else (100, 300, 1000, 3000, 10000)
        log_ticks(ax.yaxis, ticks)
        ax.set_xlim(limits)
        ax.set_ylim(ticks[0] * .88, x / m * 1.1)
        ax.set_xlabel(r"Permitted clean-world scaled risk $R_0$", fontsize=SUBSCRIPT_BASE)
    axes[0].set_ylabel(r"One-flip scaled risk $R_1$", fontsize=SUBSCRIPT_BASE, labelpad=3)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center",
               bbox_to_anchor=(.51, .018))
    save(fig, "fig1_adaptation_frontier", "The economic price of adaptation")
    plt.close(fig)


def reversals(plt, data):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.65), sharey=True)
    fig.subplots_adjust(left=.097, right=.985, bottom=.33, top=.89, wspace=.095)
    sizes = list(data["theory"])
    indices = np.arange(len(sizes))
    for flips, ax in enumerate(axes):
        ax.set_title((r"(a)  Clean world ($r_{\mathrm{act}} = 0$)", r"(b)  Single exception ($r_{\mathrm{act}} = 1$)")[flips])
        ax.grid(axis="y")
        ax.axhline(1, ls=(0, (5, 3)), lw=1, color=INK, label="Local Minimax")
        for key, label, color, stroke, symbol in (
            ("linear", "Linear Inspector", SLATE, "-.", "^"),
            ("contextual", "Contextual R&S", PLUM, (0, (1, 1)), "D"),
            ("tuned", "Pooled Override (dev-tuned)", ORANGE, "-", "s"),
            ("pooled_fixed", "Pooled Override (fixed analytical grid)", TEAL, (0, (4, 1.6)), "v"),
            ("tilt", "Tilt Inspector", BLUE, "-", "o"),
            ("wald", "Tilt Inspector (exact Wald)", INK, "none", "+"),
        ):
            ratio = [data["theory"][m]["risk_ratios"][key][flips] for m in sizes]
            # Separate the pooled markers within each categorical M position.
            # The two Tilt symbols share a center so their vertical gap is visible.
            offset = {"tuned": -.115, "pooled_fixed": .115}.get(key, 0)
            ax.plot(indices + offset, ratio, color=color, ls=stroke, lw=1.4, marker=symbol, label=label,
                    mfc="white" if symbol == "o" else color, ms=6 if symbol in "o+" else 4.6,
                    mew=1.2 if symbol in "o+" else .6)
        ax.set_xticks(indices, sizes)
        ax.set_ylim(.25, 2.55)
        ax.set_yticks(np.arange(.5, 2.51, .5))
        ax.margins(x=.043)
        ax.set_xlabel(r"Decision contexts $M$")
    axes[0].set_ylabel(r"Risk / Local Minimax ($V_{\mathrm{loc}}$)", fontsize=SUBSCRIPT_BASE)
    handles, labels = axes[0].get_legend_handles_labels()
    order = (5, 6, 1, 3, 4, 2, 0)
    fig.legend([handles[i] for i in order], [labels[i] for i in order],
               loc="lower center", bbox_to_anchor=(.51, .01), ncol=3)
    save(fig, "fig2_study1_reversals", "Finite-exposure performance and reversals")
    plt.close(fig)


def support(plt, data):
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    dev = data["development"]
    primary = data["scenario"]["H_deploy"]
    exposures = list(dev["B"]["power"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 4.05))
    fig.subplots_adjust(left=.115, right=.977, bottom=.344, top=.83, wspace=.335)
    a.set_title("(a)  Support relative to variation", pad=22)
    b.set_title("(b)  Planning power ceiling", pad=22)
    a.text(.5, 1.04, r"$W=\max(|D_{\min}|,|D_{\max}|)$", transform=a.transAxes,
           ha="center", fontsize=SUBSCRIPT_BASE)
    b.text(.5, 1.04, r"Larger directional ceiling per site ($b=4$)",
           transform=b.transAxes, ha="center")
    for ax in (a, b):
        ax.set_yscale("log")
        ax.grid(axis="y")
        ax.tick_params(axis="x", length=0, pad=6)
    for i, (key, color) in enumerate(zip(PORTFOLIOS, COLORS)):
        group = dev[key]
        for j, kind in enumerate(("orig", "tight")):
            face = color if j else GREY
            a.boxplot(group["support"][kind], positions=[i + (j - .5) * .36],
                      widths=.29, patch_artist=True, manage_ticks=False,
                      boxprops=dict(facecolor=face, edgecolor=SLATE, lw=.75),
                      medianprops=dict(color="white" if j else INK, lw=1.45),
                      flierprops=dict(marker="o", ms=3, mfc=face, mec=SLATE, mew=.6),
                      whiskerprops=dict(color=SLATE), capprops=dict(color=SLATE))
        a.text(i, .973, f"−{group['reduction_pct']:.1f}%", transform=a.get_xaxis_transform(),
               color=INK, ha="center", va="top", fontweight="bold", fontsize=9.5)
        for k, h in enumerate(exposures):
            val = group["power"][h]
            pos = k + (i - 1) * .266
            b.bar(pos, val["median"], width=.227, color=color, ec=INK, lw=.45, hatch=HATCHES[i])
            b.plot(pos - .047, val["p90"], marker="^", ms=5.1, mfc="white", mec=INK, mew=.85)
            b.plot(pos + .047, val["max"], marker="D", ms=4, mfc=INK, mec=INK, mew=.7)
            if int(h) == primary:
                b.annotate(f"{val['max']:.2f}", (pos + .047, val["max"]),
                           xytext=(-1, 4), textcoords="offset points", ha="center", va="bottom",
                           bbox=dict(fc="white", ec="none", pad=.3),
                           fontweight="bold")
    a.set_xlim(-.51, len(dev) - .49)
    log_ticks(a.yaxis, (50, 100, 300, 1000, 3000, 10000))
    all_ratios = [r for group in dev.values() for v in group["support"].values() for r in v]
    a.set_ylim(min(all_ratios) * .7, max(all_ratios) * 2.25)
    a.set_xticks(range(len(dev)), [f"{name} ({key})\n{dev[key]['sites']} sites"
                                  for key, name in PORTFOLIOS.items()])
    a.set_ylabel(r"Radius / paired SD  $W/\hat{\sigma}_D$", fontsize=SUBSCRIPT_BASE, labelpad=1.5)
    a.set_xlabel("Change in median across development sites")
    log_ticks(b.yaxis, (.001, .003, .01, .03, .1, .3, 1), "{:g}")
    b.set_ylim(.001, 1.6)
    b.set_xlim(-.49, len(exposures) - .49)
    b.set_xticks(range(len(exposures)), [f"{int(h):,}" + ("\n(primary)" if int(h) == primary else "")
                                        for h in exposures])
    b.set_xlabel("Equivalent deployment exposure (periods)")
    b.set_ylabel("Lemma 3 power ceiling")
    b.axhline(.5, color=SLATE, ls=(0, (4, 2)), lw=1)
    a.legend([Patch(fc=GREY, ec=SLATE), tuple(Patch(fc=c, ec=SLATE) for c in COLORS)],
             ["Lemma 1 (original)", "Lemma 2 (tightened)"],
             handler_map={tuple: HandlerTuple(ndivide=None, pad=.09)},
             loc="upper center", bbox_to_anchor=(.5, -.34))
    marks = [Patch(fc=c, hatch=h, ec=INK, label=k)
             for c, h, k in zip(COLORS, HATCHES, dev)]
    b.legend(handles=[Patch(fc=GREY, ec=INK, label="Median"),
                      Line2D([], [], marker="^", mfc="white", color=INK, ls="", ms=5, label="90th percentile"),
                      Line2D([], [], marker="D", color=INK, ms=4, ls="", label="Maximum"),
                      Line2D([], [], color=SLATE, ls="--", lw=1, label="0.50 screen")],
             ncol=2, loc="upper center", bbox_to_anchor=(.5, -.34))
    medians = ", ".join(f"{s['median']['tight']:.0f}" for s in dev.values())
    a.text(.5, -.60, f"Tightened medians (B, E, P)   {medians}",
           ha="center", va="center", transform=a.transAxes)
    fig.legend(handles=marks, loc="center", bbox_to_anchor=(.793, .052), ncol=3)
    save(fig, "fig3_des_support_power", "Support-based certification feasibility")
    plt.close(fig)


def interaction_plot(plt, data):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import StrMethodFormatter
    values = data["interaction"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.85))
    fig.subplots_adjust(left=.076, right=.975, bottom=.33, top=.884, wspace=.2)
    styles = {"before": dict(facecolor="#b8c7d1", edgecolor=SLATE, hatch="////", lw=.65),
              "after": dict(facecolor=BLUE, edgecolor=BLUE, lw=.65)}

    def intervals(ax, point, y, nominal=None, bonferroni=None):
        for pair, weight, height in ((bonferroni, .85, 3.5), (nominal, 2.5, 0)):
            if pair is None:
                continue
            lo, hi = pair
            ax.errorbar(point, y, xerr=[[point - lo], [hi - point]], fmt="none", capsize=height,
                        color=INK, elinewidth=weight, capthick=weight, zorder=4)
        if nominal:
            ax.plot(point, y, marker="o", ms=4, mfc="white", mec=INK, zorder=5)

    for ax in (a, b):
        ax.set_yticks([])
        ax.set_ylim(0, 4)
        ax.spines["left"].set_visible(False)
        ax.axvline(0, lw=.9, color=INK)
        ax.grid(axis="x")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_xlabel("Refitting cost difference (normalized units)")
    a.set_title("(a)  Buffer (B) and expediting (E)")
    a.set_xlim(-100, 3000)
    a.set_xticks(range(0, 3001, 1000))
    a.set_yticks((3, 1), ("B", "E"), fontsize=11, fontweight="bold")
    a.tick_params(axis="y", length=0)
    for key, centre in zip("BE", (3, 1)):
        row = values[key]
        for method, offset in (("before", .39), ("after", -.39)):
            y, point = centre + offset, row[method]
            a.barh(y, point, height=.55, **styles[method])
            intervals(a, point, y, row.get(method + "_nominal"), row.get(method + "_bonferroni"))
            a.annotate(signed(point), (point, y), xytext=(4, 5), textcoords="offset points",
                       ha="left", va="bottom", fontweight="bold")
    row = values["P"]
    b.set_title("(b)  Priority allocation (P)")
    b.set_xlim(-680000, 48000)
    b.set_xticks(range(-600000, 1, 200000))
    for method, y in (("before", 3.39), ("after", 2.61)):
        point = row[method]
        b.barh(y, point, height=.55, **styles[method])
        b.annotate(signed(point), (point, y), xytext=(2 if method == "before" else -6, 12 if method == "before" else 5),
                   textcoords="offset points", ha="left" if method == "before" else "right",
                   va="bottom", fontweight="bold")
    intervals(b, row["after"], 2.61, row["after_nominal"])
    b.text(.5, .52, f"{row['absorbed_pct']:.2f}% absorbed by matched inspection\n"
           + f"($J$ = {signed(row['J'])})", transform=b.transAxes, ha="center", va="center",
           fontsize=10, color=BLUE, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=2))
    # The marginal effect under inspection is too small to resolve at the
    # scale of the static refit. Repeat its CI on a labeled local scale.
    zoom = b.inset_axes([.075, .135, .79, .2])
    zoom.set_xlim(-16000, 10000)
    zoom.set_ylim(-1, 1)
    zoom.set_yticks([])
    zoom.set_xticks([-14000, -7000, 0, 7000])
    zoom.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    zoom.spines["left"].set_visible(False)
    zoom.axvline(0, color=INK, lw=.85, ls="--")
    zoom.set_facecolor("#f0f4f7")
    intervals(zoom, row["after"], 0, row["after_nominal"])
    lo, hi = row["after_nominal"]
    zoom.set_title(f"Matched 95% CI  [{signed(lo)}, {signed(hi)}]", fontsize=FS, pad=3)
    level = values["B"]["marginal_level"]
    fig.legend(handles=[
        Patch(**styles["before"], label=r"Refit without inspection ($F-T$)"),
        Patch(**styles["after"], label=r"Refit with matched inspection ($FI-TI$)"),
        Line2D([], [], lw=2.5, color=INK, label="Nominal 95% CI"),
        Line2D([], [], lw=.85, color=INK, marker="|", markersize=7, markevery=[0, -1],
               label=f"{level:.3%} marginal Bonferroni CI (B)"),
    ], loc="lower center", bbox_to_anchor=(.5, .062), ncol=2)
    fig.text(.5, .024, r"Only $FI-TI$ for Buffer is a primary contrast. Other intervals are descriptive.",
             ha="center", color=SLATE)
    save(fig, "fig4_study2_interaction_2x2", "Marginal value of refitting before and after inspection")
    plt.close(fig)


def pricing_plot(plt, data):
    from matplotlib.ticker import FuncFormatter
    price = data["pricing"]
    costs = price["methods"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 4.4))
    fig.subplots_adjust(left=.121, right=.985, bottom=.335, top=.856, wspace=.34)
    a.set_title(r"(a)  Gross savings $G_a$ and fees", fontsize=SUBSCRIPT_BASE, pad=21)
    b.set_title("(b)  Refit + VA minus comparator", fontsize=SUBSCRIPT_BASE, pad=21)
    a.text(.5, 1.04, "Gross savings relative to static Transfer", ha="center", transform=a.transAxes)
    b.text(.5, 1.04, "Negative differences favor Refit + VA", ha="center", transform=b.transAxes)
    for ax in (a, b):
        ax.axhline(0, lw=.8, color=INK, zorder=3)
        ax.grid(axis="y")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}".replace("-", "−")))
        ax.tick_params(axis="x", length=0, pad=5)
    a.set_ylabel("Normalized cost units", labelpad=3)
    b.set_ylabel("Difference in normalized cost units")
    a.set_ylim(-22000, 73500)
    a.set_yticks(range(-20000, 70000, 20000))
    a.set_xlim(-.58, len(costs) - .37)
    xs = np.arange(len(costs))
    ceiling, raw = price["material_ceiling"], price["raw_opportunity"]
    a.axhspan(ceiling, raw, fc="#edf3f6", zorder=0)
    for y, label in ((raw, f"{len(price['raw_sites'])}-site raw opportunity\n{raw:,.0f}"),
                     (ceiling, f"{len(price['material_sites'])}-site material\nceiling {ceiling:,.0f}")):
        a.axhline(y, color=SLATE, lw=1, ls=(0, (4, 2)), zorder=3)
        a.annotate(label, (-.54, y),
                   xytext=(0, 3), textcoords="offset points", ha="left", va="bottom",
                   bbox=dict(fc="white", alpha=.95, ec="none", pad=.5), zorder=4)
    a.bar(xs - .18, [r["gross"] for r in costs.values()], width=.335, color=TEAL,
          edgecolor=INK, lw=.45, label="Gross operating saving")
    a.bar(xs + .18, [r["paid"] for r in costs.values()], width=.335, color="#e9ae64",
          hatch="////", edgecolor=INK, lw=.5, label="Paid simulation cost")
    for i, row in enumerate(costs.values()):
        if row["paid"] > a.get_ylim()[1]:
            # Show the actual charge on the truncated bar. Do not let one
            # exceptional fee obscure the scale of operating opportunities.
            a.plot([i - .012, i + .37], [61000, 63000], color="white", lw=3, zorder=4)
            a.annotate(f"{row['paid']:,.0f}", (i, 68000), xytext=(-2, 0),
                       textcoords="offset points", va="center", ha="right", fontweight="bold")
        if row["gross"] < 0:
            a.annotate(signed(row["gross"]), (i - .18, row["gross"]), xytext=(2, -3),
                       textcoords="offset points", va="top", ha="center", fontweight="bold")
    a.set_xticks(xs, list(costs), rotation=42, ha="right", rotation_mode="anchor")
    b.set_ylim(-60500, 43500)
    b.set_yticks(range(-60000, 40000, 20000))
    comparators = ["Contextual R&S", "Pooled Override", "Local VA"]
    for j, ((key, label), color, hatch) in enumerate(zip(PRICES.items(), COLORS, HATCHES)):
        xs = np.arange(len(comparators)) + (j - 1) * .265
        diff = [costs[method]["differences"][key] for method in comparators]
        b.bar(xs, diff, width=.235, color=color, hatch=hatch, edgecolor=INK, lw=.5, label=label)
        for x, y in zip(xs, diff):
            inside = y < b.get_ylim()[0] * .7
            above = y >= 0 or inside
            b.annotate(signed(y), (x, y), xytext=(0, 3 if above else -3),
                       textcoords="offset points", ha="center", va="bottom" if above else "top",
                       rotation=90, color="white" if inside else INK, fontweight="bold",
                       bbox=dict(fc=color if inside else "white", ec="none", pad=1.2), zorder=5)
    b.set_xticks(range(len(comparators)), ["Contextual\nR&S", "Pooled\nOverride", "Local\nVA"])
    for ax in (a, b):
        ax.legend(loc="lower center", bbox_to_anchor=(.5, -.635), handlelength=1.7)
    save(fig, "fig5_study2_pricing_targets", "Economic consequences of operating targets and pricing")
    plt.close(fig)


def main():
    args = archive_parser(__doc__).parse_args()
    data = figure_data(args)
    OUTPUT.mkdir(exist_ok=True)
    # Keep even the temporary Matplotlib font cache under the output folder.
    with TemporaryDirectory(dir=OUTPUT) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        style(plt)
        for plot in (frontier, reversals, support, interaction_plot, pricing_plot):
            plot(plt, data)


if __name__ == "__main__":
    main()
