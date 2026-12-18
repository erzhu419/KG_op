#!/usr/bin/env python3
"""Regenerate booktabs fragments and an unrounded numerical crosswalk.

Use the same archive flags as generate_figures.py. With --check-latex also
measure the fragments in a standalone 6.5-inch pdfLaTeX layout. The scripts
only read the frozen inputs. No bootstrap or simulation is rerun.
"""
from collections import Counter
from fractions import Fraction
import hashlib
import json
from math import isclose
from pathlib import Path
import re
from statistics import fmean
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
from generate_figures import archive_parser, figure_data

OUT = Path(__file__).resolve().parents[1] / "tables"

TILT, LINEAR = "TwoStageGapTilt", "TwoStageExceptionSolver-v1"
POOL, CONTEXT, LOCAL = "PooledPlusLocalOverride", "ContextualRS", "DirectBinaryMinimax"
T, F, TI, FI = "BestDevRule", "FitOnly", "BestDevRule-Inspect-VA", "SharedRule-Inspect-VA"
PRIMARY_ARMS = {T: T, F: F, "BestDevRule+VA": TI}
CERT, EB, REUSE = ("SharedRule-Inspect-Certified", "SharedRule-Inspect-EB-CS",
                   "SimultaneousReuse-Certified")
PRIMARY = ("B", "dev", 4, 3650)
LIBRARY = {"dev": "Expanded", "original": "Original"}
NAMES = {
    TILT: "Tilt Inspector", LINEAR: "Linear Inspector", POOL: "Pooled Override",
    CONTEXT: "Contextual R&S", LOCAL: "Local Minimax",
    "V1LevelsExponential": "Tilt at linear thresholds",
    "TiltLevelsLinear": "Linear at tilt thresholds",
    "RandomPartitionLocalizer": "Random Localizer",
    "CovariateGuardLocalizer": "Guarded Localizer",
    "SingletonPresenceSweep": "Singleton sweep",
    T: "Transfer", F: "Refit Only", TI: "Transfer + VA", FI: "Refit + VA",
    CONTEXT + "-DES": "Contextual R&S", POOL + "-DES": "Pooled Override",
    "DirectLocal-VA": "Local VA", "DirectLocal-Betting": "Local Betting",
    "DirectLocal-VA-DevFallback": "Local VA (transfer)",
    "DirectLocal-Betting-DevFallback": "Local Betting (transfer)",
    CERT: "Certified Betting", EB: "Certified EB-CS",
    "BestDevRule-Inspect-Certified": "Transfer + betting",
    "BestDevRule-Inspect-EB-CS": "Transfer + EB-CS",
    CERT + "-Ungated": "Ungated Certified", CERT + "-OrigBound": "Orig.-Bound Certified",
    EB + "-Ungated": "Ungated EB-CS", REUSE: "Simultaneous Reuse",
}
TARGET = {
    "none_non_inspecting_rule_or_fit": "None",
    "materiality_Z_s_positive": r"$\mathbb{E}[Z_s]>0$",
    "materiality_Z_s_both_orientations": r"$\mathbb{E}[Z_{\pm 1}]>0$",
    "posterior_expected_raw_operating_savings_D": r"Posterior $D$",
    "raw_switching_gain_D_positive": r"$\mathbb{E}[D]>0$",
    "oriented_raw_switching_gain_minus_sD_positive": r"$\mathbb{E}[-sD]>0$",
    "unhurdled_raw_switching_gain_minus_sD": r"$\mathbb{E}[-sD]>0$",
}
SCOPE = {
    "none": "None",
    "conditional_on_locked_fit_or_transfer": "Conditional",
    "unconditional_over_fit_and_inspection": "Unconditional",
    "local_per_site_family_over_m_e": r"Local family ($m_e$)",
}


def require(test, message):
    if not test:
        raise ValueError(message)


def label(method):
    return NAMES[method].replace("&", r"\&")


def number(x, places=0, signed=False):
    """Mathematical minus and tightly grouped thousands in LaTeX math mode."""
    sign = "+" if signed and round(x, places) != 0 else ""
    value = x if round(x, places) != 0 else 0
    return "$" + format(value, f"{sign},.{places}f").replace(",", "{,}") + "$"


def interval(pair, places=3):
    lo, hi = (number(x, places, True)[1:-1] for x in pair)
    return rf"$[{lo},\,{hi}]$"


def row(*items):
    return " & ".join(map(str, items)) + r" \\"


def span(n, text, align="l"):
    return rf"\multicolumn{{{n}}}{{@{{}}{align}@{{}}}}{{{text}}}"


def heading(n, text):
    return row(span(n, rf"\textbf{{{text}}}"))


def tabular(columns, lines, padding=4.0, leading=11, notes=None, fontsize=9):
    body = [
        rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule",
        *lines, r"\bottomrule", r"\end{tabular}",
    ]
    if not notes:
        return "\n".join([
            r"\begingroup", rf"\linespread{{1}}\fontsize{{{fontsize}}}{{{leading}}}\selectfont",
            rf"\setlength{{\tabcolsep}}{{{padding}pt}}",
            r"\renewcommand{\arraystretch}{1}",
            *body, r"\endgroup%", "",
        ])
    note_text = r" \\ ".join(notes)
    note_size = max(7.5, fontsize - 0.5)
    note_lead = max(9.0, leading - 0.5)
    return "\n".join([
        r"\begingroup", rf"\linespread{{1}}\fontsize{{{fontsize}}}{{{leading}}}\selectfont",
        rf"\setlength{{\tabcolsep}}{{{padding}pt}}",
        r"\renewcommand{\arraystretch}{1}",
        r"\setbox0=\hbox{%",
        *body,
        r"}%",
        r"\dimen0=\wd0",
        r"\leavevmode\hbox{\vbox{\box0\vskip3pt\hbox{\parbox{\dimen0}{\linespread{1}"
        rf"\fontsize{{{note_size:g}}}{{{note_lead:g}}}\selectfont\raggedright {note_text}"
        r"}}}}",
        r"\endgroup%", "",
    ])


def theory_table(figs):
    theory, short = figs["theory"], figs["short_fit"]
    lines = [
        row(span(5, r"Bounds and Local Minimax at $x=M^3$"),
            span(2, "Tilt Inspector", "c"), span(2, "Linear Inspector", "c"),
            span(2, "Pooled Override", "c")),
        r"\cmidrule(lr){1-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(l){10-11}",
        row("$M$", "$R_0$ cap", "Cor. 1", r"$V_{\mathrm{loc}}$", "Tilt bound",
            *(["Clean", "1 flip"] * 3)), r"\midrule",
    ]
    for size in sorted(theory, key=int):
        a = theory[size]
        values = [a["cap"], a["corollary"], a["local"], a["uniform"],
                  *a["tilt"], *a["linear"], *a["pooled"]]
        lines.append(row(size, *(number(x, 2) for x in values)))
    small = min(theory, key=int)
    notes = [
        "Note: Corollary 1 gives a one-flip lower bound at the clean cap (displayed entries rounded to nearest); "
        "the Tilt upper bound is uniform. Binary risks use a fixed analytical grid member for Pooled Override. "
        rf"Shortening the fit at $M={small}$ from {theory[small]['fit_blocks']} to "
        rf"{short['blocks']} blocks gives worst-orientation Tilt risks of "
        rf"{number(short['tilt'][0], 3)} and {number(short['tilt'][1], 3)}.",
    ]
    return tabular("l" + "r" * 10, lines, 3.6, notes=notes)


def study1_primary(report, data):
    contrasts = report["contrasts"]
    level = report["bootstrap"]["confidence"] * 100
    title = rf"{level:g}\% CI"
    lines = [
        heading(6, "A. Tilt Inspector minus empirical comparator, equally weighted strata"),
        row("ID", "Comparator", "Paired mean", title, "Exact Tilt diff.", title), r"\midrule",
    ]
    for key, v in contrasts.items():
        exact = v["exact_tilt"]
        lines.append(row(key, label(v["comparator"]), number(v["mean"], 3), interval(v["ci"]),
                         number(exact["mean"], 3), interval(exact["ci"])))
    lines.extend([
        r"\midrule", heading(6, "B. Roots with any mistake (clean / one flip) and tail-adjusted upper endpoints"),
        row("ID", "$M$", "Tilt Inspector", "Comparator", "$x/M$ loss", "$x$ loss"), r"\midrule",
    ])
    passes, denominators = 0, set()
    for key, v in contrasts.items():
        rare = v["rare_tail"]
        counts = {(a["method"], a["stratum"]): a["k"] for a in rare["events"]}
        denominators.update(a["n"] for a in rare["events"])
        errors = [f"{counts[m, 'clean']} / {counts[m, 'one_flip']}" for m in (TILT, v["comparator"])]
        upper = [rare[k]["adjusted_upper"] for k in ("coordinate", "vector")]
        passes += v["ci"][1] < 0 and upper[1] < 0
        lines.append(row(key, v["M"], *errors, *(number(x, 3, True) for x in upper)))
    n, = denominators
    lines.extend([r"\midrule", row(span(6,
        rf"{n:,} roots per stratum. The full-vector sensitivity criterion was met in "
        rf"\textbf{{{passes}/{len(contrasts)}}} contrasts."))])
    data["study1_primary"] = {"confidence": level / 100, "full_vector_passes": passes,
                              "contrasts": contrasts}
    return tabular("llrrrr", lines, 3.5)


def study2_primary(report, data):
    primary = report["primary"]
    contrasts = [primary["contrasts"][m] for m in PRIMARY_ARMS]
    level, = {v["simultaneous_level"] for v in contrasts}
    display = [
        ("Mean difference", lambda v: number(v["delta_hat"], 3, True)),
        (r"Nominal 95\% CI", lambda v: interval(v["nominal_ci"])),
        (rf"Bonferroni {100*level:.3f}\% CI", lambda v: interval(v["simultaneous_ci"])),
        (r"$\widehat V_{\mathrm{opt}}$", lambda v: number(v["optimization_roots"], 2)),
        (r"$\widehat V_{\mathrm{eval}}$", lambda v: number(v["evaluation_blocks"], 2)),
        ("Leave-one-root-out range", lambda v: interval([v["loo_min"], v["loo_max"]], 2)),
        ("Disagreement roots", lambda v: v["roots_with_disagreement"]),
        ("Prespecified criterion", lambda v: "Met" if v["claim_supported"] else "Unmet"),
    ]
    result = "was met" if primary["combined_claim_supported"] else "was not met"
    settings = data["figures"]["scenario"]
    lines = [
        heading(4, rf"Buffer, expanded library, $b={settings['batch_size']}$ and "
                rf"$H={number(settings['H_deploy'])[1:-1]}$ periods"),
        row("Refit + VA minus", label(T), label(F), label(TI)), r"\midrule",
        *(row(name, *(fmt(v) for v in contrasts)) for name, fmt in display),
        r"\midrule", row(span(4, r"Marginal Bonferroni intervals target approximately 95\% simultaneous family coverage.")),
        row(span(4, f"The prespecified combined economic criterion {result}.")),
    ]
    data["study2_primary"] = {
        "combined_claim_supported": primary["combined_claim_supported"],
        "contrasts": {NAMES[PRIMARY_ARMS[m]]: {k: v for k, v in stats.items()
                                 if not isinstance(v, list) or k.endswith("_ci")}
                      for m, stats in primary["contrasts"].items()},
    }
    cases = {scenario(v): v for v in report["cells"].values()}
    cell = cases[PRIMARY]
    methods = cell["methods"]
    fi, ti, t = (methods[m] for m in (FI, TI, T))
    fee = methods[F]["mean_paid_cost"]
    decomposition = {
        "fit_fee": fee,
        "extra_inspection": fi["mean_paid_cost"] - ti["mean_paid_cost"] - fee,
        "operating_disadvantage": fi["mean_operating_cost"] - ti["mean_operating_cost"],
    }
    matched = primary["contrasts"]["BestDevRule+VA"]
    require(isclose(sum(decomposition.values()), matched["delta_hat"], abs_tol=1e-7),
            "Primary refitting cost components do not sum to the matched contrast")
    n, disagreements = cell["roots"], matched["roots_with_disagreement"]
    saving = t["mean_total_cost"] - fi["mean_total_cost"]
    tranche = [x - y for x, y in zip(t["tranche_mean_costs"], fi["tranche_mean_costs"], strict=True)]
    require(isclose(sum(tranche), saving, abs_tol=1e-7), "Tranche costs do not sum to primary savings")
    # Use the short-exposure decisions themselves, not a repricing of primary decisions.
    short = min((k for k in cases if k[:3] == PRIMARY[:3]), key=lambda k: k[3])
    short_methods = cases[short]["methods"]
    data["study2_primary"].update({
        "FI_minus_TI_decomposition": decomposition,
        "bootstrap_probability_omit_all_disagreements": ((n - disagreements) / n) ** n,
        "savings_vs_transfer_bps": 1e4 * saving / t["mean_total_cost"],
        "tranche_savings_vs_transfer": tranche,
        "tranche_two_share": tranche[1] / saving,
        "retuned_short_exposure": {
            "H": short[3],
            "FI_minus_pooled": short_methods[FI]["mean_total_cost"] - short_methods[POOL + "-DES"]["mean_total_cost"],
        },
    })
    return tabular("lrrr", lines, 4)


def scenario(cell):
    s = cell["scenario"]
    return (s["intervention"], s["library_set"], s["batch_size"], s["H_deploy"])


def interaction(cell):
    """All contrasts are post hoc differences of frozen cost means."""
    methods = cell["methods"]
    t, f, ti, fi = [methods[arm]["mean_total_cost"] for arm in (T, F, TI, FI)]
    return {"T": t, "F": f, "TI": ti, "FI": fi, "F-T": f - t, "FI-F": fi - f,
            "TI-T": ti - t, "FI-TI": fi - ti, "J": (fi - ti) - (f - t),
            "FI-T": fi - t, "FI_is_cheapest": fi == min(v["mean_total_cost"] for v in methods.values())}


def interaction_table(costs):
    _, _, b, h = PRIMARY
    contrasts = ("F-T", "FI-F", "TI-T", "FI-TI", "J")
    lines = [row("Library", "Portfolio", *("$" + key + "$" for key in contrasts)), r"\midrule"]
    for lib, name in LIBRARY.items():
        if lib != PRIMARY[1]:
            lines.append(r"\addlinespace")
        for i in sorted({k[0] for k in costs}):
            a = costs[i, lib, b, h]
            lines.append(row(name, i, *(number(a[k], 0, True) for k in contrasts)))
    notes = [
        rf"Note: $J=(FI-TI)-(F-T)$ at $b={b}$ and $H={number(h)[1:-1]}$ periods. "
        "Differences use unrounded means.",
    ]
    return tabular("llrrrrr", lines, 6.5, notes=notes)


def comparator_table(primary_cell, scopes, data):
    """Build compact unified main-text Table 6 (11 core policies) and full 18-policy Table EC.4."""
    methods = primary_cell["methods"]
    prices = ("mean_total_cost", "mean_all_in_cost", "mean_measured_cpu_cost")
    selected_full = (
        T, F, TI, FI, CONTEXT + "-DES", POOL + "-DES", "DirectLocal-VA", "DirectLocal-Betting",
        "DirectLocal-VA-DevFallback", "DirectLocal-Betting-DevFallback", CERT, EB,
        "BestDevRule-Inspect-Certified", "BestDevRule-Inspect-EB-CS",
        CERT + "-Ungated", CERT + "-OrigBound", EB + "-Ungated", REUSE,
    )
    selected_main = (
        T, F, TI, FI, CONTEXT + "-DES", POOL + "-DES", "DirectLocal-VA", "DirectLocal-Betting",
        CERT, EB, CERT + "-Ungated",
    )
    main_lines = [
        row("Policy", "Target", "Protection", "Pairs", "$G_a$", "Paid cost", "Diff. total", "Diff. CPU"),
        r"\midrule",
    ]
    full_lines = [
        heading(6, "A. Targets, protection, mean paid pairs, gross operating savings and simulation charges"),
        row("Policy", "Target", "Protection", "Pairs", "$G_a$", "Paid cost"),
        r"\midrule",
    ]
    repricing = [
        heading(6, "B. Mean economic costs and differences (Refit + VA minus policy)"),
        row("Policy", "Total", "All-in", "Measured CPU", "Diff. total", "Diff. CPU"), r"\midrule",
    ]
    results = {}
    for method in selected_full:
        a, stats = methods[method], scopes[method]
        gain = methods[T]["mean_operating_cost"] - a["mean_operating_cost"]
        differences = {k: methods[FI][k] - a[k] for k in prices}
        results[NAMES[method]] = {
            **stats, **{k: a[k] for k in prices}, "G_a": gain, "mean_paid_cost": a["mean_paid_cost"],
            "FI_minus_policy": differences, "break_even_H": a["breakeven_H_VA_minus_method"],
            "nominal_ci": a["nominal_VA_minus_method_ci"], "tranche_means": a["tranche_mean_costs"],
            "patch_counts": a["patch_accounting"]["root_patch_counts"] if stats["patch_accounting_applicable"] else None,
        }
        if method in (CONTEXT + "-DES", CERT, CERT + "-Ungated"):
            full_lines.append(r"\addlinespace[2pt]")
            repricing.append(r"\addlinespace[2pt]")
        full_lines.append(row(label(method), TARGET[stats["operational_target"]], SCOPE[stats["protection_scope"]],
                              number(a["mean_paid_blocks"], 2), number(gain), number(a["mean_paid_cost"])))
        repricing.append(row(label(method), *(number(a[k]) for k in prices),
                             *(number(differences[k], 0, True) for k in (prices[0], prices[-1]))))
        if method in selected_main:
            if method in (CONTEXT + "-DES", CERT):
                main_lines.append(r"\addlinespace[2pt]")
            main_lines.append(row(
                label(method), TARGET[stats["operational_target"]], SCOPE[stats["protection_scope"]],
                number(a["mean_paid_blocks"], 2), number(gain), number(a["mean_paid_cost"]),
                *(number(differences[k], 0, True) for k in (prices[0], prices[-1])),
            ))
    main_notes = [
        "Note: Gross savings $G_a$ use static Transfer ($40{,}090{,}021$ total cost) as baseline. "
        "Diff. total and Diff. CPU report Refit + VA minus each policy under normalized charges and "
        "fixed-policy measured simulation-plus-controller CPU repricing (negative favors Refit + VA). "
        "Full 18-policy totals, all-in CPU costs, and diagnostic variants appear in Electronic Companion Table EC.4.",
    ]
    full_lines.extend([r"\midrule", *repricing, r"\midrule",
                       row(span(6, "Gross savings use Transfer as baseline. Conditional protection fixes the fallback rule.")),
                       row(span(6, "All-in adds controller CPU. Measured CPU reprices both simulation and control with policies fixed."))])
    data["study2_comparators"] = results
    main_tab = tabular("lrrrrrrr", main_lines, padding=3.4, leading=10.0, notes=main_notes, fontsize=8.5)
    full_tab = tabular("lrrrrr", full_lines, 4, 10.5)
    return main_tab, full_tab


def panel_a(panel, data):
    """Equal-weight anchors and the two independent factors in the ablation."""
    sizes = sorted({v["M"] for v in panel["anchors"]})
    arms = (TILT, "V1LevelsExponential", "TiltLevelsLinear", LINEAR, LOCAL, POOL, CONTEXT)
    means = {size: {m: fmean(a["methods"][m]["risk"] for a in panel["anchors"]
                            if a["M"] == size) for m in arms} for size in sizes}
    large = means[max(sizes)]
    saving = large[LINEAR] - large[TILT]
    share = (large[LINEAR] - large["V1LevelsExponential"]) / saving
    data["A"] = {
        "equal_weight_risks": {size: {NAMES[m]: x for m, x in risks.items()}
                               for size, risks in means.items()},
        "largest_size_tilt_share": share, "largest_size_level_share": 1 - share,
    }
    return [
        row(r"\textbf{A.} Empirical risk at $x=M^3$", *(rf"$M={size}$" for size in sizes)),
        *(row(label(m), *(number(means[size][m], 3) for size in sizes)) for m in arms),
        row(span(5, rf"At $M={max(sizes)}$, tilting accounts for {100*share:.2f}\% of the risk reduction "
                 rf"and changing thresholds for {100*(1-share):.2f}\%.")),
    ]


def panels_bc(panels, data):
    arms = (LINEAR, LOCAL, POOL, CONTEXT)
    lines = [r"\midrule", row(r"\textbf{B--C.} Tilt wins against", "Linear", "Local Minimax",
                               label(POOL), label(CONTEXT))]
    for panel, text in [("B", "Walsh libraries"), ("C", "Paired noise and CRN")]:
        cells = panels[panel]["cells"]
        wins = {m: sum(v["methods"][TILT]["risk"] < v["methods"][m]["risk"] for v in cells)
                for m in arms}
        data[panel] = {"tilt_wins": {NAMES[m]: x for m, x in wins.items()}}
        lines.append(row(text, *(f"{wins[m]}/{len(cells)}" for m in arms)))
    fit = max((c for c in panels["B"]["cells"] if Fraction(c["y"]) == 1),
              key=lambda c: c["methods"][F]["blocks"])
    a = fit["methods"][F]
    data["B"]["costliest_fit_at_boundary"] = {
        "M": fit["M"], "K": fit["K"], "eta": fit["eta"],
        "blocks": a["blocks"], "cost": a["sampling_cost"],
    }
    lines.append(row(span(5, rf"Largest fit at $y=1$ ($M={fit['M']}$, $K={fit['K']}$, "
                          rf"$\eta={fit['eta']}$) costs {number(a['sampling_cost'], 2)} "
                          rf"scaled units for {number(a['blocks'])} blocks.")))
    correlations = sorted({x["correlation"] for x in panels["C"]["cells"] if x["correlation"] is not None})
    data["C"]["correlations"] = correlations
    levels = ", ".join(f"{r:g}" for r in correlations)
    lines.append(row(span(5, rf"Paired noise includes correlations $ {levels}$, half amplitude and heteroscedasticity.")))
    return lines


def panel_d(panel, data):
    """Keep the auxiliary boundary comparison separate from the stress tests."""
    boundary = {(c["flips"], c["y"]): c["inspection_minus_fit"] for c in panel["boundary"]}
    levels = sorted({y for _, y in boundary}, key=Fraction)
    lines = [
        r"\midrule", heading(5, r"D. Forced inspection minus fit only at the boundary, then stress-test risks"),
        row("Boundary", *(f"$y={y}$" for y in levels), "World"),
    ]
    for f, world in enumerate(("Clean", "One flip")):
        lines.append(row("Risk difference", *(number(boundary[f, y], 2, True) for y in levels), world))
    cells = panel["cells"]
    excess = {(c["flips"], c["y"]): c["methods"] for c in cells if c["stress"] == "excess_flips"}
    levels = sorted({y for _, y in excess}, key=Fraction)
    flips = sorted({f for f, _ in excess})
    lines.append(row("Excess flips", *(f"{name}, $y={y}$" for y in levels for name in ("Tilt", "Linear"))))
    for f in flips:
        lines.append(row(f"{f} flips", *(number(excess[f, y][m]["risk"], 1) for y in levels for m in (TILT, LINEAR))))
    lines.append(row("Other controls", "Tilt, clean", "Linear, clean", "Tilt, 1 flip", "Linear, 1 flip"))
    for kind, name in [("near", "Near geometry"), ("unequal", "Weak gaps")]:
        values = []
        for c in sorted((v for v in cells if v["stress"] == kind), key=lambda v: v["flips"]):
            for m in (TILT, LINEAR):
                stats = c["methods"][m]
                if stats.get("analytical_expected_risk") == "inf":
                    values.append(r"$\infty$")
                else:
                    values.append(number(stats["risk"], 2))
        lines.append(row(name, *values))
    failures = [c["methods"][LINEAR] for c in cells if c["stress"] == "unequal"]
    n = sum(v["nonterminating_roots"] for v in failures)
    gap, = {v["delta_true_min"] for v in failures}
    lines.append(row(span(5, rf"At minimum gap $ {gap}$ the uncapped Linear Inspector can fail to terminate "
                          rf"({n:,} analytical records).")))
    data["D"] = {
        "boundary": [{"flips": f, "y": y, "inspection_minus_fit": z} for (f, y), z in boundary.items()],
        "stress": [{"stress": v["stress"], "flips": v["flips"], "y": v["y"],
                    "tilt": v["methods"][TILT], "linear": v["methods"][LINEAR]}
                   for v in cells if v["stress"] != "boundary"],
        "analytical_nontermination_records": n,
    }
    return lines


def panels_efg(panels, data):
    cells = panels["E"]["cells"]
    targets = sorted({v["error"] for v in cells}, key=Fraction, reverse=True)
    prices = sorted({v["price"] for v in cells}, key=Fraction)
    n, = {v["n"] for v in cells}
    menu = {(v["price"], v["error"]): v["methods"]["panel_e_menu_choice"] for v in cells}
    data["E"] = [{"price": p, "error_target": d, **v} for (p, d), v in menu.items()]

    def error_header(d):
        x = float(Fraction(d))
        if x >= 0.001:
            return rf"$\delta={x:g}$"
        mantissa, power = f"{x:.0e}".split("e")
        require(mantissa == "1", "Unexpected small vector-error target")
        return rf"$\delta=10^{{{int(power)}}}$"

    lines = [
        r"\midrule", heading(5, f"E. Menu cost relative to the LP lower bound (vector errors in {n:,} roots)"),
        row("Price", *(error_header(d) for d in targets)),
    ]
    for p in prices:
        lines.append(row(f"{float(Fraction(p)):g}", *(
            f"{menu[p,d]['cost_to_lower_bound']:.2f} ({menu[p,d]['family_errors']})" for d in targets)))

    cells = panels["F"]["cells"]
    arms = (TILT, LINEAR, "CovariateGuardLocalizer", "RandomPartitionLocalizer", "SingletonPresenceSweep")
    means = {m: {k: fmean(c["methods"][m][k] for c in cells) for k in ("blocks", "risk")} for m in arms}
    data["F"] = {NAMES[m]: a for m, a in means.items()}
    lines.extend([
        r"\midrule", row(r"\textbf{F.} Paid localization", "Blocks", "Risk",
                          "Blocks / Tilt", "Risk / Tilt"),
        *(row(label(m), number(a["blocks"], 1), number(a["risk"], 2),
              *(number(a[k] / means[TILT][k], 2) for k in ("blocks", "risk")))
          for m, a in means.items()),
    ])

    tests = panels["G"]["cells"]
    passed = sum(v["screen_pass"] for v in tests)
    names = {"fair": "Fair signs", "child": "Child test", "select": "Adaptive selection",
             "clip": "Bias-corrected clipping"}
    data["G"] = {"passes": passed, "tests": tests}
    lines.extend([
        r"\midrule", heading(5, rf"G. Lifetime FWER implementation screen ({passed}/{len(tests)} passed)"),
        row("Test", "Rejections", "Roots", "Rate", "CP upper"),
        *(row(names[v["test"]], v["k"], number(v["n"]), number(v["rate"], 5),
              number(v["upper"], 6)) for v in tests),
    ])
    return lines


def study1_companion(report, data):
    panels = report["panels"]
    results = {"cell_counts": {k: len(p["cells"]) for k, p in panels.items()},
               "root_counts": {k: sum(v["n"] for v in p["cells"]) for k, p in panels.items()}}
    data["study1_panels"] = results
    return tabular("lrrrr", [
        *panel_a(panels["A"], results), *panels_bc(panels, results),
        *panel_d(panels["D"], results), *panels_efg(panels, results),
    ], 4, 10.5)


def reuse_summary(report, enriched):
    """Require the row-verified decomposition, never impute it from arm averages."""
    verified = enriched["verified_decision_rows"]
    require(verified == sum(c["roots"] for c in report["cells"].values()),
            "Incomplete verification of sealed decisions")
    batches, totals = {}, Counter()
    for key, cell in report["cells"].items():
        b = cell["scenario"]["batch_size"]
        a = enriched["cells"][key]["simultaneous_reuse_overshoot"]
        require(a["source"] == "verified_decision_rows", f"Unverified reuse data for {key}")
        require(a["within_batch_overshoot"] + a["mandatory_fit_tail"] == a["total_reported_overshoot"],
                f"Inconsistent overshoot for {key}")
        record = {k: a[k] for k in ("crossings", "fit_crossing_events", "mandatory_fit_tail",
                                     "within_batch_overshoot", "total_reported_overshoot")}
        record["active_cells"] = int(a["crossings"] > 0)
        batches.setdefault(b, Counter()).update(record)
        totals.update(record)
    return {"verified_rows": verified, "by_batch": batches, "totals": totals}


def materiality_summary(report):
    by_portfolio, repeated, contradicted = {}, Counter(), set()
    for key, event in report["adjudications"].items():
        arm = key.split("|")[1]
        by_portfolio.setdefault(arm, Counter())[event["classification"]] += 1
    for cell in report["cells"].values():
        for method in cell["methods"].values():
            accounting = method["patch_accounting"]
            repeated.update(accounting["root_patch_counts"])
            for root, has_event in accounting["any_contradicted_by_root"].items():
                if has_event:
                    contradicted.update(site for site in accounting["patches_by_root"][root]
                                        if report["adjudications"][site]["classification"] == "CONTRADICTED")
    return {"by_portfolio": by_portfolio, "totals": sum(by_portfolio.values(), Counter()),
            "repeated_events": repeated, "distinct_contradictions": len(contradicted)}


def fast_summary(fast):
    require(fast["split"] == "dev", "Timing control must use development data")
    ledger = fast["physical_ledger"]
    return {
        "physical_pairs": ledger["physical_blocks"],
        "ms_per_pair": 1000 * ledger["sim_cpu_seconds"] / ledger["physical_blocks"],
        "window": fast["H_meas"],
        "sensitivity": {
            factor: {"price": case["block_price"],
                     **{NAMES[m]: case["methods"][m] for m in (FI, "DirectLocal-Betting")}}
            for factor, case in fast["sensitivity"].items()
        },
    }


def study2_companion(costs, report, enriched, fast, data):
    contrasts = ("FI-T", "FI-F", "FI-TI")
    wins = {key: sum(a[key] < 0 for a in costs.values()) for key in contrasts}
    best = sum(a["FI_is_cheapest"] for a in costs.values())
    groups = sorted({(i, b, h) for i, _, b, h in costs})
    require(len(groups) * len(LIBRARY) == len(costs), "Missing library comparison")
    lines = [
        row(span(3, "Normalized cost"), *(span(3, v + " library", "c") for v in LIBRARY.values())),
        r"\cmidrule(lr){4-6}\cmidrule(l){7-9}",
        row("Portfolio", "$b$", "$H$", *(["$" + x + "$" for x in contrasts] * len(LIBRARY))),
        r"\midrule",
    ]
    previous = None
    for i, b, h in groups:
        if previous and previous[0] != i:
            lines.append(r"\addlinespace[3pt]")
        lines.append(row(i if not previous or i != previous[0] else "",
                         b if previous != (i, b) else "", number(h),
                         *(number(costs[i, lib, b, h][k], 0, True) for lib in LIBRARY for k in contrasts)))
        previous = (i, b)
    lines.extend([
        r"\midrule",
        row(span(9, rf"Across {len(costs)} dependent cells, $FI$ costs less than $T$ in {wins['FI-T']}, "
                 rf"$F$ in {wins['FI-F']} and $TI$ in {wins['FI-TI']}. "
                 rf"It is cheapest in {best}.")),
    ])
    material = materiality_summary(report)
    counts, repeated = material["totals"], material["repeated_events"]
    patches = data["study2_comparators"][NAMES[FI]]["patch_counts"]
    lines.extend([
        r"\midrule", heading(9, f"Materiality adjudication across {sum(counts.values())} orientations"),
        row(span(9, f"{counts['SUPPORTED']} supported, {counts['CONTRADICTED']} contradicted, "
                 f"{counts['UNRESOLVED']} unresolved. Primary Refit + VA patches unresolved "
                 f"in {patches['UNRESOLVED']}/{sum(patches.values())} cases.")),
        row(span(9, f"{repeated['CONTRADICTED']} contradictions among {sum(repeated.values()):,} "
                 f"repeated patches involve {material['distinct_contradictions']} distinct oriented sites.")),
    ])
    reuse = reuse_summary(report, enriched)
    total = reuse["totals"]
    lines.extend([
        r"\midrule", heading(9, f"Simultaneous Reuse across {reuse['verified_rows']:,} verified decision rows"),
        row(span(9, f"{total['crossings']:,} crossings in {total['active_cells']} cells, "
                 f"{total['fit_crossing_events']} fit crossings, {total['mandatory_fit_tail']} mandatory "
                 f"tail blocks,")),
        row(span(9, f"and {total['within_batch_overshoot']:,} within-batch excess blocks "
                 r"(" + r", ".join(
                     rf"$b={b}$: {v['crossings']:,}/{v['within_batch_overshoot']:,}"
                     for b, v in sorted(reuse["by_batch"].items())) + ").")),
    ])
    timing = fast_summary(fast)
    lines.extend([
        r"\midrule", heading(9, f"Development fast control ({timing['window']} periods, "
                            rf"{timing['physical_pairs']:,} pairs, {timing['ms_per_pair']:.4f} ms/pair)"),
        row(span(2, "Price factor"), "Price", span(3, "Refit + VA (pairs, cost)", "r"),
            span(3, "Local Betting (pairs, cost)", "r")),
    ])
    for factor, result in sorted(timing["sensitivity"].items(), key=lambda z: float(z[0])):
        lines.append(row(span(2, rf"$ {float(factor):g}\times$"), number(result["price"], 4),
                         *(span(3, f"{number(result[m]['mean_paid_blocks'], 2)}, "
                                f"{number(result[m]['mean_development_cost'], 1)}", "r")
                           for m in (NAMES[FI], NAMES["DirectLocal-Betting"]))))
    data["study2_summary"] = {
        "by_cell": [{"portfolio": i, "library": LIBRARY[lib], "b": b, "H": h, **v}
                    for (i, lib, b, h), v in sorted(costs.items())],
        "wins": wins, "FI_cheapest": best, "materiality": material,
        "simultaneous_reuse": reuse, "fast_control": timing,
    }
    return tabular("lrrrrrr@{\\hspace{9pt}}rrr", lines, 3.2, 10.5)


def study2_decomposition(report, data):
    """Exact Theorem 4 component decomposition across all 27 Expanded cells (and Original check)."""
    cells = report["cells"]
    records = {}
    for cid, cell in sorted(cells.items()):
        sc = cell["scenario"]
        key = (sc["intervention"], sc["library_set"], sc["batch_size"], sc["H_deploy"])
        mT, mF, mTI, mFI = (cell["methods"][k] for k in (T, F, TI, FI))
        require(isclose(mFI["mean_fit_blocks"], mF["mean_fit_blocks"], abs_tol=1e-9),
                f"Fit-block mismatch between F and FI in {cid}")
        cf = mF["mean_paid_cost"] - mT["mean_paid_cost"]
        op_ft = mF["mean_operating_cost"] - mT["mean_operating_cost"]
        ft = mF["mean_total_cost"] - mT["mean_total_cost"]
        dinsp = (mFI["mean_paid_cost"] - cf) - mTI["mean_paid_cost"]
        op_fiti = mFI["mean_operating_cost"] - mTI["mean_operating_cost"]
        fiti = mFI["mean_total_cost"] - mTI["mean_total_cost"]
        j_val = fiti - ft
        ci_fiti = mTI["nominal_VA_minus_method_ci"]
        ci_fit = mT["nominal_VA_minus_method_ci"]
        ci_fif = mF["nominal_VA_minus_method_ci"]
        j_env = [ci_fiti[0] + ci_fif[0] - ci_fit[1], ci_fiti[1] + ci_fif[1] - ci_fit[0]]
        records[key] = {
            "C_f": cf, "dOp_FT": op_ft, "F_minus_T": ft,
            "dInsp_FITI": dinsp, "dOp_FITI": op_fiti, "FI_minus_TI": fiti,
            "FI_minus_TI_ci95": ci_fiti, "J": j_val, "J_3ci_env": j_env,
        }
        if sc["library_set"] == "original":
            if (sc["intervention"], sc["H_deploy"], sc["batch_size"]) not in (("E", 365, 1), ("E", 365, 4)):
                require(isclose(op_ft, 0.0, abs_tol=1e-6) and isclose(dinsp, 0.0, abs_tol=1e-6)
                        and isclose(op_fiti, 0.0, abs_tol=1e-6) and isclose(j_val, 0.0, abs_tol=1e-6),
                        f"Nonzero residual in original-library cell {cid}")

    def ci_str(ci):
        return f"[{number(ci[0], 0, True)}, {number(ci[1], 0, True)}]"

    lines = [
        row("P.", "$b$", "$H$", "$C_f$", "$F-T$", r"$\Delta\mathrm{Insp}$",
            r"$\Delta\mathrm{Op}$", "$FI-TI$", r"95\% CI ($FI-TI$)", "$J$"),
        r"\midrule",
    ]
    # All 9 Expanded-B cells
    prev_b = None
    for idx, (h, b) in enumerate((h, b) for h in (365, 3650, 36500) for b in (1, 4, 16)):
        r = records["B", "dev", b, h]
        lines.append(row("B" if idx == 0 else "", b, number(h) if b == 1 else "",
                         number(r["C_f"]), number(r["F_minus_T"], 0, True),
                         number(r["dInsp_FITI"], 0, True), number(r["dOp_FITI"], 0, True),
                         number(r["FI_minus_TI"], 0, True), ci_str(r["FI_minus_TI_ci95"]),
                         number(r["J"], 0, True)))
    lines.append(r"\addlinespace[3pt]")
    # Compact 2-row exact summary for all 9 Expanded-E cells (verify all identical within b groups)
    for grp_idx, (bs, label_b) in enumerate((((1, 4), "1, 4"), ((16,), "16"))):
        ref = records["E", "dev", bs[0], 3650]
        for b in bs:
            for h in (365, 3650, 36500):
                r = records["E", "dev", b, h]
                require(isclose(r["C_f"], ref["C_f"], abs_tol=1e-6)
                        and isclose(r["F_minus_T"], ref["C_f"], abs_tol=1e-6)
                        and isclose(r["FI_minus_TI"], ref["C_f"], abs_tol=1e-6)
                        and isclose(r["dInsp_FITI"], 0.0, abs_tol=1e-6)
                        and isclose(r["dOp_FITI"], 0.0, abs_tol=1e-6),
                        f"Unexpected Expanded-E deviation at b={b}, H={h}")
        lines.append(row("E" if grp_idx == 0 else "", label_b, "all $H$",
                         number(ref["C_f"]), number(ref["F_minus_T"], 0, True),
                         number(0), number(0), number(ref["FI_minus_TI"], 0, True),
                         ci_str(ref["FI_minus_TI_ci95"]), number(0)))
    lines.append(r"\addlinespace[3pt]")
    # All 9 Expanded-P cells
    for idx, (h, b) in enumerate((h, b) for h in (365, 3650, 36500) for b in (1, 4, 16)):
        r = records["P", "dev", b, h]
        lines.append(row("P" if idx == 0 else "", b, number(h) if b == 1 else "",
                         number(r["C_f"]), number(r["F_minus_T"], 0, True),
                         number(r["dInsp_FITI"], 0, True), number(r["dOp_FITI"], 0, True),
                         number(r["FI_minus_TI"], 0, True), ci_str(r["FI_minus_TI_ci95"]),
                         number(r["J"], 0, True)))

    # Batching shift check on Expanded P (b=4 -> b=16 at H=3,650 and H=36,500)
    shifts = {}
    for h in (3650, 36500):
        r4, r16 = records["P", "dev", 4, h], records["P", "dev", 16, h]
        tot = r16["FI_minus_TI"] - r4["FI_minus_TI"]
        op_s = r16["dOp_FITI"] - r4["dOp_FITI"]
        in_s = r16["dInsp_FITI"] - r4["dInsp_FITI"]
        shifts[str(h)] = {"total_shift": tot, "dOp_shift": op_s, "dInsp_shift": in_s,
                          "op_share": op_s / tot, "insp_share": in_s / tot}

    p3650_4 = records["P", "dev", 4, 3650]["J_3ci_env"]
    p3650_16 = records["P", "dev", 16, 3650]["J_3ci_env"]
    p36500_4 = records["P", "dev", 4, 36500]["J_3ci_env"]
    p36500_16 = records["P", "dev", 16, 36500]["J_3ci_env"]
    # Primary B uses archived 98.333% marginal Bonferroni intervals (targeting ~95% simultaneous coverage)
    pc = report["primary"]["contrasts"]
    b_ci_ti = pc["BestDevRule+VA"]["simultaneous_ci"]
    b_ci_f = pc["FitOnly"]["simultaneous_ci"]
    b_ci_t = pc["BestDevRule"]["simultaneous_ci"]
    b3650_4_sim = [b_ci_ti[0] + b_ci_f[0] - b_ci_t[1], b_ci_ti[1] + b_ci_f[1] - b_ci_t[0]]

    eo1 = records["E", "original", 1, 365]
    eo4 = records["E", "original", 4, 365]
    notes = [
        r"Note: Identity $FI-TI = C_f + \Delta\mathrm{Insp} + \Delta\mathrm{Op}$, "
        r"$J = (FI-TI) - (F-T)$, and $\Delta\mathrm{Op}(F-T) = (F-T) - C_f$. "
        "Differences and percentage contributions are calculated from unrounded means. "
        rf"Of $27$ original-library cells, $25$ satisfy $F-T=FI-TI=C_f$ and "
        rf"$\Delta\mathrm{{Insp}}=\Delta\mathrm{{Op}}=J=0$; only original E at $H=365$ ($b=1,4$) differs "
        rf"($C_f={number(eo4['C_f'])[1:-1]}$, $F-T={number(eo4['F_minus_T'],0,True)[1:-1]}$, "
        rf"$FI-TI={number(eo1['FI_minus_TI'],0,True)[1:-1]}/{number(eo4['FI_minus_TI'],0,True)[1:-1]}$, "
        rf"$J={number(eo1['J'],0,True)[1:-1]}/{number(eo4['J'],0,True)[1:-1]}$). "
        rf"Five selected interval-arithmetic sensitivity ranges for $J$ are reported: for primary B, "
        rf"combining the archived $98.333\%$ marginal Bonferroni intervals on $FI-TI$, $FI-F$, and $FI-T$ yields "
        rf"{ci_str(b3650_4_sim)} (targeting approximately $95\%$ simultaneous coverage); for expanded P, "
        rf"descriptive sensitivity ranges from archived $95\%$ marginal intervals (no $95\%$ simultaneous coverage "
        rf"claimed) are $H=3{{,}}650$: $b=4$ {ci_str(p3650_4)}, $b=16$ {ci_str(p3650_16)}, and "
        rf"$H=36{{,}}500$: $b=4$ {ci_str(p36500_4)}, $b=16$ {ci_str(p36500_16)}. "
        rf"Expanded-P shift from $b=4$ to $b=16$: {100*shifts['3650']['op_share']:.2f}\% operating "
        rf"({number(shifts['3650']['dOp_shift'], 0, True)} of {number(shifts['3650']['total_shift'], 0, True)}) "
        rf"at $H=3{{,}}650$ and {100*shifts['36500']['op_share']:.2f}\% at $H=36{{,}}500$.",
    ]
    data["study2_decomposition"] = {
        "by_cell": [{"portfolio": i, "library": LIBRARY[lib], "b": b, "H": h, **v}
                    for (i, lib, b, h), v in sorted(records.items())],
        "primary_B_simultaneous_3ci_env": b3650_4_sim,
        "expanded_P_b4_to_b16_shift": shifts,
    }
    return tabular("lrrrrrrrrr", lines, padding=3.4, leading=9.5, notes=notes, fontsize=8)


def validate_study1(directory, report):
    cells = [v for panel in report["panels"].values() for v in panel["cells"]]
    require(len({v["id"] for v in cells}) == len(cells) == report["cell_count"]
            and sum(v["n"] for v in cells) == report["roots"] and not report["failures"],
            "Study 1 report is incomplete")
    digest = hashlib.sha256()
    for v in sorted(cells, key=lambda x: x["id"]):
        content = (directory / (v["id"] + ".json")).read_bytes()
        digest.update(content)
        source = json.loads(content)
        require(source["cell"]["id"] == v["id"] and source["status"] == "complete"
                and source["matrix"] == report["matrix"] and source["roots"] == v["n"],
                f"Study 1 input mismatch in {v['id']}")
        for method, result in v.get("methods", {}).items():
            if "risk" in result:
                require(result["risk"] == source["methods"][method]["means"]["risk"],
                        f"Inconsistent risk in {v['id']} for {method}")
    return digest.hexdigest()


def build_tables(args):
    hashes = {}

    def read(directory, name):
        content = (directory / name).read_bytes()
        hashes[name] = hashlib.sha256(content).hexdigest()
        return json.loads(content)

    s1 = read(args.study1_dir, "study1_eval_report.json")
    hashes["study1_cells_concatenated_by_id"] = validate_study1(args.study1_dir, s1)
    dev = read(args.dev_dir, "study2_dev_freeze_manifest.json")
    audit_name = "study2_dev_power_audit_17f64152.json"
    hashes[audit_name] = hashlib.sha256((args.dev_dir / audit_name).read_bytes()).hexdigest()
    confirm = read(args.confirm_dir, "study2_confirm_report.json")
    enriched = read(args.confirm_dir, "study2_enriched_report.json")
    fast = read(args.confirm_dir, "study2_fast_control.json")
    require(enriched["source_report_sha256"] == hashes["study2_confirm_report.json"]
            and enriched["decision_digest"] == confirm["decision_digest"]
            and confirm["dev_freeze_digest"] == enriched["dev_freeze_digest"]
            == dev["dev_freeze_digest"] == fast["dev_freeze_digest"],
            "Study 2 reports do not match")
    cells = confirm["cells"]
    costs = {scenario(cell): interaction(cell) for cell in cells.values()}
    require(cells.keys() == enriched["cells"].keys() == dev["configs"].keys()
            and len(costs) == len(cells), "Study 2 coverage mismatch")
    key = dev["primary_cell"]
    require(scenario(cells[key]) == PRIMARY, "Unexpected primary scenario")
    for raw, method in PRIMARY_ARMS.items():
        difference = cells[key]["methods"][FI]["mean_total_cost"] - cells[key]["methods"][method]["mean_total_cost"]
        require(isclose(difference, confirm["primary"]["contrasts"][raw]["delta_hat"], abs_tol=1e-7),
                f"Study 2 matched contrast mismatch for {raw}")

    figs = figure_data(args)
    data = {"input_sha256": hashes, "figures": figs}
    comp_main, comp_full = comparator_table(
        cells[key], enriched["cells"][key]["arm_statistical_scopes"], data)
    tables = {
        "tab2_theory_benchmarks": theory_table(figs),
        "tab3_study1_primary": study1_primary(s1, data),
        "tab4_study2_primary": study2_primary(confirm, data),
        "tab5_study2_interaction": interaction_table(costs),
        "tab6_study2_comparators": comp_main,
        "ec_tab_study1_panels": study1_companion(s1, data),
        "ec_tab_study2_summary": study2_companion(costs, confirm, enriched, fast, data),
        "ec_tab_study2_decomposition": study2_decomposition(confirm, data),
        "ec_tab_study2_comparators_full": comp_full,
    }
    return tables, data


def check_latex(tables):
    """Measure all fragments before publishing. The transient log stays under OUT."""
    source = [
        r"\documentclass{article}\usepackage{mathptmx,amssymb,booktabs}\nofiles",
        r"\setlength{\textwidth}{6.5in}\begin{document}\newsavebox{\fragment}",
    ]
    for i, fragment in enumerate(tables.values()):
        source.extend([
            r"\sbox{\fragment}{%", fragment, "}",
            rf"\typeout{{SIZE-{i} \the\wd\fragment\space \the\dimexpr\ht\fragment+\dp\fragment\relax}}",
        ])
    source.append(r"\end{document}")
    with TemporaryDirectory(dir=OUT) as tmp:
        (Path(tmp) / "check.tex").write_text("\n".join(source) + "\n", encoding="utf-8")
        proc = subprocess.run(
            ["pdflatex", "-draftmode", "-interaction=nonstopmode", "-halt-on-error", "check.tex"],
            cwd=tmp, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, check=False,
        )
    require(proc.returncode == 0, proc.stdout[-2000:])
    boxes = re.findall(r"SIZE-(\d+) ([\d.]+)pt ([\d.]+)pt", proc.stdout)
    require(len(boxes) == len(tables), proc.stdout[-2000:])
    for idx, width, height in boxes:
        name = list(tables)[int(idx)]
        w, h = float(width) / 72.27, float(height) / 72.27
        print(f"{name}  {w:.2f} x {h:.2f} in")
        require(w <= 6.5 and h <= 9, f"{name} exceeds 6.5 by 9 inches")


def main():
    parser = archive_parser(__doc__)
    parser.add_argument("--check-latex", action="store_true",
                        help="Compile and measure fragments with pdfLaTeX and the Times font")
    args = parser.parse_args()
    tables, data = build_tables(args)
    crosswalk = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    OUT.mkdir(exist_ok=True)
    if args.check_latex:
        check_latex(tables)
    for name, contents in tables.items():
        (OUT / f"{name}.tex").write_text(contents, encoding="utf-8")
    (OUT / "verify_numbers.json").write_text(crosswalk, encoding="utf-8")
    print(f"Wrote {len(tables)} fragments and verify_numbers.json to {OUT}")


if __name__ == "__main__":
    main()
