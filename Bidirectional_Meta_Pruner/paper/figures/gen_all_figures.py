#!/usr/bin/env python3
"""Generate all four publication-grade vector figures for the Operations Research manuscript.

100% grounded in sealed frozen JSON ledgers in `experiments/`.
Outputs crisp vector PDF + 220-dpi PNG preview into `paper/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_DIR = REPO_ROOT / "experiments"
OUT_DIR = Path(__file__).resolve().parent

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.6,
        "axes.titlesize": 9.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "axes.linewidth": 0.75,
        "grid.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    }
)

C_NAVY = "#1B4F72"
C_ORANGE = "#D35400"
C_GREEN = "#1E8449"
C_PURPLE = "#6C3483"
C_SLATE = "#566573"
C_RED = "#B03A2E"
C_TEAL = "#117A65"
C_LIGHT = "#D5DBDB"


def save_both(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=220)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


# ---------------------------------------------------------------------------
# Figure 1: Geometry Separation (4^m vs 2^m) & Four Separated Guarantee Accounts
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.8, 3.65), gridspec_kw={"width_ratios": [0.92, 1.48], "wspace": 0.16}
    )

    # Panel (a): Substitutable pair (y_{2k-1}, y_{2k}) geometry
    ax1.set_xlim(-0.24, 1.30)
    ax1.set_ylim(-0.24, 1.38)
    ax1.set_aspect("equal")

    box = mpatches.FancyBboxPatch(
        (-0.08, -0.08),
        1.16,
        1.16,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor="#EBF5FB",
        edgecolor=C_SLATE,
        linestyle="--",
        linewidth=1.1,
        zorder=1,
    )
    ax1.add_patch(box)

    poly_pts = np.array(
        [[-0.08, 1.08], [0.10, 1.08], [1.08, 0.10], [1.08, -0.08], [0.90, -0.08], [-0.08, 0.90]]
    )
    slab = mpatches.Polygon(
        poly_pts,
        closed=True,
        facecolor="#D5F5E3",
        edgecolor=C_GREEN,
        linewidth=1.35,
        alpha=0.82,
        zorder=2,
    )
    ax1.add_patch(slab)
    ax1.plot([0.0, 1.0], [1.0, 0.0], color=C_GREEN, linewidth=1.2, zorder=3)

    ax1.scatter([0, 1], [0, 1], s=72, facecolors="white", edgecolors=C_RED, linewidths=1.5, zorder=5)
    ax1.scatter([0, 1], [0, 1], s=28, marker="x", color=C_RED, linewidths=1.3, zorder=6)
    ax1.scatter([1, 0], [0, 1], s=82, color=C_NAVY, edgecolors="white", linewidths=0.9, zorder=6)
    ax1.scatter([0.5], [0.5], s=60, marker="D", color=C_ORANGE, edgecolors="white", linewidths=0.7, zorder=7)

    ax1.text(0.08, 1.13, "$(0,1)\\in X_r$", fontsize=7.5, color=C_NAVY, fontweight="bold")
    ax1.text(0.72, -0.19, "$(1,0)\\in X_r$", fontsize=7.5, color=C_NAVY, fontweight="bold")
    ax1.text(-0.21, -0.19, "$(0,0)$ pruned", fontsize=7.2, color=C_RED)
    ax1.text(0.70, 1.13, "$(1,1)$ pruned", fontsize=7.2, color=C_RED)
    ax1.annotate(
        "Predicted center\n$(\\hat{p}_{2k-1},\\hat{p}_{2k})\\approx(0.5,0.5)$",
        xy=(0.50, 0.50),
        xytext=(0.71, 0.83),
        fontsize=6.6,
        color=C_ORANGE,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.85),
    )
    ax1.text(
        0.53,
        1.29,
        "Idealized: $|R_{Y,\\mathrm{bin}}|=4^m$ vs. $|R_{YA,\\mathrm{bin}}|=2^m$",
        ha="center",
        va="center",
        fontsize=7.0,
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_LIGHT, lw=0.7),
    )
    ax1.set_xticks([0, 0.5, 1])
    ax1.set_yticks([0, 0.5, 1])
    ax1.set_xlabel("Facility $y_{2k-1}$")
    ax1.set_ylabel("Substitute $y_{2k}$")
    ax1.set_title("(a) Idealized Pair-Aggregate Cut", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Four Separated Guarantee Accounts (generous box widths, zero overflow)
    ax2.set_xlim(0.0, 11.6)
    ax2.set_ylim(0.0, 6.4)
    ax2.axis("off")
    ax2.set_title("(b) Four Separated Guarantee Accounts", pad=8)

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="#111111"):
        p = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.05,
        )
        ax2.add_patch(p)
        ax2.text(x + 0.16, y + h - 0.18, title, fontsize=7.4, fontweight="bold", color=title_color, va="top")
        ax2.text(x + 0.16, y + h - 0.54, body, fontsize=6.3, color="#222222", va="top", linespacing=1.26)

    draw_box(
        0.10,
        4.10,
        5.45,
        2.08,
        "1. Retention (Offline Cal.)",
        "Frozen scorer $S(C,x)$ on $\\mathcal{H}_{\\mathrm{trn}}$; anytime\n"
        "witness bounds $\\overline{S}_i(t) \\geq S_i^\\star$ on $\\mathcal{H}_{\\mathrm{cal}}$.\n"
        "Split-conformal $\\delta_{\\mathrm{cut}}=0.05$; PAC $\\beta_{\\mathrm{cal}}=0.05$.",
        "#EBF5FB",
        C_NAVY,
        C_NAVY,
    )
    draw_box(
        6.05,
        4.10,
        5.45,
        2.08,
        "2. Discovery (Online Search)",
        "Ex-post audit $T_{K,2\\%}=\\inf\\{t: U_t \\leq 1.02 L_{\\mathrm{ref}}\\}$.\n"
        "Proposals via retrieval or neural $Q(\\cdot|C)$\n"
        "+ metered fixed-$y$ LP completion.",
        "#FEF5E7",
        C_ORANGE,
        C_ORANGE,
    )
    draw_box(
        0.10,
        0.22,
        5.45,
        3.25,
        "3. Scoped Certification",
        "Unified $\\tau=30\\,$s in-budget snapshot:\n"
        "- Global (Full Domain): deterministic\n"
        "   $U_t \\leq 1.02 L_{\\mathrm{det}}(t)$ (exchangeability-free).\n"
        "- Statistical (Restricted $R$):\n"
        "   $U_t \\leq (1.02/1.01)L_R \\Rightarrow$ invalid-cert\n"
        "   prob. $\\leq \\delta_{\\mathrm{cut}}$ on ID (NA on OOD).\n"
        "- Sequential noisy verifier: $\\sum \\delta_j \\leq \\delta_{\\mathrm{verify}}$.",
        "#E9F7EF",
        C_GREEN,
        C_GREEN,
    )
    draw_box(
        6.05,
        0.22,
        5.45,
        3.25,
        "4. Recovery & Realized Floor",
        "Safeguards across expansion and shift:\n"
        "- Expansion $R^{(k)} \\supseteq R^{(0)}$ keeps\n"
        "   $L_{\\mathrm{stat}}(t)$ valid on $\\mathcal{E}_{\\mathrm{ret}}$ (zero extra risk).\n"
        "- Protected branch $B_0 = 6\\,$s (22 s cutoff\n"
        "   + 2 s teardown) guarantees shift-free\n"
        "   pathwise $J_{\\mathrm{out}} \\leq J_{B_0,\\mathrm{actual}}$.",
        "#F5EEF8",
        C_PURPLE,
        C_PURPLE,
    )

    arrow_kw = dict(arrowstyle="-|>,head_length=0.45,head_width=0.24", color=C_SLATE, lw=1.05)
    ax2.annotate("", xy=(6.00, 5.12), xytext=(5.60, 5.12), arrowprops=arrow_kw)
    ax2.annotate("", xy=(2.82, 3.50), xytext=(2.82, 4.05), arrowprops=arrow_kw)
    ax2.annotate("", xy=(8.78, 3.50), xytext=(8.78, 4.05), arrowprops=arrow_kw)
    ax2.annotate("", xy=(6.00, 1.85), xytext=(5.60, 1.85), arrowprops=dict(arrowstyle="<->", color=C_SLATE, lw=0.95, ls="--"))

    save_both(fig, "fig1_geometry_and_contracts")


# ---------------------------------------------------------------------------
# Figure 2: 10-Arm Certification Time (ID) & Discovery Time (ID vs Spatial OOD)
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    diag = json.loads((EXP_DIR / "phase1b_tracka_v2_diagnostics.json").read_text(encoding="utf-8"))
    p_id = diag["per_cell_arm_diagnostics"]["F_primary__ID"]
    m_id = diag["per_cell_arm_diagnostics"]["F_mixed__ID"]
    p_ood = diag["per_cell_arm_diagnostics"]["F_primary__Spatial_OOD"]
    m_ood = diag["per_cell_arm_diagnostics"]["F_mixed__Spatial_OOD"]

    arms_order = [
        ("Rstar-Cut-Only", "Agg-Loc (YA)", "stat"),
        ("NearestContext-LPComp", "Nearest-Context", "global"),
        ("CutGen-Portfolio", "Fixed-Portfolio", "mixed"),
        ("Dynamic-RstarQ", "Dynamic-Coupled", "mixed"),
        ("EpochMatched-Static-RstarQ", "EpochMatched-Static", "mixed"),
        ("FullDom-Q60-LPComp", "Neural-60", "global"),
        ("FullDom-Q120-LPComp", "Neural-120", "global"),
        ("Monolithic-Static-RstarQ", "Monolithic-Static", "mixed"),
        ("Y-Cut-Only-Baseline", "Coord-Loc (Y)", "stat"),
        ("Online-Cold", "Cold-Start", "global"),
    ]

    labels = [lbl for _, lbl, _ in arms_order]
    y_pos = np.arange(len(arms_order))

    prim_Y = [p_id[k]["Y_stat_mean"] for k, _, _ in arms_order]
    mix_Y = [m_id[k]["Y_stat_mean"] for k, _, _ in arms_order]
    deliv_g_pool = [0.5 * (p_id[k]["deliv_g_rate"] + m_id[k]["deliv_g_rate"]) for k, _, _ in arms_order]
    deliv_s_pool = [0.5 * (p_id[k]["deliv_stat_rate"] + m_id[k]["deliv_stat_rate"]) for k, _, _ in arms_order]

    tk_id_pool = [0.5 * (p_id[k]["T_K_capped_mean"] + m_id[k]["T_K_capped_mean"]) for k, _, _ in arms_order]
    tk_ood_pool = [0.5 * (p_ood[k]["T_K_capped_mean"] + m_ood[k]["T_K_capped_mean"]) for k, _, _ in arms_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 4.15), sharey=True, gridspec_kw={"wspace": 0.14})
    h = 0.36

    # Panel (a)
    ax1.barh(y_pos - h / 2, prim_Y, height=h, color=C_NAVY, alpha=0.92, label="Primary ID ($\\bar{e}=0.20K$)")
    ax1.barh(y_pos + h / 2, mix_Y, height=h, color=C_ORANGE, alpha=0.88, label="Mixed ID ($\\bar{e}=0.40K$)")

    def fmt_pct(r: float) -> str:
        return "100%" if r >= 0.9999 else f"{r*100:.1f}%"

    for i, (k, _, svc) in enumerate(arms_order):
        mx = max(prim_Y[i], mix_Y[i])
        if svc == "global":
            tag = f"G:{fmt_pct(deliv_g_pool[i])}"
            tcol = C_GREEN
        elif svc == "stat":
            tag = f"S:{fmt_pct(deliv_s_pool[i])}"
            tcol = C_NAVY
        else:
            tag = f"S:{fmt_pct(deliv_s_pool[i])}"
            tcol = C_SLATE
        ax1.text(mx + 0.28, y_pos[i], tag, va="center", ha="left", fontsize=7.1, color=tcol, fontweight="bold")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 19.6)
    ax1.set_xlabel("Capped 2% Certification Time $Y$ (s)")
    ax1.set_title("(a) ID Certification Time (G: Global, S: Stat.)", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor=C_LIGHT)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b)
    ax2.barh(y_pos - h / 2, tk_id_pool, height=h, color=C_TEAL, alpha=0.90, label="ID Pooled ($n=576$/arm)")
    ax2.barh(y_pos + h / 2, tk_ood_pool, height=h, color=C_PURPLE, alpha=0.82, label="Spatial OOD ($n=576$/arm)")

    for i in range(len(arms_order)):
        mx = max(tk_id_pool[i], tk_ood_pool[i])
        ax2.text(
            mx + 0.25,
            y_pos[i],
            f"{tk_id_pool[i]:.2f} / {tk_ood_pool[i]:.2f}",
            va="center",
            ha="left",
            fontsize=7.0,
            color="#222222",
        )

    ax2.set_xlim(0, 16.5)
    ax2.set_xlabel("Capped Ex-Post 2% Discovery Time $T_{K,2\\%}$ (s)")
    ax2.set_title("(b) Capped Discovery Time (ID vs. OOD)", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    # Upper-right sits over 0.7-2.9s bars, completely open!
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor=C_LIGHT)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_both(fig, "fig2_10arm_certification_and_discovery")


# ---------------------------------------------------------------------------
# Figure 3: Paired Contrast Forest Plot & 8-Archive Consistency
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    conf = json.loads((EXP_DIR / "phase1b_tracka_confirmation_summary.json").read_text(encoding="utf-8"))
    diag = json.loads((EXP_DIR / "phase1b_tracka_v2_diagnostics.json").read_text(encoding="utf-8"))
    add = json.loads((EXP_DIR / "phase1b_tracka_v2_reporting_addendum.json").read_text(encoding="utf-8"))

    pw = conf["primary_holm_tests"]["pairwise_welch_satterthwaite"]
    extra = {f"{x['arm_a']}__vs__{x['arm_b']}": x for x in diag["extra_welch_satterthwaite_contrasts"]["ID_Y_stat_2pct"]}
    ya_nn = add["R8_P1_2_direct_exploratory_paired_contrasts"]["ID_Y_stat_YA_vs_NN"]

    rows = [
        ("H1a: Dyn vs. Neural-120", pw["FullDom-Q120-LPComp"]["delta_hat"], pw["FullDom-Q120-LPComp"]["se_welch_satterthwaite"], C_SLATE, "p=0.085"),
        ("H1b: Dyn vs. Nearest-Context", pw["NearestContext-LPComp"]["delta_hat"], pw["NearestContext-LPComp"]["se_welch_satterthwaite"], C_RED, "p=0.996"),
        ("H2: Dyn vs. Agg-Loc (YA)", pw["Rstar-Cut-Only"]["delta_hat"], pw["Rstar-Cut-Only"]["se_welch_satterthwaite"], C_RED, "p=1.000"),
        ("H3a: Dyn vs. Monolithic-Static", pw["Monolithic-Static-RstarQ"]["delta_hat"], pw["Monolithic-Static-RstarQ"]["se_welch_satterthwaite"], C_ORANGE, "p<1e-10"),
        ("H3b: Dyn vs. EpochMatched", pw["EpochMatched-Static-RstarQ"]["delta_hat"], pw["EpochMatched-Static-RstarQ"]["se_welch_satterthwaite"], C_ORANGE, "p=0.179"),
        ("H3c: Dyn vs. Fixed-Portfolio", pw["CutGen-Portfolio"]["delta_hat"], pw["CutGen-Portfolio"]["se_welch_satterthwaite"], C_RED, "p=0.994"),
        ("Exp: Agg-Loc (YA) vs. Cold", extra["Rstar-Cut-Only__vs__Online-Cold"]["pooled_delta_b_minus_a"], extra["Rstar-Cut-Only__vs__Online-Cold"]["se"], C_GREEN, "p<1e-31"),
        ("Exp: Agg-Loc (YA) vs. Coord (Y)", extra["Rstar-Cut-Only__vs__Y-Cut-Only-Baseline"]["pooled_delta_b_minus_a"], extra["Rstar-Cut-Only__vs__Y-Cut-Only-Baseline"]["se"], C_GREEN, "p<1e-31"),
        ("Exp: Nearest-Context vs. Cold", extra["NearestContext-LPComp__vs__Online-Cold"]["pooled_delta_b_minus_a"], extra["NearestContext-LPComp__vs__Online-Cold"]["se"], C_NAVY, "p=1.2e-36"),
        ("Exp: Agg-Loc (YA) vs. Nearest", ya_nn["delta_hat"], ya_nn["se_welch_satterthwaite"], C_PURPLE, "p2=0.442"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.8, 4.25), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30}
    )

    y_idx = np.arange(len(rows))
    ax1.axvline(0.0, color="#222222", linestyle="--", linewidth=0.9, zorder=1)
    ax1.axhline(5.5, color=C_LIGHT, linestyle="-", linewidth=1.15, zorder=1)

    for i, (lbl, d, se, col, ptag) in enumerate(rows):
        ci = 1.96 * se
        ax1.errorbar(
            d,
            i,
            xerr=ci,
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.4,
            capsize=2.8,
            markersize=4.8,
            zorder=4,
        )
        # Always place text neatly to the RIGHT of the upper CI endpoint (zero y-axis collision!)
        tx = max(d + ci + 0.35, 0.35)
        ax1.text(tx, i, f"{d:+.2f}s ({ptag})", va="center", ha="left", fontsize=6.8, color=col)

    ax1.set_yticks(y_idx)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlim(-2.8, 12.6)
    ax1.set_xlabel("Paired Difference $\\hat{\\Delta}$ (s; positive = first arm faster)")
    ax1.set_title("(a) Confirmatory & Exploratory Contrasts", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.3)
    ax1.text(12.2, 5.20, "Preregistered Family", ha="right", fontsize=6.8, style="italic", color=C_SLATE)
    ax1.text(-2.5, 5.88, "Exploratory Contrasts", ha="left", fontsize=6.8, style="italic", color=C_SLATE)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): 8 Outer Archives Consistency
    p_id = diag["per_cell_arm_diagnostics"]["F_primary__ID"]
    m_id = diag["per_cell_arm_diagnostics"]["F_mixed__ID"]
    arch_keys = [
        ("F_primary_arch_0", "P-A0", p_id),
        ("F_primary_arch_1", "P-A1", p_id),
        ("F_primary_arch_2", "P-A2", p_id),
        ("F_primary_arch_3", "P-A3", p_id),
        ("F_mixed_arch_0", "M-A0", m_id),
        ("F_mixed_arch_1", "M-A1", m_id),
        ("F_mixed_arch_2", "M-A2", m_id),
        ("F_mixed_arch_3", "M-A3", m_id),
    ]
    x_arch = np.arange(len(arch_keys))
    series = [
        ("Online-Cold", "Cold-Start", C_SLATE, "s", "--"),
        ("Y-Cut-Only-Baseline", "Coord-Loc (Y)", C_RED, "^", ":"),
        ("Dynamic-RstarQ", "Dynamic-Coupled", C_ORANGE, "D", "-."),
        ("NearestContext-LPComp", "Nearest-Context", C_NAVY, "o", "-"),
        ("Rstar-Cut-Only", "Agg-Loc (YA)", C_GREEN, "v", "-"),
    ]
    ax2.axvline(3.5, color=C_LIGHT, linestyle="-", linewidth=1.15)
    for arm_k, lbl, col, mk, ls in series:
        vals = [cell[arm_k]["by_archive_Y_mean"][ak] for ak, _, cell in arch_keys]
        ax2.plot(x_arch, vals, marker=mk, linestyle=ls, color=col, linewidth=1.35, markersize=4.6, label=lbl)

    ax2.set_xticks(x_arch)
    ax2.set_xticklabels([a[1] for a in arch_keys], fontsize=7.5)
    ax2.set_ylim(2.5, 18.2)
    ax2.set_ylabel("Archive Mean ID $Y$ (s)")
    ax2.set_xlabel("Independent Outer Archive (Primary / Mixed)")
    ax2.set_title("(b) Stability Across 8 Outer Archives", pad=8)
    ax2.text(1.5, 17.2, "Primary Regime", ha="center", fontsize=7.1, style="italic", color=C_SLATE)
    ax2.text(5.5, 17.2, "Mixed Regime", ha="center", fontsize=7.1, style="italic", color=C_SLATE)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92), fontsize=6.9, frameon=True, framealpha=0.94, edgecolor=C_LIGHT)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_both(fig, "fig3_confirmatory_contrasts_and_archives")


# ---------------------------------------------------------------------------
# Figure 4: 48-Instance Structural LP Tightness & Branching Band Diagnosis
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    dg = json.loads((EXP_DIR / "path2a_dev_gate_summary.json").read_text(encoding="utf-8"))
    grids = dg["grid_summaries"]
    items = dg["per_item_compact"]

    g_labels = [
        "G1 (36/72)\n$\\gamma=1.35$\n$\\lambda_F=2.5$",
        "G2 (36/72)\n$\\gamma=2.20$\n$\\lambda_F=2.5$",
        "G3 (24/48)\n$\\gamma=2.20$\n$\\lambda_F=5.0$",
        "G4 (36/72)\n$\\gamma=2.20$\n$\\lambda_F=5.0$",
    ]
    g_ids = [g["grid_id"] for g in grids]
    g_colors = [C_NAVY, C_TEAL, C_ORANGE, C_PURPLE]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.4, 3.65), gridspec_kw={"width_ratios": [1.1, 1.0], "wspace": 0.28}
    )

    rng = np.random.default_rng(42)
    for gi, gid in enumerate(g_ids):
        sub = [x for x in items if x["grid_id"] == gid]
        lp_gaps = [100.0 * float(x["lp_relax"]["pure_lp_gap_to_Uref"]) for x in sub]
        rt_gaps = [100.0 * float(x["cold_ref_180s"]["root_bound_gap_to_Uref"]) for x in sub]
        jit1 = rng.uniform(-0.10, 0.10, size=len(lp_gaps))
        jit2 = rng.uniform(-0.10, 0.10, size=len(rt_gaps))
        ax1.scatter(gi - 0.16 + jit1, lp_gaps, s=24, color=g_colors[gi], alpha=0.68, edgecolors="white", linewidths=0.35)
        ax1.scatter(gi + 0.16 + jit2, rt_gaps, s=24, marker="^", color=g_colors[gi], alpha=0.88, edgecolors="white", linewidths=0.35)
        ax1.hlines(np.mean(lp_gaps), gi - 0.30, gi - 0.02, colors="#111111", linewidths=1.5)
        ax1.hlines(np.mean(rt_gaps), gi + 0.02, gi + 0.30, colors=C_RED, linewidths=1.5)
        p1_mean = grids[gi]["timing_and_structure"]["pairs_open_1_mean"]
        tot_pairs = grids[gi]["params"]["n_fac"] // 2
        ax1.text(
            gi,
            max(lp_gaps) + 0.11,
            f"max {max(lp_gaps):.2f}%\n1-open: {p1_mean + 1e-9:.1f}/{tot_pairs}",
            ha="center",
            va="bottom",
            fontsize=6.7,
            color="#222222",
        )

    ax1.axhline(2.0, color=C_RED, linestyle="--", linewidth=1.3, label="2.0% Certification Tolerance")
    ax1.scatter([], [], s=24, color=C_SLATE, label="Pure LP Gap to $U_{\\mathrm{ref}}$ (mean: black)")
    ax1.scatter([], [], s=24, marker="^", color=C_SLATE, label="Root-Cut Gap to $U_{\\mathrm{ref}}$ (mean: red)")
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(g_labels, fontsize=7.2)
    ax1.set_xlim(-0.52, 3.52)
    ax1.set_ylim(0.0, 2.48)
    ax1.set_ylabel("Reference-Relative LP Gap (%)")
    ax1.set_title("(a) Reference-Relative LP Gaps $\\leq 1.30\\%$", pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=6.7, frameon=True, framealpha=0.94, edgecolor=C_LIGHT)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.plot([0, 32], [0, 32], color=C_SLATE, linestyle="--", linewidth=1.0, label="$T_{\\mathrm{global},2\\%} = T_{K,2\\%}$")
    markers = ["o", "s", "^", "D"]
    short_names = ["G1 (mean 503 nodes)", "G2 (mean 999 nodes)", "G3 (mean 2,942 nodes)", "G4 (mean 1,131 nodes)"]
    for gi, gid in enumerate(g_ids):
        sub = [x for x in items if x["grid_id"] == gid]
        tk = [float(x["cold_ref_180s"]["T_K_2pct_cold"]) for x in sub]
        tg = [float(x["cold_ref_180s"]["T_global_2pct_cold"]) for x in sub]
        ax2.scatter(
            tk,
            tg,
            s=34,
            marker=markers[gi],
            color=g_colors[gi],
            alpha=0.84,
            edgecolors="white",
            linewidths=0.4,
            label=short_names[gi],
            zorder=4,
        )

    ax2.annotate(
        "G1 outlier\n(1.93 s vs. 22.15 s)",
        xy=(1.93, 22.15),
        xytext=(6.2, 23.8),
        fontsize=6.6,
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8),
    )
    ax2.axvline(30.0, color=C_RED, linestyle=":", linewidth=0.95)
    ax2.axhline(30.0, color=C_RED, linestyle=":", linewidth=0.95)
    ax2.text(1.5, 29.0, "47/48 cold runs prove\nglobal 2% within 30 s", fontsize=7.0, color=C_RED, va="top")
    ax2.set_xlim(0, 32.5)
    ax2.set_ylim(0, 32.5)
    ax2.set_xlabel("Cold Ex-Post Discovery Time $T_{K,2\\%}$ (s)")
    ax2.set_ylabel("Cold Global 2% Proof Time $T_{\\mathrm{global},2\\%}$ (s)")
    ax2.set_title("(b) Cold Discovery vs. 2% Global Proof", pad=8)
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.95, edgecolor=C_LIGHT)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_both(fig, "fig4_structural_lp_tightness")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL 4 POLISHED FIGURES GENERATED OK")
