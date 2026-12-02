#!/usr/bin/env python3
"""Generate publication-grade vector figures (Figures 1-3) for the unified Operations Research manuscript.

Figure 1(a) presents illustrative schematic solver trajectories paired with Figure 1(b)'s guarantee-account diagram;
Figures 2 and 3 are generated directly from sealed experimental JSON ledgers in `experiments/`.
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
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.2,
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
# Figure 1: Where Localization vs. Stopping Acts & Four Separated Guarantee Accounts
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [0.95, 1.52], "wspace": 0.14}
    )

    # Panel (a): Conceptual trajectory diagram showing pre-search localization vs. fixed-trajectory early stopping
    t = np.linspace(0.0, 30.0, 300)
    u_full = 1.0 + 0.14 * np.exp(-0.22 * t) + 0.015 * np.exp(-0.04 * t)
    l_full = 1.0 - 0.084 * np.exp(-0.065 * t)
    u_loc = 1.0 + 0.075 * np.exp(-0.72 * t) + 0.004 * np.exp(-0.12 * t)
    l_loc = 1.0 - 0.055 * np.exp(-0.34 * t)

    ax1.axhline(1.02, color="#666666", linestyle=":", linewidth=1.0, zorder=1)
    ax1.axhline(1.00, color="#222222", linestyle="-", linewidth=0.7, alpha=0.5, zorder=1)
    ax1.text(29.6, 1.022, "$1.02\\,z^\\star$", ha="right", va="bottom", fontsize=7.0, color="#555555")
    ax1.text(29.6, 0.996, "$z^\\star$", ha="right", va="top", fontsize=7.0, color="#444444")

    ax1.plot(t, u_full, color=C_SLATE, linewidth=1.45, linestyle="--", label="Full-domain $U_{\\mathrm{full}}(t)$")
    ax1.plot(t, l_full, color=C_SLATE, linewidth=1.15, linestyle=":", alpha=0.8, label="Full-domain $L_{\\mathrm{full}}(t)$")
    ax1.plot(t, u_loc, color=C_NAVY, linewidth=1.75, label="Localized $U_R(t)$ (new path)")
    ax1.plot(t, l_loc, color=C_GREEN, linewidth=1.35, linestyle="-.", label="Restricted dual $L_R(t)$")

    t_disc_loc = float(t[np.argmax(u_loc <= 1.02)])
    t_disc_full = float(t[np.argmax(u_full <= 1.02)])
    t_cert_loc = float(t[np.argmax(u_loc <= (1.02 / 1.01) * l_loc)])
    t_stop_cs = min(22.0, t_disc_full + 4.5)

    ax1.scatter([t_disc_loc], [1.02], color=C_NAVY, s=42, zorder=6)
    ax1.scatter([t_disc_full], [1.02], color=C_ORANGE, s=42, zorder=6)
    ax1.scatter([t_cert_loc], [np.interp(t_cert_loc, t, u_loc)], color=C_GREEN, marker="D", s=46, zorder=7)
    ax1.scatter([t_stop_cs], [np.interp(t_stop_cs, t, u_full)], color=C_ORANGE, marker="s", s=42, zorder=7)

    ax1.axvspan(0.0, t_disc_full, color="#FEF5E7", alpha=0.55, zorder=0)
    ax1.annotate(
        "Pre-search $R_{\\hat{m}}(C)$\nshifts discovery earlier",
        xy=(t_disc_loc, 1.02),
        xytext=(7.6, 1.128),
        fontsize=6.7,
        color=C_NAVY,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9),
    )
    ax1.annotate(
        "First qualifying incumbent\non this trajectory",
        xy=(t_disc_full, 1.02),
        xytext=(16.8, 1.102),
        fontsize=6.4,
        color=C_ORANGE,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9),
    )
    ax1.annotate(
        "Scoped cert.\n$U_R \\leq \\frac{1.02}{1.01} L_R$",
        xy=(t_cert_loc, np.interp(t_cert_loc, t, u_loc)),
        xytext=(12.5, 0.972),
        fontsize=6.4,
        color=C_GREEN,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9),
    )
    ax1.annotate(
        "Conformal\nearly stop",
        xy=(t_stop_cs, np.interp(t_stop_cs, t, u_full)),
        xytext=(24.2, 1.068),
        fontsize=6.5,
        color=C_ORANGE,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9),
    )

    ax1.set_xlim(0.0, 30.0)
    ax1.set_ylim(0.905, 1.165)
    ax1.set_xlabel("Online Wall-Clock Time $t$ (s)")
    ax1.set_ylabel("Objective / Bound Relative to $z^\\star$")
    ax1.set_title("(a) Schematic: Pre-Search Localization vs. Stopping", pad=8)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor=C_LIGHT, fontsize=6.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Four Separated Guarantee Accounts (generous box widths, crisp line wraps, ZERO overflow)
    ax2.set_xlim(0.0, 12.6)
    ax2.set_ylim(0.0, 6.6)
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
        ax2.text(x + 0.18, y + h - 0.18, title, fontsize=7.2, fontweight="bold", color=title_color, va="top")
        ax2.text(x + 0.18, y + h - 0.56, body, fontsize=6.2, color="#222222", va="top", linespacing=1.28)

    draw_box(
        0.10,
        4.10,
        5.90,
        2.28,
        "1. Set Retention (Thm. 1, Cor. 1-2)",
        "Frozen nested domains $\\{R_m(C)\\}$ on $\\mathcal{H}_{\\mathrm{trn}}$.\n"
        "Verified probe/witness min $\\bar{m}_i \\geq m_i^\\star$ on $\\mathcal{H}_{\\mathrm{cal}}$.\n"
        "Split-conformal $\\delta_{\\mathrm{cut}}=0.05$ ($k=58$, cov. $\\geq 58/61$)\n"
        "and PAC archive-conditional retention.",
        "#EBF5FB",
        C_NAVY,
        C_NAVY,
    )
    draw_box(
        6.60,
        4.10,
        5.90,
        2.28,
        "2. Primal Discovery Floor (Thm. 4)",
        "Fixed-trajectory stopping obeys capped floor\n"
        "$\\mathbb{E}[\\min(\\hat{\\tau},B)] \\geq \\int_0^B [\\mathbb{P}(T^\\star>t)-\\alpha]_+\\,dt$.\n"
        "Pre-search $R_{\\hat{m}}(C)$ alters the search trajectory.",
        "#FEF5E7",
        C_ORANGE,
        C_ORANGE,
    )
    draw_box(
        0.10,
        0.20,
        5.90,
        3.35,
        "3. Scoped Certification (Thm. 3a-b)",
        "Strict $\\tau=30\\,$s clock; separates risk vs. delivery:\n"
        "- Full-domain: deterministic global 2% proof\n"
        "   $U_t \\leq 1.02 L_{\\mathrm{det}}(t)$ (exchangeability-free).\n"
        "- Restricted $R$: $U_t \\leq (1.02/1.01) L_R$\n"
        "   $\\Rightarrow$ marginal false-issuance $\\leq \\delta_{\\mathrm{cut}}$ on ID.\n"
        "- Monotone expansion keeps $L_{\\mathrm{stat}}(t)$ valid.",
        "#E9F7EF",
        C_GREEN,
        C_GREEN,
    )
    draw_box(
        6.60,
        0.20,
        5.90,
        3.35,
        "4. Shift Recovery & $B_0$ (Thm. 3c)",
        "Protected full-domain branch $B_0$ (5-6 s):\n"
        "- Pathwise incumbent floor $J_{\\mathrm{out}} \\leq J_{B_0,\\mathrm{actual}}$\n"
        "   under arbitrary OOD distribution shift.\n"
        "- Forward-only trigger $L_R(t) > U_{\\mathrm{full}}(B_0)$\n"
        "   suppresses invalid restricted certificates\n"
        "   while allowing early full-domain proofs.",
        "#F5EEF8",
        C_PURPLE,
        C_PURPLE,
    )

    arrow_kw = dict(arrowstyle="-|>,head_length=0.45,head_width=0.24", color=C_SLATE, lw=1.05)
    ax2.annotate("", xy=(6.54, 5.24), xytext=(6.06, 5.24), arrowprops=arrow_kw)
    ax2.annotate("", xy=(3.05, 3.60), xytext=(3.05, 4.05), arrowprops=arrow_kw)
    ax2.annotate("", xy=(9.55, 3.60), xytext=(9.55, 4.05), arrowprops=arrow_kw)
    ax2.annotate("", xy=(6.54, 1.88), xytext=(6.06, 1.88), arrowprops=dict(arrowstyle="<->", color=C_SLATE, lw=0.95, ls="--"))

    save_both(fig, "fig1_localization_vs_stopping")


# ---------------------------------------------------------------------------
# Figure 2: Study 2 Signed Within-Family Contrasts (Sign Reversal) & 10-Arm MMCN Breakdown
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    mmcn = json.loads((EXP_DIR / "optionc_study2b_mmcn_confirmation_summary.json").read_text(encoding="utf-8"))
    mcnf = json.loads((EXP_DIR / "optionc_study2a_mcnf_confirmation_summary.json").read_text(encoding="utf-8"))

    t_crit_47 = 2.0117405137297656

    def paired_ci(summary_doc, arm_a, arm_b):
        ya = np.asarray(summary_doc["target_id_vectors"][arm_a]["y_primary"], dtype=float)
        yb = np.asarray(summary_doc["target_id_vectors"][arm_b]["y_primary"], dtype=float)
        d = yb - ya
        mu = float(np.mean(d))
        se = float(np.std(d, ddof=1) / np.sqrt(d.size))
        return mu, t_crit_47 * se

    rows = [
        ("EB vs. CS-Warm\n(MMCN_P1)", *paired_ci(mmcn, "OptSet-Coord-EB", "CS-WarmLocPred"), C_NAVY, "primary"),
        ("EB vs. CS-Warm\n(MCNF_B)", *paired_ci(mcnf, "OptSet-Coord-EB", "CS-WarmLocPred"), C_RED, "primary"),
        ("EB vs. Nearest-Ctx\n(MMCN_P1)", *paired_ci(mmcn, "OptSet-Coord-EB", "Nearest-Context"), C_NAVY, "primary"),
        ("EB vs. Nearest-Ctx\n(MCNF_B)", *paired_ci(mcnf, "OptSet-Coord-EB", "Nearest-Context"), C_RED, "primary"),
        ("Equiv vs. CS-Warm\n(MMCN_P1, zero-arc-ID)", *paired_ci(mmcn, "OptSet-Coord-Equiv", "CS-WarmLocPred"), C_TEAL, "primary"),
        ("OptSet-EB vs. Witness-EB\n(MMCN_P1, secondary)", *paired_ci(mmcn, "OptSet-Coord-EB", "Witness-Coord-EB"), C_GREEN, "sec"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.8, 4.15), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.48}
    )

    y_pos = np.arange(len(rows))
    ax1.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0, zorder=1)
    for i, (lbl, mu, hw, col, kind) in enumerate(rows):
        mk = "D" if kind == "sec" else "o"
        ax1.errorbar(
            mu, i, xerr=hw, fmt=mk, color=col, ecolor=col, elinewidth=1.45,
            capsize=3.2, markersize=5.4, zorder=4
        )
        if mu >= 0:
            ax1.text(mu + hw + 0.35, i, f"+{mu:.2f} s", va="center", ha="left", fontsize=7.1, color=col, fontweight="bold")
        else:
            ax1.text(mu - hw - 0.35, i, f"{mu:.2f} s", va="center", ha="right", fontsize=7.1, color=col, fontweight="bold")

    ax1.axhline(4.5, color=C_LIGHT, linestyle="-", linewidth=0.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.3)
    ax1.invert_yaxis()
    ax1.set_xlim(-9.0, 19.0)
    ax1.set_xlabel("Mean Within-Target Saving in $Y_{\\mathrm{primary}}$ (s, 95% CI, $n=48$)")
    ax1.set_title("(a) Cross-Regime Sign Reversal & Set-Oracle Gain", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    arms_order = [
        ("OptSet-Coord-Equiv", "OptSet-Coord-Equiv"),
        ("OptSet-Coord-EB", "OptSet-Coord-EB"),
        ("LP-Thresh-1e-4", "LP-Thresh-1e-4 (uncal.)"),
        ("Witness-Coord-EB", "Witness-Coord-EB"),
        ("OptSet-Coord-EB+B0", "OptSet-Coord-EB+B0"),
        ("CS-WarmLocPred", "CS-WarmLocPred"),
        ("Nearest-Context", "Nearest-Context"),
        ("Cold-Start", "Cold-Start"),
        ("OptSet-LPThresh", "OptSet-LPThresh"),
        ("CS-Cold", "CS-Cold"),
    ]
    id_arms = mmcn["by_split"]["test_id"]["arms"]
    yp = [id_arms[k]["y_primary_mean_s"] for k, _ in arms_order]
    td = [id_arms[k]["t_disc_uref_mean_s"] for k, _ in arms_order]
    good = [id_arms[k]["B30"]["delivered_good_rate"] * 100.0 for k, _ in arms_order]
    bad = [id_arms[k]["B30"]["n_bad"] for k, _ in arms_order]

    y2 = np.arange(len(arms_order))
    h = 0.36
    bar_cols = [
        C_TEAL if k == "OptSet-Coord-Equiv" else
        C_NAVY if k in ("OptSet-Coord-EB", "OptSet-Coord-EB+B0") else
        C_RED if k == "LP-Thresh-1e-4" else
        C_GREEN if k == "Witness-Coord-EB" else
        C_ORANGE if k in ("CS-WarmLocPred", "CS-Cold") else
        C_SLATE
        for k, _ in arms_order
    ]
    ax2.barh(y2 - h / 2, yp, height=h, color=bar_cols, alpha=0.90, label="$Y_{\\mathrm{primary}}$ (s)")
    ax2.barh(y2 + h / 2, td, height=h, color="#BDC3C7", edgecolor="#555555", linewidth=0.5, label="Optimistic $T_{\\mathrm{disc}}^{U_{\\mathrm{ref}}}$ (s)")

    for i, (k, _) in enumerate(arms_order):
        tag = f"{good[i]:.0f}%G" + (f", {bad[i]} BAD" if bad[i] > 0 else "")
        tcol = C_RED if bad[i] >= 6 else (C_NAVY if bad[i] == 0 and good[i] >= 95 else "#333333")
        ax2.text(
            yp[i] + 0.35, y2[i] - h / 2, f"{yp[i]:.2f}s ({tag})",
            va="center", ha="left", fontsize=6.7, color=tcol,
            fontweight="bold" if bad[i] >= 6 or k in ("OptSet-Coord-EB", "OptSet-Coord-Equiv") else "normal"
        )

    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl in arms_order], fontsize=7.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 32.5)
    ax2.set_xlabel("Mean Capped Time on MMCN_P1 ID (s, $n=48$ targets)")
    ax2.set_title("(b) MMCN_P1 Ten-Arm Latency, Discovery & Safety", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    # Upper-right sits cleanly over the short 6.9-8.3s top bars!
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor=C_LIGHT, fontsize=7.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_both(fig, "fig2_study2_contrasts_and_arms")


# ---------------------------------------------------------------------------
# Figure 3: Three-Regime Empirical Synthesis & Study 2 ID/OOD Safety-Delivery Frontier
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    cflp_diag = json.loads((EXP_DIR / "phase1b_tracka_v2_diagnostics.json").read_text(encoding="utf-8"))
    mmcn = json.loads((EXP_DIR / "optionc_study2b_mmcn_confirmation_summary.json").read_text(encoding="utf-8"))
    mcnf = json.loads((EXP_DIR / "optionc_study2a_mcnf_confirmation_summary.json").read_text(encoding="utf-8"))

    p_id = cflp_diag["per_cell_arm_diagnostics"]["F_primary__ID"]
    m_id = cflp_diag["per_cell_arm_diagnostics"]["F_mixed__ID"]
    cflp_cold = 0.5 * (p_id["Online-Cold"]["Y_stat_mean"] + m_id["Online-Cold"]["Y_stat_mean"])
    cflp_nn = 0.5 * (p_id["NearestContext-LPComp"]["Y_stat_mean"] + m_id["NearestContext-LPComp"]["Y_stat_mean"])
    cflp_loc = 0.5 * (p_id["Rstar-Cut-Only"]["Y_stat_mean"] + m_id["Rstar-Cut-Only"]["Y_stat_mean"])

    mc_id = mcnf["by_split"]["test_id"]["arms"]
    mm_id = mmcn["by_split"]["test_id"]["arms"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.0, 3.95), gridspec_kw={"width_ratios": [1.08, 1.08], "wspace": 0.42}
    )

    # Panel (a): Three-Regime Empirical Synthesis
    regimes = [
        "Study 1: CFLP\n(LP $\\leq$1.3%)",
        "Study 2A: MCNF_B\n(LP 12.1%, 78% acc)",
        "Study 2B: MMCN_P1\n(LP 8.4%, 94% acc)",
    ]
    x = np.arange(len(regimes)) * 1.24
    w = 0.22

    cold_vals = [cflp_cold, mc_id["Cold-Start"]["y_primary_mean_s"], mm_id["Cold-Start"]["y_primary_mean_s"]]
    nn_vals = [cflp_nn, mc_id["Nearest-Context"]["y_primary_mean_s"], mm_id["Nearest-Context"]["y_primary_mean_s"]]
    cs_vals = [np.nan, mc_id["CS-WarmLocPred"]["y_primary_mean_s"], mm_id["CS-WarmLocPred"]["y_primary_mean_s"]]
    loc_vals = [cflp_loc, mc_id["OptSet-Coord-EB"]["y_primary_mean_s"], mm_id["OptSet-Coord-EB"]["y_primary_mean_s"]]

    ax1.bar(x - 1.5 * w, cold_vals, width=w, color=C_SLATE, alpha=0.85, label="Cold-Start")
    ax1.bar(x - 0.5 * w, nn_vals, width=w, color=C_TEAL, alpha=0.90, label="Nearest-Context")
    ax1.bar(x[1:] + 0.5 * w, cs_vals[1:], width=w, color=C_ORANGE, alpha=0.90, label="CS-WarmLocPred")
    ax1.bar(x + 1.5 * w, loc_vals, width=w, color=C_NAVY, alpha=0.95, label="Conformal Loc.")

    for idx, val in enumerate(cold_vals):
        ax1.text(x[idx] - 1.5 * w, val + 0.45, f"{val:.1f}", ha="center", va="bottom", fontsize=6.1, color=C_SLATE)
    for idx, val in enumerate(nn_vals):
        if idx == 1:
            ax1.annotate(
                f"{val:.1f}",
                xy=(x[idx] - 0.5 * w, val),
                xytext=(x[idx] - 0.5 * w, val + 2.55),
                ha="center", va="bottom", fontsize=6.1, color=C_TEAL, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.55, shrinkA=0, shrinkB=1),
            )
        else:
            ax1.text(x[idx] - 0.5 * w, val + 0.45, f"{val:.1f}", ha="center", va="bottom", fontsize=6.1, color=C_TEAL, fontweight="bold")
    for idx in (1, 2):
        y_off = 1.65 if idx == 2 else 0.45
        ax1.text(x[idx] + 0.5 * w, cs_vals[idx] + y_off, f"{cs_vals[idx]:.1f}", ha="center", va="bottom", fontsize=6.1, color=C_ORANGE)
    for idx, val in enumerate(loc_vals):
        ax1.text(x[idx] + 1.5 * w, val + 0.45, f"{val:.1f}", ha="center", va="bottom", fontsize=6.4, color=C_NAVY, fontweight="bold")

    ax1.text(x[0] + 0.5 * w, 1.0, "N/A", ha="center", va="bottom", fontsize=6.2, color="#777777", style="italic")
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=7.1)
    ax1.set_xlim(-0.62, x[-1] + 0.62)
    ax1.set_ylim(0, 35.5)
    ax1.set_ylabel("Mean ID Capped Certification Time (s)")
    ax1.set_title("(a) Frontier Performance Across Three Regimes", pad=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor=C_LIGHT, fontsize=6.8, ncol=2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Study 2 Observed BAD Rate (%) across ID and worst-OOD slices
    arms_s = [
        ("OptSet-Coord-EB+B0", "OptSet-EB+B0"),
        ("OptSet-Coord-EB", "OptSet-EB"),
        ("OptSet-Coord-Equiv", "OptSet-Equiv"),
        ("CS-WarmLocPred", "CS-Warm"),
        ("CS-Cold", "CS-Cold"),
        ("LP-Thresh-1e-4", "LP-Thresh (uncal.)"),
    ]
    mm_id_bad = [100.0 * mmcn["by_split"]["test_id"]["arms"][k]["B30"]["n_bad"] / 96.0 for k, _ in arms_s]
    mc_id_bad = [100.0 * mcnf["by_split"]["test_id"]["arms"][k]["B30"]["n_bad"] / 96.0 for k, _ in arms_s]
    mm_ood_bad = [
        100.0 * max(
            mmcn["by_split"]["test_ood_corridor_surge"]["arms"][k]["B30"]["n_bad"],
            mmcn["by_split"]["test_ood_cost_shift"]["arms"][k]["B30"]["n_bad"],
        ) / 24.0
        for k, _ in arms_s
    ]
    mc_ood_bad = [
        100.0 * max(
            mcnf["by_split"]["test_ood_demand_shift"]["arms"][k]["B30"]["n_bad"],
            mcnf["by_split"]["test_ood_cost_shift"]["arms"][k]["B30"]["n_bad"],
        ) / 24.0
        for k, _ in arms_s
    ]

    y3 = np.arange(len(arms_s))
    bh = 0.25
    ax2.axvline(5.0, color=C_RED, linestyle=":", linewidth=1.1, zorder=1)
    ax2.text(5.8, 3.62, "5% ID nominal $\\delta$", fontsize=6.6, color=C_RED, va="center")

    ax2.barh(y3 - bh, mm_id_bad, height=bh, color=C_NAVY, alpha=0.90, label="MMCN ID ($n=96$ blocks)")
    ax2.barh(y3, mm_ood_bad, height=bh, color=C_ORANGE, alpha=0.88, label="MMCN worst OOD ($n=24$)")
    ax2.barh(y3 + bh, mc_ood_bad, height=bh, color=C_RED, alpha=0.85, label="MCNF worst OOD ($n=24$)")

    for i in range(len(arms_s)):
        mx_plotted = max(mm_id_bad[i], mm_ood_bad[i], mc_ood_bad[i])
        mx_all6 = max(mx_plotted, mc_id_bad[i])
        if mx_all6 == 0.0:
            ax2.text(0.8, y3[i], "0.0% across all 6 slices", va="center", ha="left", fontsize=6.7, color=C_GREEN, fontweight="bold")
        else:
            ax2.text(mx_plotted + 0.8, y3[i], f"max {mx_plotted:.1f}%", va="center", ha="left", fontsize=6.8, color="#222222", fontweight="bold" if mx_plotted >= 12 else "normal")

    ax2.set_yticks(y3)
    ax2.set_yticklabels([lbl for _, lbl in arms_s], fontsize=7.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 56.0)
    ax2.set_xlabel("Observed Invalid-Certificate Rate BAD (%)")
    ax2.set_title("(b) Study 2 Safety: ID & Worst-Shift BAD Rates", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(loc="center right", frameon=True, framealpha=0.95, edgecolor=C_LIGHT, fontsize=6.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_both(fig, "fig3_three_regime_and_safety")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("All Study 2 integrated main-text figures regenerated cleanly.")
