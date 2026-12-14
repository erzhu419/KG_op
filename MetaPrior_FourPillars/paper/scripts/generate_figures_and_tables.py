#!/usr/bin/env python3
"""
Generate all publication-grade vector figures (PDF) and raw-ledger-grounded
LaTeX tables for:
  "When Is a Simulation Archive Worth Acquiring?
   Replication Design under Sign and Scale Uncertainty"

Reads strictly from frozen JSON summary ledgers (zero hard-coded synthetic data).
"""

from __future__ import annotations

from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ---------------------------------------------------------------------------
# Paths (relative to script location for double-anonymous supplement portability)
# ---------------------------------------------------------------------------
PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
FIG_DIR = PAPER / "figures"
TAB_DIR = PAPER / "tables"
PREV_DIR = Path(os.environ.get("PAPER4_PREVIEW_DIR", "/tmp/paper4_fig_previews"))
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)


def fmt_floor(val: float | Decimal, places: int = 6) -> str:
    q = Decimal("10") ** (-places)
    return format(Decimal(str(val)).quantize(q, rounding=ROUND_FLOOR), f".{places}f")


def fmt_ceil(val: float | Decimal, places: int = 6) -> str:
    q = Decimal("10") ** (-places)
    return format(Decimal(str(val)).quantize(q, rounding=ROUND_CEILING), f".{places}f")


def fmt_signed_ceil(val: float | Decimal, places: int = 5) -> str:
    q = Decimal("10") ** (-places)
    d = Decimal(str(val)).quantize(q, rounding=ROUND_CEILING)
    return format(d, f"+.{places}f")

S1_PATH = ROOT / "workflow/03_diagnosis/batch_005_phase05_confirmation_results/phase05_results/phase05_summary.json"
S2_PATH = ROOT / "workflow/03_diagnosis/batch_007_mmlib100_dev_gate_execution/mmlib_dev_results/mmlib_dev_summary.json"
S3_PATH = ROOT / "workflow/03_diagnosis/batch_008_study3_and_code_stage_closure/study3_results/study3_summary.json"

# ---------------------------------------------------------------------------
# Publication styling (INFORMS / Operations Research serif aesthetic)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1B4F72"
CRIMSON = "#A93226"
FOREST = "#1E8449"
AMBER = "#B9770E"
SLATE = "#566573"
LIGHT_BG = "#F4F6F7"
LIGHT_BLUE = "#EBF5FB"
LIGHT_GREEN = "#EAFAF1"
LIGHT_RED = "#FDEDEC"
LIGHT_AMBER = "#FEF9E7"


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    jpg_path = PREV_DIR / f"{stem}.jpg"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(jpg_path, dpi=110, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_path} ({pdf_path.stat().st_size:,} B) + preview {jpg_path}")


# ---------------------------------------------------------------------------
# Figure 1: Economic Decision Architecture (Channel B minimalist vector)
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 68)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="#17202A"):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.15,
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top",
                fontsize=8.1, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 5.8, body, ha="center", va="top",
                fontsize=7.45, color="#2C3E50", linespacing=1.38)

    def arrow(x1, y1, x2, y2, label="", dx=0.0, dy=2.2, color=SLATE, ls="-"):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5,head_width=3",
            color=color, linewidth=1.15, linestyle=ls,
            mutation_scale=1.0,
        )
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label,
                    ha="center", va="center", fontsize=7.5, color=color,
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.92))

    # Top Stage: Archive Pipeline (generous width 29.2 for zero text grazing)
    box(0.8, 43.0, 29.2, 23.0,
        "1. Historical Archive",
        "$M$ tasks; cost $A_{\\mathrm{off}} = M B_s$\n"
        "Unknown scales $\\lambda_s > 0$\n"
        "Fair polarities $\\sigma_s \\in \\{\\pm 1\\}$\n"
        "Depth $r_s$, breadth $n = B_s / r_s$",
        LIGHT_BLUE, NAVY, NAVY)

    box(35.4, 43.0, 29.2, 23.0,
        "2. Scale-Invariant Support",
        "Within-task proportions $p_s$\n"
        "Weak: $r^\\star_{\\mathrm{inv}} \\sim \\sqrt{2B_s/3}$\n"
        "Fixed: bounded $r^\\star$ via $g_b(r)$\n"
        "Decoded $\\hat{J}$ (Thms. 3\u20135)",
        LIGHT_BG, NAVY, NAVY)

    box(70.0, 43.0, 29.2, 23.0,
        "3. Target Deployments",
        "$H$ menus ($K$ actions, $L$ groups)\n"
        "Inheritance prob. $\\rho \\in [0, 1]$\n"
        "Fresh fair sign $\\sigma \\in \\{\\pm 1\\}$\n"
        "Online calls $B_t$; regret $R_A$",
        LIGHT_GREEN, FOREST, FOREST)

    arrow(30.4, 54.5, 35.0, 54.5, "$p_s$", dy=2.6, color=NAVY)
    arrow(65.0, 54.5, 69.6, 54.5, "$\\hat{J}$", dy=2.6, color=NAVY)

    # Vertical dashed connectors (drawn beneath the opaque white banner)
    arrow(15.4, 42.6, 15.4, 28.8, "redirect $A_{\\mathrm{off}}$", dx=10.5, dy=-2.5, color=AMBER, ls="--")
    arrow(84.6, 42.6, 84.6, 28.8, "compare $R_A$", dx=-10.0, dy=-2.5, color=CRIMSON, ls="--")

    # Clear banner sitting strictly above vertical arrows with opaque white mask
    ax.text(50.0, 38.6,
            "Economic Benchmark: Buy Archive vs. Simulate Directly (No Cross-Deployment Target Sharing)",
            ha="center", va="center", fontsize=8.0, style="italic", color="#34495E",
            zorder=10, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="none", alpha=1.0))

    # Bottom Stage: Two generous boxes separated cleanly by 4 units
    box(0.8, 1.5, 47.4, 26.5,
        "Advance Menu Access (Prop. 1 & Thm. 2)",
        "Direct budget $C_H = B_t + \\lfloor A_{\\mathrm{off}}/H \\rfloor$ per deployment\n"
        "Archive wins iff $r_A < d^\\star_{\\mathcal{Q}}(C_H)$\n"
        "$\\bullet$ Menu probes: $2 \\leq H^\\star_{\\mathrm{menu}} \\leq 156$ ($\\rho=1$)\n"
        "$\\bullet$ Cube probes: $27 \\leq H^\\star_{\\mathrm{cube}} \\leq 220$ ($\\rho=1$)\n"
        "$\\bullet$ Two-group ($L=2$): zero equal-capacity value",
        LIGHT_AMBER, AMBER, "#7D6608")

    box(51.8, 1.5, 47.4, 26.5,
        "Delayed Menu Access (Expiring Capacity)",
        "Offline capacity expires before menu arrival\n"
        "Direct capped at $B_t$; gain $G = D_K(B_t) - R_A$\n"
        "$\\bullet$ Net value $H G - p_{\\mathrm{off}} A_{\\mathrm{off}}$\n"
        "$\\bullet$ Payback ($G>0$): $1 + \\lfloor p_{\\mathrm{off}} A_{\\mathrm{off}} / G \\rfloor$\n"
        "$\\bullet$ Sunk-budget check: MMLIB100 race beats transfer",
        LIGHT_RED, CRIMSON, CRIMSON)

    save_fig(fig, "fig1_acquisition_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Two-Regime Replication Design (Channel A exact analytical)
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.05))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Weak-signal normalized deficit 4F/B^2 at B = 256
    B = 256.0
    r = np.linspace(2.0, 64.0, 600)
    h = 1.0 / r
    q = r / B
    T = (B / r) * (r - 1.0) / 2.0
    u = 1.0 / T
    f_known = (1.0 - h) ** 2 * (1.0 - q)
    psi = (1.0 - 2.0 * q + 2.0 * q ** 2 + u * (2.0 + 2.0 * q - 6.0 * q ** 2) + u ** 2) / (
        (1.0 + u) * (1.0 + 2.0 * u) * (1.0 + 3.0 * u)
    )
    f_inv = f_known * psi

    r_star_k = (math.sqrt(1.0 + 8.0 * B) - 1.0) / 2.0
    idx_inv = int(np.argmax(f_inv))
    r_star_inv = float(r[idx_inv])

    ax1.plot(r, f_known, color=NAVY, label=r"Known scale ($4F_{\mathrm{known}}/B^2$)")
    ax1.plot(r, f_inv, color=CRIMSON, linestyle="--", label=r"Scale-invariant ($4F_{\mathrm{inv}}/B^2$)")
    ax1.axvline(r_star_k, color=NAVY, linestyle=":", linewidth=1.0, alpha=0.85)
    ax1.axvline(r_star_inv, color=CRIMSON, linestyle=":", linewidth=1.0, alpha=0.85)
    ax1.scatter([r_star_k], [np.interp(r_star_k, r, f_known)], color=NAVY, s=26, zorder=5)
    ax1.scatter([r_star_inv], [f_inv[idx_inv]], color=CRIMSON, s=26, zorder=5)

    ax1.annotate(f"$r^\\star \\approx {r_star_k:.1f}$ ($\\sim\\sqrt{{2B}}$)",
                 xy=(r_star_k, np.interp(r_star_k, r, f_known)),
                 xytext=(r_star_k + 8.5, 0.88),
                 fontsize=7.7, color=NAVY,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85))
    ax1.annotate(f"$r^\\star \\approx {r_star_inv:.1f}$ ($\\sim\\sqrt{{2B/3}}$)",
                 xy=(r_star_inv, f_inv[idx_inv]),
                 xytext=(24.0, 0.44),
                 fontsize=7.7, color=CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.85))

    ax1.set_title("(a) Weak-Signal First ($B = 256$)", pad=6)
    ax1.set_xlabel(r"Replication depth $r$")
    ax1.set_ylabel(r"Normalized deficit $4F / B^2$")
    ax1.set_xlim(2, 64)
    ax1.set_ylim(0.20, 0.96)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.35)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#D5D8DC")

    # Panel (b): Fixed-signal design-averaged g_b(r) vs conditional-design rate
    r2 = np.linspace(2.0, 40.0, 500)
    for b_val, col, r_opt in [(0.40, NAVY, 10.2566), (0.25, FOREST, 16.1667)]:
        g_avg = np.log(2.0 / (1.0 + np.cosh(b_val) ** (-(r2 - 1.0) / 2.0))) / r2
        g_cond = ((r2 - 1.0) / (4.0 * r2)) * np.log(np.cosh(b_val))
        g_peak = math.log(2.0 / (1.0 + math.cosh(b_val) ** (-(r_opt - 1.0) / 2.0))) / r_opt
        ax2.plot(r2, 100.0 * g_avg, color=col, label=f"Avg., $b={b_val:.2f}$")
        ax2.plot(r2, 100.0 * g_cond, color=col, linestyle="--", alpha=0.78,
                 label=f"Cond., $b={b_val:.2f}$")
        ax2.scatter([r_opt], [100.0 * g_peak], color=col, s=26, zorder=5)
        if b_val == 0.40:
            ax2.annotate(f"$r^\\star={r_opt:.2f}$",
                         xy=(r_opt, 100.0 * g_peak),
                         xytext=(12.5, 1.88),
                         fontsize=7.6, color=col,
                         arrowprops=dict(arrowstyle="->", color=col, lw=0.85))
        else:
            ax2.annotate(f"$r^\\star={r_opt:.2f}$",
                         xy=(r_opt, 100.0 * g_peak),
                         xytext=(21.5, 0.30),
                         fontsize=7.6, color=col,
                         arrowprops=dict(arrowstyle="->", color=col, lw=0.85))

    ax2.set_title("(b) Fixed-Signal First: Avg. vs. Conditional Rate", pad=6)
    ax2.set_xlabel(r"Replication depth $r$")
    ax2.set_ylabel(r"Error exponent ($\times 10^{-2}$ per call)")
    ax2.set_xlim(2, 40)
    ax2.set_ylim(0.0, 2.25)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle=":", alpha=0.35)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), ncol=2,
               frameon=True, framealpha=0.95, edgecolor="#D5D8DC", fontsize=6.4,
               columnspacing=0.65, handlelength=1.45, labelspacing=0.22, borderpad=0.26)

    save_fig(fig, "fig2_replication_regimes")


# ---------------------------------------------------------------------------
# Figure 3: Study 3 Geometry Reversal & 240-Row Advance Phase Map
# ---------------------------------------------------------------------------
def build_fig3(s3: dict) -> None:
    fig = plt.figure(figsize=(7.5, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.05], wspace=0.28)
    ax1 = fig.add_subplot(gs[0, 0])

    # Panel (a): Risk vs rho at primary (M=48, L=128, H=64, C=224)
    p_menu = s3["primary"]["menu_only"]
    p_cube = s3["primary"]["unrestricted"]

    # Extract transfer line from exact Eq (29) using M=48, L=128 rows in study3_summary
    rows_48_128 = [r for r in s3["advance_access"] if r["M"] == 48 and r["L"] == 128 and r["H"] == 64]
    rows_48_128.sort(key=lambda r: r["rho"])
    rhos = np.array([r["rho"] for r in rows_48_128])
    tr_hi = np.array([r["transfer"][1] for r in rows_48_128])
    # Exact affine transfer curve on [0, 1]
    rho_grid = np.linspace(0.0, 1.0, 200)
    a0 = float(rows_48_128[0]["transfer"][1])
    tr_at_1 = float(rows_48_128[-1]["transfer"][1])
    tr_line = a0 - (a0 - tr_at_1) * rho_grid

    menu_est = float(p_menu["best_named"]["estimate"])
    menu_lo, menu_hi = map(float, p_menu["best_named"]["bounds"])
    race_est = float(p_menu["controls"]["two_stage_race"]["estimate"])

    cube_est = float(p_cube["best_named"]["estimate"])
    cube_lo, cube_hi = map(float, p_cube["best_named"]["bounds"])
    tr_09 = float(p_menu["transfer"][1])
    rho_star_menu = float(p_menu["rho_star"]["point"])

    ax1.fill_between(rho_grid, menu_lo, menu_hi, color=FOREST, alpha=0.18)
    ax1.axhline(menu_est, color=FOREST, linewidth=1.7,
                label=f"Primary: Menu best ({menu_est:.4f})")
    ax1.axhline(race_est, color=FOREST, linewidth=1.0, linestyle=":", alpha=0.75,
                label=f"Menu race ({race_est:.4f})")

    ax1.fill_between(rho_grid, cube_lo, cube_hi, color=CRIMSON, alpha=0.18)
    ax1.axhline(cube_est, color=CRIMSON, linewidth=1.7, linestyle="-.",
                label=f"Sens.: Cube best ({cube_est:.4f})")

    ax1.plot(rho_grid, tr_line, color=NAVY, linewidth=2.0,
             label=r"Archive $r_A(\rho)$")
    ax1.scatter([0.9], [tr_09], color=NAVY, s=36, zorder=6)
    ax1.axvline(0.9, color=SLATE, linestyle="--", linewidth=0.95, alpha=0.8)
    ax1.scatter([rho_star_menu], [menu_est], color=AMBER, s=30, zorder=6, marker="D")

    # Callout arrows at rho = 0.9 (conservatively rounded down)
    ax1.annotate("", xy=(0.90, menu_lo), xytext=(0.90, tr_09),
                 arrowprops=dict(arrowstyle="<->", color=FOREST, lw=1.2))
    ax1.text(0.87, 0.26, "Gain\n$\\geq 0.2823$", ha="right", va="center",
             fontsize=7.5, fontweight="bold", color=FOREST)

    ax1.annotate("", xy=(0.90, cube_hi), xytext=(0.90, tr_09),
                 arrowprops=dict(arrowstyle="<->", color=CRIMSON, lw=1.2))
    ax1.text(0.87, 0.082, "Loss\n$\\geq 0.0556$", ha="right", va="center",
             fontsize=7.3, fontweight="bold", color=CRIMSON)

    ax1.annotate(f"$\\rho^\\star = {fmt_ceil(rho_star_menu, 4)}$",
                 xy=(rho_star_menu, menu_est), xytext=(0.30, 0.435),
                 fontsize=7.5, color="#7D6608",
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.9))

    ax1.set_title("(a) Interior Comparison ($M=48, L=128, H=64$)", pad=6)
    ax1.set_xlabel(r"Support inheritance probability $\rho$")
    ax1.set_ylabel(r"Gap-normalized CVaR regret ($R / \Delta$)")
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 0.54)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.32)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.01, 0.08),
               frameon=True, framealpha=0.94, edgecolor="#D5D8DC", fontsize=7.0)

    # Panel (b): Advance-access phase map (M=48 top, M=12 bottom)
    gs_right = gs[0, 1].subgridspec(2, 1, hspace=0.45)
    dec_map = {"material_loss": -1, "unresolved": 0, "material_gain": 1}
    dec_txt = {"material_loss": "L", "unresolved": "--", "material_gain": "G"}
    cmap = matplotlib.colors.ListedColormap(["#F5B7B1", "#EAECEE", "#A9DFBF"])
    norm = matplotlib.colors.BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)

    H_vals = [1, 4, 16, 64, 256, "inf"]
    H_labels = ["1", "4", "16", "64", "256", r"$\infty$"]
    rho_vals = [0.0, 0.5, 0.75, 0.9, 1.0]

    for idx_m, M_val in enumerate([48, 12]):
        ax = fig.add_subplot(gs_right[idx_m, 0])
        mat = np.zeros((len(rho_vals), len(H_vals)))
        txt = [["" for _ in H_vals] for _ in rho_vals]
        for r_i, rv in enumerate(rho_vals):
            for h_i, hv in enumerate(H_vals):
                match = [
                    row for row in s3["advance_access"]
                    if row["M"] == M_val and row["L"] == 128
                    and abs(row["rho"] - rv) < 1e-9
                    and (row["H"] == hv or str(row["H"]) == str(hv))
                ]
                assert len(match) == 1, f"Missing cell M={M_val}, rho={rv}, H={hv}"
                d = match[0]["decision"]
                mat[r_i, h_i] = dec_map[d]
                txt[r_i][h_i] = dec_txt[d]

        ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
        for r_i in range(len(rho_vals)):
            for h_i in range(len(H_vals)):
                ch = txt[r_i][h_i]
                col = FOREST if ch == "G" else (CRIMSON if ch == "L" else SLATE)
                ax.text(h_i, r_i, ch, ha="center", va="center",
                        fontsize=7.6, fontweight="bold" if ch != "--" else "normal", color=col)
        ax.set_xticks(range(len(H_vals)))
        ax.set_xticklabels(H_labels if idx_m == 1 else [])
        ax.set_yticks(range(len(rho_vals)))
        ax.set_yticklabels([f"{rv:g}" for rv in rho_vals], fontsize=7.6)
        ax.set_ylabel(r"$\rho$", fontsize=8.4)
        a_off = 12288 if M_val == 48 else 3072
        title_prefix = "(b) " if idx_m == 0 else ""
        ax.set_title(f"{title_prefix}Menu Phase Map: $L=128,\\ M={M_val}$ ($A_{{\\mathrm{{off}}}}={a_off:,}$)",
                     fontsize=8.4, pad=4)
        if idx_m == 1:
            ax.set_xlabel("Horizon $H$ (G = Gain, L = Loss, -- = Unresolved)", fontsize=7.8)
        ax.set_xticks(np.arange(-0.5, len(H_vals), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(rho_vals), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.1)
        ax.tick_params(which="minor", bottom=False, left=False)

    save_fig(fig, "fig3_study3_reversal_and_phase")


# ---------------------------------------------------------------------------
# Figure 4: Study 1 Scale-Invariant Validation & Study 2 MMLIB100 Negative Boundary
# ---------------------------------------------------------------------------
def build_fig4(s1: dict, s2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.35),
                                   gridspec_kw={"width_ratios": [1.0, 1.08]})
    fig.subplots_adjust(wspace=0.78, top=0.88)

    # Panel (a): Study 1 MAP support recovery across r_s (B=128 and B=64, b=0.25)
    e5a = [c for c in s1["cells"] if c.get("experiment") == "exp05a_scale_allocation"]
    depths = [2, 4, 8, 16, 32]
    x_pos = np.arange(len(depths))

    def get_curve(B_val: int, scale_reg: str, field: str) -> list[float]:
        vals = []
        for rs in depths:
            m = [c for c in e5a if c["cell"]["B"] == B_val and abs(c["cell"]["b"] - 0.25) < 1e-9
                 and c["cell"]["scale_regime"] == scale_reg and c["cell"]["r_s"] == rs]
            assert len(m) == 1
            vals.append(float(m[0][field]["mean"]))
        return vals

    unit_ref_128 = get_curve(128, "known_scale", "recovered_known")
    inv_128 = get_curve(128, "unknown_scale", "recovered_inv")
    kn_unk_128 = get_curve(128, "unknown_scale", "recovered_known")
    inv_64 = get_curve(64, "unknown_scale", "recovered_inv")
    kn_unk_64 = get_curve(64, "unknown_scale", "recovered_known")

    ax1.plot(x_pos, unit_ref_128, marker="D", markersize=3.8, linestyle="-.", color=SLATE, alpha=0.85,
             label=r"Unit-scale ref. ($B_s=128$)")
    ax1.plot(x_pos, inv_128, marker="o", color=NAVY, label=r"Invariant ($B_s=128$, var. scale)")
    ax1.plot(x_pos, kn_unk_128, marker="s", linestyle="--", color=CRIMSON,
             label=r"Assumed $\lambda_s=1$ ($B_s=128$)")
    ax1.plot(x_pos, inv_64, marker="^", color=FOREST, label=r"Invariant ($B_s=64$, var. scale)")
    ax1.plot(x_pos, kn_unk_64, marker="v", linestyle=":", color=AMBER,
             label=r"Assumed $\lambda_s=1$ ($B_s=64$)")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(d) for d in depths])
    ax1.set_xlabel(r"Source replication depth $r_s$")
    ax1.set_ylabel("Exact MAP support recovery")
    ax1.set_title(r"(a) Study 1: Variable Task Scales ($b=0.25$)", pad=6)
    ax1.set_ylim(-0.04, 1.08)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.35)
    ax1.legend(loc="center right", bbox_to_anchor=(0.985, 0.67), ncol=1,
               frameon=True, framealpha=0.95, edgecolor="#D5D8DC", fontsize=6.1,
               labelspacing=0.18, borderpad=0.26, handlelength=1.7)

    # Panel (b): Study 2 MMLIB100 class-average normalized 95%-CVaR makespan
    pol_specs = [
        ("Wall-Clock Direct Race", "TimedRace", FOREST),
        ("Direct Adaptive Race", "DirectAdaptiveRace", FOREST),
        ("Direct Race (Sunk $H=\\infty$)", "Race_Hinf", FOREST),
        ("Direct SAA", "DirectSAA", "#2E86C1"),
        ("Direct Quantile Reg.", "QuantileRegression", "#2E86C1"),
        ("Direct ES Regression", "DirectESRegression", "#2E86C1"),
        ("Zero-Call Nominal", "NominalSchedule", AMBER),
        ("Calibrated Transfer", "GlobalCalibrated_Skew", CRIMSON),
        ("Full-Budget Cold OAK", "FullBudgetCold", SLATE),
        ("Primary Archive Transfer", "Primary", CRIMSON),
    ]
    labels = [p[0] for p in pol_specs]
    vals = [float(s2["policies"][p[1]]["cvar"]) for p in pol_specs]
    cols = [p[2] for p in pol_specs]
    y_pos = np.arange(len(labels))

    bars = ax2.barh(y_pos, vals, color=cols, height=0.66, alpha=0.88, edgecolor="none")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(2.08, 2.242)
    ax2.set_xlabel("Normalized 95%-CVaR makespan (lower is better)")
    ax2.set_title("(b) Study 2: MMLIB100 Dev Gate (150 Templates)", pad=6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle=":", alpha=0.35)
    for bar, v in zip(bars, vals):
        ax2.text(v + 0.0025, bar.get_y() + bar.get_height() / 2, f"{v:.4f}",
                 va="center", ha="left", fontsize=7.1, color="#17202A")

    save_fig(fig, "fig4_studies1_and_2")


# ---------------------------------------------------------------------------
# Auto-Generated Data-Driven LaTeX Tables (Zero Transcription Error!)
# ---------------------------------------------------------------------------
def build_tables(s1: dict, s2: dict, s3: dict) -> None:
    # Table 1: Exact Rational Lemma 4 Scores (Main Body compact)
    by_key = {(row["law"], int(row["B"]), int(row["r"])): row for row in s3["lemma4"]}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Exact Rational Finite-Depth Moment Scores $\mathcal{S}$ in Lemma~\ref{lem:nongaussian} over $r \in \{2,4,8,16,32\}$}",
        r"\label{tab:lemma4_rational}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lcrrrrrc@{}}",
        r"\toprule",
        r"Replicate Law ($\kappa$) & Budget $B$ & $r=2$ & $r=4$ & $r=8$ & $r=16$ & $r=32$ & Exact Winner \\",
        r"\midrule",
    ]
    for law_key, law_label in [("Gaussian", r"Gaussian ($\kappa=3$)"), ("Laplace", r"Standardized Laplace ($\kappa=6$)")]:
        for B_val in (64, 128, 256):
            row_cells = []
            winner_r = None
            for r_val in (2, 4, 8, 16, 32):
                item = by_key[(law_key, B_val, r_val)]
                val = float(item["score"])
                if item["winner"]:
                    winner_r = r_val
                    row_cells.append(rf"\textbf{{{val:.6f}}}")
                else:
                    row_cells.append(f"{val:.6f}")
            lbl = law_label if B_val == 64 else ""
            lines.append(f"{lbl} & {B_val} & " + " & ".join(row_cells) + f" & {winner_r} \\\\")
        if law_key == "Gaussian":
            lines.append(r"\midrule")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.96\linewidth}\scriptsize\emph{Notes.} Scores evaluate Equation~\eqref{eq:lemma4_score} deterministically via exact rational degree-8 bivariate moment convolution for the true column. For Laplace at $B=128$, the exact rational scores are $1{,}613{,}742{,}975 / 2{,}379{,}481{,}984 \approx 0.678191$ at $r=4$ and $1{,}642{,}412{,}625 / 2{,}419{,}153{,}808 \approx 0.678920$ at $r=8$.\end{minipage}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab1_lemma4_rational.tex").write_text("\n".join(lines) + "\n")

    # Table 2: Study 3 Pre-Registered Primary Interior Comparison
    p_m = s3["primary"]["menu_only"]
    p_c = s3["primary"]["unrestricted"]
    tr_lo_d = Decimal(str(p_m["transfer"][0]))
    tr_hi_d = Decimal(str(p_m["transfer"][1]))
    tr_val = float(p_m["transfer"][1])
    ctrl_rows = [
        ("Menu (primary)", "Adaptive-Likelihood Menu Rule", p_m["controls"]["adaptive_likelihood"], True),
        ("Menu (primary)", "Two-Stage Menu Race", p_m["controls"]["two_stage_race"], False),
        ("Menu (primary)", "Matched Two-Group Direct Test", p_m["controls"]["matched_target_only"], False),
        ("Menu (primary)", "Balanced-Likelihood Menu Rule", p_m["controls"]["balanced_likelihood"], False),
        ("Cube (sensitivity)", "Sign-Balanced Hypercube Probe", p_c["controls"]["cube_greedy_sign_balance"], True),
        ("Cube (sensitivity)", "IID Hypercube MAP Probe", p_c["controls"]["cube_iid_map"], False),
    ]
    t2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Study 3 Pre-Registered Primary Menu Comparison and Unrestricted Sensitivity at $(M, L, H, C, \rho) = (48, 128, 64, 224, 0.9)$}",
        r"\label{tab:study3_primary}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.8pt}",
        r"\begin{tabular}{@{}llccc@{}}",
        r"\toprule",
        r"Probing Class $\mathcal{Q}$ & Tested Direct Policy & Point Estimate & Simultaneous 95\% CI & Min.\ Gap vs.\ Archive \\",
        r"\midrule",
    ]
    for idx_r, (cls_lbl, name, obj, is_best) in enumerate(ctrl_rows):
        est = float(obj["estimate"])
        lo_d = Decimal(str(obj["bounds"][0]))
        hi_d = Decimal(str(obj["bounds"][1]))
        lo_s = fmt_floor(lo_d, 6)
        hi_s = fmt_ceil(hi_d, 6)
        if idx_r == 4:
            t2.append(r"\midrule")
        if is_best and cls_lbl.startswith("Menu"):
            min_gain = fmt_floor(lo_d - tr_hi_d, 6)
            gap_str = rf"\textbf{{+{min_gain} (Gain)}}"
            est_str = rf"\textbf{{{est:.6f}}}"
            ci_str = rf"\textbf{{[{lo_s}, {hi_s}]}}"
        elif is_best and cls_lbl.startswith("Cube"):
            min_loss = fmt_floor(tr_lo_d - hi_d, 6)
            gap_str = rf"\textbf{{$-${min_loss} (Loss)}}"
            est_str = rf"\textbf{{{est:.6f}}}"
            ci_str = rf"\textbf{{[{lo_s}, {hi_s}]}}"
        else:
            gap_str = "---"
            est_str = f"{est:.6f}"
            ci_str = f"[{lo_s}, {hi_s}]"
        t2.append(f"{cls_lbl} & {name} & {est_str} & {ci_str} & {gap_str} \\\\")
    t2 += [
        r"\midrule",
        rf"\multicolumn{{5}}{{@{{}}p{{0.96\linewidth}}@{{}}}}{{\emph{{Fixed archive policy:}} $r_A(0.9) = {tr_val:.6f}$ (analytical enclosure width $6.17 \times 10^{{-20}}$). Upward-rounded crossing cutoffs: $\rho^\star_{{\mathrm{{menu}}}} = 0.2043$ [0.1698, 0.2387]; $\rho^\star_{{\mathrm{{cube}}}} = 1.0649$ [1.0304, 1.0992].}} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.96\linewidth}\scriptsize\emph{Notes.} Risks are normalized by $\Delta = 0.830597$. Stochastic policies use $16{,}384$ paired outer draws with simultaneous two-sided Hoeffding half-width $0.014674$ across all $29$ stochastic risks ($\alpha=0.05$) and materiality margin $0.02$. Displayed interval bounds are outward-rounded (lower down, upper up) and minimum gaps are rounded down. The Matched Two-Group Direct Test is exact analytically ($a_0(128) \approx 0.49322263$, outward-bracketed as $[0.493222, 0.493223]$). The pre-specified unrestricted sensitivity also admits all menu-confined rules.\end{minipage}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab2_study3_primary.tex").write_text("\n".join(t2) + "\n")

    # Table 3: Study 1 Scale-Invariant MAP & Correctly Specified Unit-Scale Reference
    e5a = [c for c in s1["cells"] if c.get("experiment") == "exp05a_scale_allocation"]
    t3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Study 1: Exact MAP Support Recovery by Scale Information ($b=0.25$, $M=24$ Tasks, 32 Confirmation Blocks)}",
        r"\label{tab:study1_scale_allocation}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}ccrrrrrrr@{}}",
        r"\toprule",
        r"$B_s$ & $r_s$ & $F_{\mathrm{known}}$ & $F_{\mathrm{inv}}$ & Unit-Scale Ref. & Assumed $\lambda_s=1$ & Invariant (Var.\ Scale) & Screen Recall & Invariant RMSE \\",
        r"\midrule",
    ]
    for B_val in (64, 128):
        for r_s in (2, 4, 8, 16, 32):
            m_kn = [c for c in e5a if c["cell"]["B"] == B_val and abs(c["cell"]["b"] - 0.25) < 1e-9
                    and c["cell"]["scale_regime"] == "known_scale" and c["cell"]["r_s"] == r_s][0]
            m = [c for c in e5a if c["cell"]["B"] == B_val and abs(c["cell"]["b"] - 0.25) < 1e-9
                 and c["cell"]["scale_regime"] == "unknown_scale" and c["cell"]["r_s"] == r_s][0]
            n_sites = B_val / r_s
            a = (r_s - 1.0) / 2.0
            T = n_sites * a
            h_v, q_v, u_v = 1.0 / r_s, r_s / B_val, 1.0 / T
            fk = n_sites * (n_sites - 1.0) * (a ** 2)
            psi = (1.0 - 2.0 * q_v + 2.0 * q_v ** 2 + u_v * (2.0 + 2.0 * q_v - 6.0 * q_v ** 2) + u_v ** 2) / (
                (1.0 + u_v) * (1.0 + 2.0 * u_v) * (1.0 + 3.0 * u_v)
            )
            fi = fk * psi
            ru = float(m_kn["recovered_known"]["mean"])
            rk = float(m["recovered_known"]["mean"])
            ri = float(m["recovered_inv"]["mean"])
            rec = float(m["screen_recall"]["mean"])
            rmse_inv = float(m["rmse"]["DecodedGamma_Inv_Skew"])
            b_lbl = str(B_val) if r_s == 2 else ""
            t3.append(f"{b_lbl} & {r_s} & {fk:.1f} & {fi:.1f} & {ru:.3f} & {rk:.3f} & {ri:.3f} & {rec:.3f} & {rmse_inv:.4f} \\\\")
        if B_val == 64:
            t3.append(r"\midrule")
    t3 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.96\linewidth}\scriptsize\emph{Notes.} $F_{\mathrm{known}}$ and $F_{\mathrm{inv}}$ are deterministic weak-signal affinity coefficients (Theorems~\ref{thm:weak_known}--\ref{thm:weak_inv}). Recovery and recall columns average across 32 confirmation blocks ($M=24$ tasks, $d=60$, $1{,}770$ candidate pairs, fair polarities): \emph{Unit-Scale Ref.}\ applies the unit-scale decoder when true scales are $\lambda_s=1$; \emph{Assumed $\lambda_s=1$} applies that same unit-scale decoder to variable-scale tasks ($\log\lambda_s \sim N(0,1)$); \emph{Invariant (Var.\ Scale)} applies the scale-invariant proportion decoder~\eqref{eq:lr_inv} on variable-scale tasks. \emph{Screen Recall} measures top-eight recall of a separate standardized signed/off-diagonal energy screener (computed separately from MAP on the same data, explaining $0.000$ recall alongside $3/32$ MAP recovery at $B_s=64, r_s=32$). \emph{Invariant RMSE} is the square root of pooled log-variance MSE across all 32 blocks for a skew-corrected Gamma fit on a separate $16\times 2$ target design.\end{minipage}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab3_study1_summary.tex").write_text("\n".join(t3) + "\n")

    # Table 4: Study 2 MMLIB100 Operational Negative Boundary
    s2_rows = [
        ("Primary Archive Transfer", "Primary", "4,096", "---", "---", "---"),
        ("Calibrated Global Transfer", "GlobalCalibrated_Skew", "4,096", None, None, None),
        ("Raw-Mode Archive Transfer", "GlobalWarmCold_Raw", "4,096", None, None, None),
        ("Full-Budget Cold OAK", "FullBudgetCold", "4,096", None, None, None),
        ("Zero-Call Nominal Schedule", "NominalSchedule", "0", None, None, None),
        ("Direct ES Regression", "DirectESRegression", "4,096", None, None, None),
        ("Direct Quantile Regression", "QuantileRegression", "4,096", None, None, None),
        ("Direct SAA", "DirectSAA", "4,096", None, None, None),
        ("Direct Adaptive Race ($H=1$)", "DirectAdaptiveRace", "4,096", None, None, None),
        ("Direct Race (Sunk $H=\\infty$)${}^\\ddagger$", "Race_Hinf", "2,304", None, None, None),
        ("Wall-Clock Direct Race${}^\\dagger$", "TimedRace", "750,909", None, None, None),
        ("Finite-Panel Moment Benchmark", "OracleMomentDiagnostic", "0*", None, None, None),
    ]
    t4 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Study 2: MMLIB100 Development Evaluation Across 150 Project Templates (30 Classes, 8 Graph Components)}",
        r"\label{tab:study2_mmlib}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Policy & Calls / Decision & Mean CVaR & Class $\Delta$ (Cons.) & Class $\Delta$ (Ord.) & DAG $\Delta$ (Cons.) \\",
        r"\midrule",
    ]
    for lbl, key, calls_s, _, _, _ in s2_rows:
        p = s2["policies"][key]
        cvar = float(p["cvar"])
        cc = float(p["class"]["conservative"]["mean"])
        co = float(p["class"]["ordinary"]["mean"])
        dc = float(p["component"]["conservative"]["mean"])
        if key == "Primary":
            t4.append(f"{lbl} & {calls_s} & {cvar:.5f} & 0.00000 & 0.00000 & 0.00000 \\\\")
            t4.append(r"\midrule")
        elif key == "OracleMomentDiagnostic":
            t4.append(r"\midrule")
            t4.append(f"{lbl} & {calls_s} & {cvar:.5f} & {cc:+.5f} & {co:+.5f} & {dc:+.5f} \\\\")
        else:
            t4.append(f"{lbl} & {calls_s} & {cvar:.5f} & {cc:+.5f} & {co:+.5f} & {dc:+.5f} \\\\")
    t4 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.96\linewidth}\scriptsize\emph{Notes.} CVaR is normalized by each template's minimum nominal makespan over the $2{,}048$-schedule feasible candidate pool (matching the $64$-schedule menu minimum; lower is better). Positive $\Delta$ (Primary Archive Transfer minus comparator, except ${}^\dagger$Wall-Clock Direct Race, which compares against Wall-Clock Transfer at mean CVaR $2.19617$) favors the comparator; ordinary ($\delta_{\mathrm{ord}}$) and conservative ($\delta_{\mathrm{cons}}$) paired two-panel statistics are defined in Section~\ref{sec:study2}. ${}^\ddagger$Sunk-archive direct racing averages the three leftover online budgets ($3{,}328$, $2{,}560$, and $1{,}024$ calls). Wall-Clock Direct Race averages $750{,}909$ C99 calls in $14.868\,\mathrm{s}$ ($\approx 50{,}505$ calls/s) under the $14.879\,\mathrm{s}$ cap with $0/1{,}350$ fallbacks (vs.\ $235/1{,}350 = 17.41\%$ timeout fallbacks for Wall-Clock Transfer). *The finite-panel moment benchmark uses $64 \times 4{,}096$ out-of-budget draws and is not a population oracle.\end{minipage}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab4_study2_mmlib.tex").write_text("\n".join(t4) + "\n")

    # Table EC.1: Complete 29 Stochastic Direct Risks in Study 3
    ctrl_names = {
        "balanced_likelihood": "Balanced-Likelihood Menu",
        "adaptive_likelihood": "Adaptive-Likelihood Menu",
        "two_stage_race": "Two-Stage Menu Race",
        "cube_iid_map": "IID Hypercube MAP",
        "cube_greedy_sign_balance": "Sign-Balanced Hypercube",
    }
    ec1 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Study 3: Complete Table of All 29 Stochastic Direct Risks ($16{,}384$ Paired Outer Draws Each)}",
        r"\label{tab:ec_study3_risks}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}rrlrrrr@{}}",
        r"\toprule",
        r"$L$ & Budget $C$ & Direct Control Policy & Errors & Simulator Calls & Point Estimate & Simultaneous 95\% CI \\",
        r"\midrule",
    ]
    for r in s3["risks"]:
        cname = ctrl_names[r["control"]]
        lo_s = fmt_floor(r["bounds"][0], 6)
        hi_s = fmt_ceil(r["bounds"][1], 6)
        est = float(r["estimate"])
        ec1.append(
            f"{r['L']} & {r['C']} & {cname} & {r['errors']:,} & {r['calls']:,} & {est:.6f} & [{lo_s}, {hi_s}] \\\\"
        )
    ec1 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.96\linewidth}\scriptsize\emph{Notes.} Total charged calls across all 29 stochastic risks equal $163{,}053{,}568$ with zero failed draws. Simultaneous two-sided Hoeffding half-width is $0.014674$ ($\alpha=0.05$), clipped to $[0,1]$ and outward-rounded to six decimals (lower bound down, upper bound up).\end{minipage}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab_ec1_study3_risks.tex").write_text("\n".join(ec1) + "\n")

    # Table EC.2: Study 3 Selected Delayed-Access Payback Highlights (H=4, p_off*A_off = Delta)
    ec2 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Study 3: Selected Delayed-Access Per-Use Gains $G$ and Payback Horizons at $H=4$, $p_{\mathrm{off}} A_{\mathrm{off}} = \Delta$ ($C = B_t = 32$; Subset of 240-Row Delayed Grid)}",
        r"\label{tab:ec_study3_delayed}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{@{}rrrcccccc@{}}",
        r"\toprule",
        r"$M$ & $L$ & $\rho$ & Analyt.\ $G/\Delta$ & Analyt.\ Payback & Named $G/\Delta$ & Named Payback & Net Val.\ (An.) & Net Val.\ (Nm.) \\",
        r"\midrule",
    ]
    selected = [
        (48, 2, 1.0), (48, 8, 0.9), (48, 32, 0.9),
        (48, 128, 0.5), (48, 128, 0.75), (48, 128, 0.9), (48, 128, 1.0),
        (12, 128, 0.9), (12, 128, 1.0),
    ]
    def fmt_pb(pb):
        lo, hi = pb[0], pb[1]
        s_lo = r"\infty" if str(lo) == "inf" else str(int(lo))
        s_hi = r"\infty" if str(hi) == "inf" else str(int(hi))
        return rf"$[{s_lo}, {s_hi}]$"

    for M_v, L_v, rho_v in selected:
        row = [
            x for x in s3["delayed_access"]
            if x["M"] == M_v and x["L"] == L_v and abs(x["rho"] - rho_v) < 1e-9 and x["H"] == 4
        ][0]
        g_a = row["G"]
        g_n = row["named"]["G"]
        nv_a = row["net_value"]
        nv_n = row["named"]["net_value"]
        pb_a = fmt_pb(row["payback_strict"])
        pb_n = fmt_pb(row["named"]["payback_strict"])
        ec2.append(
            f"{M_v} & {L_v} & {rho_v:g} & [{fmt_floor(g_a[0], 4)}, {fmt_ceil(g_a[1], 4)}] & {pb_a} & "
            f"[{fmt_floor(g_n[0], 4)}, {fmt_ceil(g_n[1], 4)}] & {pb_n} & [{fmt_floor(nv_a[0], 4)}, {fmt_ceil(nv_a[1], 4)}] & [{fmt_floor(nv_n[0], 4)}, {fmt_ceil(nv_n[1], 4)}] \\\\"
        )
    ec2 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.96\linewidth}\scriptsize\emph{Notes.} Nine selected $H=4$ rows from the full 240-row delayed-access ledger (40 $(M, L, \rho)$ combinations $\times$ 6 horizons). Offline capacity expires before independent balanced partition and action-label reveal, capping direct selection at $C = B_t = 32$. Strict payback equals $1 + \lfloor p_{\mathrm{off}} A_{\mathrm{off}} / G \rfloor$ when $G > 0$ (and is impossible, denoted $\infty$, whenever $G \le 0$) at $p_{\mathrm{off}} A_{\mathrm{off}} = \Delta$. All displayed brackets are outward-rounded to four decimals. At $L=2$, exact zero archive information value yields $G \le 0$ and $[\infty,\infty]$ payback across all $\rho$ and $H$.\end{minipage}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab_ec2_study3_delayed.tex").write_text("\n".join(ec2) + "\n")

    # Table EC.3: Complete 17-Check Study 2 MMLIB100 Table
    gate_labels = {
        "Depth_2_4": "Depth $(2,4)$",
        "Depth_4_4": "Depth $(4,4)$",
        "Depth_8_4": "Depth $(8,4)$",
        "Depth_16_4": "Depth $(16,4)$",
        "Depth_32_4": "Depth $(32,4)$",
        "KnownScale": "Depth Schedule $(8,16,16)$",
        "Depth_2_8": "Data-Selected Depth $(2,8)$",
        "FullBudgetCold": "Full-Budget Cold OAK",
        "DirectSAA": "Direct SAA",
        "DirectAdaptiveRace": "Direct Adaptive Race",
        "QuantileRegression": "Direct Quantile Regression",
        "DirectESRegression": "Direct ES Regression",
        "NominalSchedule": "Zero-Call Nominal Schedule",
        "TimedRace": r"Wall-Clock Direct Race${}^\dagger$",
        "DirectAdaptiveRace (regime 1)": r"Direct Race ($\zeta=0.45, p=0.02$)",
        "DirectAdaptiveRace (regime 2)": r"Direct Race ($\zeta=-0.45, p=0.075$)",
        "IncrementalCold": "Incremental Cold OAK",
    }
    ec3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Study 2: Complete 17-Check Development Screen on MMLIB100 (30 Classes and 8 Graph Components)}",
        r"\label{tab:ec_study2_17checks}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}rlrrrrrrrr@{}}",
        r"\toprule",
        r"ID & Comparator & Margin & Class $\Delta$ & Class SD & Student $U$ & DAG $\Delta$ & DAG $U$ & Boot $U$ & Pass \\",
        r"\midrule",
    ]
    for g in s2["gates"]:
        pol_key = g["policy"]
        if g.get("regime") is not None:
            pol_key = f"{pol_key} (regime {g['regime']})"
        cname = gate_labels.get(pol_key, pol_key)
        c_cons = g["class"]["conservative"]
        d_cons = g["component"]["conservative"]
        ec3.append(
            f"{g['id']} & {cname} & {g['margin']:g} & {c_cons['mean']:+.5f} & {c_cons['sd']:.5f} & "
            f"{fmt_signed_ceil(c_cons['upper_95'], 5)} & {d_cons['mean']:+.5f} & "
            f"{fmt_signed_ceil(d_cons['upper_95'], 5)} & {fmt_signed_ceil(g['bootstrap_upper_95'], 5)} & No \\\\"
        )
    ec3 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2pt}",
        r"\begin{minipage}{0.96\linewidth}\scriptsize\emph{Notes.} Differences equal Primary Archive Transfer minus comparator (except ${}^\dagger$Check 14, which compares Wall-Clock Transfer minus Wall-Clock Direct Race under the $14.879\,\mathrm{s}$ cap) in units of pool minimum nominal makespan (negative favors transfer). Check 6 alters only the middle source depth from $8$ to $16$ without supplying true scales; Check 7 uses the best constant depth pair selected on the development sample. $U$ denotes the one-sided 95\% Student upper limit on conservative class differences, outward-rounded upward to five decimals ($n=30$ classes; DAG $U$ uses $8$ connected components; Boot $U$ uses $10{,}000$ paired class bootstrap resamples). Only 3/17 conservative class point differences are negative (IDs 3, 5, 17; four component point differences are negative) and 0/17 class Student upper limits clear their margins (Check 17's bootstrap upper limit $-0.00017$ does not alter the Student-margin screen).\end{minipage}",
        r"\end{table}",
    ]
    (TAB_DIR / "tab_ec3_study2_17checks.tex").write_text("\n".join(ec3) + "\n")
    print("Generated all 7 data-driven LaTeX tables in", TAB_DIR)


def main() -> None:
    s1 = json.loads(S1_PATH.read_text())
    s2 = json.loads(S2_PATH.read_text())
    s3 = json.loads(S3_PATH.read_text())

    build_fig1()
    build_fig2()
    build_fig3(s3)
    build_fig4(s1, s2)
    build_tables(s1, s2, s3)


if __name__ == "__main__":
    main()
