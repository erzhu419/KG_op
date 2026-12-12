#!/usr/bin/env python3
"""Standalone package-relative figure generator (Figures 1-3).

Reads strictly from `<package>/data/` and writes vector PDF + 220-dpi PNG outputs
into `<package>/output_figures/`. Zero external paths.

Audit tier note:
  - Figure 1(a) plots illustrative schematic curves (not empirical solver traces)
    paired with Figure 1(b)'s four-account architecture diagram.
  - Figures 2 and 3 are generated directly from archived Study 1 and Study 2 JSONs.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

PKG_DIR = Path(__file__).resolve().parent
DATA_DIR = PKG_DIR / "data"
OUT_DIR = PKG_DIR / "output_figures"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.7,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.7,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.edgecolor": "#8B9BA6",
        "text.color": "#172D40",
        "axes.labelcolor": "#172D40",
        "xtick.color": "#34495E",
        "ytick.color": "#34495E",
        "xtick.major.size": 2,
        "ytick.major.size": 0,
        "axes.linewidth": 0.75,
        "grid.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
    }
)

C_NAVY = "#1B4F72"
C_ORANGE = "#AE4A00"
C_GREEN = "#116B43"
C_PURPLE = "#6C3483"
C_SLATE = "#566573"
C_RED = "#B03A2E"
C_TEAL = "#117A65"
C_LIGHT = "#D5DBDB"


def save_both(fig: plt.Figure, stem: str, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    padding = .14 if stem.startswith(("fig3_", "fig4_")) else mpl.rcParams["savefig.pad_inches"]
    fig.savefig(pdf_path, dpi=300, pad_inches=padding)
    fig.savefig(png_path, dpi=220, pad_inches=padding)
    plt.close(fig)
    return pdf_path, png_path


def panel_title(fig, x, title):
    fig.text(x, .992, title, va="top", weight="bold", fontsize=9.5)


def make_fig1(out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    # Compose at final journal width. Use absolute panel positions so that
    # text and numerical columns keep their alignment across PDF and PNG.
    fig = plt.figure(figsize=(6.45, 2.96))
    ax1 = fig.add_axes([.078, .255, .404, .645])
    ax2 = fig.add_axes([.542, .02, .456, .9])
    panel_title(fig, .0, "(a) Illustrative search trajectories")
    panel_title(fig, .54, "(b) Four distinct questions")

    t = np.linspace(0.0, 30.0, 300)
    u_full = 1.0 + 0.14 * np.exp(-0.22 * t) + 0.015 * np.exp(-0.04 * t)
    l_full = 1.0 - 0.084 * np.exp(-0.065 * t)
    u_loc = 1.0 + 0.075 * np.exp(-0.72 * t) + 0.004 * np.exp(-0.12 * t)
    l_loc = 1.0 - 0.055 * np.exp(-0.34 * t)

    ax1.axhline(1.02, color="#666666", linestyle=":", linewidth=1.0, zorder=1)
    ax1.axhline(1.00, color="#222222", linestyle="-", linewidth=0.7, alpha=0.5, zorder=1)
    ax1.plot(t, u_full, color=C_SLATE, lw=1.5, ls="--", label=r"Full primal")
    ax1.plot(t, l_full, color=C_SLATE, lw=1.45, ls=":", label=r"Full bound")
    ax1.plot(t, u_loc, color=C_NAVY, lw=1.7, label=r"Local primal")
    ax1.plot(t, l_loc, color=C_GREEN, lw=1.25, ls="-.", label=r"Local bound")

    t_disc_loc = float(t[np.argmax(u_loc <= 1.02)])
    t_disc_full = float(t[np.argmax(u_full <= 1.02)])
    t_cert_loc = float(t[np.argmax(u_loc <= (1.02 / 1.01) * l_loc)])
    t_stop_cs = min(22.0, t_disc_full + 4.5)

    def event(x, y, label, pos, color, marker="o"):
        ax1.scatter(x, y, marker=marker, s=24, color=color, edgecolor="white", lw=.55, zorder=6)
        ax1.annotate(label, (x, y), xytext=pos, color=color, ha="center", va="center",
                     bbox=dict(fc="white", ec="none", pad=.5, alpha=.92),
                     arrowprops=dict(arrowstyle="-", color=color, lw=.9, shrinkB=3))

    event(t_disc_loc, 1.02, "Localized\ndiscovery", (7.0, 1.134), C_NAVY)
    event(t_disc_full, 1.02, "Full-domain\ndiscovery", (16, 1.096), C_ORANGE)
    event(t_cert_loc, np.interp(t_cert_loc, t, u_loc), "Restricted\ncertificate",
          (13.6, .933), C_GREEN, "D")
    event(t_stop_cs, np.interp(t_stop_cs, t, u_full), "Early\nstop", (25, 1.075), C_ORANGE, "s")
    ax1.set_xlim(0, 30)
    ax1.set_ylim(.90, 1.16)
    ax1.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax1.set_yticks([.90, .95, 1, 1.02, 1.10, 1.15])
    ax1.set_xlabel("Time (s)", labelpad=1.5)
    ax1.set_ylabel(r"Ratio to optimum", labelpad=1)
    ax1.legend(loc="upper center", bbox_to_anchor=(.5, -.196), ncol=2,
               handlelength=2.1, handletextpad=.45, columnspacing=1.1, frameon=False)

    ax2.set_axis_off()
    notes = [
        ("1  Set retention", C_NAVY,
         "Keep at least one near optimum. The split\n"
         r"rule gives marginal coverage $\geq 58/61$ on ID."),
        ("2  Primal discovery", C_ORANGE,
         "Localization changes the search path.\n"
         "Early stopping acts on a fixed path."),
        ("3  Scoped certification", C_GREEN,
         r"Global proof uses a full-domain bound." "\n"
         r"A restricted proof relies on retention."),
        ("4  Recovery under shift", C_PURPLE,
         r"Retain the better incumbent from search" "\n"
         r"and the protected full-domain branch."),
    ]
    for i, (name, color, body) in enumerate(notes):
        y = .975 - .251*i
        ax2.plot([0, 0], [y-.205, y], lw=2.25, color=color, transform=ax2.transAxes)
        ax2.text(.04, y, name, va="top", weight="bold", color=color, transform=ax2.transAxes)
        ax2.text(.04, y-.078, body, va="top", linespacing=1.2, transform=ax2.transAxes)
    return save_both(fig, "fig1_localization_vs_stopping", out_dir)


def make_fig2(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    mmcn = json.loads((data_dir / "optionc_study2b_mmcn_confirmation_summary.json").read_text(encoding="utf-8"))
    mcnf = json.loads((data_dir / "optionc_study2a_mcnf_confirmation_summary.json").read_text(encoding="utf-8"))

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
        ("EB vs. Nearest\n(MMCN_P1)", *paired_ci(mmcn, "OptSet-Coord-EB", "Nearest-Context"), C_NAVY, "primary"),
        ("EB vs. Nearest\n(MCNF_B)", *paired_ci(mcnf, "OptSet-Coord-EB", "Nearest-Context"), C_RED, "primary"),
        ("Equiv vs. CS-Warm\n(MMCN_P1)", *paired_ci(mmcn, "OptSet-Coord-Equiv", "CS-WarmLocPred"), C_TEAL, "primary"),
        ("EB vs. Witness\n(MMCN_P1)", *paired_ci(mmcn, "OptSet-Coord-EB", "Witness-Coord-EB"), C_GREEN, "sec"),
    ]

    fig = plt.figure(figsize=(6.45, 3.12))
    ax1 = fig.add_axes([.164, .15, .225, .692])
    ax2 = fig.add_axes([.587, .15, .213, .692])
    panel_title(fig, 0, "(a) Paired savings")
    panel_title(fig, .43, "(b) MMCN_P1 in-distribution results")
    fig.text(0, .89, "Mean and 95% CI, 48 targets")
    ax1.axvline(0, color=C_SLATE, lw=.9, ls="--")
    for i, (lbl, mu, hw, col, kind) in enumerate(rows):
        ax1.errorbar(mu, i, xerr=hw, fmt="D" if kind == "sec" else "o",
                     color=col, elinewidth=1.45, capsize=3, markersize=4, zorder=4)
        on_left = mu > 8
        x = mu - hw - .85 if on_left else max(1.1, mu + hw + .85)
        ax1.text(x, i, f"{mu:+.2f}", va="center", ha="right" if on_left else "left",
                 color=col, bbox=dict(fc="white", ec="none", pad=.35))
    ax1.axhline(4.5, color=C_LIGHT)
    ax1.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax1.set_ylim(len(rows)-.5, -.5)
    ax1.set_xlim(-6.5, 15.5)
    ax1.set_xticks([-5, 0, 5, 10, 15])
    ax1.set_xlabel("Saving (s)", labelpad=1)
    ax1.grid(axis="x", color=C_LIGHT, alpha=.65)
    fig.text(0, .012, "◆ Secondary contrast", color=C_GREEN)

    arms_order = [
        ("OptSet-Coord-Equiv", "OptSet-Equiv"),
        ("OptSet-Coord-EB", "OptSet-EB"),
        ("LP-Thresh-1e-4", "LP-Thresh-1e-4"),
        ("Witness-Coord-EB", "Witness-EB"),
        ("OptSet-Coord-EB+B0", "OptSet-EB+B0"),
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
    ax2.barh(y2-.16, yp, height=.29, color=C_NAVY, label="Primary")
    ax2.barh(y2+.16, td, height=.29, color="#8D9EA7", label="Discovery (optimistic)")
    ax2.set_yticks(y2, [lbl for _, lbl in arms_order])
    ax2.set_ylim(len(y2)-.5, -.5)
    ax2.set_xlim(0, 23)
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.grid(axis="x", color=C_LIGHT, alpha=.65)
    ax2.set_xlabel("Capped time (s)", labelpad=1)
    ax2.legend(loc="upper left", bbox_to_anchor=(-.775, 1.126), ncol=2, frameon=False,
               borderaxespad=0, borderpad=0, handlelength=.95, handletextpad=.3, columnspacing=.65)
    for x, label, values in [
        (.837, "Time", [f"{v:.2f}" for v in yp]),
        (.906, "GOOD", [f"{v:.0f}%" for v in good]),
        (.974, "BAD", bad),
    ]:
        fig.text(x, .89, label, ha="center", size=8.5, weight="bold")
        for i, value in enumerate(values):
            y = .15 + .692*(1-(i+.5)/len(y2))
            flag = label == "BAD" and value > 0
            fig.text(x, y, str(value), ha="center", va="center",
                     color=C_RED if flag else C_NAVY, weight="bold" if flag else "normal")
    return save_both(fig, "fig2_study2_contrasts_and_arms", out_dir)


def make_fig3(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    cflp_diag = json.loads((data_dir / "phase1b_tracka_v2_diagnostics.json").read_text(encoding="utf-8"))
    mmcn = json.loads((data_dir / "optionc_study2b_mmcn_confirmation_summary.json").read_text(encoding="utf-8"))
    mcnf = json.loads((data_dir / "optionc_study2a_mcnf_confirmation_summary.json").read_text(encoding="utf-8"))

    p_id = cflp_diag["per_cell_arm_diagnostics"]["F_primary__ID"]
    m_id = cflp_diag["per_cell_arm_diagnostics"]["F_mixed__ID"]
    cflp_cold = 0.5 * (p_id["Online-Cold"]["Y_stat_mean"] + m_id["Online-Cold"]["Y_stat_mean"])
    cflp_nn = 0.5 * (p_id["NearestContext-LPComp"]["Y_stat_mean"] + m_id["NearestContext-LPComp"]["Y_stat_mean"])
    cflp_loc = 0.5 * (p_id["Rstar-Cut-Only"]["Y_stat_mean"] + m_id["Rstar-Cut-Only"]["Y_stat_mean"])

    mc_id = mcnf["by_split"]["test_id"]["arms"]
    mm_id = mmcn["by_split"]["test_id"]["arms"]

    fig = plt.figure(figsize=(6.45, 2.84))
    ax1 = fig.add_axes([.053, .20, .423, .594])
    ax2 = fig.add_axes([.692, .20, .308, .594])
    panel_title(fig, 0, "(a) Mean ID score within study (s)")
    panel_title(fig, .53, "(b) Study 2 invalid certificates (%)")

    regimes = ["CFLP\nFirst claim", "MCNF_B\nAudited", "MMCN_P1\nAudited"]
    x = np.arange(len(regimes))
    w = .215

    cold_vals = [cflp_cold, mc_id["Cold-Start"]["y_primary_mean_s"], mm_id["Cold-Start"]["y_primary_mean_s"]]
    nn_vals = [cflp_nn, mc_id["Nearest-Context"]["y_primary_mean_s"], mm_id["Nearest-Context"]["y_primary_mean_s"]]
    cs_vals = [np.nan, mc_id["CS-WarmLocPred"]["y_primary_mean_s"], mm_id["CS-WarmLocPred"]["y_primary_mean_s"]]
    loc_vals = [cflp_loc, mc_id["OptSet-Coord-EB"]["y_primary_mean_s"], mm_id["OptSet-Coord-EB"]["y_primary_mean_s"]]

    for j, (values, label, color) in enumerate([
        (cold_vals, "Cold", C_SLATE), (nn_vals, "Nearest", C_TEAL),
        (cs_vals, "CS-Warm", C_ORANGE), (loc_vals, "Localized", C_NAVY),
    ]):
        pos = x + (j-1.5)*w
        ax1.bar(pos, values, width=w*.91, color=color, label=label)
        for xi, val in zip(pos, values):
            if np.isfinite(val):
                ax1.text(xi, val+.7, f"{val:.1f}", ha="center", va="bottom",
                         rotation=62, color=color, size=8.6)
            else:
                ax1.text(xi, 1, "N/A", ha="center", rotation=62, color=C_SLATE)
    ax1.set_xticks(x, regimes)
    ax1.set_xlim(-.51, 2.51)
    ax1.set_ylim(0, 33)
    ax1.set_yticks([0, 10, 20, 30])
    ax1.grid(axis="y", color=C_LIGHT)
    ax1.legend(loc="upper center", bbox_to_anchor=(.5, 1.23), frameon=False,
               handlelength=1.15, handletextpad=.4, columnspacing=1.2, ncol=2)

    arms_s = [
        ("OptSet-Coord-EB+B0", "OptSet-EB+B0"),
        ("OptSet-Coord-EB", "OptSet-EB"),
        ("OptSet-Coord-Equiv", "OptSet-Equiv"),
        ("CS-WarmLocPred", "CS-Warm"),
        ("CS-Cold", "CS-Cold"),
        ("LP-Thresh-1e-4", "LP-Thresh"),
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

    ax2.set_xlim(0, 3)
    ax2.set_ylim(len(arms_s), 0)
    ax2.set_xticks([])
    ax2.set_yticks(np.arange(len(arms_s))+.5, [name for _, name in arms_s])
    for spine in ax2.spines.values():
        spine.set_visible(False)
    for j, (name, rates) in enumerate([
        ("MMCN\nID", mm_id_bad), ("MMCN\nOOD*", mm_ood_bad),
        ("MCNF\nOOD*", mc_ood_bad),
    ]):
        ax2.text(j+.5, -.18, name, ha="center", va="bottom", size=8.5)
        for i, rate in enumerate(rates):
            color = "#F0F4F7" if not rate else "#D9EBEF" if rate <= 5 else "#F9D5BA" if rate < 25 else "#9E3426"
            ax2.add_patch(mpatches.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", lw=1.4))
            ax2.text(j+.5, i+.5, f"{rate:.1f}", va="center", ha="center",
                     color="white" if rate >= 25 else "#182E40", weight="bold" if rate > 5 else "normal")
    fig.text(.53, .116, "* Worst shift. Warm colors and bold > 5%.", size=8.6)
    if max(series[0] for series in (mm_id_bad, mc_id_bad, mm_ood_bad, mc_ood_bad)) == 0:
        fig.text(.53, .046, "EB+B0   0.0% across all 6 slices", color=C_GREEN, weight="bold")

    return save_both(fig, "fig3_three_regime_and_safety", out_dir)


def main(data_dir: Path = DATA_DIR, out_dir: Path = OUT_DIR) -> list[Path]:
    outputs: list[Path] = []
    for p in (*make_fig1(out_dir), *make_fig2(data_dir, out_dir), *make_fig3(data_dir, out_dir)):
        outputs.append(p)
    return outputs


if __name__ == "__main__":
    files = main()
    for f in files:
        print(f"Generated {f.relative_to(PKG_DIR)} ({f.stat().st_size} bytes)")
