"""Generate publication-grade vector PDF figures from paper/data/paper_truth_ledger.json."""
import json
import pathlib
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_DIR = pathlib.Path(__file__).resolve().parents[1]
LEDGER_PATH = PAPER_DIR / "data" / "paper_truth_ledger.json"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

L = json.loads(LEDGER_PATH.read_text())

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

SHORT = {
    "canad_r02.1": "R02",
    "sndlib_abilene": "Abilene",
    "sndlib_polska": "Polska",
    "canad_r05.5": "R05",
    "canad_r07.5": "R07",
    "sndlib_pdh": "PDH",
    "sndlib_geant": "Geant",
    "sndlib_france": "France",
    "canad_r08.9": "R08",
    "siouxfalls_hop_scaled": "Sioux",
}

C_NAVY = "#1B4965"
C_TEAL = "#2A9D8F"
C_AMBER = "#E9A03B"
C_RED = "#C84B31"
C_SLATE = "#6C757D"
C_PURPLE = "#6A4C93"

# ==============================================================================
# FIGURE 1: Primary Endpoint Decomposition & Ex-Post Attainability Bound
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.00), gridspec_kw={"width_ratios": [1.55, 1.0]})

pg = L["primary_endpoint"]["per_graph"]
labels = [SHORT[r["graph"]] for r in pg]
y_out = np.array([r["outside_service_sec"] for r in pg])
d_per_job = np.array([r["D_g_incremental_trial_sec"] / 200.0 for r in pg])

x = np.arange(len(labels))
w = 0.37
ax1.bar(x - w/2, y_out, width=w, color=C_TEAL, alpha=0.88, edgecolor="black", linewidth=0.5,
        label=r"Outside service ceiling $\bar{Y}_g^O$ (s/job)")
ax1.bar(x + w/2, d_per_job, width=w, color=C_RED, alpha=0.88, edgecolor="black", linewidth=0.5,
        label=r"Incremental trial cost $D_g / 200$ (s/job)")

# Stratum dividers capped below header area so they never collide with legends/text
ymax1 = 46.5
ax1.set_ylim(0, ymax1)
ax1.plot([2.5, 2.5], [0, 38.5], color="#555555", linestyle=":", linewidth=0.9, zorder=1)
ax1.plot([7.5, 7.5], [0, 42.5], color="#555555", linestyle=":", linewidth=0.9, zorder=1)
ax1.text(1.0, 44.8, "Easy (Tight-LP)", ha="center", va="top", fontsize=7.9, style="italic", color="#333333")
ax1.text(5.0, 44.8, "Medium (Consolidatable)", ha="center", va="top", fontsize=7.9, style="italic", color="#333333")
ax1.text(8.5, 44.8, "Hard", ha="center", va="top", fontsize=7.9, style="italic", color="#333333")

# Dynamically annotate any graph(s) with positive ex-post attainability bound
att = L["post_hoc_decompositions"]["ex_post_attainability_bound"]
n_graphs = len(pg)
pos_att_idx = [i for i, r in enumerate(pg) if att["per_graph"][r["graph"]]["ex_post_upper_bound"] > 0]
n_neg_att = n_graphs - len(pos_att_idx)
n_pos_loo = sum(1 for r in pg if r["loo_mean_saving"] > 0)
if len(pos_att_idx) == 1:
    pi = pos_att_idx[0]
    ax1.annotate("Only graph with\n" + r"$\bar{Y}_g^O > D_g/200$",
                 xy=(pi - w/2, y_out[pi] + 0.4), xytext=(pi - 0.55, 17.5),
                 fontsize=7.8, color=C_NAVY, ha="center", fontweight="bold", linespacing=1.25,
                 bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor=C_NAVY, lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.9))

box_txt = (
    f"Pooled {n_graphs}-graph mean:\n"
    f"$\\bar{{Y}}^O = {att['mean_outside_service_Y_O']:.2f}$ vs. $\\bar{{D}}/200 = {att['mean_incremental_trial_D_over_200']:.2f}$ s/job\n"
    f"Ex-post ceiling $\\approx {att['pooled_upper_bound_sec_per_job']:.2f}$ s/job ({n_neg_att}/{n_graphs} $< 0$)"
)
ax1.text(0.02, 0.87, box_txt, transform=ax1.transAxes, fontsize=7.6, va="top",
         bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor="#999999", lw=0.7), zorder=5)

ax1.set_xticks(x)
ax1.set_xticklabels(labels, rotation=26, ha="right")
ax1.set_ylabel("Seconds per deployment job ($N = 200$)")
ax1.set_title("(a) Trial Entry Cost vs. Outside Service Ceiling", pad=22)
ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 1.11), ncol=2, frameon=False, fontsize=7.9)

# Panel (b): Three-way total cost ladder (clean headroom, zero arrow/label collisions)
tw = L["primary_endpoint"]["three_way_benchmark_comparison"]
cats = ["Fixed Cold\n(no setup)", "Paid Outside\n(Cold/Retr.)", "Full Policy\n(Selector)"]
vals = [tw["fixed_cold_zero_setup_sec_per_job"], tw["paid_outside_rule_sec_per_job"], tw["full_policy_sec_per_job"]]
cols = [C_SLATE, C_NAVY, C_RED]
bars = ax2.bar(np.arange(3), vals, width=0.46, color=cols, alpha=0.9, edgecolor="black", linewidth=0.5, zorder=3)
for bar, v in zip(bars, vals):
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.45, f"{v:.2f} s", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

# Exact geometrically faithful dotted line at y = vals[1] (8.61 s) starting from right edge of Paid Outside bar (x=1.23)
ax2.plot([1.23, 1.73], [vals[1], vals[1]], color="#333333", lw=0.9, ls=":")
ax2.plot([1.50, 1.77], [vals[2], vals[2]], color="#333333", lw=0.9, ls=":")
ax2.annotate("", xy=(1.55, vals[2]), xytext=(1.55, vals[1]),
             arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.15))
ax2.text(0.84, 15.1,
         f"Primary $\\bar{{\\Delta}} = {L['primary_endpoint']['mean_saving_sec_per_job']:.2f}$ s/job\n({n_pos_loo}/{n_graphs} LOO $> 0$)",
         ha="center", va="center", fontsize=7.6, color=C_RED, fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.7), zorder=5)

inf = L["primary_endpoint"]["post_hoc_influence_diagnostics"]
ax2.text(0.03, 0.96,
         f"Post-hoc influence:\nDrop Sioux: {inf['drop_sioux_9graph_mean']:.2f} s/job\nDrop R08 & Sioux: {inf['drop_r08_and_sioux_8graph_mean']:.2f} s/job",
         transform=ax2.transAxes, fontsize=7.5, va="top",
         bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8F9FA", edgecolor="#999999", lw=0.7), zorder=5)

ax2.set_ylim(0, 22.8)
ax2.set_xticks(np.arange(3))
ax2.set_xticklabels(cats)
ax2.set_ylabel("Mean total cost per job (s/job)")
ax2.set_title("(b) Three-Way Total Cost Benchmark", pad=22)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_primary_voi_decomposition.pdf")
plt.close(fig)

# ==============================================================================
# FIGURE 2: Pooled Speed-Ranking Reversal & 37/37 ULP-Inversion Forensics
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.00), gridspec_kw={"width_ratios": [1.18, 1.0]})

sr = L["post_hoc_decompositions"]["speed_ranking_reversal"]
sw_s = sr["Screened-Whole"]
co_s = sr["Cold"]

metrics = ["Cond. Issued\nTime", "All-Instance\nReturn Time", "Primary Score\n$Y$ (30s cap)", "Ambiguous\nas GOOD"]
sw_v = [sw_s["cond_issued_mean_sec"], sw_s["return_mean_sec"], sw_s["primary_score_Y_sec"], sw_s["ambiguity_as_good_sec"]]
co_v = [co_s["cond_issued_mean_sec"], co_s["return_mean_sec"], co_s["primary_score_Y_sec"], co_s["ambiguity_as_good_sec"]]

m_tot = sw_s["GOOD"] + sw_s["AMBIGUOUS"] + sw_s["UNCERTIFIED"]
d_sr = sr["diff_sw_minus_cold"]
n_extra_nongood = co_s["GOOD"] - sw_s["GOOD"]

xm = np.arange(len(metrics))
wm = 0.34
b_co = ax1.bar(xm - wm/2, co_v, width=wm, color=C_NAVY, alpha=0.88, edgecolor="black", linewidth=0.5,
               label=f"Cold ({co_s['GOOD']}/{m_tot} GOOD)")
b_sw = ax1.bar(xm + wm/2, sw_v, width=wm, color=C_AMBER, alpha=0.92, edgecolor="black", linewidth=0.5,
               label=f"Screened-Whole ({sw_s['GOOD']}/{m_tot} GOOD)")

for bars_grp in (b_co, b_sw):
    for bar in bars_grp:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, h + 0.14, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)

# Generous headroom (ylim 9.5) so regime headings & decomposition box NEVER touch bars or labels!
ax1.set_ylim(0, 9.5)
ax1.axvline(1.5, color="#555555", linestyle=":", linewidth=0.95)
raw_win_lbl = "Screened-Whole faster\n(raw timing)" if d_sr["return_mean_sec"] < 0 else "Cold faster\n(raw timing)"
grd_win_lbl = (
    f"Cold wins on graded score\n({d_sr['primary_score_delta_sec']:+.2f} s reversal)"
    if d_sr["primary_score_delta_sec"] > 0
    else f"Screened-Whole wins graded\n({d_sr['primary_score_delta_sec']:+.2f} s)"
)
ax1.text(0.5, 9.15, raw_win_lbl, ha="center", va="top", fontsize=7.9, color=C_TEAL, fontweight="bold")
ax1.text(2.5, 9.15, grd_win_lbl, ha="center", va="top", fontsize=7.9, color=C_RED, fontweight="bold")

ax1.text(0.02, 0.80,
         f"Exact $\\Delta Y$ decomposition:\n"
         f"GOOD-time: ${d_sr['good_time_term_delta_sec']:+.3f}$ s\n"
         f"$+{n_extra_nongood}$ non-GOOD: ${d_sr['non_good_penalty_delta_sec']:+.3f}$ s\n"
         f"Net $\\Delta Y$: ${d_sr['primary_score_delta_sec']:+.3f}$ s",
         transform=ax1.transAxes, fontsize=7.4, va="top",
         bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF9EC", edgecolor=C_AMBER, lw=0.7), zorder=5)

ax1.set_xticks(xm)
ax1.set_xticklabels(metrics)
ax1.set_ylabel(f"Pooled HiGHS mean (s, $m={m_tot}$)")
ax1.set_title("(a) Pooled HiGHS Speed-Ranking Reversal", pad=22)
ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 1.11), ncol=2, frameon=False, fontsize=7.8)

# Panel (b): Dynamically discovered Non-Overtime Uncertified ULP-Inversion Breakdown
forensics = L["non_overtime_uncertified_forensics"]["rows"]
bg_counts = Counter((r["backend"], r["graph"]) for r in forensics)
bg_pairs = sorted(bg_counts.keys(), key=lambda bg: (bg[0] != "highs", -bg_counts[bg], bg[1]))
sw_cnts, other_cnts, max_ulps, bg_labels = [], [], [], []
for be, g in bg_pairs:
    sub = [r for r in forensics if r["backend"] == be and r["graph"] == g]
    sw_c = sum(1 for r in sub if r["arm"] == "Screened-Whole")
    ot_c = len(sub) - sw_c
    arms_set = sorted({r["arm"] for r in sub})
    be_s = "HiGHS" if be == "highs" else "SCIP"
    arm_desc = "SW" if arms_set == ["Screened-Whole"] else f"{len(arms_set)} arms"
    ulps = [r["ulps_l_over_u"] for r in sub]
    sw_cnts.append(sw_c); other_cnts.append(ot_c)
    max_ulps.append((min(ulps), max(ulps)))
    bg_labels.append(f"{SHORT[g]}\n({be_s}, {arm_desc})")

yb = np.arange(len(bg_pairs))
n_for_tot = len(forensics)
n_for_sw = sum(sw_cnts)
n_for_ot = sum(other_cnts)
n_for_opt = sum(1 for r in forensics if r["status"] == "Optimal")
n_for_ver = sum(1 for r in forensics if r["terminal_verified"])
ulp_min_all = int(round(min(r["ulps_l_over_u"] for r in forensics)))
ulp_max_all = int(round(max(r["ulps_l_over_u"] for r in forensics)))

ax2.barh(yb, sw_cnts, height=0.52, color=C_RED, alpha=0.88, edgecolor="black", lw=0.5,
         label=f"Screened-Whole ({n_for_sw} cases)")
ax2.barh(yb, other_cnts, left=sw_cnts, height=0.52, color=C_PURPLE, alpha=0.82, edgecolor="black", lw=0.5,
         label=f"Other restricted arms ({n_for_ot} cases)")

for i, (s_c, o_c, (umin, umax)) in enumerate(zip(sw_cnts, other_cnts, max_ulps)):
    tot = s_c + o_c
    u_txt = f"{int(round(umin))} ULP" if abs(umin - umax) < 0.1 else f"{int(round(umin))}–{int(round(umax))} ULP"
    ax2.text(tot + 0.6, i, f"{tot} ({u_txt})", va="center", ha="left", fontsize=7.9)

ax2.set_yticks(yb)
ax2.set_yticklabels(bg_labels)
ax2.invert_yaxis()
ax2.set_xlim(0, 38.0)
ax2.set_xlabel(f"Non-overtime UNCERTIFIED count ({n_for_opt}/{n_for_tot} Optimal, {n_for_ver}/{n_for_tot} verified)")
ax2.set_title(f"(b) Exact Forensics: {n_for_opt}/{n_for_tot} Are {ulp_min_all}–{ulp_max_all} ULP Inversions", pad=22)
ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig2_speed_reversal_and_ulp_forensics.pdf")
plt.close(fig)

# ==============================================================================
# FIGURE 3: France Price Sensitivity Frontier & 4-Graph Cross-Solver SCIP DiD
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.00), gridspec_kw={"width_ratios": [1.08, 1.0]})

fb = L["post_hoc_decompositions"]["france_breakeven_and_price_sensitivity"]["binary"]
fu = L["post_hoc_decompositions"]["france_breakeven_and_price_sensitivity"]["ub_crc"]
N_grid = np.linspace(150, 1100, 300)

P_be_bin = N_grid * fb["gross_saving_g_vs_retrieval"] - fb["incremental_setup_F_sec"]
P_tau_bin = N_grid * (fb["gross_saving_g_vs_retrieval"] - 0.25) - fb["incremental_setup_F_sec"]
P_be_ub = N_grid * fu["gross_saving_g_vs_retrieval"] - fu["incremental_setup_F_sec"]

ax1.plot(N_grid, P_be_bin, color=C_NAVY, lw=2.0,
         label=f"Binary break-even ($\\tau=0$, $N^*={fb['integer_breakeven_N']}$)")
ax1.plot(N_grid, P_tau_bin, color=C_TEAL, lw=2.0, linestyle="--", label=r"Binary $\tau=0.25$ s/job ceiling")
ax1.plot(N_grid, P_be_ub, color=C_SLATE, lw=1.4, linestyle=":",
         label=f"UB-CRC break-even ($\\tau=0$, $N^*={fu['integer_breakeven_N']}$)")

ax1.axhline(fb["implied_realized_cal_ref_cost_sec"], color=C_AMBER, lw=1.35, linestyle="-.")
ax1.text(170, fb["implied_realized_cal_ref_cost_sec"] + 26,
         f"Implied realized cal-ref $P = {fb['implied_realized_cal_ref_cost_sec']:.1f}$ s",
         fontsize=7.5, color="#9A6300", fontweight="bold")

ax1.axhline(fb["estimated_cal_ref_cost_sec"], color=C_RED, lw=1.35, linestyle="-.")
ax1.text(170, fb["estimated_cal_ref_cost_sec"] + 26,
         f"Training-estimated $\\hat{{P}} = {fb['estimated_cal_ref_cost_sec']:.1f}$ s",
         fontsize=7.5, color=C_RED, fontweight="bold")

# Place both point callouts in completely open whitespace BELOW the teal dashed curve with opaque white boxes!
ax1.scatter([500, 1000], [fb["price_ceiling_tau025_N500"], fb["price_ceiling_tau025_N1000"]],
            color=C_TEAL, s=38, zorder=6, edgecolor="black", lw=0.6)
ax1.annotate(f"$(500,\\ {fb['price_ceiling_tau025_N500']:.1f}\\ \\mathrm{{s}})$",
             xy=(500, fb["price_ceiling_tau025_N500"]), xytext=(655, -80),
             fontsize=7.7, color="#145A52", fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_TEAL, lw=0.7),
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))
ax1.annotate(f"$(1000,\\ {fb['price_ceiling_tau025_N1000']:.1f}\\ \\mathrm{{s}})$",
             xy=(1000, fb["price_ceiling_tau025_N1000"]), xytext=(910, 265),
             fontsize=7.7, color="#145A52", fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_TEAL, lw=0.7),
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))

ax1.axhline(0, color="black", lw=0.7)
ax1.set_xlim(150, 1110)
ax1.set_ylim(-170, 1180)
ax1.set_xlabel("Deployment horizon $N$ (jobs)")
ax1.set_ylabel(r"Max tolerable added ref. price $P$ (s)")
ax1.set_title("(a) France Post-Hoc Fixed-Action Price Sensitivity", pad=22)
ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, fontsize=7.4)

# Panel (b): 4-Graph HiGHS vs PySCIPOpt 6.2.1 Screened-Whole & Cold + DiD
scip_gs = ["canad_r05.5", "sndlib_france", "sndlib_geant", "canad_r08.9"]
did_map = {(r["graph"], r["arm"]): r for r in L["scip_minus_highs_did_16"]}

x4 = np.arange(len(scip_gs))
w4 = 0.20
h_cold = [did_map[(g, "Screened-Whole")]["highs_cold_sec"] for g in scip_gs]
h_sw   = [did_map[(g, "Screened-Whole")]["highs_service_sec"] for g in scip_gs]
s_cold = [did_map[(g, "Screened-Whole")]["scip_cold_sec"] for g in scip_gs]
s_sw   = [did_map[(g, "Screened-Whole")]["scip_service_sec"] for g in scip_gs]
dids   = [did_map[(g, "Screened-Whole")]["scip_minus_highs_did"] for g in scip_gs]

ax2.bar(x4 - 1.5*w4, h_cold, width=w4, color=C_NAVY, alpha=0.52, edgecolor="black", lw=0.4, label="HiGHS Cold")
ax2.bar(x4 - 0.5*w4, h_sw,   width=w4, color=C_NAVY, alpha=0.95, edgecolor="black", lw=0.4, label="HiGHS Screened-Whole")
ax2.bar(x4 + 0.5*w4, s_cold, width=w4, color=C_RED,  alpha=0.48, edgecolor="black", lw=0.4, label="SCIP Cold")
ax2.bar(x4 + 1.5*w4, s_sw,   width=w4, color=C_RED,  alpha=0.95, edgecolor="black", lw=0.4, label="SCIP Screened-Whole")

for i, (g, dv) in enumerate(zip(scip_gs, dids)):
    top = max(h_cold[i], h_sw[i], s_cold[i], s_sw[i])
    col = C_TEAL if dv < 0 else C_RED
    ax2.text(i, top + 0.55, f"DiD\n{dv:+.2f} s", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

ax2.set_xticks(x4)
ax2.set_xticklabels([SHORT[g] for g in scip_gs])
ax2.set_ylim(0, 24.5)
ax2.set_ylabel("Primary graded service score $Y$ (s/job)")
ax2.set_title("(b) Cross-Solver HiGHS vs. PySCIPOpt 6.2.1", pad=22)
ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.11), ncol=2, frameon=False, fontsize=7.5)

n_scip_geant_ulp = sum(1 for r in forensics if r["backend"] == "scip" and r["graph"] == "sndlib_geant")
ax2.text(0.03, 0.94,
         f"4-graph mean DiD:\nScreened-Whole: ${L['scip_minus_highs_did_means']['Screened-Whole']:+.4f}$ s\n(Geant SCIP includes {n_scip_geant_ulp} ULP inversions)",
         transform=ax2.transAxes, fontsize=7.4, va="top",
         bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8F9FA", edgecolor="#999999", lw=0.7))

plt.tight_layout()
fig.savefig(FIG_DIR / "fig3_france_price_sensitivity_and_scip.pdf")
plt.close(fig)

# ==============================================================================
# FIGURE 4: Probe-Saving Concentration & Live Empirical Sawtooth Prefix Trajectory
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.05), gridspec_kw={"width_ratios": [1.05, 1.1]})

orders = ["Screened-Whole", "Whole", "DeferDF", "Partial"]
ord_names = ["Screened-\nWhole", "Whole", "DeferDF", "Partial"]
ord_lbls = [f"{nm}\n({L['probe_orders'][o]['total_calls']} calls)" for nm, o in zip(ord_names, orders)]
hard2 = [L["probe_orders"][o]["hard2_r08_sioux_wall_sec"] for o in orders]
other8 = [L["probe_orders"][o]["other8_wall_sec"] for o in orders]
tot_save_sw = L["probe_orders"]["Whole"]["total_wall_sec"] - L["probe_orders"]["Screened-Whole"]["total_wall_sec"]
hard2_save_sw = L["probe_orders"]["Whole"]["hard2_r08_sioux_wall_sec"] - L["probe_orders"]["Screened-Whole"]["hard2_r08_sioux_wall_sec"]
pct_hard2_save = 100.0 * hard2_save_sw / tot_save_sw
part_sioux = L["probe_orders"]["Partial"]["per_graph"]["siouxfalls_hop_scaled"]

xo = np.arange(len(orders))
ax1.bar(xo, other8, width=0.48, color=C_NAVY, alpha=0.88, edgecolor="black", lw=0.5, label="Other 8 graphs")
ax1.bar(xo, hard2, bottom=other8, width=0.48, color=C_RED, alpha=0.88, edgecolor="black", lw=0.5, label="R08 + Sioux (fallback)")

for i, (o8, h2) in enumerate(zip(other8, hard2)):
    tot = o8 + h2
    ax1.text(i, tot + 4.0, f"{tot:.1f} s", ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    if o8 > 14:
        ax1.text(i, o8 / 2, f"{o8:.1f}", ha="center", va="center", fontsize=7.4, color="white", fontweight="bold")
    if h2 > 22:
        ax1.text(i, o8 + h2 / 2, f"{h2:.1f}", ha="center", va="center", fontsize=7.4, color="white", fontweight="bold")

# High-contrast arrows landing cleanly on bar exterior edges (never cutting through labels!)
ax1.annotate(f"{pct_hard2_save:.2f}% of Screened-Whole\nsaving vs. Whole comes\nfrom R08 + Sioux ({hard2_save_sw:.1f} s)",
             xy=(0.76, other8[1] + hard2[1]/2), xytext=(0.95, 130), fontsize=7.5, color=C_NAVY, ha="center",
             bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8F9FA", edgecolor=C_NAVY, lw=0.7),
             arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95, connectionstyle="arc3,rad=0.18"))
ax1.annotate(f"Partial Sioux alone:\n{part_sioux['probe_count']} calls, {part_sioux['wall_sec']:.1f} s",
             xy=(2.74, 162), xytext=(1.70, 185), fontsize=7.6, color="#222222", ha="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F5", edgecolor=C_RED, lw=0.7),
             arrowprops=dict(arrowstyle="->", color="#222222", lw=0.95))

ax1.set_xticks(xo)
ax1.set_xticklabels(ord_lbls)
ax1.set_ylim(0, 236)
ax1.set_ylabel("Total 10-graph calibration wall clock (s)")
ax1.set_title("(a) Binary Probe-Order Cost Concentration", pad=22)
ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 1.11), ncol=2, frameon=False, fontsize=7.9)

# Panel (b): Evenly spaced categorical positions with visual cluster gaps so ticks NEVER overlap,
# and legend placed cleanly above the panel!
pref = L["prefix_diagnostics_32"]
ns = [58, 59, 60, 78, 79, 80, 98, 99]
# Categorical x-coordinates with clean cluster gaps: [0, 1, 2] | [3.6, 4.6, 5.6] | [7.2, 8.2]
x_pos = [0.0, 1.0, 2.0, 3.6, 4.6, 5.6, 7.2, 8.2]
def classify_prefix_label(gname: str) -> str:
    rows_g = [next(r for r in pref if r["graph"] == gname and r["prefix_n"] == n) for n in ns]
    ys_g = [r["cutoff_idx"] for r in rows_g]
    fbs_g = [r["fallback"] for r in rows_g]
    nm = SHORT[gname]
    if all(fbs_g):
        return f"{nm} (all-prefix fallback, {ys_g[0]})"
    if len(set(ys_g)) == 1:
        return f"{nm} (constant cutoff, {ys_g[0]})"
    has_drop = any(ys_g[i + 1] < ys_g[i] for i in range(len(ys_g) - 1))
    has_rise = any(ys_g[i + 1] > ys_g[i] for i in range(len(ys_g) - 1))
    if has_drop and has_rise:
        return f"{nm} (non-monotone: ${max(ys_g)}\\leftrightarrow {min(ys_g)}$)"
    if has_rise:
        return f"{nm} (rising: ${min(ys_g)}\\to {max(ys_g)}$)"
    return f"{nm} (falling: ${max(ys_g)}\\to {min(ys_g)}$)"

styles = {
    "canad_r08.9":   (C_RED,    "s", "-",  classify_prefix_label("canad_r08.9")),
    "sndlib_france": (C_TEAL,   "o", "-",  classify_prefix_label("sndlib_france")),
    "sndlib_geant":  (C_AMBER,  "^", "--", classify_prefix_label("sndlib_geant")),
    "canad_r05.5":   (C_NAVY,   "D", ":",  classify_prefix_label("canad_r05.5")),
}
for gname, (col, mk, ls, lbl) in styles.items():
    ys = [next(r["cutoff_idx"] for r in pref if r["graph"] == gname and r["prefix_n"] == n) for n in ns]
    ax2.plot(x_pos, ys, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.5, label=lbl, zorder=4)

# Vertical tooth-edge markers at n=59 (x=1.0), 79 (x=4.6), 99 (x=8.2)
for te, xp in [(59, 1.0), (79, 4.6), (99, 8.2)]:
    ax2.axvline(xp, color="#888888", linestyle=":", linewidth=0.95, zorder=1)
    ax2.text(xp, 15.52, f"$n^*={te}$", ha="center", va="bottom", fontsize=7.5, color="#333333",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.95), zorder=5)

# Annotate any tooth-edge drop dynamically
fr_ys = [next(r["cutoff_idx"] for r in pref if r["graph"] == "sndlib_france" and r["prefix_n"] == n) for n in ns]
if fr_ys[-1] < fr_ys[-2]:
    ax2.annotate("Sawtooth drop\nat tooth edge", xy=(x_pos[-1], fr_ys[-1] + 0.15), xytext=(6.65, 13.5),
                 fontsize=7.4, color="#145A52", ha="center", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_TEAL, lw=0.6),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))

ax2.set_xticks(x_pos)
ax2.set_xticklabels([str(n) for n in ns])
ax2.set_xlim(-0.55, 8.95)
ax2.set_ylim(9.3, 16.35)
ax2.set_yticks([10, 11, 12, 13, 14, 15])
ax2.set_xlabel("Preregistered calibration prefix $n$ (clustered around tooth edges)")
ax2.set_ylabel("Calibrated Grid cutoff $\\hat{m}$ ($15=$ full domain)")
ax2.set_title("(b) Empirical Sawtooth & Pinned Prefix Trajectories", pad=38)
ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.14), ncol=2, frameon=False, fontsize=7.3, columnspacing=0.9)

plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_probe_concentration_and_sawtooth.pdf")
plt.close(fig)

print("Regenerated all 4 clean flagship PDFs successfully!")
