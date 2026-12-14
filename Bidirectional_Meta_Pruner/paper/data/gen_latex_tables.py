"""Deterministically generate LaTeX table fragments from paper/data/paper_truth_ledger.json."""
import json, math, pathlib

PAPER_DIR = pathlib.Path(__file__).resolve().parents[1]
L = json.loads((PAPER_DIR / "data" / "paper_truth_ledger.json").read_text())
TDIR = PAPER_DIR / "tables_gen"
TDIR.mkdir(parents=True, exist_ok=True)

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
STRAT_SHORT = {
    "Easy (Tight-LP)": "Easy",
    "Medium (Consolidatable)": "Medium",
    "Hard": "Hard",
}
SOURCE_SHORT = {
    "canad_r02.1": "Canad",
    "canad_r05.5": "Canad",
    "canad_r07.5": "Canad",
    "canad_r08.9": "Canad",
    "sndlib_abilene": "SNDlib",
    "sndlib_polska": "SNDlib",
    "sndlib_pdh": "SNDlib",
    "sndlib_geant": "SNDlib",
    "sndlib_france": "SNDlib",
    "siouxfalls_hop_scaled": "SiouxFalls",
}

def fmt_signed(x, d=4):
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$") if x < 0 else f"$+${x:.{d}f}"

def fmt_num(x, d=4):
    if x < 0:
        return f"$-${abs(x):.{d}f}"
    return f"{x:.{d}f}"

# ------------------------------------------------------------------------------
# MAIN TABLE 2: 10-Graph Primary Endpoint Comparison (binary_marginal/200/train_only)
# ------------------------------------------------------------------------------
rows = []
att = L["post_hoc_decompositions"]["ex_post_attainability_bound"]["per_graph"]
for r in L["primary_endpoint"]["per_graph"]:
    g = r["graph"]
    b = att[g]["ex_post_upper_bound"]
    rows.append(
        f"{SHORT[g]} & {STRAT_SHORT[r['stratum']]} & {r['outside_arm']} & "
        f"{r['outside_service_sec']:.4f} & {r['D_g_incremental_trial_sec']/200.0:.4f} & "
        f"{fmt_signed(r['saving_per_job'])} & {fmt_signed(r['loo_mean_saving'])} & "
        f"{fmt_signed(b)} \\\\"
    )
pe = L["primary_endpoint"]
att_all = L["post_hoc_decompositions"]["ex_post_attainability_bound"]
pg_rows = pe["per_graph"]
n_cold_out = sum(1 for r in pg_rows if r["outside_arm"] == "Cold")
n_retr_out = sum(1 for r in pg_rows if r["outside_arm"] == "Retrieval")
n_pos_loo = sum(1 for r in pg_rows if r["loo_mean_saving"] > 0)
rows.append(r"\midrule")
rows.append(
    f"\\textbf{{{len(pg_rows)}-Graph Mean}} & All & {n_cold_out} Cold / {n_retr_out} Retr. & "
    f"\\textbf{{{att_all['mean_outside_service_Y_O']:.4f}}} & "
    f"\\textbf{{{att_all['mean_incremental_trial_D_over_200']:.4f}}} & "
    f"\\textbf{{{fmt_signed(pe['mean_saving_sec_per_job'])}}} & "
    f"{n_pos_loo}/{len(pg_rows)} $> 0$ & \\textbf{{{fmt_signed(att_all['pooled_upper_bound_sec_per_job'])}}} \\\\"
)
(TDIR / "tab2_primary_rows.tex").write_text("\n".join(rows)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# MAIN TABLE 3: Delivery Grading Totals (3,072 evals) + Speed-Ranking Reversal
# ------------------------------------------------------------------------------
gt = L["grading_totals"]
h_cells = [c for c in L["cells_96"] if c["backend"] == "highs"]
s_cells = [c for c in L["cells_96"] if c["backend"] == "scip"]
h_arms_n = len({c["arm"] for c in h_cells})
s_arms_n = len({c["arm"] for c in s_cells})
h_tot_eval = sum(c["n"] for c in h_cells)
s_tot_eval = sum(c["n"] for c in s_cells)
h_targ_n = h_tot_eval // h_arms_n
s_targ_n = s_tot_eval // s_arms_n
all_tot_eval = h_tot_eval + s_tot_eval
t3a = [
    f"HiGHS & ${h_targ_n} \\times {h_arms_n} = {h_tot_eval:,}$ & {gt['highs']['GOOD']:,} & {gt['highs']['BAD']} & {gt['highs']['AMBIGUOUS']} & {gt['highs']['UNCERTIFIED']} & {gt['highs']['overtime']} & {gt['highs']['issued']:,} \\\\",
    f"PySCIPOpt 6.2.1 & ${s_targ_n} \\times {s_arms_n} = {s_tot_eval:,}$ & {gt['scip']['GOOD']:,} & {gt['scip']['BAD']} & {gt['scip']['AMBIGUOUS']} & {gt['scip']['UNCERTIFIED']} & {gt['scip']['overtime']} & {gt['scip']['issued']:,} \\\\",
    r"\midrule",
    f"\\textbf{{Total}} & \\textbf{{{all_tot_eval:,}}} & \\textbf{{{gt['combined']['GOOD']:,}}} & \\textbf{{{gt['combined']['BAD']}}} & \\textbf{{{gt['combined']['AMBIGUOUS']}}} & \\textbf{{{gt['combined']['UNCERTIFIED']}}} & \\textbf{{{gt['combined']['overtime']}}} & \\textbf{{{gt['combined']['issued']:,}}} \\\\",
]
(TDIR / "tab3a_grading_rows.tex").write_text("\n".join(t3a)  + "\n\\bottomrule\n")

sr = L["post_hoc_decompositions"]["speed_ranking_reversal"]
sw, co, df = sr["Screened-Whole"], sr["Cold"], sr["diff_sw_minus_cold"]
m_rev = sw["GOOD"] + sw["AMBIGUOUS"] + sw["UNCERTIFIED"]
d_good = sw["GOOD"] - co["GOOD"]
d_good_s = f"$-${abs(d_good)}" if d_good < 0 else f"$+${d_good}"
sw_ulp_highs = [
    x for x in L["non_overtime_uncertified_forensics"]["rows"]
    if x["backend"] == "highs" and x["arm"] == "Screened-Whole"
]
sw_hyp_y = sw["primary_score_Y_sec"] - sum(30.0 - x["return_wall_sec"] for x in sw_ulp_highs) / float(m_rev)
hyp_diff = sw_hyp_y - co["primary_score_Y_sec"]
t3b = [
    f"Conditional issued time (s) & {sw['cond_issued_mean_sec']:.4f} & {co['cond_issued_mean_sec']:.4f} & {fmt_signed(df['cond_issued_mean_sec'])} \\\\",
    f"All-instance return time (s) & {sw['return_mean_sec']:.4f} & {co['return_mean_sec']:.4f} & {fmt_signed(df['return_mean_sec'])} \\\\",
    f"GOOD / AMBIGUOUS / UNCERTIFIED ($m={m_rev}$) & {sw['GOOD']} / {sw['AMBIGUOUS']} / {sw['UNCERTIFIED']} & {co['GOOD']} / {co['AMBIGUOUS']} / {co['UNCERTIFIED']} & {d_good_s} GOOD \\\\",
    f"Primary graded score $Y$ (s/job) & {sw['primary_score_Y_sec']:.4f} & {co['primary_score_Y_sec']:.4f} & {fmt_signed(df['primary_score_delta_sec'])} \\\\",
    f"Lenient score (AMBIGUOUS as GOOD, s/job) & {sw['ambiguity_as_good_sec']:.4f} & {co['ambiguity_as_good_sec']:.4f} & {fmt_signed(df['ambiguity_as_good_delta_sec'])} \\\\",
    r"\midrule",
    f"\\textit{{Descriptive: if {len(sw_ulp_highs)} SW ULP cases hit GOOD at return}} & {sw_hyp_y:.4f} & {co['primary_score_Y_sec']:.4f} & {fmt_signed(hyp_diff)} \\\\",
]
(TDIR / "tab3b_reversal_rows.tex").write_text("\n".join(t3b)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# MAIN TABLE 4: France Amortization & 4-Graph Cross-Solver SCIP vs HiGHS
# ------------------------------------------------------------------------------
fb = L["post_hoc_decompositions"]["france_breakeven_and_price_sensitivity"]["binary"]
fu = L["post_hoc_decompositions"]["france_breakeven_and_price_sensitivity"]["ub_crc"]
t4a = [
    f"Binary (\\texttt{{Screened-Whole}}) & {fb['incremental_setup_F_sec']:.4f} & {fb['gross_saving_g_vs_retrieval']:.4f} & {fmt_signed(fb['net_saving_N500'])} & {fmt_signed(fb['net_saving_N1000'])} & {fb['integer_breakeven_N']} ({fb['continuous_breakeven_N']:.2f}) \\\\",
    f"UB-CRC (\\texttt{{UB-CRC-Probed}}) & {fu['incremental_setup_F_sec']:.4f} & {fu['gross_saving_g_vs_retrieval']:.4f} & {fmt_signed(fu['net_saving_N500'])} & {fmt_signed(fu['net_saving_N1000'])} & {fu['integer_breakeven_N']} ({fu['continuous_breakeven_N']:.2f}) \\\\",
]
(TDIR / "tab4a_france_rows.tex").write_text("\n".join(t4a)  + "\n\\bottomrule\n")

did_map = {(r["graph"], r["arm"]): r for r in L["scip_minus_highs_did_16"]}
t4b = []
for g in ["canad_r05.5", "sndlib_france", "sndlib_geant", "canad_r08.9"]:
    r = did_map[(g, "Screened-Whole")]
    t4b.append(
        f"{SHORT[g]} & {r['highs_cold_sec']:.4f} & {r['highs_service_sec']:.4f} & {r['highs_vs_cold_ratio']:.2f}$\\times$ & "
        f"{r['scip_cold_sec']:.4f} & {r['scip_service_sec']:.4f} & {r['scip_vs_cold_ratio']:.2f}$\\times$ & "
        f"{fmt_signed(r['scip_minus_highs_did'])} \\\\"
    )
t4b.append(r"\midrule")
t4b.append(
    f"\\textbf{{4-Graph Mean DiD}} & \\multicolumn{{6}}{{c}}{{Paired SCIP minus HiGHS relative to Cold}} & "
    f"\\textbf{{{fmt_signed(L['scip_minus_highs_did_means']['Screened-Whole'])}}} \\\\"
)
(TDIR / "tab4b_scip_rows.tex").write_text("\n".join(t4b)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# MAIN TABLE 5: Calibration Probe Orders & Concentration
# ------------------------------------------------------------------------------
po = L["probe_orders"]
t5 = []
for o in ["Screened-Whole", "Whole", "DeferDF", "Partial"]:
    d = po[o]
    t5.append(
        f"\\texttt{{{o}}} & {d['total_calls']} & {d['total_wall_sec']:.4f} & "
        f"{d['hard2_r08_sioux_wall_sec']:.4f} & {d['other8_wall_sec']:.4f} \\\\"
    )
t5.append(r"\midrule")
ubp = po["UB-CRC-Probed"]
t5.append(
    f"\\texttt{{UB-CRC-Probed}} (separate contract) & {ubp['total_calls']} & {ubp['total_wall_sec']:.4f} & "
    f"{ubp['hard2_r08_sioux_wall_sec']:.4f} & {ubp['other8_wall_sec']:.4f} \\\\"
)
(TDIR / "tab5_probe_rows.tex").write_text("\n".join(t5)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# EC TABLE EC.3: 10 Public Topologies
# ------------------------------------------------------------------------------
ec3 = []
for r in L["primary_endpoint"]["per_graph"]:
    g = r["graph"]
    m = L["topology_metadata"][g]
    te = L["training_estimates_and_prediction_errors"][g]["training_estimates"]
    scip_flag = "Yes" if g in ("canad_r05.5", "sndlib_geant", "sndlib_france", "canad_r08.9") else "No"
    ec3.append(
        f"{SHORT[g]} & {SOURCE_SHORT[g]} & {STRAT_SHORT[r['stratum']]} & "
        f"{m['n_nodes']} & {m['n_arcs']} & {m['n_commodities']} & "
        f"{100.0*te['mean_lp_gap']:.2f}\\% & {scip_flag} \\\\"
    )
(TDIR / "ec3_topologies_rows.tex").write_text("\n".join(ec3)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# EC TABLE EC.4: All 24 Economic Scenarios
# ------------------------------------------------------------------------------
ec4 = []
OWN_LBL = {"none": "None", "train_only": "Train", "train_and_cal": "Train+Cal"}
CON_LBL = {"binary_marginal": "Binary", "ub_crc_expected": "UB-CRC"}
for sc in sorted(L["scenarios_24"], key=lambda s: (s["contract"], s["N"], ["none","train_only","train_and_cal"].index(s["ownership"]))):
    ec4.append(
        f"{CON_LBL[sc['contract']]} & {sc['N']} & {OWN_LBL[sc['ownership']]} & "
        f"{fmt_signed(sc['mean_saving'])} & {sc['worst_loss']:.4f} & "
        f"{sc['n_switched']}/10 & {sc['n_positive']}/10 \\\\"
    )
(TDIR / "ec4_scenarios24_rows.tex").write_text("\n".join(ec4)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# EC TABLE EC.5: All 80 HiGHS Graph-Arm Cells (Compact 10 graphs x 8 arms)
# ------------------------------------------------------------------------------
# Group by graph with concise columns: Graph, Arm, Issued/32, G/A/U/OT, Issued(s), Return(s), Primary Y, Lenient
ec5 = []
highs_cells = [c for c in L["cells_96"] if c["backend"] == "highs"]
ARM_SHORT = {
    "Cold": "Cold", "Retrieval": "Retr.", "WarmFullDomain": "Warm-Full",
    "CS-Warm-Fixed": "CS-Warm", "Grid": "Grid", "Screened-Whole": "Scr-Whole",
    "UB-CRC-Grid": "UB-Grid", "UB-CRC-Probed": "UB-Prob",
}
# Build 10-row x 8-arm matrices for Primary Y, delivery grades, and UB-CRC loss brackets.
cell_map = {(c["graph"], c["arm"]): c for c in highs_cells}
arms8 = ["Cold", "Retrieval", "WarmFullDomain", "CS-Warm-Fixed", "Grid", "Screened-Whole", "UB-CRC-Grid", "UB-CRC-Probed"]
ec5_y = []
ec5_g = []
for r in L["primary_endpoint"]["per_graph"]:
    g = r["graph"]
    vals_y = " & ".join(f"{cell_map[(g, a)]['service_sec']:.3f}" for a in arms8)
    ec5_y.append(f"{SHORT[g]} & {vals_y} \\\\")
    vals_g = " & ".join(f"{cell_map[(g, a)]['GOOD']}/{cell_map[(g, a)]['AMBIGUOUS']}/{cell_map[(g, a)]['UNCERTIFIED']}" for a in arms8)
    ec5_g.append(f"{SHORT[g]} & {vals_g} \\\\")
# Pooled mean row
pool_y = " & ".join(f"\\textbf{{{sum(cell_map[(r['graph'], a)]['service_sec'] for r in L['primary_endpoint']['per_graph'])/10.0:.3f}}}" for a in arms8)
ec5_y.append(r"\midrule")
ec5_y.append(f"\\textbf{{Mean}} & {pool_y} \\\\")
pool_g = " & ".join(
    f"\\textbf{{{sum(cell_map[(r['graph'], a)]['GOOD'] for r in L['primary_endpoint']['per_graph'])}/"
    f"{sum(cell_map[(r['graph'], a)]['AMBIGUOUS'] for r in L['primary_endpoint']['per_graph'])}/"
    f"{sum(cell_map[(r['graph'], a)]['UNCERTIFIED'] for r in L['primary_endpoint']['per_graph'])}}}"
    for a in arms8
)
ec5_g.append(r"\midrule")
ec5_g.append(f"\\textbf{{Total}} & {pool_g} \\\\")
(TDIR / "ec5a_highs_scores_rows.tex").write_text("\n".join(ec5_y)  + "\n\\bottomrule\n")
(TDIR / "ec5b_highs_grades_rows.tex").write_text("\n".join(ec5_g)  + "\n\\bottomrule\n")

# Panel C: Separate UB-CRC Expected Clipped Delivery-Loss Scoreboard (outward-rounded containment brackets)
def fmt_br_outward(b):
    lo = math.floor(b[0] * 10000.0 + 1e-12) / 10000.0
    hi = math.ceil(b[1] * 10000.0 - 1e-12) / 10000.0
    return f"$[{lo:.4f},\\ {hi:.4f}]$"

ec5_c = []
ug_f0, ug_f1, ug_t0, ug_t1 = [], [], [], []
up_f0, up_f1, up_t0, up_t1 = [], [], [], []
for r in L["primary_endpoint"]["per_graph"]:
    g = r["graph"]
    cg = cell_map[(g, "UB-CRC-Grid")]
    cp = cell_map[(g, "UB-CRC-Probed")]
    gf, gt_b = cg["loss_bracket"], cg["terminal_loss_bracket"]
    pf, pt_b = cp["loss_bracket"], cp["terminal_loss_bracket"]
    ug_f0.append(gf[0]); ug_f1.append(gf[1]); ug_t0.append(gt_b[0]); ug_t1.append(gt_b[1])
    up_f0.append(pf[0]); up_f1.append(pf[1]); up_t0.append(pt_b[0]); up_t1.append(pt_b[1])
    ec5_c.append(f"{SHORT[g]} & {fmt_br_outward(gf)} & {fmt_br_outward(gt_b)} & {fmt_br_outward(pf)} & {fmt_br_outward(pt_b)} \\\\")
n_g = len(L["primary_endpoint"]["per_graph"])
ec5_c.append(r"\midrule")
ec5_c.append(
    f"\\textbf{{{n_g}-Graph Mean}} & "
    f"\\textbf{{{fmt_br_outward([sum(ug_f0)/n_g, sum(ug_f1)/n_g])}}} & "
    f"\\textbf{{{fmt_br_outward([sum(ug_t0)/n_g, sum(ug_t1)/n_g])}}} & "
    f"\\textbf{{{fmt_br_outward([sum(up_f0)/n_g, sum(up_f1)/n_g])}}} & "
    f"\\textbf{{{fmt_br_outward([sum(up_t0)/n_g, sum(up_t1)/n_g])}}} \\\\"
)
(TDIR / "ec5c_ubcrc_loss_rows.tex").write_text("\n".join(ec5_c) + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# EC TABLE EC.6: All 16 PySCIPOpt 6.2.1 Cells & Paired DiD
# ------------------------------------------------------------------------------
scip_cells = {(c["graph"], c["arm"]): c for c in L["cells_96"] if c["backend"] == "scip"}
ec6 = []
for g in ["canad_r05.5", "sndlib_france", "sndlib_geant", "canad_r08.9"]:
    for a in ["Cold", "Retrieval", "Screened-Whole", "UB-CRC-Grid"]:
        c = scip_cells[(g, a)]
        dm = did_map[(g, a)]
        ec6.append(
            f"{SHORT[g]} & {ARM_SHORT[a]} & {c['GOOD']}/{c['AMBIGUOUS']}/{c['UNCERTIFIED']}/{c['overtime']} & "
            f"{c['return_sec']:.4f} & {c['service_sec']:.4f} & {c['ambiguity_as_good']:.4f} & "
            f"{fmt_signed(dm['scip_minus_highs_did'])} \\\\"
        )
(TDIR / "ec6_scip16_rows.tex").write_text("\n".join(ec6)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# EC TABLE EC.7: All 32 Preregistered Prefix Rows (4 graphs x 8 prefixes side by side)
# ------------------------------------------------------------------------------
pref_map = {(r["graph"], r["prefix_n"]): r for r in L["prefix_diagnostics_32"]}
ec7a = []
for n in [58, 59, 60, 78, 79, 80, 98, 99]:
    rk = pref_map[("canad_r05.5", n)]["rank_k"]
    cols = []
    for g in ["canad_r05.5", "sndlib_france", "sndlib_geant", "canad_r08.9"]:
        pr = pref_map[(g, n)]
        fb_s = "Y" if pr["fallback"] else "N"
        cols.append(f"{pr['pinned']} / {fb_s} / {pr['cutoff_idx']}")
    ec7a.append(f"{n} & {rk} & " + " & ".join(cols) + r" \\")
(TDIR / "ec7a_prefix32_rows.tex").write_text("\n".join(ec7a)  + "\n\\bottomrule\n")

# Training estimates & prediction errors across all 10 graphs
ec7b = []
for r in L["primary_endpoint"]["per_graph"]:
    g = r["graph"]
    te = L["training_estimates_and_prediction_errors"][g]["training_estimates"]
    pe_err = L["training_estimates_and_prediction_errors"][g]["prediction_errors"]
    ec7b.append(
        f"{SHORT[g]} & {te['est_cal_ref_sec']:.1f} & {te['oof_sim_wall_sec']:.1f} & "
        f"{te['oof_outside_wall_sec']:.1f} & {100.0*te['oof_expected_fix_frac']:.1f}\\% & "
        f"{fmt_signed(pe_err['Cold'], 3)} & {fmt_signed(pe_err['Screened-Whole'], 3)} \\\\"
    )
(TDIR / "ec7b_training_rows.tex").write_text("\n".join(ec7b)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# EC TABLE EC.8: CS-Warm-Fixed across 10 Graphs
# ------------------------------------------------------------------------------
ec8 = []
for r in L["cs_warm_fixed"]["per_graph"]:
    kv = r["cs_kappa"]
    if r["cs_kappa_is_inf"] or kv is None or str(kv).lower() in ("inf", "+inf", "infinity"):
        kap = "$+\\infty$"
    else:
        fk = float(kv)
        if 0.0 < fk < 1e-4:
            mant, exp = f"{fk:.2e}".split("e")
            kap = f"${mant}\\times 10^{{{int(exp)}}}$"
        else:
            kap = f"{fk:.5f}"
    ec8.append(
        f"{SHORT[r['graph']]} & {kap} & {r['cs_rank']} & {r['statistical_certs']}/32 & "
        f"{r['warm_full_service_sec']:.4f} & {r['cs_service_sec']:.4f} & {fmt_signed(r['cs_paired_saving'])} \\\\"
    )
cs_rows = L["cs_warm_fixed"]["per_graph"]
n_cs_pos = sum(1 for r in cs_rows if r["cs_positive"])
n_cs_zero = len(cs_rows) - n_cs_pos
n_cs_certs = sum(r["statistical_certs"] for r in cs_rows)
n_cs_tot = L["registered_diagnostics_summary"]["cs_total_targets"]
ec8.append(r"\midrule")
ec8.append(
    f"\\textbf{{{len(cs_rows)}-Graph Summary}} & {n_cs_pos} pos. / {n_cs_zero} zero & --- & "
    f"\\textbf{{{n_cs_certs}/{n_cs_tot}}} & --- & --- & "
    f"\\textbf{{{fmt_signed(L['cs_warm_fixed']['mean_paired_saving_vs_warm_full_sec'])}}} \\\\"
)
(TDIR / "ec8_cswarm_rows.tex").write_text("\n".join(ec8)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# EC TABLE EC.9: Non-Overtime Uncertified 37-Case Forensic Summary Table
# ------------------------------------------------------------------------------
from collections import defaultdict
for_rows = L["non_overtime_uncertified_forensics"]["rows"]
by_grp = defaultdict(list)
for row in for_rows:
    by_grp[(row["backend"], row["graph"], row["arm"])].append(row)
ec9 = []
for (be, g, arm), lst in sorted(by_grp.items()):
    be_s = "HiGHS" if be == "highs" else "SCIP"
    ulps = [x["ulps_l_over_u"] for x in lst]
    diffs = [x["l_minus_u_verified"] for x in lst]
    max_ret = max(x["return_wall_sec"] for x in lst)
    statuses = sorted({x["status"] for x in lst})
    st_s = "/".join(statuses)
    u_rng = f"{int(round(min(ulps)))}--{int(round(max(ulps)))}" if min(ulps) != max(ulps) else f"{int(round(min(ulps)))}"
    ec9.append(
        f"{be_s} & {SHORT[g]} & {ARM_SHORT[arm]} & {len(lst)} & {st_s} & {max_ret:.3f} & "
        f"{u_rng} & ${max(diffs):.2e}$ \\\\"
    )
max_diff_all = max(x["l_minus_u_verified"] for x in for_rows)
exp_all = int(math.floor(math.log10(max_diff_all)))
mant_up = math.ceil((max_diff_all / (10.0 ** exp_all)) * 100.0) / 100.0
max_ret_all = max(x["return_wall_sec"] for x in for_rows)
ret_up = math.ceil(max_ret_all * 1000.0) / 1000.0
all_ulps = [x["ulps_l_over_u"] for x in for_rows]
n_opt_all = sum(1 for x in for_rows if x["status"] == "Optimal")
scopes = {x.get("bound_scope") for x in for_rows}
scope_lbl = "Restricted only" if scopes == {"restricted_domain"} else "Mixed scopes"
ec9.append(r"\midrule")
ec9.append(
    f"\\textbf{{Total}} & \\textbf{{{len(by_grp)} graph-arms}} & \\textbf{{{scope_lbl}}} & "
    f"\\textbf{{{len(for_rows)}}} & "
    f"\\textbf{{{n_opt_all}/{len(for_rows)} Optimal}} & "
    f"$\\le {ret_up:.3f}$ & \\textbf{{{int(round(min(all_ulps)))}--{int(round(max(all_ulps)))}}} & "
    f"$\\le {mant_up:.2f}\\times 10^{{{exp_all}}}$ \\\\"
)
(TDIR / "ec9_ulp_forensics_rows.tex").write_text("\n".join(ec9)  + "\n\\bottomrule\n")

# ------------------------------------------------------------------------------
# EC TABLE EC.10: Physical Research Compute Ledger
# ------------------------------------------------------------------------------
pl = L["physical_research_ledger"]
p_carry = pl["parent_carry_core_sec"]
ec10 = [
    f"Frozen parent carry (train + 8 fits + failed shard cap incl.\\ R08 fit) & {p_carry:,} & {p_carry:,} & --- \\\\",
]
STAGE_NAMES = {
    "stage1-fit-sioux": "Stage 1 recovery (Sioux single-graph fit, 1 shard)",
    "stage2-cal": "Stage 2 calibration references (750 items, 4 shards)",
    "stage2-seal": "Stage 2 calibration seal \\& pre-target gate (10 items, 4 shards)",
    "stage3-target-highs": "Stage 3 HiGHS paired targets (320 items, 4 shards)",
    "stage4-target-scip": "Stage 4 PySCIPOpt 6.2.1 paired targets (128 items, 4 shards)",
    "aggregate": "Final aggregation (1 shard)",
}
for st in pl["stages"]:
    ec10.append(
        f"{STAGE_NAMES[st['stage']]} & {st['stage_core_sec']:,} & {st['cumulative_core_sec']:,} & {st['billing_residual_core_sec']} \\\\"
    )
ec10.append(r"\midrule")
new_sec = pl["new_confirmation_core_sec"]
ec10.append(
    f"\\textbf{{Total Physical Ledger (Ceiling {pl['ceiling_core_sec']:,} core-s = {pl['ceiling_core_hours']:.1f} ch)}} & "
    f"\\textbf{{{new_sec:,} new}} & \\textbf{{{pl['total_core_sec']:,} ({pl['total_core_hours']:.4f} ch)}} & "
    f"\\textbf{{{pl['billing_residual_core_sec']}}} \\\\"
)
(TDIR / "ec10_physical_ledger_rows.tex").write_text("\n".join(ec10)  + "\n\\bottomrule\n")

print("Generated all LaTeX table fragments cleanly in:", TDIR)
for p in sorted(TDIR.glob("*.tex")):
    print(f"  {p.name}: {p.stat().st_size} bytes")
