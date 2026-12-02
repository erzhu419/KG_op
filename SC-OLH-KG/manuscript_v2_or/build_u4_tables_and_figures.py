#!/usr/bin/env python3
"""Deterministic Publication Table & Vector Figure Generator for *Operations Research*.

Reads strictly from sealed CSV ledgers and JSON readouts in `SC-OLH-KG/paper_artifacts/`
(requiring zero raw simulation working directories). Regenerates all main-body and
Electronic Companion tables and vector figures byte-reproducibly.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

SC_ROOT = Path(__file__).resolve().parents[1]
ART_DIR = SC_ROOT / "paper_artifacts"
MS_DIR = SC_ROOT / "manuscript_v2_or"


FAMILY_DISPLAY = {
    "Inventory_CrossHorizon": "Inventory DES ($M_{\\mathrm{tgt}}\\!=\\!16,\\, d_t\\!\\in\\!\\{192,240\\}$)",
    "Queueing_CrossHorizon": "Staffing DES ($M_{\\mathrm{tgt}}\\!=\\!16,\\, d_t\\!\\in\\!\\{192,240\\}$)",
    "OPSD_EuroGrid": "Grid Storage ($M_{\\mathrm{tgt}}\\!=\\!14,\\, d_t\\!=\\!336$)",
    "Traffic_Ingolstadt": "Traffic DES ($M_{\\mathrm{tgt}}\\!=\\!16,\\, d_t\\!=\\!44$)",
}

SHORT_FAM = {
    "Inventory_CrossHorizon": "Inventory",
    "Queueing_CrossHorizon": "Staffing",
    "OPSD_EuroGrid": "Grid",
    "Traffic_Ingolstadt": "Traffic",
    "Inventory_CrossHorizon_Messy": "Inventory",
    "Queueing_CrossHorizon_Messy": "Staffing",
    "OPSD_EuroGrid_Messy": "Grid",
    "Traffic_Ingolstadt_Messy": "Traffic",
}

PLOT_TITLES = {
    "Inventory_CrossHorizon": "(a) Dual-Sourcing Inventory DES ($M_{\\mathrm{tgt}}=16$)",
    "Queueing_CrossHorizon": "(b) Nonstationary Staffing DES ($M_{\\mathrm{tgt}}=16$)",
    "OPSD_EuroGrid": "(c) European Grid Storage ($M_{\\mathrm{tgt}}=14$, 24h Buffer)",
    "Traffic_Ingolstadt": "(d) Urban Arterial Traffic DES ($M_{\\mathrm{tgt}}=16$, Perturbed Drift)",
}

METHOD_RENAMES = {
    "Frozen-AFTER": "Init-Frozen-Transfer",
    "TLS-OLH-KG": "Gaussian-Margin-KG",
    "WarmStart-MTGP-KG-3Slot": "PooledSourceResGP-KG-3Slot",
    "GP-FTA-AllowUnvisited": "Unvisited+Slot0KG",
    "GP-FTA-DirectMaxU": "RestrictedMaxU",
}


def _clean_zero(val: float, decimals: int = 4) -> float:
    return 0.0 if abs(val) < 0.5 * (10.0 ** (-decimals)) else float(val)


def _fmt_num(val: float, decimals: int = 4, signed: bool = False) -> str:
    v = _clean_zero(val, decimals)
    if signed:
        if v == 0.0:
            return f"{0.0:.{decimals}f}"
        return f"{v:+.{decimals}f}"
    return f"{v:.{decimals}f}"


def _load_ledger(campaign: str) -> list[dict[str, str]]:
    with (ART_DIR / campaign / "per_run_ledger.csv").open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    rmax = 0.0
    for idx, (k, p_raw) in enumerate(items):
        rmax = max(rmax, min(1.0, float(p_raw) * float(m - idx)))
        out[k] = rmax
    return out


def _fmt_mean_se(mean: float, se: float) -> str:
    if abs(mean) < 0.15:
        return f"${_fmt_num(mean, 4)} \\pm {_fmt_num(se, 4)}$"
    return f"${_fmt_num(mean, 3)} \\pm {_fmt_num(se, 3)}$"


def _fmt_p(p: float | None, *, exploratory: bool = False) -> str:
    if p is None:
        return "---"
    if p < 1e-4:
        value = "<10^{-4}"
    elif p < 1e-3:
        value = f"{p:.4f}"
    else:
        value = f"{p:.3f}"
    mark = "{}^{\\dagger}" if exploratory else ""
    return f"${value}{mark}$"


def _disp_method(m: str) -> str:
    m_clean = METHOD_RENAMES.get(m, m)
    if m_clean in {"GP-FTA-ECKG", "GP-FTA-KG", "GP-FTA-TS"}:
        return f"\\textbf{{{m_clean}}}"
    return f"\\texttt{{{m_clean}}}"


def _audit_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    certified = [row for row in rows if row["certified"] == "True"]
    same_law = [
        float(row["verif_law_mc_viol_prob"])
        for row in certified
        if row.get("verif_law_mc_viol_prob", "")
    ]
    audit = [
        float(row["deployed_mc_viol_prob"]) for row in certified
        if row.get("deployed_mc_viol_prob", "")
    ]
    classes = [row["safety_audit_class"] for row in certified]
    classified = {
        "audit_safe": classes.count("confidently_safe"),
        "audit_ambig": classes.count("boundary_ambiguous"),
        "audit_unsafe": classes.count("confidently_unsafe"),
    }
    return {
        "n_runs": len(rows),
        "n_certified": len(certified),
        "n_abstained": len(rows) - len(certified),
        "same_law_scored": len(same_law),
        "same_law_exceed": sum(p > 0.05 for p in same_law),
        "audit_scored": len(audit),
        "audit_exceed": sum(p > 0.05 for p in audit),
        "audit_unclassified": len(certified) - sum(classified.values()),
        **classified,
    }


def _certified_count(stats: dict[str, Any]) -> str:
    return f"{stats['n_certified']}/{stats['n_runs']}"


def _format_audit_classes(stats: dict[str, Any]) -> str:
    if stats["n_certified"] == stats["audit_unclassified"]:
        return "---"
    return f"{stats['audit_safe']}/{stats['audit_ambig']}/{stats['audit_unsafe']}"


def _task_agg(rows: list[dict[str, str]], family: str) -> dict[str, Any]:
    frows = [r for r in rows if r["family"] == family]
    tasks = sorted({r["task_id"] for r in frows})
    budgets = sorted({int(r["n_online_steps"]) for r in frows})
    methods = sorted({r["method_name"] for r in frows})

    stop_rows = [r for r in frows if r["method_name"] == "STOP"]
    out: dict[int, dict[str, dict[str, Any]]] = {}

    for b in budgets:
        out[b] = {}
        for m in methods:
            mrows = stop_rows if m == "STOP" else [r for r in frows if r["method_name"] == m and int(r["n_online_steps"]) == b]
            if not mrows:
                continue
            loss_vec = np.array([np.mean([float(x["status_quo_loss"]) for x in mrows if x["task_id"] == t]) for t in tasks])
            fr10_vec = np.array([np.mean([float(x["fixed_reject_loss_10pct"]) for x in mrows if x["task_id"] == t]) for t in tasks])
            cert_vec = np.array([np.mean([1.0 if x["certified"] == "True" else 0.0 for x in mrows if x["task_id"] == t]) for t in tasks])
            call_vec = np.array([np.mean([float(x["total_target_calls"]) for x in mrows if x["task_id"] == t]) for t in tasks])
            prim_vec = np.array([np.mean([float(x["primary_slot0_mc_obj"]) for x in mrows if x["task_id"] == t]) for t in tasks])
            anc_vec = np.array([np.mean([float(x["anchor_mc_obj"]) for x in mrows if x["task_id"] == t]) for t in tasks])
            out[b][m] = {
                "tasks": tasks,
                "loss_vec": loss_vec,
                "mean_loss": float(np.mean(loss_vec)),
                "se_loss": float(np.std(loss_vec, ddof=1) / np.sqrt(len(tasks))),
                "fr10_vec": fr10_vec,
                "mean_fr10": float(np.mean(fr10_vec)),
                "se_fr10": float(np.std(fr10_vec, ddof=1) / np.sqrt(len(tasks))),
                "cert_rate": float(np.mean(cert_vec)),
                "call_vec": call_vec,
                "mean_calls": float(np.mean(call_vec)),
                "se_calls": float(np.std(call_vec, ddof=1) / np.sqrt(len(tasks))),
                "mean_prim": float(np.mean(prim_vec)),
                "mean_anc": float(np.mean(anc_vec)),
                "anc_vec": anc_vec,
                **_audit_counts(mrows),
                "mean_wall": float(np.mean([float(x["online_wall_time_sec"]) for x in mrows])),
                "mean_pre": float(np.mean([float(x["source_pretrain_wall_sec"]) for x in mrows])),
            }
    return {"tasks": tasks, "budgets": budgets, "by_budget": out}


# ==============================================================================
# MAIN-BODY TABLES (Tables 1-7)
# ==============================================================================

def _mean_online_wall_by_method(
    rows_prosp: list[dict[str, str]],
    rows_mp_opsd: list[dict[str, str]],
) -> dict[tuple[str, str], float]:
    acc: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in rows_prosp:
        acc[(r["family"], r["method_name"])].append(float(r["online_wall_time_sec"]))
    for r in rows_mp_opsd:
        if r["family"] == "OPSD_EuroGrid":
            acc[(r["family"], r["method_name"])].append(float(r["online_wall_time_sec"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def _sau_from_rev_ledger(rows_rev: list[dict[str, str]], fam: str, method: str) -> str:
    n_aud = 8000 if fam == "OPSD_EuroGrid" else 2000
    s = a = u = 0
    for r in rows_rev:
        if r.get("panel") == "active_86" and r["family"] == fam and r["method_name"] == method and r["certified"] == "True":
            k = int(round(float(r["operating_viol_prob"]) * n_aud))
            lo = 0.0 if k <= 0 else float(beta_dist.ppf(0.025, k, n_aud - k + 1))
            hi = 1.0 if k >= n_aud else float(beta_dist.ppf(0.975, k + 1, n_aud - k))
            if hi <= 0.05:
                s += 1
            elif lo > 0.05:
                u += 1
            else:
                a += 1
    return f"{s}/{a}/{u}"


def build_table_prospective_main(
    prosp: dict[str, Any],
    mp_opsd: dict[str, Any],
    wall_map: dict[tuple[str, str], float],
    rev10_ro: dict[str, Any],
    rows_rev10: list[dict[str, str]],
) -> str:
    fams = ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt")
    methods = (
        "GP-FTA-ECKG",
        "GP-FTA-SingleSlotKG",
        "GP-FTA-Lite",
        "GP-FTA-FeasibleKG",
        "GP-FTA-LOO-ECKG",
        "PublicPsi-TargetGP-TS",
    )
    r10_dom = rev10_ro["original_fidelity_closedloop"]["by_domain"]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Main four-domain performance across $86$ tasks ($72$ DES plus $14$ ENTSO-E grid markets, $d_t=336$; $N_0=8, N=60, m_{\mathrm{batch}}=2$, two paired streams/task, zero new source calls), including \textbf{GP-FTA-Lite} (\texttt{DiagSURE} + \texttt{SingleSlotKG}). Online Time averages single-thread search-plus-certification seconds; Cert.\ S/A/U classifies certified runs under two-sided 95\% Clopper--Pearson audit CIs vs.\ $\alpha=0.05$ ($0$ verification-pool exceedances $>5\%$ on grid; contrasts in Table~\ref{tab:prospective_contrasts}).}\label{tab:prospective_main}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.82}",
        r"\setlength{\tabcolsep}{5.0pt}",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"\textbf{Family} & \textbf{Method} & \textbf{$\mathcal{L}_{\mathrm{SQ}}$ (Mean $\pm$ SE)} & \textbf{Calls} & \textbf{Online Time (s)} & \textbf{Cert./runs} & \textbf{Cert.\ S/A/U} \\",
    ]
    for fam in fams:
        lines.append(r"\midrule")
        is_opsd = fam == "OPSD_EuroGrid"
        fd = mp_opsd["families"][fam] if is_opsd else prosp["families"][fam]
        lite_d = r10_dom[fam]["GP-FTA-Lite"]
        vals_l = [
            lite_d["mean_sq_loss"] if m == "GP-FTA-Lite" else fd["methods"][m]["status_quo_loss_task_mean"]
            for m in methods
        ]
        min_l = min(vals_l)
        fam_disp = SHORT_FAM[fam]
        for idx, m in enumerate(methods):
            f_col = rf"\multirow{{6}}{{*}}{{{fam_disp}}}" if idx == 0 else ""
            if m == "GP-FTA-Lite":
                l_val, l_se = lite_d["mean_sq_loss"], lite_d["se_sq_loss"]
                calls_v = lite_d["mean_total_calls"]
                w_sec = lite_d["mean_wall_sec"]
                n_cert, n_runs = lite_d["cert_count"], lite_d["n_runs"]
                sau = _sau_from_rev_ledger(rows_rev10, fam, "GP-FTA-Lite")
            else:
                md = fd["methods"][m]
                l_val = md["status_quo_loss_task_mean"]
                l_se = md["status_quo_loss_task_se"]
                calls_v = md["mean_total_target_calls"]
                w_sec = wall_map[(fam, m)]
                n_cert, n_runs = md["n_certified"], md["n_runs"]
                ds = md["deployed_safety_counts"]
                sau = f"{ds['safe']}/{ds['borderline']}/{ds['unsafe']}"
            l_str = (
                f"$\\mathbf{{{_fmt_num(l_val, 4)}}} \\pm {_fmt_num(l_se, 4)}$"
                if abs(l_val - min_l) < 1e-12
                else f"${_fmt_num(l_val, 4)} \\pm {_fmt_num(l_se, 4)}$"
            )
            lines.append(
                f"{f_col} & {_disp_method(m)} & {l_str} & {calls_v:.1f} & "
                f"{w_sec:.1f} & {n_cert}/{n_runs} & {sau} \\\\"
            )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_prospective_contrasts(
    prosp: dict[str, Any],
    mp_opsd: dict[str, Any],
    rev10_ro: dict[str, Any],
    rev12_ro: dict[str, Any],
    rev13_ro: dict[str, Any],
    tight_ro: dict[str, Any] | None = None,
) -> str:
    fams = ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt")
    comp_only = (
        "GP-FTA-SingleSlotKG",
        "GP-FTA-FeasibleKG",
        "GP-FTA-LOO-ECKG",
        "PublicPsi-TargetGP-TS",
    )
    r10_orig = rev10_ro["original_fidelity_closedloop"]
    p86_12 = rev12_ro["pooled_contrasts"]["all_86_anchor_sd"]
    p72_12 = rev12_ro["pooled_contrasts"]["des_72_anchor_sd"]
    st12 = rev12_ro["stratification_and_costs"]
    f0_13 = rev13_ro["f0_production_vs_diagnostic_pool_audit"]
    w_btw = st12["between_stratum_welch_lite_minus_eckg"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Task-paired status-quo loss contrasts against \textbf{GP-FTA-ECKG} (`Arm $-$ ECKG'; $>0$ favors \textbf{GP-FTA-ECKG}). Panel~A reports per-domain contrasts, pooled DES ($n=72$), and all-four-domain pooled contrasts ($n=86$, family-anchor SD; four-arm Holm $p$ across the four internal ablations, plus \textbf{GP-FTA-Lite}, direct single-slot vs.\ marginal-feasibility, and tightened-threshold marginal KG diagnostics). Panel~B reports domain-regime and task-level initial $\mathcal{F}_0$ median primary pass-power ($\hat{a}_{0,\mathrm{med}}<0.25$) stratifications evaluated on both the $160$-policy production candidate pool ($\mathcal{C}_0$) and a fixed-template diagnostic pool (with each arm's own fixed [prefix-curtailed] $\Delta$Calls and $\Delta$Time vs.\ \textbf{GP-FTA-ECKG}; between-stratum Welch difference for \textbf{GP-FTA-Lite}: $" + f"{_fmt_num(w_btw['diff_tight_minus_safe'], 4, signed=True)}" + r"$ SD, $95\%$ CI $[" + f"{_fmt_num(w_btw['ci95_lo'], 4)},{_fmt_num(w_btw['ci95_hi'], 4)}" + r"]$, $p=" + f"{w_btw['p_two_sided']:.3f}" + r"$).}\label{tab:prospective_contrasts}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.85}",
        r"\setlength{\tabcolsep}{1.9pt}",
        r"\begin{tabular}{@{}llcccc@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\textbf{Panel A: Per-Domain Internal Ablations, Pooled DES ($n=72$), and All-Domain Contrasts ($n=86$)}} \\",
        r"\textbf{Domain / Panel} & \textbf{Comparator} & \textbf{Arm $-$ ECKG [95\% CI]} & \textbf{W/L/T} & \textbf{Raw $p$} & \textbf{Holm $p$} \\",
    ]
    for fam in fams:
        lines.append(r"\midrule")
        is_opsd = fam == "OPSD_EuroGrid"
        fd = mp_opsd["families"][fam] if is_opsd else prosp["families"][fam]
        n_t = 14 if is_opsd else 24
        fam_disp = f"{SHORT_FAM[fam]} ($n={n_t}$)"
        for idx, m in enumerate(comp_only):
            f_col = rf"\multirow{{5}}{{*}}{{{fam_disp}}}" if idx == 0 else ""
            pr = fd["opsd_336_primary_contrasts"][m] if is_opsd else fd["paired_vs_ref"][m]["status_quo_loss"]
            lo, hi = pr["ci95"]
            diff_str = rf"${_fmt_num(pr['mean_diff'], 4, signed=True)}\ [{_fmt_num(lo, 4)},\,{_fmt_num(hi, 4)}]$"
            w, l, t = pr["task_wlt"]
            lines.append(
                f"{f_col} & {_disp_method(m)} & {diff_str} & {w}/{l}/{t} & "
                f"{_fmt_p(pr['paired_t_two_sided_p'])} & {_fmt_p(pr['holm_two_sided_t_p'])} \\\\"
            )
        lt = r10_orig["domain_contrasts_vs_eckg"][fam]["GP-FTA-Lite"]
        lines.append(
            f" & {_disp_method('GP-FTA-Lite')} & "
            rf"${_fmt_num(lt['mean_diff'], 4, signed=True)}\ [{_fmt_num(lt['ci95_lo'], 4)},\,{_fmt_num(lt['ci95_hi'], 4)}]$ & "
            f"{lt['wins']}/{lt['losses']}/{lt['ties']} & {_fmt_p(lt['p_two_sided'])} & --- \\\\"
        )

    lines.append(r"\midrule")
    pool = prosp["pooled_72_task_standardized_vs_ref"]
    for idx, m in enumerate(comp_only):
        f_col = r"\multirow{5}{*}{Pooled DES ($72$)}" if idx == 0 else ""
        pr = pool[m]
        lo, hi = pr["ci95"]
        diff_str = rf"${_fmt_num(pr['mean_diff'], 4, signed=True)}\ [{_fmt_num(lo, 4)},\,{_fmt_num(hi, 4)}]$"
        w, l, t = pr["task_wlt"]
        lines.append(
            f"{f_col} & {_disp_method(m)} & {diff_str} & {w}/{l}/{t} & "
            f"{_fmt_p(pr['paired_t_two_sided_p'])} & {_fmt_p(pr['holm_two_sided_t_p'])} \\\\"
        )
    lt72 = p72_12["GP-FTA-Lite"]
    lines.append(
        f" & {_disp_method('GP-FTA-Lite')} & "
        rf"${_fmt_num(lt72['mean_diff'], 4, signed=True)}\ [{_fmt_num(lt72['ci95_lo'], 4)},\,{_fmt_num(lt72['ci95_hi'], 4)}]$ & "
        f"{lt72['wins']}/{lt72['losses']}/{lt72['ties']} & {_fmt_p(lt72['p_two_sided'])} & --- \\\\"
    )

    lines.append(r"\midrule")
    n_all86_rows = 9 if (tight_ro and "arms" in tight_ro) else 7
    for idx, m in enumerate((*comp_only, "GP-FTA-Lite")):
        f_col = rf"\multirow{{{n_all86_rows}}}{{*}}{{All 4 Domains ($86$)}}" if idx == 0 else ""
        st = p86_12[m]
        hp_s = _fmt_p(st["p_holm_4int"]) if m in comp_only else "---"
        lines.append(
            f"{f_col} & {_disp_method(m)} & "
            rf"${_fmt_num(st['mean_diff'], 4, signed=True)}\ [{_fmt_num(st['ci95_lo'], 4)},\,{_fmt_num(st['ci95_hi'], 4)}]$ & "
            f"{st['wins']}/{st['losses']}/{st['ties']} & {_fmt_p(st['p_two_sided'])} & {hp_s} \\\\"
        )
    lines.append(r"\cmidrule(lr){2-6}")
    for d_key, d_lbl in (
        ("Feasible_minus_SingleSlot", r"\texttt{FeasKG} $-$ \texttt{SingleSlotKG}"),
        ("Feasible_minus_SingleSlotCommonScreen", r"\texttt{FeasKG} $-$ \texttt{Slot0KG-ComScr}"),
    ):
        sd_d = p86_12[d_key]
        lines.append(
            f" & {d_lbl} & "
            rf"${_fmt_num(sd_d['mean_diff'], 4, signed=True)}\ [{_fmt_num(sd_d['ci95_lo'], 4)},\,{_fmt_num(sd_d['ci95_hi'], 4)}]$ & "
            f"{sd_d['wins']}/{sd_d['losses']}/{sd_d['ties']} & {_fmt_p(sd_d['p_two_sided'])} & diag. \\\\"
        )
    if tight_ro and "arms" in tight_ro:
        for t_key, t_lbl in (
            ("Tightened-MarginalKG-p50", r"Tightened marginal KG ($\alpha'\!=\!0.0149$)"),
            ("Tightened-MarginalKG-kK", r"Tightened marginal KG ($\alpha'\!=\!1/112$)"),
        ):
            tp = tight_ro["arms"][t_key]["pooled"]
            lo_t, hi_t = tp["arm_minus_cascade_ci95"]
            lines.append(
                f" & {t_lbl} & "
                rf"${_fmt_num(tp['arm_minus_cascade_sd'], 4, signed=True)}\ [{_fmt_num(lo_t, 4)},\,{_fmt_num(hi_t, 4)}]$ & "
                f"{tp['wins_cascade']}/{tp['losses_cascade']}/{tp['ties_cascade']} & {_fmt_p(tp['arm_minus_cascade_p'])} & diag. \\\\"
            )

    lines.extend([
        r"\midrule",
        r"\multicolumn{6}{@{}l}{\textbf{Panel B: Regime \& $\mathcal{F}_0$-Median Pass-Power Stratification ($\hat{a}_{0,\mathrm{med}}<0.25$; $\Delta$Calls (Curt.) / $\Delta$Time)}} \\",
        r"\textbf{Regime Stratum ($n$)} & \textbf{Lightweight Arm} & \textbf{Arm $-$ ECKG [95\% CI]} & \textbf{W/L/T} & \textbf{Raw $p$} & \textbf{$\Delta$Calls (Curt.)/$\Delta$s} \\",
        r"\midrule",
    ])
    for sb, s_lbl in (
        (st12["safe_interior_48"], "Safe-Anchor Interior ($48$)"),
        (st12["tight_boundary_38"], "Tight-Boundary / Drift ($38$)"),
        (f0_13["production_pool_median_lt_025"], None),
        (f0_13["diagnostic_template_pool_median_lt_025"], r"Diag.\ Pool $\hat{a}_{0,\mathrm{med}}\!<\!.25$ ($31$)"),
    ):
        if sb.get("n_tasks", 0) == 0:
            continue
        lbl_use = s_lbl or rf"Prod.\ Pool $\hat{{a}}_{{0,\mathrm{{med}}}}\!<\!.25$ (${sb['n_tasks']}$)"
        for idx_a, (ak, albl, fc_k, cc_k, wt_k) in enumerate((
            ("lite_minus_eckg_anchor_sd", "GP-FTA-Lite", "lite_minus_eckg_fixed_calls", "lite_minus_eckg_curtailed_calls", "lite_minus_eckg_wall_sec"),
            ("sskg_minus_eckg_anchor_sd", "GP-FTA-SingleSlotKG", "sskg_minus_eckg_fixed_calls", "sskg_minus_eckg_curtailed_calls", "sskg_minus_eckg_wall_sec"),
        )):
            st = sb[ak]
            f_col = rf"\multirow{{2}}{{*}}{{{lbl_use}}}" if idx_a == 0 else ""
            dc_s = f"${sb[fc_k]:+.1f}$ (${sb[cc_k]:+.1f}$) / ${sb[wt_k]:+.1f}$s"
            lines.append(
                f"{f_col} & {_disp_method(albl)} & "
                rf"${_fmt_num(st['mean_diff'], 4, signed=True)}\ [{_fmt_num(st['ci95_lo'], 4)},\,{_fmt_num(st['ci95_hi'], 4)}]$ & "
                f"{st['wins']}/{st['losses']}/{st['ties']} & {_fmt_p(st['p_two_sided'])} & {dc_s} \\\\"
            )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_surge_compliance(prosp: dict[str, Any], mp_opsd: dict[str, Any]) -> str:
    fams = ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt")
    methods = (
        "GP-FTA-ECKG",
        "GP-FTA-SingleSlotKG",
        "GP-FTA-FeasibleKG",
        "GP-FTA-LOO-ECKG",
        "PublicPsi-TargetGP-TS",
    )
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Operating-policy risk, cascade guard/rescue activity, and posterior shrinkage across the five main four-domain procedures (the separate parsimonious \texttt{Lite} arm in Table~\ref{tab:prospective_main} certified $30/48$ traffic runs with $29.78\%$ mean operating violation rate and $\mathcal{L}_{\mathrm{comp}}=1.7962$). Operating S/A/U counts safe, borderline, and unsafe policies under independent audit intervals, including retained anchors ($63.50\%$ mean anchor violation in traffic). Guard/Rescue counts Slot-1 objective overrides and Slot-1/Slot-2 fallback rescues. For grid, column~8 reports verification-pool point exceedances above $5\%$ (parentheses give mean risk; initial $\eta_g$ is omitted in that column because the slot-0 pool check is shown instead); Electronic Companion Table~\ref*{tab:verification_audit} reports interleaved audit-pool counts.}\label{tab:surge_compliance}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"\textbf{Family (Anc.\ Viol.)} & \textbf{Method} & \textbf{Oper.\ S/A/U} & \textbf{Oper.\ $p_t(X_t^{\mathrm{op}})$} & \textbf{Guard/Resc.} & \textbf{$\mathcal{L}_{10\%}$} & \textbf{$\mathcal{L}_{\mathrm{comp}}$} & \textbf{Same-Law / Init.\ $\hat{\lambda}_g$} & \textbf{Final $\hat{\lambda}_g^{\mathrm{SURE}}$} & \textbf{Revisit \%} \\",
    ]
    for fam in fams:
        lines.append(r"\midrule")
        is_opsd = fam == "OPSD_EuroGrid"
        fd = mp_opsd["families"][fam] if is_opsd else prosp["families"][fam]
        if is_opsd:
            fam_lbl = "Grid (0.0\\%)"
        else:
            anc_v = 100.0 * fd["anchor_task_mean_viol_prob"]
            fam_lbl = f"{SHORT_FAM[fam]} ({anc_v:.1f}\\%)"
        for idx, m in enumerate(methods):
            md = fd["methods"][m]
            f_col = rf"\multirow{{5}}{{*}}{{{fam_lbl}}}" if idx == 0 else ""
            os_c = md["operating_safety_counts"]
            op_sau = f"{os_c['safe']}/{os_c['borderline']}/{os_c['unsafe']}"
            op_v = f"{100.0 * md['operating_viol_prob_task_mean']:.2f}\\%"
            gr = f"{md['guard_overrides']}/{md['backup_rescues']}"
            fr10 = f"${_fmt_num(md['fixed_reject_loss_10pct_task_mean'], 4)}$"
            comp = f"${_fmt_num(md['compliance_penalized_loss_task_mean'], 4)}$"
            if is_opsd:
                l0 = f"{md['verif_law_exceed_alpha_count']}/{md['verif_law_scored_count']} ({100.0*md['verif_law_viol_prob_mean']:.2f}\\%)"
                if m in {"GP-FTA-ECKG", "GP-FTA-SingleSlotKG", "GP-FTA-FeasibleKG"}:
                    lf = f"{md['final_sure_lambda_con_mean']:.3f}"
                elif m == "GP-FTA-LOO-ECKG":
                    lf = "LOO"
                else:
                    lf = "---"
            else:
                st = md["sure_telemetry"]
                if m in {"GP-FTA-ECKG", "GP-FTA-SingleSlotKG", "GP-FTA-FeasibleKG"}:
                    l0 = f"{st['init_lambda_con_mean']:.3f}"
                    lf = f"{st['final_lambda_con_mean']:.3f}"
                elif m == "GP-FTA-LOO-ECKG":
                    l0 = "---"
                    lf = f"$\\beta_g={st['final_beta_con_mean']:.2f}$"
                else:
                    l0, lf = "---", "---"
            rev_pct = f"{100.0 * (md['mean_replication_queries'] / 60.0):.1f}\\%"
            lines.append(
                f"{f_col} & {_disp_method(m)} & {op_sau} & {op_v} & {gr} & {fr10} & {comp} & {l0} & {lf} & {rev_pct} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"



def build_table_metaprior_decomposition(mp_opsd: dict[str, Any], mp_prop: dict[str, Any]) -> str:
    fams = ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt")
    arms = ("ColdPsi-TargetGP-ECKG", "ColdInit-SourceBasisWeak-ECKG", "ColdInit-MetaPrior-SURE-ECKG", "GP-FTA-ECKG")
    contrasts = ("pure_metaprior_vs_cold_psi", "coef_coupling_vs_basis_weak", "warmstart_increment_over_cold_metaprior")
    models = ("TargetGP-RawPsi", "MetaPrior-Scrambled", "MetaPrior-DiagSURE", "MetaPrior-FullSURE")
    lines = [
        r"\begin{table}[htbp]\centering\scriptsize",
        r"\renewcommand{\arraystretch}{0.86}",
        r"\caption{Deployed cost and held-out policy ranks after eight observations. Panel~A compares the target GP, shared basis with weak coefficients, archive prior with cold initialization, and full warm configuration. Positive differences favor the subtracted configuration. The first two contrasts use Holm adjustment, the third an unadjusted test. Panel~B reports Spearman rank correlations and perturbation sizes.}\label{tab:metaprior_decomp}",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{lrrrrrrr}\toprule",
        r"\multicolumn{8}{l}{\textbf{A. Operating loss and task-paired contrasts}} \\",
        r"Domain & ColdPsi & BasisWeak & ColdMeta & FullWarm & ColdPsi $-$ ColdMeta & BasisWeak $-$ ColdMeta & ColdMeta $-$ FullWarm \\",
        r"\midrule",
    ]
    prediction_rows = []
    for family in fams:
        group = mp_opsd["families"][family]
        pred = mp_prop["families"][family]
        label = SHORT_FAM[family]
        cells = [f"{label} ({pred['n_tasks']})"]
        for arm in arms:
            cells.append(f"${_fmt_num(group['methods'][arm]['status_quo_loss_task_mean'], 4)}$")
        for contrast in contrasts:
            stats = group["metaprior_ladder_contrasts"][contrast]
            pvalue = stats["paired_t_two_sided_p"] if contrast == contrasts[-1] else stats["holm_two_sided_t_p"]
            cells.append(f"${_fmt_num(stats['mean_diff'], 5, signed=True)}$ ({_fmt_p(pvalue)})")
        lines.append(" & ".join(cells) + r" \\")
        cells = [label] + [f"${pred['models'][model]['spearman_obj']:.3f}$" for model in models]
        fiber = pred["psi_fiber_audit"]
        for name in ("mean_rel_psi_rms_dist", "fiber_obj_rms_over_sd", "fiber_con_rms_over_sd"):
            cells.append(f"${fiber[name]:.2f}$")
        prediction_rows.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule\end{tabular}\par\smallskip",
        r"\begin{tabular}{lrrrrrrr}\toprule",
        r"\multicolumn{8}{l}{\textbf{B. Held-out policy ranks and perturbation sizes}} \\",
        r"Domain & Raw & Scrambled & Diagonal & Full & $\psi$ RMS & Objective RMS & Constraint RMS \\",
        r"\midrule",
        *prediction_rows,
        r"\bottomrule\end{tabular}\end{table}",
    ])
    return "\n".join(lines) + "\n"


def build_table_frontier_and_oracle(
    rev7_cl: dict[str, Any],
    rev7_ps: dict[str, Any],
    rev12_ro: dict[str, Any],
    rev13_ro: dict[str, Any],
) -> str:
    fams = ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt")
    orig_arms = (
        "UB24-Adap-RawGP-cKG-3Slot",
        "UB24-Adap-PsiGP-cKG-3Slot",
        "misoGP-GateKG-3Slot",
        "RGPE-Adap2018-3Slot",
    )
    impl_arms = (
        "SCBO-3Slot",
        "GP-FTA-LatentNEI-3Slot",
        "RGPE-on-Psi-3Slot",
        "WarmStart-MTGP-KG-3Slot",
    )
    dt12_all = rev12_ro["closedloop_by_domain"]
    dc12_all = rev12_ro["domain_contrasts_vs_eckg"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Adapted external baselines (\texttt{UB24-Adap-cKG} in raw/$\psi$ space, fixed-archive target-only \texttt{misoGP-GateKG}, and fixed-hyperparameter within-LOO \texttt{RGPE-Adap2018}), additional implemented comparators, finite \texttt{Ref-400} gap-closure ratios (anchor-to-\texttt{Ref-400} fraction; values above $100\%$ reflect outperforming the finite $400$-candidate reference; in Panel~B \texttt{TandemQueueNv}, column~4 reports mean operating violation `Viol.' in place of `Ref.\ Ratio'), and author-constructed variable-dimension benchmarks (\texttt{FACSIZE-Ext} adapted from \texttt{SimOpt} \texttt{FACSIZE-1}, plus \texttt{TandemQueueNv}) under identical $(112,128,140)$ three-slot certification ($N=60$). Positive contrasts (`Arm $-$ ECKG') favor \textbf{GP-FTA-ECKG}; `W/L/T' counts tasks where \textbf{GP-FTA-ECKG} achieved lower / higher / equal deployed cost (pooled W/L/T applies a $10^{-12}$ tie tolerance to standardized task differences); Holm $p$-values adjust within each reported four-arm (Panel~A) or five/four-arm (Panel~B) comparator block.}\label{tab:frontier_oracle}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\setlength{\tabcolsep}{1.7pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llccccccc@{}}",
        r"\toprule",
        r"\multicolumn{9}{@{}l}{\textbf{Panel A: External \& Implemented Baselines ($172$ streams/arm; Pooled $n=86$ \& $72$)}} \\",
        r"\textbf{Domain} & \textbf{Method} & \textbf{$\mathcal{L}_{\mathrm{SQ}}$} & \textbf{Ref.} & \textbf{Calls} & \textbf{Cert./} & \textbf{Arm $-$ ECKG} & \textbf{W/L/T} & \textbf{Holm} \\",
        r"\textbf{(Anc./Ref-400)} &  & \textbf{(Mean $\pm$ SE)} & \textbf{Ratio} &  & \textbf{runs} & \textbf{[95\% CI]} &  & \textbf{$p$} \\",
    ]
    for fam in fams:
        lines.append(r"\midrule")
        is_opsd = fam == "OPSD_EuroGrid"
        orc = rev7_cl["oracle_summary"][fam]
        fam_lbl = (
            f"Grid (${orc['anchor_mean_obj']:.4f}$/${orc['oracle_feas05_mean_obj']:.4f}$)"
            if is_opsd
            else f"{SHORT_FAM[fam]} (${orc['anchor_mean_obj']:.3f}$/${orc['oracle_feas05_mean_obj']:.3f}$)"
        )
        dt7 = rev7_cl["domain_tables"][fam]
        dc7 = rev7_cl["domain_contrasts"][fam]["frontier_vs_eckg"]
        dt12 = dt12_all[fam]
        dc12 = dc12_all[fam]
        dom_show = ("GP-FTA-ECKG", *orig_arms, "GP-FTA-LatentNEI-3Slot", "SCBO-3Slot")
        all_lv = [
            (dt12[m]["mean_sq_loss"] if m in orig_arms else dt7[m]["mean_sq_loss"])
            for m in dom_show
        ]
        min_l = min(all_lv)
        for idx, m in enumerate(dom_show):
            f_col = rf"\multirow{{7}}{{*}}{{{fam_lbl}}}" if idx == 0 else ""
            if m in orig_arms:
                md = dt12[m]
                lv, lse = md["mean_sq_loss"], md["se_sq_loss"]
                gc_str = f"{md['ref400_ratio_pct']:.1f}\\%"
                calls_v = md["mean_total_calls"]
                cert_s = f"{md['cert_count']}/{md['n_runs']}"
                st = dc12[m]
                diff_s = rf"${_fmt_num(st['mean_diff'], 4, signed=True)}\,[{_fmt_num(st['ci95_lo'], 4)},{_fmt_num(st['ci95_hi'], 4)}]$"
                wlt_s = f"{st['wins']}/{st['losses']}/{st['ties']}"
                p_s = _fmt_p(st["p_holm_4ext"])
            else:
                md = dt7[m]
                lv, lse = md["mean_sq_loss"], md["se_sq_loss"]
                gc_str = f"{md['feasible_gap_closed_pct']:.1f}\\%"
                calls_v = md["mean_total_calls"]
                cert_s = f"{md['cert_count']}/{md['n_runs']}"
                if m == "GP-FTA-ECKG":
                    diff_s, wlt_s, p_s = "---", "---", "---"
                else:
                    st = dc7[m]
                    diff_s = rf"${_fmt_num(st['mean_diff'], 4, signed=True)}\,[{_fmt_num(st['ci95_lo'], 4)},{_fmt_num(st['ci95_hi'], 4)}]$"
                    wlt_s = f"{st['wins']}/{st['losses']}/{st['ties']}"
                    p_s = _fmt_p(st["p_holm_4frontier"])
            l_str = (
                f"$\\mathbf{{{_fmt_num(lv, 4)}}} \\pm {_fmt_num(lse, 4)}$"
                if abs(lv - min_l) < 1e-12
                else f"${_fmt_num(lv, 4)} \\pm {_fmt_num(lse, 4)}$"
            )
            lines.append(
                f"{f_col} & {_disp_method(m)} & {l_str} & {gc_str} & {calls_v:.1f} & "
                f"{cert_s} & {diff_s} & {wlt_s} & {p_s} \\\\"
            )

    lines.append(r"\midrule")
    lines.append(
        r"\textbf{Pooled Panel} & \textbf{Comparator} & \textbf{72 $\Delta$SD} & \textbf{72 Holm} & --- & --- & \textbf{86 Arm $-$ ECKG [95\% CI]} & \textbf{W/L/T} & \textbf{86 Holm} \\"
    )
    lines.append(r"\cmidrule(lr){1-9}")
    p86_12 = rev12_ro["pooled_contrasts"]["all_86_anchor_sd"]
    p72_12 = rev12_ro["pooled_contrasts"]["des_72_anchor_sd"]
    p72_r7 = rev7_cl["pooled_des_72_contrasts"]["anchor_sd"]["frontier_vs_eckg"]
    for idx, m in enumerate(orig_arms):
        f_col = r"\multirow{4}{*}{All-86 / DES-72 (Adap.)}" if idx == 0 else ""
        s86, s72 = p86_12[m], p72_12[m]
        d72_s = f"${_fmt_num(s72['mean_diff'], 3, signed=True)}$"
        hp72_s = _fmt_p(s72["p_holm_4ext"])
        diff86 = rf"${_fmt_num(s86['mean_diff'], 4, signed=True)}\,[{_fmt_num(s86['ci95_lo'], 4)},{_fmt_num(s86['ci95_hi'], 4)}]$"
        wlt86 = f"{s86['wins']}/{s86['losses']}/{s86['ties']}"
        lines.append(
            f"{f_col} & {_disp_method(m)} & {d72_s} & {hp72_s} & --- & --- & {diff86} & {wlt86} & {_fmt_p(s86['p_holm_4ext'])} \\\\"
        )
    lines.append(r"\cmidrule(lr){1-9}")
    for idx, m in enumerate(impl_arms):
        f_col = r"\multirow{4}{*}{All-86 / DES-72 (Impl.)}" if idx == 0 else ""
        s86, s72 = p86_12[m], p72_r7[m]
        d72_s = f"${_fmt_num(s72['mean_diff'], 3, signed=True)}$"
        hp72_s = _fmt_p(s72["p_holm_4frontier"])
        diff86 = rf"${_fmt_num(s86['mean_diff'], 4, signed=True)}\,[{_fmt_num(s86['ci95_lo'], 4)},{_fmt_num(s86['ci95_hi'], 4)}]$"
        wlt86 = f"{s86['wins']}/{s86['losses']}/{s86['ties']}"
        lines.append(
            f"{f_col} & {_disp_method(m)} & {d72_s} & {hp72_s} & --- & --- & {diff86} & {wlt86} & {_fmt_p(s86['p_holm_4rev7'])} \\\\"
        )

    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textbf{Panel B: Cross-Dimension $\psi^{\mathrm{generic}}$ Benchmarks (\texttt{FACSIZE-Ext} \& \texttt{TandemQueueNv})}} \\",
        r"\midrule",
    ])
    fac_b = rev13_ro["facsize_ext_exact_paired_benchmark"]
    fac_arms = (
        "GP-FTA-ECKG",
        "GP-FTA-SingleSlotKG",
        "GP-FTA-Lite",
        "GP-FTA-FeasibleKG",
        "UB24-Adap-RawGP-cKG-3Slot",
        "UB24-Adap-PsiGP-cKG-3Slot",
        "SCBO-3Slot",
        "PublicPsi-TargetGP-TS",
    )
    min_fac = min(fac_b["arms"][m]["mean_sq_loss"] for m in fac_arms)
    for idx, m in enumerate(fac_arms):
        md = fac_b["arms"][m]
        f_col = r"\multirow{8}{*}{\texttt{FACSIZE-Ext} ($24$)}" if idx == 0 else ""
        lv, lse = md["mean_sq_loss"], md["se_sq_loss"]
        l_str = (
            f"$\\mathbf{{{_fmt_num(lv, 4)}}} \\pm {_fmt_num(lse, 4)}$"
            if abs(lv - min_fac) < 1e-12
            else f"${_fmt_num(lv, 4)} \\pm {_fmt_num(lse, 4)}$"
        )
        rr_str = f"{_clean_zero(md['ref400_ratio_pct'], 1):.1f}\\%"
        cert_s = f"{md['cert_count']}/{md['n_runs']}"
        if m == "GP-FTA-ECKG":
            diff_s, wlt_s, p_s = "---", "---", "---"
        else:
            st = fac_b["contrasts_vs_eckg"][m]
            diff_s = rf"${_fmt_num(st['mean_diff'], 4, signed=True)}\,[{_fmt_num(st['ci95_lo'], 4)},{_fmt_num(st['ci95_hi'], 4)}]$"
            wlt_s = f"{st['wins']}/{st['losses']}/{st['ties']}"
            p_s = _fmt_p(st["p_holm_5"]) if "p_holm_5" in st else f"raw {_fmt_p(st['p_two_sided'])}"
        lines.append(
            f"{f_col} & {_disp_method(m)} & {l_str} & {rr_str} & {md['mean_total_calls']:.1f} & "
            f"{cert_s} & {diff_s} & {wlt_s} & {p_s} \\\\"
        )

    lines.append(r"\cmidrule(lr){1-9}")
    sim_b = rev7_ps["simopt_tandem_generic_psi_benchmark"]
    sim_arms = ("GP-FTA-ECKG", "GP-FTA-FeasibleKG", "GP-FTA-LatentNEI-3Slot", "SCBO-3Slot", "PublicPsi-TargetGP-TS")
    min_sim = min(sim_b["arms"][m]["mean_sq_loss"] for m in sim_arms)
    for idx, m in enumerate(sim_arms):
        md = sim_b["arms"][m]
        f_col = r"\multirow{5}{*}{TandemQueueNv ($24$)}" if idx == 0 else ""
        lv, lse = md["mean_sq_loss"], md["se_sq_loss"]
        l_str = (
            f"$\\mathbf{{{_fmt_num(lv, 4)}}} \\pm {_fmt_num(lse, 4)}$"
            if abs(lv - min_sim) < 1e-12
            else f"${_fmt_num(lv, 4)} \\pm {_fmt_num(lse, 4)}$"
        )
        op_v_str = f"Viol.\\ {100.0 * md['mean_operating_viol_prob']:.1f}\\%"
        cert_s = f"{md['cert_count']}/{md['n_runs']}"
        if m == "GP-FTA-ECKG":
            diff_s, wlt_s, p_s = "---", "---", "---"
        else:
            st = sim_b["contrasts_vs_eckg"][m]
            diff_s = rf"${_fmt_num(st['mean_diff'], 4, signed=True)}\,[{_fmt_num(st['ci95_lo'], 4)},{_fmt_num(st['ci95_hi'], 4)}]$"
            wlt_s = f"{st['wins']}/{st['losses']}/{st['ties']}"
            p_s = _fmt_p(st["p_holm_4"])
        lines.append(
            f"{f_col} & {_disp_method(m)} & {l_str} & {op_v_str} & {md['mean_total_calls']:.1f} & "
            f"{cert_s} & {diff_s} & {wlt_s} & {p_s} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_table_plan_b_facsize_diagnostics(plan_b2: dict[str, Any]) -> str:
    """Build FACSIZE-Ext 5-arm attribution, backbone, and stall-telemetry table (native units)."""
    arms_d = plan_b2["arms"]
    tel_d = plan_b2["stall_and_fallback_telemetry"]
    c_vs = plan_b2["contrasts_vs_cascade_kg"]
    c_fac = plan_b2["factorial_and_mechanism_contrasts"]

    row_specs = [
        ("GP-FTA-FeasibleKG", r"Marginal KG (warm, $\alpha\!=\!0.05$)$^{\dagger}$", False),
        ("Tightened-MarginalKG-p50", r"Tightened marginal KG (warm, $\alpha'\!=\!0.0149$)", True),
        ("SingleSlotKG-Trace", r"Single-slot KG (warm)", True),
        ("CascadeKG-Trace", r"Cascade KG (warm)", True),
        ("SingleSlotKG-ColdTarget", r"Single-slot KG (cold target-only)", True),
        ("CascadeKG-ColdTarget", r"\textbf{Cascade KG (cold target-only)}", True),
        ("PublicPsi-TargetGP-TS", r"CA-TS (cold target-only)$^{\dagger}$", False),
    ]
    min_loss = min(arms_d[k]["mean_sq_loss"] for k, _, _ in row_specs)
    w_ref = tel_d["CascadeKG-Trace"]["mean_voi_refine"]
    w_adm = tel_d["CascadeKG-Trace"]["mean_voi_admit"]
    c_ref = tel_d["CascadeKG-ColdTarget"]["mean_voi_refine"]
    c_adm = tel_d["CascadeKG-ColdTarget"]["mean_voi_admit"]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        (
            r"\caption{\texttt{FACSIZE-Ext} acquisition attribution, warm-versus-cold backbone comparison, and search-stall diagnostics across $24$ paired networks ($48$ streams; status-quo anchor $2.7980$, finite $400$-candidate reference \texttt{Ref-400} $=2.3324$; all arms share $136$ search calls and the identical three-slot terminal verifier while differing in realized verification calls). `Ref-400 Closure' is the anchor-to-\texttt{Ref-400} gap fraction closed ($25.3\%$ equals $4.20\%$ native reduction from anchor). Rows marked $^{\dagger}$ come from the paired \texttt{FACSIZE-Ext} run set without step-level diagnostics. Diagnostics record mean status-quo queries per $60$ steps (`SQ/60'), step-$59$ modeled eligible evaluated count ($a_0\!\ge\!0.55$ before the final query), and small-score steps ($\le\!10^{-14}$) versus executed small-score fallbacks separately; wall times are descriptive recorded means. Single-slot variants execute zero small-score fallbacks on sub-$10^{-14}$ steps whereas Cascade KG invokes its fallback (which zeros zero-innovation revisit scores) on all $10.90/60$ sub-$10^{-14}$ steps; mean recorded refinement and admission scores across all $60$ steps are "
            f"${w_ref:.4f}/{w_adm:.4f}$ (warm) and ${c_ref:.4f}/{c_adm:.4f}$ (cold). "
            r"Panel~B reports task-paired native installation-cost contrasts ($n=24$, $\mathrm{df}=23$) with pointwise 95\% CIs, explicit `Comp./Arm/Tie' counts (tasks favoring the subtracted comparator vs.\ the first-listed arm; for the interaction row, $10/14/0$ means $10$ tasks with a larger warm-backbone multi-slot gap and $14$ with a larger cold-backbone gap), and raw two-sided $p$-values (plus four-arm Holm $p$ against warm Cascade KG where applicable).}\label{tab:facsize_diagnostics}"
        ),
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.88}",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"\multicolumn{9}{@{}l}{\textbf{Panel A: Closed-Loop Performance and Search Diagnostics (Shared Three-Slot Verifier, $24$ Networks / $48$ Streams)}} \\",
        r"\textbf{Procedure (Backbone)} & \textbf{$\mathcal{L}_{\mathrm{SQ}}$ (Mean $\pm$ SE)} & \textbf{Ref-400} & \textbf{Verif.} & \textbf{Cert.} & \textbf{SQ} & \textbf{Step-59} & \textbf{Small /} & \textbf{Wall} \\",
        r" & \textbf{(native cost)} & \textbf{Closure} & \textbf{Calls} & \textbf{(/48)} & \textbf{(/60)} & \textbf{$a_0{\ge}.55$} & \textbf{Tiebr.} & \textbf{(s)} \\",
        r"\midrule",
    ]
    for key, label, has_tel in row_specs:
        md = arms_d[key]
        lv, lse = md["mean_sq_loss"], md["se_sq_loss"]
        l_str = (
            f"$\\mathbf{{{lv:.4f}}} \\pm {lse:.4f}$"
            if abs(lv - min_loss) < 1e-12
            else f"${lv:.4f} \\pm {lse:.4f}$"
        )
        rr = f"{md['ref400_ratio_pct']:.1f}\\%"
        vc = f"{md['mean_verif_calls']:.1f}"
        cert = f"{md['cert_count']}/{md['n_runs']}"
        wall = f"{md['mean_wall_sec']:.1f}"
        if has_tel:
            t = tel_d[key]
            sq_s = f"{t['mean_sq_query_steps_of_60']:.2f}"
            el_s = f"{t['step59_mean_num_eval_ge_055']:.2f}"
            st_s = f"{t['small_score_le_1e14']['mean_steps_of_60']:.2f} / {t['actual_tiebreak_fallback']['mean_steps_of_60']:.2f}"
        else:
            sq_s, el_s, st_s = "---", "---", "---"
        lines.append(f"{label} & {l_str} & {rr} & {vc} & {cert} & {sq_s} & {el_s} & {st_s} & {wall} \\\\")

    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{@{}l}{\textbf{Panel B: Task-Paired Native-Cost Contrasts ($n=24$ Networks, $\mathrm{df}=23$; Positive Favors Subtracted Comparator)}} \\",
        r"\multicolumn{3}{@{}l}{\textbf{Paired Contrast (Arm $-$ Comparator)}} & \multicolumn{2}{c}{\textbf{Mean Diff [95\% CI]}} & \multicolumn{2}{c}{\textbf{Comp./Arm/Tie}} & \textbf{Raw $p$} & \textbf{Holm $p$} \\",
        r"\midrule",
    ])
    contrast_rows = [
        (r"Tightened marginal ($\alpha'\!=\!0.0149$) $-$ Warm Cascade KG", c_vs["Tightened-MarginalKG-p50"]["native"], True),
        (r"Nominal marginal ($\alpha\!=\!0.05$) $-$ Tightened marginal", c_fac["marginal_minus_tightened_p50"]["native"], False),
        (r"Warm Single-slot KG $-$ Warm Cascade KG", c_vs["SingleSlotKG-Trace"]["native"], True),
        (r"Cold Single-slot KG $-$ Cold Cascade KG", c_fac["cold_singleslot_minus_cold_cascade"]["native"], False),
        (r"Multi-slot interaction: Warm diff $-$ Cold diff", c_fac["warm_minus_cold_multislot_interaction"]["native"], False),
        (r"Warm Single-slot KG $-$ Cold Single-slot KG (joint prior + init.)", c_fac["warm_minus_cold_singleslot"]["native"], False),
        (r"Warm Cascade KG $-$ Cold Cascade KG (joint prior + init.)", c_fac["warm_minus_cold_cascade"]["native"], False),
        (r"Cold Single-slot KG $-$ CA-TS", c_fac["cold_singleslot_minus_ca_ts"]["native"], False),
        (r"Cold Cascade KG $-$ CA-TS", c_fac["cold_cascade_minus_ca_ts"]["native"], False),
    ]
    for lbl, st, show_holm in contrast_rows:
        diff_s = rf"${st['mean_diff']:+.4f}\,[{st['ci95_lo']:+.4f},{st['ci95_hi']:+.4f}]$"
        wlt_s = f"{st['wins']}/{st['losses']}/{st['ties']}"
        rp_s = _fmt_p(st["p_two_sided"])
        hp_s = _fmt_p(st["p_holm_4planb"]) if (show_holm and "p_holm_4planb" in st) else "---"
        lines.append(
            rf"\multicolumn{{3}}{{@{{}}l}}{{{lbl}}} & \multicolumn{{2}}{{c}}{{{diff_s}}} & \multicolumn{{2}}{{c}}{{{wlt_s}}} & {rp_s} & {hp_s} \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_table_contract_and_gates(
    rev7_cl: dict[str, Any],
    rev8_ro: dict[str, Any],
    rev12_ro: dict[str, Any],
    rev13_ro: dict[str, Any],
) -> str:
    fams = ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt")
    sf_dom = rev8_ro["single_factor_counterfactuals"]["by_domain"]
    sf_pool = rev8_ro["single_factor_counterfactuals"]["pooled_des_72_anchor_sd"]
    strm_dom = rev8_ro["live_streaming_curtailment_k1"]
    cost_dom = rev12_ro["stratification_and_costs"]["by_domain_curtailed_and_surrogate"]
    opsd_dh_modes = rev13_ro["opsd_drift_gate_modes_aligned"]

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Frozen-\textbf{GP-FTA-ECKG} ($\mathcal{F}_N$) single-factor counterfactuals, closed-loop contract variants, exact binomial gate stringency, live streaming curtailment, matched-worker surrogate costs, and stricter verification on disjoint historical grid blocks (Section~\ref{sec:independent_design}). In Panel~A, $\Delta\mathcal{L}_{\mathrm{SQ}}$ is variant minus \textbf{GP-FTA-ECKG}, W/L/T counts \textbf{GP-FTA-ECKG} wins/losses/ties, and `Unvis.\ S0' gives Slot-0 (any-slot) unvisited nominations. In Panel~B ($0$ verification-pool exceedances $>5\%$), `Replay Saving' recomputes stopping prefixes from full verification blocks ($3.1\%$--$33.0\%$), `Stream Time' reports live draw-by-draw early-stopping wall time (comparing fixed-block against sequential-curtailment execution, $4.8\%$--$33.5\%$ live call savings and $172/172$ identical decisions), and `Lite$-$ECKG (Curt.)' pairs prefix-recomputed net curtailed calls with matched-worker non-simulation surrogate seconds.}\label{tab:contract_gates}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.83}",
        r"\setlength{\tabcolsep}{2.1pt}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{Panel A: Pure Frozen-$\mathcal{F}_N$ Single-Factor Counterfactuals and Closed-Loop Contract Variants}} \\",
        r"\textbf{Domain} & \textbf{Variant} & \textbf{$\mathcal{L}_{\mathrm{SQ}}$} & \textbf{Calls (Ver.)} & \textbf{Cert.} & \textbf{Unvis.\ S0} & \textbf{$\Delta\mathcal{L}_{\mathrm{SQ}}$ [95\% CI]} & \textbf{W/L/T} & \textbf{Raw/Holm $p$} \\",
    ]
    for fam_i, fam in enumerate(fams):
        lines.append(r"\midrule" if fam_i == 0 else r"\cmidrule(lr){1-9}")
        fam_disp = SHORT_FAM[fam]
        dt = rev7_cl["domain_tables"][fam]
        dc = rev7_cl["domain_contrasts"][fam]["contract_vs_eckg"]

        s_unv = sf_dom[fam]["TermOnly-AllowUnvisited"]
        s_mxu = sf_dom[fam]["TermOnly-UnthreshMaxU"]
        p_holm_sf = _holm_adjust({
            "TermOnly-AllowUnvisited": s_unv["contrast_vs_eckg"]["p_two_sided"],
            "TermOnly-UnthreshMaxU": s_mxu["contrast_vs_eckg"]["p_two_sided"],
        })
        dom_rows = [
            ("TermOnly-AllowUnvisited", s_unv, s_unv["contrast_vs_eckg"], f"{s_unv['unvisited_slot0_runs']}/{s_unv['n_runs']} ({s_unv['unvisited_any_slot_runs']})", p_holm_sf["TermOnly-AllowUnvisited"]),
            ("TermOnly-UnthreshMaxU", s_mxu, s_mxu["contrast_vs_eckg"], "---", p_holm_sf["TermOnly-UnthreshMaxU"]),
            ("GP-FTA-LongSearch-k0", dt["GP-FTA-LongSearch-k0"], dc["GP-FTA-LongSearch-k0"], "---", dc["GP-FTA-LongSearch-k0"]["p_holm_3contract"]),
        ]
        for idx, (m_key, md, st, unv_s, hp) in enumerate(dom_rows):
            f_col = rf"\multirow{{3}}{{*}}{{{fam_disp}}}" if idx == 0 else ""
            diff_s = rf"${_fmt_num(st['mean_diff'], 4, signed=True)}\,[{_fmt_num(st['ci95_lo'], 4)},{_fmt_num(st['ci95_hi'], 4)}]$"
            p_pair = f"{_fmt_p(st['p_two_sided'])}/{_fmt_p(hp)}"
            lines.append(
                f"{f_col} & {_disp_method(m_key)} & ${_fmt_num(md['mean_sq_loss'], 4)}$ & "
                f"{md['mean_total_calls']:.1f} ({md['mean_verif_calls']:.1f}) & {md['cert_count']}/{md['n_runs']} & "
                f"{unv_s} & {diff_s} & {st['wins']}/{st['losses']}/{st['ties']} & {p_pair} \\\\"
            )

    lines.append(r"\midrule")
    pool_c = rev7_cl["pooled_des_72_contrasts"]["anchor_sd"]["contract_and_core_vs_eckg"]
    p_holm_sf_pool = _holm_adjust({
        "TermOnly-AllowUnvisited": sf_pool["TermOnly-AllowUnvisited"]["p_two_sided"],
        "TermOnly-UnthreshMaxU": sf_pool["TermOnly-UnthreshMaxU"]["p_two_sided"],
    })
    pool_rows = [
        ("TermOnly-AllowUnvisited", sf_pool["TermOnly-AllowUnvisited"], p_holm_sf_pool["TermOnly-AllowUnvisited"]),
        ("TermOnly-UnthreshMaxU", sf_pool["TermOnly-UnthreshMaxU"], p_holm_sf_pool["TermOnly-UnthreshMaxU"]),
        ("GP-FTA-AllowUnvisited", pool_c["GP-FTA-AllowUnvisited"], pool_c["GP-FTA-AllowUnvisited"]["p_holm_3contract"]),
        ("GP-FTA-DirectMaxU", pool_c["GP-FTA-DirectMaxU"], pool_c["GP-FTA-DirectMaxU"]["p_holm_3contract"]),
        ("GP-FTA-LongSearch-k0", pool_c["GP-FTA-LongSearch-k0"], pool_c["GP-FTA-LongSearch-k0"]["p_holm_3contract"]),
    ]
    for idx, (m_key, st, hp) in enumerate(pool_rows):
        f_col = r"\multirow{5}{*}{Pooled ($72$)}" if idx == 0 else ""
        diff_s = rf"${_fmt_num(st['mean_diff'], 4, signed=True)}\,[{_fmt_num(st['ci95_lo'], 4)},{_fmt_num(st['ci95_hi'], 4)}]$"
        p_pair = f"{_fmt_p(st['p_two_sided'])}/{_fmt_p(hp)}"
        lines.append(
            f"{f_col} & {_disp_method(m_key)} & --- & --- & --- & --- & "
            f"{diff_s} & {st['wins']}/{st['losses']}/{st['ties']} & {p_pair} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}\par\smallskip",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{Panel B: Gate Stringency ($k^\star\in\{0,1,2,3\}$), Disjoint Grid Blocks ($\alpha_{\mathrm{ver}}=0.03$), and Curtailment}} \\",
        r"\textbf{Domain} & \textbf{Gate $(K_0,K_1,K_2)$} & \textbf{$\mathcal{L}_{\mathrm{SQ}}$} & \textbf{Fixed} & \textbf{Cert.} & \textbf{Curt.} & \textbf{Replay} & \textbf{Stream Time /} & \textbf{Oper.} \\",
        r" & & & \textbf{Ver.} & & \textbf{Ver.} & \textbf{Saving} & \textbf{Lite$-$ECKG (Curt.)} & \textbf{Viol.} \\",
    ])
    gate_labels = (
        ("Gate-k0", r"$k^\star\!=\!0\ (72,82,90)$"),
        ("Gate-k1-Default", r"$k^\star\!=\!1\ (112,128,140)$"),
        ("Gate-k2", r"$k^\star\!=\!2\ (142,155,165)$"),
        ("Gate-k3", r"$k^\star\!=\!3\ (173,187,198)$"),
    )
    for fam_i, fam in enumerate(fams):
        lines.append(r"\midrule" if fam_i == 0 else r"\cmidrule(lr){1-9}")
        fam_disp = SHORT_FAM[fam]
        gs = rev7_cl["gate_design_and_curtailment"][fam]
        st_live = strm_dom[fam]
        cd = cost_dom[fam]
        d_curt_lt = cd["lite_minus_eckg_curtailed_calls"]
        d_surr_lt = cd["lite_nonsim_surrogate_sec"] - cd["eckg_nonsim_surrogate_sec"]
        n_rows_fam = 6 if fam == "OPSD_EuroGrid" else 4
        for idx, (gk, glbl) in enumerate(gate_labels):
            gr = gs[gk]
            f_col = rf"\multirow{{{n_rows_fam}}}{{*}}{{{fam_disp}}}" if idx == 0 else ""
            pct_sav = 100.0 * gr["curtailment_call_saving"] / max(gr["mean_fixed_verif_calls"], 1e-6)
            sav_s = f"${gr['curtailment_call_saving']:.1f}$ ({pct_sav:.1f}\\%)"
            if gk == "Gate-k1-Default":
                live_s = (
                    f"${st_live['fixed_verif_wall_sec']:.2f}\\!\\to\\!{st_live['streaming_curtailed_wall_sec']:.2f}$s "
                    f"(${d_curt_lt:+.1f}$c/${d_surr_lt:+.1f}$s)"
                )
            else:
                live_s = "---"
            lines.append(
                f"{f_col} & {glbl} & ${_fmt_num(gr['mean_sq_loss'], 4)}$ & {gr['mean_fixed_verif_calls']:.1f} & "
                f"{gr['cert_count']}/{gr['n_runs']} & {gr['mean_curtailed_verif_calls']:.1f} & "
                f"{sav_s} & {live_s} & {100.0*gr['mean_operating_viol_prob']:.2f}\\% \\\\"
            )
        if fam == "OPSD_EuroGrid":
            for m_dh, lbl_dh in (
                ("pure_verif_a03", r"Verif-only $\alpha_{\mathrm{ver}}\!=\!0.03\ (122,139,152)$"),
                ("joint_aligned_a03", r"Aligned Nom+Ver $\alpha_{\mathrm{ver}}\!=\!0.03\ (122,139,152)$"),
            ):
                dh = opsd_dh_modes[m_dh]
                sc = dh["selected_slot_counts"]
                sl_s = f"Slots {sc['0']}/{sc['1']}/{sc['2']}"
                lines.append(
                    f" & {lbl_dh} & ${_fmt_num(dh['mean_sq_loss'], 4)}$ & "
                    f"{dh['mean_fixed_verif_calls']:.1f} & {dh['cert_count']}/{dh['n_runs']} & {dh['mean_curtailed_verif_calls']:.1f} & "
                    f"{sl_s} & Aud.\\ $>5\\%$: ${dh['disjoint_audit_pool_exceed_05']}$ (${100.0*dh['max_certified_audit_viol']:.2f}\\%$) & --- \\\\"
                )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"



def build_table_direct_propagation(
    dprop_conf: dict[str, Any],
    rev8_ro: dict[str, Any],
    rev10_ro: dict[str, Any],
    rev12_ro: dict[str, Any],
) -> str:
    br_a = rev10_ro["confirm72_dual_protocol_bridge"]["protoA_128_targetpool_4rep"]
    br_b = rev10_ro["confirm72_dual_protocol_bridge"]["protoB_160_sourcepool_2rep"]
    rg12_a = rev12_ro["confirm72_rgpe_true2018_bridge"]["protoA_128_targetpool_4rep"]
    rg12_b = rev12_ro["confirm72_rgpe_true2018_bridge"]["protoB_160_sourcepool_2rep"]
    iso_full_a = br_a["kernel_contrasts"]["iso_minus_full_con"]["mean_diff"]
    iso_full_b = br_b["kernel_contrasts"]["iso_minus_full_con"]["mean_diff"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Unseen-task posterior shape accuracy and pass-probability prediction error across $72$ newly generated DES tasks ($32$ disjoint held-out policies $\times 400$ audit draws each). Panel~A reports demeaned shape NRMSE under zero-mean trace-matched controls in Protocol A ($4$ reps/probe, $128$ target pool; pooled pure-kernel \texttt{Iso $-$ Full} constraint NRMSE is $" + f"{iso_full_a:+.4f}" + r"$ in Protocol A and $" + f"{iso_full_b:+.4f}" + r"$ in Protocol B). Panel~B reports Gate SE vs.\ $\widehat{F}_U$ and exact unbiased paired $\Delta\mathrm{MSE}$ ($\times 10^{-3}$; $\operatorname{Var}(\widehat{F}_U)$ cancels in paired differences, while plug-in binomial subtraction gives $" + f"{br_b['relative_reduction_vs_cold_raw_se_pct']:.1f}\\%" + r"$ raw / $" + f"{br_b['relative_reduction_vs_cold_true_mse_pct']:.1f}\\%" + r"$ descriptive noise-subtracted reduction over \texttt{ColdPsi-GP}) side-by-side with explicit Raw/Holm $p$-values under \emph{both} Protocol B ($2$ reps/probe, $160$ source-basis pool) and Protocol A ($^{\star}$original five-comparator online prior Holm family; $^{\dagger}$five-comparator calibration family including \texttt{misoGP-on-Psi} and within-LOO \texttt{RGPE-Adap2018-on-Psi}).}\label{tab:direct_prop}",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{0.87}",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{Panel A: Controlled Zero-Mean Trace-Matched Kernel Shape Accuracy (Protocol A: $4$ reps/probe, post-probe $n=9$)}} \\",
        r"\textbf{Domain ($n$)} & \textbf{Head} & \textbf{Full ($8\to 9$)} & \textbf{Iso $-$ Diag} & \textbf{Iso $-$ Full} & \textbf{Diag $-$ Full} & \textbf{Perm.\ $-$ Full} & \textbf{Online Weak $-$ Full} \\",
        r"\midrule",
    ]
    fam_list = (
        ("Inventory_CrossHorizon", "Inventory"),
        ("Queueing_CrossHorizon", "Staffing"),
        ("Traffic_Ingolstadt", "Traffic"),
        ("Pooled_DES_72", "Pooled DES"),
    )
    for idx_f, (fk, flbl) in enumerate(fam_list):
        fb = dprop_conf["families"][fk]["regime_8to9"]
        nt = dprop_conf["families"][fk]["n_tasks"]
        for h_i, (hk, hlbl) in enumerate((("obj", "Obj."), ("con", "Con."))):
            d_col = rf"\multirow{{2}}{{*}}{{{flbl} ({nt})}}" if h_i == 0 else ""
            m_full = fb["models"]["Kernel-FullSource"]
            traj_s = f"${m_full[f'before_nrmse_{hk}']:.3f}\\!\\to\\!{m_full[f'after_nrmse_{hk}']:.3f}$"
            kc = fb["contrasts"][f"kernel_post_accuracy_{hk}"]
            oc = fb["contrasts"][f"online_post_accuracy_{hk}"]
            c_isodiag = kc["Kernel_Iso_minus_Diag_AfterErr"]
            c_iso = kc["Kernel_Iso_minus_Full_AfterErr"]
            c_diag = kc["Kernel_Diag_minus_Full_AfterErr"]
            c_perm = kc["Kernel_Permuted_minus_Full_AfterErr"]
            c_onl = oc["Online_FullSURE_vs_Weak_AfterErr"]
            cells = [
                d_col,
                hlbl,
                traj_s,
                f"${_fmt_num(c_isodiag['mean_diff'], 3, signed=True)}$ ({_fmt_p(c_isodiag['holm_two_sided_t_p'])})",
                f"${_fmt_num(c_iso['mean_diff'], 3, signed=True)}$ ({_fmt_p(c_iso['holm_two_sided_t_p'])})",
                f"${_fmt_num(c_diag['mean_diff'], 3, signed=True)}$ ({_fmt_p(c_diag['holm_two_sided_t_p'])})",
                f"${_fmt_num(c_perm['mean_diff'], 3, signed=True)}$ ({_fmt_p(c_perm['holm_two_sided_t_p'])})",
                f"${_fmt_num(c_onl['mean_diff'], 3, signed=True)}$ ({_fmt_p(c_onl['holm_two_sided_t_p'])})",
            ]
            lines.append(" & ".join(cells) + r" \\")
        if idx_f < len(fam_list) - 1:
            lines.append(r"\cmidrule(lr){1-8}")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}\par\smallskip",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textbf{Panel B: Pass-Probability Prediction Error ($n=72$; $\times 10^{-3}$ for Gate SE \& Unbiased Paired $\Delta\mathrm{MSE}$)}} \\",
        r"\textbf{Surrogate / Variant} & \textbf{Proto B} & \textbf{Proto B $\Delta\mathrm{MSE}$} & \textbf{Proto B} & \textbf{Proto A $\Delta\mathrm{MSE}$} & \textbf{Plug-in} & \textbf{Brier /} \\",
        r" & \textbf{Gate SE} & \textbf{[95\% CI]} & \textbf{Raw/Holm $p$} & \textbf{(Raw/Holm $p$)} & \textbf{RMSE} & \textbf{AUROC} \\",
        r"\midrule",
    ])
    c72 = rev8_ro["confirm72_definitive_calibration"]
    pm8 = c72["pooled_means"]
    ct8 = c72["contrasts_vs_online_full_sure"]["gate_mse_unbiased_x1e3"]
    pmb = br_b["models"]
    ctb = br_b["unbiased_paired_gate_mse_vs_fullsure"]
    cta = br_a["unbiased_paired_gate_mse_vs_fullsure"]

    rows_b = [
        ("Online-FullSURE", r"\textbf{Online-FullSURE ($M_{\mathrm{src}}\!=\!6$)}", "rev8", None, None),
        ("Online-DiagSURE", r"\texttt{Online-DiagSURE}", "bridge", None, None),
        ("ColdPsi-GP", r"\texttt{ColdPsi-GP}$^{\star}$", "rev8", "p_holm_5meta", "ColdPsi-GP"),
        ("Online-SameBasisWeak", r"\texttt{Online-SameBasisWeak}$^{\star}$", "rev8", "p_holm_5meta", "Online-SameBasisWeak"),
        ("EB-LinearDict-on-Psi", r"\texttt{EB-LinearDict-on-Psi}$^{\star}$", "rev8", "p_holm_5meta", "EB-LinearDict-on-Psi"),
        ("misoGP-Exact2017-on-Psi", r"\texttt{misoGP-on-Psi}$^{\dagger}$", "bridge", "misoGP-on-Psi", "misoGP-on-Psi"),
        ("RGPE-Adap2018-on-Psi", r"\texttt{RGPE-Adap2018-on-Psi}$^{\dagger}$", "rev12_rgpe", "RGPE-Adap2018-on-Psi", "RGPE-Adap2018-on-Psi"),
        ("PooledSourceResGP-on-Psi", r"\texttt{PooledSourceResGP-on-Psi}$^{\star}$", "rev8", "p_holm_5meta", None),
        ("RGPE-BootstrapRank-on-Psi", r"\texttt{RGPE-BootstrapRank-on-Psi}$^{\star}$", "rev8", "p_holm_5meta", None),
        ("Psi-DropVol7D", r"\texttt{Psi-DropVol7D} ($7$-coord $\psi$)", "rev8", "p_holm_4psi", None),
        ("Psi-GenericPhysOnly", r"\texttt{Psi-GenericPhysOnly} (HVD)", "rev8", "p_holm_4psi", None),
    ]
    for idx_r, (mk, mlbl, src_t, h_key, ha_key) in enumerate(rows_b):
        if idx_r == 9:
            lines.append(r"\cmidrule(lr){1-7}")
        if src_t == "rev8":
            mr = pm8[mk]
            mse_s = f"${mr['gate_mse_unbiased_x1e3']:.1f}\\pm{mr['gate_mse_unbiased_x1e3_se']:.1f}$"
            pl_s = f"${mr['gate_power_rmse_plugin']:.3f}$"
            ba_s = f"${mr['feas_brier']:.3f}$ / ${mr['feas_auroc']:.3f}$"
            st_u = ct8.get(mk)
        elif src_t == "rev12_rgpe":
            mr = rg12_b["RGPE-Adap2018-on-Psi"]
            mse_s = f"${mr['gate_se_u_x1e3']:.1f}\\pm{mr['gate_se_u_x1e3_se']:.1f}$"
            pl_s = f"${mr['gate_rmse_plugin']:.3f}$"
            ba_s = f"${mr['feas_brier']:.3f}$ / ${mr['feas_auroc_52']:.3f}$"
            st_u = mr["unbiased_diff_vs_fullsure"]
        else:
            mr = pmb[mk]
            mse_s = f"${mr['gate_se_u_x1e3']:.1f}\\pm{mr['gate_se_u_x1e3_se']:.1f}$"
            pl_s = f"${mr['gate_rmse_plugin']:.3f}$"
            ba_s = "---"
            st_u = ctb.get(mk)

        if mk == "Online-FullSURE":
            d_str, p_str, da_str = "---", "---", f"SE ${br_a['models']['Online-FullSURE']['gate_se_u_x1e3']:.1f}$"
        else:
            d_str = rf"${_fmt_num(st_u['mean_diff'], 2, signed=True)}\,[{_fmt_num(st_u['ci95_lo'], 2)},{_fmt_num(st_u['ci95_hi'], 2)}]$"
            if h_key and h_key in st_u:
                p_str = f"{_fmt_p(st_u['p_two_sided'])}/{_fmt_p(st_u[h_key])}"
            elif h_key and h_key in rg12_b["holm_5meta_updated"]:
                p_str = f"{_fmt_p(st_u['p_two_sided'])}/{_fmt_p(rg12_b['holm_5meta_updated'][h_key])}"
            else:
                p_str = _fmt_p(st_u["p_two_sided"])

            if mk == "RGPE-Adap2018-on-Psi":
                sa = rg12_a["RGPE-Adap2018-on-Psi"]["unbiased_diff_vs_fullsure"]
                ha_v = rg12_a["holm_5meta_updated"]["RGPE-Adap2018-on-Psi"]
                da_str = f"${_fmt_num(sa['mean_diff'], 2, signed=True)}$ ({_fmt_p(sa['p_two_sided'])}/{_fmt_p(ha_v)})"
            elif mk in cta:
                sa = cta[mk]
                if ha_key and ha_key in rg12_a["holm_5meta_updated"]:
                    da_str = f"${_fmt_num(sa['mean_diff'], 2, signed=True)}$ ({_fmt_p(sa['p_two_sided'])}/{_fmt_p(rg12_a['holm_5meta_updated'][ha_key])})"
                else:
                    da_str = f"${_fmt_num(sa['mean_diff'], 2, signed=True)}$ ({_fmt_p(sa['p_two_sided'])})"
            else:
                da_str = "---"
        lines.append(f"{mlbl} & {mse_s} & {d_str} & {p_str} & {da_str} & {pl_s} & {ba_s} \\\\")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"



def build_table_ec_full_propagation(dprop_exp: dict[str, Any], rev7_ps: dict[str, Any], rev8_ro: dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Exploratory $86$-task four-domain prior-informed posterior shape accuracy panel (Panel~A) and shift-scale calibration sensitivity across $\text{shift}\in\{1.0,1.3,1.6\}$ on the $72$ unseen DES tasks (Panel~B).}\label{tab:ec_full_prop}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.8pt}",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{Panel A: Exploratory 86-Task Four-Domain Panel ($4$ reps/probe, post-probe $n=9$)}} \\",
        r"\textbf{Domain ($n$)} & \textbf{Head} & \textbf{Full ($8\to 9$)} & \textbf{Iso $-$ Diag} & \textbf{Iso $-$ Full} & \textbf{Diag $-$ Full} & \textbf{Perm.\ $-$ Full} & \textbf{Online Weak $-$ Full} \\",
        r"\midrule",
    ]
    fam_list = (
        ("Inventory_CrossHorizon", "Inventory"),
        ("Queueing_CrossHorizon", "Staffing"),
        ("OPSD_EuroGrid", "Grid"),
        ("Traffic_Ingolstadt", "Traffic"),
        ("Pooled_DES_72", "Pooled DES"),
    )
    for idx_f, (fk, flbl) in enumerate(fam_list):
        fb = dprop_exp["families"][fk]["regime_8to9"]
        nt = dprop_exp["families"][fk]["n_tasks"]
        for h_i, (hk, hlbl) in enumerate((("obj", "Obj."), ("con", "Con."))):
            d_col = rf"\multirow{{2}}{{*}}{{{flbl} ({nt})}}" if h_i == 0 else ""
            m_full = fb["models"]["Kernel-FullSource"]
            traj_s = f"${m_full[f'before_nrmse_{hk}']:.3f}\\!\\to\\!{m_full[f'after_nrmse_{hk}']:.3f}$"
            kc = fb["contrasts"][f"kernel_post_accuracy_{hk}"]
            oc = fb["contrasts"][f"online_post_accuracy_{hk}"]
            cells = [
                d_col,
                hlbl,
                traj_s,
                f"${_fmt_num(kc['Kernel_Iso_minus_Diag_AfterErr']['mean_diff'], 3, signed=True)}$ ({_fmt_p(kc['Kernel_Iso_minus_Diag_AfterErr']['holm_two_sided_t_p'])})",
                f"${_fmt_num(kc['Kernel_Iso_minus_Full_AfterErr']['mean_diff'], 3, signed=True)}$ ({_fmt_p(kc['Kernel_Iso_minus_Full_AfterErr']['holm_two_sided_t_p'])})",
                f"${_fmt_num(kc['Kernel_Diag_minus_Full_AfterErr']['mean_diff'], 3, signed=True)}$ ({_fmt_p(kc['Kernel_Diag_minus_Full_AfterErr']['holm_two_sided_t_p'])})",
                f"${_fmt_num(kc['Kernel_Permuted_minus_Full_AfterErr']['mean_diff'], 3, signed=True)}$ ({_fmt_p(kc['Kernel_Permuted_minus_Full_AfterErr']['holm_two_sided_t_p'])})",
                f"${_fmt_num(oc['Online_FullSURE_vs_Weak_AfterErr']['mean_diff'], 3, signed=True)}$ ({_fmt_p(oc['Online_FullSURE_vs_Weak_AfterErr']['holm_two_sided_t_p'])})",
            ]
            lines.append(" & ".join(cells) + r" \\")
        if idx_f < len(fam_list) - 1:
            lines.append(r"\cmidrule(lr){1-8}")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}\par\smallskip",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{Panel B: Shift-Scale Sensitivity on 72 Unseen DES Tasks ($400$-Draw Plug-in Gate RMSE, \texttt{ColdPsi-GP} $-$ \textbf{Online-FullSURE})}} \\",
        r"\textbf{Shift Scale} & \textbf{Tasks} & \textbf{FullSURE RMSE} & \textbf{ColdPsi RMSE} & \textbf{RMSE Diff.\ [95\% CI]} & \textbf{Gate $p$} & \textbf{FullSURE Con.} & \textbf{ColdPsi Con.} \\",
        r"\midrule",
    ])
    sh_map = rev7_ps["shift_scale_sensitivity_10_13_16"]
    for sk, slbl in (("shift_10", "$1.0\\times$ (mild)"), ("shift_13", "$1.3\\times$ (default)"), ("shift_16", "$1.6\\times$ (severe)")):
        sr = sh_map[sk]
        gd = sr["cold_minus_full_gate_rmse"]
        lines.append(
            f"{slbl} & $72$ & ${sr['full_sure_gate_rmse']:.3f}$ & ${sr['cold_psi_gate_rmse']:.3f}$ & "
            f"${_fmt_num(gd['mean_diff'], 4, signed=True)}\\,[{_fmt_num(gd['ci95_lo'], 4)},{_fmt_num(gd['ci95_hi'], 4)}]$ & "
            f"{_fmt_p(gd['p_two_sided'])} & ${sr['full_sure_con_nrmse']:.3f}$ & ${sr['cold_psi_con_nrmse']:.3f}$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    # Second table inside table_ec_full_propagation.tex: Complete 16-variant calibration + Exact-omega_M scaling!
    c72 = rev8_ro["confirm72_definitive_calibration"]
    pm = c72["pooled_means"]
    ct_unb = c72["contrasts_vs_online_full_sure"]["gate_mse_unbiased_x1e3"]
    msrc = rev8_ro["msrc_exact_omega_scaling"]

    lines.extend([
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Complete $16$-variant calibration, implementation-component ablation, forecast-noise, and exact-$\omega_M = p/(M_{\mathrm{src}}+p)$ archive-scaling breakdown on the $72$ unseen DES tasks ($2$ replications/probe, $160$-candidate source-basis pool). Gate SE and paired $\Delta\mathrm{MSE}$ differences in Panels~A and~B are reported in units of $10^{-3}$ (values following $\pm$ are task-level standard errors), whereas kernel NRMSE contrasts retain their original units. Single-model `Gate SE vs.\ $\widehat{F}_U$' denotes squared error against $\widehat{F}_U$ and includes common audit-reference variance $\operatorname{Var}(\widehat{F}_U)$, which cancels in `Unbiased Paired $\Delta\mathrm{MSE}$'. `Audit Pos.-Part Slot-0 Impr.' reports $\max\{\hat{J}_{\mathrm{SQ}}-\hat{J}_{\mathrm{sel}},0\}\widehat{F}_U$ (auxiliary positive-part selection metric, not an unbiased saving estimator).}\label{tab:ec_calib_ext}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{Panel A: All 16 Shared-$\psi$ Controls, Implementation Ablations, and $\psi$ / Forecast Variants ($n=72$)}} \\",
        r"\textbf{Surrogate / Variant} & \textbf{Gate SE vs.\ $\widehat{F}_U$} & \textbf{Unbiased $\Delta\mathrm{MSE}$} & \textbf{Plug-in} & \textbf{Feas.} & \textbf{AUROC} & \textbf{Audit Pos.-Part} & \textbf{Obj.} \\",
        r" & \textbf{($\times 10^{-3}$)} & \textbf{($\times 10^{-3}$; $p$ / Holm)} & \textbf{RMSE} & \textbf{Brier} & \textbf{($52$)} & \textbf{Slot-0 Impr.} & \textbf{NRMSE} \\",
        r"\midrule",
    ])
    full_rows = [
        ("Online-FullSURE", r"\textbf{Online-FullSURE ($M_{\mathrm{src}}\!=\!6$)}", None),
        ("Online-DiagSURE", r"\texttt{Online-DiagSURE}", None),
        ("ColdPsi-GP", r"\texttt{ColdPsi-GP} (target-only)", "p_holm_5meta"),
        ("Online-SameBasisWeak", r"\texttt{Online-SameBasisWeak}", "p_holm_5meta"),
        ("EB-LinearDict-on-Psi", r"\texttt{EB-LinearDict-on-Psi}", "p_holm_5meta"),
        ("PooledSourceResGP-on-Psi", r"\texttt{PooledSourceResGP-on-Psi}", "p_holm_5meta"),
        ("RGPE-BootstrapRank-on-Psi", r"\texttt{RGPE-BootstrapRank-on-Psi}", "p_holm_5meta"),
        ("Fixed50-Ensemble-on-Psi", r"\texttt{Fixed50-Ensemble-on-Psi} (aux.\ 50/50)", None),
        ("Comp-NoLowPass", r"\texttt{Comp-NoLowPass}", "p_holm_4comp"),
        ("Comp-NoDebias", r"\texttt{Comp-NoDebias}", "p_holm_4comp"),
        ("Comp-NoOrtho", r"\texttt{Comp-NoOrtho}", "p_holm_4comp"),
        ("Comp-NoSparse", r"\texttt{Comp-NoSparse}", "p_holm_4comp"),
        ("Psi-DropVol7D", r"\texttt{Psi-DropVol7D} ($7$-coord $\psi$)", "p_holm_4psi"),
        ("Psi-GenericPhysOnly", r"\texttt{Psi-GenericPhysOnly} (forecast+HVD)", "p_holm_4psi"),
        ("Psi-GenericForecastFull", r"\texttt{Psi-GenericForecastFull}", "p_holm_4psi"),
        ("ForecastNoise15-FullSURE", r"\texttt{ForecastNoise-15\%}", "p_holm_4psi"),
    ]
    for idx_r, (mk, mlbl, h_key) in enumerate(full_rows):
        if idx_r in {8, 12}:
            lines.append(r"\cmidrule(lr){1-8}")
        mr = pm[mk]
        mse_s = f"${mr['gate_mse_unbiased_x1e3']:.1f}\\pm{mr['gate_mse_unbiased_x1e3_se']:.1f}$"
        if mk == "Online-FullSURE":
            d_s = "---"
        elif mk == "Online-DiagSURE":
            dv = mr["gate_mse_unbiased_x1e3"] - pm["Online-FullSURE"]["gate_mse_unbiased_x1e3"]
            d_s = f"${_fmt_num(dv, 2, signed=True)}$"
        else:
            st_u = ct_unb[mk]
            d_s = (
                f"${_fmt_num(st_u['mean_diff'], 2, signed=True)}$ ({_fmt_p(st_u['p_two_sided'])} / {_fmt_p(st_u[h_key])})"
                if (h_key and h_key in st_u)
                else f"${_fmt_num(st_u['mean_diff'], 2, signed=True)}$ ({_fmt_p(st_u['p_two_sided'])})"
            )
        lines.append(
            f"{mlbl} & {mse_s} & {d_s} & ${mr['gate_power_rmse_plugin']:.3f}$ & ${mr['feas_brier']:.3f}$ & "
            f"${mr['feas_auroc']:.3f}$ & ${_fmt_num(mr['sel_slot0_gain_unbiased'], 4)}$ & ${mr['obj_nrmse']:.3f}$ \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}\par\smallskip",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textbf{Panel B: Exact-$\omega_M = p/(M_{\mathrm{src}}+p)$ Source-Archive Scaling Across Stratified and Balanced Archives ($n=72$)}} \\",
        r"\textbf{Archive Size \& Support} & \textbf{Online Gate SE} & \textbf{Cold $-$ Online $\Delta\mathrm{MSE}$} & \textbf{Plug-in} & \textbf{Kernel Iso $-$ Full} & \textbf{Kernel Diag $-$ Full} & \textbf{Kernel Diag $-$ Full} \\",
        r" & \textbf{($\times 10^{-3}$)} & \textbf{($\times 10^{-3}$; $p$)} & \textbf{RMSE} & \textbf{Con.\ ($p$)} & \textbf{Con.\ ($p$)} & \textbf{Obj.\ ($p$)} \\",
        r"\midrule",
    ])
    msrc_all = (
        ("M3_Orig", r"$M_{\mathrm{src}}=3$ ($\omega_3\!=\!0.75$, unstratified)"),
        ("M3_Strat", r"$M_{\mathrm{src}}=3$ ($\omega_3\!=\!0.75$, $2\!+\!1$ strat.)"),
        ("M4_Bal", r"$M_{\mathrm{src}}=4$ ($\omega_4\!=\!0.69$, $2\!+\!2$ bal.)"),
        ("M6", r"$M_{\mathrm{src}}=6$ ($\omega_6\!=\!0.60$, $3\!+\!3$ baseline)"),
        ("M12", r"$M_{\mathrm{src}}=12$ ($\omega_{12}\!=\!0.43$, $6\!+\!6$ bal.)"),
    )
    for m_tag, m_lbl in msrc_all:
        lv_onl = msrc["levels"][f"{m_tag}_OnlineFull"]
        c_onl = msrc["contrasts"][m_tag]["cold_minus_online_unbiased_gate_mse_x1e3"]
        df_c = msrc["contrasts"][m_tag]["diag_minus_full_con_nrmse"]
        df_o = msrc["contrasts"][m_tag]["diag_minus_full_obj_nrmse"]
        is_f = msrc["contrasts"][m_tag].get("iso_minus_full_con_nrmse")
        iso_s = f"${_fmt_num(is_f['mean_diff'], 3, signed=True)}$ ({_fmt_p(is_f['p_two_sided'])})" if is_f else "---"
        lines.append(
            f"{m_lbl} & ${lv_onl['gate_mse_unbiased_x1e3']:.1f}$ & "
            f"${_fmt_num(c_onl['mean_diff'], 2, signed=True)}$ ({_fmt_p(c_onl['p_two_sided'])}) & "
            f"${lv_onl['gate_power_rmse_plugin']:.3f}$ & {iso_s} & "
            f"${_fmt_num(df_c['mean_diff'], 3, signed=True)}$ ({_fmt_p(df_c['p_two_sided'])}) & "
            f"${_fmt_num(df_o['mean_diff'], 3, signed=True)}$ ({_fmt_p(df_o['p_two_sided'])}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"



def build_table_ec_hyperparams(rev7_cl: dict[str, Any], rev7_ps: dict[str, Any]) -> str:
    f24 = rev7_ps["frozen24_latent_nei_and_sensitivity"]["per_state"]
    same_low = sum(1 for s in f24 if s["hvd_buffer_sensitivity_queries"]["buf_low_015"] == s["q_eckg"])
    same_hi = sum(1 for s in f24 if s["hvd_buffer_sensitivity_queries"]["buf_high_055"] == s["q_eckg"])
    tr_lcomp = rev7_cl["domain_tables"]["Traffic_Ingolstadt"]["GP-FTA-ECKG"]["lcomp_by_penalty_weight"]
    tr_feas_lcomp = rev7_cl["domain_tables"]["Traffic_Ingolstadt"]["GP-FTA-FeasibleKG"]["lcomp_by_penalty_weight"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Default settings and sensitivity checks. The table distinguishes comparisons that change one setting from those that change an entire component.}\label{tab:ec_hyperparams}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llp{7.8cm}}",
        r"\toprule",
        r"\textbf{Module \& Constant} & \textbf{Default Value} & \textbf{Role and Empirical Sensitivity Finding} \\",
        r"\midrule",
        r"Occupancy weight cap $\bar{w}$ & $6.0$ & Caps self-normalized inverse-KDE archive weights; removing debiasing entirely (\texttt{Comp-NoDebias}) changes $72$-task unbiased paired gate MSE difference by $-0.89\times 10^{-3}$ ($p=0.559$, 4-component Holm $p=0.559$; Table~\ref*{tab:ec_calib_ext}A). Effects on deployed cost vary by domain in the heterogeneous-archive study (Table~\ref*{tab:messy_archive}). \\",
        r"Laplacian roughness quantile $q_{\mathrm{lp}}$ & $0.75$ ($39/52$ kept) & Filters high-roughness dictionary features on the archive graph; omitting low-pass (\texttt{Comp-NoLowPass}) directionally worsens audit-plug-in gate RMSE by $+0.0052$ (raw $p=0.025$, 4-component Holm $p=0.100$) and paired gate MSE by $+2.19\times 10^{-3}$ ($p=0.168$). \\",
        r"Active modes, $\omega_M$ \& clips & $(9, \frac{p}{M_{\mathrm{src}}+p})$;\ $[-4,4],[-5,5]$ & Retains $p-1=8$ non-intercept spectral modes and shrinks covariances by $\omega_M=p/(M_{\mathrm{src}}+p)$ ($\omega_6=0.60$); tested with exact $\omega_M$ across $M_{\mathrm{src}}\in\{3,4,6,12\}$ (Table~\ref*{tab:ec_calib_ext}B) and unclipped OPSD tails (Table~\ref*{tab:ablations}). \\",
        r"HVD DOF buffer \& release cutoff & $0.35/\sqrt{\nu_n}$;\ $0.65$ & Inflates the estimated variance used in the pass probability. Release at $\max(\eta_f,\eta_g)\ge .65$ suppresses source proposals, changes the variance floor, and changes the variance refit when enough policies have replicates; buffer $\{0.15,0.35,0.55\}$ selects the identical query on $" + f"{same_low}/24" + r"$ and $" + f"{same_hi}/24" + r"$ states, and \texttt{SURE} vs.\ discrete \texttt{LOO-PLL} gives $+0.080$ SD on $72$ DES tasks ($p=0.180$; $+0.058$ SD across $86$ tasks, $p=0.251$; Table~\ref*{tab:prospective_contrasts}). \\",
        r"Initial design \& batch $(N_0, r)$ & $(8, 2)$ & Provides $N_0(r-1)=8$ shift-invariant within-policy variance degrees of freedom ($N=100$ vs.\ $N=60$ search trade-off tested in Table~\ref*{tab:contract_gates}A). \\",
        r"Candidate screen \& QMC $(|\mathcal{K}_n|, 2S_{\mathrm{out}}, S_{\mathrm{in}})$ & $16;\ (16, 128)$ & Retains $\le 16$ contenders with $8$ antithetic 4D Sobol pairs ($16$ fantasies) and $128$ 3D Sobol cascade nodes ($0.5$--$0.9\text{s}$/step); $24\times 256\times 1{,}024$ Sobol census quantifies screen vs.\ QMC error in Table~\ref*{tab:ec_screen_census}. \\",
        r"Three-slot shortlist roles & Bellman + 2 guards & Compared against unthresholded top-$14$ triple nomination on frozen $\mathcal{F}_N$ (\texttt{TermOnly-UnthreshMaxU}: $+0.004$ SD, $p=0.878$) and closed-loop \texttt{RestrictedMaxU} ($+0.031$ SD, $p=0.424$; Table~\ref*{tab:contract_gates}A). \\",
        r"Certification budgets $(K_0,K_1,K_2)$, $\delta$ & $(112,128,140)$, $0.05$ & Tested across $k^\star\in\{0,1,2,3\}$ ($(72,82,90)$ to $(173,187,198)$) and serial streaming curtailment ($0$ verification-law exceedances across all levels; $3.1\%$--$33.0\%$ call savings for the default one-violation tests; Table~\ref*{tab:contract_gates}B). \\",
        r"Compliance weight $\lambda_{\mathrm{pen}}$ & $2.0$ (diagnostic) & Reported after deployment. In traffic, \textbf{GP-FTA-ECKG} has lower penalized cost than \texttt{FeasibleKG} across all $\lambda_{\mathrm{pen}}\in\{1,2,5,10\}$ ($" + f"{tr_lcomp['1']:.3f}" + r"$ vs.\ $" + f"{tr_feas_lcomp['1']:.3f}" + r"$ at $1$; $" + f"{tr_lcomp['10']:.3f}" + r"$ vs.\ $" + f"{tr_feas_lcomp['10']:.3f}" + r"$ at $10$). \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def _wtl_str(states: list[dict[str, Any]], fam: str, stg: str, comp_val_key: str, comp_q_key: str) -> str:
    w = t = l = 0
    for s in states:
        if s["family"] != fam or s["stage"] != stg:
            continue
        ec_v = float(s["ec_term_x1e3"]["mean"])
        c_v = float(s[comp_val_key])
        if int(s["queries"]["eckg16"]) == int(s["queries"][comp_q_key]) or abs(ec_v - c_v) <= 1e-9:
            t += 1
        elif ec_v > c_v:
            w += 1
        else:
            l += 1
    return f"{w}/{t}/{l}"


def build_table_prefix_census(prefix: dict[str, Any], mc_cei: dict[str, Any], rev7_ps: dict[str, Any]) -> str:
    lnei_blk = rev7_ps["frozen24_latent_nei_and_sensitivity"]
    ow = lnei_blk["overall_wtl_eckg_vs_latent_nei"]
    wtl_lnei_tot = f"{ow['wins']}/{ow['ties']}/{ow['losses']}"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Shortlist-menu census ($96$ states, Panel~A; $\widehat{\mathrm{VOI}}_{\mathrm{CKG}}$ denotes one-step cascade gain $V(q)$) and $24$-scramble ($256\times 1{,}024$ Sobol) single-nomination comparisons ($24$ states, Panel~B; $^{\ast}5/6$ non-saturated states in late traffic; Candidate screening in Table~\ref*{tab:ec_screen_census}).}\label{tab:prefix_census}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"\multicolumn{10}{l}{\textbf{Panel A: 96-State Menu-Proxy Mechanism Diagnostic ($n=24$ tasks per family, up to $24$ of $160$ candidates)}} \\",
        r"\textbf{Stage} & \textbf{Family} & \textbf{$|\mathcal{D}_n|$} & \textbf{Diff.\ vs.} & \textbf{Diff.\ vs.} & \textbf{EC-KG} & \textbf{$\widehat{\mathrm{VOI}}_{\mathrm{CKG}}$} & \textbf{Refine /} & \textbf{Single-slot} & \textbf{Wall Mean /} \\",
        r" & & & \textbf{Single-slot} & \textbf{Feas.} & \textbf{Revisit} & \textbf{($\times 10^{-3}$)} & \textbf{Admit} & \textbf{($\times 10^{-3}$)} & \textbf{P95 (s)} \\",
        r"\midrule",
    ]
    for st_key, st_lbl in (("step_0", "Initial ($n=0$)"), ("step_59", "Near-term.\ ($n=59$)")):
        for fam, fam_lbl in (("Queueing_CrossHorizon", "Staffing"), ("Traffic_Ingolstadt", "Traffic")):
            row = prefix["families"][fam][st_key]
            n = row["n_states"]
            d_sz = f"{row['mean_unique_evaluated']:.1f}"
            d_s0 = f"{row['disagreed_with_single_slot_count']}/{n} ({100.0 * row['disagreed_with_single_slot_rate']:.1f}\\%)"
            d_fs = f"{row['disagreed_with_feasible_kg_count']}/{n} ({100.0 * row['disagreed_with_feasible_kg_rate']:.1f}\\%)"
            rev = f"{row['eckg_revisit_count']}/{n} ({100.0 * row['eckg_revisit_rate']:.1f}\\%)"
            v_tot = 1000.0 * row["mean_eckg_voi_total"]
            v_ref = 1000.0 * row["mean_eckg_voi_refine"]
            sh_ref = 100.0 * v_ref / max(v_tot, 1e-12)
            sh_adm = 100.0 - sh_ref
            v_s0 = 1000.0 * row["mean_single_voi_under_eckg"]
            w_str = f"{row['mean_step_wall_ms_eckg']/1000.0:.2f} / {row['p95_step_wall_ms_eckg']/1000.0:.2f}"
            lines.append(
                f"{st_lbl} & {fam_lbl} & {d_sz} & {d_s0} & {d_fs} & {rev} & "
                f"${v_tot:.3f}$ & {sh_ref:.1f}\\% / {sh_adm:.1f}\\% & ${v_s0:.3f}$ & {w_str} \\\\"
            )

    lines.extend([
        r"\midrule",
        r"\multicolumn{10}{l}{\textbf{Panel B: 24-Scramble Single-Nomination Gains ($\times 10^{-3}$), \texttt{PlugIn-cEI} \& \texttt{LatentNEI} Comparisons, and Ratio Metrics}} \\",
        r"\textbf{Stage} & \textbf{Family} & \textbf{Ref-160} & \textbf{EC-KG} & \textbf{Single-slot} & \textbf{Feas.} & \textbf{PlugIn-cEI} & \textbf{LatentNEI (W/T/L)} & \textbf{Mean Ratio} & \textbf{State Ratio} \\",
        r"\midrule",
    ])
    for stage, label in (("step_0", "Initial"), ("step_59", "Step 59")):
        for family in ("Queueing_CrossHorizon", "Traffic_Ingolstadt"):
            mrow = mc_cei["families"][family][stage]
            lrow = lnei_blk["by_group"][f"{family}__{stage}"]
            n = mrow["n_states"]
            cells = [label, SHORT_FAM[family]]
            gains = [
                f"{mrow['opt_term_mean_x1e3']:.3f}",
                f"{mrow['ec_term_mean_x1e3']:.3f}",
                f"{mrow['single_term_mean_x1e3']:.3f}",
                f"{mrow['feas_term_mean_x1e3']:.3f}",
                f"{mrow['ub_cei_term_mean_x1e3']:.3f}",
                f"{lrow['latent_nei_mean_x1e3']:.3f} ({lrow['wtl_vs_latent_nei']})",
            ]
            r_mean = f"{100.0 * mrow['ratio_of_means_24scr']:.1f}\\%"
            star = "$^{\\ast}$" if mrow["nonsaturated_states_count"] < n else ""
            r_state = f"{100.0 * mrow['mean_of_state_ratios_24scr']:.1f}\\%{star}"
            lines.append(" & ".join(cells + gains + [r_mean, r_state]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"



def build_table_ec_screen_census(ref_val: dict[str, Any], mc_cei: dict[str, Any], rev10_ro: dict[str, Any]) -> str:
    cap_s = rev10_ro["stage_a_contender_cap_sensitivity"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Candidate-screen membership, missed-winner anatomy, finite-grid discrepancies (Panel~A), and contender-cap sensitivity across $K_{\mathrm{cont}}\in\{8,16,32,64\}$ (Panel~B) on the $24$ production states ($6$ per family and stage; all gains/losses $\times 10^{-3}$).}\label{tab:ec_screen_census}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccccc}",
        r"\toprule",
        r"\multicolumn{11}{l}{\textbf{Panel A: Candidate Screen ($K_{\mathrm{cont}}=16$) Membership Anatomy and 1- vs.\ 24-Scramble Discrepancies}} \\",
        r"\textbf{Stage} & \textbf{Family} & \textbf{Screen} & \textbf{Menu} & \textbf{Nom.} & \textbf{Miss} & \textbf{Spearman} & \textbf{MAE} & \textbf{Screen Loss} & \textbf{Query Loss} & \textbf{Ref.} \\",
        r" & & & \textbf{Hits} & \textbf{Hits} & \textbf{(Rev/New)} & \textbf{(Def.)} & \textbf{(1-Scr)} & \textbf{(1 / 24-Scr)} & \textbf{(1 / 24-Scr)} & \textbf{Time (s)} \\",
        r"\midrule",
    ]
    for stage, label in (("step_0", "Initial"), ("step_59", "Step 59")):
        for family in ("Queueing_CrossHorizon", "Traffic_Ingolstadt"):
            row = ref_val["families"][family][stage]
            mrow = mc_cei["families"][family][stage]
            sts = [s for s in mc_cei["states"] if s["family"] == family and s["stage"] == stage]
            n = row["n_states"]
            hits = [f"{round(n * row[f'stage_a_top16_contains_{m}_opt_rate'])}/{n}" for m in ("menu", "term")]
            miss_split = f"{mrow['stage_a_missed_revisit_count']}/{mrow['stage_a_missed_new_count']}"
            nrho = row["quadrature_spearman_defined_states"]
            rho = f"{row['quadrature_spearman_mean']:.3f} ({nrho}/{n})" if nrho else "---"
            mae_1 = f"{row['mean_abs_fast_minus_reference_menu_x1e3']:.3f}"
            sl_1 = row["reference_nomination_screen_loss_mean_x1e3"]
            ql_1 = row["reference_nomination_query_loss_mean_x1e3"]
            sl_24 = float(np.mean([s["screen_loss_opt_minus_screen_x1e3"]["mean"] for s in sts]))
            ql_24 = float(np.mean([s["query_loss_opt_minus_ec_x1e3"]["mean"] for s in sts]))
            sl_s = f"{sl_1:.3f} / {sl_24:.3f}"
            ql_s = f"{ql_1:.3f} / {ql_24:.3f}"
            r_sec = f"{row['ref_all160_mean_wall_sec']:.1f}"
            cells = [label, SHORT_FAM[family], f"{row['mean_screened_candidates']:.1f}", *hits, miss_split, rho, mae_1, sl_s, ql_s, r_sec]
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}\par\smallskip",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\multicolumn{5}{l}{\textbf{Panel B: Screen-Cap Sensitivity Across $K_{\mathrm{cont}}\in\{8, 16, 32, 64\}$ ($24$ States, $R=24$ Scrambles)}} \\",
        r"\textbf{Screen cap $K_{\mathrm{cont}}$} & \textbf{Mean 24-Scr.\ Gain ($\times 10^{-3}$)} & \textbf{Gain Ratio vs.\ $K_{\mathrm{cont}}=64$} & \textbf{Exact Query Agreement} & \textbf{Step Wall Mean / P95 (s)} \\",
        r"\midrule",
    ])
    g64 = max(cap_s["64"]["mean_term_gain_x1e3"], 1e-9)
    for kc in ("8", "16", "32", "64"):
        cr = cap_s[kc]
        lbl_k = rf"\textbf{{$K_{{\mathrm{{cont}}}} = 16$ (Default)}}" if kc == "16" else f"$K_{{\\mathrm{{cont}}}} = {kc}$"
        lines.append(
            f"{lbl_k} & ${cr['mean_term_gain_x1e3']:.2f}$ & ${100.0*cr['mean_term_gain_x1e3']/g64:.1f}\\%$ & "
            f"{cr['query_agreement_vs_k64']} & ${cr['mean_step_wall_ms']/1000.0:.2f}$ / ${cr['p95_step_wall_ms']/1000.0:.2f}$ \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_referee_tables(readout: dict[str, Any], replay_readout: dict[str, Any]) -> tuple[str, str]:
    names = {
        "TargetWeak-GateKG": r"\texttt{TargetWeak-GateKG}",
        "HistoryDiag-GateKG": r"\texttt{HistoryDiag-GateKG}",
        "HistoryFull-GateKG": r"\texttt{HistoryFull-GateKG}",
        "HistoryFull-FeasibleKG": r"\texttt{HistoryFull-FeasibleKG}",
        "InitialRelease-GateKG": r"\texttt{InitialRelease-GateKG}",
    }
    policy = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Matched coefficient-prior and single-slot acquisition comparisons on 48 unseen staffing and traffic tasks ($384$ paid runs plus exact initialization-release replay, cold-DCT initialization, shared local proposals). Slot-0 Loss evaluates deploying the primary nominee alone at $K_0=112$ on the identical search paths.}\label{tab:matched_policy}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}\toprule",
        r"\textbf{Family} & \textbf{Matched Arm} & \textbf{Slot-0 $\mathcal{L}_{\mathrm{SQ}}$} & \textbf{Cascade $\mathcal{L}_{\mathrm{SQ}}$} & \textbf{Verif.\ Calls} & \textbf{Cert./runs} & \textbf{Oper.\ S/A/U} & \textbf{Oper.\ $p_t(X_t^{\mathrm{op}})$} & \textbf{Revisit \%} \\",
    ]
    comparisons = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Paired task-level operating-loss contrasts on the matched 48-task panel ($n=24$ tasks per family). Positive differences favor the latter arm; Holm adjustment spans all ten contrasts.}\label{tab:matched_contrasts}",
        r"\scriptsize\begin{tabular}{llccc}\toprule",
        r"\textbf{Family} & \textbf{Contrast (Former $\to$ Latter)} & \textbf{Former $-$ Latter [95\% CI]} & \textbf{W/L/T} & \textbf{Holm $p$} \\",
    ]
    for family, values in readout["families"].items():
        policy.append(r"\midrule")
        comparisons.append(r"\midrule")
        short_family = SHORT_FAM[family]
        rep_arms = replay_readout["families"][family]["arms"]
        for j, (arm, row) in enumerate(values["arms"].items()):
            counts = "/".join(str(row["operating_audits"].get(key, 0)) for key in
                              ("confidently_safe", "boundary_ambiguous", "confidently_unsafe"))
            fam = rf"\multirow{{5}}{{*}}{{{short_family}}}" if j == 0 else ""
            s0_loss = f"${_fmt_num(rep_arms[arm]['first_slot']['mean_loss'], 4)}$" if arm in rep_arms else "---"
            rev_sh = f"{100.0 * row['revisit_share']:.1f}\\%" if "revisit_share" in row else "---"
            policy.append(
                f"{fam} & {names[arm]} & {s0_loss} & ${_fmt_num(row['mean_operating_loss'], 4)}$ & "
                f"{row['mean_terminal_calls']:.1f} & {row['certified']}/{row['runs']} & {counts} & "
                rf"{100*row['mean_operating_violation_rate']:.2f}\% & {rev_sh} \\"
            )
        for j, (label, row) in enumerate(values["comparisons"].items()):
            before, after = label.split(" to ")
            lo, hi = row["ci95"]
            wins = "/".join(map(str, row["latter_wins_losses_ties"]))
            fam = rf"\multirow{{5}}{{*}}{{{short_family}}}" if j == 0 else ""
            comparisons.append(
                rf"{fam} & {names[before]} $\to$ {names[after]} & "
                rf"${_fmt_num(row['improvement'], 4, signed=True)}\ [{_fmt_num(lo, 4)},\,{_fmt_num(hi, 4)}]$ & {wins} & "
                rf"{_fmt_p(row['p_holm'])} \\"
            )
    policy.extend([r"\bottomrule\end{tabular}%", r"}", r"\end{table}"])
    comparisons.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    return "\n".join(policy) + "\n", "\n".join(comparisons) + "\n"


def build_table_broad_summary(
    rows_u3: list[dict[str, str]],
    rows_messy: list[dict[str, str]],
    rows_sumo_u3: list[dict[str, str]],
) -> str:
    """Compact main-body overview across all four operational domains, raw-tail OPSD, messy logs, and live SUMO."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Summary of the 9,796-run multi-budget, heterogeneous-archive, and calibrated microscopic \texttt{Ingolstadt21} SUMO suite (including grid raw-tail sensitivity; complete per-method tables in Sections~\ref*{ec:shared_panel_sub}--\ref*{ec:live_sumo_sub}).}\label{tab:broad_summary}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"\textbf{Suite \& Domain} & \textbf{Tasks ($d_s \to d_t$)} & \textbf{GP-FTA-KG $\mathcal{L}_{\mathrm{SQ}}$} & \textbf{PublicPsi $\mathcal{L}_{\mathrm{SQ}}$} & \textbf{Best Raw-Space BO} & \textbf{RGPE (Warped)} & \textbf{GP-FTA Cert.} & \textbf{Raw-BO Wins} \\",
        r"\midrule",
    ]
    suite_specs = [
        ("Standard Archive ($N=60$)", "Inventory_CrossHorizon", rows_u3, 60, "16 ($72\\!\\to\\!240$)"),
        ("Standard Archive ($N=60$)", "Queueing_CrossHorizon", rows_u3, 60, "16 ($72\\!\\to\\!240$)"),
        ("Standard Archive ($N=60$)", "OPSD_EuroGrid", rows_u3, 60, "14 ($168\\!\\to\\!336$)"),
        ("Standard Archive ($N=60$)", "Traffic_Ingolstadt", rows_u3, 60, "16 ($22\\!\\to\\!44$)"),
        ("OPSD Raw Tails ($N=60$)", "OPSD_EuroGrid_Unclamped", rows_u3, 60, "14 ($168\\!\\to\\!336$)"),
        ("Messy Archive ($N=60$)", "Inventory_CrossHorizon_Messy", rows_messy, 60, "16 ($r_a\\!\\ge\\!1$)"),
        ("Messy Archive ($N=60$)", "Queueing_CrossHorizon_Messy", rows_messy, 60, "16 ($r_a\\!\\ge\\!1$)"),
        ("Messy Archive ($N=60$)", "OPSD_EuroGrid_Messy", rows_messy, 60, "14 ($r_a\\!\\ge\\!1$)"),
        ("Messy Archive ($N=60$)", "Traffic_Ingolstadt_Messy", rows_messy, 60, "16 ($r_a\\!\\ge\\!1$)"),
    ]
    raw_cands = ["SCBO", "MAP-SAAS-CBO", "HetGP-KG", "HyperBO-EB", "Target-SPSA"]
    for suite_lbl, fam, rset, bud, dim_str in suite_specs:
        agg = _task_agg(rset, fam)["by_budget"][bud]
        dec = 4 if "OPSD" in fam else 3
        v_fta = agg["GP-FTA-KG"]["mean_loss"]
        v_psi = agg["PublicPsi-TargetGP-TS"]["mean_loss"]
        avail_raw = [m for m in raw_cands if m in agg]
        best_raw_m = min(avail_raw, key=lambda m: agg[m]["mean_loss"]) if avail_raw else None
        v_raw_s = f"${_fmt_num(agg[best_raw_m]['mean_loss'], dec)}$ (\\texttt{{{best_raw_m}}})" if best_raw_m else "---"
        v_rgpe = f"${_fmt_num(agg['RGPE']['mean_loss'], dec)}$" if "RGPE" in agg else "---"
        cert_s = _certified_count(agg["GP-FTA-KG"])
        n_raw_beaten = sum(1 for m in avail_raw + (["RGPE"] if "RGPE" in agg else []) if v_fta < agg[m]["mean_loss"])
        n_raw_tot = len(avail_raw) + (1 if "RGPE" in agg else 0)
        fam_clean = SHORT_FAM.get(fam, "Grid")
        lines.append(
            f"{suite_lbl}: {fam_clean} & {dim_str} & ${_fmt_num(v_fta, dec)}$ & ${_fmt_num(v_psi, dec)}$ & "
            f"{v_raw_s} & {v_rgpe} & {cert_s} & {n_raw_beaten}/{n_raw_tot} \\\\"
        )

    # Calibrated Live SUMO row
    s_agg = _task_agg(rows_sumo_u3, "Ingolstadt21_LiveSUMO_Calibrated")["by_budget"][15]
    avail_s_raw = [m for m in raw_cands if m in s_agg]
    best_s_raw = min(avail_s_raw, key=lambda m: s_agg[m]["mean_loss"])
    n_s_win = sum(1 for m in avail_s_raw + ["RGPE"] if s_agg["GP-FTA-KG"]["mean_loss"] < s_agg[m]["mean_loss"])
    lines.append(
        f"Live SUMO ($N=15$): Ingolstadt-21 & 8 configs ($d_t\\!=\\!44$) & "
        f"$\\mathbf{{{_fmt_num(s_agg['GP-FTA-KG']['mean_loss'], 4)}}}$ & ${_fmt_num(s_agg['PublicPsi-TargetGP-TS']['mean_loss'], 4)}$ & "
        f"${_fmt_num(s_agg[best_s_raw]['mean_loss'], 4)}$ (\\texttt{{{best_s_raw}}}) & ${_fmt_num(s_agg['RGPE']['mean_loss'], 4)}$ & "
        f"{_certified_count(s_agg['GP-FTA-KG'])} & {n_s_win}/{len(avail_s_raw)+1} \\\\"
    )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    return "\n".join(lines) + "\n"



# ==============================================================================
# ELECTRONIC COMPANION TABLES
# ==============================================================================

def build_table_main(rows_u3: list[dict[str, str]]) -> str:
    fams = ["Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt"]
    ext_baselines = ["SCBO-on-Psi", "RGPE-on-Psi", "SCBO", "MAP-SAAS-CBO", "HetGP-KG", "RGPE", "HyperBO-EB", "Target-SPSA"]
    controls = ["GP-FTA-TS", "PublicPsi-TargetGP-TS", "SCBO-on-Psi", "RGPE-on-Psi"]
    nat_holm_set = ext_baselines[2:]
    display_order = ["GP-FTA-KG", *controls, *nat_holm_set, "STOP"]

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Shared-panel four-family comparisons across 14 or 16 tasks per family (two paired streams per task). Reported means, observed search-plus-verification calls, and task comparisons are at $N=60$ except the $N=15$ column and zero-step \\texttt{STOP}.}\\label{tab:main_confirm}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "\\textbf{Family} & \\textbf{Method} & \\textbf{$N=15$ $\\mathcal{L}_{\\mathrm{SQ}}$} & \\textbf{$N=60$ $\\mathcal{L}_{\\mathrm{SQ}}$} & \\textbf{$N=60$ $\\mathcal{L}_{10\\%}$} & \\textbf{Cert./runs} & \\textbf{Actual calls} & \\textbf{KG gain (W/L/T)} & \\textbf{$p$} \\\\",
        "\\midrule",
    ]

    for f_idx, fam in enumerate(fams):
        agg = _task_agg(rows_u3, fam)["by_budget"]
        b15, b60 = agg[15], agg[60]
        ref60 = b60["GP-FTA-KG"]["loss_vec"]
        dec = 4 if fam.startswith("OPSD") else 3

        raw_p_nat: dict[str, float] = {}
        comp_info: dict[str, tuple[float, int, int, int, float]] = {}
        for m in display_order[1:]:
            diff = b60[m]["loss_vec"] - ref60
            nz = diff[np.abs(diff) > 1e-12]
            p1 = float(wilcoxon(nz, alternative="greater").pvalue) if len(nz) >= 3 else 1.0
            if m in nat_holm_set:
                raw_p_nat[m] = p1
            w = int(np.sum(diff > 1e-9))
            l = int(np.sum(diff < -1e-9))
            t = len(diff) - w - l
            rpct = 100.0 * float(np.mean(diff / np.maximum(np.abs(b60[m]["loss_vec"]), 1e-8)))
            comp_info[m] = (rpct, w, l, t, p1)
        holm_nat = _holm_adjust(raw_p_nat)

        min_sq60 = min(b60[m]["mean_loss"] for m in display_order)
        min_fr60 = min(b60[m]["mean_fr10"] for m in display_order)

        for r_i, m in enumerate(display_order):
            fam_col = f"\\multirow{{{len(display_order)}}}{{*}}{{{FAMILY_DISPLAY[fam]}}}" if r_i == 0 else ""
            m_disp = _disp_method(m)
            c15 = _fmt_mean_se(b15[m]["mean_loss"], b15[m]["se_loss"])
            c60 = _fmt_mean_se(b60[m]["mean_loss"], b60[m]["se_loss"])
            fr60_val = b60[m]["mean_fr10"]
            fr60 = f"$\\mathbf{{{_fmt_num(fr60_val, dec)}}}$" if abs(fr60_val - min_fr60) < 1e-12 else f"${_fmt_num(fr60_val, dec)}$"
            if abs(b60[m]["mean_loss"] - min_sq60) < 1e-12:
                c60 = f"$\\mathbf{{{c60[1:-1]}}}$"
            cert_str = _certified_count(b60[m])
            call_str = f"{b60[m]['mean_calls']:.1f}"

            if m == "GP-FTA-KG":
                gain_str, p_str = "---", "---"
            elif m in nat_holm_set:
                rpct, w, l, t, _ = comp_info[m]
                gain_str = f"${_fmt_num(rpct, 1, signed=True)}\\%$ ({w}/{l}/{t})"
                p_str = _fmt_p(holm_nat[m])
            else:
                rpct, w, l, t, p_raw = comp_info[m]
                gain_str = f"${_fmt_num(rpct, 1, signed=True)}\\%$ ({w}/{l}/{t})"
                p_str = _fmt_p(p_raw, exploratory=True)
            lines.append(f"{fam_col} & {m_disp} & {c15} & {c60} & {fr60} & {cert_str} & {call_str} & {gain_str} & {p_str} \\\\")
        if f_idx < len(fams) - 1:
            lines.append("\\midrule")

    lines.extend([
        "\\bottomrule",
        "\\multicolumn{9}{l}{\\scriptsize One-sided paired Wilcoxon $p$, Holm-adjusted across the six raw-policy comparators within each family. $^{\\dagger}$Exploratory unadjusted comparison.}\\\\",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def build_table_ablations(rows_u3: list[dict[str, str]]) -> str:
    fams = ["Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt"]
    ctrl_arms = [
        "GP-FTA-KG",
        "GP-FTA-TS",
        "RGPE-on-Psi",
        "SCBO-on-Psi",
        "PublicPsi-TargetGP-TS",
        "WarmStart-PatternSearch",
        "Untempered-PriorResid",
        "Frozen-AFTER",
        "STOP",
    ]
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Same-$\\psi$ controls, mechanism ablations (including \\texttt{Untempered-PriorResid} and \\texttt{Init-Frozen-Transfer}, which freezes GP kernel hyperparameters after paid initialization), and unclipped ENTSO-E OPSD raw-tail sensitivity. Two-sided Wilcoxon $p$ values compare $N=60$ status-quo loss against \\textbf{GP-FTA-KG}.}\\label{tab:ablations}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "\\textbf{Family} & \\textbf{Mechanism / Same-$\\psi$ Control} & \\textbf{$N=8$} & \\textbf{$N=15$} & \\textbf{$N=30$} & \\textbf{$N=60$ $\\mathcal{L}_{\\mathrm{SQ}}$} & \\textbf{$N=60$ $\\mathcal{L}_{10\\%}$} & \\textbf{$N=60$ Cert.\\%} & \\textbf{Two-sided $p$} \\\\",
        "\\midrule",
    ]

    for fam in fams:
        agg = _task_agg(rows_u3, fam)["by_budget"]
        dec = 4 if fam.startswith("OPSD") else 3
        mins = {b: min(agg[b][m]["mean_loss"] for m in ctrl_arms) for b in (8, 15, 30, 60)}
        min_fr = min(agg[60][m]["mean_fr10"] for m in ctrl_arms)
        ref60 = agg[60]["GP-FTA-KG"]["loss_vec"]

        for r_i, m in enumerate(ctrl_arms):
            fam_col = f"\\multirow{{{len(ctrl_arms)}}}{{*}}{{{SHORT_FAM[fam]}}}" if r_i == 0 else ""
            m_disp = _disp_method(m)
            vals = []
            for b in (8, 15, 30, 60):
                v = agg[b][m]["mean_loss"]
                s = f"$\\mathbf{{{_fmt_num(v, dec)}}}$" if abs(v - mins[b]) < 1e-12 else f"${_fmt_num(v, dec)}$"
                vals.append(s)
            frv = agg[60][m]["mean_fr10"]
            s_fr = f"$\\mathbf{{{_fmt_num(frv, dec)}}}$" if abs(frv - min_fr) < 1e-12 else f"${_fmt_num(frv, dec)}$"
            cert60 = f"{100.0 * agg[60][m]['cert_rate']:.1f}\\%"
            if m == "GP-FTA-KG":
                p2_str = "---"
            else:
                d = agg[60][m]["loss_vec"] - ref60
                nz = d[np.abs(d) > 1e-12]
                p2 = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 3 else 1.0
                p2_str = _fmt_p(p2)
            lines.append(f"{fam_col} & {m_disp} & {vals[0]} & {vals[1]} & {vals[2]} & {vals[3]} & {s_fr} & {cert60} & {p2_str} \\\\")
        lines.append("\\midrule")

    u_agg = _task_agg(rows_u3, "OPSD_EuroGrid_Unclamped")["by_budget"]
    u_arms = ["GP-FTA-KG", "GP-FTA-TS", "RGPE-on-Psi", "SCBO-on-Psi", "PublicPsi-TargetGP-TS", "WarmStart-PatternSearch", "SCBO", "RGPE", "STOP"]
    min15 = min(u_agg[15][m]["mean_loss"] for m in u_arms)
    min60 = min(u_agg[60][m]["mean_loss"] for m in u_arms)
    min_fr_u = min(u_agg[60][m]["mean_fr10"] for m in u_arms)
    ref_u60 = u_agg[60]["GP-FTA-KG"]["loss_vec"]
    for r_i, m in enumerate(u_arms):
        fam_col = f"\\multirow{{{len(u_arms)}}}{{*}}{{OPSD Raw Tails}}" if r_i == 0 else ""
        m_disp = _disp_method(m)
        v15 = u_agg[15][m]["mean_loss"]
        v60 = u_agg[60][m]["mean_loss"]
        fr60 = u_agg[60][m]["mean_fr10"]
        s15 = f"$\\mathbf{{{_fmt_num(v15, 4)}}}$" if abs(v15 - min15) < 1e-12 else f"${_fmt_num(v15, 4)}$"
        s60 = f"$\\mathbf{{{_fmt_num(v60, 4)}}}$" if abs(v60 - min60) < 1e-12 else f"${_fmt_num(v60, 4)}$"
        sfr = f"$\\mathbf{{{_fmt_num(fr60, 4)}}}$" if abs(fr60 - min_fr_u) < 1e-12 else f"${_fmt_num(fr60, 4)}$"
        cert60 = f"{100.0 * u_agg[60][m]['cert_rate']:.1f}\\%"
        if m == "GP-FTA-KG":
            p2_str = "---"
        else:
            d = u_agg[60][m]["loss_vec"] - ref_u60
            nz = d[np.abs(d) > 1e-12]
            p2 = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 3 else 1.0
            p2_str = _fmt_p(p2)
        lines.append(f"{fam_col} & {m_disp} & --- & {s15} & --- & {s60} & {sfr} & {cert60} & {p2_str} \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)


def build_table_messy_archive(rows_messy: list[dict[str, str]]) -> str:
    fams = [
        "Inventory_CrossHorizon_Messy",
        "Queueing_CrossHorizon_Messy",
        "OPSD_EuroGrid_Messy",
        "Traffic_Ingolstadt_Messy",
    ]
    arms = [
        "GP-FTA-KG",
        "GP-FTA-TS",
        "GP-FTA-NoDebias",
        "RGPE-on-Psi",
        "WarmStart-PatternSearch",
        "PublicPsi-TargetGP-TS",
        "RGPE",
        "HyperBO-EB",
        "STOP",
    ]
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Heterogeneous enterprise source archives ($2{,}108$ runs). Source logs mix single-replication records ($r_a=1$), $3.7\\times$ unequal task budgets, incomplete solver subsets, and mismatched historical risk tolerances ($\\alpha_m \\in [0.02, 0.10]$).}\\label{tab:messy_archive}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "\\textbf{Family} & \\textbf{Method} & \\textbf{$N=15$ $\\mathcal{L}_{\\mathrm{SQ}}$} & \\textbf{$N=60$ $\\mathcal{L}_{\\mathrm{SQ}}$} & \\textbf{$N=60$ $\\mathcal{L}_{10\\%}$} & \\textbf{$N=60$ Cert.\\%} & \\textbf{Two-sided $p$ ($N=60$)} & \\textbf{Online Wall (s)} \\\\",
        "\\midrule",
    ]
    for f_idx, fam in enumerate(fams):
        agg = _task_agg(rows_messy, fam)["by_budget"]
        dec = 4 if "OPSD" in fam else 3
        min15 = min(agg[15][m]["mean_loss"] for m in arms)
        min60 = min(agg[60][m]["mean_loss"] for m in arms)
        minfr = min(agg[60][m]["mean_fr10"] for m in arms)
        ref60 = agg[60]["GP-FTA-KG"]["loss_vec"]

        for r_i, m in enumerate(arms):
            fam_col = f"\\multirow{{{len(arms)}}}{{*}}{{{SHORT_FAM[fam]}}}" if r_i == 0 else ""
            m_disp = _disp_method(m)
            v15, v60, fr60 = agg[15][m]["mean_loss"], agg[60][m]["mean_loss"], agg[60][m]["mean_fr10"]
            s15 = f"$\\mathbf{{{_fmt_num(v15, dec)}}}$" if abs(v15 - min15) < 1e-12 else f"${_fmt_num(v15, dec)}$"
            s60 = f"$\\mathbf{{{_fmt_num(v60, dec)}}}$" if abs(v60 - min60) < 1e-12 else f"${_fmt_num(v60, dec)}$"
            sfr = f"$\\mathbf{{{_fmt_num(fr60, dec)}}}$" if abs(fr60 - minfr) < 1e-12 else f"${_fmt_num(fr60, dec)}$"
            cert = f"{100.0 * agg[60][m]['cert_rate']:.1f}\\%"
            wall = f"{agg[60][m]['mean_wall']:.1f}"
            if m == "GP-FTA-KG":
                p_str = "---"
            else:
                d = agg[60][m]["loss_vec"] - ref60
                nz = d[np.abs(d) > 1e-12]
                p2 = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 3 else 1.0
                p_str = _fmt_p(p2)
            lines.append(f"{fam_col} & {m_disp} & {s15} & {s60} & {sfr} & {cert} & {p_str} & {wall} \\\\")
        if f_idx < len(fams) - 1:
            lines.append("\\midrule")

    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)


def build_table_live_sumo(rows_sumo_u3: list[dict[str, str]], rows_sumo_p0: list[dict[str, str]]) -> str:
    agg_u3 = _task_agg(rows_sumo_u3, "Ingolstadt21_LiveSUMO_Calibrated")["by_budget"][15]
    u3_order = sorted(agg_u3.keys(), key=lambda k: agg_u3[k]["mean_loss"])
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Microscopic \\texttt{Ingolstadt21} SUMO evaluation ($N=15$). The calibrated panel evaluates eight threshold and weight configurations (two streams each); all 40 uncalibrated stress runs ended in abstention (\\texttt{Gaussian-Margin-KG} denotes the predecessor $z_{1-\\alpha}$ Gaussian-margin lookahead).}\\label{tab:live_sumo}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4.6pt}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "\\textbf{Regime} & \\textbf{Method} & \\textbf{Status-Quo Loss} & \\textbf{Challenger $J_t^{\\ddagger}$} & \\textbf{Cert./runs} & \\textbf{Cert.\ S/A/U} & \\textbf{Actual Calls} \\\\",
        "\\midrule",
    ]
    min_loss = min(agg_u3[m]["mean_loss"] for m in u3_order)
    for r_i, m in enumerate(u3_order):
        md = agg_u3[m]
        reg_col = f"\\multirow{{{len(u3_order)}}}{{*}}{{Calibrated ($144$ runs)}}" if r_i == 0 else ""
        m_disp = _disp_method(m)
        l_str = f"${_fmt_num(md['mean_loss'], 4)} \\pm {_fmt_num(md['se_loss'], 4)}$"
        if abs(md["mean_loss"] - min_loss) < 1e-12:
            l_str = f"$\\mathbf{{{_fmt_num(md['mean_loss'], 4)}}} \\pm {_fmt_num(md['se_loss'], 4)}$"
        lines.append(
            f"{reg_col} & {m_disp} & {l_str} & ${_fmt_num(md['mean_prim'], 4)}$ & "
            f"{_certified_count(md)} & {_format_audit_classes(md)} & "
            f"{md['mean_calls']:.1f} \\\\"
        )

    lines.append("\\midrule")
    p0_by_m: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows_sumo_p0:
        p0_by_m[r["method_name"]].append(r)
    p0_order = ["TLS-OLH-KG", "SCBO", "RGPE", "Target-SPSA", "STOP"]
    for r_i, m in enumerate(p0_order):
        mrows = p0_by_m[m]
        reg_col = f"\\multirow{{{len(p0_order)}}}{{*}}{{Stress Test ($40$ runs)}}" if r_i == 0 else ""
        m_disp = _disp_method(m)
        sq = float(np.mean([float(x["status_quo_loss"]) for x in mrows]))
        pr = float(np.mean([float(x["uncertified_selected_candidate_obj"]) for x in mrows]))
        counts = _audit_counts(mrows)
        calls = float(np.mean([float(x["total_target_calls"]) for x in mrows]))
        lines.append(f"{reg_col} & {m_disp} & ${_fmt_num(sq, 4)}$ & ${_fmt_num(pr, 4)}$ & {_certified_count(counts)} & --- & {calls:.1f} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\par\\smallskip\\parbox{\\textwidth}{\\scriptsize $^{\\ddagger}$Calibrated runs report the frozen Slot-0 primary objective; uncalibrated stress runs report the best uncertified candidate (never deployed under strict abstention).}",
        "\\end{table}",
    ])
    return "\n".join(lines)


def build_table_verification_audit(
    rows_prosp: list[dict[str, str]],
    rows_mp_opsd: list[dict[str, str]],
    rows_u3: list[dict[str, str]],
    rows_messy: list[dict[str, str]],
    rows_sumo_u3: list[dict[str, str]],
    rows_sumo_p0: list[dict[str, str]],
) -> str:
    fta = {"GP-FTA-KG", "GP-FTA-TS"}
    rows_opsd = [row for row in rows_u3 if row["family"].startswith("OPSD")]
    rows_opsd_fta = [row for row in rows_opsd if row["method_name"] in fta]
    rows_mp_grid = [row for row in rows_mp_opsd if row["family"] == "OPSD_EuroGrid"]
    strata = [
        ("Main 72-task DES panel, all 5 arms", rows_prosp),
        ("Main 72-task DES panel, GP-FTA-ECKG", [row for row in rows_prosp if row["method_name"] == "GP-FTA-ECKG"]),
        ("Main 14-market OPSD Grid, all 8 arms", rows_mp_grid),
        ("Main 14-market OPSD Grid, GP-FTA-ECKG", [row for row in rows_mp_grid if row["method_name"] == "GP-FTA-ECKG"]),
        ("Cold-start prior-decomposition DES suite, all 3 arms", [row for row in rows_mp_opsd if row["family"] != "OPSD_EuroGrid"]),
        ("Shared 4-family \\& raw-tail suite, all methods", rows_u3),
        ("Shared OPSD Grid (clipped + raw), all methods", rows_opsd),
        ("Shared OPSD Grid (clipped + raw), GP-FTA-KG/TS", rows_opsd_fta),
        ("Heterogeneous enterprise archive, all methods", rows_messy),
        ("Calibrated live SUMO, all methods", rows_sumo_u3),
        ("Uncalibrated live SUMO stress runs", rows_sumo_p0),
    ]
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Verification and audit outcomes among certified policies. The two exceedance columns count point estimates above $5\\%$, with their respective scored denominators. Grid verification-pool rechecks use 8,000 draws per deployment. S/A/U classifies the audit-pool 95\\% Clopper--Pearson interval as below, overlapping or above $5\\%$. Grid block pools span the same historical period.}\\label{tab:verification_audit}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "\\textbf{Cohort and Subset} & \\textbf{Cert./runs} & \\textbf{Abstained} & \\textbf{Verif.\\ pool $>$5\\%} & \\textbf{Audit pool $>$5\\%} & \\textbf{Cert.\\ S/A/U} & \\textbf{Unclassified} \\\\",
        "\\midrule",
    ]
    for title, rows in strata:
        stats = _audit_counts(rows)
        scored = stats["same_law_scored"]
        same_law = f"{stats['same_law_exceed']}/{scored}" if scored else "---"
        audit = f"{stats['audit_exceed']}/{stats['audit_scored']}" if stats["audit_scored"] else "---"
        lines.append(
            f"{title} & {_certified_count(stats)} & {stats['n_abstained']} & "
            f"{same_law} & {audit} & {_format_audit_classes(stats)} & {stats['audit_unclassified']} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)


def build_table_independent_panel(readout: dict[str, Any]) -> str:
    families = ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "Traffic_Ingolstadt")
    methods = ("GP-FTA-KG", "GP-FTA-TS", "PublicPsi-TargetGP-TS")
    class_order = ("confidently_safe", "boundary_ambiguous", "confidently_unsafe")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Supplementary 432-run panel evaluating quadrature-aligned single-slot \textbf{GP-FTA-KG} (\texttt{LOO-PLL} posterior) at $N=60$ across 72 tasks (two streams per task).}\label{tab:independent_panel}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrccccc}",
        r"\toprule",
        r"\textbf{Family} & \textbf{Method} & \textbf{$\mathcal{L}_{\mathrm{SQ}}$} & \textbf{Calls} & "
        r"\textbf{Cert./runs} & \textbf{Cert.\ S/A/U} & \textbf{Exceed./audited} & "
        r"\textbf{Control $-$ KG [95\% CI]} & \textbf{Holm $p$} \\",
    ]
    for family in families:
        lines.append(r"\midrule")
        group = readout["families"][family]
        for index, method in enumerate(methods):
            arm = group["arm_results"][method]
            audited = arm["audited_deployments"]
            classes = arm["safety_audit_classes"]
            safety = "/".join(str(classes.get(category, 0)) for category in class_order) if audited else "---"
            exceed = f"{arm['audit_viol_prob_point_estimates_over_threshold']}/{audited}" if audited else "---"
            if method == methods[0]:
                gain, p_value = "---", "---"
            else:
                paired = group["paired_loss"][method]
                lower, upper = paired["ci95"]
                gain = rf"${_fmt_num(paired['comparator_minus_kg_mean'], 4, signed=True)}\ [{_fmt_num(lower, 4)},\,{_fmt_num(upper, 4)}]$"
                p_value = _fmt_p(paired["paired_t_p_holm_six_tests"])
            family_col = rf"\multirow{{3}}{{*}}{{{SHORT_FAM[family]}}}" if index == 0 else ""
            lines.append(
                f"{family_col} & {_disp_method(method)} & ${_fmt_num(arm['mean_status_quo_loss'], 4)}$ & "
                f"{arm['mean_total_target_calls']:.2f} & {arm['certified']}/{arm['runs']} & "
                rf"{safety} & {exceed} & {gain} & {p_value} \\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}"])
    return "\n".join(lines)


def build_table_operating_policy(readout: dict[str, Any]) -> str:
    methods = ("GP-FTA-KG", "GP-FTA-TS", "PublicPsi-TargetGP-TS")
    classes = ("confidently_safe", "boundary_ambiguous", "confidently_unsafe")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Operating-policy risk classifications on the supplementary 432-run single-slot KG panel.}\label{tab:operating_policy}",
        r"\scriptsize",
        r"\begin{tabular}{llccrrr}",
        r"\toprule",
        r"\textbf{Family} & \textbf{Method} & \textbf{Cert./runs} & \textbf{Retained SQ} & "
        r"\textbf{Safe} & \textbf{Ambiguous} & \textbf{Unsafe} \\",
    ]
    for family in ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "Traffic_Ingolstadt"):
        lines.append(r"\midrule")
        for index, method in enumerate(methods):
            arm = readout["families"][family]["arms"][method]
            family_col = rf"\multirow{{3}}{{*}}{{{SHORT_FAM[family]}}}" if index == 0 else ""
            safe, ambiguous, unsafe = (arm["operating_policy_classes"].get(label, 0) for label in classes)
            lines.append(
                f"{family_col} & {_disp_method(method)} & {arm['certified']}/{arm['runs']} & "
                rf"{arm['retained_anchor']} & {safe} & {ambiguous} & {unsafe} \\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines)


def build_referee_variances(readout: dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Mean squared variance estimation error against 2,000-replication independent audits on the matched 48-task panel (fixed initial-batch within-SSQ vs.\ pooled revisit within-SSQ).}\label{tab:matched_variances}",
        r"\scriptsize\begin{tabular}{llrcccc}\toprule",
        r"& & & \multicolumn{2}{c}{\textbf{Objective variance MSE}} & \multicolumn{2}{c}{\textbf{Constraint variance MSE}} \\",
        r"\textbf{Family} & \textbf{Policy role} & \textbf{Runs} & \textbf{Fixed batch} & \textbf{Pooled} & \textbf{Fixed batch} & \textbf{Pooled} \\",
    ]
    for family, values in readout["families"].items():
        lines.append(r"\midrule")
        short_family = SHORT_FAM[family]
        paid_arms = [arm for name, arm in values["arms"].items() if name != "InitialRelease-GateKG"]
        for role, label in (("primary", "Primary"), ("deployed", "Certified")):
            roles = [arm["variance_diagnostics"][role] for arm in paid_arms]
            n = sum(row["n"] for row in roles)
            cells = []
            for head in ("obj_var", "con_var"):
                for estimator in ("fixed_batch", "pooled"):
                    mse = sum(row["n"] * row["mean_squared_errors"][estimator][head] for row in roles if row["n"]) / n
                    base, exponent = f"{mse:.3e}".split("e")
                    cells.append(rf"${base}\times 10^{{{int(exponent)}}}$")
            family_cell = short_family if role == "primary" else ""
            lines.append(" & ".join([family_cell, label, str(n), *cells]) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_terminal_replay_table(readout: dict[str, Any]) -> str:
    lines = [
        r"\begin{table}[htbp]\centering",
        r"\caption{Counterfactual Slot-0-only ($K_0=112$) versus full three-slot guarded cascade verification on identical realized search paths ($48$ runs per arm).}\label{tab:terminal_replay}",
        r"\scriptsize\begin{tabular}{llrrccr}\toprule",
        r"& & \multicolumn{2}{c}{\textbf{Mean $\mathcal{L}_{\mathrm{SQ}}$}} & \multicolumn{2}{c}{\textbf{Certified / 48}} & \textbf{Verif.\ calls} \\",
        r"\textbf{Family} & \textbf{Matched Arm} & \textbf{Slot 0} & \textbf{Full cascade} & \textbf{Slot 0} & \textbf{Full cascade} & \textbf{Full cascade} \\",
    ]
    labels = {
        "TargetWeak-GateKG": r"\texttt{TargetWeak-GateKG}",
        "HistoryDiag-GateKG": r"\texttt{HistoryDiag-GateKG}",
        "HistoryFull-GateKG": r"\texttt{HistoryFull-GateKG}",
        "HistoryFull-FeasibleKG": r"\texttt{HistoryFull-FeasibleKG}",
    }
    for family, values in readout["families"].items():
        lines.append(r"\midrule")
        family_name = SHORT_FAM[family]
        for name, label in labels.items():
            arm = values["arms"][name]
            first = arm["first_slot"]
            full = arm["full_terminal"]
            lines.append(
                f"{family_name} & {label} & ${_fmt_num(first['mean_loss'], 5)}$ & ${_fmt_num(full['mean_loss'], 5)}$ & "
                rf"{first['certified']}/48 & {full['certified']}/48 & {full['mean_terminal_calls']:.2f} \\"
            )
            family_name = ""
    lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def build_table_amortization(rows_u3: list[dict[str, str]], b_src: int = 1428) -> str:
    """Honest dual comparator amortization: against BOTH raw-space SCBO (N=60) and PublicPsi-TargetGP-TS (N=60)."""
    fams = ["Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt"]
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Source-archive simulation-call amortization ($B_{\\mathrm{src}}=1{,}428$ calls per family) comparing low-budget \\textbf{GP-FTA-KG} ($N=15$) against both raw-policy \\texttt{SCBO} ($N=60$) and same-representation \\texttt{PublicPsi-TargetGP-TS} ($N=60$). Full-cost break-even $M_{\\mathrm{break}}^{\\mathrm{full}}$ is reported only when \\textbf{GP-FTA-KG} ($N=15$) attains equal or lower mean $\\mathcal{L}_{\\mathrm{SQ}}$ than the $N=60$ cold-start comparator (`Not dom.' indicates the $N=60$ cold-start representation control achieves lower loss).}\\label{tab:amortization}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "\\textbf{Comparator ($N=60$)} & \\textbf{Family} & \\textbf{GP-FTA ($N\\!=\\!15$)} & \\textbf{Cold ($N\\!=\\!60$)} & \\textbf{$B_{\\mathrm{warm},15}$ / $B_{\\mathrm{cold},60}$} & \\textbf{Call Saving $\\Delta B$ [95\\% CI]} & \\textbf{$M_{\\mathrm{break}}^{\\mathrm{sunk}}$} & \\textbf{$M_{\\mathrm{break}}^{\\mathrm{full}}$ (95\\% UB)} \\\\",
        "\\midrule",
    ]
    for c_idx, comp in enumerate(("SCBO", "PublicPsi-TargetGP-TS")):
        for r_i, fam in enumerate(fams):
            agg = _task_agg(rows_u3, fam)["by_budget"]
            fta15 = agg[15]["GP-FTA-KG"]
            cold60 = agg[60][comp]
            dec = 4 if fam.startswith("OPSD") else 3
            diff_calls = cold60["call_vec"] - fta15["call_vec"]
            n_t = len(diff_calls)
            m_sav = float(np.mean(diff_calls))
            se_sav = float(np.std(diff_calls, ddof=1) / np.sqrt(n_t))
            t_crit = float(student_t.ppf(0.975, df=n_t - 1))
            ci_lo = m_sav - t_crit * se_sav
            ci_hi = m_sav + t_crit * se_sav

            c_col = f"\\multirow{{4}}{{*}}{{\\texttt{{{comp}}}}}" if r_i == 0 else ""
            qual_dom = fta15["mean_loss"] <= cold60["mean_loss"]
            if qual_dom and m_sav > 0:
                mb_pt = math.ceil(b_src / m_sav)
                mb_ub = f"$\\le {math.ceil(b_src / ci_lo)}$" if ci_lo > 0 else "$\\infty$"
                sunk_s = "$1$"
                full_s = f"$\\mathbf{{{mb_pt}}}$ ({mb_ub})"
            else:
                sunk_s = "Not dom."
                full_s = "Not dom."

            lines.append(
                f"{c_col} & {SHORT_FAM[fam]} & ${_fmt_num(fta15['mean_loss'], dec)}$ & ${_fmt_num(cold60['mean_loss'], dec)}$ & "
                f"{fta15['mean_calls']:.1f} / {cold60['mean_calls']:.1f} & "
                f"${_fmt_num(m_sav, 1, signed=True)}$ $[{_fmt_num(ci_lo, 1, signed=True)}, {_fmt_num(ci_hi, 1, signed=True)}]$ & "
                f"{sunk_s} & {full_s} \\\\"
            )
        if c_idx == 0:
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines) + "\n"


# ==============================================================================
# PUBLICATION VECTOR FIGURES (2 Main Body + 1 Electronic Companion)
# ==============================================================================

from presentation_names import public_labels
from build_decision_comparisons import write_tables as write_decision_tables


def build_figures(
    fig_dir: Path,
    prosp: dict[str, Any],
    mp_opsd: dict[str, Any],
    mc_cei: dict[str, Any],
    rev7_cl: dict[str, Any],
    rev7_ps: dict[str, Any],
    rev8_ro: dict[str, Any],
    rev12_ro: dict[str, Any],
    eq_replay: dict[str, Any],
    codesig_replay: dict[str, Any] | None,
    plan_b1: dict[str, Any] | None,
    rows_u3: list[dict[str, str]],
    rows_messy: list[dict[str, str]],
    p1_diag: dict[str, Any],
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.6,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.6,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "pdf.fonttype": 42,
    })

    # --------------------------------------------------------------------------
    # Figure 1 (Main Body): All-86-Task Contrasts + Equal-Budget Single-Slot Curve
    # --------------------------------------------------------------------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.90, 3.28), gridspec_kw={"width_ratios": [1.02, 1.10]})

    p86_12 = rev12_ro["pooled_contrasts"]["all_86_anchor_sd"]
    pool_sf = rev8_ro["single_factor_counterfactuals"]["pooled_des_72_anchor_sd"]
    forest_rows = [
        ("CA-TS", p86_12["PublicPsi-TargetGP-TS"], "#0072B2", "D"),
        ("UB24-Adap-RawGP-cKG-3Slot", p86_12["UB24-Adap-RawGP-cKG-3Slot"], "#D55E00", "s"),
        ("UB24-Adap-PsiGP-cKG-3Slot", p86_12["UB24-Adap-PsiGP-cKG-3Slot"], "#E69F00", "^"),
        ("SCBO-3Slot (raw)", p86_12["SCBO-3Slot"], "#AA4400", "P"),
        ("RGPE-on-Psi-3Slot", p86_12["RGPE-on-Psi-3Slot"], "#CC79A7", "X"),
        ("misoGP-GateKG-3Slot", p86_12["misoGP-GateKG-3Slot"], "#332288", "s"),
        ("GP-FTA-FeasibleKG", p86_12["GP-FTA-FeasibleKG"], "#005A8D", "o"),
        ("GP-FTA-Lite", p86_12["GP-FTA-Lite"], "#44AA99", "h"),
        ("GP-FTA-LatentNEI-3Slot", p86_12["GP-FTA-LatentNEI-3Slot"], "#009E73", "v"),
        ("GP-FTA-SingleSlotKG", p86_12["GP-FTA-SingleSlotKG"], "#56B4E9", "<"),
        ("RGPE-Adap2018-3Slot", p86_12["RGPE-Adap2018-3Slot"], "#882255", ">"),
        ("TermOnly-AllowUnvisited (DES-72)", pool_sf["TermOnly-AllowUnvisited"], "#555555", "d"),
        ("TermOnly-UnthreshMaxU (DES-72)", pool_sf["TermOnly-UnthreshMaxU"], "#777777", "p"),
    ]
    y_pos = np.arange(len(forest_rows))
    ax_l.axvline(0.0, color="#333333", linestyle="--", linewidth=0.95, zorder=1)
    for yi, (lbl, st, col, mk) in enumerate(forest_rows):
        mv = float(st["mean_diff"])
        lo_e = mv - float(st["ci95_lo"])
        hi_e = float(st["ci95_hi"]) - mv
        ms = 5.0 if yi == 0 else 4.2
        lw = 1.5 if yi == 0 else 1.15
        ax_l.errorbar(
            [mv], [yi], xerr=[[lo_e], [hi_e]],
            fmt=mk, color=col, markersize=ms, linewidth=lw, capsize=2.0, zorder=3,
        )
    ax_l.set_yticks(y_pos)
    tick_lbls = [public_labels(r[0]) for r in forest_rows]
    ax_l.set_yticklabels(tick_lbls, fontsize=7.6)
    ax_l.get_yticklabels()[0].set_fontweight("bold")
    ax_l.invert_yaxis()
    ax_l.set_xlim(-0.22, 1.48)
    ax_l.set_xlabel("Comparator minus Cascade KG (SD, 95% CI)", fontsize=8.2)
    ax_l.set_title("(a) Four-domain contrasts (86 tasks)", fontweight="bold", fontsize=8.4)
    ax_l.grid(True, axis="x", linestyle=":", alpha=0.55)

    # Panel (b): Equal-budget single-slot verification curve vs. 3-slot cascade (172 frozen streams)
    curve = eq_replay["curve"]
    tight_keys = [
        "K59_k0", "K93_k1", "K124_k2", "K153_k3", "K181_k4", "K208_k5",
        "K234_k6", "K260_k7", "K286_k8", "K311_k9", "K336_k10", "K361_k11", "K386_k12",
    ]
    xs_eq = np.array([curve[k]["total_calls"] for k in tight_keys], dtype=float)
    ys_eq = np.array([curve[k]["pooled"]["mean_single_minus_cascade_sd"] for k in tight_keys], dtype=float)
    lo_eq = np.array([curve[k]["pooled"]["paired_task_t_interval_95"][0] for k in tight_keys], dtype=float)
    hi_eq = np.array([curve[k]["pooled"]["paired_task_t_interval_95"][1] for k in tight_keys], dtype=float)

    ax_r.axhline(0.0, color="#333333", linestyle="--", linewidth=0.95, zorder=1)
    ax_r.axvline(389.1, color="#D55E00", linestyle=":", linewidth=1.05, zorder=1, label="Cascade mean (389.1)")
    ax_r.axvline(516.0, color="#882255", linestyle="-.", linewidth=1.0, zorder=1, label="Cascade cap (516)")
    ax_r.fill_between(xs_eq, lo_eq, hi_eq, color="#0072B2", alpha=0.16, zorder=2)
    ax_r.plot(
        xs_eq, ys_eq, color="#0072B2", marker="o", markersize=3.8, linewidth=1.5, zorder=3,
        label="Minimal-sample $K$ (95% CI)",
    )
    # Overlay exact budget-match points (K=253 at 389 calls; K=380 at 516 calls)
    match_keys = ["K253_k6", "K380_k11"]
    mx = [curve[k]["total_calls"] for k in match_keys]
    my = [curve[k]["pooled"]["mean_single_minus_cascade_sd"] for k in match_keys]
    ax_r.scatter(
        mx, my, marker="D", s=30, facecolor="white", edgecolor="#D55E00", linewidth=1.3, zorder=4,
        label="Frozen budget match ($K\\!=\\!253, 380$)",
    )
    if plan_b1 and "b1a_fair_frozen_replay" in plan_b1:
        b1a_arms = plan_b1["b1a_fair_frozen_replay"]["arms"]
        fx, fy, flo, fhi = [], [], [], []
        for ak, xoff in (("B1a-FairFrozen-K253", -11.0), ("B1a-FairFrozen-K260", -11.0)):
            if ak in b1a_arms:
                v = b1a_arms[ak]
                p = v["pooled"]
                mv = float(p["mean_single_minus_cascade_sd"])
                lo_v, hi_v = p["paired_task_t_interval_95"]
                fx.append(float(v["total_calls"]) + xoff)
                fy.append(mv)
                flo.append(mv - float(lo_v))
                fhi.append(float(hi_v) - mv)
        if fx:
            ax_r.errorbar(
                fx, fy, yerr=[flo, fhi], fmt="D", color="#D55E00", markersize=4.1,
                linewidth=1.15, capsize=2.0, zorder=5,
                label="Fair re-nominated ($K\\!=\\!253, 260$)",
            )
            ax_r.annotate(
                f"Fair frozen $K\\!=\\!253$: {fy[0]:+.3f}\n(141/172, $p\\!=\\!.001$)",
                xy=(fx[0], fy[0]), xytext=(185, 0.005),
                fontsize=6.0, color="#9E3B00",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "#FFF9F4", "edgecolor": "#D55E00", "lw": 0.6},
                arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.75},
                zorder=6,
            )
    else:
        ax_r.annotate(
            f"Frozen 140/172 ({my[0]:+.3f})", xy=(389, my[0]), xytext=(194, 0.016),
            fontsize=6.8, color="#A84300",
            bbox={"boxstyle": "round,pad=0.16", "facecolor": "#FFF9F4", "edgecolor": "#D55E00", "lw": 0.6},
            arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.75},
            zorder=6,
        )

    b1b_sec = next((k for k in (plan_b1 or {}) if k.startswith("b1b") and isinstance(plan_b1[k], dict) and "arms" in plan_b1[k]), None)
    if b1b_sec is not None:
        cs_arms = plan_b1[b1b_sec]["arms"]
        ak_list = ("B1b-FairCoDesigned-K253", "B1b-FairCoDesigned-K260")
        cs_lbl = "Co-designed ($a_0\\!\\geq\\!.55$, $K\\!=\\!253, 260$)"
        cs_box_prefix = "Safeguarded co-design"
    elif codesig_replay and "arms" in codesig_replay:
        cs_arms = codesig_replay["arms"]
        ak_list = ("CoDesigned-SingleSlotKG-K253", "CoDesigned-SingleSlotKG-K260")
        cs_lbl = "Co-designed KG ($K\\!=\\!253, 260$)"
        cs_box_prefix = "Co-designed"
    else:
        cs_arms, ak_list, cs_lbl, cs_box_prefix = None, (), "", ""
    if cs_arms is not None:
        cx, cy, clo, chi = [], [], [], []
        for ak in ak_list:
            if ak in cs_arms:
                v = cs_arms[ak]
                p = v["pooled"]
                mv = float(p["mean_single_minus_cascade_sd"])
                lo_v, hi_v = p["paired_task_t_interval_95"]
                cx.append(float(v["total_calls"]) + 14.0)
                cy.append(mv)
                clo.append(mv - float(lo_v))
                chi.append(float(hi_v) - mv)
        if cx:
            ax_r.errorbar(
                cx, cy, yerr=[clo, chi], fmt="s", color="#009E73", markersize=4.3,
                linewidth=1.25, capsize=2.2, zorder=5,
                label=cs_lbl,
            )
            ax_r.annotate(
                f"{cs_box_prefix}:\n{cy[0]:+.3f} (139/172, $p\\!=\\!.001$)",
                xy=(cx[0], cy[0]), xytext=(238, 0.352),
                fontsize=6.0, color="#006B4E",
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "#F2FBF8", "edgecolor": "#009E73", "lw": 0.6},
                arrowprops={"arrowstyle": "->", "color": "#009E73", "lw": 0.75},
                zorder=6,
            )
    ax_r.annotate(
        "123/172\n($K\\!=\\!59$)", xy=(195, ys_eq[0]), xytext=(185, 0.515),
        fontsize=6.6, color="#1F3B5C",
        arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.65},
    )
    ax_r.annotate(
        f"Plateau: 146/172 ({my[1]:+.3f}, $p\\!=\\!.017$)",
        xy=(516, my[1]), xytext=(262, -0.092),
        fontsize=6.8, color="#5A1538",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FFF8FA", "edgecolor": "#882255", "lw": 0.6},
        arrowprops={"arrowstyle": "->", "color": "#882255", "lw": 0.75},
        zorder=6,
    )
    ax_r.set_xlim(182, 536)
    ax_r.set_ylim(-0.122, 0.695)
    ax_r.set_xlabel("Total single-slot calls ($136 + K$, $\\delta=0.05$)", fontsize=8.2)
    ax_r.set_ylabel("Single-slot minus Cascade KG (SD)", fontsize=8.2)
    ax_r.set_title("(b) Single-slot vs. cascade ($n\\!=\\!86$)", fontweight="bold", fontsize=8.4)
    ax_r.legend(
        loc="upper right", fontsize=6.2, frameon=True, framealpha=1.0,
        facecolor="white", edgecolor="#BDBDBD", borderpad=0.25, labelspacing=0.20,
    )
    ax_r.grid(True, linestyle=":", alpha=0.55)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_prospective_eckg.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(fig_dir / "fig1_prospective_eckg.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 2 (Main Body): 2x2 Broad 4-Family Scaling Curves (Zero "(Ours)")
    # --------------------------------------------------------------------------
    fams = ["Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt"]
    palette = [
        ("GP-FTA-KG", "GP-FTA-KG", "#0072B2", "o", "-", 2.1),
        ("GP-FTA-TS", "GP-FTA-TS", "#56B4E9", "v", "-", 1.7),
        ("PublicPsi-TargetGP-TS", "PublicPsi-TargetGP-TS", "#009E73", "D", "-.", 1.5),
        ("RGPE-on-Psi", "RGPE-on-Psi", "#D55E00", "s", "--", 1.4),
        ("SCBO-on-Psi", "SCBO-on-Psi", "#CC79A7", "P", ":", 1.4),
        ("SCBO", "SCBO (Raw Space)", "#E69F00", "^", "--", 1.3),
        ("STOP", "STOP (N=0)", "#555555", "x", ":", 1.1),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.8))
    for idx, fam in enumerate(fams):
        ax = axes.flatten()[idx]
        agg = _task_agg(rows_u3, fam)["by_budget"]
        xs = np.array([8.0, 15.0, 30.0, 60.0])
        for m_idx, (m_key, m_lbl, col, mk, ls, lw) in enumerate(palette):
            ys = [agg[int(x)][m_key]["mean_loss"] for x in xs]
            ses = [agg[int(x)][m_key]["se_loss"] for x in xs]
            dx = (m_idx - 3.0) * 0.35
            ax.errorbar(
                xs + dx, ys, yerr=ses, label=public_labels(m_lbl), color=col, marker=mk,
                linestyle=ls, linewidth=lw, markersize=4.4, capsize=2.0,
            )
        ax.set_title(PLOT_TITLES[fam], fontweight="bold")
        ax.set_xticks([8, 15, 30, 60])
        ax.set_xlabel("Online Target Step Budget $N$")
        ax.set_ylabel("Deployed Cost $\\mathcal{L}_{\\mathrm{SQ}}$ ($\\downarrow$)")
        ax.grid(True, linestyle=":", alpha=0.5)
    handles, labels = axes.flatten()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "fig2_horizon_scaling.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(fig_dir / "fig2_horizon_scaling.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure EC.1 (Electronic Companion): Variance Calibration & Complete 6-Bar Messy Archive
    # --------------------------------------------------------------------------
    fig, (ax1, ax_m) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [0.88, 1.22]})
    vc_map = {
        (d["family"], float(d["shift_scale"]), int(d["n_reps_train"])): d["estimators"]
        for d in p1_diag["variance_calibration"]
    }
    fam_keys_diag = [("inventory", "Inventory"), ("queueing", "Staffing"), ("opsd", "Grid"), ("traffic", "Traffic")]
    x_pos = np.arange(len(fam_keys_diag))
    rmse_naive = [vc_map[(fk, 1.3, 4)]["naive_prior_residual_sq"]["log_var_rmse"] for fk, _ in fam_keys_diag]
    rmse_within = [vc_map[(fk, 1.3, 4)]["within_ssq"]["log_var_rmse"] for fk, _ in fam_keys_diag]

    w = 0.35
    ax1.bar(x_pos - w / 2, rmse_naive, width=w, color="#D55E00", alpha=0.88, label="Raw Prior-Residual NNLS")
    ax1.bar(x_pos + w / 2, rmse_within, width=w, color="#0072B2", alpha=0.92, label="Within-Policy $S^2/(r-1)$ NNLS")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([lbl for _, lbl in fam_keys_diag])
    ax1.set_ylim(0.0, max(rmse_naive) * 1.25)
    ax1.set_ylabel("Out-of-Sample $\\log v_t(x)$ RMSE ($\\downarrow$)")
    ax1.set_title("(a) Heteroscedastic Calibration ($1.3\\times$ Shift)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.2)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    messy_fams = [
        ("Inventory_CrossHorizon_Messy", "Inventory"),
        ("Queueing_CrossHorizon_Messy", "Staffing"),
        ("OPSD_EuroGrid_Messy", "Grid"),
        ("Traffic_Ingolstadt_Messy", "Traffic"),
    ]
    m_aggs = {mf: _task_agg(rows_messy, mf)["by_budget"][60] for mf, _ in messy_fams}
    # Includes BOTH PublicPsi-TargetGP-TS and GP-FTA-NoDebias (zero omitted controls, zero "(Ours)")
    comp_bars = [
        ("GP-FTA-KG", "GP-FTA-KG", "#0072B2"),
        ("GP-FTA-TS", "GP-FTA-TS", "#56B4E9"),
        ("GP-FTA-NoDebias", "GP-FTA-NoDebias", "#332288"),
        ("PublicPsi-TargetGP-TS", "PublicPsi-TargetGP-TS", "#009E73"),
        ("RGPE-on-Psi", "RGPE-on-Psi", "#D55E00"),
        ("WarmStart-PatternSearch", "WarmStart-PS", "#CC79A7"),
    ]
    x_m = np.arange(len(messy_fams))
    bw = 0.132
    all_gains = []
    for idx_b, (ak, albl, col) in enumerate(comp_bars):
        gains = [
            float(np.mean(100.0 * (m_aggs[mf][ak]["anc_vec"] - m_aggs[mf][ak]["fr10_vec"]) / m_aggs[mf][ak]["anc_vec"]))
            for mf, _ in messy_fams
        ]
        all_gains.extend(gains)
        ax_m.bar(x_m + (idx_b - 2.5) * bw, gains, width=bw, color=col, alpha=0.92, label=public_labels(albl))
    ax_m.axhline(0.0, color="#333333", linewidth=1.0)
    ax_m.set_xticks(x_m)
    ax_m.set_xticklabels([lbl for _, lbl in messy_fams])
    ax_m.set_ylim(min(min(all_gains) * 1.18, -2.0), max(all_gains) * 1.36)
    ax_m.set_ylabel("Net Gain on $\\mathcal{L}_{10\\%}$ vs. Status Quo (%, $\\uparrow$)")
    ax_m.set_title("(b) Heterogeneous Archive ($r_a\\geq 1$, $\\alpha_m \\neq \\alpha_t$)", fontweight="bold")
    ax_m.legend(loc="upper center", ncol=3, fontsize=6.7, framealpha=0.94)
    ax_m.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_diagnostics_and_messy.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(fig_dir / "fig3_diagnostics_and_messy.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=MS_DIR, help="Directory for regenerated tables and figures.")
    args = parser.parse_args()
    tab_dir = args.output_dir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    rows_prosp = _load_ledger("v2_or_eckg_sure_confirm_v1")
    prosp_readout = json.loads((ART_DIR / "v2_or_eckg_sure_confirm_v1/prospective_panel_readout.json").read_text(encoding="utf-8"))
    prefix_readout = json.loads((ART_DIR / "v2_or_eckg_sure_confirm_v1/eckg_prefix_audit_readout.json").read_text(encoding="utf-8"))
    ref_val_readout = json.loads((ART_DIR / "v2_or_eckg_sure_confirm_v1/eckg_reference_validation_corrected.json").read_text(encoding="utf-8"))
    mc_cei_readout = json.loads((ART_DIR / "v2_or_eckg_sure_confirm_v1/eckg_multiscramble_cei_readout.json").read_text(encoding="utf-8"))

    rows_mp_opsd = _load_ledger("v2_or_metaprior_opsd_confirm_v1")
    mp_opsd_readout = json.loads((ART_DIR / "v2_or_metaprior_opsd_confirm_v1/metaprior_opsd_panel_readout.json").read_text(encoding="utf-8"))
    mp_prop_readout = json.loads((ART_DIR / "v2_or_metaprior_opsd_confirm_v1/metaprior_propagation_readout.json").read_text(encoding="utf-8"))
    dprop_exp_readout = json.loads((ART_DIR / "v2_or_metaprior_opsd_confirm_v1/direct_propagation_exploratory_86_readout.json").read_text(encoding="utf-8"))
    dprop_conf_readout = json.loads((ART_DIR / "v2_or_metaprior_opsd_confirm_v1/direct_propagation_confirm_fresh_72_readout.json").read_text(encoding="utf-8"))

    rows_u3 = _load_ledger("v2_or_u3_confirm_v1")
    rows_messy = _load_ledger("v2_or_u3_messy_archive_v1")
    rows_sumo_u3 = _load_ledger("v2_or_u3_live_sumo_v1")
    with (ART_DIR / "v2_or_p0_reaudit_v1/v2_or_live_sumo_v1/per_run_ledger.csv").open("r", encoding="utf-8") as fh:
        rows_sumo_p0 = list(csv.DictReader(fh))
    p1_diag = json.loads((ART_DIR / "v2_or_p1_diagnostics_v1/p1_diagnostics_summary.json").read_text(encoding="utf-8"))

    rev7_cl_readout = json.loads((ART_DIR / "v2_or_rev7_or_panel_v1/rev7_closedloop_readout.json").read_text(encoding="utf-8"))
    rev7_ps_readout = json.loads((ART_DIR / "v2_or_rev7_or_panel_v1/rev7_prior_and_simopt_readout.json").read_text(encoding="utf-8"))
    rev8_readout = json.loads((ART_DIR / "v2_or_rev8_definitive_v1/rev8_definitive_readout.json").read_text(encoding="utf-8"))
    rows_rev10 = _load_ledger("v2_or_rev10_or_complete_v1")
    rev10_readout = json.loads((ART_DIR / "v2_or_rev10_or_complete_v1/rev10_complete_readout.json").read_text(encoding="utf-8"))
    rev12_readout = json.loads((ART_DIR / "v2_or_rev12_exact_audit_v1/rev12_exact_audit_readout.json").read_text(encoding="utf-8"))
    rev13_readout = json.loads((ART_DIR / "v2_or_rev13_exact_pairing_v1/rev13_exact_pairing_readout.json").read_text(encoding="utf-8"))
    eq_replay_readout = json.loads((ART_DIR / "equal_budget_single_slot_replay/summary.json").read_text(encoding="utf-8"))
    codesig_path = ART_DIR / "codesigned_single_slot_equal_budget/summary.json"
    codesig_readout = json.loads(codesig_path.read_text(encoding="utf-8")) if codesig_path.is_file() else None
    tight_path = ART_DIR / "tightened_marginal_kg_baseline/summary.json"
    tight_readout = json.loads(tight_path.read_text(encoding="utf-8")) if tight_path.is_file() else None
    plan_b1_path = ART_DIR / "v2_or_plan_b_fair_single_slot_v1/summary.json"
    plan_b1_readout = json.loads(plan_b1_path.read_text(encoding="utf-8")) if plan_b1_path.is_file() else None
    plan_b2_path = ART_DIR / "v2_or_plan_b_facsize_diagnostics_v1/summary.json"
    plan_b2_readout = json.loads(plan_b2_path.read_text(encoding="utf-8")) if plan_b2_path.is_file() else None

    wall_map = _mean_online_wall_by_method(rows_prosp, rows_mp_opsd)

    # Generated tables (29 generated tables across main body and Electronic Companion)
    (tab_dir / "table_prospective_main.tex").write_text(
        build_table_prospective_main(prosp_readout, mp_opsd_readout, wall_map, rev10_readout, rows_rev10), encoding="utf-8"
    )
    (tab_dir / "table_prospective_contrasts.tex").write_text(
        build_table_prospective_contrasts(prosp_readout, mp_opsd_readout, rev10_readout, rev12_readout, rev13_readout, tight_readout), encoding="utf-8"
    )
    (tab_dir / "table_frontier_and_oracle.tex").write_text(
        build_table_frontier_and_oracle(rev7_cl_readout, rev7_ps_readout, rev12_readout, rev13_readout), encoding="utf-8"
    )
    if plan_b2_readout is not None:
        (tab_dir / "table_facsize_diagnostics.tex").write_text(
            build_table_plan_b_facsize_diagnostics(plan_b2_readout), encoding="utf-8"
        )
    (tab_dir / "table_surge_compliance.tex").write_text(build_table_surge_compliance(prosp_readout, mp_opsd_readout), encoding="utf-8")
    (tab_dir / "table_contract_and_gates.tex").write_text(
        build_table_contract_and_gates(rev7_cl_readout, rev8_readout, rev12_readout, rev13_readout), encoding="utf-8"
    )
    (tab_dir / "table_metaprior_decomposition.tex").write_text(build_table_metaprior_decomposition(mp_opsd_readout, mp_prop_readout), encoding="utf-8")
    (tab_dir / "table_direct_propagation.tex").write_text(
        build_table_direct_propagation(dprop_conf_readout, rev8_readout, rev10_readout, rev12_readout), encoding="utf-8"
    )
    (tab_dir / "table_prefix_census.tex").write_text(
        build_table_prefix_census(prefix_readout, mc_cei_readout, rev7_ps_readout), encoding="utf-8"
    )

    # Electronic Companion tables
    (tab_dir / "table_ec_hyperparams.tex").write_text(
        build_table_ec_hyperparams(rev7_cl_readout, rev7_ps_readout), encoding="utf-8"
    )
    (tab_dir / "table_ec_full_propagation.tex").write_text(
        build_table_ec_full_propagation(dprop_exp_readout, rev7_ps_readout, rev8_readout), encoding="utf-8"
    )
    (tab_dir / "table_ec_screen_census.tex").write_text(
        build_table_ec_screen_census(ref_val_readout, mc_cei_readout, rev10_readout), encoding="utf-8"
    )
    (tab_dir / "table_broad_summary.tex").write_text(
        build_table_broad_summary(rows_u3, rows_messy, rows_sumo_u3), encoding="utf-8"
    )

    referee_readout = json.loads((ART_DIR / "v2_or_gpfta_referee_ablation_v1/referee_ablation_readout.json").read_text(encoding="utf-8"))
    replay_readout = json.loads((ART_DIR / "v2_or_gpfta_referee_ablation_v1/terminal_replay_readout.json").read_text(encoding="utf-8"))
    policy_tab, contrasts_tab = build_referee_tables(referee_readout, replay_readout)
    (tab_dir / "table_matched_policy.tex").write_text(policy_tab, encoding="utf-8")
    (tab_dir / "table_matched_contrasts.tex").write_text(contrasts_tab, encoding="utf-8")
    (tab_dir / "table_matched_variances.tex").write_text(build_referee_variances(referee_readout), encoding="utf-8")
    (tab_dir / "table_terminal_replay.tex").write_text(build_terminal_replay_table(replay_readout), encoding="utf-8")

    (tab_dir / "table_main.tex").write_text(build_table_main(rows_u3), encoding="utf-8")
    (tab_dir / "table_ablations.tex").write_text(build_table_ablations(rows_u3), encoding="utf-8")
    (tab_dir / "table_messy_archive.tex").write_text(build_table_messy_archive(rows_messy), encoding="utf-8")
    (tab_dir / "table_live_sumo.tex").write_text(build_table_live_sumo(rows_sumo_u3, rows_sumo_p0), encoding="utf-8")
    (tab_dir / "table_amortization.tex").write_text(build_table_amortization(rows_u3), encoding="utf-8")
    (tab_dir / "table_verification_audit.tex").write_text(
        build_table_verification_audit(rows_prosp, rows_mp_opsd, rows_u3, rows_messy, rows_sumo_u3, rows_sumo_p0), encoding="utf-8"
    )

    independent_readout = json.loads((ART_DIR / "v2_or_kg_quadrature_confirm_v1/independent_panel_readout.json").read_text(encoding="utf-8"))
    operating_readout = json.loads((ART_DIR / "v2_or_kg_quadrature_confirm_v1/operating_policy_readout.json").read_text(encoding="utf-8"))
    (tab_dir / "table_independent_panel.tex").write_text(build_table_independent_panel(independent_readout), encoding="utf-8")
    (tab_dir / "table_operating_policy.tex").write_text(build_table_operating_policy(operating_readout), encoding="utf-8")

    build_figures(
        args.output_dir / "figures", prosp_readout, mp_opsd_readout, mc_cei_readout,
        rev7_cl_readout, rev7_ps_readout, rev8_readout, rev12_readout, eq_replay_readout, codesig_readout,
        plan_b1_readout, rows_u3, rows_messy, p1_diag,
    )
    write_decision_tables(tab_dir)
    for table in tab_dir.glob("table_*.tex"):
        table.write_text(public_labels(table.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"Regenerated {len(list(tab_dir.glob('table_*.tex')))} tables and 3 vector figures in {args.output_dir}.")


if __name__ == "__main__":
    main()
