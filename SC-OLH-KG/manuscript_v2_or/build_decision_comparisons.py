"""Task-paired representation, acquisition and call-price contrasts from frozen ledgers."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

ART = Path(__file__).resolve().parents[1] / "paper_artifacts"
E, TS, F = "GP-FTA-ECKG", "PublicPsi-TargetGP-TS", "GP-FTA-FeasibleKG"
R0, S0 = "myopic-raw", "myopic-psi"
R1, S1 = "UB24-Adap-RawGP-cKG-3Slot", "UB24-Adap-PsiGP-cKG-3Slot"
FAMILIES = {"Inventory_CrossHorizon":"Inventory", "Queueing_CrossHorizon":"Staffing",
            "OPSD_EuroGrid":"Grid", "Traffic_Ingolstadt":"Traffic"}
KEY = ("family", "target_task_idx", "task_id", "rep_seed")


def interval(x):
    mean = np.mean(x)
    half = t.ppf(.975, len(x)-1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return [float(mean), float(mean-half), float(mean+half)]


def analyze():
    rows = defaultdict(dict)
    stages = [("v2_or_eckg_sure_confirm_v1",{E,TS,F}), ("v2_or_metaprior_opsd_confirm_v1",{E,TS,F}),
              ("v2_or_claude14_factorial_v1",{R0,S0,R1,S1})]
    for stage, methods in stages:
        with (ART/stage/"per_run_ledger.csv").open() as handle:
            for r in csv.DictReader(handle):
                m = r["method_name"]
                if m not in methods:
                    continue
                if "metaprior_opsd" in stage and r["family"]!="OPSD_EuroGrid":
                    continue
                key = tuple(r[k] for k in KEY)
                if m in rows[key] or int(r["search_calls_used"])!=136 or int(r["total_target_calls"])!=136+int(r["verification_calls_used"]):
                    raise ValueError((key,m,"duplicate or budget mismatch"))
                rows[key][m] = r
    if len(rows)!=172 or any(set(c)!={E,TS,F,R0,S0,R1,S1} for c in rows.values()):
        raise ValueError("incomplete factorial pairing")
    tasks = defaultdict(list)
    for key, cell in rows.items():
        tasks[key[:3]].append(cell)
    if len(tasks)!=86 or any(len(c)!=2 for c in tasks.values()):
        raise ValueError("expected two streams for each of 86 tasks")
    by_family = defaultdict(list)
    for (fam, idx, task), cells in sorted(tasks.items()):
        row = {"family":fam,"task":task,"target_index":int(idx)}
        for m in cells[0]:
            row[m] = float(np.mean([float(c[m]["status_quo_loss"]) for c in cells]))
            row[m+"_calls"] = float(np.mean([int(c[m]["total_target_calls"]) for c in cells]))
        row["anchor"] = float(np.mean([float(c[E]["anchor_mc_obj"]) for c in cells]))
        by_family[fam].append(row)
    contrasts = defaultdict(list)
    operating = {}
    for fam, group in by_family.items():
        sd = np.std([r["anchor"] for r in group],ddof=1)
        anchor = np.mean([r["anchor"] for r in group])
        if sd<=0 or anchor<=0:
            raise ValueError(fam)
        for r in group:
            effects = {"representation":(r[R0]-r[S0]+r[R1]-r[S1])/2,
                      "acquisition":(r[R0]-r[R1]+r[S0]-r[S1])/2,
                      "interaction":(r[R1]-r[S1])-(r[R0]-r[S0]),
                      "representation_cKG":r[R1]-r[S1], "shared_cKG":r[S1]-r[E],
                      "shared_TS":r[TS]-r[E], "shared_marginal":r[F]-r[E]}
            for label,value in effects.items():
                contrasts[label].append(value/sd)
        def cost(m,price):
            return np.array([100*r[m]/anchor+price*r[m+"_calls"]/100 for r in group])
        operating[fam] = {"tasks":len(group),"anchor":float(anchor),"reduction":float(100-np.mean(cost(E,0))),
                          "calls":float(np.mean([r[E+"_calls"] for r in group])),
                          "prices":{m:{str(p):interval(cost(m,p)-cost(E,p)) for p in (0,1,5)} for m in (TS,F)}}
    return {"tasks":[r for group in by_family.values() for r in group],
            "contrasts":{k:interval(v) for k,v in contrasts.items()},"operating":operating}


def terminal_disagreement():
    """Compare the two nominations on the paired verification and audit streams."""
    source = ART / "v2_or_rev8_definitive_v1" / "rev8_definitive_compact_inputs.json"
    cases = json.loads(source.read_text())["cell_audits"]
    keys = {(c["family"], c["target_task_idx"], c["rep_seed"]) for c in cases}
    if len(cases) != 172 or len(keys) != len(cases):
        raise ValueError("Expected 172 distinct paired terminal audits")
    groups = {}
    certification_event = {
        (True, True): "both_certified",
        (False, False): "both_abstained",
        (True, False): "only_maximum_certified",
        (False, True): "only_default_certified",
    }
    for case in cases:
        triple = case["term_only_unthresh_maxu"]
        default = case["streaming_curtailment_k1"]
        if not case["truth_used"] or not default["exact_decision_match"]:
            raise ValueError(f"Missing matched audit or terminal decision in {case['job_id']}")
        group = "same_primary" if triple["same_slot0_as_default"] else "changed_primary"
        counts = groups.setdefault(group, dict(streams=0, both_certified=0, both_abstained=0,
                                               only_maximum_certified=0, only_default_certified=0,
                                               lower_cost=0, equal_cost=0, higher_cost=0))
        counts["streams"] += 1
        event = certification_event[triple["certified"], default["certified"]]
        counts[event] += 1
        diff = triple["status_quo_loss"] - default["status_quo_loss"]
        if not np.isfinite(diff):
            raise ValueError(f"Nonfinite cost in {case['job_id']}")
        direction = "lower_cost" if diff < 0 else "higher_cost" if diff > 0 else "equal_cost"
        counts[direction] += 1
    return {"unit": "matched stream", "cost_contrast": "restricted maximum minus default",
            "groups": groups}


def native_table():
    native = json.loads((ART/"v2_or_round14_native/native_compact.json").read_text())
    model_b_path = ART / "v2_or_model_b_matched_pool/model_b_compact.json"
    arms = [
        ("EC-KG","Cascade KG (Gaussian link)"), ("SingleSlotKG","Single-slot KG (Gaussian link)"),
        ("FeasibleKG","Marginal KG (Gaussian link)"), ("PublicPsi-TS","CA-TS (Gaussian link)"),
        ("release-0.5","Release threshold 0.50"), ("release-0.8","Release threshold 0.80"),
        ("buffer-0.175","Variance buffer 0.175"), ("buffer-0.7","Variance buffer 0.70"),
        ("contenders-8","Screen cap 8"), ("contenders-32","Screen cap 32"),
    ]
    mb_full = json.loads(model_b_path.read_text()) if model_b_path.is_file() else None
    by_s = defaultdict(dict)
    if mb_full is not None:
        for r in native["ledger"]:
            if r["arm"] in ("EC-KG", "PublicPsi-TS"):
                by_s[int(r["seed"])][r["arm"]] = float(r["cost_native"])
        for r in mb_full["ledger"]:
            by_s[int(r["seed"])][r["arm"]] = float(r["cost_native"])
    rows = [r"\begin{table}[!htbp]\centering\scriptsize",
            r"\caption{Exploratory single-instance results on the upstream three-facility binary-indicator benchmark (\texttt{SimOpt FACSIZE-1}, eight paired solver-seed streams, status-quo cost 900). Top/middle panels report paired differences relative to Gaussian-link \texttt{Cascade KG} (archive prior and warm start; middle panel sweeps constants on that stalled Gaussian-link branch; Gaussian-link \texttt{CA-TS} is the matched cold-DCT target-only baseline for the two Model~B Probit-GP rows, which fit a Mat\'ern-$5/2$ objective GP and Laplace Probit-GP with probit-adapted scoring and nomination on identical streams, pool generator, budget, and certification contract). Certified runs had $0/7$ (Probit \texttt{CA-TS}, $7/0/1$ W/L/T, exact $2^8$ sign-flip $p=0.0156$) and $0/8$ (Probit \texttt{Cascade KG}, $8/0/0$ W/L/T, sign-flip $p=0.0078$) independent 4,000-draw audit point estimates above 5\% ($0$ across all Gaussian-link arms). Bottom panel lists all eight paired stream deployed costs.}\label{tab:native_facility}",
            r"\begin{tabular}{lrrrr}\toprule Search or setting & Mean cost & Certified & Test calls & Cost change [95\% interval]\\\midrule"]
    if set(native["arms"]) != {key for key,_ in arms}:
        raise ValueError("Unexpected native sensitivity roster")
    for idx, (key, name) in enumerate(arms):
        if idx == 4:
            rows.append(r"\midrule")
        r = native["arms"][key]
        lo, hi = r["paired_t_ci95"]
        diff = r["paired_cost_minus_default"]
        rows.append(r"%s & %.2f & %d/8 & %.1f & $%+.2f\ [%+.2f,%+.2f]$ \\" %
                    (name,r["mean_native_cost"],r["certified"],r["mean_verify_calls"],diff,lo,hi))
    if mb_full is not None:
        mb = mb_full["arms"]
        rows.append(r"\midrule")
        for key, name in (
            ("CA-TS-ModelB", r"\textbf{CA-TS (Model~B, Probit-GP)}"),
            ("Cascade-KG-ModelB", r"\textbf{Cascade KG (Model~B, Probit-GP)}"),
        ):
            r = mb[key]
            lo, hi = r["paired_minus_gaussian_eckg_ci95"]
            diff = r["paired_minus_gaussian_eckg"]
            rows.append(r"%s & %.2f & %d/8 & %.1f & $%+.2f\ [%+.2f,%+.2f]$ \\" %
                        (name, r["mean_native_cost"], r["certified"], r["mean_verify_calls"], diff, lo, hi))
        rows.append(r"\midrule")
        rows.append(r"\multicolumn{5}{@{}l}{\emph{Paired stream deployed costs: Gauss.\ Cascade / Gauss.\ CA-TS / Probit CA-TS / Probit Cascade}} \\")
        seeds_sorted = sorted(by_s)
        for i in range(0, len(seeds_sorted), 2):
            s1, s2 = seeds_sorted[i], seeds_sorted[i + 1]
            q1 = f"{by_s[s1]['EC-KG']:.2f} / {by_s[s1]['PublicPsi-TS']:.2f} / {by_s[s1]['CA-TS-ModelB']:.2f} / {by_s[s1]['Cascade-KG-ModelB']:.2f}"
            q2 = f"{by_s[s2]['EC-KG']:.2f} / {by_s[s2]['PublicPsi-TS']:.2f} / {by_s[s2]['CA-TS-ModelB']:.2f} / {by_s[s2]['Cascade-KG-ModelB']:.2f}"
            rows.append(rf"\multicolumn{{2}}{{@{{}}l}}{{Seed {s1}: {q1}}} & \multicolumn{{3}}{{l@{{}}}}{{Seed {s2}: {q2}}} \\")
    return "\n".join(rows+[r"\bottomrule\end{tabular}\end{table}"])+"\n"


def write_tables(tab_dir):
    result = analyze()
    factorial = json.loads((ART/"v2_or_claude14_factorial_v1/factorial_readout.json").read_text())["pooled"]
    formal = {"representation":"representation", "acquisition":"query_rule", "interaction":"interaction"}
    end = r" \\"
    rows = [r"\begin{table}[!htbp]\centering\scriptsize",
            r"\caption{Paired representation and acquisition effects on 86 tasks. Units are within-domain status-quo standard deviations. Positive differences favor the second setting. Intervals are task-paired 95\% intervals ($n=86$, $\mathrm{df}=85$). Holm adjustment covers the three factorial contrasts.}\label{tab:decision_factor}",
            r"\begin{tabular}{lrrr}\toprule Contrast & Mean & 95\% interval & Holm $p$ \\\midrule"]
    for k,label in [("representation","Raw to summary, averaged across rules"),
                    ("acquisition",r"Myopic choice to full-pool \texttt{cKG}, averaged across inputs"),
                    ("interaction",r"Summary gain under \texttt{cKG} minus summary gain under myopic choice"),
                    ("representation_cKG",r"Raw to summary within full-pool \texttt{cKG}"),
                    ("shared_cKG",r"Summary \texttt{cKG} to \texttt{Cascade KG}"),("shared_TS",r"\texttt{CA-TS} to \texttt{Cascade KG}"),
                    ("shared_marginal",r"\texttt{Marginal KG} to \texttt{Cascade KG}")]:
        mean,lo,hi=result["contrasts"][k]
        adjusted = "---"
        if k in formal:
            check = factorial[formal[k]]
            if not np.allclose((mean,lo,hi),(check["mean"],*check["ci95"]),atol=1e-6):
                raise ValueError(("factorial ledger / reference mismatch", k))
            adjusted = "$<0.001$" if check["p_holm"] < .001 else "$%.3f$"%check["p_holm"]
        rows.append("%s & $%+.3f$ & $[%+.3f,%+.3f]$ & %s"%(label,mean,lo,hi,adjusted)+end)
    prices=[r"\begin{table}[!htbp]\centering\scriptsize",
            r"\caption{Deployed cost and the price of simulation. Reduction is relative to the status quo. A price is the charge for 100 calls as a percentage of the domain's mean status-quo cost. Final columns give comparator minus \texttt{Cascade KG}, including the charge, in percentage points.}\label{tab:decision_price}",
            r"\begin{tabular}{lrrrrrrrr}\toprule & & & & \multicolumn{3}{c}{\texttt{CA-TS}} & \multicolumn{2}{c}{\texttt{Marginal KG}}\\",
            r"\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
            r"Domain & Tasks & Reduction & Calls & 0\% & 1\% & 5\% & 0\% & 1\% \\\midrule"]
    fam_order = ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "OPSD_EuroGrid", "Traffic_Ingolstadt")
    for fam in fam_order:
        r = result["operating"][fam]
        vals=[r["prices"][m][str(p)][0] for m,p in [(TS,0),(TS,1),(TS,5),(F,0),(F,1)]]
        prices.append("%s & %d & $%.2f\\%%$ & %.1f & "%(FAMILIES[fam],r["tasks"],r["reduction"],r["calls"])+
                      " & ".join("$%+.2f$"%v for v in vals)+end)
    for name,table in [("factor",rows),("price",prices)]:
        (tab_dir/("table_decision_"+name+".tex")).write_text("\n".join(table+[r"\bottomrule\end{tabular}\end{table}"])+"\n")
    (tab_dir/"table_native_facility.tex").write_text(native_table())
    eq_path = ART / "equal_budget_single_slot_replay" / "summary.json"
    if eq_path.is_file():
        eq = json.loads(eq_path.read_text())["curve"]
        codesig_path = ART / "codesigned_single_slot_equal_budget" / "summary.json"
        plan_b1_path = ART / "v2_or_plan_b_fair_single_slot_v1" / "summary.json"
        eq_rows = [
            r"\begin{table}[!htbp]\centering\scriptsize",
            r"\caption{Equal-budget single-slot verification versus the three-slot cascade across $86$ tasks ($172$ paired streams; $\alpha=\delta=0.05$; guarded cascade mean $389.1$ fixed-block / $342.0$ curtailed calls, $155/172$ certified; unguarded cascade $U$ mean $304.3$ calls). Contrasts report task-weighted standardized differences (`Single $-$ Cascade', $>0$ favors cascade; weights $24/86$ per DES domain and $14/86$ Grid) with pointwise 95\% CIs and raw two-sided $p$-values ($n=86$, $\mathrm{df}=85$; Holm sensitivity across the eight focal fair-control tests against cascade and $U$ keeps all $p<0.027$). Top panel: frozen \texttt{Cascade KG} primary nominee ($k^\star=11$ enters at $K=361$, matching $K=380$); second panel: fair re-nomination on frozen $\mathcal{F}_N$ (Section~\ref{sec:nominator} $a_0\ge 0.55$ rule with $H=\varnothing$ fallback on $25/172$ streams, no backup discounting); third panel: closed-loop co-designed single-slot KG (unthresholded and safeguarded $a_0\ge 0.55$ with $H=\varnothing$ fallback on $28/172, 27/172$ streams; safeguarded $K=260$ Inventory $-0.027$ SD, $p=0.434$, both $47/48$ certified).}\label{tab:equal_budget_terminal}",
            r"\setlength{\tabcolsep}{2.5pt}",
            r"\renewcommand{\arraystretch}{0.88}",
            r"\begin{tabular}{@{}lccccccccc@{}}\toprule",
            r" & & & \multicolumn{4}{c}{Certified by domain} & & \\",
            r"\cmidrule(lr){4-7}",
            r"Single-slot rule & Calls & Certified & Inventory & Staffing & Grid & Traffic & Single $-$ Cascade [95\% CI] & Raw $p$ \\\midrule",
            r"\multicolumn{9}{@{}l}{\emph{Frozen-trajectory single-slot verification (fixed \texttt{Cascade KG} primary nominee)}} \\",
        ]
        sel = [
            ("K59_k0",  r"$K=59,\ k^\star=0$ (min.\ zero-viol.)"),
            ("K93_k1",  r"$K=93,\ k^\star=1$ (min.\ one-viol.)"),
            ("K234_k6", r"$K=234,\ k^\star=6$ (tight, below mean)"),
            ("K253_k6", r"$K=253,\ k^\star=6$ (mean-matched, 389)"),
            ("K260_k7", r"$K=260,\ k^\star=7$ (tight, near mean)"),
            ("K380_k11",r"$K=380,\ k^\star=11$ (worst-case cap)"),
            ("K386_k12",r"$K=386,\ k^\star=12$ (above cap)"),
        ]
        for key, lbl in sel:
            v = eq[key]
            p = v["pooled"]
            fams = v["families"]
            lo, hi = p["paired_task_t_interval_95"]
            p_str = "$<0.001$" if p["two_sided_p"] < 0.001 else f"${p['two_sided_p']:.3f}$"
            eq_rows.append(
                f"{lbl} & {v['total_calls']} & {p['single_certified']}/172 & "
                f"{fams['Inventory_CrossHorizon']['single_certified']}/48 & "
                f"{fams['Queueing_CrossHorizon']['single_certified']}/48 & "
                f"{fams['OPSD_EuroGrid']['single_certified']}/28 & "
                f"{fams['Traffic_Ingolstadt']['single_certified']}/48 & "
                f"${p['mean_single_minus_cascade_sd']:+.3f}\\ [{lo:+.3f},{hi:+.3f}]$ & {p_str} \\\\"
            )
        plan_b1 = json.loads(plan_b1_path.read_text()) if plan_b1_path.is_file() else None
        if plan_b1 is not None:
            b1a = plan_b1["b1a_fair_frozen_replay"]["arms"]
            eq_rows.append(r"\midrule")
            eq_rows.append(
                r"\multicolumn{9}{@{}l}{\emph{Fair single-slot re-nomination on frozen $\mathcal{F}_N$ ($a_0 \ge 0.55$ with fallback when $H=\varnothing$, no backup discounting)}} \\"
            )
            for key, lbl in (
                ("B1a-FairFrozen-K253", r"Fair re-nominated, $K=253,\ k^\star=6$"),
                ("B1a-FairFrozen-K260", r"Fair re-nominated, $K=260,\ k^\star=7$"),
            ):
                v = b1a[key]
                p = v["pooled"]
                fams = v["families"]
                lo, hi = p["paired_task_t_interval_95"]
                p_str = "$<0.001$" if p["two_sided_p"] < 0.001 else f"${p['two_sided_p']:.3f}$"
                eq_rows.append(
                    f"{lbl} & {v['total_calls']} & {p['single_certified']}/172 & "
                    f"{fams['Inventory_CrossHorizon']['single_certified']}/48 & "
                    f"{fams['Queueing_CrossHorizon']['single_certified']}/48 & "
                    f"{fams['OPSD_EuroGrid']['single_certified']}/28 & "
                    f"{fams['Traffic_Ingolstadt']['single_certified']}/48 & "
                    f"${p['mean_single_minus_cascade_sd']:+.3f}\\ [{lo:+.3f},{hi:+.3f}]$ & {p_str} \\\\"
                )
        if codesig_path.is_file() or plan_b1 is not None:
            eq_rows.append(r"\midrule")
            eq_rows.append(
                r"\multicolumn{9}{@{}l}{\emph{Closed-loop co-designed single-slot KG (trained from step $n=0$ for full $\delta=0.05$)}} \\"
            )
        if codesig_path.is_file():
            cs = json.loads(codesig_path.read_text())["arms"]
            for key, lbl in (
                ("CoDesigned-SingleSlotKG-K253", r"Co-designed (unthresh.), $K=253,\ k^\star=6$"),
                ("CoDesigned-SingleSlotKG-K260", r"Co-designed (unthresh.), $K=260,\ k^\star=7$"),
            ):
                v = cs[key]
                p = v["pooled"]
                fams = v["families"]
                lo, hi = p["paired_task_t_interval_95"]
                p_str = "$<0.001$" if p["two_sided_p"] < 0.001 else f"${p['two_sided_p']:.3f}$"
                eq_rows.append(
                    f"{lbl} & {v['total_calls']} & {p['single_certified']}/172 & "
                    f"{fams['Inventory_CrossHorizon']['single_certified']}/48 & "
                    f"{fams['Queueing_CrossHorizon']['single_certified']}/48 & "
                    f"{fams['OPSD_EuroGrid']['single_certified']}/28 & "
                    f"{fams['Traffic_Ingolstadt']['single_certified']}/48 & "
                    f"${p['mean_single_minus_cascade_sd']:+.3f}\\ [{lo:+.3f},{hi:+.3f}]$ & {p_str} \\\\"
                )
        if plan_b1 is not None:
            b1b_sec = next(k for k in plan_b1 if k.startswith("b1b") and isinstance(plan_b1[k], dict) and "arms" in plan_b1[k])
            b1b = plan_b1[b1b_sec]["arms"]
            for key, lbl in (
                ("B1b-FairCoDesigned-K253", r"Co-designed ($a_0\!\ge\!.55$), $K=253,\ k^\star=6$"),
                ("B1b-FairCoDesigned-K260", r"Co-designed ($a_0\!\ge\!.55$), $K=260,\ k^\star=7$"),
            ):
                v = b1b[key]
                p = v["pooled"]
                fams = v["families"]
                lo, hi = p["paired_task_t_interval_95"]
                p_str = "$<0.001$" if p["two_sided_p"] < 0.001 else f"${p['two_sided_p']:.3f}$"
                eq_rows.append(
                    f"{lbl} & {v['total_calls']} & {p['single_certified']}/172 & "
                    f"{fams['Inventory_CrossHorizon']['single_certified']}/48 & "
                    f"{fams['Queueing_CrossHorizon']['single_certified']}/48 & "
                    f"{fams['OPSD_EuroGrid']['single_certified']}/28 & "
                    f"{fams['Traffic_Ingolstadt']['single_certified']}/48 & "
                    f"${p['mean_single_minus_cascade_sd']:+.3f}\\ [{lo:+.3f},{hi:+.3f}]$ & {p_str} \\\\"
                )
        eq_rows.extend([
            r"\midrule",
            r"\textbf{Three-slot cascade (ref.)} & \textbf{389.1} & \textbf{155/172} & \textbf{47/48} & \textbf{48/48} & \textbf{25/28} & \textbf{35/48} & --- & --- \\",
            r"\bottomrule\end{tabular}\end{table}",
        ])
        (tab_dir / "table_equal_budget_terminal.tex").write_text("\n".join(eq_rows) + "\n")
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--json", type=Path)
    output.add_argument("--terminal-disagreement", type=Path)
    args = parser.parse_args()
    if args.terminal_disagreement is not None:
        destination, result = args.terminal_disagreement, terminal_disagreement()
    else:
        destination, result = args.json, analyze()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
