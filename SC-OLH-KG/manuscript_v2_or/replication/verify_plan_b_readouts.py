#!/usr/bin/env python3
"""Offline Plan B replay from compact records. No execution runner is invoked.

Run at the extracted supplement root. Optionally supply --output-dir EMPTY_DIR
to write reconstructed readouts. Historical execution hashes identify the input
records only. Step curves are frozen means/medians, not raw per-stream paths.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.stats import binom, t as student_t, wilcoxon

ROOT = Path(__file__).resolve().parent
SOURCE_TREE = ROOT.parts[-3:] == ("SC-OLH-KG", "manuscript_v2_or", "replication")
if SOURCE_TREE:
    ROOT = ROOT.parents[2]  # repository source location
sys.path.insert(0, str(ROOT / "scripts"))
# Share only the original pure B1 table formatter and coupled-draw accounting.
from run_plan_b_fair_single_slot import _summarize_arm_suite, _b1a_verification_draws

ART = ROOT / "SC-OLH-KG" / "paper_artifacts"
EXECUTION = "fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b"
B1 = "v2_or_plan_b_fair_single_slot_v1"
B2 = "v2_or_plan_b_facsize_diagnostics_v1"
REV10 = "v2_or_rev10_or_complete_v1"
REV13 = "v2_or_rev13_exact_pairing_v1"
CAMPAIGNS = ("v2_or_eckg_sure_confirm_v1", "v2_or_metaprior_opsd_confirm_v1")
FAMILIES = {"Inventory_CrossHorizon": (24, 2046112001), "Queueing_CrossHorizon": (24, 2047112001),
            "Traffic_Ingolstadt": (24, 2048112001), "OPSD_EuroGrid": (14, 2049112001)}
ARMS = ("Tightened-MarginalKG-p50", "SingleSlotKG-Trace", "CascadeKG-Trace",
        "SingleSlotKG-ColdTarget", "CascadeKG-ColdTarget")
BASES = ("GP-FTA-ECKG", "GP-FTA-SingleSlotKG", "GP-FTA-FeasibleKG", "PublicPsi-TargetGP-TS")
FLAGS = ("small_score_le_1e14", "actual_tiebreak_fallback")
INNOV = ("mean_posterior_obj_innovation_linf", "mean_posterior_con_innovation_linf")
STEP_FIELDS = ("method_name", "step", *(k + "_rate" for k in FLAGS), *INNOV, "revisit_rate",
               "sq_query_rate", "mean_max_score", "median_max_score", "mean_query_l2_from_sq",
               "mean_selected_a0", "mean_max_pool_a0", "mean_p50_pool_a0", "mean_p75_pool_a0",
               "mean_p90_pool_a0", "mean_num_eval_ge_055", "frac_runs_with_eval_ge_055",
               "source_released_rate", "mean_eta_f", "mean_eta_g", "mean_obj_min_pool", "mean_obj_sq")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, path, *, atol=2e-12, rtol=2e-10):
    require(math.isfinite(actual) and math.isclose(actual, expected, abs_tol=atol, rel_tol=rtol),
            f"{path}: {actual!r} differs from {expected!r}")


def compare(actual, expected, path):
    """Check every leaf, including key sets, list lengths and discrete fields."""
    if isinstance(actual, dict):
        require(isinstance(expected, dict) and actual.keys() == expected.keys(), f"{path}: wrong fields")
        for key, value in actual.items():
            compare(value, expected[key], f"{path}.{key}")
    elif isinstance(actual, list):
        require(isinstance(expected, list) and len(actual) == len(expected), f"{path}: wrong length")
        for i, v in enumerate(actual):
            compare(v, expected[i], f"{path}[{i}]")
    elif isinstance(actual, float):
        require(type(expected) in (int, float), f"{path}: expected a number")
        close(actual, expected, path)
    else:
        require(type(actual) is type(expected) and actual == expected, f"{path}: {actual!r} != {expected!r}")


def index(rows, key, expected, label):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f"{label}: duplicate {k}")
        result[k] = row
    require(result.keys() == set(expected), f"{label}: unexpected or missing roster entries")
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        require(len(set(rows.fieldnames)) == len(rows.fieldnames), f"{path}: duplicate header")
        for row in rows:
            require(None not in row and None not in row.values(), f"{path}: wrong CSV width")
            yield row


def paired(diffs):
    x = np.asarray(diffs, dtype=float)
    n = x.size
    mean, scale = float(x.mean()), float(np.max(np.abs(x)))
    se = float(x.std(ddof=1) / math.sqrt(n))
    if scale == 0 or np.ptp(x) <= 1e-12 * scale:
        return mean, mean, mean, float(scale == 0), se
    half = float(student_t.ppf(.975, n - 1)) * se
    return mean, mean - half, mean + half, float(2 * student_t.sf(abs(mean / se), n - 1)), se


def check_scale():
    x = np.array([0.] * 21 + [1e-14] * 3)
    small, large = paired(x), paired(x * 1e6)
    close(small[3], .0829598794, "small-scale p", atol=1e-7)
    for i in range(5):
        close(small[i] * (1 if i == 3 else 1e6), large[i], "scale invariance", atol=0)
    require(paired([0.] * 10)[3] == 1 and paired([1e-18] * 10)[3] == 0, "constant vectors")


def b1_roster(art):
    expected = {(fam, i, s) for fam, (n, base) in FAMILIES.items()
                for i in range(n) for s in (base, base + 1)}
    roster = {}
    for campaign in CAMPAIGNS:
        for r in read_rows(art / campaign / "per_run_ledger.csv"):
            if r["method_name"] != "GP-FTA-ECKG":
                continue
            fam, i, s = r["family"], int(r["target_task_idx"]), int(r["rep_seed"])
            key = fam, i, s
            seed = s + i * 10007
            job = f"sv_{fam}_N60_t{i:02d}_s{s}_GP-FTA-ECKG"
            require(key in expected and job == r["job_id"] and job not in roster and
                    campaign == CAMPAIGNS[int(fam == "OPSD_EuroGrid")] and
                    r["execution_code_sha256"] == EXECUTION, f"B1 source roster {job}")
            require(int(r["seed"]) == seed and int(r["verif_seed"]) == seed + 200007 and
                    int(r["audit_seed"]) == FAMILIES[fam][1] + 10000000 + 997*i, f"B1 source seed {job}")
            expected.remove(key)
            roster[job] = dict(r, campaign=campaign)
    require(not expected and len({(r["family"], r["task_id"]) for r in roster.values()}) == 86,
            "B1 source roster incomplete")
    return roster


def validate_b1(rows, specs, roster, frozen, prior):
    budgets = {arm: (k, crit) for arm, k, crit in specs}
    index(rows, lambda r: (r["arm"], r["job_id"]),
          ((a, j) for a in budgets for j in roster), "B1 paired streams")
    for r in rows:
        job = r["job_id"]
        src = roster[job]
        for k in ("campaign", "family", "target_task_idx", "task_id", "rep_seed", "seed", "verif_seed",
                  "audit_seed", "anchor_mc_obj"):
            require(r[k] == src[k], f"B1 {job}: {k}")
        budget, crit = budgets[r["arm"]]
        require(tuple(int(r[k]) for k in ("K", "k_star", "search_calls", "verification_calls", "total_calls"))
                == (budget, crit, 136, budget, 136 + budget), f"B1 budget {job}")
        obs = int(r["observed_violations"])
        require(0 <= obs <= budget and r["certified"] == str(obs <= crit), f"B1 certificate {job}")
        if obs > crit:
            require(r["status_quo_loss"] == src["anchor_mc_obj"], f"B1 abstention {job}")
        old = frozen[job]
        pos = [int(v) for v in old["positions386"].split()]
        require(len(pos) == len(set(pos)) == int(old["count386"]) and all(1 <= v <= 386 for v in pos)
                and sum(v <= 112 for v in pos) == int(old["count112"]), f"B1 prefix {job}")
        cd = prior[(r["family"], r["target_task_idx"], r["rep_seed"], str(budget))]
        cascade = (src["status_quo_loss"], src["certified"], src["total_target_calls"])
        primary = (old["primary_loss"], "True", "248")
        passed = sum(v <= budget for v in pos) <= crit
        controls = {
            "cascade": cascade,
            "unguarded": primary if int(old["count112"]) <= 1 else cascade,
            "prior_codesigned": (cd["status_quo_loss"], cd["certified"], cd["total_calls"]),
            "frozen_casc_prim": (old["primary_loss"] if passed else src["anchor_mc_obj"],
                                 str(passed), str(136 + budget)),
        }
        for label, fields in controls.items():
            require(tuple(r[f"{label}_{k}"] for k in ("sq_loss", "certified", "total_calls")) == fields,
                    f"B1 {label} comparator {job}")


def check_b1_statistics(rows, suite):
    """Separate task-level calculation, independent of the original B1 formatter."""
    for arm, stats in suite["arms"].items():
        tasks = defaultdict(list)
        for row in rows:
            if row["arm"] == arm:
                tasks[row["family"], row["target_task_idx"]].append(row)
        for comp, field in (("cascade", "vs_cascade_kg"), ("unguarded", "vs_unguarded_cascade_U"),
                            ("prior_codesigned", "vs_prior_unthresholded_codesigned"),
                            ("frozen_casc_prim", "vs_frozen_cascade_primary_replay")):
            pooled = []
            for family in FAMILIES:
                pairs = [v for (f, _), v in tasks.items() if f == family]
                sd = np.std([np.mean([float(r["anchor_mc_obj"]) for r in pair]) for pair in pairs], ddof=1)
                close(sd, suite["anchor_sd_by_family"][family], "B1 anchor SD")
                diffs = [np.mean([float(r["status_quo_loss"]) - float(r[comp+"_sq_loss"]) for r in pair])
                         / sd for pair in pairs]
                pooled.extend(diffs)
                stats_ref = stats["families"][family]["contrasts"][field]
                compare(list(paired(diffs)[:4]), [stats_ref["mean_arm_minus_comparator_sd"],
                        *stats_ref["ci95_sd"], stats_ref["two_sided_p"]], f"B1 {arm} {family} {comp}")
            ref = stats["pooled"]["contrasts"][field]
            compare(list(paired(pooled)[:4]), [ref["mean_arm_minus_comparator_sd"],
                    *ref["paired_task_t_interval_95"], ref["two_sided_p"]], f"B1 {arm} pooled {comp}")


def rebuild_b1(art):
    root = art / B1
    roster = b1_roster(art)
    frozen = index(read_rows(art / "equal_budget_single_slot_replay/paired_equal_budget_rows.csv"),
                   lambda r: r["job_id"], roster, "B1 frozen controls")
    prior = index(read_rows(art / "codesigned_single_slot_equal_budget/paired_codesigned_rows.csv"),
                  lambda r: (r["family"], r["target_task_idx"], r["rep_seed"], r["K"]),
                  ((r["family"], r["target_task_idx"], r["rep_seed"], k)
                   for r in roster.values() for k in ("253", "260")), "B1 co-designed controls")
    result = dict(experiment=B1, sealed_v2_or_execution_sha256=EXECUTION, campaigns=list(CAMPAIGNS),
                  alpha=.05, delta=.05, streams_per_arm=172, tasks=86)
    draws, fees, suites = {}, {"new_source_fit_calls": 0}, {}
    for tag, prefix, ref, power, section in (
        ("b1a", "B1a-FairFrozen-K", "cascade_primary", "a0_cascade_primary", "b1a_fair_frozen_replay"),
        ("b1b", "B1b-FairCoDesigned-K", "unthresh_codesigned", "a0_unthresh_primary", "b1b_fair_codesigned_closed_loop"),
    ):
        path = root / f"{tag}_paired_rows.csv"
        rows = list(read_rows(path))
        result[tag+"_csv_sha256"] = sha(path)
        specs = ((prefix+"253", 253, 6), (prefix+"260", 260, 7))
        validate_b1(rows, specs, roster, frozen, prior)
        suites[section] = _summarize_arm_suite(rows, specs, changed_col="nominee_changed_vs_"+ref,
                        l2_col="nominee_l2_vs_"+ref, a0_ref_col=power, a0_fair_col="a0_fair_primary")
        check_b1_statistics(rows, suites[section])
        prefixes = {str(k): sum(int(r["verification_calls"]) for r in rows if r["arm"] == a)
                    for a, k, _ in specs}
        if tag == "b1a":
            initial, extension, raw = _b1a_verification_draws(rows)
            draws[tag] = dict(raw_executed_draws=raw,
                              raw_draws_per_coupled_execution=dict(initial=112, extension=274, total=386),
                              retained_decision_prefix_draws_per_stream_by_K={"253": 253, "260": 260},
                              retained_decision_prefix_draws_by_K=prefixes)
            once = [r for r in rows if r["K"] == "253"]
            fees.update(b1a_reconstruct_search_calls=sum(int(r["search_calls"]) for r in once),
                        b1a_reconstruct_112_verif_calls=initial, b1a_coupled_ext_148_verif_calls=extension,
                        b1a_simulator_verification_calls_raw=raw, b1a_retained_decision_prefix_draws_by_K=prefixes,
                        b1a_audit_calls=sum(int(r["stream_audit_calls_executed"]) for r in once),
                        b1a_verif_law_audit_calls=sum(int(r["stream_verif_law_calls_executed"]) for r in once))
        else:
            raw = sum(prefixes.values())
            draws[tag] = dict(raw_executed_draws=raw, retained_decision_prefix_draws_by_K=prefixes)
            fees.update(b1b_search_calls=sum(int(r["search_calls"]) for r in rows),
                        b1b_verification_calls=raw, b1b_simulator_verification_calls_raw=raw,
                        b1b_retained_decision_prefix_draws_by_K=prefixes,
                        b1b_audit_calls=sum(int(r["audit_calls"]) for r in rows),
                        b1b_verif_law_audit_calls=sum(int(r["verif_law_audit_calls"]) for r in rows))
    return dict(result, verification_draws=draws, fees=fees, **suites)


def rounded(value):
    """The B2 export rounded its compact measurements to twelve significant digits."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.12g}")
    return value


def load_panel(path, field):
    data = json.loads(path.read_bytes())
    require(data["execution_code_sha256"] == EXECUTION, f"{path}: execution fingerprint")
    items = index(data[field], lambda r: (r["target_idx"], r["rep_seed"]),
                  ((i, s) for i in range(24) for s in (2046112001, 2046112002)), field)
    for (i, s), item in items.items():
        dim = 18 if i % 2 == 0 else 24
        require(item["task_id"] == f"simopt_facsize1_{i:02d}_d{dim}" and item["n_fac"] == dim and
                item["cell_seed"] == s + 10007*i, f"{field}: task or cell_seed")
        if field != "facsize_items":
            require(item["audit_seed"] == 970000 + 997*i and item["task_seed"] == 950000 + 521*i,
                    f"{field}: task_seed or audit_seed")
    return data, [items[key] for key in sorted(items)]


def check_ledgers(art, items, old, matched):
    """Bind the two compact panels to their separate ledgers and Rev13 fingerprints."""
    def ledger(folder, arms):
        rows = read_rows(art / folder / "per_run_ledger.csv")
        if folder == REV10:
            rows = (r for r in rows if r["family"] == "SimOpt_FacilitySize" and r["method_name"] in arms)
        return index(rows, lambda r: (int(r["target_task_idx"]), int(r["rep_seed"]), r["method_name"]),
                     ((i, s, a) for i in range(24) for s in (2046112001, 2046112002) for a in arms), folder)

    current, previous = ledger(B2, ARMS), ledger(REV10, BASES)
    for n, (item, prior, paired_item) in enumerate(zip(items, old, matched)):
        i, s = item["target_idx"], item["rep_seed"]
        require(item["idx"] == n and item["truth_used"] is True and
                item["execution_code_sha256"] == EXECUTION and item["deployed_outcome_and_cert_parity"] is True
                and item["task_fingerprint"] == paired_item["task_fingerprint"] and
                set(item["audited_runs"]) == set(ARMS), f"B2 fingerprint or arm roster {(i, s)}")
        close(item["ref400_obj"], prior["ref400_obj"], "B2 Ref-400")
        close(item["anchor_obj"], prior["audited_runs"][BASES[0]]["anchor_obj"], "B2 anchor")
        for a, b in zip((ARMS[2], ARMS[1]), BASES[:2]):
            for key in ("sq_loss", "certified", "selected_role", "operating_viol", "total_target_calls"):
                compare(item["audited_runs"][a][key], prior["audited_runs"][b][key], f"B2 parity {key}")
        for arm in ARMS + BASES:
            traced = arm in ARMS
            r = (current if traced else previous)[i, s, arm]
            run = (item if traced else prior)["audited_runs"][arm]
            require(run["method_name"] == arm and run["search_calls_used"] == 136 and
                    run["total_target_calls"] == 136 + run["verification_calls_used"] and
                    r["task_id"] == item["task_id"], f"B2 identity or budget {(i, s, arm)}")
            fields = dict(run, status_quo_loss=run["sq_loss"], operating_viol_prob=run["operating_viol"],
                          online_wall_time_sec=run["wall_time_sec"])
            if traced:
                fields.update(item, **run["trace_summary"], primary_mc_viol_prob=run["primary_mc_viol"])
            for name, value in r.items():
                if name in ("target_task_idx", "panel", "family", "rep_seed"):
                    continue
                v = fields[name]
                if isinstance(v, float):
                    # CSVs store wall times at 4/6 decimals, objective values at 8.
                    tol = (5.01e-5 if name == "online_wall_time_sec" else
                           5.01e-9 if name in ("status_quo_loss", "anchor_obj", "ref400_obj", "primary_mc_obj")
                           else 5.01e-7)
                    close(float(value), v, f"{arm} {name}", atol=tol)
                else:
                    require(value == ("" if v is None else str(v)), f"B2 ledger {arm} {name}")


def check_curve(curve, traces, arm):
    """Cross-check marginal identities available without the 48 raw paths per arm."""
    def avg(name):
        return float(np.mean([r[name] for r in traces]))

    for key in ("revisit", "sq_query", "source_released", *FLAGS):
        close(sum(r[key+"_rate"] for r in curve), avg(key+"_steps"), f"{arm} {key} count")
    for key in (*INNOV, "mean_max_score", "mean_query_l2_from_sq", "mean_selected_a0",
                "mean_max_pool_a0", "mean_num_eval_ge_055", "mean_eta_f", "mean_eta_g"):
        close(sum(r[key] for r in curve)/60, avg(key), f"{arm} {key}")
    close(sum(r["mean_obj_sq"] - r["mean_obj_min_pool"] for r in curve)/60,
          avg("mean_pool_obj_saving_vs_sq"), f"{arm} mean pool saving")
    for k in (0, 59):
        for metric in ("max_pool_a0", "p50_pool_a0", "p75_pool_a0", "p90_pool_a0", "num_eval_ge_055"):
            close(curve[k]["mean_"+metric], avg(f"step{k}_{metric}"), f"{arm} step{k} {metric}")
        close(curve[k]["source_released_rate"], avg(f"step{k}_source_released"), "release rate")
        close(curve[k]["frac_runs_with_eval_ge_055"],
              np.mean([r[f"step{k}_num_eval_ge_055"] > 0 for r in traces]), "eligibility fraction")
    for key in FLAGS:
        for start, period in zip((0, 20, 40), ("early20", "mid20", "late20")):
            close(sum(r[key+"_rate"] for r in curve[start:start+20]), avg(key+"_"+period), key+" "+period)


def telemetry(curves, items, path):
    require(set(curves) == set(ARMS), "B2 telemetry arm roster")
    data = list(read_rows(path))
    require(len(data) == 300 and tuple(data[0]) == STEP_FIELDS, "B2 telemetry shape")
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=STEP_FIELDS)
    writer.writeheader()
    for i, arm in enumerate(ARMS):
        curve = curves[arm]
        require(len(curve) == 60, f"{arm}: step count")
        for step, point in enumerate(curve):
            row = data[i*60 + step]
            require(point["method_name"] == row["method_name"] == arm and point["step"] == step
                    and row["step"] == str(step), f"B2 step identity {arm} {step}")
            for key in STEP_FIELDS[2:]:
                value = point[key]
                require(type(value) in (int, float) and math.isfinite(value)
                        and value == float(row[key]), f"B2 step {arm} {step}: {key}")
                if key.endswith("_rate") or key == "frac_runs_with_eval_ge_055":
                    require(0 <= value <= 1 and abs(value*48 - round(value*48)) < 1e-8, f"B2 rate {key}")
            writer.writerow(point)
        check_curve(curve, [r["audited_runs"][arm]["trace_summary"] for r in items], arm)
    result = buf.getvalue().encode()
    require(result == path.read_bytes(), "step CSV serialization")
    return result


def trace_stats(traces):
    def avg(key):
        values = [r[key] for r in traces if r[key] is not None]
        return float(np.mean(values)) if values else None

    out = {"n_runs": len(traces)}
    for key in ("revisit", "sq_query"):
        out[f"mean_{key}_steps_of_60"] = avg(key+"_steps")
        out[f"median_{key}_steps_of_60"] = float(np.median([r[key+"_steps"] for r in traces]))
    out.update(mean_query_l2_from_sq=avg("mean_query_l2_from_sq"), mean_primary_l2_from_sq=avg("primary_l2_from_sq"),
               mean_deployed_l2_from_sq=avg("deployed_l2_from_sq"), mean_selected_a0=avg("mean_selected_a0"),
               mean_max_pool_a0=avg("mean_max_pool_a0"))
    for k in (0, 59):
        out[f"step{k}_pool_a0_quantiles_mean"] = {q: avg(f"step{k}_{q}_pool_a0") for q in ("p50","p75","p90","max")}
    for k in (0, 59):
        out[f"step{k}_mean_num_eval_ge_055"] = avg(f"step{k}_num_eval_ge_055")
    out.update(runs_reaching_eval_ge_055=sum(r["first_step_eval_ge_055"] is not None for r in traces),
               mean_first_step_eval_ge_055=avg("first_step_eval_ge_055"),
               mean_source_released_steps_of_60=avg("source_released_steps"),
               step0_source_released_runs=sum(r["step0_source_released"] for r in traces),
               step59_source_released_runs=sum(r["step59_source_released"] for r in traces),
               mean_eta_f=avg("mean_eta_f"), mean_eta_g=avg("mean_eta_g"),
               step59_mean_eta_f=avg("step59_eta_f"), step59_mean_eta_g=avg("step59_eta_g"),
               mean_pool_obj_saving_vs_sq=avg("mean_pool_obj_saving_vs_sq"))
    for flag in FLAGS:
        v = np.array([r[flag+"_steps"] for r in traces])
        out[flag] = dict(mean_steps_of_60=v.mean(), median_steps_of_60=np.median(v),
                         q25_steps=np.quantile(v, .25), q75_steps=np.quantile(v, .75), fraction=v.mean()/60,
                         runs_with_ge_30_steps=int(sum(v >= 30)), runs_with_all_60_steps=int(sum(v == 60)),
                         **{"mean_"+period: avg(flag+"_"+period) for period in ("early20", "mid20", "late20")})
    out.update({k: avg(k) for k in INNOV})
    if "mean_voi_total" in traces[0]:
        out.update({k: avg(k) for k in ("mean_voi_total", "mean_voi_refine", "mean_voi_admit")})
        out["mean_disagreed_with_single_slot_steps"] = avg("disagreed_with_single_slot_steps")
    return out


def stats(d):
    m, lo, hi, p, se = paired(d)
    wins, losses = int(sum(d > 1e-12)), int(sum(d < -1e-12))
    ties = len(d) - wins - losses
    nz = d[np.abs(d) > 1e-12]
    return rounded(dict(n_tasks=len(d), df=len(d)-1, mean_diff=m, se_diff=se, ci95_lo=lo, ci95_hi=hi,
                        wins=wins, losses=losses, ties=ties, wlt=f"{wins}/{losses}/{ties}", p_two_sided=p,
                        p_wilcoxon=float(wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.))


def contrasts(vec, sd):
    def pair(a, b):
        d = vec[a] - vec[b]
        return dict(definition=f"{a} minus {b} (positive favors {b})", native=stats(d), anchor_sd=stats(d/sd))

    tight, single, cascade, cold_single, cold_cascade = ARMS
    marginal, ts = BASES[2:]
    group = (tight, single, cold_single, cold_cascade)
    vs = {a: pair(a, cascade) for a in (*group, marginal, ts, "GP-FTA-Lite")}
    adj = 0.
    for rank, a in enumerate(sorted(group, key=lambda a: vs[a]["native"]["p_two_sided"])):
        adj = min(1., max(adj, (4-rank)*vs[a]["native"]["p_two_sided"]))
        for key in ("native", "anchor_sd"):
            vs[a][key]["p_holm_4planb"] = adj
    factorial = dict(marginal_minus_tightened_p50=pair(marginal, tight),
                     tightened_p50_minus_singleslot_warm=pair(tight, single),
                     warm_singleslot_minus_warm_cascade=pair(single, cascade),
                     cold_singleslot_minus_cold_cascade=pair(cold_single, cold_cascade),
                     cold_singleslot_minus_ca_ts=pair(cold_single, ts),
                     cold_cascade_minus_ca_ts=pair(cold_cascade, ts),
                     warm_minus_cold_singleslot=pair(single, cold_single), warm_minus_cold_cascade=pair(cascade, cold_cascade),
                     warm_minus_cold_multislot_interaction=dict(
                         definition=f"({single} - {cascade}) minus ({cold_single} - {cold_cascade})",
                         native=stats((vec[single]-vec[cascade]) - (vec[cold_single]-vec[cold_cascade]))))
    return vs, factorial


def rebuild_b2(art):
    root = art / B2
    compact, items = load_panel(root / "plan_b_facsize_compact_inputs.json", "items")
    _, old = load_panel(art / REV10 / "rev10_complete_compact_inputs.json", "facsize_items")
    _, matched = load_panel(art / REV13 / "rev13_exact_pairing_compact_inputs.json", "facsize_paired_items")
    check_ledgers(art, items, old, matched)
    csv_bytes = telemetry(compact["step_curves_by_arm"], items, root / "step_telemetry_by_arm.csv")
    # The original anchor barely varies across tasks. Use unrounded Rev10 values.
    anchors = [row["audited_runs"][BASES[0]]["anchor_obj"] for row in old[::2]]
    anchor, sd = rounded(np.mean(anchors)), np.std(anchors, ddof=1)
    ref = rounded(np.mean([row["ref400_obj"] for row in old]))
    vec, arms, traces = {}, {}, {}
    fees = dict(search_calls=0, verification_calls=0, audit_calls=sum(row["audit_calls_used"] for row in items))
    for a in (*ARMS, *BASES, "GP-FTA-Lite"):
        panel = items if a in ARMS else old if a in BASES else matched
        runs = [row["audited_runs"][a] for row in panel]
        v = vec[a] = np.array([rounded(r["sq_loss"]) for r in runs]).reshape(24, 2).mean(axis=1)
        if a == "GP-FTA-Lite":
            continue
        def avg(key):
            return np.mean([r[key] for r in runs])
        out = arms[a] = {} if a in ARMS else {"source": "sealed_" + REV10}
        out.update(mean_sq_loss=v.mean(), se_sq_loss=v.std(ddof=1)/math.sqrt(len(v)),
                   ref400_ratio_pct=100*(anchor-v.mean())/(anchor-ref),
                   cert_count=sum(r["certified"] for r in runs), n_runs=len(runs))
        if a in ARMS:
            fees["search_calls"] += sum(r["search_calls_used"] for r in runs)
            fees["verification_calls"] += sum(r["verification_calls_used"] for r in runs)
            traces[a] = trace_stats([r["trace_summary"] for r in runs])
            slots = Counter(str(r["selected_slot"]) if r["certified"] else "abstained" for r in runs)
            out.update(selected_slot_counts={key: slots[key] for key in ("0", "1", "2", "abstained")},
                       selected_role_counts=Counter(r["selected_role"] for r in runs))
        out.update(mean_total_calls=avg("total_target_calls"), mean_verif_calls=avg("verification_calls_used"),
                   mean_wall_sec=avg("wall_time_sec"))
        if a in ARMS:
            out.update(mean_unique_policies=avg("n_unique_policies_evaluated"),
                       mean_replication_queries=avg("n_replication_queries"))
        out.update(mean_op_viol=avg("operating_viol"),
                   audit_exceed_count=sum(r["certified"] and r["audit_exceed_05"] for r in runs))
        if a in ARMS:
            out.update(primary_feasible_count=sum(r["primary_mc_viol"] <= .05 for r in runs),
                       mean_primary_mc_obj=avg("primary_mc_obj"), mean_primary_mc_viol=avg("primary_mc_viol"))
    vs, factorial = contrasts(vec, sd)
    alpha = compact["alpha_prime_p50"]
    close(binom.cdf(1,112,alpha), .5, "B2 p50")
    close(compact["slot0_pass_power_at_alpha_prime_p50"], .5, "B2 threshold")
    result = dict(protocol_id="PROTOCOL_PLAN_B_FACSIZE_DIAGNOSTICS_V1", execution_code_sha256=EXECUTION,
                  pairing_verified_48_of_48=True,
                  deployed_outcome_and_cert_parity=dict(reference=REV10, streams_verified=len(items)),
                  source_target_seed_overlap_count=len({row["task_seed"] for row in items} &
                                                       {910000 + 521*i for i in range(6)}),
                  anchor_mean_obj=anchor, anchor_task_sd=sd, ref400_mean_obj=ref, alpha_prime_p50=alpha,
                  slot0_pass_power_at_alpha_prime_p50=.5, ledger_csv_sha256=sha(root / "per_run_ledger.csv"),
                  step_telemetry_csv_sha256=hashlib.sha256(csv_bytes).hexdigest(), fees=fees, arms=arms,
                  contrasts_vs_cascade_kg=vs, factorial_and_mechanism_contrasts=factorial,
                  stall_and_fallback_telemetry=traces)
    return rounded(result), csv_bytes


def verify_input_files(art):
    """Check original frozen evidence against its release manifest, if packaged."""
    manifest_path = art.parents[1] / "REPLICATION_MANIFEST.json"
    if not manifest_path.is_file():
        require(SOURCE_TREE and art == ART, "missing REPLICATION_MANIFEST.json")
        return 0
    manifest = json.loads(manifest_path.read_bytes())
    require(manifest["experiment_execution_sha256"]["prospective_active"] == EXECUTION, "execution hash")
    files = {r["relpath"]: r for r in manifest["files"]}
    require(len(files) == len(manifest["files"]), "duplicate manifest path")
    inputs = [B1 + "/" + name for name in ("b1a_paired_rows.csv", "b1b_paired_rows.csv", "summary.json")]
    inputs.extend(B2 + "/" + name for name in ("plan_b_facsize_compact_inputs.json", "per_run_ledger.csv",
                                              "step_telemetry_by_arm.csv", "summary.json"))
    inputs.extend(folder + "/per_run_ledger.csv" for folder in (*CAMPAIGNS, REV10))
    inputs.extend((REV10 + "/rev10_complete_compact_inputs.json", REV13 + "/rev13_exact_pairing_compact_inputs.json",
                   "codesigned_single_slot_equal_budget/paired_codesigned_rows.csv",
                   "equal_budget_single_slot_replay/paired_equal_budget_rows.csv"))
    for name in inputs:
        path = art / name
        entry = files["SC-OLH-KG/paper_artifacts/" + name]
        require(path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"], f"manifest: {name}")
    return len(inputs)


def export(outputs, dest):
    dest = dest.resolve()
    require(not dest.is_relative_to(ART.resolve()), "cannot write inside frozen evidence")
    dest.mkdir(exist_ok=True, parents=True)
    require(not any(dest.iterdir()), "output directory must be empty")
    for name, data in outputs.items():
        path = dest / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as f:
            f.write(data)


def replay(art, output_dir=None):
    check_scale()
    inputs = verify_input_files(art)
    b1 = rebuild_b1(art)
    b2, steps = rebuild_b2(art)
    outputs = {B2 + "/step_telemetry_by_arm.csv": steps}
    matches = {}
    for folder, summary in ((B1, b1), (B2, b2)):
        name = folder + "/summary.json"
        original = (art / name).read_bytes()
        compare(summary, json.loads(original), folder)
        outputs[name] = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode()
        matches[folder] = outputs[name] == original
    if output_dir is not None:
        export(outputs, output_dir)
    return dict(status="PASS", scale_invariance_regression="PASS", manifest_inputs_verified=inputs,
                b1_contrasts_verified=80, b1_streams_per_arm=172,
                b2_arms_verified=9, b2_contrasts_verified=16, b2_telemetry_rows=300,
                b2_telemetry_values_verified=300*(len(STEP_FIELDS)-2),
                b2_telemetry_source="frozen 48-stream aggregate curves, cross-checked against run summaries",
                summary_numerical_match=True, summary_byte_match=matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="optional empty directory outside the frozen inputs")
    print(json.dumps(replay(ART, parser.parse_args().output_dir), indent=2))
