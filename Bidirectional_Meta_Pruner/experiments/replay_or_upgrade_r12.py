"""Read sealed records, replay recorded decisions and write one deterministic JSON.

No solver, model fitting, online prediction, or external input. All measurements
used for grading are separated from selector inputs. Missing counterfactuals
remain missing, including the Sioux Falls Partial stream.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import block_contract
from replication_package import verify_calibration
from src.stalactite import or_upgrade as upgrade

DATA = ROOT / "replication_package" / "data"
OUTPUT = Path(__file__).with_name("or_upgrade_frozen_replay_summary.json")
HORIZONS = (48, 200, 500, 1000)
OWNERSHIPS = ("none", "train_only", "train_and_cal")
SEVERITIES = (Fraction(1, 20), upgrade.M_SEV_EXACT, Fraction(3, 20))
ARMS = ("grid", "whole", "partial")
GRID = upgrade.OPTSET_GAMMA_GRID
FULL = len(GRID) - 1
DELTA = upgrade.DELTA_EXACT


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def archives() -> tuple[dict, dict]:
    names = {
        "r12": "blocks.json.gz", "sioux": "diagnostics.json",
        "pilot": "prospective.json", "indices": "calibration_indices.json",
        "receipts": "first_receipts.json", "discovery": "discovery.json",
        "cflp": "phase1b_tracka_v2_diagnostics.json",
        "dev": "path2a_dev_gate_summary.json",
        "setup": "optionc_study2_breakeven_audit.json",
    }
    data, digests = {}, {}
    for key, name in names.items():
        raw = (DATA / name).read_bytes()
        digests[name] = hashlib.sha256(raw).hexdigest()
        data[key] = json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)
    require(data["discovery"]["first_receipts_sha256"] == digests[names["receipts"]]
            and [r["sha256"] for r in data["discovery"]["blocks"]] ==
            [r["sha256"] for r in data["receipts"]["blocks"]], "unpaired Study 2 receipts")
    # The original validator checks seals, bisection replies, masks and fees.
    b = data["r12"]
    block_contract.summarize(b["refs"], b["cal"], b["targets"], b["seals"])
    # Authenticates the projected study 2 paths and proves that all initial
    # full indices in these particular archives correspond to unverified rows.
    verify_calibration.verify()
    require(tuple(block_contract.block_data.GRID[:-1]) == GRID[:-1], "grid changed")
    return data, digests


def calibration_blocks(b: dict):
    for cal in b["cal"]:
        j = cal["block"]
        yield cal, b["refs"][60*j:60*(j+1)]


def blocks(b: dict):
    for cal, refs in calibration_blocks(b):
        j = cal["block"]
        yield cal, refs, b["targets"][48*j:48*(j+1)]


def measured(trace: list, setup: float = 0.) -> dict:
    return dict(probes=len(trace), hits=sum(t.get("hit", t["probe_status"] == "found") for t in trace),
                probe_wall_sec=math.fsum(p["wall_sec"] for p in trace),
                wall_sec=math.fsum([setup] + [p.get("step_sec", p["wall_sec"]) for p in trace]))


def pin_counts(screened: dict) -> dict:
    return dict(n_invalid_ref=screened["n_invalid_ref"],
                n_valid_wide_bracket=screened["n_valid_wide_bracket"],
                n_verified_mapped_full=screened["n_verified_mapped_full"],
                n_pinned=screened["n_pinned"], final_full=screened["hi"].count(FULL))


def sioux_search(s: dict) -> dict:
    """Price rank-stop orders using prefixes of the exhaustive recorded paths."""
    rows, k = s["cal"], s["cutoff"]["k"]
    screened = upgrade.replay_screened_whole_on_block(rows, [], k=k)
    require(screened["short_circuit_fallback"] and screened["cutoff_idx"] == s["cutoff"]["best_idx"],
            "Sioux Falls cutoff changed")
    # In this all-miss block only the initially full rows are eligible.
    # Whole finishes the first r, Partial visits all m through depth D-1.
    paths = [r["probes"] for r in sorted(rows, key=lambda r: r["i"]) if r["idx_wit"] == FULL]
    r = len(rows) + 1 - k
    require(all(row["ref_valid"] for row in rows) and len(paths) >= r
            and all([t["grid_idx"] for t in path] == [7, 11, 13, 14]
                    and all(t["probe_status"] != "found" for t in path) for path in paths),
            "Sioux Falls does not follow the full all-miss paths")
    probes = [p for row in rows for p in row["probes"]]
    whole = [t for path in paths[:r] for t in path]
    partial = [path[d] for d in range(3) for path in paths] + [path[-1] for path in paths[:r]]
    lookup = {(row["i"], p["grid_idx"]): p for row in rows for p in row["probes"]}
    deferred = upgrade.deferred_hit_df_replay(rows, lookup, k=k)
    require(deferred["cutoff_idx"] == s["cutoff"]["best_idx"], "Sioux DeferDF cutoff changed")
    return dict(note="One measured exhaustive search. Whole, Partial and DeferDF are reconstructed "
                     "rank-stop orders at recorded per-probe prices, without setup fees.",
                recorded_search=measured(probes), whole=measured(whole), partial=measured(partial),
                defer_df=measured(deferred["trace"]), defer_df_idx=deferred["cutoff_idx"],
                screened_whole=measured([]), n_unverified=screened["n_pinned"], **pin_counts(screened),
                original_idx=s["cutoff"]["best_idx"], screened_idx=screened["cutoff_idx"],
                probes_with_fixing=sum(p["n_fix"] > 0 for p in probes),
                saved_vs_exhaustive=measured(probes))


def zero_voi(b: dict, s: dict) -> dict:
    records = []
    for cal, refs, targets in blocks(b):
        whole, partial = (cal["arms"][a] for a in ("whole", "partial"))
        screened = upgrade.replay_screened_whole_on_block(refs, whole["trace"])
        require(screened["cutoff_idx"] == whole["idx"], "screened cutoff changed")
        lookup = {(p["i"], p["grid_idx"]): p for p in whole["trace"]}
        deferred = upgrade.deferred_hit_df_replay(refs, lookup)
        require(deferred["cutoff_idx"] == whole["idx"], "DeferDF cutoff changed")
        record = dict(block=cal["block"], indices=dict(cal["indices"],
                      screened_whole=screened["cutoff_idx"], defer_df=deferred["cutoff_idx"]),
                      n_unverified=screened["n_pinned"], **pin_counts(screened),
                      defer_df=measured(deferred["trace"], whole["setup_sec"]
                                        if deferred["probe_count"] else 0.),
                      defer_df_phase1_probes=deferred["phase1_probe_count"],
                      short_circuit=screened["short_circuit_fallback"])
        for name, arm in (("whole", whole), ("partial", partial)):
            record[name] = measured(arm["trace"], arm["setup_sec"])
            require(record[name]["wall_sec"] == arm["wall_sec"], "clock changed")
        kept = [p for p in whole["trace"] if refs[p["i"]]["verified_1pct"]]
        if screened["short_circuit_fallback"]:
            kept = []
        require(len(kept) == screened["probe_count"], "unexpected retained trace")
        record["screened_whole"] = measured(kept, whole["setup_sec"] if kept else 0.)
        service_delta = math.fsum(t["arms"]["whole"]["score_s"] - t["arms"]["grid"]["score_s"]
                                  for t in targets)
        record["screened_minus_grid_sec_per_job"] = (
            service_delta + record["screened_whole"]["wall_sec"]) / len(targets)
        record["shared_sec_per_job"] = math.fsum(r["shared_sec"] for r in refs) / len(targets)
        records.append(record)

    def totals(rows: list) -> dict:
        out = {key: sum(row[key] for row in rows)
               for key in ("n_invalid_ref", "n_valid_wide_bracket", "n_verified_mapped_full",
                           "n_pinned", "final_full")}
        for arm in ("whole", "partial", "screened_whole", "defer_df"):
            out[arm] = {key: sum(row[arm][key] for row in rows)
                        for key in ("probes", "hits", "wall_sec", "probe_wall_sec")}
        for arm in ("whole", "partial"):
            out["saved_vs_" + arm] = {key: out[arm][key] - out["screened_whole"][key]
                                     for key in ("probes", "wall_sec", "probe_wall_sec")}
        return out

    fallback = [r for r in records if r["short_circuit"]]
    differences = [r["screened_minus_grid_sec_per_job"] for r in records]
    sioux = sioux_search(s)
    return dict(
        clock="R12 charges setup and retained step_sec on active streams. Short circuits buy "
              "nothing. probe_wall_sec excludes setup and step overhead. DeferDF reorders fixed "
              "Whole replies with free resumption. No screening CPU is imputed.",
        screened_service_projection=dict(
            mean_screened_minus_grid_sec_per_job=fmean(differences),
            favorable_blocks=sum(d < 0 for d in differences),
            mean_shared_sec_per_job=fmean(r["shared_sec_per_job"] for r in records),
            note="Reuses Whole service at identical cutoffs, adding screened fees over 48 jobs. "
                 "Shared reference and prediction costs cancel against Grid."),
        blocks=records, identical_cutoffs=len(records), totals=totals(records),
        fallback_blocks=[r["block"] for r in fallback], fallback_totals=totals(fallback),
        nonfallback_totals=totals([r for r in records if not r["short_circuit"]]),
        sioux_falls=sioux, totals_including_sioux_replay=totals(records + [sioux]))


def study2_service(receipts: dict, s: dict, family: str) -> dict:
    pos = receipts["arm_fields"].index("y_primary")
    rows = [r for r in receipts["blocks"] if r["network"] == family and r["split"] == "test_id"]
    grid = [r for r in s["grid"] if r["family"] == family]
    require(len(rows) == len(grid) == 96 and {r["sha256"] for r in rows} ==
            {r["source_block_sha256"] for r in grid}, "unpaired grid scores")
    names = dict(cold="Cold-Start", retrieval="Nearest-Context", optset_eb="OptSet-Coord-EB")
    result = {k: fmean(r["arms"][a][pos] for r in rows) for k, a in names.items()}
    result["grid"] = fmean(r["y_primary"] for r in grid)
    return result


def cliff_audit(refs: list, prior_scores: dict) -> dict:
    bad = [r for r in refs if not r["verified_1pct"]]
    timeout = [r for r in bad if r["ref_status"].startswith("Time limit")]
    inverted = [r for r in bad if not r["ref_valid"] and r["ref_status"] == "Optimal"
                and r["l_ref"] > r["u_ref"]]
    require(len(timeout) + len(inverted) == len(bad), "unclassified failure")
    n, unit = len(refs), fmean(r["ref_wall_sec"] for r in refs)
    gain = prior_scores["retrieval"] - prior_scores["optset_eb"]
    p = len(bad) / n
    interval = binomtest(len(bad), n).proportion_ci(confidence_level=.95, method="exact")
    p_value = binomtest(len(bad), n, p=float(DELTA), alternative="greater").pvalue
    cases = {}
    for name, rate in (("r12", p), ("0.01", .01), ("0.02", .02), ("0.03", .03)):
        cases[name] = dict(
            p_fail=rate, **upgrade.classify_collapse_regime(rate, DELTA),
            cliff_probabilities={str(c): upgrade.collapse_cliff_probability(c, DELTA, rate)
                                 for c in (30, 58, 59, 60, 78, 79, 80, 98, 99, 100, 120, 200, 500)},
            kl_upper_bounds={str(c): upgrade.collapse_cliff_kl_upper_bound(c, DELTA, rate)
                             for c in (38, 59, 99)},
            sizing={str(N): upgrade.optimal_calibration_size(N, DELTA, rate, unit, gain)
                    for N in HORIZONS})
    k = upgrade.conformal_rank(60, DELTA)
    return dict(n=n, n_unverified=len(bad), p_fail=p,
                clopper_pearson_95=list(interval), one_sided_p_value_vs_delta=p_value,
                interpretation="Under an iid Bernoulli model for R12 policy pinning, the point "
                               "estimate exceeds 5%. The exact one-sided test does not establish "
                               "supercriticality at 5%. Pinning is a proxy for full-index failure.",
                timeout_count=len(timeout),
                timeout_rate=len(timeout)/n, timeout_median_gap=median(
                    r["u_ref"]/r["l_ref"]-1 for r in timeout),
                optimal_inversions=len(inverted), inversion_rate=len(inverted)/n,
                inversion_ulps=[(r["l_ref"]-r["u_ref"])/math.ulp(r["l_ref"]) for r in inverted],
                delta=float(DELTA), n_cal=60, k=k, max_allowed_misses=60-k, critical_misses=61-k,
                ref_cost_sec=unit, gain_per_job_sec=gain, cases=cases,
                sizing_basis="Sensitivity only. R12 mean reference clock and Study 2B ID "
                             "retrieval minus OptSet-Coord-EB service. No selector uses this gain. "
                             "The asymptotic limit permits local sawtooth decreases.")


def fixing(refs: list, idx: int) -> float:
    p = np.clip([r["p"] for r in refs], upgrade.PROB_CLAMP, 1 - upgrade.PROB_CLAMP)
    return float(np.mean(np.abs(np.log(p / (1-p))) >= GRID[idx] - upgrade.EPS_FP))


def restricted_ratios(row: dict, arm: dict) -> tuple[Fraction, Fraction] | None:
    """Bound z*_R/z* using the stored IEEE inputs exactly, conditional on valid bounds."""
    if not arm["n_fixed_binaries"]:
        return Fraction(1), Fraction(1)
    if not row["ref_valid"] or not 0 < row["l_ref"] <= row["u_ref"] < math.inf:
        return None
    upper = min(arm["u_final"], row["u_ref"]) if arm["witness_retained"] else arm["u_final"]
    if upper < row["l_ref"] or (arm["l_final"] is not None and arm["l_final"] > upper):
        return None
    lo = max(Fraction(1), Fraction(arm["l_final"] or 0) / Fraction(row["u_ref"]))
    hi = Fraction(upper) / Fraction(row["l_ref"])
    return (lo, hi) if lo <= hi else None


def loss(ratio: Fraction, severity: Fraction) -> Fraction:
    return min(Fraction(1), max(Fraction(0), (ratio - 1 - upgrade.R_CUT_EXACT) / severity))


def realized(rows: list, arm: str, severity: Fraction) -> dict:
    """All final incumbents vs archived reference incumbents, plus bounds on true loss."""
    losses, lower, upper = [], [], []
    unavailable = 0
    for row in rows:
        a = row["arms"][arm]
        losses.append(loss(Fraction(a["u_final"]) / Fraction(row["u_ref"]), severity))
        ratios = restricted_ratios(row, a)
        if ratios is None:
            unavailable += 1
            lo, hi = Fraction(0), Fraction(1)
        else:
            lo, hi = (loss(r, severity) for r in ratios)
        lower.append(lo)
        upper.append(hi)
    return dict(n=len(rows), mean_incumbent_loss=fmean(losses),
                positive=sum(x > 0 for x in losses), saturated=sum(x >= 1 for x in losses),
                n_unavailable_restricted_brackets=unavailable,
                mean_restricted_optimum_loss_bracket=[fmean(lower), fmean(upper)])


def target37(targets: list, severity: Fraction) -> dict:
    row = next(r for r in targets if r["block"] == 1 and r["i"] == 37)
    arms = {}
    for name, a in row["arms"].items():
        ratios = restricted_ratios(row, a)
        require(ratios is not None and a["primary_quality_label"] == "BAD",
                "Target 37 restricted bounds or quality label changed")
        bracket = [loss(r, severity) for r in ratios]
        ratio = Fraction(a["u_final"]) / Fraction(row["u_ref"])
        terminal = loss(ratio, severity)
        first = a["primary_receipt"]["incumbent_u"]
        # First-claim delivery uses the online 2% excess and d*M scale. The
        # historical terminal statistic uses 1% excess and M, as in calibration.
        delivery = [loss(Fraction(first) / Fraction(z) / upgrade.D_RESTRICTED_EXACT, severity)
                    for z in (row["u_ref"], row["l_ref"])]
        arms[name] = dict(idx=a["idx"], score_s=a["score_s"], u_final=a["u_final"],
                          l_final=a["l_final"], relative_gap=float(ratio - 1),
                          relative_gap_exact=str(ratio - 1), loss=float(terminal),
                          loss_exact=str(terminal), restricted_ratio_lower=float(ratios[0]),
                          restricted_ratio_bracket_exact=list(map(str, ratios)),
                          restricted_optimum_loss_bracket_exact=list(map(str, bracket)),
                          first_claim_u=first, first_claim_delivery_loss_bracket_exact=list(
                              map(str, delivery)))
    return dict(l_ref=row["l_ref"], u_ref=row["u_ref"], arms=arms,
                note="Rational endpoints use the exact stored binary values. Terminal loss "
                     "uses 1% excess over u_ref. First-claim delivery loss uses 2% excess "
                     "over z* scaled by (102/101)M. All three historical claims were BAD.")


def archived_delivery(rows: list, arm: str) -> dict:
    """Apply the new loss to archived first claims and keep terminal tails separate."""
    first_gaps, final_gaps, upper = [], [], []
    unavailable = 0
    for row in rows:
        a = row["arms"][arm]
        receipt = a["primary_receipt"]
        final_gaps.append(Fraction(a["u_final"]) / Fraction(row["u_ref"]) - 1)
        first = receipt["incumbent_u"] if receipt else None
        if first is not None:
            first_gaps.append(Fraction(first) / Fraction(row["u_ref"]) - 1)
        valid = row["ref_valid"] and (first is None or first >= row["l_ref"])
        unavailable += int(first is not None and not valid)
        upper.append(upgrade.ub_crc_online_delivery_loss(
            first, row["l_ref"] if valid else None, issued=receipt is not None))

    def tails(gaps: list) -> dict:
        return dict(n=len(gaps), worst_relative_gap=float(max(gaps)),
                    count_above_pct={str(p): sum(g > Fraction(p, 100) for g in gaps)
                                     for p in (5, 10, 50, 100)})

    return dict(first_claim=tails(first_gaps), terminal=tails(final_gaps),
                first_claim_unavailable_bounds=unavailable,
                mean_first_claim_delivery_loss_upper=upgrade._round_unit_up(
                    sum(map(Fraction, upper)) / len(rows)))


def calibrated(refs: list, indices: list, probes: dict, severity: Fraction,
               alpha: Fraction = upgrade.ALPHA_EXACT, r_cut: Fraction = upgrade.R_CUT_EXACT) -> dict:
    curves = [upgrade.compute_ub_crc_loss_curve(
        row["l_ref"], row["u_ref"], row["ref_valid"], idx, probes.get(row["i"], ()),
        m_sev=severity, r_cut=r_cut) for row, idx in zip(refs, indices, strict=True)]
    return upgrade.calibrate_ub_crc(np.stack(curves), alpha)


def crc_block(cal: dict, refs: list, targets: list, severity: Fraction) -> dict:
    indices = [upgrade.witness_grid_index_unconditional(row["p"], row["y_ref"]) for row in refs]
    require(all(j == r["idx_wit"] for j, r in zip(indices, refs) if r["verified_1pct"]),
            "strict witness map differs from sealed verified witnesses")
    probes = defaultdict(list)
    for name in ("whole", "partial"):
        for p in cal["arms"][name]["trace"]:
            if p["u_best"] is not None:
                require(p["feasible"] and p["audit"]["valid"] and not p["overdue"],
                        "invalid probe witness")
                probes[p["i"]].append((p["grid_idx"], p["u_best"]))
    witness = calibrated(refs, indices, {}, severity)
    probed = calibrated(refs, indices, probes, severity)
    require(probed["idx"] <= witness["idx"], "probe dominance failure")
    result = dict(block=cal["block"], n_probe_witnesses=sum(map(len, probes.values())),
                  risk_at_witness=witness["emp_risk_upper_at_idx"],
                  risk_at_probed=probed["emp_risk_upper_at_idx"],
                  realized={name: realized(targets, name, severity) for name in ARMS})
    for key, idx in (("binary_grid", cal["indices"]["grid"]),
                     ("binary_whole", cal["indices"]["whole"]),
                     ("ub_crc_witness", witness["idx"]), ("ub_crc_probed", probed["idx"])):
        result["idx_" + key] = idx
        result["gamma_" + key] = GRID[idx] if idx < FULL else None
        observed = next((name for name in ARMS if cal["indices"][name] == idx), None)
        masks = ([t["arms"][observed] for t in targets] if observed else [])
        actual = fmean(a["n_fixed_binaries"] / len(a["mask"]) for a in masks) if masks else None
        result["fixing_" + key] = dict(
            expected_fraction=fixing(refs, idx), target_fraction=actual,
            n_observed_masks=len(masks), matched_arm=observed)
    return result


def sioux_crc(s: dict, severity: Fraction) -> dict:
    refs = s["cal"]
    # These rows lack p. For unknown witness indices, even giving every primal
    # the most favorable possible location yields a test for forced fallback.
    available = [r["idx_wit"] if r["verified_1pct"] else None for r in refs]
    found = {r["i"]: [(p["grid_idx"], p["u_best"]) for p in r["probes"]
                      if p["probe_status"] == "found" and not p["overdue"]] for r in refs}
    optimistic = {r["i"]: [(0, p["u_best"]) for p in r["probes"]] for r in refs}
    witness = calibrated(refs, available, {}, severity)
    probed = calibrated(refs, available, found, severity)
    best = calibrated(refs, [0]*len(refs), optimistic, severity)
    require(best["idx"] == FULL, "unknown Sioux Falls probabilities could affect cutoff")
    return dict(idx_binary_grid=s["cutoff"]["idx_wit"], idx_binary_whole=s["cutoff"]["best_idx"],
                idx_ub_crc_witness=witness["idx"], idx_ub_crc_probed=probed["idx"],
                idx_even_if_all_witnesses_at_zero=best["idx"],
                optimistic_risk_before_full=float(best["emp_risk_upper_curve"][-2]))


def tail_matched_r12(b: dict, expected_loss_blocks: list[dict]) -> dict:
    """Witness-only stress test, with the same evidence for direct binary calibration."""
    n, margin = 60, Fraction(1, 100)
    alpha = upgrade.ub_crc_aligned_binary_alpha(n, margin_s=margin)
    before = {r["block"]: r["idx_ub_crc_witness"] for r in expected_loss_blocks}
    records = []
    for cal, refs in calibration_blocks(b):
        indices = [upgrade.witness_grid_index_unconditional(r["p"], r["y_ref"]) for r in refs]
        matched = calibrated(refs, indices, {}, upgrade.M_SEV_EXACT, alpha=alpha)
        binary = calibrated(refs, indices, {}, Fraction(0), alpha=DELTA,
                            r_cut=upgrade.R_CUT_EXACT + margin)
        require(binary["idx"] <= matched["idx"], "direct binary tail comparison violated")
        records.append(dict(block=cal["block"], idx_ub_crc_witness=matched["idx"],
                            idx_direct_binary_at_r_cut_plus_s=binary["idx"],
                            risk_at_12=float(matched["emp_risk_upper_curve"][12])))
    changes = {f"B{r['block']}": f"{before[r['block']]} -> {r['idx_ub_crc_witness']}"
               for r in records if before[r["block"]] != r["idx_ub_crc_witness"]}
    return dict(n_cal=n, alpha=float(alpha), alpha_exact=str(alpha), margin_s=float(margin),
                m_sev=float(upgrade.M_SEV_EXACT),
                witness_index_changes_from_alpha_0_05=changes, blocks=records,
                note="At s=1%, a 2% binary delivery guarantee also requires a zero restricted "
                     "gap. The changes compare UB-CRC witness indices at alpha=5% with "
                     "the tail-matched alpha on the same archive and severity scale.")


def sharp_tail_events(n_cal: int) -> list[dict]:
    events = []
    for pct in (1, 5, 10):
        row = upgrade.ub_crc_sharp_tail_metadata(n_cal, Fraction(pct, 100))
        events.append(dict(excess_above_rcut=float(row["excess_above_rcut"]),
                           restricted_opt_gap_threshold=float(row["restricted_opt_gap_threshold"]),
                           online_delivery_gap_threshold=float(row["online_delivery_gap_threshold"]),
                           sharp_tail_bound=upgrade._round_unit_up(row["sharp_tail_bound"]),
                           exact={key: str(value) for key, value in row.items()}))
    return events


def crc_audit(b: dict, s: dict) -> dict:
    gaps = [Fraction(r["u_ref"]) / Fraction(r["l_ref"]) - 1 for r in s["cal"]]
    wide = [g for g in gaps if g > upgrade.R_CUT_EXACT]
    cases = {}
    for sev in SEVERITIES:
        records = [crc_block(*args, sev) for args in blocks(b)]
        case = dict(blocks=records, sioux_falls=sioux_crc(s, sev),
                    realized_all_targets={a: realized(b["targets"], a, sev) for a in ARMS},
                    block_1_target_37=target37(b["targets"], sev))
        for variant in ("witness", "probed"):
            rescued = [r["block"] for r in records if r["idx_binary_whole"] == FULL
                       and r["idx_ub_crc_" + variant] < FULL]
            case["rescued_" + variant] = rescued
            case["n_rescued_" + variant] = len(rescued)
        cases[f"{float(sev):.2f}"] = case
    def tails(offset: Fraction) -> dict:
        return {str(n): {
            gap: str(upgrade.ub_crc_sharp_tail_bound(n, excess_tau=Fraction(gap) - offset))
            for gap in ("0.02", "0.06", "0.11")} for n in (59, 99)}

    return dict(alpha=float(upgrade.ALPHA_EXACT), r_cut=float(upgrade.R_CUT_EXACT), severity=cases,
                sharp_tail_events={str(n): sharp_tail_events(n) for n in (59, 99)},
                sharp_tail_bounds=tails(Fraction(0)),
                sharp_tail_bounds_total_gap=tails(upgrade.R_CUT_EXACT),
                tail_matched_r12=tail_matched_r12(b, cases["0.10"]["blocks"]),
                archived_delivery={a: archived_delivery(b["targets"], a) for a in ARMS},
                n_target_invalid_brackets=sum(not r["ref_valid"] for r in b["targets"]),
                sioux_falls=dict(n=len(gaps), n_wide=len(wide), median_gap=float(median(gaps)),
                                 wide_range=[float(min(wide)), float(max(wide))]),
                conventions=[
                    "sharp_tail_events pairs z*_R/z* > 1.01+s with the subset "
                    "{issued, U/z* > 1.02+(102/101)s}. Thresholds are strict ratios. "
                    "Exact fractions govern the events. Displayed bounds round upward. "
                    "At n=59, s=0.01 the 1/3 bound covers delivery gaps above ~3.0099%. "
                    "The expected-loss contract alone gives no 2% binary delivery guarantee.",
                    "Both legacy tables describe the restricted optimum at alpha=1/20 and "
                    "m_sev=1/10. sharp_tail_bounds uses excess s above 1+r_cut. "
                    "sharp_tail_bounds_total_gap uses the restricted relative gap r_cut+s.",
                    "Null gamma is the unrestricted domain. Probed pools both recorded "
                    "R12 streams with audited u_best. This retrospective evidence pool "
                    "does not represent an independently purchased probing policy.",
                    "Expected fixing uses all 60 calibration probability vectors. Actual "
                    "target masks exist only at recorded cutoffs. No target p is archived.",
                    "Archived delivery scores historical binary arms only. Gaps compare to "
                    "u_ref. Mean first-claim loss uses m_sev=1/10, zero when unissued and "
                    "one for missing or inconsistent bounds on an issued claim.",
                    "Realized incumbent loss compares u_final to u_ref on all targets. "
                    "Restricted optimum loss uses endpoint brackets, [0,1] if invalid or inverted, "
                    "and zero on full domains. Timeouts do not identify exact optima.",
                    "Sioux Falls lacks p. Only saved witnesses count. A separate optimistic "
                    "check gives all incumbents, even late probes, index zero."])


def reversal_audit(b: dict, zero: dict) -> dict:
    """Keep the paired measurements separate from the conditional model."""
    by_row = defaultdict(list)
    times = defaultdict(list)
    post_hit = defaultdict(list)
    for cal in b["cal"]:
        for arm in ("whole", "partial"):
            for t in cal["arms"][arm]["trace"]:
                times[t["feasible"]].append(t["wall_sec"])
                if arm == "whole":
                    history = by_row[cal["block"], t["i"]]
                    if any(history):
                        post_hit[t["feasible"]].append(t["wall_sec"])
                    history.append(t["feasible"])
    hit, miss = fmean(times[True]), fmean(times[False])
    w, p = (zero["totals"][a] for a in ("whole", "partial"))
    saved_hits = w["hits"] - p["hits"]
    extra_misses = (p["probes"] - w["probes"]) + saved_hits
    paired_reversals = sum(r["partial"]["probes"] < r["whole"]["probes"]
                           and r["partial"]["wall_sec"] > r["whole"]["wall_sec"]
                           for r in zero["blocks"])
    observed = dict(whole_calls=w["probes"], partial_calls=p["probes"],
                    whole_wall=w["wall_sec"], partial_wall=p["wall_sec"],
                    within_block_reversals=paired_reversals, n_blocks=len(zero["blocks"]),
                    whole_post_hit_calls=dict(misses=len(post_hit[False]), hits=len(post_hit[True]),
                                              mean_miss_sec=fmean(post_hit[False])),
                    partial_minus_whole_sec=p["wall_sec"]-w["wall_sec"],
                    hits_saved=saved_hits, extra_misses=extra_misses,
                    critical_ratio_at_pooled_prices=saved_hits/extra_misses,
                    pooled_price_delta_sec=extra_misses*miss-saved_hits*hit,
                    reversal_detected=p["probes"] < w["probes"] and p["wall_sec"] > w["wall_sec"])
    depth = 4
    counts = [0]*(depth+1)
    for outcomes in by_row.values():
        if len(outcomes) == depth:
            counts[outcomes.index(True) if any(outcomes) else depth] += 1
    pmf = [v/sum(counts) for v in counts]
    scenarios = []
    for cal, refs in calibration_blocks(b):
        if cal["block"] not in zero["fallback_blocks"]:
            continue
        v = sum(not row["ref_valid"] for row in refs)
        m = sum(row["ref_valid"] and row["idx_wit"] == FULL for row in refs)
        r = len(refs) + 1 - upgrade.conformal_rank(len(refs), DELTA) - v
        model = upgrade.stochastic_call_vs_clock_comparison(m, r, depth, pmf, hit, miss)
        if not math.isfinite(model["critical_ratio"]):
            model["critical_ratio"] = None
        for arm in ("whole", "partial"):
            require(model["all_miss_" + arm + "_calls"] == len(cal["arms"][arm]["trace"]),
                    "unexpected all-miss count")
        scenarios.append(dict(block=cal["block"], m=m, r=r, v=v, **model))
    return dict(observed=observed, mu_hit=hit, mu_miss=miss, cost_ratio=miss/hit,
                n_hit=len(times[True]), n_miss=len(times[False]), D=depth,
                first_hit_counts=counts, q_hit_depth_pmf=pmf, conditional_models=scenarios,
                model_reversal_blocks=[a["block"] for a in scenarios if a["reversal_detected"]],
                assumptions="Pooled probe wall_sec prices. Illustrative first-hit frequencies "
                            "from complete four-call Whole records, including nonfallback blocks. "
                            "Whole prices subsequent calls as hits, Partial drops that row. "
                            "DeferDF pauses immediately at the first hit. A null ratio means "
                            "no extra misses. Actual fallback trials had no hits. Reversal was "
                            "observed only after pooling blocks. Pooled prices account for "
                            "only part of the observed wall difference.")


def selector_plans(data: dict) -> dict:
    """Build plans without passing any service or grading records into a decision."""
    cflp = data["cflp"]["stage2_archive_receipts"].values()
    dev = data["dev"]["grid_summaries"]
    plans = {"study1_cflp": dict(
        train_setup_sec=fmean(r["offline_costs"]["train_archive_sec"] for r in cflp),
        cal_setup_sec=fmean(r["offline_costs"]["cal_archive_sec"] for r in cflp),
        mean_lp_gap=fmean(r["timing_and_structure"]["pure_lp_gap_to_Uref"]["mean"]
                          for r in dev))}
    for family in ("mcnf_b", "mmcn_p1"):
        setups = data["setup"]["families"][family]["archives"]
        train = fmean(r["s1_60_trn_refs_sec"] for r in setups)
        cal = fmean(r["s1_120_refs_sec"] for r in setups) - train
        # The two ID archives have separate calibration brackets. Keep both.
        for a in (0, 1):
            rows = [t for t in data["indices"] if (t[0], t[1]) == (family, a)]
            require(len(rows) == 60, "missing Study 2 calibration rows")
            plans[f"study2_{family}_{a}"] = dict(
                train_setup_sec=train, cal_setup_sec=cal,
                stage2_n_unverified=sum(t[4] == FULL for t in rows))
    # Both subsequent studies reused the initial MMCN_P1 predictor.
    train = data["setup"]["families"]["mmcn_p1"]["archives"][0]["s1_60_trn_refs_sec"]
    external = data["sioux"]["cal"]
    plans["sioux_falls"] = dict(train_setup_sec=train, cal_setup_sec=150.*len(external),
                                stage2_n_unverified=sum(not r["verified_1pct"] for r in external),
                                stage2_grid_fix_frac=0.)
    pilot = data["pilot"]["ref"]
    for cal, rows in calibration_blocks(data["r12"]):
        idx = sorted(t["idx_wit"] for t in rows)[upgrade.conformal_rank(len(rows), DELTA)-1]
        plans[f"r12_b{cal['block']}"] = dict(
            train_setup_sec=train, cal_setup_sec=math.fsum(r["shared_sec"] for r in pilot),
            p_fail_ref=fmean(not r["verified_1pct"] for r in pilot),
            stage2_n_unverified=sum(not r["verified_1pct"] for r in rows),
            stage2_grid_fix_frac=fixing(rows, idx))
    return plans


def study2_screened_fee(rows: list) -> float:
    """The sealed projection charges complete bisections, one price per row."""
    k = upgrade.conformal_rank(len(rows), DELTA)
    state = upgrade.zero_voi_screen_indices(
        [dict(ref_valid=True, verified_1pct=t[4] < FULL, idx_wit=t[4]) for t in rows], FULL, k)
    lo, hi = state["lo"], state["hi"]
    fees = []
    for i in sorted(range(len(rows)), key=lambda i: (-hi[i], i)):
        if sorted(lo)[k-1] == sorted(hi)[k-1]:
            break
        if lo[i] < hi[i]:
            lo[i] = hi[i] = rows[i][5]
            fees.append(rows[i][6])
    require(sorted(hi)[k-1] == sorted(t[5] for t in rows)[k-1],
            "cannot reuse Study 2 EB services at a changed cutoff")
    return math.fsum(fees)


def observed_menus(data: dict, zero: dict) -> dict:
    """Service means and acquisition charges for the menus actually observed."""
    menus = {}
    cells = [v for k, v in data["cflp"]["per_cell_arm_diagnostics"].items() if k.endswith("__ID")]
    menus["study1_cflp"] = dict(
        cold=(fmean(c["Online-Cold"]["Y_stat_mean"] for c in cells), 0.),
        retrieval=(fmean(c["NearestContext-LPComp"]["Y_stat_mean"] for c in cells), 0.))
    receipts, external = data["receipts"], data["sioux"]
    pos = receipts["arm_fields"].index("y_primary")
    for family in ("mcnf_b", "mmcn_p1"):
        for a in (0, 1):
            rows = [r for r in receipts["blocks"] if r["network"] == family
                    and r["split"] == "test_id" and r["archive"] == a]
            grids = [r for r in external["grid"] if r["family"] == family and r["archive_id"] == a]
            require(len(rows) == len(grids) == 48, "missing matched ID services")
            cal = [t for t in data["indices"] if (t[0], t[1]) == (family, a)]
            eb_service = fmean(r["arms"]["OptSet-Coord-EB"][pos] for r in rows)
            menus[f"study2_{family}_{a}"] = dict(
                cold=(fmean(r["arms"]["Cold-Start"][pos] for r in rows), 0.),
                retrieval=(fmean(r["arms"]["Nearest-Context"][pos] for r in rows), 0.),
                grid=(fmean(r["y_primary"] for r in grids), 0.),
                optset_eb=(eb_service, math.fsum(t[6] for t in cal)),
                screened_whole=(eb_service, study2_screened_fee(cal)))
    menus["sioux_falls"] = {
        name: (fmean(r["arms"][a]["y_primary"] for r in external["target"]), 0.)
        for name, a in (("cold", "cold"), ("grid", "wit"), ("screened_whole", "opt"))}
    for cal, _, targets in blocks(data["r12"]):
        b = cal["block"]
        menus[f"r12_b{b}"] = dict(
            grid=(fmean(t["arms"]["grid"]["score_s"] for t in targets), 0.),
            screened_whole=(fmean(t["arms"]["whole"]["score_s"] for t in targets),
                            zero["blocks"][b]["screened_whole"]["wall_sec"]))
    return menus


def realized_setup_costs(data: dict, plans: dict) -> dict:
    """Grade using realized reference costs only after decisions are fixed."""
    out = {name: [plan["train_setup_sec"], plan["cal_setup_sec"]] for name, plan in plans.items()}
    for family in ("mmcn_p1", "mcnf_b"):
        for archive in data["setup"]["families"][family]["archives"]:
            key = f"study2_{family}_{archive['archive_id']}"
            train = archive["s1_60_trn_refs_sec"]
            out[key] = [train, archive["s1_120_refs_sec"] - train]
    out["sioux_falls"][1] = math.fsum(r["ref_wall_sec"] for r in data["sioux"]["cal"])
    for cal, refs in calibration_blocks(data["r12"]):
        out[f"r12_b{cal['block']}"][1] = math.fsum(r["shared_sec"] for r in refs)
    return out


def selector_decisions(data: dict, selector: upgrade.ExAntePolicySelector) -> tuple[dict, dict]:
    """Freeze all three choices per scenario before accessing target outcomes."""
    plans = selector_plans(data)
    decisions = {}
    pilot = data["pilot"]
    # No training-fold MCNF LP/fixing and service forecasts were sealed.
    # Evaluate the conservative missing-signal action and a separate, explicit
    # upper endpoint of possible benefits. Neither is fitted to target scores.
    for name, plan in plans.items():
        rows = []
        for N in HORIZONS:
            for ownership in OWNERSHIPS:
                ctx = upgrade.ExAnteContext(**plan, horizon_N=N, refs_owned=ownership)
                strict = selector.select(ctx)
                optimistic = replace(
                    ctx, mean_lp_gap=plan.get("mean_lp_gap", math.nextafter(
                        selector.lp_gap_tight_thresh, math.inf)),
                    oof_expected_fix_frac=selector.min_expected_fix_frac,
                    est_loc_service_sec=0.,
                    stage2_est_probe_cost_per_job=(
                        pilot["cutoff"]["policy_wall_sec"]["full"]/N if name.startswith("r12") else 0.),
                    stage2_est_probe_service_gain=ctx.score_cap_sec)
                high = selector.select(optimistic)
                low = selector.select(replace(optimistic, stage2_est_probe_service_gain=0.))
                rows.append(dict(N=N, ownership=ownership, policy=strict.policy,
                                 reason=strict.reason, unpaid_setup_per_job=strict.unpaid_setup_per_job,
                                 optimistic_policy=high.policy, optimistic_reason=high.reason,
                                 no_probe_gain_policy=low.policy, no_probe_gain_reason=low.reason))
        decisions[name] = rows
    return plans, decisions


def selector_audit(data: dict, zero: dict) -> dict:
    selector = upgrade.ExAntePolicySelector()
    plans, decisions = selector_decisions(data, selector)
    menus = observed_menus(data, zero)
    costs = realized_setup_costs(data, plans)
    counters = defaultdict(Counter)
    for name, rows in decisions.items():
        for row in rows:
            train, cal = costs[name]
            unpaid_train = train if row["ownership"] == "none" else 0.
            unpaid_cal = cal if row["ownership"] != "train_and_cal" else 0.
            localization_setup = (unpaid_train + unpaid_cal) / row["N"]
            scores = {}
            for arm, (service, fee) in menus[name].items():
                setup = localization_setup
                if arm == "cold":
                    setup = 0.
                elif arm == "retrieval":
                    setup = unpaid_train / row["N"]
                scores[arm] = service + setup + fee / row["N"]
            row["winners"] = [a for a, v in scores.items() if v == min(scores.values())]
            row["winner_loss_sec"] = min(scores.values())
            for key in ("policy", "optimistic_policy", "no_probe_gain_policy"):
                choice = row[key]
                match = None
                if choice in scores:
                    selected = scores[choice]
                    if row[key.replace("policy", "reason")] == "fallback_zero_voi":
                        # This outside service was selected *after* buying the brackets.
                        selected = menus[name][choice][0] + localization_setup
                    match = selected == row["winner_loss_sec"]
                    row[key + "_regret_sec"] = selected - row["winner_loss_sec"]
                row[key + "_agrees"] = match
                counters[key]["unobserved" if match is None else "match" if match else "miss"] += 1
    return dict(version="v1", thresholds=asdict(selector), defaults=asdict(upgrade.ExAnteContext()),
                planning_inputs=plans, realized_train_cal_sec=costs,
                service_and_fee_sec=menus, decisions=decisions,
                comparisons=dict(counters),
                study2_service_means_sec={family: study2_service(
                    data["receipts"], data["sioux"], family) for family in ("mcnf_b", "mmcn_p1")},
                interpretation=[
                    "Conditional diagnostics, not an estimate of prospective selector accuracy. "
                    "No MCNF training-fold LP gap, OOF fixing fraction or service forecasts "
                    "are available. Missing training forecasts trigger abstention.",
                    "CFLP uses independent development LP gaps and mean archive clocks. Study 2 "
                    "uses mean reference setup and per-archive initial full counts. Sioux Falls "
                    "uses the reference cap and transferred training cost. R12 uses pilot shared "
                    "cost and failure rate, then own brackets and pre-probe Grid fixing.",
                    "Sensitivity assumes missing training signals just pass both gates and "
                    "localization takes zero seconds. Probe gain ranges from zero to the cap. "
                    "R12 uses the pilot full fee, missing fees default to zero for this scenario.",
                    "Scores compare recorded menus only, adding realized unpaid reference setup "
                    "and acquisition fees divided by N. A Stage 2 abstention still pays setup. "
                    "No model-fit costs are imputed. Screened services reuse equal-cutoff "
                    "Study 2 EB, Whole or Sioux opt. Null agreement means the selected service "
                    "was not measured. R12 had no outside arm."])


def main() -> None:
    data, digests = archives()
    b, s = data["r12"], data["sioux"]
    zero = zero_voi(b, s)
    summary = dict(
        input_sha256=digests, zero_voi_r12_replay=zero,
        collapse_cliff_audit=cliff_audit(b["refs"], study2_service(data["receipts"], s, "mmcn_p1")),
        ub_crc_r12_replay=crc_audit(b, s),
        stochastic_reversal_audit=reversal_audit(b, zero),
        ex_ante_selector_audit=selector_audit(data, zero))
    OUTPUT.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.name}. Matched {zero['identical_cutoffs']} Whole cutoffs.")


if __name__ == "__main__":
    main()
