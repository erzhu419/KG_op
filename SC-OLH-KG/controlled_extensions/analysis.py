"""Scheduled reduction for the two prespecified supplemental diagnostic families.

python -B -m controlled_extensions.analysis --root DIR --run-sha SHA --seal TRUTH_SHA --output FILE

Use a trusted private Store and an independently retained truth seal. No fitting,
dispatch, model restoration, imputation, or partial-panel analysis. A failed
attempt remains in the Store and precludes a result. Small pure helpers accept
synthetic values for unit tests.
"""
import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import io
import json
import math
from pathlib import Path
import statistics as stats

from . import contract as c
from . import execution as e

GRID = "OPSD_EuroGrid"
FAC = "FACSIZE-Ext"
COMPACT = "24860b0b723b3bb30ffec3c1ee594ccd9490406bc2b6c86fd03986db16f0e4f1"
STRUCTURAL = tuple((arm, c.REFERENCES[0]) for arm in c.STRUCTURE)
BRANCHES = {name: (c.FAC_REFERENCES[i], c.FALLBACK[i], c.FAC_REFERENCES[i+2])
            for i, name in enumerate(("warm", "cold"))}
FALLBACK = tuple(pair for a, b, d in BRANCHES.values() for pair in ((a, b), (b, d)))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(x):
    _require(type(x) in (float, int) and math.isfinite(x), "Invalid measurement")
    return x


def _cost(cell, value):
    value = _finite(value)
    # Plan B stabilizes each stream before averaging the two streams of a task.
    return float(f"{value:.12g}") if cell.family == FAC else value


@lru_cache(maxsize=None, typed=True)
def _risk(prob, n):
    """Per-policy exact audit interval. Never pool reused draws as independent."""
    from scipy.stats import beta
    _require(type(n) is int and n in (2000, 8000), "Invalid audit size")
    k = round(_finite(prob) * n)
    _require(0 <= k <= n and abs(prob - k/n) < 1e-12, "Invalid audit proportion")
    lo = float(beta.ppf(.025, k, n-k+1)) if k else 0.
    hi = float(beta.ppf(.975, k+1, n-k)) if k < n else 1.
    label = ("confidently_safe" if hi <= .05 else
             "confidently_unsafe" if lo > .05 else "boundary_ambiguous")
    return dict(n=n, violations=k, probability=prob, ci95=[lo, hi], classification=label)


@dataclass(frozen=True)
class Observation:
    cell: c.Cell
    arm: str
    loss: float
    anchor: float
    anchor_prob: float
    operating_prob: float
    law_prob: float | None
    slot: int | None
    verification: int
    online_seconds: float
    csv_loss: float | None = None
    # FACSIZE only. Historical logs do not identify actual changes of query index.
    telemetry: tuple | None = None

    @property
    def certified(self):
        return self.slot is not None

    @property
    def n(self):
        return 8000 if self.cell.family == GRID else 2000

    def check(self):
        _require(type(self.verification) is int and (self.slot is None or type(self.slot) is int)
                 and self.verification in {0: (112, 240), 1: (240,), 2: (380,),
                                          None: (112, 240, 380)}.get(self.slot, ()), "Invalid slot fee")
        _require(_finite(self.online_seconds) >= 0 and math.isfinite(_finite(self.loss) - _finite(self.anchor)),
                 "Invalid loss or wall time")
        _require(self.certified or (self.loss, self.operating_prob) == (self.anchor, self.anchor_prob),
                 "Abstention must operate the anchor")
        _require((self.law_prob is not None) == (self.cell.family == GRID and self.certified),
                 "Wrong verification-law audit coverage")
        for p in (self.anchor_prob, self.operating_prob, self.law_prob):
            if p is not None:
                _risk(p, self.n)
        _require(self.anchor_prob is not None and self.operating_prob is not None, "Missing operating audit")
        if self.cell.family == FAC:
            _require(abs(_finite(self.csv_loss)-self.loss) <= 5.01e-9 and self.telemetry is not None,
                     "Missing or inconsistent FACSIZE CSV loss or telemetry")
        return self


def _steps(arm, steps):
    if arm not in c.FALLBACK:
        _require(steps == [], "Unexpected fallback steps")
        return None
    _require(len(steps) == 60, "Incomplete fallback steps")
    from .worker import step_changes
    triggers = index_changes = policy_changes = model_changes = 0
    for item in steps:
        index, policy, model = step_changes(item)
        triggers += item["fallback"]
        index_changes += index
        policy_changes += policy
        model_changes += model
    return triggers, triggers, index_changes, policy_changes, model_changes


def _audit(audit, n, split, *, historical=False):
    obj, prob = audit["mc_objective_mean"], audit["mc_violation_prob"]
    if obj is None:
        _require(historical and split == "verification" and n == 8000
                 and audit.get("objective_not_retained") is True, "Missing audit objective")
    else:
        _finite(obj)
        _require(not audit.get("objective_not_retained"), "Contradictory audit objective")
    risk = _risk(prob, n)
    _require(audit.get("n_audit_samples", n) == n and audit.get("audit_split", split) == split
             and audit.get("mc_violation_count", risk["violations"]) == risk["violations"]
             and audit.get("safety_audit_class", risk["classification"]) == risk["classification"],
             "Inconsistent audit metadata")
    for key, value in zip(("mc_viol_ci95_lo", "mc_viol_ci95_hi"), risk["ci95"]):
        _require(abs(_finite(audit.get(key, value))-value) <= 1e-10, "Inconsistent audit interval")
    return obj, prob


def _new(packet, arm, cell, verification, truth, meta, seconds, request_keys, *, historical_law=False):
    """Cross-check the decoded truth payload with the sealed compact records."""
    certified, slot = verification["certified"], verification["selected"]
    _require((packet["arm"], packet["cell"], packet["stage"]) == (arm, cell, "truth")
             and packet["certified"] == certified and packet["selected_slot"] == slot
             and certified is (slot is not None) and packet["fees"] == meta["fees"]
             and packet["counts"] == meta["counts"] == {k: truth[k] for k in ("operating", "law")},
             "Truth disagrees with sealed receipts")
    n = 8000 if cell.family == GRID else 2000
    anchor = _audit(packet["anchor_audit"], n, "audit")
    primary = _audit(packet["primary_audit"], n, "audit")
    deployed, law = packet["deployed_audit"], packet["verification_law_audit"]
    _require((deployed is not None) == certified and (law is not None) == (certified and cell.family == GRID),
             "Wrong audited policies or distributions")
    operating = _audit(deployed, n, "audit") if certified else anchor
    if historical_law:
        _require(law is not None and packet["requests"][-1]["source"] == "cache",
                 "Missing historical verification-law cache hit")
    law_prob = _audit(law, n, "verification", historical=historical_law)[1] if law is not None else None
    _require(packet["anchor_audit"].get("request_key") == request_keys["anchor"]
             and (slot != 0 or (primary == operating and request_keys["primary"] == request_keys["deployed"]))
             and (packet["status_quo_loss"], packet["operating_viol_prob"]) == operating
             and (packet["anchor_mc_obj"], packet["anchor_mc_viol_prob"]) == anchor
             and packet["primary_slot0_mc_obj"] == primary[0]
             and packet["certified_deployed_mc_obj"] == (operating[0] if certified else None)
             and packet["deployed_mc_viol_prob"] == (operating[1] if certified else None)
             and packet["verif_law_mc_viol_prob"] == law_prob, "Inconsistent truth measurements")

    roles = [("primary", "audit")]
    if slot not in (None, 0):
        roles.append(("deployed", "audit"))
    if law is not None:
        roles.append(("deployed", "verification"))
    _require([(r["role"], r["split"]) for r in packet["requests"]] == roles, "Wrong audit requests")
    refs, charges = [], dict(operating=0, law=0)
    for r in packet["requests"]:
        alt = r["split"] == "verification"
        expected = request_keys["law" if alt else r["role"]]
        body = {k: v for k, v in r.items() if k not in ("role", "source", "cache_hit", "key", "evaluated_key")}
        _require((r["family"], r["index"], r["task_id"], r["fingerprint"], r["n_eval"], r["seed"])
                 == (cell.family, cell.index, cell.task_id, cell.fingerprint, n, cell.audit_seed + 500009*alt)
                 and e._sha(e._json(body)) == r["key"] == r["evaluated_key"] == expected
                 and r["source"] in ("new", "cache", "anchor")
                 and (r["source"] == "anchor") == (expected == request_keys["anchor"])
                 and r["cache_hit"] is (r["source"] != "new"), "Audit identity or fee mismatch")
        if r["source"] in ("cache", "new"):
            refs.append((r["key"], r["cache_hit"]))
        else:
            _require(not alt and anchor == (primary if r["role"] == "primary" else operating),
                     "Bad audit reuse")
        if not r["cache_hit"]:
            charges["law" if alt else "operating"] += n
    _require(refs == [(r["key"], r["hit"]) for r in meta["audits"]]
             and all(meta["fees"][k] == value for k, value in charges.items()), "Wrong audit billing")
    return Observation(cell, arm, _cost(cell, operating[0]), _cost(cell, anchor[0]), anchor[1],
                       operating[1], law_prob, slot, verification["verification"], seconds,
                       float(f"{operating[0]:.8f}") if cell.family == FAC else None,
                       _steps(arm, packet["steps"])).check()


def _old(row, cell, fac_item):
    """Resolve FACSIZE ledger rounding using the original pinned Plan B export."""
    arm = row["method_name"]
    slot = int(row["selected_slot"]) if row["selected_slot"] else None
    certified, calls = slot is not None, int(row["verification_calls_used"])
    loss = float(row["status_quo_loss"])
    _require(row["certified"] == str(certified) and int(row["search_calls_used"]) == 136
             and int(row["total_target_calls"]) == calls+136, "Historical decision or call mismatch")
    if cell.family == FAC:
        run = fac_item["audited_runs"][arm]
        trace = run["trace_summary"]
        small, triggered = trace["small_score_le_1e14_steps"], trace["actual_tiebreak_fallback_steps"]
        _require(trace["n_steps"] == 60 and 0 <= small <= 60
                 and triggered == (small if arm.startswith("CascadeKG-") else 0)
                 and run["method_name"] == arm and run["certified"] is certified and run["selected_slot"] == slot
                 and run["verification_calls_used"] == calls and run["total_target_calls"] == 136+calls
                 and run["operating_viol"] == float(row["operating_viol_prob"])
                 and abs(run["anchor_obj"]-float(row["anchor_obj"])) <= 5.01e-9
                 and (run["anchor_obj"], run["anchor_viol"]) == (fac_item["anchor_obj"], fac_item["anchor_viol"]),
                 "Plan B ledger or trace discrepancy")
        result = Observation(cell, arm, run["sq_loss"], run["anchor_obj"], run["anchor_viol"],
                             run["operating_viol"], None, slot, calls, run["wall_time_sec"], loss,
                             (small, triggered, None, None, None))
        label = run["safety_audit_class"]
    else:
        _require(row["execution_code_sha256"] == c.SEALED and row["manifest_sha256"] == c.MANIFEST
                 and int(row["search_seed"]) == cell.seed+100003 and int(row["verif_seed"]) == cell.seed+200007
                 and (float(row["certified_deployed_mc_obj"]) == loss if certified else
                      not row["certified_deployed_mc_obj"] and not row["deployed_mc_viol_prob"]),
                 "Historical outcome or identity mismatch")
        base = float(row["anchor_mc_viol_prob"])
        result = Observation(cell, arm, loss, float(row["anchor_mc_obj"]), base,
                             float(row["deployed_mc_viol_prob"]) if certified else base,
                             float(row["verif_law_mc_viol_prob"]) if row["verif_law_mc_viol_prob"] else None,
                             slot, calls, float(row["online_wall_time_sec"]))
        label = row["safety_audit_class"]
    _require(label == (_risk(result.operating_prob, result.n)["classification"] if certified
                       else "abstained_not_deployed"), "Historical audit classification mismatch")
    return result.check()


def _history(rosters):
    e._scheduled()
    path = c.ROOT / "paper_artifacts"
    data = json.loads(c.checked(path / c.FAC / "plan_b_facsize_compact_inputs.json", COMPACT))
    _require(data["execution_code_sha256"] == c.SEALED, "Wrong Plan B snapshot")
    compact, rows, audited = {}, [], 0
    for item in data["items"]:
        cell = c.Cell(FAC, item["target_idx"], item["task_id"], item["rep_seed"], item["cell_seed"],
                      item["audit_seed"], item["task_fingerprint"])
        _require(cell not in compact and item["truth_used"] is True, "Invalid Plan B stream")
        compact[cell] = item
    _require(compact.keys() == set(rosters[c.FAC]), "Wrong Plan B stream roster")
    for cohort, refs in ((c.META, c.REFERENCES), (c.FAC, c.FAC_REFERENCES)):
        raw = c.checked(path / cohort / "per_run_ledger.csv", c.LEDGER[cohort])
        for r in csv.DictReader(io.StringIO(raw.decode())):
            if r["method_name"] not in refs:
                continue
            cell = c.Cell(r.get("family", FAC), int(r["target_task_idx"]), r["task_id"], int(r["rep_seed"]),
                          int(r["seed" if cohort == c.META else "cell_seed"]), int(r["audit_seed"]),
                          r.get("task_fingerprint", ""))
            rows.append(_old(r, cell, compact.get(cell)))
            if cohort == c.META:
                # The sealed Grid counter includes both distributions.
                audited += int(r["audit_calls_used"])
    return rows, _historical_charges(path, audited, sum(i["audit_calls_used"] for i in compact.values()))


META_CHARGES = "95f2e1103221126cddcbc11b12ab9818b4c2769df9e483559d991692b9e68eec"
FAC_CHARGES = "d34b6f5bea5be91d6c39b5584aee3328031f402541dbc1ecce7c54f40033b57d"


def _historical_charges(path, selected, fac_total):
    """Historical scopes overlap. Never bill an attempt counter on top of an audit."""
    meta = json.loads(c.checked(path / c.META / "compact_summary.json", META_CHARGES))
    fac = json.loads(c.checked(path / c.FAC / "summary.json", FAC_CHARGES))
    _require(meta["execution_code_sha256"] == fac["execution_code_sha256"] == c.SEALED
             and meta["per_run_ledger_csv_sha256"] == c.LEDGER[c.META]
             and fac["ledger_csv_sha256"] == c.LEDGER[c.FAC], "Mismatched fee summary")
    cost = meta["call_accounting"]
    attempts = meta["stage_attempt_fees"]
    _require(cost["anchor_audit_calls_used"] == 256000 and
             cost["policy_audit_calls_used"] == 5198000 and 0 <= selected <= cost["policy_audit_calls_used"]
             and fac["fees"]["audit_calls"] == fac_total == 542000, "Mismatched historical expenditure")
    _require(set(attempts) == {"source_archive", "search_and_verify", "audit_anchors", "audit_and_summarize"}
             and all(not record["unfinished_attempts"] for record in attempts.values())
             and attempts["audit_anchors"]["attempted_calls_recorded"]["audit"] == 144000,
             "Unreconciled historical attempts")
    return dict(
        meta_reference_policy_audit_counter=selected,
        meta_all_arm_policy_audits=cost["policy_audit_calls_used"],
        meta_shared_anchor_audits=cost["anchor_audit_calls_used"],
        meta_all_arm_call_accounting=cost,
        meta_all_arm_attempts=attempts,
        plan_b_full_five_arm_audits_including_anchors=fac_total,
        plan_b_full_five_arm_charges=fac["fees"],
        plan_b_four_reference_audit_allocation=None,
        plan_b_attempts=fac.get("stage_attempt_fees"),
        accounting_scope=("Historical only. Selected META counters are a subset of all-arm counters. "
                          "Attempt logs overlap the physical calls and omit Grid draws. "
                          "No per-attempt FACSIZE history in the frozen summary. Null means unknown."))


def _source_charges():
    e._scheduled()
    u3 = json.loads(c.checked(c.ROOT / "paper_artifacts/v2_or_u3_confirm_v1/compact_summary.json",
                              "5b08b74d97e763aba9f678a22c11de6bb7d323f2524fd50b24b12b0e14b906b9"))
    result = {}
    for family, digest in c.ARCHIVES.items():
        r = u3["prior_diagnostics"][family]
        _require(r["archive_sha256"] == digest and r["n_logged_evaluations"] == 468
                 and r["source_simulation_calls"] == 1428, "Unexpected archived source cost")
        result[family] = dict(calls=r["source_simulation_calls"], records=r["n_logged_evaluations"],
                              solver_seconds=r["source_solver_wall_sec"])
    return result


def _panel(rows, roster, arms):
    """Every arm must have exactly the same two streams on every task."""
    pending = {(arm, cell) for cell in roster for arm in arms}
    tasks, anchors = defaultdict(dict), {}
    for row in rows:
        row.check()
        cell = row.cell
        key = row.arm, cell
        _require(key in pending, "Duplicate or unexpected observation")
        pending.remove(key)
        index = cell.family, cell.index
        identity = (cell.task_id, cell.audit_seed, cell.fingerprint, row.anchor, row.anchor_prob)
        _require(anchors.setdefault(index, identity) == identity, "Changed task or anchor across arms or seeds")
        tasks[index].setdefault(cell.rep_seed, {})[row.arm] = row
    _require(not pending and tasks and all(len(pair) == 2 and all(set(records) == set(arms)
             for records in pair.values()) for pair in tasks.values()), "Incomplete paired task panel")
    scales = {}
    for family in sorted({f for f, _ in tasks}):
        values = [a[3] for (f, _), a in anchors.items() if f == family]
        _require(len(values) >= 2, "Too few tasks")
        scales[family] = 1.0 if family == FAC else stats.stdev(values)
        _require(_finite(scales[family]) > 0, "Degenerate anchor scale")
    return tasks, scales


def _statistics(x):
    from scipy.stats import t
    n = len(x)
    _require(n >= 2 and all(math.isfinite(v) for v in x), "Invalid task contrasts")
    mean, se = stats.mean(x), stats.stdev(x)/math.sqrt(n)
    # Retain Plan B's relative constant flag, but do not assign p=0 to a
    # degenerate t test. Reserve a conservative Holm slot without a t interval.
    constant = max(x)-min(x) <= 1e-12 * max(map(abs, x))
    w, l = sum(d > 1e-12 for d in x), sum(d < -1e-12 for d in x)
    reason = None
    if constant:
        reason = "constant_or_near_constant"
    elif w+l == 0:
        reason = "all_ties"
    elif se == 0:
        reason = "zero_standard_error"
    if reason:
        ci, p = None, 1.
    else:
        half = float(t.ppf(.975, n-1)) * se
        ci, p = [mean-half, mean+half], float(2*t.sf(abs(mean)/se, n-1))
    return dict(tasks=n, mean=mean, se=se, ci95=ci, p_two_sided=p, inference_withheld=reason,
                constant=constant, right_wins_losses_ties=[w, l, n-w-l])


def _holm(items):
    _require(len(items) == 4, "Expected four family members")
    running = 0.
    for i, item in enumerate(sorted(items, key=lambda it: it["p_two_sided"])):
        p = item["p_two_sided"]
        _require(0 <= p <= 1, "Invalid paired test")
        running = max(running, min(1., (4-i)*p))
        item["p_holm_4"] = running
        item["favored"] = (item["right"] if item["mean"] > 0 else item["left"]) if running <= .05 else None


def _differences(tasks, left, right, measure="loss"):
    return {key: stats.mean(getattr(pair[left], measure)-getattr(pair[right], measure)
                            for pair in by_seed.values())
            for key, by_seed in sorted(tasks.items())}


def _family(panel, comparisons, measure="loss"):
    tasks, scales = panel
    items = []
    for left, right in comparisons:
        d = _differences(tasks, left, right, measure)
        per_domain = {}
        if FAC not in scales:
            for f, scale in scales.items():
                native = [v for (family, _), v in d.items() if family == f]
                desc = _statistics(native)
                del desc["p_two_sided"]  # Diagnostic domain directions only.
                per_domain[f] = dict(desc, pooled_contribution=math.fsum(native)/scale/len(d))
        result = _statistics([v/scales[f] for (f, _), v in d.items()])
        items.append(dict(result, left=left, right=right, descriptive_native=per_domain))
    _holm(items)
    return items


def _decomposition(tasks):
    by_branch = {}
    for branch, (s0, s1, cascade) in BRANCHES.items():
        direct = _differences(tasks, s0, cascade)
        change = _differences(tasks, s0, s1)
        residual = _differences(tasks, s1, cascade)
        errors = [abs(direct[k]-change[k]-residual[k]) for k in direct]
        _require(max(errors) < 1e-12, "S0 minus C not recovered")
        by_branch[branch] = dict(s0_minus_c=stats.mean(direct.values()),
                                 s0_minus_s1=stats.mean(change.values()), s1_minus_c=stats.mean(residual.values()),
                                 max_task_error=max(errors))
    return by_branch


def _online(rows):
    calls = [136+r.verification for r in rows]
    return dict(streams=len(rows), search=136*len(rows), verification=sum(calls)-136*len(rows),
                total=sum(calls), mean=stats.mean(calls), calls_histogram=dict(Counter(calls)),
                summed_online_seconds=math.fsum(r.online_seconds for r in rows))


def _safety(rows, field="operating_prob"):
    values = [_risk(getattr(r, field), r.n) for r in rows if getattr(r, field) is not None]
    return dict(streams=len(values), mean_violation=stats.mean(v["probability"] for v in values) if values else None,
                point_above_05=sum(v["probability"] > .05 for v in values),
                streams_by_interval=dict(Counter(f"{v['violations']}/{v['n']}" for v in values)),
                ci95_classes=dict(Counter(v["classification"] for v in values)))


def _arm(rows):
    deployed = [r for r in rows if r.certified]
    abstained = [r for r in rows if not r.certified]
    result = dict(online=_online(rows), certified=len(deployed), certification_rate=len(deployed)/len(rows),
                  abstention_rate=len(abstained)/len(rows), operating=_safety(rows), deployed=_safety(deployed),
                  abstention_anchors=_safety(abstained), verification_law=_safety(deployed, "law_prob"))
    if rows[0].cell.family == FAC:
        small, triggered, changed, policy, model = zip(*(r.telemetry for r in rows), strict=True)
        result["steps"] = dict(total=len(rows)*60, small_score=sum(small), fallback=sum(triggered),
                               changed_query=None if None in changed else sum(changed),
                               changed_policy=None if None in policy else sum(policy),
                               changed_model_key=None if None in model else sum(model))
    return result


def _report(new, history, rosters):
    rows = new + history
    meta, fac = ([r for r in rows if (r.cell.family == FAC) == flag] for flag in (False, True))
    structure = _panel(meta, rosters[c.META], c.STRUCTURE + c.REFERENCES)
    facilities = _panel(fac, rosters[c.FAC], c.FALLBACK + c.FAC_REFERENCES)
    arms, domains, intervals = defaultdict(list), defaultdict(lambda: defaultdict(list)), {}
    for r in rows:
        arms[r.arm].append(r)
        domains[r.cell.family][r.arm].append(r)
        for p in (r.operating_prob, r.anchor_prob, r.law_prob):
            if p is not None:
                risk = _risk(p, r.n)
                intervals[f"{risk['violations']}/{r.n}"] = risk
    by_domain = {}
    for f, group in domains.items():
        by_domain[f] = {arm: dict(_arm(v), mean_native_cost=stats.mean(r.loss for r in v))
                        for arm, v in group.items()}
    return dict(
        scope="Supplemental diagnostics on previously studied tasks. No independent confirmation.",
        conventions=[
            "Left minus right operating cost. Positive favors right. Unresolved does not imply equivalence.",
            "Two paired streams averaged within task. Each task gets equal weight. W/L/T tolerance 1e-12.",
            "Pointwise paired t intervals. Separate Holm families of four at 0.05. Domains are descriptive.",
            "Relative range <= 1e-12, zero SE or all ties reserve p=1 with no t interval or favored arm.",
            "Structure uses domain sample SDs of unique task anchors. Weak and target arms are descriptive.",
            "FACSIZE uses native costs at Plan B 12 significant digits. The 8-decimal CSV check is sensitivity only.",
            "S1 minus C retains scoring, screening and path differences. Fallback, index changes (changed_query), "
            "exact policy changes and rounded model key changes are counted separately.",
            "Operating audits include anchors after abstention. Exact binomial intervals apply per audit.",
            "Cost effects do not establish safety. Reused audits and repeated streams are not independent draws.",
            "Worker seconds are summed durations. New online times include separate stage overheads.",
        ],
        structure=dict(anchor_sd=structure[1], contrasts=_family(structure, STRUCTURAL)),
        facsize=dict(contrasts=_family(facilities, FALLBACK), decomposition=_decomposition(facilities[0]),
                     csv_sensitivity=_family(facilities, FALLBACK, "csv_loss")),
        arms={arm: _arm(v) for arm, v in arms.items()}, domains=by_domain,
        per_policy_audit_intervals=intervals,
        online=dict(new=_online(new), historical=_online(history)))


def _reuse_sources(packets, metadata):
    """Attribute logical draws by ultimate provenance. A historical hit stays historical."""
    totals = {name: dict(operating=0, law=0) for name in
              ("new", "historical", "within_batch", "anchor", "primary")}
    for packet, meta in zip(packets, metadata, strict=True):
        refs = iter(meta["audits"])
        for req in packet["requests"]:
            src = req["source"]
            if src in ("cache", "new"):
                ref = next(refs, None)
                _require(ref and ref["key"] == req["key"] and ref["hit"] == req["cache_hit"]
                         and type(ref["historical"]) is bool, "Missing audit origin")
                if src == "cache":
                    src = "historical" if ref["historical"] else "within_batch"
                else:
                    _require(not ref["historical"], "Historical audit billed as new")
            totals[src]["law" if req["split"] == "verification" else "operating"] += req["n_eval"]
        _require(next(refs, None) is None, "Unexpected audit origin")
    return totals


def _completed(store, seal):
    """Read sealed decisions and truth, never search payloads or fitted models."""
    from .worker import verified_keys
    e._scheduled()
    store._live()
    packets = list(store.verified_truth(seal))
    parent = seal
    records, metadata, fees = {}, {}, {}
    for stage in reversed(e.ORDER):
        records[stage] = rows = store._seal(stage, parent)
        meta = [json.loads(c.checked(store._dir(stage, i)/"complete.json", row["output"]))
                for i, row in enumerate(rows)]
        _require(rows and all(r["parent"] == rows[0]["parent"] for r in rows)
                 and all(_finite(m["seconds"]) >= 0 for m in meta), "Broken stage lineage or timing")
        metadata[stage] = meta
        fees[stage] = dict(seal=parent, attempts=len(rows), seconds=math.fsum(m["seconds"] for m in meta),
                           logical=e._sum(rows), physical=e._sum([m["fees"] for m in meta]))
        parent = rows[0]["parent"]
    _require(parent == store.run_sha, "Wrong initial seal")
    fits = metadata["source_fit"]
    reused = sum(m["reused_model"] for m in fits)
    fees["source_fit"].update(reused_models=reused, new_fits=len(fits)-reused, new_source_calls=0)
    rows = []
    omitted = 0
    for i, ((arm, cell), packet) in enumerate(zip(store.pairs, packets, strict=True)):
        decision = records["verification"][i]
        saved = store._input("verification", i, decision)
        request_keys = verified_keys(cell, arm, saved)
        expected_counts = {k: decision[k] for k in ("verification", "certified", "selected")}
        expected_counts["passed"] = tuple(decision["passed"])
        _require(saved["counts"] == expected_counts and saved["steps"] == packet["steps"],
                 "Sealed verification payload disagrees with receipt or trace")
        elapsed = math.fsum(metadata[s][i]["seconds"] for s in ("search", "terminal", "verification"))
        truth_meta = metadata["truth"][i]
        law = packet["verification_law_audit"]
        missing = law is not None and law["mc_objective_mean"] is None
        if missing:
            # A later within-run cache hit alone cannot excuse a missing objective.
            ref = truth_meta["audits"][-1]
            cache = json.loads(c.checked(store.root/"audits"/ref["key"]/"complete.json", ref["sha256"]))
            _require(ref["hit"] is True and cache["historical"] is True
                     and cache["request"]["split"] == "verification", "Law omission lacks historical receipt")
            omitted += 1
        rows.append(_new(packet, arm, cell, decision, records["truth"][i],
                         truth_meta, elapsed, request_keys, historical_law=missing))
    paid = e._sum([stage["physical"] for stage in fees.values()])
    logical = e._sum([stage["logical"] for stage in fees.values()])
    groups = {}
    for name, fac in (("structure", False), ("facsize", True)):
        indices = [i for i, r in enumerate(rows) if (r.cell.family == FAC) == fac]
        groups[name] = dict(streams=len(indices),
                            physical=e._sum([metadata[s][i]["fees"] for s in e.ORDER[1:] for i in indices]),
                            logical=e._sum([records[s][i] for s in e.ORDER[1:] for i in indices]))
    _require(e._sum([g["physical"] for g in groups.values()]) == paid
             and e._sum([g["logical"] for g in groups.values()]) == logical
             and paid["verification"] == sum(r.verification for r in rows), "Unallocated charges")
    store._live()
    sources = _reuse_sources(packets, metadata["truth"])
    for k in ("operating", "law"):
        _require(sum(v[k] for v in sources.values()) == logical[k] and sources["new"][k] == paid[k],
                 "Audit origins do not reconcile")
    return rows, dict(stages=fees, logical=logical, physical=paid, groups=groups, audit_origins=sources,
                      historical_law_objective_not_retained=omitted)


def analyze(root, run_sha, seal):
    e._scheduled()
    store = e.Store(root, run_sha)
    new, costs = _completed(store, seal)
    history, historical_audits = _history(store.rosters)
    _require(len(new) == 784 and len(history) == 708 and costs["stages"]["source_fit"]["attempts"] == 16,
             "Wrong cohort or source-fit count")
    for group, n, cap in (("structure", 688, 4992000), ("facsize", 96, 384000)):
        g = costs["groups"][group]
        paid, logical = g["physical"], g["logical"]
        _require(g["streams"] == n and paid["search"] == 136*n and paid["verification"] <= 380*n
                 and paid["operating"]+paid["law"] <= logical["operating"]+logical["law"] <= cap,
                 "Wrong cohort or aggregate charges")
    report = _report(new, history, store.rosters)
    report.update(status="complete", run_sha=run_sha, truth_seal=seal, historical_index_sha=store.index_sha,
                  ledger_sha=c.LEDGER, facsize_compact_sha=COMPACT, new_charges=costs,
                  historical_audits=historical_audits, historical_u3_sources=_source_charges())
    store._live()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-sha", required=True)
    parser.add_argument("--seal", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = analyze(args.root, args.run_sha, args.seal)
    digest = e._new(args.output, e._json(result)+b"\n")
    print(json.dumps(dict(status=result["status"], report_sha256=digest, truth_seal=args.seal)))


if __name__ == "__main__":
    main()
