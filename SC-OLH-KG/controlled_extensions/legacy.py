"""Additional paid audits on the same four-domain panel, for scheduled preflight.

Join full-precision server decisions to their audits and pinned published results.
No controller is executed. Rev7's oracle retained only aggregates. The original
equal-budget replay reused primary audits that historical._core already indexes.
"""

import csv
import io

from . import contract as c, execution as e
from .earlier import ART, GRID, _match, _pinned, _projection
from .execution import _require
from .historical import _audit_evidence, _counts
from .worker import audit_request


R7 = ART / "v2_or_rev7_or_panel_v1"
R8 = ART / "v2_or_rev8_definitive_v1"
R14 = ART / "v2_or_claude14_factorial_v1"
JOBS = {
    7: ("f19f7b07b277c9826b0a2883ab838018105b072683ae4df2ff6c8cff1810d72b",
        "213ab8839670ef764665174dae879fe68c5b72d8bfbd8b94c99f330bd7c963ff"),
    8: ("bbd5c05e6fcfa54b56515f3cc9aa91fcc6156b7947586c19399046960dc23402",
        "f412baee41dfc7e58e4e5ee0af866563e0f2c16f1069101f8ee595b09a5f300f"),
}
GATES = "GP-FTA-GateSensitivity"
REPLAYS = ("term_only_allow_unvisited", "term_only_unthresh_maxu", "streaming_curtailment_k1")
BASELINES = (
    ("codesigned_single_slot_equal_budget", "paired_codesigned_rows.csv",
     "10619bc7eb935a3a5d4b0ce708a352cba8934ba30384e9d07bd93d6337620005"),
    ("tightened_marginal_kg_baseline", "paired_tightened_marginal_rows.csv",
     "e3ee741aba1fb22c8fd0578f053bdc55e2a5bcbc5827b2703c8975f558f2b962"),
)


def _ledger(index, path, digest):
    raw = c.checked(path, digest)
    index.record(path, digest)
    return csv.DictReader(io.StringIO(raw.decode()))


def _key(row):
    return row["family"], int(row["target_task_idx"]), int(row["rep_seed"])


def _n(cell):
    return 8000 if cell.family == GRID else 2000


def _policy(decision, certified):
    x = decision["deployed_policy"]
    _require(type(certified) is bool and decision["certified"] is certified and certified == (x is not None),
             "Historical certification or deployment mismatch")
    return x


def _add(index, cell, x, objective, operating, law, source):
    index.add(cell, x, "audit", objective, operating, source)
    if cell.family == GRID:
        # Only violation counts survive for these verification-law audits.
        index.add(cell, x, "verification", None, law, source)
    else:
        _require(law is None, "Unexpected DES verification-law measurement")


def _deployment(index, cell, decision, audit, source):
    _audit_evidence(cell, audit)
    # Stage identities and truth_used change when the second receipt is written.
    shared = (decision.keys() & audit.keys()) - {"job_id", "truth_used"}
    _match(audit, **{k: decision[k] for k in shared})
    x = _policy(decision, audit["certified"])
    obj, risk = audit["status_quo_loss"], audit["operating_viol_prob"]
    if x is None:
        index.check_anchor(cell, obj, risk)
        _match(audit, verif_pool_viol_prob=None)
        return
    index.check_alias(cell, x)
    _require(audit.get("deployed_viol_prob", risk) == risk, "Inconsistent deployed risk")
    _add(index, cell, x, obj, risk, audit["verif_pool_viol_prob"], source)


def _rev7(index, cell, first, last, published, source):
    name = first["method_name"]
    _match(first, task_id=cell.task_id, execution_code_sha256=c.SEALED)
    _match(last, task_id=cell.task_id, method_name=name, sv_job_id=first["job_id"])
    if name == GATES:
        _require(_projection(last, 7) == published, "Wrong Rev7 gate outcomes")
        controls = first["extra_info"]["gate_designs"]
        _require(controls.keys() == last["gate_audits"].keys() and len(controls) == 4,
                 "Missing Rev7 gate designs")
        for gate, decision in controls.items():
            _deployment(index, cell, decision, last["gate_audits"][gate], source)
    else:
        _match(last, certified=published["certified"] == "True", selected_role=published["selected_role"],
               status_quo_loss=float(published["status_quo_loss"]),
               operating_viol_prob=float(published["operating_viol_prob"]),
               verif_pool_viol_prob=float(published["verif_pool_viol_prob"])
               if published["verif_pool_viol_prob"] else None)
        _deployment(index, cell, first, last, source)


def _panels(index, cells, revision):
    rev7 = revision == 7
    if rev7:
        root = R7 / "closedloop_study"
        compact = _pinned(index, R7 / "rev7_closedloop_compact_inputs.json",
                          "26374512f8623f7d97339b2a24e01a57822f214f87f9c7d41a12b5cfabb3a2dd")
        rows = _ledger(index, R7 / "per_run_ledger.csv",
                       "9f405464ddc7cba60dad4ead410056084deee4d9ecde29c17404f4a0f3d536cf")
        published = {(_key(r), r["method_name"]): r for r in rows}
        published.update({(_key(r), GATES): r for r in compact["gate_sensitivity"]})
    else:
        root = R8
        compact = _pinned(index, root / "rev8_definitive_compact_inputs.json",
                          "57232ea0f49ffeb3be5d7030b127ff3379091388f0ffca9028e40b1865272a84")
        published = {(_key(r), None): r for r in compact["cell_audits"]}
    _match(compact, execution_code_sha256=c.SEALED)
    s1, s2 = root / "stage1", root / "stage2"
    first_jobs, last_jobs = [_pinned(index, path / "jobs.json", sha)
                             for path, sha in zip((s1, s2), JOBS[revision], strict=True)]
    for doc in (first_jobs, last_jobs):
        _match(doc, execution_code_sha256=c.SEALED)
    pending = {j["job_id"]: j for j in first_jobs["jobs"]}
    _require(len(published) == len(pending) == len(cells) * (8 if rev7 else 1), "Incomplete legacy roster")
    for job in last_jobs["jobs"]:
        # Rev7 writes its 86 task aggregates under stage2/oracles, outside items.
        # Rev8's separate 72 calibration jobs have no deployed policies either.
        if job["kind"] == ("oracle" if rev7 else "confirm72_definitive"):
            continue
        _match(job, kind="audit" if rev7 else "cell_audit")
        key = job["sv_job_id" if rev7 else "replay_job_id"]
        desc = pending.pop(key)
        cell = cells[_key(desc)]
        decision_path = s1 / "items" / (key + ".json")
        first = index.read(decision_path)
        path = s2 / "items" / (job["job_id"] + ".json")
        last = index.read(path)
        source = path.relative_to(ART).as_posix()
        index.bind(source, [decision_path], f"Rev{revision}:manifest_derived_counts_seed_no_parent_hash")
        _audit_evidence(cell, last)
        for item in (first, last):
            _match(item, family=cell.family, target_task_idx=cell.index, rep_seed=cell.rep_seed)
        _match(first, job_id=key, seed=cell.seed, truth_used=False)
        _match(last, job_id=job["job_id"], truth_used=True)
        index.check_anchor(cell, last["anchor_obj"], last["anchor_viol_prob"])
        row = published.pop((_key(desc), desc.get("arm_name")))
        if rev7:
            _match(first, method_name=desc["arm_name"])
            _rev7(index, cell, first, last, row, source)
        else:
            _require(last == row, "Wrong Rev8 replay outcomes")
            for arm in REPLAYS:
                _deployment(index, cell, first[arm], last[arm], source)
    _require(not pending and not published, "Unpaired legacy outcomes")


def _baseline(index, cell, i, row, search, decision, audit, source):
    _audit_evidence(cell, audit)
    arm = row["arm"]
    label = f"{cell.family}_t{cell.index:02d}_s{cell.rep_seed}_{arm}"
    certified = row["certified"] == "True"
    for rec in (decision, audit):
        _match(rec, idx=i, cell_id=label, arm=arm, certified=certified)
    _match(row, task_id=cell.task_id)
    _match(search, idx=i, cell_id=label, arm=arm, search_calls=136, verif_seed=cell.seed+200_007)
    choices = search["shortlist"]
    if "K" in row:
        _match(search, K=int(row["K"]))
        _require(len(choices) == 1, "Wrong codesigned shortlist size")
        slot = 0 if certified else None
    else:
        slot = int(row["selected_slot"]) if certified else None
        _match(decision, selected_slot=slot, selected_role=row["selected_role"])
        _require(1 <= len(choices) <= 3 and (slot is None or
                 (0 <= slot < len(choices) and choices[slot][0] == row["selected_role"])),
                 "Wrong marginal shortlist or selection")
    _match(decision, verification_calls=int(row["total_calls"])-136)
    _match(audit, status_quo_loss=float(row["status_quo_loss"]), audit_calls=_n(cell) if certified else 0,
           safety_audit_class=row["safety_audit_class"])
    # Both producers omit law draw counts. The locked paired row, task manifest
    # and explicit operating count are evidence of the design, not of the
    # missing counter. Require independent corroboration before reusing it.
    for name in ("verif_law_audit_calls", "verif_law_calls"):
        if name in audit:
            _counts(audit, **{name: _n(cell) if certified and cell.family == GRID else 0})
    x = _policy(decision, certified)
    if x is None:
        _match(audit, deployed_mc_obj=None, deployed_mc_viol_prob=None, verif_law_viol_prob=None,
               status_quo_loss=float(row["anchor_mc_obj"]))
        return
    _require(x == choices[slot][1], "Deployment differs from search nomination")
    _match(audit, deployed_mc_obj=audit["status_quo_loss"], deployed_mc_viol_prob=float(row["deployed_mc_viol_prob"]),
           verif_law_viol_prob=float(row["verif_law_viol_prob"]) if cell.family == GRID else None)
    _add(index, cell, x, audit["deployed_mc_obj"], audit["deployed_mc_viol_prob"],
         audit["verif_law_viol_prob"], source)


def _baselines(index, cells):
    for directory, csv_name, digest in BASELINES:
        base = ART / directory
        roster = set()
        for i, row in enumerate(_ledger(index, base / csv_name, digest)):
            key = _key(row)
            roster.add((key, row["arm"]))
            name = f"{i:03d}.json"
            path = base / "stages/audit" / name
            search = index.read(base / "stages/search" / name)
            decision = index.read(base / "stages/verification" / name)
            src = path.relative_to(ART).as_posix()
            index.bind(src, [base / "stages/verification" / name, base / "stages/search" / name],
                       f"{directory}:paired_row_manifest_seed_no_law_counter_no_parent_hash")
            _baseline(index, cells[key], i, row, search, decision, index.read(path), src)
        _require(len(roster) == 2*len(cells), "Incomplete codesigned or marginal baseline")


def _round14(index, cell, row, decision, audit, source):
    x = _policy(decision, row["certified"] == "True")
    anchor = float(row["scale_anchor"])
    index.check_anchor(cell, anchor, audit["anchor_viol"])
    _match(audit, audit_seed=cell.audit_seed, audit_samples_per_policy=_n(cell),
           anchor_obj=_projection(anchor, 12), sq_loss=float(row["status_quo_loss"]),
           operating_viol=float(row["operating_violation"]), audit_source=row["audit_source"])
    origin = audit["audit_source"]
    _audit_evidence(cell, audit)
    attempted = audit["attempted"]
    _counts(attempted, search=0, audit=int(row["originally_metered_audit"]),
            verification=int(row["originally_metered_verification_law_audit"]))
    # The sealed Grid path bypassed the old counter. Only the reconciled
    # ledger can witness those charges (including a separately audited anchor).
    op = _n(cell) if origin == "fresh" else 0
    vl = _n(cell) if x is not None and cell.family == GRID and origin in ("original anchor", "fresh") else 0
    _require(int(row["new_audit_calls"]) == op and int(row["new_verification_law_audit_calls"]) == vl
             and ((attempted["audit"], attempted["verification"]) == (op, vl)
                  or (cell.family == GRID and not any(attempted.values()))), "Round14 audit counters")
    if x is None:
        _match(audit, audit_source="original anchor", sq_loss=audit["anchor_obj"],
               operating_viol=audit["anchor_viol"], verif_viol=None)
        return
    _match(audit, verif_viol=float(row["verification_law_violation"]))
    obj, risk = audit["sq_loss"], audit["operating_viol"]
    law = audit["verif_viol"] if cell.family == GRID else None
    if origin == "original anchor":
        index.check_alias(cell, x, require_anchor=True)
        _match(audit, sq_loss=audit["anchor_obj"], operating_viol=audit["anchor_viol"])
        obj = anchor
    elif origin == "fresh":
        index.check_alias(cell, x)
        _require(audit_request(cell, x, "audit")["key"] !=
                 audit_request(cell, index.anchor_policy(cell), "audit")["key"],
                 "Fresh Round14 policy equals anchor")
    else:
        # Rev14 copied some costs from Rev12's 12-significant-digit summary.
        # An identical sealed policy must already have a full-precision source.
        prior = index.records[audit_request(cell, x, "audit")["key"]]["value"]
        exact = prior["mc_objective_mean"]
        _require(obj in (exact, _projection(exact, 12)) and risk == prior["mc_violation_prob"],
                 "Rev14 cache disagrees with the original audit")
        obj = exact
        if cell.family == GRID:
            previous = index.records[audit_request(cell, x, "verification")["key"]]["value"]
            _match(previous, mc_violation_prob=law)
    _add(index, cell, x, obj, risk, law, source)


def _factorial(index, cells):
    receipt = _pinned(index, R14 / "execution_receipt.json",
                      "45e6046496ad72cbe12207ebe2e6e5e5559df2be7c856c04aff6ca2a05a2ae97")
    _match(receipt, v2_or_execution_sha256=c.SEALED, new_runs=344, reused_runs=344)
    pending = {(key, rep) for key in cells for rep in ("raw", "psi")}
    rows = _ledger(index, R14 / "per_run_ledger.csv", receipt["ledger_sha256"])
    # Complete the original sources first, independent of cross-stream cache order.
    for row in sorted((r for r in rows if r["query_rule"] == "myopic"),
                      key=lambda r: r["audit_source"] not in ("fresh", "original anchor")):
        rep = row["representation"]
        cell = cells[_key(row)]
        pending.remove((_key(row), rep))
        key = f"s1_act12_{cell.family}_t{cell.index:02d}_s{cell.rep_seed}_{rep}"
        path = R14 / "audit" / (key + ".json")
        decision, audit = index.read(R14 / "search" / path.name), index.read(path)
        for rec, stage in ((decision, "search"), (audit, "audit")):
            _match(rec, stage=stage, key=key, task_id=cell.task_id, family=cell.family,
                   target_idx=cell.index, rep_seed=cell.rep_seed, cell_seed=cell.seed,
                   representation=rep, truth_used=stage == "audit", source_sha256=receipt["original_runner_sha256"])
        _match(decision, seed=cell.seed, method_name=row["method_name"], selected_role=row["role"])
        src = path.relative_to(ART).as_posix()
        original = row["audit_source"] in ("fresh", "original anchor")
        index.bind(src, [R14 / "search" / path.name, R14 / "per_run_ledger.csv"],
                   "Round14:ledger_counts_raw_seed_original_anchor_verified" if original
                   else "Round14:copied_prior_no_new_draws", independent=original)
        _round14(index, cell, row, decision, audit, src)
    _require(not pending, "Incomplete Rev14 factorial")


def extend(index, cells):
    """Called after earlier.extend has checked the frozen manifests and Rev12."""
    e._scheduled()
    c.require_seal()
    active = tuple(x for x in cells if x.family in c.ARCHIVES)
    c.check_roster(c.META, active)
    roster = {(x.family, x.index, x.rep_seed): x for x in active}
    _panels(index, roster, 7)
    _panels(index, roster, 8)
    _baselines(index, roster)
    _factorial(index, roster)
