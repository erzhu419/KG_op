"""Prepare a read-only reuse index on the scheduler. No model restore in preflight.

The file given to init contains provenance only. The separate truth file is
opened lazily by downstream audit workers after the global verification seal.
"""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import pickle

from . import contract as c
from . import execution as e
from .execution import _require
from .worker import audit_request

ART = c.ROOT / "paper_artifacts"
ECKG = "v2_or_eckg_sure_confirm_v1"
B1 = "v2_or_plan_b_fair_single_slot_v1"
GRID = "OPSD_EuroGrid"
DES = ("Inventory_CrossHorizon", "Queueing_CrossHorizon", "Traffic_Ingolstadt")
ARCHIVE = ("v2_or_rev7_or_panel_v1/prior_and_simopt", "v2_or_rev8_definitive_v1")
SWITCH = {"NoLowpass": "lowpass", "NoWhitening": "ortho", "NoPruning": "sparse"}
PINS = {
    "NoLowpass": (
        "a0fa582e33bc8fd4d97f61ac4c25e2286ebefa28b03c9223c688573f257232d2",
        "6349f355ebcd3d4dc1ff714b494b1c9e627caee887139fe876ab69f9fc461d49",
        "7d195446f0ac1dc3fad91cd5af50b4dff9f5b254b8a30bf05da6262872345512"),
    "NoWhitening": (
        "6db75e445ff72f29d276a12ae2ef66e0c1a66eae450110a9513971b5e1f35719",
        "32887c5ef04ef63cc918ac25d3c221477398ef743683b37d84d4d2cf662a7a07",
        "b99e2c45699acfc6bf3209877245b89474c4c193214f36c85de758ca01b4dd61"),
    "NoPruning": (
        "2a8b94303dc1db17c78bc8f954333e0a4bf8a89b9b4bafe686440b394aef4eae",
        "b47f85e6d7f2c4d9b4e9527b42b0d8f53604ada30d7303533cef2c88addd869f",
        "b7b056fcf8b020d342bb122ece1b978942dd328c4226cf8ae0a7c10caf873bb0"),
}
META_PINS = {
    c.META: (c.LEDGER[c.META], c.MANIFEST, 656),
    ECKG: ("6a15ba9ed6fd2f684ce46ad662c3a919c06bf266249a9acbe6396a821b934596",
           "249842acb4e0a34a1c671123dc83d02e526c409e5f4bda3bd27d625a97a5037b", 720),
}
FAIR = {
    "b1a": "b85fe54db89e90429863f5005680d8dbf08ec2014d5a8dc62788fc9ddc4bb3ef",
    "b1b": "a5f4660b464e055efb3ce15624b3c847c911cacb7d6bbd5cc56b62697baec5bc",
}


def models():
    return {f"{arm}/{family}": {"sha": digest, "archive": c.ARCHIVES[family],
            "paths": [f"{prefix}/bundles/{family}/prior_no_{SWITCH[arm]}.pkl" for prefix in ARCHIVE]}
            for arm, hashes in PINS.items() for family, digest in zip(DES, hashes, strict=True)}


def _task(cell):
    return e._sha(e._json([cell.family, cell.index, cell.task_id, cell.fingerprint, cell.audit_seed]))


def _measure(n, split, obj, prob):
    from .analysis import _risk
    missing = obj is None
    _require((not missing and math.isfinite(obj)) or (missing and split == "verification"),
             "Missing or invalid operating cost")
    r = _risk(prob, n)
    return dict(n_audit_samples=n, audit_split=split, mc_objective_mean=obj,
                objective_not_retained=missing, mc_violation_prob=prob,
                mc_violation_count=r["violations"], safety_audit_class=r["classification"])


class Index:
    def __init__(self):
        self.files, self.anchors, self.records = {}, {}, {}
        self.bindings, self.anchor_policies, self.primaries = {}, {}, {}

    def bind(self, source, parents, schema, *, chain=False, independent=True):
        """Bind the actual decision path(s) to the outcome, separately from its scalar digest."""
        self.bindings[source] = dict(parents=tuple(p.relative_to(ART).as_posix() for p in parents),
                                     schema=schema, chain=chain, independent=independent)

    def finalize(self):
        """Retain unsupported keys as blockers. Today's hash does not authenticate an old vector."""
        blocked = 0
        for item in self.records.values():
            evidence = []
            independent, objectives = set(), set()
            for src in item["sources"]:
                link = self.bindings[src]
                digests = {p: self.files[p] for p in link["parents"]}
                _require(digests and src not in digests, "Missing historical decision")
                retained = src in item.get("objective_sources", ())
                if link["independent"]:
                    # A repeated projection or copied decision is not a second observation.
                    pair = (next(iter(digests.values())), self.files[src])
                    independent.add(pair)
                    if retained:
                        objectives.add(pair)
                evidence.append(dict(source=src, audit_sha=self.files[src], parent_sha=digests,
                                     schema=link["schema"], chain=link["chain"],
                                     independent=link["independent"], provides_objective=retained))
            distinct = len({x for x, _ in independent}) > 1 and len({y for _, y in independent}) > 1
            chain = any(row["chain"] for row in evidence)
            item["provenance"] = evidence
            item["quarantined"] = not (chain or distinct or item.get("independent_primary"))
            objective_ok = (any(row["chain"] and row["provides_objective"] for row in evidence) or
                            (len({x for x, _ in objectives}) > 1 and len({y for _, y in objectives}) > 1))
            if item["request"]["split"] == "verification" and not objective_ok:
                # B1 proves the law risk, but does not retain its objective.
                # A lone older objective cannot acquire B1's stronger provenance.
                item["value"].update(mc_objective_mean=None, objective_not_retained=True)
            blocked += int(item["quarantined"])
        return blocked

    def anchor_policy(self, cell, plan_b=None):
        """Derive a canonical vector from the same pinned factory used by the truth worker."""
        task = _task(cell)
        if task not in self.anchor_policies:
            e._scheduled()
            from .worker import _problem
            p = _problem(cell, plan_b)
            req = audit_request(cell, p.domain_heuristic_anchor(), "audit")
            _require(not (p.search_calls or p.verification_calls or p.audit_calls), "Nonempty anchor counters")
            self.anchor_policies[task] = req["policy"]
        return self.anchor_policies[task]

    def check_alias(self, cell, policy, *, primary=None, require_anchor=False):
        """Old producers short-circuited allclose. Such a copy is usable only on exact identity."""
        anchor = self.anchor_policies[_task(cell)]
        req = audit_request(cell, policy, "audit")
        if require_anchor:
            _require(req["key"] == self.anchors[_task(cell)]["request_key"],
                     "Claimed anchor is a different policy")
        for other in (anchor, primary):
            if other is not None:
                _require(len(other) == len(req["policy"]), "Historical policy dimension changed")
                if all(abs(a - b) <= 1e-10 for a, b in zip(req["policy"], other)):
                    _require(req["key"] == audit_request(cell, other, "audit")["key"],
                             "Approximate historical alias requires reconciliation")

    def record(self, path, digest):
        name = Path(path).relative_to(ART).as_posix()
        _require(self.files.setdefault(name, digest) == digest, f"Changed receipt {name}")
        return name

    def read(self, path):
        raw = path.read_bytes()
        self.record(path, e._sha(raw))
        return json.loads(raw)

    def check_anchor(self, cell, obj, prob):
        val = _measure(8000 if cell.family == GRID else 2000, "audit", obj, prob)
        anchor = self.anchors[_task(cell)]
        _require(all(anchor[k] == v for k, v in val.items()), f"Anchor mismatch {cell.task_id}")

    def anchor(self, cell, obj, prob, policy=None):
        val = _measure(8000 if cell.family == GRID else 2000, "audit", obj, prob)
        if policy is not None:
            req = audit_request(cell, policy, "audit")
            _require(self.anchor_policies.setdefault(_task(cell), req["policy"]) == req["policy"],
                     "Conflicting anchor vector")
            val["request_key"] = req["key"]
        _require(self.anchors.setdefault(_task(cell), val) == val, f"Conflicting anchors {cell.task_id}")

    def add(self, cell, policy, split, objective, prob, source):
        _require(source in self.files, "Untracked source")
        req = audit_request(cell, policy, split)
        val = _measure(req["n_eval"], split, objective, prob)
        item = self.records.setdefault(req["key"], dict(request=req, value=val, sources=[]))
        prev = item["value"]
        _require(item["request"] == req and prev["mc_violation_count"] == val["mc_violation_count"],
                 f"Conflicting audit {source}")
        if objective is not None:
            _require(prev["mc_objective_mean"] in (None, objective), f"Conflicting cost {source}")
            item["value"] = val
            providers = item.setdefault("objective_sources", [])
            if source not in providers:
                providers.append(source)
        if source not in item["sources"]:
            item["sources"].append(source)


def _lookup(row, cells):
    key = row["family"], int(row["target_task_idx"]), int(row["rep_seed"])
    cell = cells[key]
    _require((cell.task_id, cell.seed, cell.audit_seed) ==
             (row["task_id"], int(row["seed"]), int(row["audit_seed"])), f"Unpaired stream {key}")
    return cell


def _core_identity(sv, aud, row):
    slot = int(row["selected_slot"]) if row["selected_slot"] else None
    choices = sv["shortlist_policies"]
    roles = sv["shortlist_roles"]
    dimension = int(row["policy_dim"])
    _require(dimension == sv["policy_dim"] == aud["policy_dim"] and dimension > 0
             and all(len(x) == dimension for x in choices), "Historical policy dimension")
    _require(len(choices) == len(roles) and choices and choices[0] == sv["primary_policy"]
             and roles == aud["shortlist_roles"]
             and slot == sv["selected_slot"] == aud["selected_slot"]
             and row["selected_role"] == sv["selected_role"] == aud["selected_role"]
             and (slot is not None) == sv["certified"] == (sv["deployed_policy"] is not None),
             "Historical nomination mismatch")
    if slot is not None:
        _require(0 <= slot < len(choices) and sv["deployed_policy"] == choices[slot]
                 and roles[slot] == row["selected_role"], "Historical selection mismatch")


def _core_metrics(cell, row, aud):
    """Cross-check raw outcomes against pinned columns before any cache insertion."""
    n = 8000 if cell.family == GRID else 2000
    dep, law = aud["deployed_audit"], aud["verif_law_audit"]
    certified = aud["certified"]
    _require((dep is not None) == certified and (law is not None) == (certified and cell.family == GRID),
             "Unexpected deployed or verification-law audit")
    for key in ("primary_audit", "anchor_audit", "deployed_audit", "verif_law_audit"):
        val = aud[key]
        if val is None:
            continue
        split = "verification" if key == "verif_law_audit" else "audit"
        _require(val["audit_split"] == split and val["n_audit_samples"] == n and
                 type(val["mc_violation_count"]) is int and
                 val["mc_violation_count"] / n == val["mc_violation_prob"], "Invalid raw audit counts")
    if certified and aud["selected_slot"] == 0:
        _require(all(aud["primary_audit"][k] == dep[k] for k in
                     ("mc_objective_mean", "mc_violation_count", "mc_violation_prob")),
                 "Primary policy disagrees with its own deployment")
    op = dep if certified else aud["anchor_audit"]
    _require(op["mc_objective_mean"] == aud["status_quo_loss"] == float(row["status_quo_loss"]),
             "Operating cost mismatch")
    if certified:
        _require(dep["mc_objective_mean"] == float(row["certified_deployed_mc_obj"])
                 and dep["mc_violation_prob"] == float(row["deployed_mc_viol_prob"])
                 and dep["safety_audit_class"] == row["safety_audit_class"], "Invalid deployment metrics")
    else:
        _require(not row["certified_deployed_mc_obj"] and not row["deployed_mc_viol_prob"],
                 "Abstention recorded as deployment")
    _require(law["mc_violation_prob"] == float(row["verif_law_mc_viol_prob"]) if law else
             not row["verif_law_mc_viol_prob"], "Verification-law rate mismatch")


def _core(index, cells):
    for name, (sha, manifest, count) in META_PINS.items():
        directory = ART / name
        ledger = directory / "per_run_ledger.csv"
        rows = list(csv.DictReader(io.StringIO(c.checked(ledger, sha).decode())))
        index.record(ledger, sha)
        _require(len({row["job_id"] for row in rows}) == len(rows) == count, "Wrong core roster")
        for row in rows:
            cell, job = _lookup(row, cells), row["job_id"]
            stages = directory / "stages"
            decision = stages / "search_and_verify/items" / f"{job}.json"
            sv = index.read(decision)
            path = stages / "audit_and_summarize/items" / f"aud_{job}.json"
            aud = index.read(path)
            src = path.relative_to(ART).as_posix()
            for rec, truth in ((sv, False), (aud, True)):
                _require((rec["job_id"], rec["manifest_sha256"], rec["execution_code_sha256"],
                          rec["truth_used"], rec["task_id"], rec["seed"], rec["rep_seed"], rec["method_name"]) ==
                         (job, manifest, c.SEALED, truth, cell.task_id, cell.seed, cell.rep_seed,
                          row["method_name"]), f"Core source mismatch {job}")
            _require(sv["certified"] == aud["certified"] == (row["certified"] == "True")
                     and aud["audit_seed"] == cell.audit_seed
                     and aud["status_quo_loss"] == float(row["status_quo_loss"])
                     and aud["primary_audit"]["mc_objective_mean"] == float(row["primary_slot0_mc_obj"]),
                     f"Core result mismatch {job}")
            _core_identity(sv, aud, row)
            _core_metrics(cell, row, aud)
            anc = aud["anchor_audit"]
            x0 = index.anchor_policy(cell)
            index.anchor(cell, float(row["anchor_mc_obj"]), float(row["anchor_mc_viol_prob"]), x0)
            index.check_alias(cell, sv["primary_policy"])
            if sv["certified"]:
                index.check_alias(cell, sv["deployed_policy"], primary=sv["primary_policy"])
            index.bind(src, [decision], "core:raw_counts_split_seed_no_parent_hash")
            index.primaries[(name, job)] = sv["primary_policy"]
            index.check_anchor(cell, anc["mc_objective_mean"], anc["mc_violation_prob"])
            for role, split in (("primary", "audit"), ("deployed", "audit"), ("deployed", "verification")):
                if role == "deployed" and not sv["certified"] or split == "verification" and cell.family != GRID:
                    continue
                val = aud["verif_law_audit" if split == "verification" else role + "_audit"]
                _require(val["audit_split"] == split and val["n_audit_samples"] == (8000 if cell.family == GRID else 2000),
                         f"Core law mismatch {job}")
                index.add(cell, sv[role+"_policy"], split, val["mc_objective_mean"], val["mc_violation_prob"], src)


def _fac_metrics(stabilize, compact, second):
    _require(compact["execution_code_sha256"] == c.SEALED and
             stabilize([t for t, _ in second]) == compact["items"],
             "FAC receipts differ from pinned compact inputs")


def _fac(index, cells):
    b = e._plan_b()
    c.checked(b.__file__, "c2f062bf24a59c276eda29469d6e1a641214bd60f8bd0da51d8690974a1c01c0")
    path = ART / c.FAC
    rev = ART / "v2_or_rev13_exact_pairing_v1"
    first = b._validate_full_stage_with_shas(path, "stage1", rev, c.SEALED)
    second = b._validate_full_stage_with_shas(path, "stage2", rev, c.SEALED, s1_shas=[sha for _, sha in first])
    from .analysis import COMPACT
    cpath = path / "plan_b_facsize_compact_inputs.json"
    compact = json.loads(c.checked(cpath, COMPACT))
    index.record(cpath, COMPACT)
    _fac_metrics(b._stabilize, compact, second)
    for stream, (s, ss), (t, ts) in zip(b.build_roster(), first, second, strict=True):
        cell = cells["FACSIZE-Ext", stream["target_idx"], stream["rep_seed"]]
        index.record(b.stage_item_path(path, "stage1", stream), ss)
        src = index.record(b.stage_item_path(path, "stage2", stream), ts)
        fp = b.verify_stream_fingerprint(b._make_problem(stream), stream, rev13_dir=rev)
        _require(fp == cell.fingerprint and t["audit_seed"] == cell.audit_seed, "FAC network or seed")
        b._validate_stage2_source(s, t, expected_s1_sha=ss, cell=stream)
        index.anchor(cell, t["anchor_obj"], t["anchor_viol"], index.anchor_policy(cell, b))
        index.bind(src, [b.stage_item_path(path, "stage1", stream)],
                   "PlanB:parent_hash_seed_and_pinned_producer_n2000", chain=True)
        for arm, v in t["audited_runs"].items():
            r = s["runs"][arm]
            index.check_alias(cell, r["primary_policy"])
            if v["certified"]:
                index.check_alias(cell, r["deployed_policy"], primary=r["primary_policy"])
            index.add(cell, r["primary_policy"], "audit", v["primary_mc_obj"], v["primary_mc_viol"], src)
            if v["certified"]:
                index.add(cell, r["deployed_policy"], "audit", v["sq_loss"], v["deployed_viol"], src)


def _fair_choice(search, decision, k):
    if k:
        nominee = search["fair_nominees"][k]["policy"]
    else:
        _require(len(search["shortlist"]) == 1, "B1b shortlist")
        nominee = search["shortlist"][0][1]
    _require(decision["deployed_policy"] == (nominee if decision["certified"] else None),
             "B1 deployment does not match nominee")


def _fair_metrics(row, a):
    _require(a["deployed_mc_obj"] == a["status_quo_loss"] == float(row["status_quo_loss"])
             and a["deployed_mc_viol_prob"] == float(row["deployed_mc_viol_prob"])
             and a["safety_audit_class"] == row["safety_audit_class"], "B1 deployment mismatch")


def _counts(row, **expected):
    for name, n in expected.items():
        _require(type(row.get(name)) is int and row[name] == n, f"Wrong historical {name}")


def _audit_evidence(cell, rec):
    """Reject contradictory metadata even when the producer normally omitted it."""
    fields = dict(audit_seed=cell.audit_seed, n_audit=8000 if cell.family == GRID else 2000,
                  audit_split="audit", verif_law_seed=cell.audit_seed+500_009,
                  verif_law_audit_seed=cell.audit_seed+500_009, verif_law_split="verification")
    for name, value in fields.items():
        if name in rec:
            _require(type(rec[name]) is type(value) and rec[name] == value,
                     f"Contradictory historical {name}")


def _fair_stream(index, lane, search, verification, audit, rows, cell, source):
    """Check all arms and physical charges before exposing a single B1 measurement."""
    from .earlier import _match
    frozen = lane == "b1a"
    grid = cell.family == GRID
    for rec, stage in ((search, "search"), (verification, "verify"), (audit, "audit")):
        _match(rec, stage=f"{lane}_{stage}")
        _require(rec.get("truth_used") is (stage == "audit"), "B1 truth flag")
        _audit_evidence(cell, rec)
    _counts(search, search_calls=136, verif_seed=cell.seed+200_007)
    if frozen:
        _counts(audit, audit_seed=cell.audit_seed)
        _counts(verification, verif_seed=cell.seed+200_007)
        _require(set(search["fair_nominees"]) == set(verification["arms"]) == set(audit["arms"])
                 == {"253", "260"}, "B1a arm roster")
        for rec in (search, verification, audit):
            _match(rec, job_id=search["cell_id"], stream_idx=search["idx"])
        _match(search, family=cell.family, target_task_idx=cell.index, rep_seed=cell.rep_seed, seed=cell.seed)
        original = index.primaries[(search["campaign"], search["cell_id"])]
        _require(search["cascade_primary_policy"] == original, "B1a archived primary changed")
    # B1b records no audit_seed. Bind the manifest-derived seed and counts
    # to the pinned row and hash-chained nominee, never default a missing B1a field.
    paid = {}
    for row in rows:
        k = int(row["K"])
        arm = ("B1a-FairFrozen-K" if frozen else "B1b-FairCoDesigned-K") + str(k)
        kstar = {253:6, 260:7}[k]
        _match(row, arm=arm, K=str(k), k_star=str(kstar), audit_seed=str(cell.audit_seed),
               verif_seed=str(cell.seed+200_007), verification_calls=str(k), search_calls="136")
        if frozen:
            _match(row, campaign=search["campaign"], job_id=search["cell_id"])
            nominee = search["fair_nominees"][str(k)]
            r, a = verification["arms"][str(k)], audit["arms"][str(k)]
            _counts(r, configured_verification_calls=k)
            _counts(a, K=k)
        else:
            _match(search, cell_id=f"{cell.family}_t{cell.index:02d}_s{cell.rep_seed}_{arm}")
            nominee, r, a = search, verification, audit
            _counts(r, verification_calls=k)
        for rec in (r, nominee):
            _match(rec, arm=arm)
            _counts(rec, K=k, k_star=kstar)
        _match(a, arm=arm, status_quo_loss=float(row["status_quo_loss"]))
        _audit_evidence(cell, a)
        if "K" in a:
            _counts(a, K=k)
        certified = row["certified"] == "True"
        obs = int(row["observed_violations"])
        _counts(r, observed_violations=obs)
        _require(0 <= obs <= k and certified == (obs <= kstar)
                 and a["certified"] is r["certified"] is certified, "B1 certification")
        _fair_choice(search, r, str(k) if frozen else None)
        n = (8000 if grid else 2000) if certified else 0
        if frozen:
            _counts(a, arm_audit_calls=n, arm_verif_law_calls=n if grid else 0)
        else:
            _counts(a, audit_calls=n, verif_law_audit_calls=n if grid else 0)
            _match(row, audit_calls=str(n), verif_law_audit_calls=str(n if grid else 0))
        if not certified:
            _match(a, deployed_mc_obj=None, deployed_mc_viol_prob=None, verif_law_viol_prob=None,
                   status_quo_loss=float(row["anchor_mc_obj"]), safety_audit_class="abstained")
            _match(row, deployed_mc_viol_prob="", verif_law_viol_prob="", safety_audit_class="abstained")
            continue
        _fair_metrics(row, a)
        _match(a, verif_law_viol_prob=float(row["verif_law_viol_prob"]) if grid else None)
        x = r["deployed_policy"]
        request = audit_request(cell, x, "audit")
        metrics = (x, a["deployed_mc_obj"], a["deployed_mc_viol_prob"], a["verif_law_viol_prob"])
        _require(paid.setdefault(request["key"], metrics) == metrics, "Conflicting B1 shared audit")
    if frozen:
        n = len(paid) * (8000 if grid else 2000)
        _counts(audit, audit_calls_executed=n, verif_law_audit_calls_executed=n if grid else 0)
        for row in rows:
            _match(row, stream_audit_calls_executed=str(n), stream_verif_law_calls_executed=str(n if grid else 0))
    for x, objective, risk, law in paid.values():
        index.add(cell, x, "audit", objective, risk, source)
        if grid:
            index.add(cell, x, "verification", None, law, source)


def _fair(index, cells):
    for lane, sha in FAIR.items():
        ledger = ART / B1 / f"{lane}_paired_rows.csv"
        rows = list(csv.DictReader(io.StringIO(c.checked(ledger, sha).decode())))
        index.record(ledger, sha)
        id_field = "job_id" if lane == "b1a" else "cell_id"
        paired = {(r[id_field], r["arm"]): r for r in rows}
        _require(len(paired) == len(rows) == 344, "Wrong fair roster")
        stages = ledger.parent / "stages"
        for i in range(172 if lane == "b1a" else 344):
            path = stages / (lane+"_audit") / f"{i:03d}.json"
            src = path.relative_to(ART).as_posix()
            vpath = stages / (lane+"_verify") / path.name
            spath = stages / (lane+"_search") / path.name
            s, v, t = index.read(spath), index.read(vpath), index.read(path)
            _require(v["search_receipt_sha256"] == t["search_receipt_sha256"] ==
                     index.files[spath.relative_to(ART).as_posix()] and s["cell_id"] == v["cell_id"]
                     and s["idx"] == i and s["execution_code_sha256"] == c.SEALED, "B1 search provenance")
            _require(t["verify_receipt_sha256"] == index.files[vpath.relative_to(ART).as_posix()]
                     and v["execution_code_sha256"] == t["execution_code_sha256"] == c.SEALED
                     and v["cell_id"] == t["cell_id"] and v["idx"] == t["idx"] == i, "B1 provenance")
            labels = [t["arms"][k]["arm"] for k in ("253", "260")] if lane == "b1a" else [t["arm"]]
            matched = [paired.pop((t["cell_id"], label)) for label in labels]
            cell = _lookup(matched[0], cells)
            _require(all(_lookup(row, cells) == cell for row in matched), "Unequal B1 streams")
            schema = ("B1a:raw_seed_shared_exact_policy" if lane == "b1a" else
                      "B1b:seed_from_pinned_paired_row_and_producer_no_raw_seed")
            index.bind(src, [spath, vpath, ledger], schema, chain=True)
            _fair_stream(index, lane, s, v, t, matched, cell, src)
            if lane == "b1a" and s.get("archived_sv_checked") is True:
                # The reconstructed cascade primary in a separate, hash-linked
                # search is a vector witness for its operating audit only.
                key = audit_request(cell, s["cascade_primary_policy"], "audit")["key"]
                index.records[key]["independent_primary"] = dict(
                    search=spath.relative_to(ART).as_posix(), search_sha=t["search_receipt_sha256"],
                    witness=src, witness_sha=index.files[src])
        _require(not paired, "Missing B1 outcomes")


U3_COMPLETION = "9c86e8f09422ae23ae89c2f95213d69d4e6c17cd81b66a58b957dbd7dfc3bf3a"


def _check_u3():
    completion = json.loads(c.checked(
        ART / "v2_or_u3_confirm_v1/stages/source_archive/completion.json", U3_COMPLETION))
    _require(completion["status"] == "complete" and
             completion["execution_code_sha256"] == c.manifest()["reuse_source_execution_code_sha256"]
             and all(completion["prior_diagnostics"][family]["archive_sha256"] == digest
                     for family, digest in c.ARCHIVES.items()), "U3 completion does not match inputs")


def _accept(doc):
    from .parity import validate_cases
    parity = doc["parity"]
    _require(doc["schema"] == 1 and doc["runtime"] == e._runtime() and doc["models"] == models()
             and doc["anchors"] == 110 and doc["keys"] > 0 and doc["files"] > 0
             and doc["u3_completion"] == U3_COMPLETION and 0 <= doc["quarantined"] <= doc["keys"]
             and parity["owner"].get("node") in {f"node00{i}" for i in range(1, 7)}
             and parity["owner"].get("task") and parity["status"] == "complete" and parity["v2_or"] == c.SEALED
             and parity["simulation_calls"] == parity["fits"] == 0
             and set(parity["cases"]) == {"zero_innovation_revisit", "all_zero", "positive", "no_eligible"}
             and set(parity["cases"]["positive"]) == {"single", "admission"}
             and parity["direct_scores_are_unconditional_fallback"] is False, "History preflight incomplete")
    validate_cases(parity["cases"])


def prepare(directory, *, retry_failed=None):
    """Publish the entire read-only index once. Keep every failed attempt."""
    owner = e._scheduled()
    directory = directory.resolve()
    root = e.CAMPAIGN
    output = directory / "historical.json"
    e._campaign_paths(root / "run", output)
    _require(not directory.exists() and not (root / "run").exists()
             and not (root / "controlled-ab.registration").exists(),
             "History or run already present. Reconcile prior work")
    attempts = root / "preflight-attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    prior = sorted(attempts.iterdir())
    _require([item.name for item in prior] == [f"{i:06d}" for i in range(len(prior))],
             "Preflight attempt history is incomplete")
    prev = None
    for i, item in enumerate(prior):
        failure = item / "failed.json"
        _require(failure.is_file(), "Preflight in progress or interrupted. Reconcile first")
        raw = failure.read_bytes()
        event = json.loads(raw)
        _require(event["attempt"] == i and event["previous"] == prev
                 and event["start"] == e._hash(item / "start.json"),
                 "Changed preflight attempt")
        prev = e._sha(raw)
    _require(prev == retry_failed, "Check scheduler logs and provide the last failure digest")
    attempt = attempts / f"{len(prior):06d}"
    attempt.mkdir()  # Only one caller may claim a given predecessor.
    start = e._new(attempt / "start.json", e._json(dict(owner=owner, previous=prev)))
    staging = attempt / "index"
    staging.mkdir()
    try:
        result = _prepare_index(staging, owner)
    except Exception as exc:
        error = dict(attempt=len(prior), previous=prev, start=start, error=type(exc).__name__)
        digest = e._new(attempt / "failed.json", e._json(error))
        raise RuntimeError(f"Historical preflight failed. Failure SHA-256 {digest}") from exc
    # A crash or lost ACK here must be reconciled. It is never an automatic retry.
    staging.rename(directory)
    return dict(result, historical=str(output))


def _prepare_index(directory, owner):
    from . import earlier, legacy, parity
    runtime = e._runtime()
    output = directory / "historical.json"
    e._new(directory / "preflight.json", e._json({"owner": owner, "runtime": runtime}))
    _check_u3()
    numerical = parity.run()
    for family, pin in c.ARCHIVES.items():
        _require(c.archive_digest(family) == pin, "Wrong U3 archive")
        c.checked(ART / "v2_or_u3_confirm_v1/source_bundles" / family / "archive.json", pin)
    for item in models().values():
        for path in item["paths"]:
            c.checked(ART / path, item["sha"])
    for files in c.EXTERNAL.values():
        for path, pin in files.items():
            c.checked(c.ROOT / path, pin)
    c.checked(ART / "v2_or_rev10_or_complete_v1/facsize_prior_default.pkl", c.FAC_PRIOR)
    cells = {(x.family, x.index, x.rep_seed): x for group in c.LEDGER for x in c.cells(group)}
    index = Index()
    _core(index, cells)
    _fac(index, cells)
    _require(set(index.anchors) == {_task(cell) for cell in cells.values()}, "Incomplete anchor coverage")
    _fair(index, cells)
    earlier.extend(index, tuple(cells.values()))
    legacy.extend(index, tuple(cells.values()))
    index.finalize()
    truth = {"anchors": index.anchors, "records": index.records, "files": index.files}
    digest = e._new(directory / "audit-index.json", e._json(truth))
    doc = dict(schema=1, runtime=runtime, models=models(), truth_sha=digest, parity=numerical,
               u3_completion=U3_COMPLETION,
               quarantined=sum(bool(item["quarantined"]) for item in index.records.values()),
               anchors=len(index.anchors), keys=len(index.records), files=len(index.files))
    _accept(doc)
    sha = e._new(output, e._json(doc))
    return dict(historical_sha=sha, models=len(models()), truth_sha=digest,
                quarantined=doc["quarantined"],
                anchors=doc["anchors"], keys=doc["keys"], files=doc["files"], simulation_calls=0)


def check_requests(store, parent):
    """Scheduled coordinator only. Check every sealed request before dispatching truth."""
    from .worker import verified_keys
    e._scheduled()
    rows = store._parents("truth", parent)
    history = store.historical()
    records = history._outcomes()["records"]
    blocked = set()
    for i, ((arm, cell), row) in enumerate(zip(store.pairs, rows, strict=True)):
        verification = store._input("verification", i, row)
        keys = verified_keys(cell, arm, verification)
        anchor = history.anchor(cell)["request_key"]
        _require(keys["anchor"] == anchor, "Verification anchor differs from history")
        for key in set(keys.values()) - {anchor}:
            if key in records and records[key]["quarantined"]:
                blocked.add(key)
    _require(not blocked, f"Reconcile {len(blocked)} quarantined audit keys before truth: "
             f"{sorted(blocked)[:3]}")


class Historical:
    def __init__(self, path, sha256):
        self.path = Path(path).resolve(strict=True)
        self.doc = json.loads(c.checked(self.path, sha256))
        _accept(self.doc)
        # Never parse historical observations in fitting/search/verification.
        _require(e._hash(self.path.with_name("audit-index.json")) == self.doc["truth_sha"],
                 "Historical truth digest mismatch")
        self._truth = None

    def prior(self, arm, family):
        e._scheduled()
        _require(arm in c.STRUCTURE and family in c.ARCHIVES, "Unknown prior")
        if arm == "Unary36" or family == GRID:
            return None
        from .adapters import bind_fitted
        model = self.doc["models"][f"{arm}/{family}"]
        raw = c.checked(ART / model["paths"][0], model["sha"])
        return bind_fitted(arm, family, pickle.loads(raw))

    def _outcomes(self):
        e._scheduled()
        if self._truth is None:
            truth = json.loads(c.checked(self.path.with_name("audit-index.json"), self.doc["truth_sha"]))
            _require((len(truth["records"]), len(truth["files"]), len(truth["anchors"])) ==
                     (self.doc["keys"], self.doc["files"], self.doc["anchors"]), "Truncated audit index")
            self._truth = truth
        return self._truth

    def anchor(self, cell):
        return dict(self._outcomes()["anchors"][_task(cell)])

    def audit(self, req):
        key = req["key"]
        body = {k:v for k,v in req.items() if k != "key"}
        _require(e._sha(e._json(body)) == key, "Wrong audit key")
        truth = self._outcomes()
        item = truth["records"].get(key)
        if item is None:
            return None
        _require(not item["quarantined"], "Ambiguous historical mapping. Reconcile before new draws")
        _require(item["request"] == req and item["sources"] and
                 all(x in truth["files"] for x in item["sources"]), "Missing audit provenance")
        return dict(item["value"], historical_sources=item["sources"].copy())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--retry-failed", help="Reconciled prior preflight failure SHA-256")
    args = parser.parse_args()
    print(json.dumps(prepare(args.directory, retry_failed=args.retry_failed), sort_keys=True))
