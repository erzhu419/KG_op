"""Cross-check Rev10/12/13 deployments against the corresponding paid audits.

Only extend a scheduler preflight's in-memory index. Use full-precision stage
items for policy keys and values. The compact files authenticate outcomes but
omit policy vectors, and Rev12/13 round their published floats to 12 digits.
"""

from . import contract as c
from . import execution as e
from .execution import _require
from .historical import _audit_evidence

ART = c.ROOT / "paper_artifacts"
GRID = "OPSD_EuroGrid"
FAC = "FACSIZE-Ext"
# Directory, compact inputs, compact digest, stage 1 and stage 2 job digests.
PINS = {
    10: ("v2_or_rev10_or_complete_v1", "rev10_complete_compact_inputs.json",
         "3615cdc5571dbe6347a329d9b24a5ec4e2f7b2034c918dde5a7057f95213ac6f",
         "bbd5b096307d6a494249de3af6d80903b0b90d218d240b26da8a0f9dd17011a5",
         "ed6ef786e1dbe95ec127ba852fb9b20173f3e80c461aed2a86b56e23b11e281d"),
    12: ("v2_or_rev12_exact_audit_v1", "rev12_exact_audit_compact_inputs.json",
         "88153aaeaf75c8fbbb265730554f0216b7f01c61d1bd7d33e62c42105eb61443",
         "abe7ff10fa6a509c3d511dd7c3198677d6330d7f96d976fa3312cf7a5cfc401c",
         "386e076839ae65b76f25d0c4707b5fec333976ccf4449af7784c18085d8ad80e"),
    13: ("v2_or_rev13_exact_pairing_v1", "rev13_exact_pairing_compact_inputs.json",
         "891f23315faeff74f4f363775ce3a8f945bb02ef393b5f1c461042d4a26aac39",
         "4696cf4cb5c168e1caf17c1cc7d6cada8a51717f731690fe88ec47c51d43ccf6",
         "0f847fda6f2a9eecf08a49514d338ff9051152c0b287008ceebf1f009545ea09"),
}


def _pinned(index, path, sha):
    doc = index.read(path)
    _require(index.files[path.relative_to(ART).as_posix()] == sha, f"Wrong historical digest {path}")
    return doc


def _projection(obj, revision):
    if isinstance(obj, dict):
        return {k: _projection(v, revision) for k, v in obj.items()
                if not (revision == 10 and k == "deployed_policy")}
    if isinstance(obj, list):
        return [_projection(v, revision) for v in obj]
    if revision != 10 and isinstance(obj, float):
        return float(f"{obj:.12g}")
    return obj


def _match(row, **fields):
    for key, value in fields.items():
        _require(key in row and row[key] == value, f"Wrong {key} in {row.get('job_id', 'historical row')}")


def _targets(index):
    # run_rev7_closedloop_study._load_active_family_specs supplies all three
    # revisions with the original DES specifications and the later 336h Grid.
    by_name = {f["name"]: f for f in c.manifest()["families"]}
    for campaign in ("v2_or_eckg_sure_confirm_v1", c.META):
        doc = index.read(ART / campaign / "sealed_manifest.json")
        _match(doc, campaign_name=campaign, sealed_complete=True, sealed_execution_code_sha256=c.SEALED)
        families = {f["name"]: f for f in doc["families"]}
        for name in ({GRID} if campaign == c.META else set(by_name) - {GRID}):
            _match(families[name], **{k: by_name[name][k] for k in
                                      ("kind", "target_config", "target_eval_seeds",
                                       "audit_replications", "audit_seed_base")})
    return by_name


def _stream(cell, first, last, revision, targets):
    _audit_evidence(cell, last)
    common = dict(target_idx=cell.index, task_id=cell.task_id, rep_seed=cell.rep_seed)
    _match(first, **common, cell_seed=cell.seed)
    _match(last, **common)
    if revision != 12:
        _match(last, cell_seed=cell.seed)
    if cell.family == FAC:
        _require(revision in (10, 13) and cell.audit_seed == 970000 + 997*cell.index,
                 "FACSIZE network or audit seed mismatch")
        _match(first, task_seed=950000 + 521*cell.index, n_fac=(18, 24)[cell.index % 2])
        _match(last, n_fac=first["n_fac"])
        if revision == 13:
            _match(first, task_fingerprint=cell.fingerprint)
            _match(last, task_fingerprint=cell.fingerprint, task_seed=first["task_seed"],
                   audit_seed=cell.audit_seed)
    else:
        spec = targets[cell.family]
        _require(cell.rep_seed in spec["target_eval_seeds"]
                 and cell.audit_seed == spec["audit_seed_base"] + 997*cell.index
                 and spec["audit_replications"] == (8000 if cell.family == GRID else 2000),
                 "Wrong historical audit design")
        if revision != 13:
            _match(first, family=cell.family)
            _match(last, family=cell.family)


def _add(index, cell, run, audit, source, revision):
    # Shared fields include certification, role, slot counts, and (in Rev10)
    # the deployed vector itself. No policy is available on abstention.
    _match(audit, **{k: run[k] for k in run.keys() & audit.keys()})
    certified, policy = run["certified"], run["deployed_policy"]
    _require(type(certified) is bool and certified is audit["certified"]
             and certified == (policy is not None), f"Wrong deployment in {source}")
    if "anchor_obj" in audit:
        index.check_anchor(cell, audit["anchor_obj"], audit["anchor_viol"])
    if not certified:
        index.check_anchor(cell, audit["sq_loss"], audit["operating_viol"])
        return
    _match(audit, operating_viol=audit["deployed_viol"])
    _audit_evidence(cell, audit)
    if cell.family != FAC:
        index.check_alias(cell, policy)
    index.add(cell, policy, "audit", audit["sq_loss"], audit["deployed_viol"], source)
    if cell.family == GRID:
        # These studies retained only violation probability under the
        # independent verification law (8,000 draws, audit seed + 500009).
        key = "verif_pool_viol" if revision == 10 else "verif_viol"
        index.add(cell, policy, "verification", None, audit[key], source)


def _join(index, cell, first, last, source, revision, drift=None):
    if cell.family == FAC or revision != 13:
        _require(first["runs"].keys() == last["audited_runs"].keys(), f"Wrong arms in {source}")
        for name, row in first["runs"].items():
            _match(row, task_id=cell.task_id, seed=cell.seed, method_name=name)
            _add(index, cell, row, last["audited_runs"][name], source, revision)
    if cell.family != GRID:
        return
    if revision == 10:
        _add(index, cell, drift, last["opsd_drift_hardened"], source, revision)
    else:
        if revision == 12:
            policies, outcomes = drift, last["opsd_drift_audit"]
            joint = "joint_nom_verif_a03"
        else:
            policies, outcomes = first, last["modes"]
            joint = "joint_aligned_a03"
        _require(set(outcomes) == {"pure_verif_a03", joint}, f"Missing Grid mode in {source}")
        for mode, result in outcomes.items():
            _match(result, task_id=cell.task_id)
            _add(index, cell, policies[mode], result, source, revision)


def extend(index, cells):
    """Require complete paired stage items. Never regenerate missing receipts."""
    e._scheduled()
    c.require_seal()
    targets = _targets(index)
    known = {(x.task_id, x.rep_seed): x for x in cells}
    _require(len(known) == len(cells) == 220, "Wrong historical comparison roster")
    # Rev10 did not serialize fingerprints. Its FACSIZE task seed and dimension
    # must match the same Rev13 generator and fingerprint checked here first.
    networks = {}
    for rev in (13, 10, 12):
        directory, name, digest, sha1, sha2 = PINS[rev]
        base = ART / directory
        compact = _pinned(index, base / name, digest)
        _match(compact, execution_code_sha256=c.SEALED)
        s1, s2 = base / "stages/stage1", base / "stages/stage2"
        jobs = {j["job_id"]: j for j in _pinned(index, s1 / "jobs.json", sha1)["jobs"]}
        audits = {j["job_id"]: j for j in _pinned(index, s2 / "jobs.json", sha2)["jobs"]}
        # Rev12 FACSIZE is ineligible despite equal task names. Its task seeds
        # start at 910000 and its optimizer seeds are 8801/8802.
        groups = {10: ("active_items", "facsize_items"), 12: ("active_items",),
                  13: ("facsize_paired_items", "opsd_drift_aligned_items")}[rev]
        wanted = {x for x in cells if rev == 10 or (rev == 12 and x.family != FAC)
                  or (rev == 13 and x.family in (FAC, GRID))}
        for group in groups:
            for published in compact[group]:
                job = audits[published["job_id"]]
                cell = known[job["task_id"], job["rep_seed"]]
                _require(cell in wanted, f"Unexpected {job['job_id']}")
                wanted.remove(cell)
                first_id = job["s1_job_id"]
                parents = [s1 / "items" / f"{first_id}.json"]
                first = index.read(parents[0])
                path = s2 / "items" / f"{job['job_id']}.json"
                last = index.read(path)
                _require(_projection(last, rev) == published, f"Compact outcome mismatch {path}")
                _match(first, job_id=first_id)
                for desc in (jobs[first_id], job):
                    _match(desc, target_idx=cell.index, task_id=cell.task_id,
                           rep_seed=cell.rep_seed, cell_seed=cell.seed)
                _stream(cell, first, last, rev, targets)
                drift = None
                if cell.family == FAC:
                    for desc in (jobs[first_id], job):
                        _match(desc, task_seed=first["task_seed"], n_fac=first["n_fac"])
                    pair = first["task_seed"], first["n_fac"], cell.fingerprint
                    _require(networks.setdefault(cell.index, pair) == pair, "Network mismatch")
                elif cell.family == GRID and rev in (10, 12):
                    key = (last["opsd_drift_hardened"]["job_id"] if rev == 10 else
                           f"s1_opsddh12_t{cell.index:02d}_s{cell.rep_seed}")
                    parents.append(s1 / "items" / f"{key}.json")
                    drift = index.read(parents[-1])
                    for row in (jobs[key], drift):
                        _match(row, job_id=key, task_id=cell.task_id, target_idx=cell.index,
                               rep_seed=cell.rep_seed, cell_seed=cell.seed)
                source = path.relative_to(ART).as_posix()
                index.bind(source, parents, f"Rev{rev}:pinned_compact_manifest_design_no_parent_hash")
                _join(index, cell, first, last, source, rev, drift)
        _require(not wanted, f"Incomplete Rev{rev} comparison roster")
