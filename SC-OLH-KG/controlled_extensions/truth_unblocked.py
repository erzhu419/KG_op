"""Stage 5 for a sealed controlled A+B run, on private shared storage.

Run python -B -m controlled_extensions.truth_unblocked with describe, run,
status, seal or analyze. Use the same --run-root, --run-sha and --verification-seal
throughout. Set --out-root to the run's truth_resolved sibling and --output to
a file directly inside it. Retain the returned truth_seal independently.
Scheduler offsets index the full roster or the ordered recovery list.
No attempt expires. An interrupted claim requires external reconciliation.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import pickle
import time

from . import analysis as a
from . import contract as c
from . import execution as e
from . import stages as s
from .execution import _json, _require, _sha


COHORTS = {"structure": (688, 4_992_000), "facsize": (96, 384_000)}
CAP = 5_376_000
RELEASE = "e6bdf33701b97d43c9604bd2f6dcca7ed0d3f36ee9558836efd1cabe87760c41"
RECONCILIATION = "quarantined_reconciliation.json"


def _release():
    manifest = c.checked(c.ROOT / "controlled_extensions/RELEASE.sha256", RELEASE)
    for row in manifest.decode().splitlines():
        digest, name = row.split("  ", 1)
        _require(e._hash(c.ROOT / name) == digest, f"Changed release file {name}")


def _destination(path, source):
    campaign = source.root.parent
    canonical = campaign / "truth_resolved"
    path = Path(path)
    _require(not canonical.is_symlink() and not path.is_symlink(), "Indirect truth output directory")
    expected = canonical.resolve()
    root = path.resolve()
    for protected in (source.root, source.index.parent, campaign / "preflight-attempts",
                      campaign / "dispatch", campaign / "pretruth_report_v1"):
        _require(not protected.is_symlink(), f"Indirect protected directory {protected}")
        protected = protected.resolve()
        _require(not root.is_relative_to(protected) and not protected.is_relative_to(root),
                 "Output overlaps a protected campaign directory")
    _require(root == expected, "Use the unique campaign truth_resolved directory")
    _require(not any(parent.is_symlink() for parent in path.parents), "Indirect truth output directory")
    return root


def _bucket(split):
    return {"audit": "operating", "verification": "law"}[split]


def _witness(path):
    claim, witness = path / "claimed.json", path.with_suffix(".started")
    return (claim.is_file() and witness.is_file() and not claim.is_symlink()
            and not witness.is_symlink() and claim.samefile(witness))


def _origin(history, req):
    """Only the pinned historical reader can authorize reuse of an old result."""
    key = req["key"]
    _require(key == _sha(_json({k: v for k, v in req.items() if k != "key"})), "Invalid audit key")
    item = history._outcomes()["records"].get(key)
    if item is None:
        return None, None
    _require(_json(item["request"]) == _json(req) and type(item["quarantined"]) is bool,
             "Historical request mismatch")
    if item["quarantined"]:
        return None, item
    value = history.audit(req)
    _require(value is not None, "Missing corroborated audit")
    return value, None


def _cache(slot, run, req, historical, quarantined, digest=None):
    path = slot / "complete.json"
    raw = path.read_bytes() if digest is None else c.checked(path, digest)
    meta = json.loads(raw)
    witness = _json(dict(run=run, owner=meta["owner"], request=req))
    claim = slot / "claimed.json"
    _require(meta["run"] == run and _json(meta["request"]) == _json(req)
             and meta["historical"] is (historical is not None)
             and meta["quarantined_cache_miss"] is (quarantined is not None)
             and _witness(slot) and claim.read_bytes() == witness,
             "Audit request, witness or origin mismatch")
    data = c.checked(slot / "audit.pkl", meta["sha256"])
    if historical is not None:
        _require(meta["event"] is None and data == pickle.dumps(historical, protocol=5),
                 "Unverified historical audit")
    value = pickle.loads(data)
    a._audit(value, req["n_eval"], req["split"], historical=historical is not None)
    return value, meta, _sha(raw)


class Attempt(e.Attempt):
    """Use the original journal and item format, adding provenance before publication."""

    def resolve(self, historical, req, compute):
        source, quarantine = _origin(historical, req)
        key = req["key"]
        slot = self.root / "audits" / key
        stop = self.root / "STOP"
        _require(s.SHA.fullmatch(self.run) and not stop.exists(), "Stopped or unbound audit")
        try:
            slot.mkdir()
        except FileExistsError:
            _require(slot.is_dir() and not slot.is_symlink(), "Invalid audit slot")
            deadline = time.monotonic() + 300
            while not (slot / "complete.json").exists():
                if stop.exists() or time.monotonic() >= deadline:
                    raise RuntimeError(f"Unfinished audit claim {key}")
                time.sleep(.2)
            _require(not stop.exists(), "Stopped during audit wait")
            hit = True
        else:
            claim = dict(run=self.run, owner=self.path.name, request=req)
            e._new(slot / "claimed.json", _json(claim))
            os.link(slot / "claimed.json", slot.with_suffix(".started"))
            hit = source is not None
            event = None if hit else len(self.meter.events)
            expected = self.meter.settled()
            value = source
            if not hit:
                _require(not stop.exists(), "Stopped before audit")
                # worker.truth journals the physical counter around the frozen call.
                value = compute()
                expected[_bucket(req["split"])] += req["n_eval"]
            _require(self.meter.settled() == expected, "Physical audit meter mismatch")
            a._audit(value, req["n_eval"], req["split"], historical=hit)
            meta = dict(claim, historical=hit, quarantined_cache_miss=quarantine is not None,
                        event=event, sha256=e._new(slot / "audit.pkl", pickle.dumps(value, protocol=5)))
            e._new(slot / "complete.json", _json(meta))
        value, meta, digest = _cache(slot, self.run, req, source, quarantine)
        self.refs.append(dict(key=key, sha256=digest, hit=hit, historical=meta["historical"]))
        return value, hit


def _compare(req, old, fresh, indices):
    fields = ("mc_objective_mean", "mc_violation_prob", "mc_violation_count", "safety_audit_class")
    before, after = ({k: value[k] for k in fields} for value in (old, fresh))
    matches = {k: before[k] == after[k] for k in fields}
    # An unsupported Grid law objective is absent from the archive. Do not impute it.
    missing = before["mc_objective_mean"] is None
    return dict(key=req["key"], family=req["family"], task_id=req["task_id"], split=req["split"],
                seed=req["seed"], n_eval=req["n_eval"], indices=indices, historical=before, fresh=after,
                historical_objective_missing=missing, matches=matches, exact_match=all(matches.values()),
                obj_diff=None if missing else after["mc_objective_mean"] - before["mc_objective_mean"],
                prob_diff=after["mc_violation_prob"] - before["mc_violation_prob"],
                count_diff=after["mc_violation_count"] - before["mc_violation_count"])


def _budgets(groups):
    total = 0
    for group, (n, cap) in COHORTS.items():
        g = groups[group]
        paid, logical = g["physical"], g["logical"]
        amount = logical["operating"] + logical["law"]
        _require(g["streams"] == n and paid["search"] == 136*n and paid["verification"] <= 380*n
                 and all(0 <= paid[k] <= logical[k] for k in ("operating", "law")) and amount <= cap,
                 f"Wrong {group} cohort or aggregate charges")
        total += amount
    _require(total <= CAP, "Total audit cap exceeded")


class TruthStore:
    """A split view for the pinned receipt checker and analysis._completed.

    All reads of source_fit through verification go through the original Store.
    Only item claims, audit slots and downstream publications use self.root.
    """

    def __init__(self, run_root, run_sha, verification_seal, out_root):
        e._scheduled()
        self.source = e.Store(run_root, run_sha)
        self.root = _destination(out_root, self.source)
        self.run_sha, self.parent = run_sha, verification_seal
        self.pairs = self.source.pairs
        self._recovery_cache = {}
        self.binding = dict(schema=1, run_sha=run_sha, run_root=str(self.source.root),
                            verification_seal=self.parent, historical_index_sha=self.source.index_sha,
                            out_root=str(self.root), companion_sha256=e._hash(Path(__file__)),
                            release_sha256=RELEASE)

    def _live(self):
        self.source._live()
        _require(not self.root.is_symlink(), "Indirect truth output directory")
        _require(not (self.root / "STOP").exists(), "Campaign stopped. Review retained attempts")
        for name in ("items", "audits"):
            _require(not (self.root / name).is_symlink(), "Indirect output directory")

    def jobs(self, stage="truth"):
        # The output has a flat seal and recovery files at its root.
        _require(stage in ("truth", "."), "Only truth jobs can be dispatched")
        return self.source.jobs("truth")

    def _dir(self, stage, i):
        if stage in ("truth", "."):
            return self.root / "items" / f"{i:04d}"
        return self.source._dir(stage, i)

    def _input(self, stage, i, row):
        if stage == "truth":
            return e.Store._input(self, stage, i, row)
        return self.source._input(stage, i, row)

    def _seal(self, stage, digest):
        if stage != "truth":
            return self.source._seal(stage, digest)
        rows = json.loads((self.root / "seal.json").read_bytes())
        _require(e._digest(rows) == digest and len(rows) == len(self.pairs), "Wrong truth seal")
        return rows

    def _check(self, job, parent, parents):
        path = self._dir("truth", job["index"])
        _require(job["stage"] == "truth" and not path.is_symlink() and _witness(path), "Invalid item witness")
        # Includes Meter.read, exact intent/outcome pairs, owner event offsets and all hashes.
        return e.Store._check(self, job, parent, parents)

    def _inventory(self, parents):
        from .worker import verified_keys
        history = self.source.historical()
        records = history._outcomes()["records"]
        anchors, unique, requests = set(), {}, []
        groups = {name: dict(streams=0, logical=0) for name in COHORTS}
        affected = set()
        for i, ((arm, cell), row) in enumerate(zip(self.pairs, parents, strict=True)):
            payload = self.source._input("verification", i, row)
            keys = verified_keys(cell, arm, payload)
            _require(keys["anchor"] == history.anchor(cell)["request_key"], "Wrong verification anchor")
            expected = dict(verification=row["verification"], certified=row["certified"],
                            selected=row["selected"], passed=tuple(row["passed"]))
            _require(payload["counts"] == expected, "Verification receipt mismatch")
            anchors.add(keys["anchor"])
            requests.append(keys)
            n = 8000 if cell.family == a.GRID else 2000
            group = groups["facsize" if cell.family == a.FAC else "structure"]
            group["streams"] += 1
            group["logical"] += n * (1 + (row["selected"] not in (None, 0)) + ("law" in keys))
            for key in set(keys.values()) - {keys["anchor"]}:
                bucket = "law" if key == keys.get("law") else "operating"
                item = records.get(key)
                kind = "brand_new"
                if item is not None:
                    req = item["request"]
                    _require(req["key"] == key and req["n_eval"] == n and _bucket(req["split"]) == bucket,
                             "Wrong historical request")
                    _, quarantine = _origin(history, req)
                    kind = "corroborated_historical" if quarantine is None else "quarantined_cache_miss"
                    if quarantine is not None:
                        affected.add(i)
                entry = kind, bucket, n
                _require(unique.setdefault(key, entry) == entry, "Conflicting audit identity")
        for name, (count, cap) in COHORTS.items():
            _require(groups[name]["streams"] == count and groups[name]["logical"] <= cap,
                     "Wrong roster or logical draw budget")
        counts = dict(anchor=len(anchors), brand_new=0, corroborated_historical=0, quarantined_cache_miss=0)
        draws = dict(operating=0, law=0)
        for kind, bucket, n in unique.values():
            counts[kind] += 1
            if kind != "corroborated_historical":
                draws[bucket] += n
        draws["total"] = sum(draws.values())
        _require(draws["total"] <= CAP, "Projected draw budget exceeded")
        return dict(**counts, non_anchor=len(unique), quarantined_streams=len(affected),
                    fresh=counts["brand_new"] + counts["quarantined_cache_miss"],
                    projected_physical=draws, groups=groups, requests_sha256=_sha(_json(requests))), requests

    def _ready(self, inventory=None, *, publish=False):
        manifest = self.root / "manifest.json"
        marker = self.root / "ready.json"
        if inventory is None:
            inventory = json.loads(manifest.read_bytes())["inventory"]
        raw = _json(dict(self.binding, inventory=inventory))
        ready = _json(dict(run=self.run_sha, verification=self.parent, manifest_sha256=_sha(raw)))
        if publish and not marker.exists():
            self.root.mkdir(parents=True, exist_ok=True)
            _require(manifest.exists() or not any(self.root.iterdir()), "Unregistered output directory")
            e._publish(manifest, raw)
            for name in ("items", "audits"):
                directory = self.root / name
                _require(not directory.exists() or not any(directory.iterdir()),
                         "Missing preflight for existing claims")
            for name in ("items", "audits"):
                (self.root / name).mkdir(exist_ok=True)
            e._publish(marker, ready)
        _require(manifest.read_bytes() == raw and marker.read_bytes() == ready
                 and all((self.root / name).is_dir() for name in ("items", "audits")),
                 "Missing or changed truth preflight")

    def status(self):
        self.source._parents("truth", self.parent)
        # '.' makes the pinned status reader check out_root/seal.json.
        state = e.Store.status(self, ".")
        state.update(stage="truth", stopped=state["stopped"] or (self.source.root / "STOP").exists())
        return state

    def describe(self, *, exits=None, exits_sha=None):
        self._recovery_cache.clear()
        self._live()
        _release()
        self.source.verify("verification", self.parent)
        parents = self.source._parents("truth", self.parent)
        inventory, _ = self._inventory(parents)
        state = self.status()
        _require(not (state["claimed"] or state["failed"] or state["unaccounted"]),
                 "Unfinished attempts require review")
        self._ready(inventory, publish=True)
        jobs = self.jobs()
        report = dict(state, jobs=jobs, n_jobs=len(jobs), indices=list(range(len(jobs))),
                      parent=self.parent, run_sha=self.run_sha, inventory=inventory)
        if exits is not None or exits_sha is not None:
            _require(exits is not None and s.SHA.fullmatch(exits_sha or "") and state["pending"],
                     "Supply approved scheduler exits and digest for missing work")
            proof = json.loads(c.checked(Path(exits), exits_sha))
            indices, tasks = proof["indices"], proof["tasks"]
            e._validate_indices(indices, len(jobs))
            _require((proof["run"], proof["stage"], proof["parent"]) == (self.run_sha, "truth", self.parent)
                     and set(indices) == set(state["pending"]), "Wrong scheduler scope or pending indices")
            ids = {r["task"] for r in tasks}
            _require(tasks and len(ids) == len(tasks) and
                     all(r["task"] and r["signature"] and r["state"] == "done"
                         and type(r["exit_code"]) is int and r["exit_code"] == 0 for r in tasks),
                     "Every scheduler exit must be successful")
            completed = {}
            for i in state["complete"]:
                row, _ = self._check(jobs[i], self.parent, parents)
                claim = json.loads((self._dir("truth", i) / "claimed.json").read_bytes())
                _require(claim["task"] in ids, "Missing scheduler exit for completed item")
                completed[str(i)] = row["output"]
            plan = _json(dict(run=self.run_sha, stage="truth", parent=self.parent, indices=indices,
                              completed=completed, tasks=tasks, exits_sha=exits_sha))
            digest = _sha(plan)
            e._publish(self.root / f"recovery-{digest}.json", plan)
            report.update(recovery_sha=digest, recovery_indices=indices)
        return report

    def _recovery_plan(self, stage, parent, digest):
        _require(s.SHA.fullmatch(digest or ""), "Sparse execution requires a recovery digest")
        key = stage, parent, digest
        if key in self._recovery_cache:
            return self._recovery_cache[key]
        plan = json.loads(c.checked(self.root / f"recovery-{digest}.json", digest))
        _require((plan["run"], plan["stage"], plan["parent"]) == (self.run_sha, stage, parent),
                 "Wrong recovery plan")
        self._recovery_cache[key] = plan
        return plan

    def run(self, indices=None, *, start=None, end=None, workers=None, recovery_sha=None):
        self._recovery_cache.clear()
        owner = e._scheduled()
        self._live()
        self.source._parents("truth", self.parent)
        self._ready()
        bounds = start, end, workers
        serial = all(x is None for x in bounds)
        _require((serial and indices is not None) or all(x is not None for x in bounds),
                 "Supply indices or all three scheduler bounds")
        if indices is None:
            _require(recovery_sha is None, "Recovery needs ordered indices")
            indices = list(range(len(self.pairs)))
        else:
            _require(serial or recovery_sha is not None, "Sparse shards require a recovery plan")
        e._validate_indices(indices, len(self.pairs))
        parts = [indices] if serial else e._partition(indices, *bounds)
        if recovery_sha is not None:
            e.Store._recovery(self, "truth", self.parent, indices, recovery_sha)
            if serial:
                state = self.status()
                _require(not (state["claimed"] or state["failed"] or state["unaccounted"])
                         and set(indices) == set(state["pending"]), "Stale recovery plan")
                start, end = 0, len(indices)
            e.Store._claim_recovery(self, ".", indices, recovery_sha, start, end)
        else:
            _require(not any(self.root.glob("recovery-*.json")), "Use the authorized sparse dispatch")
            if serial:
                state = self.status()
                if set(indices).intersection(state["pending"]):
                    _require(not (state["complete"] or state["failed"] or state["claimed"]),
                             "Reconcile previous claims before sparse recovery")
        if len(parts) == 1:
            return self._run(parts[0], recovery_sha)
        with ProcessPoolExecutor(max_workers=len(parts)) as pool:
            futures = [pool.submit(_shard, self.source.root, self.run_sha, self.parent, self.root,
                                   part, recovery_sha) for part in parts]
            results = [f.result() for f in futures]
        return dict(stage="truth", workers=len(parts), **owner, **{
            k: sorted(i for result in results for i in result[k]) for k in ("completed", "reused")})

    def _run(self, indices, recovery_sha):
        owner = e._scheduled()
        self._live()
        self._ready()
        parents = self.source._parents("truth", self.parent)
        jobs = self.jobs()
        e._validate_indices(indices, len(jobs))
        completed, reused = [], []
        sealed = self.root / "seal.json"
        sealed_rows = None
        if sealed.exists():
            sealed_rows = json.loads(sealed.read_bytes())
            _require(isinstance(sealed_rows, list) and len(sealed_rows) == len(jobs), "Invalid truth seal")
        for i in indices:
            self._live()
            path = self._dir("truth", i)
            if sealed_rows is not None or path.exists() or path.with_suffix(".started").exists():
                _require((path / "complete.json").is_file(), "Existing claim. Never retry automatically")
                row, _ = self._check(jobs[i], self.parent, parents)
                if sealed_rows is not None:
                    _require(_json(sealed_rows[i]) == _json(row), "Sealed item drift")
                reused.append(i)
                continue
            path.mkdir()
            started = time.monotonic()
            try:
                identity = dict(owner, run=self.run_sha, parent=self.parent, job=jobs[i],
                                recovery_sha=recovery_sha)
                attempt = Attempt(path, self.root, identity)
                # The original truth branch reads verification, obtains the pinned
                # anchor and Plan B factory, then calls worker.truth with our resolver.
                attempt.finish(*self.source._invoke("truth", i, parents, attempt))
                self._check(jobs[i], self.parent, parents)
                completed.append(i)
            except BaseException as exc:
                failure = _json(dict(job=jobs[i], kind=type(exc).__name__, error=str(exc),
                                     ended_ns=time.time_ns(), seconds=time.monotonic() - started))
                try:
                    e._new(path / "failed.json", failure)
                finally:
                    try:
                        e._new(self.root / "STOP", failure)
                    except FileExistsError:
                        pass
                raise
        return dict(stage="truth", completed=completed, reused=reused, **owner)

    def _audit_owners(self, metadata):
        refs = {}
        for i, meta in enumerate(metadata):
            for ref in meta["audits"]:
                refs.setdefault(ref["key"], []).append((i, ref))
        root = self.root / "audits"
        _require({p.name for p in root.iterdir()} == set(refs) | {k+".started" for k in refs},
                 "Orphan or missing audit slot or witness")
        values, comparisons = {}, []
        for key, uses in sorted(refs.items()):
            slot = root / key
            _require(not slot.is_symlink(), "Indirect audit slot")
            digest = uses[0][1]["sha256"]
            req = json.loads(c.checked(slot / "complete.json", digest))["request"]
            source, quarantine = _origin(self.source.historical(), req)
            value, cache, _ = _cache(slot, self.run_sha, req, source, quarantine, digest)
            owner = cache["owner"]
            payers = [f"{i:04d}" for i, ref in uses if not ref["hit"]]
            _require(all(ref["sha256"] == digest for _, ref in uses)
                     and sum(f"{i:04d}" == owner for i, _ in uses) == 1
                     and payers == ([] if source is not None else [owner]),
                     "Missing owner or duplicate audit payment")
            values[key] = value
            if quarantine is not None:
                comparisons.append(_compare(req, quarantine["value"], value, [i for i, _ in uses]))
        return values, dict(truth_source="fresh", difference="fresh minus historical",
                            quarantined_evaluated=len(comparisons),
                            exact_matches=sum(r["exact_match"] for r in comparisons), records=comparisons)

    def _bind_results(self, rows, metadata, requests, values):
        """Bind each payload to the verified policies and the actual cached measurements."""
        history = self.source.historical()
        for i, (row, meta, keys) in enumerate(zip(rows, metadata, requests, strict=True)):
            packet = self._input("truth", i, row)
            anchor = history.anchor(self.pairs[i][1])
            _require((packet["arm"], packet["cell"]) == self.pairs[i] and packet["stage"] == "truth"
                     and packet["fees"] == meta["fees"] and packet["counts"] == meta["counts"],
                     "Truth payload disagrees with item")
            expected = list(dict.fromkeys(keys[r] for r in ("primary", "deployed", "law")
                                          if r in keys and keys[r] != keys["anchor"]))
            _require([r["key"] for r in meta["audits"]] == expected, "Wrong audit roster for stream")
            for role, field in (("anchor", "anchor_audit"), ("primary", "primary_audit"),
                                ("deployed", "deployed_audit"), ("law", "verification_law_audit")):
                key = keys.get(role)
                value = None if key is None else anchor if key == keys["anchor"] else values[key]
                _require(packet[field] == value, "Truth measurement differs from verified audit")

    def _review(self, expected=None):
        self._recovery_cache.clear()
        self._live()
        _release()
        self.source.verify("verification", self.parent)
        digest = self.parent
        prefix = {}
        for stage in ("verification", "terminal", "search"):
            prefix[stage] = self.source._seal(stage, digest)
            digest = prefix[stage][0]["parent"]
        self.source._seal("source_fit", digest)
        parents = prefix["verification"]
        inventory, requests = self._inventory(parents)
        self._ready(inventory)
        jobs = self.jobs()
        names = {f"{job['index']:04d}" for job in jobs}
        _require({p.name for p in (self.root / "items").iterdir()} == names | {n+".started" for n in names},
                 "Missing or unexpected truth claims")
        rows, metadata = zip(*(self._check(job, self.parent, parents) for job in jobs))
        history = [[e._receipt(r) for r in stage_rows] for stage_rows in
                   (prefix["search"], prefix["terminal"], parents, rows)]
        # The search parent is the source_fit seal, not the registration digest.
        totals = s.check_history(digest, history)
        seal = e._digest(rows)
        _require(totals["verification"]["seal"] == self.parent and totals["truth"]["seal"] == seal,
                 "Receipt seal mismatch")
        if expected is not None:
            _require(expected == seal, "Untrusted truth seal")
        physical = e._sum([m["fees"] for m in metadata])
        projected = inventory["projected_physical"]
        _require(physical == e._sum([dict(operating=projected["operating"], law=projected["law"])]),
                 "Physical fees differ from unique requests")
        values, reconciliation = self._audit_owners(metadata)
        self._bind_results(rows, metadata, requests, values)
        _require(len(values) == inventory["non_anchor"]
                 and reconciliation["quarantined_evaluated"] == inventory["quarantined_cache_miss"],
                 "Incomplete audit reconciliation")
        reconciliation.update(run_sha=self.run_sha, verification_seal=self.parent, truth_seal=seal,
                              historical_index_sha=self.source.index_sha)
        raw = _json(reconciliation)
        self._live()
        for name, data in ((RECONCILIATION, raw), ("seal.json", _json(rows))):
            if expected is None:
                e._publish(self.root / name, data)
            else:
                _require((self.root / name).read_bytes() == data, f"Changed {name}")
        summary = dict(stage="truth", parent=self.parent, truth_seal=seal, records=len(rows),
                       reconciliation_sha256=_sha(raw), logical=e._sum(rows), physical=physical,
                       audit_hits=sum(ref["hit"] for m in metadata for ref in m["audits"]),
                       quarantined_evaluated=len(reconciliation["records"]))
        return summary, reconciliation, rows

    def seal(self):
        return self._review()[0]

    def verified_truth(self, seal):
        _require(s.SHA.fullmatch(seal or ""), "Supply a trusted truth seal")
        _, self.reconciliation, rows = self._review(expected=seal)
        for i, row in enumerate(rows):
            yield self._input("truth", i, row)

    def _publish_diagnostics(self, path, raw):
        """Keep publication, replay checks and cleanup in the same opened directory."""
        with ExitStack() as stack:
            dfd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, dfd)
            tmp = f".diagnostics-{os.urandom(16).hex()}.tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dfd)
            stack.callback(os.unlink, tmp, dir_fd=dfd)
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(tmp, path.name, src_dir_fd=dfd, dst_dir_fd=dfd, follow_symlinks=False)
            except FileExistsError:
                fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
                with os.fdopen(fd, "rb") as f:
                    _require(f.read(len(raw) + 1) == raw, f"Refusing to replace {path}")

    def analyze(self, truth_seal, output):
        path = Path(output).absolute()
        _require(not self.root.is_symlink() and not path.is_symlink() and path.is_relative_to(self.root)
                 and len(path.relative_to(self.root).parts) == 1 and path.parent.resolve() == self.root,
                 "Diagnostics must be a direct file inside out-root")
        _require(path.name not in ("items", "audits", "STOP", "manifest.json", "ready.json", "seal.json",
                                   RECONCILIATION) and not path.name.startswith(("recovery-", "admission-")),
                 "Reserved truth path")
        _require(not path.exists() or path.is_file(), "Diagnostics must be a regular file")
        # Includes verified_truth, verified_keys, _new (including the historical
        # Grid omission proof), and _reuse_sources from the pinned reducer.
        new, costs = a._completed(self, truth_seal)
        history, historical_audits = a._history(self.source.rosters)
        _require(len(new) == 784 and len(history) == 708 and costs["stages"]["source_fit"]["attempts"] == 16,
                 "Wrong cohort or source-fit count")
        _budgets(costs["groups"])
        _split_charges(costs, self.reconciliation)
        report = a._report(new, history, self.source.rosters)
        report.update(status="complete", run_sha=self.run_sha, truth_seal=truth_seal,
                      verification_seal=self.parent, historical_index_sha=self.source.index_sha,
                      ledger_sha=c.LEDGER, facsize_compact_sha=a.COMPACT, new_charges=costs,
                      historical_audits=historical_audits, historical_u3_sources=a._source_charges(),
                      quarantined_reconciliation=self.reconciliation,
                      reconciliation_sha256=_sha(_json(self.reconciliation)))
        self._live()
        raw = _json(report) + b"\n"
        self._publish_diagnostics(path, raw)
        return dict(status="complete", report_sha256=_sha(raw), truth_seal=truth_seal)


def _split_charges(costs, reconciliation):
    """Reclassify the single payer of each quarantined key, leaving repeat hits intact."""
    origins = costs["audit_origins"]
    _require(not any(origins.pop("primary").values()), "Unexpected primary audit allocation")
    quarantine = origins["quarantined_fresh_eval"] = dict(operating=0, law=0)
    for row in reconciliation["records"]:
        bucket = _bucket(row["split"])
        quarantine[bucket] += row["n_eval"]
        origins["new"][bucket] -= row["n_eval"]
    for k in quarantine:
        _require(origins["new"][k] >= 0 and origins["new"][k] + quarantine[k] == costs["physical"][k]
                 and sum(v[k] for v in origins.values()) == costs["logical"][k],
                 "Audit origins do not reconcile")


def _shard(run_root, run_sha, verification_seal, out_root, indices, recovery_sha):
    return TruthStore(run_root, run_sha, verification_seal, out_root)._run(indices, recovery_sha)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("describe", "run", "status", "seal", "analyze"):
        p = sub.add_parser(action)
        p.add_argument("--run-root", required=True, type=Path)
        p.add_argument("--run-sha", required=True)
        p.add_argument("--verification-seal", required=True)
        p.add_argument("--out-root", required=True, type=Path)
        if action == "describe":
            p.add_argument("--exits", type=Path)
            p.add_argument("--exits-sha")
        if action == "run":
            p.add_argument("--indices")
            p.add_argument("--recovery-sha")
            for flag in ("start", "end", "workers"):
                p.add_argument("--" + flag, type=int)
        if action == "analyze":
            p.add_argument("--truth-seal", required=True)
            p.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    e._scheduled()
    store = TruthStore(args.run_root, args.run_sha, args.verification_seal, args.out_root)
    if args.action == "describe":
        result = store.describe(exits=args.exits, exits_sha=args.exits_sha)
    elif args.action == "run":
        indices = None if args.indices is None else [int(i) for i in args.indices.split(",")]
        result = store.run(indices, start=args.start, end=args.end,
                           workers=args.workers, recovery_sha=args.recovery_sha)
    elif args.action == "analyze":
        result = store.analyze(args.truth_seal, args.output)
    else:
        result = getattr(store, args.action)()
    print(_json(result).decode())


if __name__ == "__main__":
    main()
