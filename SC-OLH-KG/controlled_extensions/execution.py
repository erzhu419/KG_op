"""Persistent A+B shards on a single shared filesystem. No scheduler client.

From the sealed SC-OLH-KG, use python -B -m controlled_extensions.execution
  init --root DIR --historical FILE --historical-sha SHA
  {describe,run,seal} --root DIR --run-sha SHA --stage STAGE --parent SHA
  status --root DIR --run-sha SHA --stage STAGE
  verify --root DIR --run-sha SHA --stage STAGE --seal SHA
For run use --start {start} --end {end} --workers {workers} in submit-cpu-batch.
The half-open slice indexes the complete stage, or the supplied --indices 0,1,...
list of original job IDs. A sparse dispatch (including a serial one) requires
--recovery-sha from a scheduled describe --exits FILE --exits-sha SHA after
the controller has checked that all preceding scheduler tasks exited cleanly.
The first parent is run_sha, then use each independently retained
seal. A failed or interrupted claim requires reconciliation outside this CLI.
Only load trusted, private worker artifacts. Digests provide integrity, not
authentication. Keep this directory and the historical index on shared storage.
"""

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import socket
import sys
import tempfile
import time

from . import contract as c
from . import stages as s


# A new output directory is not permission for a second scientific cohort.
CAMPAIGN = c.ROOT / "paper_artifacts/v2_or_controlled_ab_v1"
ORDER = ("source_fit", *s.ORDER)
COST = ("search", "verification", "operating", "law")
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _new(path, raw):
    """Publish complete bytes once. Hard-link creation is exclusive even on NFS."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink()
    return _sha(raw)


def _publish(path, raw):
    try:
        _new(path, raw)
    except FileExistsError:
        _require(path.read_bytes() == raw, f"Refusing to replace {path}")


def _runtime():
    c.require_seal()
    _, manifest_on_disk = c.manifest_identity()
    scripts = c.ROOT.parent / "scripts"
    files = [Path(__file__).parent / f"{name}.py" for name in (
        "__init__", "contract", "stages", "adapters", "historical", "earlier", "legacy", "worker", "execution",
        "analysis", "parity")]
    files.extend(scripts / f"{name}.py" for name in (
        "scheduler_node_policy", "run_plan_b_facsize_diagnostics", "run_rev10_or_complete_study",
        "run_rev7_prior_and_simopt_study", "run_rev7_closedloop_study",
        "run_eckg_multiscramble_cei_audit", "run_direct_propagation_study"))
    return {
        "v2_or": c.SEALED, "manifest": c.MANIFEST, "archives": c.ARCHIVES,
        "manifest_on_disk": manifest_on_disk,
        "external": c.EXTERNAL, "fac_prior": c.FAC_PRIOR, "ledgers": c.LEDGER,
        "files": {str(p): _hash(p) for p in files},
        "python": sys.version, "executable": sys.executable,
        "packages": {k: importlib.metadata.version(k) for k in ("numpy", "scipy")},
    }


def _scheduled():
    node = socket.gethostname().split(".")[0]
    task = os.environ.get("SCHEDULEURM_TASK_ID")
    _require(node in {f"node00{i}" for i in range(1, 7)} and task and
             os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
             all(os.environ.get(t) == "1" for t in THREADS),
             "Use scheduleurm CPU shards on node001–node006 with one BLAS/OMP thread")
    return {"node": node, "task": task}


def _plan_b():
    """Pin the sibling scripts before importing them, including transitive providers."""
    import importlib
    scripts = (c.ROOT.parent / "scripts").resolve()
    pins = {
        "run_plan_b_facsize_diagnostics": "c2f062bf24a59c276eda29469d6e1a641214bd60f8bd0da51d8690974a1c01c0",
        "run_rev10_or_complete_study": "40f900f47421a01c941eaea4ea6bbd10c6b222c9f923bcf1908527c6add5fa16",
        "run_rev7_prior_and_simopt_study": "e44526a738dad07febf570251fb3fccd0a82d910fe58703d611ee2dde26f0923",
    }
    for name, digest in pins.items():
        c.checked(scripts / (name+".py"), digest)
    if str(scripts) not in sys.path[:1]:
        sys.path.insert(0, str(scripts))
    module = importlib.import_module("run_plan_b_facsize_diagnostics")
    for name in pins:
        _require(Path(sys.modules[name].__file__).resolve() == scripts / (name+".py"),
                 "Wrong FACSIZE source module")
    return module


def _campaign_paths(root, historical):
    _require(root == CAMPAIGN / "run" and historical == CAMPAIGN / "history/historical.json",
             "Use the unique campaign registration and history directory")


def _open_history(path, digest):
    from .historical import Historical
    return Historical(path, digest)


def _check_requests(store, parent):
    from .historical import check_requests
    check_requests(store, parent)


def _receipt(row):
    return s.Receipt(**{**row, "cell": c.Cell(**row["cell"]), "passed": tuple(row["passed"])})


def _digest(rows):
    # Exactly stages.check_history's canonical digest, also used for source fits.
    return _sha(b"\n".join(sorted(map(_json, rows))))


def _sum(items):
    return {key: sum(item.get(key, 0) for item in items) for key in COST}


def _check_delta(delta):
    _require(delta.keys() <= set(COST) and all(type(n) is int and n >= 0 for n in delta.values()),
             "Non-integer or unknown fees")


def _reserve(job, meter):
    """The surviving prefix of an interrupted journal cannot prove tail integrity."""
    cap = _sum([])
    if job["stage"] == "search":
        cap["search"] = 136
    elif job["stage"] == "verification":
        cap["verification"] = 380
    elif job["stage"] == "truth":
        grid = job["family"] == "OPSD_EuroGrid"
        cap.update(operating=16000 if grid else 4000, law=8000 if grid else 0)
    remaining = {k: cap[k] - meter.completed[k] for k in COST}
    _require(all(remaining[k] >= meter.unresolved[k] for k in COST), "Fee log exceeds stage limits")
    return remaining


def _validate_indices(indices, size):
    _require(indices and len(indices) == len(set(indices)) and
             all(type(i) is int and 0 <= i < size for i in indices), "Invalid shard")


def _partition(indices, start, end, workers):
    """Translate scheduler offsets into original job IDs, including sparse lists."""
    _require(0 <= start < end <= len(indices) and workers > 0, "Invalid half-open shard")
    expected = {"TOTAL_ITEMS": len(indices), "SHARD_START": start,
                "SHARD_END": end, "WORKERS": workers}
    _require(all(os.environ.get("SCHEDULEURM_CPU_" + k) == str(n) for k, n in expected.items()),
             "Shard differs from scheduleurm CPU allocation")
    width = min(end-start, workers)
    return [indices[start+k:end:width] for k in range(width)]


class Meter:
    """One pending request at a time. Replay the same transitions when sealing.

    An unmatched intent puts its full size in the unresolved upper bound. An
    outcome replaces that bound with attempted minus completed. A legacy call
    reports already confirmed deltas and cannot close a pending request.
    """

    def __init__(self, path=None):
        self.path = path
        self.events = []
        self.completed, self.unresolved = _sum([]), _sum([])
        self.pending = None
        self.partial = False

    def _append(self, event):
        if self.path is not None:
            _new(self.path / f"fee-{len(self.events):04d}.json", _json(event))
        self.events.append(event)

    def __call__(self, **delta):
        _check_delta(delta)
        _require(self.pending is None and not self.partial, "Unresolved fee log")
        self._append(delta)
        self.completed = _sum([self.completed, delta])

    def intent(self, kind, n):
        _require(kind in COST and type(n) is int and n > 0 and
                 self.pending is None and not self.partial, "Invalid fee log intent")
        self._append({"intent": kind, "n": n})
        self.pending = kind, n
        self.unresolved[kind] = n

    def outcome(self, kind, n, completed, attempted):
        _require(self.pending == (kind, n) and all(type(v) is int for v in (n, completed, attempted))
                 and 0 <= completed <= attempted <= n, "Invalid fee log outcome")
        self._append({"outcome": kind, "n": n, "completed": completed, "attempted": attempted})
        self.completed[kind] += completed
        self.unresolved[kind] = attempted - completed
        self.pending = None
        self.partial = completed != n

    def settled(self):
        _require(self.pending is None and not self.partial, "Incomplete fee log")
        return self.completed.copy()

    @classmethod
    def read(cls, path):
        meter = cls()
        for i, item in enumerate(sorted(path.glob("fee-*.json"))):
            raw = item.read_bytes()
            event = json.loads(raw)
            if "intent" in event:
                meter.intent(event["intent"], event["n"])
            elif "outcome" in event:
                meter.outcome(event["outcome"], event["n"], event["completed"], event["attempted"])
            else:
                meter(**event)
            _require(item.name == f"fee-{i:04d}.json" and raw == _json(meter.events[-1]),
                     "Damaged fee log")
        return meter


class Attempt:
    """A claim survives abrupt termination. No expiry or automatic takeover."""

    def __init__(self, path, root, identity):
        self.path, self.root = path, root
        self.run = identity.get("run")
        self.meter, self.refs = Meter(path), []
        self.start = time.monotonic()
        _new(path / "claimed.json", _json(dict(identity, started_ns=time.time_ns())))
        # Keep a witness outside the item directory as well. A missing output
        # directory must never turn a once-paid item back into pending work.
        os.link(path / "claimed.json", path.with_suffix(".started"))

    def resolve(self, historical, req, compute):
        key = req["key"]
        _require(key == _sha(_json({k: v for k, v in req.items() if k != "key"})), "Invalid audit key")
        _require(s.SHA.fullmatch(self.run or ""), "Missing audit run digest")
        slot = self.root / "audits" / key
        before = self.meter.settled()
        try:
            slot.mkdir()
        except FileExistsError:
            # Another shard may be writing this same policy. Never steal its lock.
            end = time.monotonic() + 300
            while not (slot / "complete.json").exists():
                if (self.root / "STOP").exists() or time.monotonic() >= end:
                    raise RuntimeError(f"Unfinished audit claim {key}")
                time.sleep(.2)
            hit = True
        else:
            owner = self.path.name
            _new(slot / "claimed.json", _json({"run": self.run, "owner": owner, "request": req}))
            os.link(slot / "claimed.json", slot.with_suffix(".started"))
            value = historical.audit(req)
            hit = value is not None
            event = None if hit else len(self.meter.events)
            if not hit:
                value = compute()
                field = "law" if req["split"] == "verification" else "operating"
                before[field] += req["n_eval"]
            # Other shards may consume the cache as soon as complete.json appears.
            _require(self.meter.settled() == before, "Physical audit meter mismatch")
            metadata = {"run": self.run, "request": req, "owner": owner, "historical": hit, "event": event,
                        "sha256": _new(slot / "audit.pkl", pickle.dumps(value, protocol=5))}
            _new(slot / "complete.json", _json(metadata))
        raw = (slot / "complete.json").read_bytes()
        meta = json.loads(raw)
        _require(meta["run"] == self.run and _json(meta["request"]) == _json(req), "Audit request collision")
        self.refs.append({"key": key, "sha256": _sha(raw), "hit": hit,
                          "historical": meta["historical"]})
        return pickle.loads(c.checked(slot / "audit.pkl", meta["sha256"])), hit

    def finish(self, payload, counts, fees, reused):
        _check_delta(fees)
        physical = self.meter.settled()
        _require(physical == _sum([fees]), "Physical meter disagrees with worker")
        result = {
            "payload": _new(self.path / "payload.pkl", pickle.dumps(payload, protocol=5)),
            "counts": counts, "fees": physical, "events": _sha(_json(self.meter.events)),
            "claim": _hash(self.path / "claimed.json"), "audits": self.refs,
            "reused_model": reused, "seconds": time.monotonic() - self.start,
        }
        _new(self.path / "complete.json", _json(result))


class Store:
    @classmethod
    def create(cls, root, historical, historical_sha):
        root, historical = Path(root).resolve(), Path(historical).resolve(strict=True)
        _campaign_paths(root, historical)
        _require(_hash(historical) == historical_sha, "Historical index mismatch")
        _open_history(historical, historical_sha)  # Validate parity and inputs before registration.
        manifest = {
            "schema": 1, "root": str(root), "historical": str(historical),
            "historical_sha": historical_sha, "runtime": _runtime(),
            "rosters": {group: [asdict(cell) for cell in c.cells(group)] for group in c.LEDGER},
        }
        raw = _json(manifest)
        registration = CAMPAIGN / "controlled-ab.registration"
        binding = _json({"root": str(root), "sha": _sha(raw)})
        if registration.exists():
            _require(registration.read_bytes() == binding and (root / "manifest.json").read_bytes() == raw
                     and all((root / name).is_dir() for name in (*ORDER, "audits")),
                     "Existing campaign changed or missing. Never initiate a second run")
            return {"root": str(root), "run_sha": _sha(raw)}
        root.mkdir(parents=True, exist_ok=True)
        _require((root / "manifest.json").exists() or not any(root.iterdir()), "Nonempty run directory")
        _publish(root / "manifest.json", raw)
        for name in (*ORDER, "audits"):
            (root / name).mkdir(exist_ok=True)
        # Registration is the last write. Only the winning directory can run.
        _publish(registration, binding)
        return {"root": str(root), "run_sha": _sha(raw)}

    def __init__(self, root, run_sha):
        self.root = Path(root).resolve(strict=True)
        self.run_sha = run_sha
        doc = json.loads(c.checked(self.root / "manifest.json", run_sha))
        _require(doc["schema"] == 1 and doc["root"] == str(self.root) and doc["runtime"] == _runtime(),
                 "Run directory or environment drift")
        self.index, self.index_sha = Path(doc["historical"]), doc["historical_sha"]
        _campaign_paths(self.root, self.index)
        reg = CAMPAIGN / "controlled-ab.registration"
        _require(reg.read_bytes() == _json({"root": str(self.root), "sha": run_sha}), "Wrong registration")
        self.rosters = {}
        for group in c.LEDGER:
            roster = tuple(c.Cell(**it) for it in doc["rosters"][group])
            c.check_roster(group, roster)
            self.rosters[group] = roster
        self.models = [(arm, family) for family in c.ARCHIVES for arm in c.STRUCTURE]
        self.pairs = [(arm, cell) for group, arms in ((c.META, c.STRUCTURE), (c.FAC, c.FALLBACK))
                      for cell in self.rosters[group] for arm in arms]
        # Check the opaque index digest once per opened store, before any paid stage.
        self._historical = _open_history(self.index, self.index_sha)

    def historical(self):
        return self._historical

    def jobs(self, stage):
        if stage == "source_fit":
            return [dict(index=i, stage=stage, arm=arm, family=family)
                    for i, (arm, family) in enumerate(self.models)]
        return [dict(index=i, stage=stage, arm=arm, family=cell.family, cell=asdict(cell))
                for i, (arm, cell) in enumerate(self.pairs)]

    def _dir(self, stage, i):
        return self.root / stage / f"{i:04d}"

    def _seal(self, stage, expected):
        rows = json.loads((self.root / stage / "seal.json").read_bytes())
        _require(_digest(rows) == expected, f"Incorrect {stage} seal")
        jobs = self.jobs(stage)
        _require(len(rows) == len(jobs), f"Incomplete {stage} seal")
        for job, row in zip(jobs, rows):
            _require(row["status"] == "complete" and s.SHA.fullmatch(row["output"])
                     and row["parent"] == rows[0]["parent"]
                     and row["stage"] == stage and row["arm"] == job["arm"] and
                     (row["family"] == job["family"] if stage == "source_fit"
                      else row["cell"] == job["cell"]), "Misordered seal")
        return rows

    def _parents(self, stage, digest):
        immediate = []
        for name in reversed(ORDER[:ORDER.index(stage)]):
            rows = self._seal(name, digest)
            if not immediate:
                immediate = rows
            digest = rows[0]["parent"]
        _require(digest == self.run_sha, "Wrong run parent")
        return immediate

    def _input(self, stage, i, row):
        path = self._dir(stage, i)
        meta = json.loads(c.checked(path / "complete.json", row["output"]))
        return pickle.loads(c.checked(path / "payload.pkl", meta["payload"]))

    def _invoke(self, stage, i, parents, attempt):
        from . import worker as w
        if stage == "source_fit":
            arm, family = self.models[i]
            bound = self.historical().prior(arm, family)
            reused = bound is not None
            if not reused:
                bound = w.fit_control(arm, family, meter=attempt.meter)
            bound.checked_model(arm, family)
            return bound, {}, {}, reused

        arm, cell = self.pairs[i]
        fac = arm in c.FALLBACK
        plan_b = None
        if fac and stage != "terminal":
            plan_b = _plan_b()
        if stage == "search":
            prior = None
            if not fac:
                j = self.models.index((arm, cell.family))
                prior = self._input("source_fit", j, parents[j])
            result = w.search(cell, arm, self.rosters[c.FAC if fac else c.META], prior, plan_b,
                              meter=attempt.meter)
        elif stage == "terminal":
            result = w.nominate(cell, arm, self._input("search", i, parents[i]))
        elif stage == "verification":
            result = w.verify(cell, arm, self._input("terminal", i, parents[i]), plan_b, meter=attempt.meter)
        else:
            historical = self.historical()
            result = w.truth(cell, arm, self._input("verification", i, parents[i]), plan_b,
                             anchor=historical.anchor(cell), meter=attempt.meter,
                             resolve=lambda req, compute: attempt.resolve(historical, req, compute))
        _require((result["arm"], result["cell"], result["stage"]) == (arm, cell, stage),
                 "Worker returned a different job")
        return result, result["counts"], result["fees"], False

    def _check(self, job, parent, parents):
        """Check persisted bytes and fee events without restoring model or result objects."""
        stage, i = job["stage"], job["index"]
        path = self._dir(stage, i)
        _require(not (path / "failed.json").exists(), "Failed attempt requires review")
        raw = (path / "complete.json").read_bytes()
        meta = json.loads(raw)
        claim = json.loads(c.checked(path / "claimed.json", meta["claim"]))
        c.checked(path.with_suffix(".started"), meta["claim"])
        _require((claim["job"], claim["parent"], claim["run"]) == (job, parent, self.run_sha),
                 "Claim mismatch")
        if claim["recovery_sha"] is not None:
            approval = self._recovery_plan(stage, parent, claim["recovery_sha"])
            _require(i in approval["indices"], "Claim outside approved recovery roster")
        _require(_hash(path / "payload.pkl") == meta["payload"], "Damaged result")
        meter = Meter.read(path)
        _require(meta["events"] == _sha(_json(meter.events)) and meta["fees"] == meter.settled(),
                 "Damaged fee log")
        billed = _sum([])
        if stage == "source_fit":
            _require(not meta["counts"], "Unexpected fit charges")
            row = dict(stage=stage, parent=parent, arm=job["arm"], family=job["family"],
                       output=_sha(raw), status="complete")
        else:
            _require(meta["reused_model"] is False, "Unexpected prior reuse flag")
            arm, cell = self.pairs[i]
            counts = meta["counts"].copy()
            if "passed" in counts:
                counts["passed"] = tuple(counts["passed"])
            rec = s.Receipt(arm, cell, stage, parent, _sha(raw), "complete", **counts)
            s._counts(rec, None if stage == "search" else _receipt(parents[i]))
            row = asdict(rec)
            billed.update(search=rec.search, verification=rec.verification)
        event = 0
        for ref in meta["audits"]:
            key = ref["key"]
            _require(stage == "truth" and s.SHA.fullmatch(key), "Misplaced audit")
            slot = self.root / "audits" / key
            cache = json.loads(c.checked(slot / "complete.json", ref["sha256"]))
            req = cache["request"]
            witness = _json({"run": self.run_sha, "owner": cache["owner"], "request": req})
            _require(cache["run"] == self.run_sha and req["key"] == key
                     and _sha(_json({k: v for k, v in req.items() if k != "key"})) == key
                     and _hash(slot / "audit.pkl") == cache["sha256"]
                     and (slot / "claimed.json").read_bytes() == slot.with_suffix(".started").read_bytes() == witness,
                     "Damaged audit")
            _require(type(cache["historical"]) is bool and ref["historical"] is cache["historical"],
                     "Audit origin differs from sealed cache")
            paid = not cache["historical"] and cache["owner"] == path.name
            _require(ref["hit"] is (not paid), "Invalid audit ownership")
            if paid:
                bucket = "law" if req["split"] == "verification" else "operating"
                n = req["n_eval"]
                _require(type(cache["event"]) is int and cache["event"] == event and
                         meter.events[event:event+2] == [
                             dict(intent=bucket, n=n), dict(outcome=bucket, n=n, completed=n, attempted=n)],
                         "Paid audit must match exactly one journal request")
                event += 2
                billed[bucket] += n
        if stage == "truth":
            _require(event == len(meter.events), "Unreferenced audit charge")
        _require(billed == meta["fees"] and
                 all(n <= row.get(k, 0) for k, n in billed.items()), "Inconsistent physical charges")
        return row, meta

    def _audit_owners(self, metadata):
        """At the truth barrier reconcile the entire shared cache against all claims."""
        refs = {}
        for i, meta in enumerate(metadata):
            for ref in meta["audits"]:
                refs.setdefault(ref["key"], []).append((f"{i:04d}", ref))
        root = self.root / "audits"
        _require({p.name for p in root.iterdir()} == set(refs) | {k+".started" for k in refs},
                 "Orphan or missing audit slot or witness")
        for key, requests in refs.items():
            slot = root / key
            digest = requests[0][1]["sha256"]
            cache = json.loads(c.checked(slot / "complete.json", digest))
            owner = cache["owner"]
            _require(all(r["sha256"] == digest for _, r in requests)
                     and sum(i == owner for i, _ in requests) == 1, "Audit owner outside requesting roster")
            source = self.historical().audit(cache["request"])
            payers = [i for i, r in requests if not r["hit"]]
            if cache["historical"]:
                _require(source is not None and not payers and cache["event"] is None
                         and _sha(pickle.dumps(source, protocol=5)) == cache["sha256"],
                         "Unverified historical audit or duplicate payment")
            else:
                _require(source is None and payers == [owner], "Missing or duplicate audit payment")

    def _live(self):
        _require(not (self.root / "STOP").exists(), "Campaign stopped. Review retained attempts")

    def _truth_barrier(self, parent, *, publish=False):
        marker = self.root / "truth" / "ready.json"
        body = _json(dict(run=self.run_sha, verification=parent, historical=self.index_sha))
        if publish:
            _scheduled()
            _check_requests(self, parent)
            _publish(marker, body)
        _require(marker.is_file() and marker.read_bytes() == body, "Missing or changed truth preflight")

    def _recovery_plan(self, stage, parent, digest):
        _require(s.SHA.fullmatch(digest or ""), "Sparse execution requires a recovery digest")
        plan = json.loads(c.checked(self.root / stage / f"recovery-{digest}.json", digest))
        _require((plan["run"], plan["stage"], plan["parent"]) == (self.run_sha, stage, parent),
                 "Wrong recovery plan")
        return plan

    def _recovery(self, stage, parent, indices, digest):
        plan = self._recovery_plan(stage, parent, digest)
        prior = plan["completed"]
        _require(plan["indices"] == indices, "Wrong recovery index order")
        _require(set(prior) == {str(i) for i in set(range(len(self.jobs(stage)))) - set(indices)},
                 "Wrong recovery coverage")
        for i, sha in prior.items():
            _require(_hash(self._dir(stage, int(i)) / "complete.json") == sha,
                     "Previous receipt changed after reconciliation")

    def run(self, stage, parent, indices, *, recovery_sha=None):
        """Serial entry. A partial stage needs controller reconciliation to add work."""
        _scheduled()
        self._live()
        _validate_indices(indices, len(self.jobs(stage)))
        if recovery_sha is not None:
            self._recovery(stage, parent, indices, recovery_sha)
            state = self.status(stage)
            _require(not (state["claimed"] or state["failed"] or state["unaccounted"])
                     and set(indices) == set(state["pending"]), "Reconcile stale recovery authorization")
            self._claim_recovery(stage, indices, recovery_sha, 0, len(indices))
        else:
            state = self.status(stage)
            if set(indices).intersection(state["pending"]):
                _require(not (state["complete"] or state["claimed"] or state["failed"]),
                         "Reconcile existing claims before sparse recovery")
        return self._run(stage, parent, indices, recovery_sha)

    def _run(self, stage, parent, indices, recovery_sha):
        owner = _scheduled()
        self._live()
        parents = self._parents(stage, parent)
        if stage == "truth":
            self._truth_barrier(parent)
        jobs = self.jobs(stage)
        _validate_indices(indices, len(jobs))
        completed, reused = [], []
        sealed = self.root / stage / "seal.json"
        for i in indices:
            self._live()
            path = self._dir(stage, i)
            if path.exists() or path.with_suffix(".started").exists() or sealed.exists():
                _require((path / "complete.json").exists(), "Existing claim. Never retry automatically")
                row, _ = self._check(jobs[i], parent, parents)
                if sealed.exists():
                    _require(_json(json.loads(sealed.read_bytes())[i]) == _json(row), "Sealed item drift")
                reused.append(i)
                continue
            path.mkdir()  # Exclusive claim; a concurrent duplicate cannot enter the worker.
            started = time.monotonic()
            try:
                attempt = Attempt(path, self.root, dict(owner, run=self.run_sha, parent=parent, job=jobs[i],
                                                         recovery_sha=recovery_sha))
                attempt.finish(*self._invoke(stage, i, parents, attempt))
                self._check(jobs[i], parent, parents)
                completed.append(i)
            except BaseException as error:
                failure = _json(dict(job=jobs[i], kind=type(error).__name__, error=str(error),
                                     ended_ns=time.time_ns(), seconds=time.monotonic() - started))
                try:
                    _new(path / "failed.json", failure)
                finally:
                    try:
                        _new(self.root / "STOP", failure)
                    except FileExistsError:
                        pass
                raise
        return dict(stage=stage, completed=completed, reused=reused, **owner)

    def _claim_recovery(self, stage, indices, digest, start, end):
        # Check this shard only. Sibling shards can be running concurrently.
        for i in indices[start:end]:
            path = self._dir(stage, i)
            _require(not path.exists() and not path.with_suffix(".started").exists(),
                     "Recovery slice already claimed")
        witness = self.root / stage / f"admission-{digest}-{start}-{end}.json"
        _new(witness, _json(dict(owner=_scheduled(), indices=indices[start:end])))

    def batch(self, stage, parent, indices, start, end, workers, *, recovery_sha=None):
        owner = _scheduled()
        self._live()
        self._parents(stage, parent)
        size = len(self.jobs(stage))
        if indices is None:
            _require(recovery_sha is None and not any((self.root / stage).glob("recovery-*.json")),
                     "Use the authorized sparse dispatch")
            indices = list(range(size))
        else:
            self._recovery(stage, parent, indices, recovery_sha)
        _validate_indices(indices, size)
        parts = _partition(indices, start, end, workers)
        if recovery_sha is not None:
            self._claim_recovery(stage, indices, recovery_sha, start, end)
        if len(parts) == 1:
            return self._run(stage, parent, parts[0], recovery_sha)
        # No model or decoded truth index is passed to the worker pool.
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=len(parts)) as pool:
            futures = [pool.submit(_shard, self.root, self.run_sha, stage, parent, part, recovery_sha)
                       for part in parts]
            results = [f.result() for f in futures]
        return dict(stage=stage, workers=len(parts), **owner, **{
            key: sorted(i for result in results for i in result[key]) for key in ("completed", "reused")})

    def status(self, stage):
        buckets = {"pending": [], "claimed": [], "failed": [], "complete": []}
        fees, uncertain, logged, unfinished, unknown = [], [], [], [], []
        sealed = (self.root / stage / "seal.json").exists()
        for job in self.jobs(stage):
            i = job["index"]
            path = self._dir(stage, i)
            state = ("failed" if (path / "failed.json").exists()
                     else "complete" if (path / "complete.json").exists()
                     else "claimed" if sealed or path.exists() or path.with_suffix(".started").exists()
                     else "pending")
            buckets[state].append(i)
            if state != "pending":
                if not (path / "claimed.json").is_file() or not path.with_suffix(".started").is_file():
                    unknown.append(i)
                    unfinished.append(dict(index=i, state=state, recorded_physical=None,
                                           unresolved_upper=None, journal_unresolved=None,
                                           pending_request=None, seconds=None,
                                           error="Missing attempt or claim witness"))
                    continue
                meter = Meter.read(path)
                fees.append(meter.completed)
                logged.append(meter.unresolved)
                if state == "complete":
                    meta = json.loads((path / "complete.json").read_bytes())
                    _require(meta["fees"] == meter.settled() and meta["events"] == _sha(_json(meter.events)),
                             "Damaged fee log")
                else:
                    failure = json.loads((path / "failed.json").read_bytes()) if state == "failed" else {}
                    remaining = _reserve(job, meter)
                    uncertain.append(remaining)
                    unfinished.append(dict(index=i, state=state, recorded_physical=meter.completed,
                                           unresolved_upper=remaining, journal_unresolved=meter.unresolved,
                                           pending_request=meter.pending,
                                           seconds=failure.get("seconds"), error=failure.get("kind")))
        return dict(stage=stage, stopped=(self.root / "STOP").exists(), **buckets,
                    unaccounted=unknown, known_lower_bound=_sum(fees),
                    recorded_physical=None if unknown else _sum(fees),
                    journal_unresolved=None if unknown else _sum(logged),
                    unresolved_upper=None if unknown else _sum(uncertain),
                    physical_upper=None if unknown else _sum(fees + uncertain), unfinished=unfinished,
                    failed_seconds=None if unknown else sum(r["seconds"] for r in unfinished if r["state"] == "failed"))

    def describe(self, stage, parent, *, exits=None, exits_sha=None):
        self._live()
        parents = self._parents(stage, parent)
        jobs = self.jobs(stage)
        state = self.status(stage)
        _require(not state["claimed"] and not state["failed"] and not state["unaccounted"],
                 "Unfinished attempts require review")
        if stage == "truth":
            self._truth_barrier(parent, publish=True)
        report = dict(state, jobs=jobs, n_jobs=len(jobs), indices=list(range(len(jobs))),
                      parent=parent, run_sha=self.run_sha)
        if exits is not None or exits_sha is not None:
            # The trusted controller authenticates the scheduler receipts and the
            # complete task census before invoking this single scheduled operation.
            _scheduled()
            _require(exits is not None and s.SHA.fullmatch(exits_sha or "") and state["pending"],
                     "Supply the approved scheduler exit file and digest for missing work")
            proof = json.loads(c.checked(Path(exits), exits_sha))
            indices = proof["indices"]
            _validate_indices(indices, len(jobs))
            _require((proof["run"], proof["stage"], proof["parent"]) == (self.run_sha, stage, parent)
                     and set(indices) == set(state["pending"]), "Wrong scheduler scope or pending indices")
            tasks = proof["tasks"]
            ids = {r["task"] for r in tasks}
            _require(tasks and len(ids) == len(tasks) and
                     all(r["task"] and r["signature"] and r["state"] == "done"
                         and type(r["exit_code"]) is int and r["exit_code"] == 0 for r in tasks),
                     "Every scheduler exit must be successful")
            completed = {}
            for i in state["complete"]:
                row, _ = self._check(jobs[i], parent, parents)
                claim = json.loads((self._dir(stage, i) / "claimed.json").read_bytes())
                _require(claim["task"] in ids, "Missing scheduler exit for completed item")
                completed[str(i)] = row["output"]
            plan = _json(dict(run=self.run_sha, stage=stage, parent=parent, indices=indices,
                              completed=completed, tasks=tasks, exits_sha=exits_sha))
            digest = _sha(plan)
            _publish(self.root / stage / f"recovery-{digest}.json", plan)
            report.update(recovery_sha=digest, recovery_indices=indices)
        return report

    def _review(self, target, *, parent=None, expected=None):
        """Rehash every job in the whole prefix. Only a successful seal publishes."""
        _require((expected is None) != (parent is None), "Supply one trust anchor")
        _require(_hash(self.index) == self.index_sha, "Historical index drift")
        prev, previous, history = self.run_sha, [], []
        for stage in ORDER:
            publish = stage == target and parent is not None
            if publish:
                self._live()
                _require(parent == prev, "Wrong parent")
            jobs = self.jobs(stage)
            root = self.root / stage
            _require({p.name for p in root.iterdir() if p.is_dir()} == {f"{j['index']:04d}" for j in jobs},
                     f"Missing or unexpected {stage} claims")
            rows, metadata = zip(*(self._check(job, prev, previous) for job in jobs))
            if stage == "truth":
                self._truth_barrier(prev)
                self._audit_owners(metadata)
            seal = _digest(rows)
            if stage == "source_fit":
                source = seal
                logical = _sum([])
            else:
                history.append([_receipt(row) for row in rows])
                report = s.check_history(source, history)[stage]
                _require(report["seal"] == seal, "Receipt seal mismatch")
                logical = {k: report[k] for k in COST}
            if publish:
                _publish(root / "seal.json", _json(rows))
            else:
                _require((root / "seal.json").read_bytes() == _json(rows), f"Changed {stage} receipts")
            if stage == target:
                if expected is not None:
                    _require(expected == seal, "Untrusted final seal")
                return dict(stage=stage, parent=prev, seal=seal, records=len(rows), logical=logical,
                            physical=_sum([m["fees"] for m in metadata]),
                            reused_models=sum(m["reused_model"] for m in metadata),
                            audit_hits=sum(ref["hit"] for m in metadata for ref in m["audits"]))
            prev, previous = seal, rows
        raise ValueError("Unknown stage")

    def seal(self, stage, parent):
        return self._review(stage, parent=parent)

    def verify(self, stage, seal):
        return self._review(stage, expected=seal)

    def verified_truth(self, seal):
        """Only for downstream cluster reduction after all four barriers."""
        _scheduled()
        self.verify("truth", seal)
        for i, row in enumerate(self._seal("truth", seal)):
            yield self._input("truth", i, row)


def _shard(root, run_sha, stage, parent, indices, recovery_sha):
    return Store(root, run_sha)._run(stage, parent, indices, recovery_sha)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("init", "describe", "run", "seal", "status", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--root", required=True, type=Path)
        if name == "init":
            p.add_argument("--historical", required=True, type=Path)
            p.add_argument("--historical-sha", required=True)
            continue
        p.add_argument("--run-sha", required=True)
        p.add_argument("--stage", required=True, choices=ORDER)
        if name in ("describe", "run", "seal"):
            p.add_argument("--parent", required=True)
        if name == "describe":
            p.add_argument("--exits", type=Path)
            p.add_argument("--exits-sha")
        if name == "run":
            p.add_argument("--indices")
            p.add_argument("--recovery-sha")
            for flag in ("start", "end", "workers"):
                p.add_argument("--" + flag, type=int)
        if name == "verify":
            p.add_argument("--seal", required=True)
    args = parser.parse_args(argv)
    _scheduled()
    if args.action == "init":
        report = Store.create(args.root, args.historical, args.historical_sha)
    else:
        store = Store(args.root, args.run_sha)
        if args.action == "describe":
            report = store.describe(args.stage, args.parent, exits=args.exits, exits_sha=args.exits_sha)
        elif args.action == "run":
            indices = None if args.indices is None else [int(i) for i in args.indices.split(",")]
            _require((indices is None) == (args.recovery_sha is None),
                     "Pair --indices with --recovery-sha")
            bounds = args.start, args.end, args.workers
            if all(n is not None for n in bounds):
                report = store.batch(args.stage, args.parent, indices, *bounds, recovery_sha=args.recovery_sha)
            elif indices and all(n is None for n in bounds):
                report = store.run(args.stage, args.parent, indices, recovery_sha=args.recovery_sha)
            else:
                parser.error("run needs --indices or all of --start --end --workers")
        elif args.action == "verify":
            report = store.verify(args.stage, args.seal)
        elif args.action == "status":
            report = store.status(args.stage)
        else:
            report = getattr(store, args.action)(args.stage, args.parent)
    print(_json(report).decode())


if __name__ == "__main__":
    main()
