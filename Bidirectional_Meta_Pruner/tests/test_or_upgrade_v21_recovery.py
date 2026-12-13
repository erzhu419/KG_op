"""Offline v2.1-Single proof using generated evidence, never a live scheduler or formal data."""
from contextlib import ExitStack, contextmanager
import fcntl
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import pickle
import shlex
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import dispatch_or_upgrade_cluster as dispatch
from experiments import or_upgrade_design as design
from experiments import run_or_upgrade_suite as suite

TRAIN, FIT, CAL, SEAL, HIGHS, SCIP, AGG = design.STAGES
RECOVERY, SIOUX = design.RECOVERY_STAGE, design.V2_RECOVERY_GRAPH
HARD = "canad_r08.9"


def _tree(root):
    return {str(p.relative_to(root)): dispatch.digest(p.read_bytes()) if p.is_file() else None
            for p in root.rglob("*")}


def _put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return dispatch.digest(data)


def _signed(body):
    return suite._json(dict(body, sha256=suite.digest(body)))


def _archive(code, parent):
    files = {}
    for name in suite.CODE_FILES:
        data = name.encode() if parent else (suite.ROOT / name).read_bytes()
        files[name] = _put(code / name, data)
    commit = design.V2_PARENT_COMMIT if parent else "1" * 40
    return _put(code / "release.json", dispatch.encode(dict(commit=commit, files=files)))


def _receipts(root, plan, start, end, workers, cap, wall, node):
    initial = dict(start=start, end=end, workers=workers, cap_sec=cap, success=False,
                   admission=dispatch.digest(dispatch.encode(plan)), node=node)
    if plan["stage"] in dispatch.RECOVERY_SEQUENCE:
        raw = (root / "release.ok").read_bytes()
        position = plan["geometry"].index([start, end, workers])
        initial.update(release_ok_sha256=dispatch.digest(raw), task_id=json.loads(raw)["task_ids"][position])
    path = root / f"start-{start}.json"
    if path.exists():
        assert path.read_bytes() == dispatch.encode(initial)
    else:
        dispatch.save(path, initial)
    if wall is not None:
        done = dict(initial, success=True, reaped_sec=wall - 15, reaped_wall_sec=wall)
        dispatch.save(root / f"done-{start}.json", done)
        dispatch.save(root / f"settled-{start}.json", dict(done, settled_wall_sec=wall - 14, wall_sec=wall))


def _pin_synthetic_scheduler(att, monkeypatch):
    pins = {tid: dispatch.digest(dispatch.encode(task)) for tid, task in att["tasks"].items()}
    monkeypatch.setattr(design, "V2_SCHEDULER_RECORD_SHA256", pins)


def _legacy_ledger(parent, monkeypatch):
    att = dict(active_v2_tasks=[], active_v2_claims=[], active_slurm_jobs=[], tasks={},
               mirror_release_ok_sha256={}, process_clearance=dict(
                   checked_at=1797162300., active_v2_tasks=[], active_v2_claims=[], active_slurm_jobs=[],
                   scheduler_status_sha256=dispatch.digest(b'{"tasks": []}'),
                   scheduler_claims_sha256=dispatch.digest(b"(none)"),
                   squeue_sha256=dispatch.digest(b""), historical_alive_pids_attested_inactive=True))
    prior = None
    for stage in (TRAIN, FIT):
        root = parent / "ledger" / stage
        root.mkdir(parents=True)
        (root / "claim-0").mkdir()
        if stage == TRAIN:
            geometry = [[a, a + 150, 38] for a in range(0, 600, 150)]
            settled = [101.5, 104.5, 99.5, 103.5]
            walls = [86.87727928161621, 89.27478623390198, 84.86940479278564, 88.1619725227356]
        else:
            geometry = [[0, 3, 3], [3, 6, 3], [6, 8, 2], [8, 10, 2]]
            settled = [397.0921789314598, 1090.0800623055547, 808.5178632047027, None]
            walls = [382.11336970329285, 1075.1078815460205, 793.5367991924286, 8502.995276927948]
        plan = dict(stage=stage, total=design.stage_counts()[stage], prior=prior, n_target=48,
                    max_workers=None, geometry=geometry, release=design.V2_RELEASE_SHA256,
                    spent_sec=0 if stage == TRAIN else 15618,
                    allocations=[[*triple, 663 if stage == TRAIN else 8518] for triple in geometry])
        pin = _put(root / "admission.json", dispatch.encode(plan))
        obs, ids = {}, []
        for j, (a, b, w, cap) in enumerate(plan["allocations"]):
            tid = f"t{231565 + len(att['tasks'])}"
            historical = design.V2_SCHEDULER_WITNESS[tid]
            node = ("node005", "node003", "node002", "node001")[j]
            ids.append(tid)
            _receipts(root, plan, a, b, w, cap, settled[j], node)
            ec = 137 if tid == "t231572" else 0
            obs[str(a)] = dict(observed_wall_sec=walls[j], attested_final_wall_sec=walls[j],
                               final=True, exit_code=ec)
            att["tasks"][tid] = dict(id=tid, status="failed" if ec else "done", exit_code=ec,
                dispatch_attempt_count=1, retry_count=0, deferred=None, current_pcpu=0., current_ram_mb=0,
                node=node, cpu_cores=w, cpu_parallel_start=a, cpu_parallel_end=b,
                started_at=historical["started_at"], backend_finished_at=historical["backend_finished_at"],
                finished_at=historical["finished_at"], alive_pids=historical["alive_pids"].copy(),
                cwd=str(parent / "code"), signature=f"KG_op/BMP/or_upgrade_v2/{stage}/{a}-{b}",
                cmd=f"python --shard --stage {stage} --release {design.V2_RELEASE_SHA256} --admission {pin}",
                wait_for_files=[f"/mirror/{pin}/ledger/{stage}/release.ok"])
        release = dict(admission=pin, task_ids=ids, geometry=geometry)
        att["mirror_release_ok_sha256"][stage] = _put(root / "release.ok", dispatch.encode(release))
        observed = _put(root / "observed-wall.json", dispatch.encode(obs))
        if stage == TRAIN:
            prior = _put(root / "settlement.json", dispatch.encode(dict(
                stage=TRAIN, n_target=48, prior=None, release=design.V2_RELEASE_SHA256,
                seal=design.V2_TRAIN_SEAL_RAW_SHA256, spent_sec=15618, observed_wall_sha256=observed)))
    digests = {k: v for k, v in _tree(parent / "ledger").items() if v is not None}
    monkeypatch.setattr(design, "V2_LEDGER_WITNESS_SHA256", dispatch.digest(dispatch.encode(digests)))
    att["tasks"]["t231572"].update(lease_slurm_job_id="19946", peak_ram_mb=0, peak_vram_mb=0)
    _pin_synthetic_scheduler(att, monkeypatch)
    return att


@pytest.fixture
def roots(tmp_path, monkeypatch):
    # Exercise exclusive links, ledger locks and byte checks without flushing thousands of tiny fixtures.
    monkeypatch.setattr(dispatch.os, "fsync", lambda fd: None)
    parent, child = tmp_path / "or_upgrade_v2", tmp_path / "or_upgrade_v2_1"
    paths = dict(REMOTE=child, V2_REMOTE=parent, LEDGER=child / "ledger", CODE=child / "code",
                 OUT=child / "out", BUDGET_REGISTRY=tmp_path / "registry")
    for key, path in paths.items():
        monkeypatch.setattr(dispatch, key, path)
        path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(design, "V2_RELEASE_SHA256", _archive(parent / "code", True))
    monkeypatch.setattr(design, "V2_CODE_HASH", suite._code_hash(parent / "code"))
    return SimpleNamespace(parent=parent, src=parent / "out", dst=dispatch.OUT,
                           fit=parent / "ledger" / FIT, ledger=dispatch.LEDGER,
                           pin=_archive(dispatch.CODE, False), voucher=dispatch.LEDGER / dispatch.VOUCHER_NAME,
                           att=None)


@pytest.fixture
def cohort(roots, monkeypatch):
    roots.att = _legacy_ledger(roots.parent, monkeypatch)
    return roots


def _attested_voucher(c):
    with ExitStack() as locks:
        return suite._checked_record(dispatch._termination_voucher(c.att, c.pin, locks))


def test_frozen_terminal_clocks_and_historical_pid_clearance(cohort, monkeypatch):
    """P0-04 and P1-01. Both times, both release path forms and the clearance boundary."""
    c = cohort
    failed = c.att["tasks"]["t231572"]
    failed.update(wait_for_files=[str(c.fit / "release.ok")], terminal_transition_deferred=False,
                  terminal_transition_deferred_at=None)
    _pin_synthetic_scheduler(c.att, monkeypatch)
    c.att["process_clearance"]["checked_at"] = failed["finished_at"]
    body = _attested_voucher(c)
    assert body["process_clearance"] == c.att["process_clearance"]
    tasks = body["scheduler_attestation_summary"]["tasks"]
    for tid, task in tasks.items():
        assert task["record"] == c.att["tasks"][tid]
        assert task["record_sha256"] == design.V2_SCHEDULER_RECORD_SHA256[tid]
        assert task["id"] == tid and task["alive_pids"] == c.att["tasks"][tid]["alive_pids"]
        assert task["finished_at"] == task["backend_finished_at"]
        assert task["backend_wall_sec"] == pytest.approx(task["attested_final_wall_sec"], abs=1e-6)
    dispatch._verify_v21_voucher(body)


@pytest.mark.parametrize("field,before,after", [
    ("lease_slurm_job_id", "19946", "19945"), ("peak_ram_mb", 0, 4096),
    ("peak_vram_mb", 0, 1024),  # Only present in the full scheduler record.
])
def test_p1_01_full_scheduler_record_bound_at_termination_and_inheritance(cohort, field, before, after):
    body = _attested_voucher(cohort)
    files = {stage: {name: dispatch.encode(row) for name, row in rows.items()}
             for stage, rows in body["v2_ledger_records"].items()}
    att = cohort.att.copy()
    clearance = att.pop("process_clearance")
    record = att["tasks"]["t231572"]
    assert record[field] == before
    record[field] = after
    with pytest.raises(ValueError, match="scheduler witness mismatch"):
        dispatch._termination_breakdown(files, att, clearance)

    task = body["scheduler_attestation_summary"]["tasks"]["t231572"]
    if field in task:
        task[field] = after
        with pytest.raises(ValueError, match="inconsistent v2 termination breakdown"):
            dispatch._verify_v21_voucher(body)
    task["record"][field] = after
    with pytest.raises(ValueError, match="scheduler witness mismatch"):
        dispatch._verify_v21_voucher(body)
    task["record_sha256"] = dispatch.digest(dispatch.encode(task["record"]))
    with pytest.raises(ValueError, match="scheduler witness mismatch"):
        dispatch._verify_v21_voucher(body)


def test_p1_01_every_voucher_task_requires_its_own_record_digest(cohort):
    body = _attested_voucher(cohort)
    for task in body["scheduler_attestation_summary"]["tasks"].values():
        pin = task.pop("record_sha256")
        with pytest.raises(ValueError, match="scheduler witness mismatch"):
            dispatch._verify_v21_voucher(body)
        task["record_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="scheduler witness mismatch"):
            dispatch._verify_v21_voucher(body)
        task["record_sha256"] = pin


@pytest.mark.parametrize("fault", ["pid", "clocks", "clocks_and_clearance", "clearance"])
def test_p1_01_scheduler_history_bound_at_termination_and_inheritance(cohort, fault):
    body = _attested_voucher(cohort)
    for att, clearance in ((cohort.att, cohort.att["process_clearance"]),
                           (body["scheduler_attestation_summary"], body["process_clearance"])):
        failed = att["tasks"]["t231572"]
        assert failed["alive_pids"] == [635392] and failed["finished_at"] == 1797162287.71992
        if fault == "pid":
            failed["alive_pids"] = [1]
        if fault in ("clocks", "clocks_and_clearance"):
            for key in ("started_at", "backend_finished_at", "finished_at"):
                failed[key] -= 60
        if fault in ("clearance", "clocks_and_clearance"):
            clearance["checked_at"] = 1797162287.71992 - 60
    reason = "stale v2 process clearance" if fault == "clearance" else "scheduler witness mismatch"
    with pytest.raises(ValueError, match=reason):
        _attested_voucher(cohort)
    with pytest.raises(ValueError, match=reason):
        dispatch._verify_v21_voucher(body)


@pytest.mark.parametrize("changes", [
    {"finished_at": 9001.}, {"finished_at": 8504.}, {"backend_finished_at": 9001.},
    {"finished_at": 9001., "backend_finished_at": 9001.},
    {"terminal_transition_deferred": True}, {"terminal_transition_deferred_at": 1.},
    {"terminal_transition_deferred": False, "terminal_transition_deferred_at": 0.},
])
def test_deployed_deferred_and_terminal_contradictions(cohort, changes):
    cohort.att["tasks"]["t231572"].update(changes)
    with pytest.raises(ValueError, match="scheduler clocks|wall mismatch|unresolved"):
        _attested_voucher(cohort)


@pytest.mark.parametrize("field", ["id", "cpu_cores", "cpu_parallel_start", "cpu_parallel_end", "node",
                                   "signature", "cwd", "cmd", "wait_for_files", "alive_pids"])
def test_v2_task_identity_cannot_be_defaulted(cohort, field):
    task = cohort.att["tasks"]["t231572"]
    task["cpu"] = task["cpu_cores"]
    del task[field]
    with pytest.raises(ValueError):
        _attested_voucher(cohort)


def test_scheduler_identity_rejects_wrong_pins_ranges_and_release_paths(cohort):
    task = cohort.att["tasks"]["t231572"]
    cmd = task["cmd"]
    for change in (dict(cwd=""), dict(cmd=""), dict(wait_for_files=[]),
                   dict(wait_for_files=[f"/mirror/wrong/ledger/{FIT}/release.ok"]),
                   dict(cpu_parallel_end=9), dict(cpu_parallel_start=8.), dict(cpu_cores=2.),
                   dict(cmd=cmd.replace(FIT, TRAIN)), dict(cmd=cmd.replace(design.V2_RELEASE_SHA256, "x")),
                   dict(cmd=cmd + " --stage stage1-train"), dict(cmd=cmd + "x"),
                   dict(signature=task["signature"] + "0")):
        cohort.att["tasks"]["t231572"] = dict(task, **change)
        with pytest.raises(ValueError):
            _attested_voucher(cohort)


def test_clearance_requires_timestamp_live_checks_and_raw_digests(cohort):
    good = cohort.att.pop("process_clearance")
    with pytest.raises(ValueError, match="clearance"):
        _attested_voucher(cohort)
    for key, bad in (("checked_at", 8503.), ("checked_at", math.inf), ("checked_at", math.nan),
                     ("scheduler_status_sha256", "z" * 64), ("scheduler_claims_sha256", "e" * 63),
                     ("squeue_sha256", None), ("active_v2_claims", ["x"]),
                     ("active_v2_tasks", ["t231572"]), ("active_slurm_jobs", ["42"]),
                     ("historical_alive_pids_attested_inactive", 1)):
        cohort.att["process_clearance"] = dict(good, **{key: bad})
        with pytest.raises(ValueError, match="clearance"):
            _attested_voucher(cohort)
        del cohort.att["process_clearance"][key]
        with pytest.raises(ValueError, match="clearance"):
            _attested_voucher(cohort)


def test_matching_resigned_vouchers_cannot_contradict_termination_breakdown(frozen):
    """P1-02. Re-sign both copies and all child bindings while preserving headline totals."""
    c = frozen
    _init(c)
    assert dispatch._stage_inputs(RECOVERY, c.pin)["spent_sec"] == 38739
    for fault in ("false_success", "missing_task", "markers", "fit_mode", "fit_exit", "fit_charge",
                  "train_charge", "train_exit", "ledger", "ledger_pin", "snapshot", "claims", "timestamp"):
        body = suite._checked_record(c.voucher.read_bytes())
        del body["sha256"]
        tasks = body["scheduler_attestation_summary"]["tasks"]
        failed = tasks["t231572"]
        charges = body["fit_shard_charges"]
        if fault == "false_success":
            failed.update(status="done", exit_code=0, charge_sec=0)
            charges["8"].update(charge_sec=0, mode="succeeded_exact", exit_code=0)
        elif fault == "missing_task":
            del tasks["t231565"]
        elif fault == "markers":
            failed["missing_markers_due_to_failure"].pop()
        elif fault == "fit_mode":
            charges["8"]["mode"] = "succeeded_exact"
        elif fault == "fit_exit":
            charges["8"]["exit_code"] = 0
        elif fault == "fit_charge":
            charges["0"]["charge_sec"] += 1
            charges["3"]["charge_sec"] -= 1
        elif fault == "train_charge":
            tasks["t231565"]["charge_sec"] -= 1
        elif fault == "train_exit":
            tasks["t231565"]["exit_code"] = 137
        elif fault == "ledger":
            body["v2_ledger_records"][FIT]["start-8.json"]["workers"] = 1
        elif fault == "ledger_pin":
            body["v2_ledger_witness_sha256"] = "0" * 64
        elif fault == "snapshot":
            body["witness_snapshot_sha256"] = "0" * 64
        elif fault == "claims":
            body["process_clearance"]["active_v2_claims"] = ["t231572"]
        else:
            body["process_clearance"]["checked_at"] = 1.
        raw = _signed(body)
        manifest, train = suite._recovery_inputs(c.dst)
        del manifest["sha256"], train["sha256"]
        manifest["termination_voucher_sha256"] = dispatch.digest(raw)
        manifest["sha256"] = suite.digest(manifest)
        train.update(parent=manifest["sha256"], imported_from_v2=suite._train_origin(manifest))
        with (_replace(dispatch._transfer_path(), raw), _replace(c.voucher, raw),
              _replace(c.dst / "v2_import_manifest.json", suite._json(manifest)),
              _replace(c.dst / "stage1-train.json", _signed(train))):
            suite._recovery_inputs(c.dst)
            with pytest.raises(ValueError):
                dispatch._verify_v21_voucher(body)
            with pytest.raises(ValueError):
                dispatch._stage_inputs(RECOVERY, c.pin)


def _fit_product(g):
    arms = ("Cold", "Retrieval", "Grid", "Screened-Whole", *suite.fd.CRC_ORDERS)
    job = dict(lp_gap=.1, runs={a: dict(return_wall_sec=1., fix_frac=.5) for a in arms},
               scores=dict.fromkeys(arms, 1.), ref_cost_sec=59.,
               plans={a: dict(wall_sec=.25) for a in arms})
    folds = [dict(fold=f, jobs=[job] * 10) for f in range(6)]
    cv = suite.fd.summarize_voi(folds, 59, suite.seed_for(g, "cv"), 1.)
    train = dict(cv=dict(cv, oof_sim_wall_sec=2.), train_sec=60., fit_sec=2., retrieval_sec=.5,
                 eb_fit_sec=1.5, cs_fit_sec=3.)
    return dict(train=train, before_cal=suite.selector_seal(train), model={}, folds=folds)


@pytest.fixture
def frozen(roots, monkeypatch):
    cohort = roots
    src = cohort.src

    def instance(g, split, i, micro):
        assert split == "train" and not micro
        return SimpleNamespace(graph=g, seed=suite.seed_for(g, split, i))

    monkeypatch.setattr(suite, "_instance", instance)
    items, telemetry = {}, {}
    for g, i in design.stage_items(TRAIN):
        inst = instance(g, "train", i, False)
        row = dict(instance_sha256=suite.sb.instance_sha256(inst), solver_seed=inst.seed)
        key = suite._key(g, i)
        path = src / TRAIN / key
        items[key] = _put(path.with_suffix(".pkl"), pickle.dumps(row))
        info = dict(parent=design.V2_CODE_HASH, stage=TRAIN, key=key, digest=items[key], wall_sec=1.)
        telemetry[key] = _put(path.with_suffix(".json"), suite._json(info))
    train = dict(code=design.V2_CODE_HASH, stage=TRAIN, parent=design.V2_CODE_HASH,
                 items=items, telemetry=telemetry, spent_sec=15618, n_target=48, micro=False,
                 projected_sec={})
    internal = suite.digest(train)
    raw = _put(src / "stage1-train.json", _signed(train))
    monkeypatch.setattr(design, "V2_TRAIN_SEAL_RAW_SHA256", raw)
    monkeypatch.setattr(design, "V2_TRAIN_SEAL_INTERNAL_SHA256", internal)
    cohort.att = _legacy_ledger(cohort.parent, monkeypatch)
    pins = {}
    for i, g in enumerate(design.GRAPHS):
        path = src / FIT / g
        host = ("node005", "node003", "node002", "node001")[sum(i >= a for a in (3, 6, 8))]
        claim = _put(path / "000.claim", f"{host} 1.0 {internal}".encode())
        if g == SIOUX:
            monkeypatch.setattr(design, "V2_SIOUX_CLAIM_SHA256", claim)
            continue
        product = _fit_product(g)
        folds = product["folds_sha256"] = _put(path / "000.folds", pickle.dumps(product.pop("folds")))
        pkl = _put(path / "000.pkl", pickle.dumps(product))
        before = _put(src / "before_cal" / f"{g}.json", suite._json(product["before_cal"]))
        artifacts = {f"{FIT}/{g}/000.folds": folds, f"before_cal/{g}.json": before}
        info = dict(parent=internal, host=host, stage=FIT, key=f"{g}/000", digest=pkl,
                    folds_sha256=folds, artifacts=artifacts)
        meta = _put(path / "000.json", suite._json(info))
        pins[g] = dict(claim_sha256=claim, json_sha256=meta, pkl_sha256=pkl,
                       before_cal_sha256=before, folds_sha256=folds)
    monkeypatch.setattr(design, "V2_FIT_WITNESS", pins)
    return cohort


def _init(c):
    return dispatch.terminate_v2_and_import(c.att, c.pin)


@contextmanager
def _replace(path, raw):
    original = path.read_bytes()
    path.write_bytes(raw)
    try:
        yield
    finally:
        path.write_bytes(original)


def test_read_only_termination_and_atomic_crash_recovery(frozen, monkeypatch):
    c = frozen
    snapshot = _tree(c.parent)
    real_link = dispatch.os.link
    transfer = dispatch._transfer_path()

    def crash_after_registry_link(tmp, path):
        if path == transfer:
            # Both transaction locks are exclusive at first publication.
            for name in (c.ledger / ".ledger.lock", transfer.parent / ".registry.lock"):
                with name.open("rb") as lock, pytest.raises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        real_link(tmp, path)

    real_write = dispatch._write_partial

    def crash_before_child(path, raw):
        if path == c.voucher:
            raise InterruptedError("simulated crash before second publication")
        return real_write(path, raw)

    with monkeypatch.context() as m:
        m.setattr(dispatch.os, "link", crash_after_registry_link)
        m.setattr(dispatch, "_write_partial", crash_before_child)
        with pytest.raises(ValueError):
            _init(c)
    assert not c.voucher.exists() and transfer.is_file()
    with pytest.raises(ValueError):
        dispatch.admission(RECOVERY, c.pin, [[0, 1, 1]])
    first = transfer.read_bytes()
    receipt = _init(c)
    assert receipt == _init(c)
    assert len(list(transfer.parent.glob("transfer_*.json"))) == 1
    assert first == transfer.read_bytes() == c.voucher.read_bytes()
    body = suite._checked_record(first)
    assert body["train_spent_sec"] == 15618
    assert {k: v["charge_sec"] for k, v in body["fit_shard_charges"].items()} == {
        "0": 1194, "3": 3273, "6": 1618, "8": 17036}
    assert body["fit_shard_charges"]["8"] == dict(charge_sec=17036, mode="failed_full_cap", exit_code=137)
    assert body["parent_retired"] is True and body["v2_prior_reserved_sec"] == 100798
    assert receipt["carried_spent_sec"] == body["carried_spent_sec"] == 38739
    assert receipt["released_unconsumed_reservation_sec"] == 62059 and receipt["remaining_budget_sec"] == 62061
    assert len(body["v2_ledger_digests"]) == 29
    tasks = body["scheduler_attestation_summary"]["tasks"]
    assert tasks.keys() == c.att["tasks"].keys()
    failed = tasks["t231572"]
    assert failed["exit_code"] == 137 and failed["observed_wall_sec"] == 8502.995276927948
    assert failed["missing_markers_due_to_failure"] == ["done-8.json", "settled-8.json"]
    assert "exact stopping fold unverified" in failed["forensic_note"]
    manifest, train = suite._recovery_inputs(c.dst)
    assert manifest["termination_voucher_sha256"] == dispatch.digest(first)
    assert manifest["recovery_graph_evidence"]["claim_sha256"] == design.V2_SIOUX_CLAIM_SHA256
    assert HARD in design.V2_FIT_WITNESS
    assert manifest["imported_fit_graphs"] == {
        g: dict(witness, telemetry_sha256=suite.digest(json.loads((c.src / FIT / g / "000.json").read_bytes())))
        for g, witness in design.V2_FIT_WITNESS.items()
    }
    assert len(train["items"]) == len(train["telemetry"]) == 600
    assert not (c.dst / FIT / SIOUX).exists()
    assert not (c.fit / "settlement.json").exists() and _tree(c.parent) == snapshot
    for rel, value in _tree(c.dst).items():
        if value is not None and rel not in ("stage1-train.json", "v2_import_manifest.json"):
            assert value == snapshot["out/" + rel]
    with pytest.raises(ValueError, match="already transferred"):
        dispatch.terminate_v2_and_import(c.att, "2" * 64)
    with monkeypatch.context() as m:
        other = c.parent.parent / "other"
        (other / "ledger").mkdir(parents=True)
        for k, v in dict(REMOTE=other, LEDGER=other / "ledger", OUT=other / "out").items():
            m.setattr(dispatch, k, v)
        with pytest.raises(ValueError, match="already transferred"):
            _init(c)
        assert not (other / "ledger" / dispatch.VOUCHER_NAME).exists()
    assert transfer.read_bytes() == first and _tree(c.parent) == snapshot


@pytest.mark.parametrize("fault", [
    "wrong_id", "extra_id", "lower_final", "high_water", "over_cap", "provisional", "ec_zero",
    "task_success", "train_failure", "live", "live_train", "wrong_node", "wrong_cpu", "retry",
    "dispatch_twice", "deferred", "nonfinite", "clock_order", "observed_mismatch", "active_v2_tasks",
    "active_v2_claims", "active_slurm_jobs", "unadmitted", "missing_mirror", "wrong_mirror",
    "wrong_admission", "train_settlement", "changed_reap", "parent_release", "parent_file",
    "parent_code_hash", "extra_stage", "registry_partial", "voucher_partial", "done-8.json",
    "settled-8.json", "settlement.json", "contradiction.failure", "aborted-submit.json",
    "pending.partial", "done-8.overrun", "test.failed", "failed-start-6.json",
])
def test_termination_refuses_inconsistent_evidence(cohort, fault):
    c, att = cohort, cohort.att
    tasks = att["tasks"]
    failed = tasks["t231572"]
    obs_path = c.fit / "observed-wall.json"
    obs = json.loads(obs_path.read_bytes())
    mutations = dict(wrong_node=dict(node="node003"), wrong_cpu=dict(cpu_cores=1),
                     retry=dict(retry_count=1), dispatch_twice=dict(dispatch_attempt_count=2),
                     deferred=dict(deferred=True), nonfinite=dict(started_at=math.nan),
                     clock_order=dict(finished_at=1.), observed_mismatch=dict(backend_finished_at=1.5),
                     task_success=dict(status="done", exit_code=0))
    if fault in mutations:
        failed.update(mutations[fault])
    elif fault == "wrong_id":
        tasks["t222222"] = tasks.pop("t231572")
    elif fault == "extra_id":
        tasks["t222222"] = failed
    elif fault == "lower_final":
        obs["8"]["attested_final_wall_sec"] -= .01
    elif fault == "high_water":
        obs["8"]["observed_wall_sec"] += .01
    elif fault == "over_cap":
        obs["8"]["observed_wall_sec"] = 8518.01
    elif fault == "provisional":
        obs["8"]["final"] = False
    elif fault == "ec_zero":
        obs["8"]["exit_code"] = 0
    elif fault == "train_failure":
        tasks["t231565"]["exit_code"] = 1
    elif fault.startswith("active_"):
        att[fault].append("t231572")
    elif fault == "unadmitted":
        obs["unadmitted_failures"] = [dict(start=0, end=1, workers=1, exit_code=125,
                                          final=True, observed_wall_sec=1.2)]
    elif fault == "missing_mirror":
        del att["mirror_release_ok_sha256"]
    elif fault == "wrong_mirror":
        att["mirror_release_ok_sha256"][TRAIN] = "0" * 64
    elif fault == "wrong_admission":
        (c.fit / "admission.json").write_bytes(b"{}")
    elif fault == "train_settlement":
        (c.fit.parent / TRAIN / "settlement.json").write_bytes(b"{}")
    elif fault == "changed_reap":
        path = c.fit / "settled-6.json"
        path.write_bytes(dispatch.encode(dict(json.loads(path.read_bytes()), wall_sec=808.5)))
    elif fault == "parent_release":
        (c.parent / "code/release.json").write_bytes(b"{}")
    elif fault == "parent_file":
        (c.parent / "code" / suite.CODE_FILES[0]).write_bytes(b"changed")
    elif fault == "parent_code_hash":
        # Pin the release bytes independently but change its recomputed code digest.
        code = c.parent / "code"
        path = code / suite.CODE_FILES[0]
        release = json.loads((code / "release.json").read_bytes())
        release["files"][suite.CODE_FILES[0]] = _put(path, b"changed")
        with pytest.MonkeyPatch.context() as m:
            m.setattr(design, "V2_RELEASE_SHA256", _put(code / "release.json", dispatch.encode(release)))
            with pytest.raises(ValueError, match="parent version"):
                _init(c)
        return
    elif fault == "extra_stage":
        (c.fit.parent / CAL).mkdir()
    elif fault == "registry_partial":
        dispatch._transfer_path().with_suffix(".partial").touch()
    elif fault == "voucher_partial":
        c.voucher.with_suffix(".partial").touch()
    elif fault not in ("live", "live_train"):
        (c.fit / fault).touch()
    obs_path.write_bytes(dispatch.encode(obs))
    start = c.fit.parent / TRAIN / "start-0.json" if fault == "live_train" else c.fit / "start-8.json"
    with start.open("rb") as lock:
        if fault in ("live", "live_train"):
            fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError):
            _init(c)
    assert not dispatch._transfer_path().exists() and not c.voucher.exists()


def test_preexisting_conflicts_and_inheritance_reverification(frozen):
    c = frozen
    _init(c)
    transfer = dispatch._transfer_path()
    for path in (transfer, c.voucher):
        with _replace(path, path.read_bytes() + b" "):
            with pytest.raises(ValueError):
                _init(c)
            with pytest.raises(ValueError):
                dispatch._stage_inputs(RECOVERY, c.pin)
    extra = transfer.with_name("transfer_other.json")
    for key in ("parent_root", "parent_release_sha256"):
        extra.write_bytes(dispatch.encode({key: json.loads(transfer.read_bytes())[key]}))
        with pytest.raises(ValueError, match="already transferred"):
            _init(c)
        extra.unlink()
    for key, value in (("parent_retired", False), ("child_code_hash", "wrong"),
                       ("child_root", "wrong"), ("carried_spent_sec", 1)):
        body = json.loads(transfer.read_bytes())
        del body["sha256"]
        body[key] = value
        with _replace(transfer, _signed(body)), _replace(c.voucher, _signed(body)):
            with pytest.raises(ValueError):
                dispatch._stage_inputs(RECOVERY, c.pin)
    with pytest.raises(ValueError):
        dispatch._stage_inputs(RECOVERY, "other")
    with pytest.raises(FileNotFoundError):
        dispatch._stage_inputs(CAL, c.pin)
    (c.dst / CAL).mkdir()
    with pytest.raises(ValueError):
        dispatch.admit_stage(RECOVERY, c.pin, [[0, 1, 1]])
    (c.dst / CAL).rmdir()
    _release_recovery(c)
    for name in ("v2_import_manifest.json", "stage1-train.json"):
        path = c.dst / name
        body = json.loads(path.read_bytes())
        body["sha256"] = "0" * 64
        with _replace(path, suite._json(body)):
            with pytest.raises(ValueError):
                dispatch._stage_inputs(RECOVERY, c.pin)
            with _recovery_worker(c), pytest.raises(ValueError):
                suite.run_item(c.dst, RECOVERY, SIOUX, 0)
    for stage in (TRAIN, FIT):
        with pytest.raises(ValueError):
            dispatch.admit_stage(stage, c.pin, [[0, design.stage_counts()[stage], 1]])
        with _recovery_worker(c), pytest.raises(ValueError):
            suite.run_item(c.dst, stage, SIOUX, 0)


def test_import_rejects_any_downstream_or_duplicate_sioux_and_wrong_version(frozen):
    c = frozen
    _init(c)
    raw = c.voucher.read_bytes()
    body = json.loads(raw)
    del body["sha256"]
    for field in ("parent_release_sha256", "parent_code_hash", "child_release_sha256", "child_code_hash"):
        with pytest.raises(ValueError):
            suite.verify_v2_import_readonly(c.src, _signed(dict(body, **{field: "wrong"})), c.dst, c.pin)
    for name in (*design.STAGES[2:], *(f"{s}.json" for s in design.STAGES[2:]),
                 "decisions", "report.json", "stage1-fit.json", f"before_cal/{SIOUX}.json",
                 *(f"{FIT}/{SIOUX}/000.{ext}" for ext in ("json", "pkl", "folds", "failure", "partial"))):
        path = c.src / name
        if "." in path.name:
            path.touch()
        else:
            path.mkdir()
        with pytest.raises(ValueError):
            suite.verify_v2_import_readonly(c.src, raw, c.dst, c.pin)
        path.unlink() if path.is_file() else path.rmdir()
    for name in ("stage1-train.json", f"{FIT}/{SIOUX}/000.claim"):
        path = c.src / name
        with _replace(path, path.read_bytes() + b" "), pytest.raises(ValueError):
            suite.verify_v2_import_readonly(c.src, raw, c.dst, c.pin)
    (c.src / FIT / HARD).rename(c.parent / "omitted")
    with pytest.raises(ValueError):
        suite.verify_v2_import_readonly(c.src, raw, c.dst, c.pin)


def test_import_rejects_metadata_and_artifact_substitution_before_load(frozen, monkeypatch):
    c = frozen
    _init(c)
    raw = c.voucher.read_bytes()
    voucher = json.loads(raw)
    spy = Mock(wraps=pickle.loads)
    monkeypatch.setattr(pickle, "loads", spy)
    for stage, graph, ext in ((TRAIN, design.GRAPHS[0], "pkl"), (FIT, HARD, "pkl"), (FIT, HARD, "folds")):
        path = c.src / stage / graph / f"000.{ext}"
        bad = path.read_bytes() + b"tamper"
        spy.reset_mock()
        with _replace(path, bad), pytest.raises(ValueError):
            suite.verify_v2_import_readonly(c.src, raw, c.dst, c.pin)
        assert all(call.args[0] != bad for call in spy.call_args_list)
    train_file = c.src / TRAIN / design.GRAPHS[0] / "000.json"
    info = json.loads(train_file.read_bytes())
    for key in ("parent", "stage", "key", "wall_sec"):
        spy.reset_mock()
        with _replace(train_file, suite._json(dict(info, **{key: "substituted"}))), pytest.raises(ValueError):
            suite.verify_v2_import_readonly(c.src, raw, c.dst, c.pin)
        spy.assert_not_called()
    for field in ("instance_sha256", "solver_seed"):
        with monkeypatch.context() as m:
            m.setattr(pickle, "loads", lambda data: {field: -1})
            with pytest.raises(ValueError, match="training reference"):
                suite.verify_v2_import_readonly(c.src, raw, c.dst, c.pin)
    meta = c.src / FIT / HARD / "000.json"
    original = json.loads(meta.read_bytes())
    with _replace(meta, suite._json(dict(original, cpu_sec=11.))), pytest.raises(ValueError, match="witness"):
        suite.verify_v2_import_readonly(c.src, raw, c.dst, c.pin)
    for mutation in ("delete", "empty", "missing_fold", "missing_before", "folds_sha256", "parent", "key", "host"):
        changed = json.loads(meta.read_bytes())
        if mutation == "delete":
            del changed["artifacts"]
        elif mutation == "empty":
            changed["artifacts"] = {}
        elif mutation.startswith("missing"):
            del changed["artifacts"][f"{FIT}/{HARD}/000.folds" if mutation == "missing_fold"
                                     else f"before_cal/{HARD}.json"]
        else:
            changed[mutation] = "incorrect"
        data = suite._json(changed)
        spy.reset_mock()
        with monkeypatch.context() as m, _replace(meta, data):
            # Exercise independent semantic checks even if the witness itself endorsed bad metadata.
            m.setitem(design.V2_FIT_WITNESS[HARD], "json_sha256", dispatch.digest(data))
            with pytest.raises(ValueError):
                suite._verify_v2_fit(c.src, voucher, HARD)
        spy.assert_not_called()


def test_folds_and_selector_must_replay(frozen, monkeypatch):
    c = frozen
    _init(c)
    voucher = json.loads(c.voucher.read_bytes())
    real_load = pickle.loads
    for mutation in ("model_fold_hash", "before_cal", "summary"):
        def mutate(data):
            result = real_load(data)
            if isinstance(result, list):
                if mutation == "summary":
                    result[0]["jobs"][0]["scores"]["Cold"] = 10.
            elif mutation == "model_fold_hash":
                result["folds_sha256"] = "wrong"
            elif mutation == "before_cal":
                result["before_cal"]["preprobe"] = {}
            return result
        with monkeypatch.context() as m:
            m.setattr(pickle, "loads", mutate)
            with pytest.raises(ValueError):
                suite._verify_v2_fit(c.src, voucher, HARD)


def test_p1_04_rehashed_logical_fit_and_physical_artifacts(frozen, monkeypatch):
    c = frozen
    dispatch.finish(_admit_recovery(c, monkeypatch))
    logical = c.dst / "stage1-fit.json"
    physical = c.ledger / RECOVERY / "settlement.json"
    assert dispatch._stage_inputs(CAL, c.pin)["prior"] == dispatch.digest(physical.read_bytes())
    assert suite._load(c.dst, FIT, HARD)["before_cal"] == suite.replay_training(c.dst, HARD)

    def reject():
        with pytest.raises(ValueError):
            dispatch._stage_inputs(CAL, c.pin)
        with pytest.raises(ValueError):
            suite._load(c.dst, FIT, HARD)
        with pytest.raises(ValueError):
            suite.replay_training(c.dst, HARD)

    for g in design.V2_IMPORTED_FIT_GRAPHS:
        for field in ("items", "telemetry"):
            seal = json.loads(logical.read_bytes())
            del seal["sha256"]
            seal[field][suite._key(g, 0)] = "0" * 64
            forged = _signed(seal)
            settled = dict(json.loads(physical.read_bytes()), seal=dispatch.digest(forged))
            with _replace(logical, forged), _replace(physical, dispatch.encode(settled)):
                reject()
    # Physical corruption must fail the complete audit and the affected
    # replay. Only the model itself belongs to a single-graph model load.
    manifest, _ = suite._recovery_inputs(c.dst)
    fit_seal = suite._read_seal(c.dst, FIT)
    for g in design.V2_IMPORTED_FIT_GRAPHS:
        for rel in (f"{FIT}/{g}/000.pkl", f"{FIT}/{g}/000.json",
                    f"{FIT}/{g}/000.folds", f"before_cal/{g}.json"):
            path = c.dst / rel
            with _replace(path, path.read_bytes() + b" "):
                with pytest.raises(ValueError):
                    dispatch._stage_inputs(CAL, c.pin)
                with pytest.raises(ValueError):
                    suite._verify_imported_fit_seal(c.dst, fit_seal, manifest)
                with pytest.raises(ValueError):
                    suite.replay_training(c.dst, g)
                if path.suffix == ".pkl":
                    with pytest.raises(ValueError):
                        suite._load(c.dst, FIT, g)
                    with pytest.raises(ValueError):
                        suite._load_model(c.dst, g)


def test_p1_04_formal_fit_cannot_drop_both_provenance_markers(frozen, monkeypatch):
    c = frozen
    dispatch.finish(_admit_recovery(c, monkeypatch))
    logical = c.dst / "stage1-fit.json"
    model = c.dst / FIT / HARD / "000.pkl"
    fit = pickle.loads(model.read_bytes())
    fit["model"] = {"substituted": True}
    seal = suite._checked_record(logical.read_bytes())
    del seal["sha256"], seal["import_manifest_sha256"]
    seal["items"][f"{HARD}/000"] = _put(model, pickle.dumps(fit))
    logical.write_bytes(_signed(seal))
    (c.dst / "v2_import_manifest.json").unlink()
    assert suite._read_seal(c.dst, FIT)["micro"] is False
    spy = Mock(wraps=pickle.loads)
    monkeypatch.setattr(pickle, "loads", spy)
    for g in (HARD, SIOUX):
        with pytest.raises(ValueError):
            suite._load(c.dst, FIT, g)
        with pytest.raises(ValueError):
            suite.replay_training(c.dst, g)
        with pytest.raises(ValueError):
            suite._load_model(c.dst, g)
    spy.assert_not_called()


def test_p1_10_model_load_is_graph_local_and_metadata_precedes_clock(frozen, monkeypatch):
    c = frozen
    dispatch.finish(_admit_recovery(c, monkeypatch))
    real_open, real_loads = Path.open, pickle.loads
    events = []

    def track(path, *args, **kwargs):
        events.append(path)
        return real_open(path, *args, **kwargs)

    def loads(data):
        events.append("unpickle")
        return real_loads(data)

    def clock():
        events.append("clock")
        return len(events)

    monkeypatch.setattr(Path, "open", track)
    monkeypatch.setattr(pickle, "loads", loads)
    monkeypatch.setattr(suite, "time", SimpleNamespace(monotonic=clock))
    metadata = {c.dst / name for name in ("v2_import_manifest.json", "stage1-train.json", "stage1-fit.json")}
    for g in (SIOUX, "canad_r02.1"):
        model = c.dst / FIT / g / "000.pkl"
        for timed in (False, True):
            events.clear()
            if timed:
                assert suite._load_model(c.dst, g) == ({}, 3)
                assert events[-4:] == ["clock", model, "unpickle", "clock"]
            else:
                assert suite._load(c.dst, FIT, g)["model"] == {}
            opened = [p for p in events if isinstance(p, Path)]
            assert all(p.suffix != ".folds" for p in opened)
            assert {p for p in opened if p.is_relative_to(c.dst)} == metadata | {model}
            assert opened.count(model) == 1


def test_p1_05_old_and_recovered_sioux_claim_required(frozen, monkeypatch):
    c = frozen
    directory = c.src / FIT / SIOUX
    old = directory / "000.claim"
    for missing in (directory, old):
        saved = missing.rename(c.parent / "withheld")
        with pytest.raises(ValueError):
            _init(c)
        saved.rename(missing)
    extra = c.src / FIT / "spurious"
    extra.mkdir()
    with pytest.raises(ValueError):
        _init(c)
    extra.rmdir()

    def invalid_claims(claim):
        host, _, parent = claim.read_text().split()
        yield b""
        yield f"{host} 1 {parent} surplus".encode()
        yield f"other-host 1 {parent}".encode()
        yield f"{host} 1 wrong-parent".encode()
        for stamp in ("0", "-1", "inf", "nan", "not-a-time"):
            yield f"{host} {stamp} {parent}".encode()

    for bad in invalid_claims(old):
        # Exercise the independent semantic check with a matching hash.
        with monkeypatch.context() as m, _replace(old, bad), pytest.raises(ValueError):
            m.setattr(design, "V2_SIOUX_CLAIM_SHA256", dispatch.digest(bad))
            _init(c)
    assert not dispatch._transfer_path().exists()
    _init(c)
    _release_recovery(c)
    _recover_once(c, monkeypatch)
    new = c.dst / FIT / SIOUX / "000.claim"
    with _sealing(c):
        saved = new.rename(c.dst.parent / "withheld")
        with pytest.raises(ValueError):
            suite.finish_stage(c.dst, RECOVERY, 38759)
        saved.rename(new)
        for bad in invalid_claims(new):
            with _replace(new, bad), pytest.raises(ValueError):
                suite.finish_stage(c.dst, RECOVERY, 38759)
        assert not (c.dst / "stage1-fit.json").exists()
        assert suite.finish_stage(c.dst, RECOVERY, 38759)["recovered_keys"] == [f"{SIOUX}/000"]


def test_p1_08_last_input_failure_writes_nothing(frozen):
    c = frozen
    before = _tree(c.dst), _tree(c.ledger), _tree(dispatch.BUDGET_REGISTRY)
    assert design.stage_items(TRAIN)[-1] == (SIOUX, 59)
    assert design.V2_IMPORTED_FIT_GRAPHS[-1] == HARD
    for rel in (f"{TRAIN}/{SIOUX}/059.pkl", f"{FIT}/{HARD}/000.folds"):
        path = c.src / rel
        with _replace(path, path.read_bytes() + b"changed"), pytest.raises(ValueError):
            _init(c)
        assert (_tree(c.dst), _tree(c.ledger), _tree(dispatch.BUDGET_REGISTRY)) == before
    _init(c)
    assert c.voucher.read_bytes() == dispatch._transfer_path().read_bytes()
    assert len(suite._recovery_inputs(c.dst)[1]["items"]) == 600


def test_p1_08_copy_rechecks_the_exact_bytes(frozen, monkeypatch):
    c = frozen
    rel = Path(FIT) / HARD / "000.folds"
    commit = suite._commit_v2_import

    def changed_after_verification(src, dst, verified):
        with _replace(src / rel, b"changed during copy"):
            commit(src, dst, verified)

    with monkeypatch.context() as m, pytest.raises(ValueError, match="changed during import"):
        m.setattr(suite, "_commit_v2_import", changed_after_verification)
        _init(c)
    assert not (c.dst / rel).exists()
    assert not (c.dst / "v2_import_manifest.json").exists()
    assert not (c.dst / "stage1-train.json").exists()
    _init(c)
    assert (c.dst / rel).read_bytes() == (c.src / rel).read_bytes()


def test_recovery_identity_cap_and_slot_limits():
    assert tuple(design.stage_counts()) == design.STAGES
    assert design.GRAPHS.index(SIOUX) == 9 and design.V2_IMPORTED_FIT_GRAPHS[-1] == HARD
    assert design.dispatch_stage_count(RECOVERY) == 1
    assert design.stage_items(RECOVERY) == [("siouxfalls_hop_scaled", 0)]
    with pytest.raises(ValueError):
        design.stage_items(RECOVERY, micro=True)
    assert dispatch.allocation_plan(38739, 1, [[0, 1, 1]], stage=RECOVERY) == [[0, 1, 1, 18000]]
    assert dispatch.allocation_plan(100784, 1, [[0, 1, 1]], stage=RECOVERY) == [[0, 1, 1, 16]]
    for spent, total, w in ((38739, 1, 2), (38739, 2, 1), (100785, 1, 1), (100801, 1, 1)):
        with pytest.raises(ValueError):
            dispatch.allocation_plan(spent, total, [[0, total, w]], stage=RECOVERY)
    for stage, slots in ((CAL, 16), (SEAL, 4)):
        total = design.dispatch_stage_count(stage)
        assert dispatch.scheduler_slots(stage, 48, None) == slots
        with pytest.raises(ValueError):
            dispatch.allocation_plan(38739, total, [[0, total, slots + 1]], stage=stage)
    assert suite.target_gate(69000, 450)[2][HIGHS] == 96
    assert [suite.target_gate(69000, r, 16)[0] for r in (450, 550, 812)] == [48, 32, 0]


def _unit_release(c, stage):
    """An isolated, released stage for testing a later barrier independently."""
    total = design.dispatch_stage_count(stage)
    plan = dispatch._plan(dict(stage=stage, total=total, spent_sec=39000, n_target=48,
                               max_workers=None), [[0, total, 1]])
    directory = c.ledger / stage
    directory.mkdir()
    dispatch.save(directory / "admission.json", plan)
    dispatch.save(directory / "release.ok", dict(admission=dispatch.digest(dispatch.encode(plan)),
                                                  geometry=plan["geometry"], task_ids=["t777"]))


def _pins(c, stage):
    directory = c.ledger / stage
    return dict(stage=stage, ledger_root=c.ledger,
                admission_pin=dispatch.digest((directory / "admission.json").read_bytes()),
                release_ok_sha256=dispatch.digest((directory / "release.ok").read_bytes()))


@contextmanager
def _active_shard(c, stage=RECOVERY):
    directory = c.ledger / stage
    plan = json.loads((directory / "admission.json").read_bytes())
    _receipts(directory, plan, *plan["allocations"][0], None, "node001")
    with (directory / "start-0.json").open("r+b") as parent:
        fcntl.flock(parent, fcntl.LOCK_EX)
        pins = _pins(c, stage)
        yield pins["admission_pin"], pins["release_ok_sha256"], tuple(plan["geometry"][0])


@contextmanager
def _recovery_worker(c):
    with _active_shard(c) as (_, _, shard), suite.dispatcher_execution_context(
            c.dst, **_pins(c, RECOVERY), action="run_item", family=SIOUX, item_idx=0, shard=shard):
        yield


def _sealing(c, stage=RECOVERY, *, wall=20.):
    directory = c.ledger / stage
    path = directory / "observed-wall.json"
    if not path.exists():
        plan = json.loads((directory / "admission.json").read_bytes())
        _receipts(directory, plan, *plan["allocations"][0], wall, "node001")
        dispatch.save(path, {"0": dict(observed_wall_sec=wall, final=True, exit_code=0)})
    return suite.dispatcher_execution_context(c.dst, **_pins(c, stage), action="finish_stage")


def _recover_once(c, monkeypatch):
    def one_call(root, g, micro):
        assert (root, g, micro) == (c.dst, SIOUX, False)
        return _fit_product(g)

    train = Mock(side_effect=one_call)
    monkeypatch.setattr(suite, "_train", train)
    for g, i, micro in ((HARD, 0, False), (SIOUX, 1, False), (SIOUX, 0, True)):
        with _recovery_worker(c), pytest.raises(ValueError):
            suite.run_item(c.dst, RECOVERY, g, i, micro=micro)
    with _recovery_worker(c):
        info = suite.run_item(c.dst, RECOVERY, SIOUX, 0)
    assert info["stage"] == FIT and info["parent"] == suite._read_seal(c.dst, TRAIN)["sha256"]
    with _recovery_worker(c), pytest.raises(ValueError):
        suite.run_item(c.dst, RECOVERY, SIOUX, 0)
    train.assert_called_once_with(c.dst, SIOUX, False)


def test_new_failure_is_sticky(frozen, monkeypatch):
    c = frozen
    _init(c)
    _release_recovery(c)
    fail = Mock(side_effect=TimeoutError)
    monkeypatch.setattr(suite, "_train", fail)
    with _recovery_worker(c), pytest.raises(TimeoutError):
        suite.run_item(c.dst, RECOVERY, SIOUX, 0)
    with _recovery_worker(c), pytest.raises(ValueError):
        suite.run_item(c.dst, RECOVERY, SIOUX, 0)
    with _sealing(c, wall=18000.), pytest.raises(ValueError):
        suite.finish_stage(c.dst, RECOVERY, 56739)
    with pytest.raises(ValueError):
        _init(c)
    assert fail.call_count == 1 and (c.dst / FIT / SIOUX / "000.failure").is_file()


def test_logical_seal_rechecks_raw_bytes_and_replay_digest(frozen, monkeypatch):
    c = frozen
    _init(c)
    _release_recovery(c)
    _recover_once(c, monkeypatch)
    for g in (HARD, SIOUX):
        for ext in ("json", "pkl", "folds", "before_cal"):
            path = c.dst / FIT / g / f"000.{ext}" if ext != "before_cal" else c.dst / "before_cal" / f"{g}.json"
            data = path.read_bytes() + b" "
            if ext == "json" and g == SIOUX:
                info = json.loads(data)
                del info["artifacts"]
                data = suite._json(info)
            with _sealing(c), _replace(path, data), pytest.raises(ValueError):
                suite.finish_stage(c.dst, RECOVERY, 38759)
    path = c.dst / FIT / SIOUX / "001.json"
    path.touch()
    with _sealing(c), pytest.raises(ValueError):
        suite.finish_stage(c.dst, RECOVERY, 38759)
    path.unlink()
    assert not (c.dst / "stage1-fit.json").exists()
    with _sealing(c):
        suite.finish_stage(c.dst, RECOVERY, 38759)
    spy = Mock(wraps=pickle.loads)
    monkeypatch.setattr(pickle, "loads", spy)
    for ext in ("pkl", "folds"):
        path = c.dst / FIT / HARD / f"000.{ext}"
        data = path.read_bytes() + b"tampered"
        with _replace(path, data), pytest.raises(ValueError):
            suite.replay_training(c.dst, HARD)
        assert all(call.args[0] != data for call in spy.call_args_list)
    (c.dst / CAL).mkdir()
    with pytest.raises(ValueError):
        suite._stage1_only_replay(c.dst, SIOUX)


def _calibration_product(g, contribution):
    # Unit service means and one score produce 5 seconds before calibration,
    # plus another 9 seconds on graphs paired with SCIP.
    cv = dict(mean_return_by_arm=dict.fromkeys(suite.PAIRED, 1.))
    overhead = 14. if g in design.SCIP_GRAPHS else 5.
    return dict(policy=dict(train=dict(cv=cv)), scores=[1.], cal_sec=contribution - overhead,
                cs_cal_sec=0., cal_map_sec=1.)


def _stand_in_products(root, stage, n, forecast):
    """Publish tiny item records for the real barrier, with no calibration or target generation."""
    prev = suite._read_seal(root, design.STAGES[design.STAGES.index(stage) - 1])
    for g, i in design.stage_items(stage, n):
        path = suite._path(root, stage, g, i)
        blob = pickle.dumps(_calibration_product(g, forecast / 10.) if stage == SEAL else None)
        item = dict(parent=prev["sha256"], stage=stage, key=suite._key(g, i),
                    digest=_put(path.with_suffix(".pkl"), blob))
        if stage == SEAL:
            item["round_sec"] = forecast / 10.
        if stage in (SEAL, AGG):
            rel = f"decisions/{g}.json" if stage == SEAL else "report.json"
            with pytest.raises(ValueError):
                _put(path.with_suffix(".json"), suite._json(item))
                suite._item_metadata(path, prev, stage, g, i)
            item["artifacts"] = {rel: _put(root / rel, b"{}")}
        _put(path.with_suffix(".json"), suite._json(item))


@pytest.mark.parametrize("forecast,expected", [(200., 48), (1200., 32), (1800., 0)])
def test_full_solver_free_admission_and_settlement(frozen, monkeypatch, forecast, expected):
    c = frozen
    snapshot = _tree(c.parent)
    _init(c)
    previous, spent, n = dispatch.digest(c.voucher.read_bytes()), 38739, 48
    gate = Mock(wraps=suite.target_gate)
    monkeypatch.setattr(suite, "target_gate", gate)
    for stage, slots, total in zip(dispatch.RECOVERY_SEQUENCE, (1, 16, 4, 16, 16, 1),
                                   (1, 750, 10, 10 * expected, 4 * expected, 1), strict=True):
        inputs = dispatch._stage_inputs(stage, c.pin)
        assert inputs["prior"] == previous and inputs["spent_sec"] == spent and inputs["total"] == total
        assert dispatch.scheduler_slots(stage, n, inputs["max_workers"]) == slots
        parts = [[0, 1, 1]] if slots == 1 else [[0, 1, 1], [1, slots, slots - 1]]
        geometry = dispatch.scheduler_geometry(total, slots, parts)
        plan = dispatch.admit_stage(stage, c.pin, geometry)
        assert sum(w for _, _, w in plan["geometry"]) == slots
        admission = dispatch.digest(dispatch.encode(plan))
        release = dict(admission=admission, task_ids=[f"t{j}" for j in range(len(parts))], geometry=geometry)
        req = SimpleNamespace(stage=stage, release=c.pin, admission=admission, abort_submit=False,
                              observed_wall_sec={}, submission=release)
        with pytest.raises(ValueError, match="not released"):
            dispatch._check_release(req, plan)
        dispatch._record_submission(req)
        dispatch._check_release(req, plan)
        if stage == RECOVERY:
            _recover_once(c, monkeypatch)
            assert plan["allocations"] == [[0, 1, 1, 18000]]
        else:
            _stand_in_products(c.dst, stage, n, forecast)
        for a, b, w, cap in plan["allocations"]:
            _receipts(c.ledger / stage, plan, a, b, w, cap, 19.25, "node001")
            req.observed_wall_sec[str(a)] = dict(observed_wall_sec=4.5, exit_code=0, final=True)
            spent += 20 * w
        dispatch.finish(req)
        raw = (c.ledger / stage / "settlement.json").read_bytes()
        settlement = json.loads(raw)
        logical = FIT if stage == RECOVERY else stage
        seal = suite._read_seal(c.dst, logical)
        assert settlement["prior"] == previous and settlement["stage"] == stage
        assert settlement["release_ok_sha256"] == dispatch.digest((c.ledger / stage / "release.ok").read_bytes())
        assert settlement["seal"] == dispatch.digest((c.dst / f"{logical}.json").read_bytes())
        assert settlement["spent_sec"] == seal["spent_sec"] == spent <= 100800
        assert len(seal["items"]) == len(seal["telemetry"]) == (10 if stage == RECOVERY else total)
        previous = dispatch.digest(raw)
        if stage == CAL:
            # Even with the refreshed observation hash, a startup outside the
            # admitted partition prevents settlement from funding stage2-seal.
            path = c.ledger / CAL / "observed-wall.json"
            observations = json.loads(path.read_bytes())
            observations["unadmitted_failures"] = [dict(
                start=0, end=1, workers=1, observed_wall_sec=0.1, final=True,
                attested_final_wall_sec=0.1, exit_code=125, charged_sec=1)]
            forged = dispatch.encode(observations)
            changed = dict(settlement, observed_wall_sha256=dispatch.digest(forged))
            with (_replace(path, forged), _replace(c.ledger / CAL / "settlement.json", dispatch.encode(changed)),
                  pytest.raises(ValueError, match="unadmitted|over-budget")):
                dispatch._stage_inputs(SEAL, c.pin)
        if stage == RECOVERY:
            assert settlement["logical_stage"] == FIT and not (c.dst / f"{RECOVERY}.json").exists()
            assert seal["imported_keys"] == [f"{g}/000" for g in design.GRAPHS[:9]]
            assert seal["recovered_keys"] == [f"{SIOUX}/000"]
            assert set(seal["items"]) == {f"{g}/000" for g in design.GRAPHS}
            assert not (c.ledger / FIT).exists() and not (c.ledger / TRAIN).exists()
            for graph in design.GRAPHS:
                replay = suite._stage1_only_replay(c.dst, graph)
                assert replay["scenario_count"] == 24 and replay["later_stage_files"] == 0
            dispatch.finish(req)  # identical observation, no recomputation
            path = c.ledger / stage / "settlement.json"
            with _replace(path, dispatch.encode(dict(settlement, logical_stage=RECOVERY))), pytest.raises(ValueError):
                dispatch._stage_inputs(CAL, c.pin)
            with _replace(dispatch._transfer_path(), b"{}"), pytest.raises(ValueError):
                dispatch._stage_inputs(CAL, c.pin)
        if stage == SEAL:
            gate.assert_called_once_with(spent, forecast, max_pool_workers=16)
            assert seal["max_pool_workers"] == 16 and seal["round_sec"] == forecast
            assert seal["round_sec_by_graph"] == dict.fromkeys(design.GRAPHS, forecast / 10.)
            assert seal["remaining_budget_sec"] == 100800 - spent
            assert seal["projected_sec"] == {str(k): spent + 600 + 1.2 * k * forecast for k in (48, 32)}
            assert seal["gate_thresholds"]["16"]["max_projected_sec"] == 100800 - 33 * 15
            assert seal["n_target"] == expected
            if not expected:
                assert seal["max_workers"] == seal["target_budget_at_full_caps"] == {}
                with pytest.raises(ValueError, match="closed"):
                    dispatch._stage_inputs(HIGHS, c.pin)
                # P1-09. Re-sign both records to reopen the genuine 1,800-second gate.
                assert spent == 39159 and seal["round_sec_by_graph"] == dict.fromkeys(design.GRAPHS, 180.)
                forged = dict(seal, n_target=48, max_workers=design.target_workers(48, 16))
                del forged["sha256"]
                signed = _signed(forged)
                changed = dict(settlement, n_target=48, seal=dispatch.digest(signed))
                with (_replace(c.dst / f"{SEAL}.json", signed),
                      _replace(c.ledger / SEAL / "settlement.json", dispatch.encode(changed)),
                      pytest.raises(ValueError, match="target gate decision")):
                    dispatch.admit_stage(HIGHS, c.pin, [[0, 480, 16]])
                assert not (c.ledger / HIGHS).exists()
                _check_replaced_calibration_products(c, seal, settlement)
                break
            n = expected
            assert seal["max_workers"] == design.target_workers(n, 16)
            for later, budget in seal["target_budget_at_full_caps"].items():
                assert budget["net_sec"] == budget["cap_sec"] - 15
                assert budget["downstream_reserve_sec"] == design.downstream_reserve_sec(later, n, seal["max_workers"])
    assert _tree(c.parent) == snapshot


def _check_replaced_calibration_products(c, seal, settlement):
    """P1-09. Substitute two products and refresh everything except the saved item evidence."""
    spent = seal["spent_sec"]
    assert spent == 39159 and seal["n_target"] == 0 and seal["round_sec"] == 1800.
    forged = dict(seal, items=seal["items"].copy(), round_sec_by_graph=seal["round_sec_by_graph"].copy())
    del forged["sha256"]
    with ExitStack() as changes:
        for g in (HARD, SIOUX):
            path = c.dst / SEAL / g / "000.pkl"
            key = f"{g}/000"
            info = json.loads(path.with_suffix(".json").read_bytes())
            assert info["round_sec"] == 180. and suite.digest(info) == seal["telemetry"][key]
            product = pickle.dumps(_calibration_product(g, 20.))
            changes.enter_context(_replace(path, product))
            forged["items"][key] = dispatch.digest(product)
            forged["round_sec_by_graph"][g] = 20.
        forecast = sum(forged["round_sec_by_graph"].values())
        n, projection, caps = suite.target_gate(spent, forecast, max_pool_workers=16)
        assert forecast == 1480. and n == 32
        forged.update(n_target=n, projected_sec=projection, max_workers=caps, round_sec=forecast,
                      **suite._gate_telemetry(spent, n, caps))
        signed = _signed(forged)
        changed = dict(settlement, n_target=n, seal=dispatch.digest(signed))
        changes.enter_context(_replace(c.dst / f"{SEAL}.json", signed))
        changes.enter_context(_replace(c.ledger / SEAL / "settlement.json", dispatch.encode(changed)))
        with pytest.raises(ValueError, match="corrupt or stale item"):
            dispatch.admit_stage(HIGHS, c.pin, [[0, 320, 16]])
        assert not (c.ledger / HIGHS).exists()


def _calibration_gate(root):
    spent, forecast = 39159, 200.
    prev = dict(stage=CAL, n_target=48, spent_sec=39079, code=suite._code_hash(), micro=False)
    _put(root / f"{CAL}.json", _signed(prev))
    _stand_in_products(root, SEAL, 48, forecast)
    metadata = {f"{g}/000": json.loads((root / SEAL / g / "000.json").read_bytes()) for g in design.GRAPHS}
    items = {k: info["digest"] for k, info in metadata.items()}
    telemetry = {k: suite.digest(info) for k, info in metadata.items()}
    n, projection, caps = suite.target_gate(spent, forecast, max_pool_workers=16)
    record = dict(n_target=n)
    rounds = dict.fromkeys(design.GRAPHS, 20.)
    seal = dict(record, parent=suite.digest(prev), items=items, telemetry=telemetry,
                projected_sec=projection, max_workers=caps,
                round_sec=forecast, round_sec_by_graph=rounds, **suite._gate_telemetry(spent, n, caps))
    return seal, record, spent


def test_p1_09_successor_checks_calibration_bytes_and_every_gate_field(roots, monkeypatch):
    seal, record, spent = _calibration_gate(roots.dst)
    rounds, n = seal["round_sec_by_graph"], record["n_target"]
    dispatch._verify_target_gate(seal, record, spent)
    for change in (dict(round_sec_by_graph={**rounds, HARD: 19., SIOUX: 21.}),
                   dict(round_sec=199.), dict(projected_sec={}), dict(max_pool_workers=32),
                   dict(max_workers=design.target_workers(n, 8)), dict(gate_thresholds={}),
                   dict(remaining_budget_sec=1), dict(target_budget_at_full_caps={})):
        with pytest.raises(ValueError):
            dispatch._verify_target_gate(dict(seal, **change), record, spent)
    loads = Mock(wraps=pickle.loads)
    monkeypatch.setattr(pickle, "loads", loads)
    changed = pickle.dumps(_calibration_product(SIOUX, 21.))
    with _replace(roots.dst / SEAL / SIOUX / "000.pkl", changed), pytest.raises(ValueError, match="product changed"):
        dispatch._verify_target_gate(seal, record, spent)
    assert loads.call_count == 9 and all(call.args[0] != changed for call in loads.call_args_list)


def test_p1_09_successor_checks_metadata_parent_artifact_and_telemetry(roots):
    seal, record, spent = _calibration_gate(roots.dst)
    key = f"{SIOUX}/000"
    meta = roots.dst / SEAL / SIOUX / "000.json"
    info = json.loads(meta.read_bytes())
    for field, value in (("parent", "0" * 64), ("stage", CAL), ("key", f"{HARD}/000"),
                         ("artifacts", {}), ("round_sec", 21.)):
        changed = dict(info, **{field: value})
        forged = dict(seal, telemetry={**seal["telemetry"], key: suite.digest(changed)})
        with _replace(meta, suite._json(changed)), pytest.raises(ValueError):
            dispatch._verify_target_gate(forged, record, spent)
    with _replace(roots.dst / "decisions" / f"{SIOUX}.json", b"{} "), pytest.raises(ValueError, match="artifact"):
        dispatch._verify_target_gate(seal, record, spent)
    with _replace(meta, suite._json(dict(info, wall_sec=999.))), pytest.raises(ValueError, match="telemetry"):
        dispatch._verify_target_gate(seal, record, spent)
    for field in ("items", "telemetry"):
        changed = {**seal[field], key: "0" * 64}
        with pytest.raises(ValueError, match="item or telemetry"):
            dispatch._verify_target_gate(dict(seal, **{field: changed}), record, spent)


def test_dry_run_real_scheduler_rewrite_and_both_shells(monkeypatch):
    if not dispatch.SKILL.is_dir():
        pytest.skip("scheduleurm installation unavailable")
    monkeypatch.syspath_prepend(str(dispatch.SKILL))
    from scheduler_launch.command import inject_python_u
    cmd = [sys.executable, "-B", dispatch.__file__, "--dry-run"]
    data = json.loads(subprocess.check_output(cmd))
    assert data["route"] == "v2.1-Single" and data["vram"] == 0
    assert tuple(data["commands"]) == dispatch.RECOVERY_SEQUENCE
    for stage, slots in zip(dispatch.RECOVERY_SEQUENCE, (1, 16, 4, 16, 16, 1), strict=True):
        batch = data["commands"][stage]
        for argv in (batch, data["planners"][stage]):
            assert argv[argv.index("--items") + 1] == str(slots)
            assert argv[argv.index("--nodes") + 1] == ",".join(dispatch.NODES)
        assert batch[batch.index("--signature") + 1] == f"KG_op/BMP/or_upgrade_v2_1/{stage}/{{start}}-{{end}}"
        assert batch[batch.index("--description") + 1] == f"Paper 2 OR v2.1-Single {stage} {{start}}-{{end}}"
        assert "--no-auto-requeue" in batch
        template = batch[batch.index("--cmd-template") + 1]
        rewritten = inject_python_u(template)
        tokens = shlex.split(rewritten)
        assert tokens[2] == shlex.split(template)[2] and "-u" in tokens[7:]
        assert 'test -x "$clock_py"' in tokens[2] and "clock_py=" in tokens[2]
        for shell in (["/bin/sh"], ["/bin/bash", "--posix"]):
            for script in (template, rewritten, tokens[2]):
                subprocess.run([*shell, "-n", "-c", script], check=True)


def test_v2_mirror_cannot_release_child(tmp_path, monkeypatch):
    inputs = dict(stage=RECOVERY, release="pin", prior="voucher", spent_sec=38739,
                  n_target=48, total=1, max_workers=None)
    geometry = [[0, 1, 1]]
    plan = dispatch._plan(inputs, geometry)
    pin = dispatch.digest(dispatch.encode(plan))
    old = tmp_path / ".local/state/kg-op/or_upgrade_v2" / pin / "ledger" / RECOVERY / "release.ok"
    _put(old, b"v2")
    expected = tmp_path / ".local/state/kg-op/or_upgrade_v2_1" / pin / "ledger" / RECOVERY / "release.ok"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(dispatch, "LEDGER", tmp_path / "unmounted")
    proposal = dict(total_items=1, plan=[dict(start=0, end=1, workers=1)])
    replies = [dispatch.encode(obj) for obj in (inputs, proposal, plan)]
    monkeypatch.setattr(dispatch.subprocess, "check_output", Mock(side_effect=replies))

    def launch(cmd, **kwargs):
        assert not expected.exists() and old.read_bytes() == b"v2"
        if "submit-cpu-batch" in cmd:
            assert cmd[cmd.index("--wait-for-file-template") + 1] == str(expected)
            output = (json.dumps(proposal) + "\nsubmitted t42 cpu=1 ram=100MB vram=0MB\n"
                      "submitted 1 CPU batch shard(s) via one state-lock transaction")
            return subprocess.CompletedProcess(cmd, 0, stdout=output.encode())
        assert "--release-submit" in cmd[-1]

    monkeypatch.setattr(dispatch.subprocess, "run", launch)
    dispatch._submit(RECOVERY, "pin")
    assert json.loads(expected.read_bytes()) == dict(geometry=geometry, admission=pin, task_ids=["t42"])


def test_operator_and_internal_init_cli(frozen, monkeypatch, capsys):
    c = frozen
    path = c.parent.parent / "attestation.json"
    path.write_bytes(dispatch.encode(c.att))
    launch = Mock()
    monkeypatch.setattr(dispatch.subprocess, "run", launch)
    monkeypatch.setattr(dispatch, "release_archive", lambda: (b"archive", c.pin))
    monkeypatch.setattr(sys, "argv", ["dispatch", "--terminate-v2-and-import", "--attestation", str(path)])
    dispatch.main()
    launch.assert_called_once_with(dispatch.transport(dispatch.remote_command("--init-v2-1", c.pin)),
                                   input=path.read_bytes(), check=True)
    monkeypatch.setattr(dispatch, "ROOT", dispatch.CODE)
    monkeypatch.chdir(dispatch.CODE)
    monkeypatch.setattr(sys, "stdin", io.StringIO(path.read_text()))
    monkeypatch.setattr(sys, "argv", ["dispatch", "--init-v2-1", "--release", c.pin])
    dispatch.main()
    assert json.loads(capsys.readouterr().out)["remaining_budget_sec"] == 62061


@pytest.fixture
def serial_fit(monkeypatch, tmp_path):
    """Run the real serial Sioux training loop on deterministic, solver-free observations."""
    fd = suite.fd
    g = "siouxfalls_hop_scaled"
    clock = 0.
    fits, banks, services, grading, increments, summaries = [], [], [], [], [], []

    class Instance:
        arc_u, arc_v = [0], [1]

        def __init__(self, i):
            self.i = i

        @property
        def instance_id(self):
            # Charge the actual uniqueness check before the split generator.
            nonlocal clock
            clock += .0625
            return self.i

    class Outside(float):
        # Observe actual left-to-right additions, beginning with the first index fee.
        def __radd__(self, prior):
            increments.append(float(self))
            return Outside(float(prior) + float(self))

        def __add__(self, amount):
            increments.append(float(amount))
            return Outside(float(self) + float(amount))

    rows = [dict(inst=Instance(i), solver_seed=suite.seed_for(g, "train", i),
                 u_ref=100., ref_valid=True, wall_sec=1.) for i in range(60)]

    def fit(items, seed, micro):
        nonlocal clock
        assert micro is False
        fits.append((seed, [r["inst"].i for r in items]))
        clock += 7 if len(items) == 60 else 4
        return dict(retrieval_index_sec=2., retrieval_setup_sec=(
            2.25 if len(items) == 60 else Outside(.1)))

    def fit_cs(items, model, seed, micro):
        nonlocal clock
        assert items == rows and seed == 20360500 and micro is False
        clock += 11
        return SimpleNamespace(train_wall_sec=11.)

    def prepare(row, model):
        nonlocal clock
        clock += .125
        banks.append(row["inst"].i)
        return row

    def calibration(archive, arm, acquire):
        nonlocal clock
        assert len(archive) == 59
        clock += .25
        return dict(cutoff_idx=1, wall_sec=.25)

    def online(inst, arm, model, seed, cutoff_idx):
        nonlocal clock
        services.append((inst.i, arm, seed))
        clock += {"Cold": 1., "Retrieval": 2.}.get(arm, 3.)
        return dict(arm=arm, z_lp=90., fix_frac=.5, return_wall_sec=12.)

    def grade(run, row):
        nonlocal clock
        arm = run["arm"]
        grading.append((row["inst"].i, arm))
        clock += {"Cold": .25, "Retrieval": .5}.get(arm, .125)
        return dict(service_sec={"Cold": 9., "Retrieval": 8., "Grid": 3.,
                                 "UB-CRC-Grid": 3.}.get(arm, 1.))

    summarize = fd.summarize_voi

    def timed_summary(folds, n_cal, seed, outside_sec):
        nonlocal clock
        summaries.append((len(folds), n_cal, seed))
        result = summarize(folds, n_cal, seed, float(outside_sec))
        clock += 5
        return result

    timer = SimpleNamespace(perf_counter=lambda: clock, monotonic=lambda: clock)
    monkeypatch.setattr(fd, "time", timer)
    monkeypatch.setattr(suite, "time", timer)
    monkeypatch.setattr(suite, "_load", lambda root, stage, family, i: rows[i])
    monkeypatch.setattr(suite, "_recover", lambda row, *args: row)
    monkeypatch.setattr(fd, "fit_predictor", fit)
    monkeypatch.setattr(fd, "fit_cs", fit_cs)
    monkeypatch.setattr(fd, "calibration_row", prepare)
    monkeypatch.setattr(fd, "calibrate", calibration)
    monkeypatch.setattr(fd, "online_run", online)
    monkeypatch.setattr(fd, "grade_run", grade)
    monkeypatch.setattr(fd, "summarize_voi", timed_summary)
    fit_result = suite._train(tmp_path, g, False)
    return SimpleNamespace(result=fit_result, fits=fits, banks=banks, services=services,
                           grading=grading, increments=increments, summaries=summaries, clock=clock)


def test_sioux_random_stream_from_actual_cv(serial_fit):
    g = "siouxfalls_hop_scaled"
    assert [suite.seed_for(g, name) for name in ("cv", "eb", "cs")] == [20360300, 20360400, 20360500]
    folds = serial_fit.result["folds"]
    assert [f["fit_seed"] for f in folds] == [
        1399150981, 690899798, 298462818, 2000772970, 1575642529, 456869933]
    assert serial_fit.fits == [(f["fit_seed"], f["P"]) for f in folds] + [(20360400, list(range(60)))]
    assert serial_fit.banks == [i for f in folds for i in f["A"]]
    arms = ("Cold", "Retrieval", "Grid", "Screened-Whole", "UB-CRC-Grid", "UB-CRC-Probed")
    perm = np.random.default_rng(20360300).permutation(60)
    trace, held_out, services = [], [], []
    n_draws = 0
    for f, fold in enumerate(folds):
        v, a, p = fold["V"], fold["A"], fold["P"]
        assert fold["fold"] == f and (len(v), len(a), len(p)) == (10, 20, 30)
        assert v + a + p == np.roll(perm, -10 * f).tolist()
        assert sorted(v + a + p) == list(range(60))
        assert [job["v"] for job in fold["jobs"]] == v
        held_out.extend(v)
        trace.extend([f, fold["fit_seed"], *v, *a, *p])
        for job in fold["jobs"]:
            i, draws = job["v"], job["draws"]
            assert len(draws) == 59 and set(draws) <= set(a) and len(set(draws)) < 59
            assert set(job["runs"]) == set(arms)
            n_draws += len(draws)
            trace.extend([i, *draws, *(arms.index(arm) for arm in job["runs"])])
            services.extend((i, arm, 20360000 + i) for arm in job["runs"])
    assert sorted(held_out) == list(range(60)) and n_draws == 3540
    assert serial_fit.services == services and len(services) == 360
    assert serial_fit.grading == [(i, arm) for i in held_out for arm in arms]
    assert len(trace) == 4332
    assert sha256(np.asarray(trace, dtype="<i8").tobytes()).hexdigest() == (
        "4330d4d93782ae1059eed5956382f57dad0dc957715361597847d226563d587b")


def test_serial_clock_and_all_scenario_bills(serial_fit):
    train = serial_fit.result["train"]
    cv = train["cv"]
    # Shared validation, six fits and A banks, 60 sets of four schedules, six
    # arm calls and six grades, then the single shared summary.
    simulation = 60 * .0625 + 6 * (4 + 20 * .125) + 60 * (4 * .25 + 15 + 1.25) + 5
    assert serial_fit.summaries == [(6, 59, 20360300)]
    assert cv["oof_sim_wall_sec"] == simulation
    assert serial_fit.clock == simulation + 7 + 11
    assert (train["fit_sec"], train["eb_fit_sec"], train["cs_fit_sec"]) == (7., 5., 11.)
    expected = []
    for fold in serial_fit.result["folds"]:
        expected.append(.1)
        for job in fold["jobs"]:
            expected.extend(1. if arm == "Cold" else 2. for arm in job["runs"]
                            if arm in ("Cold", "Retrieval"))
            expected.extend([.25, .5])
    assert len(expected) == 246 and serial_fit.increments == expected
    outside = 0.
    for amount in expected:
        outside += amount
    assert 0 <= cv["oof_outside_wall_sec"] == outside <= simulation
    assert outside != 6 * (10 * 3.75 + .1)  # fold regrouping changes the binary64 result
    assert (cv["mean_return_wall_sec"], cv["est_cold_sec"], cv["est_retrieval_sec"]) == (12., 9., 8.)

    policy = suite.selector_seal(train, dict(pinned=0))
    scores = {a: dict(service_sec=1., ambiguity_as_good=1.) for a in suite.ARMS}
    cal = dict(policy=policy, cal_sec=59., cal_map_sec=3., cal_load_sec=2., cs_cal_sec=4.,
               plans={arm: dict(wall_sec=1.) for arm in suite.ARMS})
    bills = suite._economics(cal, scores, 2.)
    for key, _, _, owner in suite._settings():
        initial = 60. if owner == "none" else 0.
        assert bills[key]["setup_increments"] == [
            initial + (7. + simulation), (0. if owner == "train_and_cal" else 59.) + 4., 1., 2.]
        assert bills[key]["outside_fee"] == initial + 2.25 + outside
    graph = dict(economics=bills, binary_marginal=scores, ub_crc_expected=scores)
    audit = suite._expense_reconciliation(graph)
    assert len(audit) == 24
    assert all(r["setup_residual"] == r["policy_total_residual"] == 0. for r in audit.values())
    bills["binary_marginal/200/train_only"]["setup_increments"][0] += 7.
    with pytest.raises(ValueError, match="expense reconciliation"):
        suite._expense_reconciliation(graph)


@pytest.mark.parametrize("elapsed", [.999, 1., 1.001, 29.999, 30., math.nextafter(30., math.inf)])
def test_probe_and_delivery_absolute_clock_boundaries(monkeypatch, elapsed):
    from src.benchmarks.optionc_loose_lp_families import MCNFInstance

    fd, sb = suite.fd, suite.sb
    inst = MCNFInstance("clock", 999000, 2, 1, 1, np.array([0]), np.array([1]),
                        np.array([98.]), np.array([1.]), np.array([2.]), np.array([0]),
                        np.array([1]), np.array([1.]), 100.)
    now = 0.

    def deliver(*args):
        nonlocal now
        now = elapsed
        return args[-1].finish("Optimal", 99., 99., col_values=[1, 1, 0])

    monkeypatch.setattr(fd, "time", SimpleNamespace(monotonic=lambda: now, perf_counter=lambda: now))
    monkeypatch.setattr(sb, "monotonic", lambda: now)
    monkeypatch.setattr(sb, "_highs", deliver)
    # A fixed full mask isolates the clock even in the SCIP environment without Torch.
    monkeypatch.setattr(fd, "_mask", lambda p, j: (np.zeros(1), np.ones(1), 0))
    ref = dict(inst=inst, instance_id=inst.instance_id, instance_sha256=sb.instance_sha256(inst),
               solver_seed=inst.seed, l_ref=99., u_ref=99., ref_valid=True)
    if elapsed < 2.:
        reply = fd.probe_row(dict(ref, p_arc=np.array([.5])), 0)
        assert reply["primal_verified"] is (elapsed <= 1.)
        assert reply["overdue"] is (elapsed > 1.)
        archive = [dict(ref, idx_wit=1)] * 19
        plan = fd.calibrate(archive, "Screened-Whole", lambda i, j: reply)
        assert plan["cutoff_idx"] == (0 if elapsed <= 1. else 1)
        assert plan["probe_wall_sec"] == math.fsum([elapsed] * plan["probe_count"])
    else:
        run = fd.online_run(inst, "Cold", None, inst.seed)
        suite._audit_run(inst, run)
        assert run["first_delivery"]["issued"] is (elapsed <= 30.)
        score = fd.grade_run(run, ref)
        assert score["grade"] == ("GOOD" if elapsed <= 30. else "UNCERTIFIED")
        assert score["service_sec"] == min(elapsed, 30.)


def test_gate_recomputes_all_graphs_before_release(roots, monkeypatch):
    """P1-07. A forged graph contribution once reopened this closed gate at 48."""
    root = roots.dst
    prev = dict(stage=CAL, n_target=48, spent_sec=39000, code=suite._code_hash(), micro=False)
    _put(root / f"{CAL}.json", _signed(prev))
    monkeypatch.setattr(suite, "_barrier", lambda *args: suite._read_seal(root, CAL))
    _stand_in_products(root, SEAL, 48, 1800.)
    gate = Mock(wraps=suite.target_gate)
    monkeypatch.setattr(suite, "target_gate", gate)
    meta = root / SEAL / SIOUX / "000.json"
    info = json.loads(meta.read_bytes())
    _unit_release(roots, SEAL)
    with _sealing(roots, SEAL, wall=500.):
        for value in (-600., 0., math.nan, math.inf, math.nextafter(180., 0.), None, True):
            forged = json.dumps(dict(info, round_sec=value)).encode()
            with _replace(meta, forged), pytest.raises(ValueError, match="round_sec"):
                suite.finish_stage(root, SEAL, 39500)
            assert not (root / f"{SEAL}.json").exists()
        gate.assert_not_called()
        seal = suite.finish_stage(root, SEAL, 39500)
    gate.assert_called_once_with(39500, 1800., max_pool_workers=16)
    assert seal["n_target"] == 0 and seal["round_sec_by_graph"] == dict.fromkeys(design.GRAPHS, 180.)


def test_gate_rejects_nonpositive_or_nonfinite_product_and_checks_digest_first(tmp_path, monkeypatch):
    path = tmp_path / "000.pkl"
    for value in (-1., 0., math.inf, math.nan):
        pin = _put(path, pickle.dumps(_calibration_product(HARD, value)))
        with pytest.raises(ValueError, match="round_sec"):
            suite._verified_round(path, dict(digest=pin, round_sec=value), HARD)
    loads = Mock(wraps=pickle.loads)
    monkeypatch.setattr(pickle, "loads", loads)
    path.write_bytes(pickle.dumps(_calibration_product(HARD, 180.)))
    with pytest.raises(ValueError, match="product changed"):
        suite._verified_round(path, dict(digest=pin, round_sec=180.), HARD)
    loads.assert_not_called()


@pytest.mark.parametrize("stage,slots", [(CAL, 16), (SEAL, 4), (HIGHS, 12), (SCIP, 12)])
def test_admission_and_dry_run_require_registered_slot_boundaries(stage, slots, monkeypatch, capsys):
    """P2-01. Total workers can fit while one shard requests too many slots."""
    total = design.stage_counts(32)[stage]
    boundary = total // slots
    inputs = dict(stage=stage, total=total, n_target=32, spent_sec=38739,
                  max_workers=design.target_workers(32, 12))
    argv = ["dispatch", "--dry-run", "--stage", stage, "--n-target", "32",
            "--max-pool-workers", "12", "--geometry"]
    valid = [[0, boundary, 1], [boundary, total, 1]]
    assert dispatch._plan(inputs, valid)["geometry"] == valid
    monkeypatch.setattr(sys, "argv", [*argv, json.dumps(valid)])
    dispatch.main()
    assert json.loads(capsys.readouterr().out)["counts"][stage] == dict(items=total, slots=slots)
    for invalid in ([[0, 1, 1], [1, total, 1]], [[0, boundary, 2], [boundary, total, 1]]):
        with pytest.raises(ValueError, match="worker cap"):
            dispatch._plan(inputs, invalid)
        monkeypatch.setattr(sys, "argv", [*argv, json.dumps(invalid)])
        with pytest.raises(ValueError, match="worker cap"):
            dispatch.main()


@pytest.mark.parametrize("stage,ceiling,reserve", [
    (RECOVERY, 1, 0), (CAL, 16, 0), (SEAL, 4, 0), (HIGHS, 12, 208), (SCIP, 12, 16), (AGG, 1, 0)])
def test_admission_pins_actual_shard_reconciliation(roots, monkeypatch, stage, ceiling, reserve):
    """P2-02. A smaller pool must still use the original downstream reserve."""
    total = design.dispatch_stage_count(stage, 32)
    inputs = dict(stage=stage, release=roots.pin, prior="prior", total=total, n_target=32,
                  spent_sec=40000, max_workers=design.target_workers(32, 12) if stage in design.STAGES[4:] else None)
    monkeypatch.setattr(dispatch, "_stage_inputs_locked", lambda *args: inputs)
    parts = [[0, 1, 1]] if ceiling == 1 else [[0, 1, 1], [1, ceiling, 2]]
    geometry = dispatch.scheduler_geometry(total, ceiling, parts)
    plan = dispatch.admit_stage(stage, roots.pin, geometry)
    path = roots.ledger / stage / "admission.json"
    raw = path.read_bytes()
    assert raw == dispatch.encode(plan)
    assert plan["reconciliation"] == dict(
        stage=stage, spent_sec=40000, remaining_before_sec=60800, downstream_reserve_sec=reserve,
        sealed_max_workers=ceiling, admitted_total_workers=1 if ceiling == 1 else 3,
        shards=[dict(start=a, end=b, workers=w, cap_sec=cap, net_worker_sec=cap - 15, reservation_sec=w * cap)
                for a, b, w, cap in plan["allocations"]])
    req = SimpleNamespace(stage=stage, release=roots.pin, admission=dispatch.digest(raw))
    assert dispatch.check_admission(req) == plan
    plan["reconciliation"]["shards"][0]["net_worker_sec"] += 1
    req.admission = _put(path, dispatch.encode(plan))
    assert req.admission != dispatch.digest(raw)
    with pytest.raises(ValueError, match="admission mismatch"):
        dispatch.check_admission(req)


def _release_recovery(c):
    plan = dispatch.admit_stage(RECOVERY, c.pin, [[0, 1, 1]])
    admission = dispatch.digest(dispatch.encode(plan))
    req = SimpleNamespace(stage=RECOVERY, release=c.pin, admission=admission, abort_submit=False,
                          observed_wall_sec={"0": dict(observed_wall_sec=101.25, exit_code=0, final=True)},
                          submission=dict(admission=admission, task_ids=["t777"], geometry=plan["geometry"]))
    dispatch._record_submission(req)
    return plan, req


def _admit_recovery(c, monkeypatch):
    """One admitted, released and reaped child shard, awaiting physical settlement."""
    _init(c)
    plan, req = _release_recovery(c)
    _recover_once(c, monkeypatch)
    _receipts(c.ledger / RECOVERY, plan, *plan["allocations"][0], 91.25, "node001")
    return req


def test_p1_rel_01_unsorted_submission_keeps_ids_with_their_ranges(tmp_path, monkeypatch):
    inputs = dict(stage=CAL, release="pin", prior="prior", spent_sec=38841,
                  n_target=48, total=750, max_workers=None)
    proposal = dict(total_items=16, plan=[dict(start=4, end=16, workers=3),
                                          dict(start=0, end=4, workers=2)])
    output = (json.dumps(proposal) + "\nsubmitted t777 cpu=3\nsubmitted t778 cpu=2\n"
              "submitted 2 CPU batch shard(s) via one state-lock transaction")
    geometry, ids = [[0, 187, 2], [187, 750, 3]], ["t778", "t777"]
    assert dispatch._submission_geometry(output, 750, 16, ["t777", "t778"]) == (geometry, ids)
    plan = dispatch._plan(inputs, geometry)
    pin = dispatch.digest(dispatch.encode(plan))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(dispatch, "LEDGER", tmp_path / "unmounted")
    replies = [dispatch.encode(obj) for obj in (inputs, proposal, plan)]
    monkeypatch.setattr(dispatch.subprocess, "check_output", Mock(side_effect=replies))
    submit = Mock(side_effect=[subprocess.CompletedProcess([], 0, stdout=output.encode()), None])
    monkeypatch.setattr(dispatch.subprocess, "run", submit)
    dispatch._submit(CAL, "pin")
    command = shlex.split(submit.call_args.args[0][-1])
    assert "--release-submit" in command
    record = json.loads(command[command.index("--submission") + 1])
    assert record == dict(admission=pin, geometry=geometry, task_ids=ids)
    assert dispatch._release_task_map(record, plan) == {0: "t778", 187: "t777"}
    with pytest.raises(ValueError, match="invalid batch release"):
        dispatch._release_task_map(dict(record, task_ids=["t777", "t777"]), plan)


@pytest.fixture
def shard_startup(roots, monkeypatch):
    """Exercise the second shard with real admission and release reads, without launching workers."""
    c = roots
    inputs = dict(stage=SEAL, release=c.pin, prior="prior", spent_sec=39000,
                  n_target=48, total=10, max_workers=None)
    monkeypatch.setattr(dispatch, "_stage_inputs_locked", lambda *args: inputs)
    plan = dispatch.admit_stage(SEAL, c.pin, [[0, 5, 1], [5, 10, 2]])
    pin = dispatch.digest(dispatch.encode(plan))
    directory = c.ledger / SEAL
    dispatch.save(directory / "release.ok", dict(admission=pin, geometry=plan["geometry"],
                                                  task_ids=["t777", "t778"]))
    for key in dispatch.THREADS:
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("SCHEDULEURM_CPU_SHARD_START", "2")
    monkeypatch.setenv("SCHEDULEURM_CPU_SHARD_END", "4")
    monkeypatch.setenv("SCHEDULEURM_CPU_WORKERS", "2")
    monkeypatch.setenv("SCHEDULEURM_TASK_ID", "t778")
    monkeypatch.setattr(dispatch.socket, "gethostname", lambda: "node001")
    monkeypatch.setattr(dispatch, "verify_release", lambda pin: dispatch._verify_archive(dispatch.CODE, pin))
    monkeypatch.setattr(dispatch, "_allocation_began", lambda began: began)
    monkeypatch.setattr(dispatch.signal, "signal", Mock())
    for name in ("_arm_parent_deadline", "_arm_child", "_hold_until_exit", "_run_guarded", "run_pool"):
        monkeypatch.setattr(dispatch, name, Mock())
    args = SimpleNamespace(stage=SEAL, admission=pin, release=c.pin, start=5, end=10, workers=2,
                           allocation_plan=plan["allocations"], pool=False)
    return directory, args


@pytest.mark.parametrize("runtime_id", [None, "t777"])
def test_p1_rel_01_wrong_or_missing_runtime_task_cannot_start(shard_startup, monkeypatch, runtime_id):
    directory, args = shard_startup
    if runtime_id is None:
        monkeypatch.delenv("SCHEDULEURM_TASK_ID")
    else:
        monkeypatch.setenv("SCHEDULEURM_TASK_ID", runtime_id)
    with pytest.raises(ValueError, match="^task identity mismatch$"):
        dispatch.shard(args, dispatch.time.monotonic())
    assert not (directory / "start-5.json").exists() and not list(directory.glob("claim-*"))
    failure = json.loads((directory / "failed-start-5.json").read_bytes())
    assert failure["charged_sec"] == 2 * args.allocation_plan[1][3]
    dispatch._run_guarded.assert_not_called()


def test_p1_rel_01_parent_pool_and_all_three_receipts_share_identity(shard_startup):
    directory, args = shard_startup
    release, start = directory / "release.ok", directory / "start-5.json"
    raw = release.read_bytes()
    child = SimpleNamespace(**dict(vars(args), pool=True, expected_ppid=1, expected_pgid=1,
                                   shard_began=0., child_deadline_sec=10))

    def guarded(cmd, began, row):
        with _replace(release, raw + b" "), pytest.raises(ValueError, match="release"):
            dispatch.shard(child, began)
        initial = json.loads(start.read_bytes())
        with (_replace(start, dispatch.encode(dict(initial, task_id="t777"))),
              pytest.raises(ValueError, match="task identity")):
            dispatch.shard(child, began)
        dispatch.run_pool.assert_not_called()
        dispatch.shard(child, began)
        dispatch.run_pool.assert_called_once()
        row["success"] = True

    dispatch._run_guarded.side_effect = guarded
    dispatch.shard(args, dispatch.time.monotonic())
    for kind in ("start", "done", "settled"):
        receipt = json.loads((directory / f"{kind}-5.json").read_bytes())
        assert receipt["release_ok_sha256"] == dispatch.digest(raw)
        assert receipt["task_id"] == "t778"


def test_p1_rel_01_item_entry_and_revalidation_check_startup_identity(roots):
    c = roots
    _unit_release(c, RECOVERY)
    release = c.ledger / RECOVERY / "release.ok"
    start = release.with_name("start-0.json")
    with _active_shard(c) as (_, _, shard):
        worker = dict(action="run_item", family=SIOUX, item_idx=0, shard=shard)
        original = _pins(c, RECOVERY)
        initial = json.loads(start.read_bytes())
        for path, changed in ((release, release.read_bytes() + b" "),
                              (start, dispatch.encode(dict(initial, task_id="t778")))):
            with _replace(path, changed), pytest.raises(ValueError, match="release|task identity"):
                with suite.dispatcher_execution_context(c.dst, **_pins(c, RECOVERY), **worker):
                    pytest.fail("authorized a different startup identity")
            with suite.dispatcher_execution_context(c.dst, **original, **worker), _replace(path, changed):
                with pytest.raises(ValueError, match="release|task identity"):
                    suite.run_item(c.dst, RECOVERY, SIOUX, 0)
    assert not (c.dst / FIT / SIOUX / "000.claim").exists()


def test_p0_01_formal_cli_and_unauthorized_calls_blocked(frozen, monkeypatch):
    c = frozen
    _init(c)
    snapshot = _tree(c.parent)
    compute = Mock(return_value=_fit_product(SIOUX))
    monkeypatch.setattr(suite, "_train", compute)
    smoke = Mock()
    monkeypatch.setattr(suite, "micro_smoke", smoke)
    for options in ([RECOVERY, "--root", str(c.dst)], [CAL, "--family", SIOUX],
                    ["--stage", RECOVERY], ["--item", "0"], ["--finish", CAL]):
        monkeypatch.setattr(sys, "argv", ["suite", *options])
        with pytest.raises(SystemExit) as rejected:
            suite.main()
        assert rejected.value.code == 2
    smoke.assert_not_called()
    monkeypatch.setattr(sys, "argv", ["suite", "--micro-smoke"])
    suite.main()
    smoke.assert_called_once_with()
    for root in (c.dst, c.parent, c.src):
        with pytest.raises(ValueError, match="dispatcher"):
            suite.run_item(root, RECOVERY, SIOUX, 0)
        with pytest.raises(ValueError, match="dispatcher"):
            suite.finish_stage(root, RECOVERY, 38841)
    with pytest.raises(TypeError), suite.dispatcher_execution_context(c.dst):
        pytest.fail("accepted only a root")
    _release_recovery(c)
    credentials = dict(_pins(c, RECOVERY), action="run_item", family=SIOUX, item_idx=0,
                       shard=(0, 1, 1))
    for root in (c.parent, c.src, c.dst.parent / "elsewhere"):
        with pytest.raises(ValueError, match="child output"), suite.dispatcher_execution_context(root, **credentials):
            pytest.fail("accepted an unauthorized output root")
        with _recovery_worker(c), pytest.raises(ValueError, match="dispatcher"):
            suite.run_item(root, RECOVERY, SIOUX, 0)
    with _active_shard(c) as pins, monkeypatch.context() as m, pytest.raises(ValueError, match="child output"):
        m.setattr(dispatch, "OUT", c.src)
        dispatch._run_item(RECOVERY, SIOUX, 0, *pins)
    compute.assert_not_called()
    assert _tree(c.parent) == snapshot
    with pytest.raises(ValueError, match="inactive"):
        dispatch._run_item(RECOVERY, SIOUX, 0, *pins)
    with _active_shard(c) as pins:
        dispatch._run_item(RECOVERY, SIOUX, 0, *pins)
    compute.assert_called_once_with(c.dst, SIOUX, False)
    with pytest.raises(ValueError, match="dispatcher"):
        suite.finish_stage(c.dst, RECOVERY, 38841)


def test_p0_01_absent_or_unreleased_admission_cannot_authorize_formal_calls(frozen, monkeypatch):
    c = frozen
    _init(c)
    compute = Mock()
    monkeypatch.setattr(suite, "_train", compute)
    plan = dispatch.admission(RECOVERY, c.pin, [[0, 1, 1]])
    pin = dispatch.digest(dispatch.encode(plan))
    release = dict(admission=pin, geometry=plan["geometry"], task_ids=["t777"])
    auth = dict(stage=RECOVERY, ledger_root=c.ledger, admission_pin=pin,
                release_ok_sha256=dispatch.digest(dispatch.encode(release)))
    worker = dict(action="run_item", family=SIOUX, item_idx=0, shard=(0, 1, 1))
    directory = c.ledger / RECOVERY
    for error in ("admission", "not released"):
        with pytest.raises(ValueError, match=error), suite.dispatcher_execution_context(c.dst, **auth, **worker):
            suite.run_item(c.dst, RECOVERY, SIOUX, 0)
        with pytest.raises(ValueError, match=error), suite.dispatcher_execution_context(
                c.dst, **auth, action="finish_stage"):
            suite.finish_stage(c.dst, RECOVERY, 38841)
        if not directory.exists():
            dispatch.admit_stage(RECOVERY, c.pin, plan["geometry"])
    dispatch.save(directory / "release.ok", release)
    with _active_shard(c):
        for key, value in (("admission_pin", "0" * 64), ("release_ok_sha256", "0" * 64),
                           ("ledger_root", c.parent / "ledger"), ("action", "other"),
                           ("family", HARD), ("item_idx", 1), ("shard", (0, 1, 2))):
            bad = {**auth, **worker, key: value}
            with pytest.raises(ValueError), suite.dispatcher_execution_context(c.dst, **bad):
                pytest.fail("accepted invalid dispatcher credentials")
        with suite.dispatcher_execution_context(c.dst, **auth, **worker):
            with pytest.raises(ValueError, match="dispatcher"):
                suite.finish_stage(c.dst, RECOVERY, 38841)
            with pytest.raises(ValueError, match="dispatcher"):
                suite.run_item(c.dst, CAL, SIOUX, 0)
    compute.assert_not_called()
    assert not (c.dst / FIT / SIOUX).exists() and not (c.dst / "stage1-fit.json").exists()


def test_p0_01_shard_and_complete_final_observations(roots):
    c = roots
    plan = dispatch._plan(dict(stage=SEAL, total=10, n_target=48, spent_sec=39000,
                               max_workers=None), [[0, 5, 1], [5, 10, 1]])
    directory = c.ledger / SEAL
    directory.mkdir()
    dispatch.save(directory / "admission.json", plan)
    dispatch.save(directory / "release.ok", dict(admission=dispatch.digest(dispatch.encode(plan)),
                                                  geometry=plan["geometry"], task_ids=["t1", "t2"]))
    auth = _pins(c, SEAL)
    with _active_shard(c, SEAL) as pins, pytest.raises(ValueError, match="outside authorized"):
        dispatch._run_item(SEAL, SIOUX, 0, *pins)
    success = dict(observed_wall_sec=20., final=True, exit_code=0)
    for report in (None, {}, {"0": success}, {"0": success, "5": dict(success, final=False)},
                   {"0": success, "5": dict(success, exit_code=137)}):
        if report is not None:
            _put(directory / "observed-wall.json", dispatch.encode(report))
        with pytest.raises(ValueError, match="observations"), suite.dispatcher_execution_context(
                c.dst, **auth, action="finish_stage"):
            pytest.fail("accepted unfinished shard")
    _put(directory / "observed-wall.json", dispatch.encode({"0": success, "5": success}))
    for allocation in plan["allocations"]:
        _receipts(directory, plan, *allocation, 20., "node001")
    with suite.dispatcher_execution_context(c.dst, **auth, action="finish_stage"):
        with pytest.raises(ValueError, match="dispatcher"):
            suite.run_item(c.dst, SEAL, SIOUX, 0)


@pytest.mark.parametrize("release_at", ["before_call", "before_compute", "before_metadata_link"])
def test_p0_01_entered_context_cannot_outlive_supervisor(frozen, monkeypatch, release_at):
    c = frozen
    _init(c)
    _release_recovery(c)
    fit = Mock(return_value=_fit_product(SIOUX))
    monkeypatch.setattr(suite, "_train", fit)
    item = c.dst / FIT / SIOUX / "000"
    with ExitStack() as supervisor:
        _, _, shard = supervisor.enter_context(_active_shard(c))
        with suite.dispatcher_execution_context(
                c.dst, **_pins(c, RECOVERY), action="run_item", family=SIOUX, item_idx=0, shard=shard):
            if release_at == "before_call":
                supervisor.close()
            elif release_at == "before_compute":
                audit = suite._recovery_inventory

                def release_after_audit(*args, **kwargs):
                    audit(*args, **kwargs)
                    supervisor.close()

                monkeypatch.setattr(suite, "_recovery_inventory", release_after_audit)
            else:
                # Lose the lock while flushing the final metadata, after writing the model.
                def release_during_flush(fd):
                    if item.with_suffix(".pkl").exists():
                        supervisor.close()

                monkeypatch.setattr(suite.os, "fsync", release_during_flush)
            with pytest.raises(ValueError, match="inactive dispatcher allocation"):
                suite.run_item(c.dst, RECOVERY, SIOUX, 0)
    assert not item.with_suffix(".json").exists()
    if release_at == "before_metadata_link":
        fit.assert_called_once_with(c.dst, SIOUX, False)
        assert item.with_suffix(".failure").is_file()
    else:
        fit.assert_not_called()
        assert not item.with_suffix(".pkl").exists()
    if release_at == "before_call":
        assert not item.with_suffix(".claim").exists()


def test_p0_01_calibrate_decision_flush_cannot_outlive_supervisor(frozen, monkeypatch):
    c = frozen
    req = _admit_recovery(c, monkeypatch)
    dispatch.finish(req)
    cal_plan = dispatch.admit_stage(CAL, c.pin, dispatch.scheduler_geometry(750, 16, [[0, 16, 16]]))
    cal_adm = dispatch.digest(dispatch.encode(cal_plan))
    cal_req = SimpleNamespace(
        stage=CAL, release=c.pin, admission=cal_adm, abort_submit=False,
        submission=dict(admission=cal_adm, task_ids=["t800"], geometry=cal_plan["geometry"]),
        observed_wall_sec={"0": dict(observed_wall_sec=10., exit_code=0, final=True)},
    )
    dispatch._record_submission(cal_req)
    _stand_in_products(c.dst, CAL, 48, 200.)
    _receipts(c.ledger / CAL, cal_plan, *cal_plan["allocations"][0], 19.25, "node001")
    dispatch.finish(cal_req)
    seal_plan = dispatch.admit_stage(SEAL, c.pin, dispatch.scheduler_geometry(10, 4, [[0, 4, 4]]))
    seal_adm = dispatch.digest(dispatch.encode(seal_plan))
    dispatch._record_submission(SimpleNamespace(
        stage=SEAL, release=c.pin, admission=seal_adm, abort_submit=False,
        submission=dict(admission=seal_adm, task_ids=["t801"], geometry=seal_plan["geometry"]),
    ))
    g = design.GRAPHS[0]
    calls = []
    probe = Mock(side_effect=AssertionError("probe ran after expired decision flush"))

    def fake_calibrate(rows, order, acquire=None):
        calls.append(order)
        if order in ("Grid", "UB-CRC-Grid"):
            return dict(n_pinned=1, cutoff_idx=2, wall_sec=0.1)
        raise AssertionError(f"probed schedule {order} ran after expired decision flush")

    monkeypatch.setattr(suite, "_recover", lambda row, *args: dict(row or {}, cs_score=0., wall_sec=1.,
                                                                   map_sec=0.1, load_sec=0.1,
                                                                   cs_run=dict(return_wall_sec=0.1, ticks=[])))
    monkeypatch.setattr(suite.fd, "calibrate", fake_calibrate)
    monkeypatch.setattr(suite.fd, "probe_row", probe)
    decision_path = c.dst / "decisions" / f"{g}.json"
    item = c.dst / SEAL / g / "000"
    real_fsync = suite.os.fsync
    released = False

    with ExitStack() as supervisor:
        _, _, shard = supervisor.enter_context(_active_shard(c, SEAL))

        def release_during_decision_flush(fd):
            nonlocal released
            real_fsync(fd)
            if not released and len(calls) == 2:
                released = True
                supervisor.close()

        monkeypatch.setattr(suite.os, "fsync", release_during_decision_flush)
        with suite.dispatcher_execution_context(
                c.dst, **_pins(c, SEAL), action="run_item", family=g, item_idx=0, shard=shard):
            with pytest.raises(ValueError, match="inactive dispatcher allocation"):
                suite.run_item(c.dst, SEAL, g, 0)
    assert released
    assert calls == ["Grid", "UB-CRC-Grid"]
    probe.assert_not_called()
    assert not decision_path.exists()
    assert not item.with_suffix(".pkl").exists() and not item.with_suffix(".json").exists()
    assert item.with_suffix(".failure").is_file()


def test_p0_01_direct_seal_must_match_dispatcher_and_live_ledger(frozen, monkeypatch):
    c = frozen
    req = _admit_recovery(c, monkeypatch)
    directory = c.ledger / RECOVERY
    finish_stage = suite.finish_stage

    def understate(root, stage, spent):
        assert spent == 38841
        return finish_stage(root, stage, 38740)

    with monkeypatch.context() as m, pytest.raises(ValueError, match="dispatcher expenditure"):
        m.setattr(suite, "finish_stage", understate)
        dispatch.finish(req)
    plan = json.loads((directory / "admission.json").read_bytes())
    observed = (directory / "observed-wall.json").read_bytes()
    assert dispatch._settled_spend(directory, plan, observed) == 38841
    auth = dict(_pins(c, RECOVERY), action="finish_stage")
    with suite.dispatcher_execution_context(c.dst, **auth):
        with pytest.raises(ValueError, match="dispatcher expenditure"):
            suite.finish_stage(c.dst, RECOVERY, 38740)
        # Invalidate the receipts after entry, even with the original spending supplied.
        with (directory / "start-0.json").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with pytest.raises(ValueError, match="incomplete"):
                suite.finish_stage(c.dst, RECOVERY, 38841)
    with pytest.raises(ValueError, match="dispatcher expenditure"), suite.dispatcher_execution_context(
            c.dst, **auth, expected_spent_sec=38740):
        suite.finish_stage(c.dst, RECOVERY, 38740)
    assert not (c.dst / "stage1-fit.json").exists()
    assert not (directory / "settlement.json").exists()
    dispatch.finish(req)
    assert suite._read_seal(c.dst, FIT)["spent_sec"] == 38841


def test_p0_01_locked_observations_must_still_match_at_seal(frozen, monkeypatch):
    c = frozen
    req = _admit_recovery(c, monkeypatch)
    directory = c.ledger / RECOVERY
    finish_stage = suite.finish_stage

    def change_after_entry(root, stage, spent):
        path = directory / "observed-wall.json"
        changed = json.loads(path.read_bytes())
        changed["0"]["observed_wall_sec"] += 10
        with _replace(path, dispatch.encode(changed)):
            return finish_stage(root, stage, spent)

    monkeypatch.setattr(suite, "finish_stage", change_after_entry)
    with pytest.raises(ValueError, match="observations changed"):
        dispatch.finish(req)
    assert not (c.dst / "stage1-fit.json").exists()
    assert not (directory / "settlement.json").exists()


def test_p0_01_caller_cannot_substitute_successful_observations(frozen, monkeypatch):
    c = frozen
    req = _admit_recovery(c, monkeypatch)
    directory = c.ledger / RECOVERY
    plan = json.loads((directory / "admission.json").read_bytes())
    forged = dispatch.encode(req.observed_wall_sec)
    dispatch.save(directory / "observed-wall.json", {"0": dict(req.observed_wall_sec["0"], exit_code=137)})
    with pytest.raises(ValueError, match="observations"):
        dispatch._settle(directory, req, plan, forged)
    assert not (c.dst / "stage1-fit.json").exists()
    assert not (directory / "settlement.json").exists()


def test_p0_01_replay_failure_cannot_open_calibration(frozen, monkeypatch):
    c = frozen
    req = _admit_recovery(c, monkeypatch)
    cal = Mock(return_value={})
    monkeypatch.setattr(suite, "_cal_row", cal)
    with monkeypatch.context() as m, pytest.raises(ValueError, match="failed replay"):
        m.setattr(suite, "_stage1_only_replay", Mock(side_effect=ValueError("failed replay")))
        dispatch.finish(req)
    settlement = c.ledger / RECOVERY / "settlement.json"
    assert (c.dst / "stage1-fit.json").is_file() and not settlement.exists()
    _unit_release(c, CAL)
    with _active_shard(c, CAL) as pins, pytest.raises(ValueError, match="physical"):
        dispatch._run_item(CAL, HARD, 0, *pins)
    manifest = c.dst / "v2_import_manifest.json"
    saved = manifest.rename(c.dst.parent / "hidden-manifest")
    with pytest.raises(ValueError, match="physical"):
        suite._barrier(c.dst, CAL, False)
    saved.rename(manifest)
    cal.assert_not_called()
    assert not (c.dst / CAL).exists()
    dispatch.finish(req)
    record = json.loads(settlement.read_bytes())
    with (_replace(settlement, dispatch.encode(dict(record, seal="0" * 64))),
          _active_shard(c, CAL) as pins, pytest.raises(ValueError, match="physical")):
        dispatch._run_item(CAL, HARD, 0, *pins)
    cal.assert_not_called()
    assert suite._barrier(c.dst, CAL, False)["spent_sec"] == 38841


def test_p0_02_no_missing_voucher_fallback_to_forty_seconds(roots):
    c = roots
    prior = None
    for stage, spent in ((TRAIN, 20), (FIT, 40)):
        root = c.ledger / stage
        seal = dict(stage=stage, n_target=48, spent_sec=spent, micro=False)
        observed = _put(root / "observed-wall.json", dispatch.encode(
            {"0": dict(observed_wall_sec=20, final=True, exit_code=0)}))
        prior = _put(root / "settlement.json", dispatch.encode(dict(
            stage=stage, n_target=48, spent_sec=spent, release=c.pin, prior=prior,
            seal=_put(c.dst / f"{stage}.json", dispatch.encode(seal)), observed_wall_sha256=observed)))
    for stage in dispatch.RECOVERY_SEQUENCE:
        with pytest.raises(ValueError, match="voucher"):
            dispatch._stage_inputs_locked(stage, c.pin)
        with pytest.raises(ValueError, match="voucher"):
            dispatch.admit_stage(stage, c.pin, [[0, design.dispatch_stage_count(stage), 1]])
        assert not (c.ledger / stage).exists()
    for stage in (TRAIN, FIT):
        with pytest.raises(ValueError, match="retired"):
            dispatch.admission(stage, c.pin, [[0, design.stage_counts()[stage], 1]])
    with pytest.raises(ValueError, match="forbidden"):
        dispatch._stage_inputs_locked(CAL, c.pin, allow_legacy_v2_chain=True)


def test_p0_02_each_inherited_record_mandatory(frozen):
    c = frozen
    _init(c)
    for path in (c.voucher, dispatch._transfer_path(), c.dst / "v2_import_manifest.json"):
        hidden = path.rename(c.dst.parent / "missing")
        for stage in dispatch.RECOVERY_SEQUENCE:
            with pytest.raises((ValueError, FileNotFoundError)):
                dispatch._stage_inputs(stage, c.pin)
        hidden.rename(path)
    assert dispatch.admission(RECOVERY, c.pin, [[0, 1, 1]])["spent_sec"] == 38739


def test_p0_03_reconstruct_predecessor_from_original_receipts(frozen, monkeypatch):
    c = frozen
    req = _admit_recovery(c, monkeypatch)
    dispatch.finish(req)
    root = c.ledger / RECOVERY
    logical, physical = c.dst / "stage1-fit.json", root / "settlement.json"
    record = json.loads(physical.read_bytes())
    assert dispatch._stage_inputs(CAL, c.pin)["spent_sec"] == record["spent_sec"] == 38841
    seal = suite._checked_record(logical.read_bytes())
    del seal["sha256"]
    for wrong in (38740, 38840, 38842):
        forged = _signed(dict(seal, spent_sec=wrong))
        changed = dict(record, seal=dispatch.digest(forged), spent_sec=wrong)
        with _replace(logical, forged), _replace(physical, dispatch.encode(changed)), pytest.raises(ValueError):
            dispatch._stage_inputs(CAL, c.pin)
    admission = root / "admission.json"
    plan = json.loads(admission.read_bytes())
    for raw in (admission.read_bytes() + b" ", dispatch.encode(dict(plan, spent_sec=0)),
                dispatch.encode(dict(plan, allocations=[[0, 1, 1, 18001]]))):
        with _replace(admission, raw), pytest.raises(ValueError, match="admission"):
            dispatch._stage_inputs(CAL, c.pin)
    for kind in ("start", "done", "settled"):
        path = root / f"{kind}-0.json"
        altered = dict(json.loads(path.read_bytes()), admission="changed")
        with _replace(path, dispatch.encode(altered)), pytest.raises(ValueError):
            dispatch._stage_inputs(CAL, c.pin)
        hidden = path.rename(c.dst.parent / "withheld")
        with pytest.raises(ValueError):
            dispatch._stage_inputs(CAL, c.pin)
        hidden.rename(path)
    with (root / "start-0.json").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError):
            dispatch._stage_inputs(CAL, c.pin)
    observed = root / "observed-wall.json"
    report = json.loads(observed.read_bytes())["0"]
    for update in (dict(final=False), dict(exit_code=137), dict(observed_wall_sec=18001),
                   dict(observed_wall_sec=102.5)):
        forged = dispatch.encode({"0": dict(report, **update)})
        changed = dict(record, observed_wall_sha256=dispatch.digest(forged))
        with _replace(observed, forged), _replace(physical, dispatch.encode(changed)), pytest.raises(ValueError):
            dispatch._stage_inputs(CAL, c.pin)
    assert dispatch._stage_inputs(CAL, c.pin)["spent_sec"] == 38739 + 102


@pytest.mark.parametrize("change", ["valid_id", "whitespace", "key_order"])
def test_p1_rel_01_changed_release_before_first_settlement(frozen, monkeypatch, change):
    c = frozen
    req = _admit_recovery(c, monkeypatch)
    directory = c.ledger / RECOVERY
    release = directory / "release.ok"
    original = release.read_bytes()
    assert json.loads(original)["task_ids"] == ["t777"]
    if change == "valid_id":
        changed = dispatch.encode(dict(req.submission, task_ids=["t778"]))
    elif change == "whitespace":
        changed = original + b"\n"
    else:
        changed = json.dumps(dict(reversed(json.loads(original).items()))).encode()
    assert changed != original
    release.write_bytes(changed)
    plan = json.loads((directory / "admission.json").read_bytes())
    assert dispatch._check_release(req, plan) == dispatch.digest(changed)
    with pytest.raises(ValueError, match="release"):
        dispatch.finish(req)
    observed = dispatch.encode({"0": dict(req.observed_wall_sec["0"], attested_final_wall_sec=101.25)})
    assert (directory / "observed-wall.json").read_bytes() == observed
    with pytest.raises(ValueError, match="release"):
        dispatch.completed(RECOVERY, plan)
    # Even fresh caller pins and the correct expenditure cannot supersede startup.
    for spent in (None, 38841):
        with pytest.raises(ValueError, match="release"), suite.dispatcher_execution_context(
                c.dst, **_pins(c, RECOVERY), action="finish_stage", expected_spent_sec=spent):
            pytest.fail("entered direct sealing with a different release")
    assert not (directory / "settlement.json").exists() and not (c.dst / "stage1-fit.json").exists()
    with pytest.raises(FileNotFoundError, match="settlement.json"):
        dispatch._stage_inputs(CAL, c.pin)


def test_p1_rel_01_release_changes_between_logical_seal_and_physical_settlement(frozen, monkeypatch):
    c = frozen
    req = _admit_recovery(c, monkeypatch)
    directory = c.ledger / RECOVERY
    release = directory / "release.ok"
    replay = suite._stage1_only_replay

    def change_at_last_replay(root, graph):
        result = replay(root, graph)
        if graph == design.GRAPHS[-1]:
            release.write_bytes(release.read_bytes() + b" ")
        return result

    monkeypatch.setattr(suite, "_stage1_only_replay", change_at_last_replay)
    with pytest.raises(ValueError, match="changed settlement release"):
        dispatch.finish(req)
    assert (c.dst / "stage1-fit.json").is_file() and (directory / "observed-wall.json").is_file()
    assert not (directory / "settlement.json").exists()
    with pytest.raises(FileNotFoundError, match="settlement.json"):
        dispatch._stage_inputs(CAL, c.pin)


def test_p1_rel_01_two_valid_tasks_swapped_before_first_settlement(frozen, monkeypatch):
    c = frozen
    dispatch.finish(_admit_recovery(c, monkeypatch))
    plan = dispatch.admit_stage(CAL, c.pin, [[0, 187, 2], [187, 750, 3]])
    pin = dispatch.digest(dispatch.encode(plan))
    release = dict(admission=pin, geometry=plan["geometry"], task_ids=["t1", "t2"])
    req = SimpleNamespace(stage=CAL, release=c.pin, admission=pin, abort_submit=False, submission=release,
                          observed_wall_sec={str(a): dict(observed_wall_sec=20., exit_code=0, final=True)
                                             for a, _, _ in plan["geometry"]})
    dispatch._record_submission(req)
    directory = c.ledger / CAL
    _stand_in_products(c.dst, CAL, 48, 200.)
    for allocation in plan["allocations"]:
        _receipts(directory, plan, *allocation, 20., "node001")
    swapped = dispatch.encode(dict(release, task_ids=["t2", "t1"]))
    (directory / "release.ok").write_bytes(swapped)
    assert dispatch._check_release(req, plan) == dispatch.digest(swapped)
    with pytest.raises(ValueError, match="release"):
        dispatch.finish(req)
    observed = json.loads((directory / "observed-wall.json").read_bytes())
    assert observed == {k: dict(v, attested_final_wall_sec=20.) for k, v in req.observed_wall_sec.items()}
    assert not (directory / "settlement.json").exists() and not (c.dst / f"{CAL}.json").exists()
    with pytest.raises(FileNotFoundError, match="settlement.json"):
        dispatch._stage_inputs(SEAL, c.pin)


def test_p1_rel_01_identical_reread_and_unchanged_eight_task_parent(frozen, monkeypatch):
    c = frozen
    parent = c.parent / "ledger"
    before = _tree(parent)
    starts = list(parent.glob("*/start-*.json"))
    assert len(starts) == 8
    for path in starts:
        assert {"release_ok_sha256", "task_id"}.isdisjoint(json.loads(path.read_bytes()))
    req = _admit_recovery(c, monkeypatch)
    directory = c.ledger / RECOVERY
    release = directory / "release.ok"
    release.write_bytes(release.read_bytes())
    dispatch.finish(req)
    physical = directory / "settlement.json"
    settled = physical.read_bytes()
    with suite.dispatcher_execution_context(c.dst, **_pins(c, RECOVERY), action="finish_stage"):
        assert suite.finish_stage(c.dst, RECOVERY, 38841)["spent_sec"] == 38841
    dispatch.finish(req)
    assert physical.read_bytes() == settled
    assert dispatch._stage_inputs(CAL, c.pin)["spent_sec"] == 38841
    assert _tree(parent) == before

    # Updating the settlement pin together with the release cannot replace startup evidence.
    changed = release.read_bytes() + b" "
    forged = dict(json.loads(settled), release_ok_sha256=dispatch.digest(changed))
    with _replace(release, changed), _replace(physical, dispatch.encode(forged)):
        with pytest.raises(ValueError, match="release"):
            dispatch._stage_inputs(CAL, c.pin)
    # Keep all three receipts internally consistent and the original digest intact.
    with ExitStack() as stack:
        for kind in ("start", "done", "settled"):
            path = directory / f"{kind}-0.json"
            wrong = dict(json.loads(path.read_bytes()), task_id="t778")
            stack.enter_context(_replace(path, dispatch.encode(wrong)))
        with pytest.raises(ValueError, match="task identity"):
            dispatch.finish(req)
        with pytest.raises(ValueError, match="task identity"):
            dispatch._stage_inputs(CAL, c.pin)
    assert physical.read_bytes() == settled


def test_p1_03_release_revalidated_before_seal_and_on_every_successor(frozen, monkeypatch):
    c = frozen
    req = _admit_recovery(c, monkeypatch)
    root = c.ledger / RECOVERY
    release, path = root / "release.ok", root / "settlement.json"
    good = release.read_bytes()
    for invalid in (b"{}", dispatch.encode(dict(req.submission, geometry=[])),
                    dispatch.encode(dict(req.submission, admission="stale"))):
        with _replace(release, invalid), pytest.raises(ValueError, match="release"):
            dispatch.finish(req)
        assert not path.exists() and not (c.dst / "stage1-fit.json").exists()
    dispatch.finish(req)
    record = json.loads(path.read_bytes())
    assert record["release_ok_sha256"] == dispatch.digest(good)
    with _replace(release, good + b" "):
        with pytest.raises(ValueError, match="changed settlement"):
            dispatch.finish(req)
        with pytest.raises(ValueError, match="release"):
            dispatch._stage_inputs(CAL, c.pin)
    with (_replace(release, b"{}"),
          _replace(path, dispatch.encode(dict(record, release_ok_sha256=dispatch.digest(b"{}")))),
          pytest.raises(ValueError, match="release")):
        dispatch._stage_inputs(CAL, c.pin)
    assert dispatch._stage_inputs(CAL, c.pin)["prior"] == dispatch.digest(path.read_bytes())


@pytest.mark.parametrize("record", ["registry", "voucher", "v2_import_manifest.json", "stage1-train.json"])
def test_p1_06_retry_after_link_before_unlink(frozen, monkeypatch, record):
    c = frozen
    path = {"registry": dispatch._transfer_path(), "voucher": c.voucher}.get(record, c.dst / record)
    tmp = path.with_suffix(".partial")
    link = dispatch.os.link

    def interrupted(src, dst):
        link(src, dst)
        if dst == path:
            raise InterruptedError("after link and before unlink")

    with monkeypatch.context() as m, pytest.raises(ValueError):
        m.setattr(dispatch.os, "link", interrupted)
        _init(c)
    assert tmp.samefile(path)
    original = path.read_bytes()
    with pytest.raises(ValueError):
        dispatch.admission(RECOVERY, c.pin, [[0, 1, 1]])
    receipt = _init(c)
    assert path.read_bytes() == original and not tmp.exists()
    assert dispatch._transfer_path().read_bytes() == c.voucher.read_bytes()
    assert dispatch._stage_inputs(RECOVERY, c.pin)["spent_sec"] == receipt["carried_spent_sec"] == 38739


def test_p1_06_conflicts_and_orphan_partials_are_preserved(frozen):
    c = frozen
    _init(c)
    for path in (dispatch._transfer_path(), c.voucher, c.dst / "v2_import_manifest.json", c.dst / "stage1-train.json"):
        raw = path.read_bytes()
        tmp = path.with_suffix(".partial")
        tmp.write_bytes(b"conflict")
        with pytest.raises(ValueError, match="conflicting partial"):
            _init(c)
        assert tmp.read_bytes() == b"conflict" and path.read_bytes() == raw
        tmp.unlink()
        path.rename(tmp)
        with pytest.raises(ValueError, match="incomplete publication"):
            _init(c)
        assert not path.exists() and tmp.read_bytes() == raw
        tmp.rename(path)
    assert _init(c)["carried_spent_sec"] == 38739


def test_p1_06_retry_after_first_payload_link(frozen, monkeypatch):
    c = frozen
    rel = Path(TRAIN) / design.GRAPHS[0] / "000.pkl"
    path = c.dst / rel
    partial = path.with_name("000.pkl.partial")
    link = dispatch.os.link

    def interrupted(src, dst):
        link(src, dst)
        if dst == path:
            raise InterruptedError("first training payload linked")

    with monkeypatch.context() as m, pytest.raises(ValueError):
        m.setattr(dispatch.os, "link", interrupted)
        _init(c)
    assert partial.samefile(path) and path.read_bytes() == (c.src / rel).read_bytes()
    assert not path.with_suffix(".json").exists()
    voucher = c.voucher.read_bytes()
    suite.verify_v2_import_readonly(c.src, voucher, c.dst, c.pin)
    assert partial.samefile(path)  # Preflight cannot remove crash evidence.
    assert _init(c)["carried_spent_sec"] == 38739
    assert c.voucher.read_bytes() == dispatch._transfer_path().read_bytes() == voucher
    assert not partial.exists() and path.read_bytes() == (c.src / rel).read_bytes()
    manifest, train = suite._recovery_inputs(c.dst)
    payloads = dict(suite._import_payloads(manifest, train))
    assert len(payloads) == 1236
    assert all(suite._file_digest(c.dst / rel) == expected for rel, expected in payloads.items())


def test_p1_06_payload_partials_fail_closed_before_cleanup(frozen):
    c = frozen
    receipt = _init(c)
    paths = [c.dst / TRAIN / design.GRAPHS[0] / "000.pkl",
             c.dst / TRAIN / design.GRAPHS[0] / "000.json",
             *(c.dst / rel for rel in suite._v2_fit_paths(HARD).values())]
    partials = [path.with_name(path.name + ".partial") for path in paths]
    for path, partial in zip(paths, partials):
        partial.write_bytes(path.read_bytes())
    path, partial = paths[-1], partials[-1]
    partial.write_bytes(b"conflict")
    with pytest.raises(ValueError, match="conflicting partial"):
        _init(c)
    assert partial.read_bytes() == b"conflict" and all(p.exists() for p in partials)
    with _replace(path, b"conflict"), pytest.raises(ValueError, match="conflicting child payload"):
        _init(c)
    assert all(p.exists() for p in partials)
    partial.write_bytes(path.read_bytes())
    path.unlink()
    with pytest.raises(ValueError, match="interrupted incomplete payload publication"):
        _init(c)
    assert not path.exists() and all(p.exists() for p in partials)
    path.write_bytes(partial.read_bytes())
    unexpected = path.with_name("unknown.json.partial")
    unexpected.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="unexpected or incomplete recovery tree"):
        _init(c)
    assert unexpected.exists() and all(p.exists() for p in partials)
    unexpected.unlink()
    assert _init(c) == receipt
    assert not list(c.dst.rglob("*.partial"))
