"""Offline dispatcher tests. All scheduler and transport processes are mocked."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import fcntl
from functools import partial
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import dispatch_or_upgrade_cluster as dispatch
from experiments import run_or_upgrade_suite as suite


def proposal(geometry):
    return dict(total_items=max(b for _, b, _ in geometry), plan=[dict(start=a, end=b, workers=w) for a, b, w in geometry])


class AdmissionTests(unittest.TestCase):
    stage = "stage3-target-highs"
    inputs = dict(stage=stage, n_target=48, total=480, spent_sec=98800, prior="prior",
                  release="pin", max_workers=dispatch.target_workers(48, 8))

    def test_uniform_and_mixed_infeasible_plans_never_open_the_stage(self):
        inputs = dict(self.inputs, spent_sec=99800, max_workers=dispatch.target_workers(48, 96))
        for geometry in ([(i, i + 16, 16) for i in range(0, 96, 16)],
                         [(0, 33, 30), (33, 54, 21), (54, 96, 38)]):
            args = ["dispatch", "--stage", self.stage]
            with (self.subTest(geometry=geometry), tempfile.TemporaryDirectory() as tmp,
                  patch.object(dispatch, "LEDGER", Path(tmp)),
                  patch.object(dispatch, "verify_release"),
                  patch.object(dispatch, "_stage_inputs_locked", return_value=inputs),
                  patch.object(dispatch, "release_archive", return_value=(b"", "pin")),
                  patch.object(dispatch.subprocess, "check_output", side_effect=[
                      dispatch.encode(inputs), dispatch.encode(proposal(geometry))]) as query,
                  patch.object(dispatch.subprocess, "run") as launch):
                with (patch.object(sys, "argv", args + ["--submit"]),
                      self.assertRaisesRegex(ValueError, "insufficient worker-seconds")):
                    dispatch.main()
                self.assertEqual(query.call_count, 2)
                self.assertIn("--stage-inputs", query.call_args_list[0].args[0][-1])
                self.assertEqual(query.call_args_list[1].args[0], dispatch.cpu_plan_command(96))
                launch.assert_not_called()
                with (patch.object(sys, "argv", args + ["--admit", "--release", "pin",
                                                         "--geometry", json.dumps(dispatch.scheduler_geometry(480, 96, geometry))]),
                      self.assertRaisesRegex(ValueError, "insufficient worker-seconds")):
                    dispatch.main()
                self.assertFalse((Path(tmp) / self.stage).exists())

    def test_missing_malformed_overlapping_and_partial_plans(self):
        for geometry in (None, [], [(0, 479, 1)], [(1, 480, 1)], [(0, 481, 1)],
                         [(0, 100, 1), (101, 480, 1)], [(0, 110, 1), (109, 480, 1)],
                         [(0, 480, 0)], [(0, 480, True)], [(0, 480, 1.0)], [(0, 480)]):
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                dispatch.allocation_plan(99800, 480, geometry)

    def mock_scheduler(self, submitted, *, mirror=False, truncate=False):
        # Real scheduleurm plans for eight slots with free physical cores
        # [16,16,16,16,16,16] and [16,8,16,24,0,0], respectively.
        initial = [[0, 2, 2], [2, 4, 2], [4, 5, 1], [5, 6, 1], [6, 7, 1], [7, 8, 1]]
        replanned = [[0, 2, 2], [2, 3, 1], [3, 5, 2], [5, 8, 3]]
        slots = initial if submitted == "same" else replanned
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        ledger = root / "remote" if mirror else root
        self.stage_dir = ledger / self.stage
        self.cancelled = []
        self.ids = [f"t{i:04d}" for i in range(1, len(slots) + 1)]

        def remote(cmd):
            argv = shlex.split(cmd[-1])
            with patch.object(sys, "argv", argv[argv.index(dispatch.SCRIPT):]):
                dispatch.main()

        def read(cmd):
            if "--stage-inputs" in cmd[-1]:
                return dispatch.encode(self.inputs)
            if "cpu-plan" in cmd:
                self.assertEqual(cmd, dispatch.cpu_plan_command(8))
                return dispatch.encode(proposal(initial[::-1]))
            self.assertIn("--admit", cmd[-1])
            ledger.mkdir(exist_ok=True)
            remote(cmd)
            return (self.stage_dir / "admission.json").read_bytes()

        def run(cmd, **kwargs):
            if "submit-cpu-batch" in cmd:
                self.batch = cmd
                self.wait = Path(cmd[cmd.index("--wait-for-file-template") + 1])
                self.assertFalse(self.wait.exists())
                self.assertEqual([p.name for p in self.stage_dir.iterdir()], ["admission.json"])
                lines = [json.dumps(proposal(slots), indent=2)]
                for task, (_, _, workers) in zip(self.ids, slots):
                    lines.append(f"submitted {task}  cpu={workers} ram=65536MB vram=0MB")
                    lines.append(f"  cpu-workers: items={workers} workers={workers}")
                if not truncate:
                    lines.append(f"submitted {len(slots)} CPU batch shard(s) via one state-lock transaction")
                return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(lines).encode())
            if "cancel-batch" in cmd:
                self.assertFalse(self.wait.exists())
                self.cancelled.extend(cmd[-len(self.ids):])
            else:
                self.assertFalse(self.wait.exists())
                remote(cmd)

        for mock in (patch.object(dispatch, "LEDGER", ledger), patch.object(Path, "home", return_value=root),
                     patch.object(dispatch, "_stage_inputs_locked", return_value=self.inputs),
                     patch.object(dispatch, "verify_release"), patch("builtins.print"),
                     patch.object(dispatch.subprocess, "check_output", side_effect=read),
                     patch.object(dispatch.subprocess, "run", side_effect=run)):
            mock.start()
            self.addCleanup(mock.stop)

    def test_admitted_partition_binds_startup_caps_and_command(self):
        self.mock_scheduler("same")
        dispatch._submit(self.stage, "pin")
        self.assertEqual(self.wait, self.stage_dir / "release.ok")
        released = json.loads(self.wait.read_bytes())
        self.assertEqual(released["task_ids"], self.ids)
        self.assertEqual(self.cancelled, [])
        path = self.stage_dir / "admission.json"
        plan = json.loads(path.read_bytes())
        pin = dispatch.digest(path.read_bytes())
        args = SimpleNamespace(stage=self.stage, admission=pin, release="pin")
        self.assertEqual(dispatch.check_admission(args), plan)
        self.assertEqual(released["geometry"], plan["geometry"])
        self.assertEqual(plan["allocations"], [[*g, 232] for g in plan["geometry"]])
        dispatch._check_release(args, plan)
        self.assertIn(",".join(dispatch.NODES), self.batch)
        template = shlex.split(self.batch[self.batch.index("--cmd-template") + 1])
        self.assertEqual(template[template.index("--admission") + 1], pin)
        self.assertEqual(json.loads(template[template.index("--allocation-plan") + 1]), plan["allocations"])
        self.assertEqual(self.batch[self.batch.index("--items") + 1], "8")
        self.assertEqual([i for a, b, w in plan["geometry"] for i in range(a, b)], list(range(480)))
        self.wait.write_bytes(dispatch.encode(dict(released, admission="stale")))
        with self.assertRaisesRegex(ValueError, "invalid batch release"):
            dispatch._check_release(args, plan)
        plan["allocations"][0][3] += 1
        path.write_bytes(dispatch.encode(plan))
        with self.assertRaisesRegex(ValueError, "admission mismatch"):
            dispatch.check_admission(args)

    def test_controller_waits_for_identical_remote_release(self):
        self.mock_scheduler("same", mirror=True)
        dispatch._submit(self.stage, "pin")
        remote = self.stage_dir / "release.ok"
        self.assertNotEqual(self.wait, remote)
        self.assertEqual(self.wait.read_bytes(), remote.read_bytes())

    def test_truncated_receipt_never_releases_matched_geometry(self):
        self.mock_scheduler("same", truncate=True)
        with self.assertRaisesRegex(ValueError, "cancelled before release"):
            dispatch._submit(self.stage, "pin")
        self.assertEqual(self.cancelled, self.ids)
        self.assertFalse(self.wait.exists())

    def test_replan_cancels_every_task_before_any_shard_can_start(self):
        self.mock_scheduler("changed")
        with self.assertRaisesRegex(ValueError, "submitted partition diverged from admission; batch cancelled"):
            dispatch._submit(self.stage, "pin")
        self.assertFalse(self.wait.exists())
        self.assertEqual(self.cancelled, self.ids)
        aborted = json.loads((self.stage_dir / "aborted-submit.json").read_bytes())
        self.assertEqual(aborted["task_ids"], self.ids)
        self.assertTrue(aborted["cancelled"])
        self.assertEqual(aborted["geometry"], [[0, 120, 2], [120, 180, 1], [180, 300, 2], [300, 480, 3]])
        plan = json.loads((self.stage_dir / "admission.json").read_bytes())
        self.assertEqual(plan["geometry"][0], aborted["geometry"][0])
        args = SimpleNamespace(stage=self.stage, release="pin", admission=aborted["admission"],
                               start=0, end=120, workers=2, allocation_plan=plan["allocations"])
        env = dict.fromkeys(dispatch.THREADS, "1")
        env.update(SCHEDULEURM_CPU_SHARD_START="0", SCHEDULEURM_CPU_SHARD_END="2", SCHEDULEURM_CPU_WORKERS="2")
        with (patch.dict(os.environ, env), patch.object(dispatch.socket, "gethostname", return_value="node001"),
              self.assertRaisesRegex(ValueError, "not released")):
            dispatch._check_allocation(args)

        failure = dict(start=180, end=300, workers=2, observed_wall_sec=1.01, exit_code=125, final=True)
        args.observed_wall_sec = dict(unadmitted_failures=[failure])
        for updates in (args.observed_wall_sec, {}, args.observed_wall_sec):
            args.observed_wall_sec = updates
            with self.assertRaisesRegex(ValueError, "unadmitted startup"):
                dispatch.finish(args)
        data = json.loads((self.stage_dir / "observed-wall.json").read_bytes())
        self.assertEqual(data["unadmitted_failures"], [
            dict(failure, charged_sec=4, attested_final_wall_sec=1.01)])
        self.assertFalse((self.stage_dir / "settlement.json").exists())
        args.observed_wall_sec = dict(unadmitted_failures=[dict(failure, observed_wall_sec=73)])
        with self.assertRaisesRegex(ValueError, "over-budget"):
            dispatch.finish(args)
        self.assertEqual(json.loads((self.stage_dir / "observed-wall.json").read_bytes())[
            "unadmitted_failures"][0]["charged_sec"], 146)

    def test_finish_forwards_scheduler_observations(self):
        obs = {"0": dict(observed_wall_sec=123.4, exit_code=0, final=True),
               "240": dict(observed_wall_sec=567.8, exit_code=142, final=False)}
        argv = ["dispatch", "--finish", "--stage", self.stage, "--observed-wall-sec", json.dumps(obs)]
        with (patch.object(sys, "argv", argv),
              patch.object(dispatch, "release_archive", return_value=(b"", "pin")),
              patch.object(dispatch.subprocess, "run") as launch):
            dispatch.main()
        command = shlex.split(launch.call_args.args[0][-1])
        self.assertIn("--settle", command)
        self.assertEqual(json.loads(command[command.index("--observed-wall-sec") + 1]), obs)
        with self.assertRaises(ValueError):
            dispatch._parse_observations('{"0": 601, "0": 599}')


class LedgerLockTests(unittest.TestCase):
    highs = "stage3-target-highs"
    scip = "stage4-target-scip"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.out.mkdir()
        for mock in (patch.object(dispatch, "LEDGER", self.root),
                     patch.object(dispatch, "_stage_inputs_locked",
                                  partial(dispatch._stage_inputs_locked, allow_legacy_v2_chain=True)),
                     patch.object(dispatch, "OUT", self.out), patch("builtins.print"),
                     patch.object(suite, "finish_stage", side_effect=self.seal)):
            mock.start()
            self.addCleanup(mock.stop)

        # Four 20-second stages and one 95,920-second shard leave 4,800 core-seconds.
        for name, total in dispatch.stage_counts().items():
            if name == self.scip:
                break
            wall = 95920 if name == self.highs else 20
            self.highs_plan = self.publish(name, [[0, total, 1]], [wall])
            dispatch.finish(self.request(name, wall))
        self.plan = self.publish(self.scip, [[0, 96, 4], [96, 192, 4]], [588, 598])
        self.assertEqual(self.plan["spent_sec"], 96000)
        self.stage = self.root / self.scip
        suite.finish_stage.reset_mock()

    @staticmethod
    def seal(root, name, spent):
        data = dict(stage=name, n_target=48, micro=False, spent_sec=spent)
        if name == "stage2-seal":
            data["max_workers"] = dispatch.target_workers(48, 96)
        suite._save(root / f"{name}.json", dispatch.encode(data))
        return data

    def publish(self, name, geometry, walls):
        plan = dispatch.admit_stage(name, "pin", geometry)
        self.write_receipts(self.root / name, plan, walls)
        return plan

    def write_receipts(self, stage, plan, walls):
        release = dict(admission=dispatch.digest(dispatch.encode(plan)), geometry=plan["geometry"],
                       task_ids=[f"t{i}" for i in range(len(plan["geometry"]))])
        dispatch.save(stage / "release.ok", release)
        release_sha = dispatch.digest((stage / "release.ok").read_bytes())
        for (start, end, workers, cap), wall, tid in zip(
                plan["allocations"], walls, release["task_ids"], strict=True):
            row = dict(start=start, end=end, workers=workers, cap_sec=cap, success=False,
                       admission=release["admission"], task_id=tid, release_ok_sha256=release_sha)
            dispatch.save(stage / f"start-{start}.json", row)
            elapsed = wall - dispatch.SUPERVISOR_SLACK_SEC
            with patch.object(dispatch, "time", SimpleNamespace(monotonic=lambda: elapsed)):
                dispatch._publish_shard(stage / f"done-{start}.json", 0., dict(row, success=True))

    def request(self, stage, wall, code=0, final=True):
        updates = {"0": dict(observed_wall_sec=wall, exit_code=code, final=final)}
        if stage == self.scip:
            updates["96"] = dict(observed_wall_sec=598, exit_code=0, final=final)
        return SimpleNamespace(stage=stage, release="pin", admission=None, observed_wall_sec=updates)

    def overlap(self, first, second, *, during_seal=False):
        """Require real kernel contention while the first transaction owns the ledger."""
        paused, waiting = Event(), Event()
        flock = fcntl.flock
        owner, method = (suite, "finish_stage") if during_seal else (dispatch, "_charges")
        original = getattr(owner, method)

        def pause(*args, **kwargs):
            if not paused.is_set():
                paused.set()
                self.assertTrue(waiting.wait(3))
            return original(*args, **kwargs)

        def contend(lock, mode):
            if mode == fcntl.LOCK_EX and paused.is_set():
                self.assertEqual(Path(lock.name), self.root / ".ledger.lock")
                with self.assertRaises(BlockingIOError):
                    flock(lock, mode | fcntl.LOCK_NB)
                waiting.set()
            flock(lock, mode)

        with (patch.object(fcntl, "flock", contend), patch.object(owner, method, pause),
              ThreadPoolExecutor(max_workers=2) as pool):
            a = pool.submit(dispatch.finish, first)
            self.assertTrue(paused.wait(3))
            self.assertEqual(dispatch.completed(self.highs, self.highs_plan), [])
            b = pool.submit(dispatch.finish, second)
        self.assertTrue(waiting.is_set())
        return a, b

    def assert_aggregate_rejected(self, wall, code):
        dispatch.finish(self.request(self.scip, 598))
        aggregate = self.publish("aggregate", [[0, 1, 1]], [16])
        self.assertEqual(aggregate["spent_sec"] + 15, 100799)
        suite.finish_stage.reset_mock()
        correction = self.request(self.scip, wall, code)
        a, b = self.overlap(correction, self.request("aggregate", 15))
        with self.assertRaisesRegex(ValueError, "contradiction"):
            a.result()
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            b.result()
        self.assert_stored(correction, 598)
        self.assertFalse((self.root / "aggregate/settlement.json").exists())
        self.assertFalse((self.out / "aggregate.json").exists())
        suite.finish_stage.assert_not_called()

    def assert_stored(self, request, attested):
        data = json.loads((self.stage / "observed-wall.json").read_bytes())
        self.assertEqual(data, {k: dict(v, attested_final_wall_sec=attested if k == "0" else 598)
                                for k, v in request.observed_wall_sec.items()})

    def test_round_two_600_second_reservations_and_upward_correction(self):
        # Reproduce the old partition exactly for the accounting layer. The new
        # live planner additionally reserves 16 for aggregate, so now caps at 598.
        self.assertEqual([a[3] for a in self.plan["allocations"]], [598, 598])
        plan = dict(self.plan, allocations=[[*g, 600] for g in self.plan["geometry"]])
        root = self.root / "round-two"
        root.mkdir()
        self.write_receipts(root, plan, [598, 598])
        pending = self.request(self.scip, 598, final=False).observed_wall_sec
        snapshot = dispatch._observation_snapshot(root, plan, pending)
        self.assertEqual(dispatch._charges(root, plan, snapshot), [])
        upper = dispatch.reservation_upper(plan["allocations"])
        self.assertEqual(upper, 4800)
        self.assertEqual(dispatch.check_budget_invariant(96000, upper, 0), 100800)
        with self.assertRaisesRegex(ValueError, "over-budget"):
            dispatch.check_budget_invariant(96000, upper, 15)

        revised = self.request(self.scip, 598.5).observed_wall_sec
        snapshot = dispatch._observation_snapshot(root, plan, revised)
        charges = dispatch._charges(root, plan, snapshot)
        self.assertEqual(charges, [(96, 4 * 599), (96, 4 * 598)])
        final = plan["spent_sec"] + sum(c for _, c in charges)
        self.assertEqual(final, 100788)
        self.assertEqual(final + 15, 100803)
        with self.assertRaisesRegex(ValueError, "over-budget"):
            dispatch.check_budget_invariant(final, 0, 15)
        self.assertEqual(dispatch.BUDGET_SEC - final, 12)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            dispatch.worker_cap_sec(final, 1, 1, 1)

    def test_provisional_and_missing_final_hold_all_caps_until_complete(self):
        args = self.request(self.scip, 598, final=False)
        for value in (1, None, "true"):
            args.observed_wall_sec["0"]["final"] = value
            with self.assertRaisesRegex(ValueError, "invalid scheduler"):
                dispatch.finish(args)
        del args.observed_wall_sec["0"]["final"]
        for first_final in (False, True):
            if first_final:
                args.observed_wall_sec["0"]["final"] = True
            with self.assertRaisesRegex(ValueError, "incomplete"):
                dispatch.finish(args)
            self.assertEqual(dispatch.completed(self.scip, self.plan), [])
            with self.assertRaises(FileNotFoundError):
                dispatch.admit_stage("aggregate", "pin", [[0, 1, 1]])
            self.assertEqual(dispatch.check_admission(args)["allocations"], self.plan["allocations"])
        suite.finish_stage.assert_not_called()
        dispatch.finish(self.request(self.scip, 598))
        self.assertEqual(dispatch.admission("aggregate", "pin", [[0, 1, 1]])["spent_sec"], 100784)

    def test_revocation_of_finality_is_sticky_even_without_wall_change(self):
        args = self.request(self.scip, 598)
        dispatch.finish(args)
        for retry in (self.request(self.scip, 598, final=False), args):
            with self.assertRaisesRegex(ValueError, "contradiction"):
                dispatch.finish(retry)
            with self.assertRaisesRegex(ValueError, "contradiction"):
                dispatch.admit_stage("aggregate", "pin", [[0, 1, 1]])
        evidence = json.loads((self.stage / "contradiction.failure").read_bytes())
        self.assertFalse(evidence["0"]["incoming"]["final"])
        self.assertTrue(evidence["0"]["previous"]["final"])

    def test_provisional_high_water_cannot_hide_changed_final_attestation(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            dispatch.finish(self.request(self.scip, 598, final=False))
        dispatch.finish(self.request(self.scip, 597))
        dispatch.finish(self.request(self.scip, 597))
        self.assert_stored(self.request(self.scip, 598), 597)
        self.assertEqual(dispatch._stage_inputs("aggregate", "pin")["spent_sec"], 100784)
        with self.assertRaisesRegex(ValueError, "contradiction"):
            dispatch.finish(self.request(self.scip, 597.5))
        self.assert_stored(self.request(self.scip, 598), 597)
        with self.assertRaisesRegex(ValueError, "contradiction"):
            dispatch.admit_stage("aggregate", "pin", [[0, 1, 1]])
        evidence = json.loads((self.stage / "contradiction.failure").read_bytes())
        self.assertEqual(evidence["0"]["previous"]["attested_final_wall_sec"], 597)
        self.assertEqual(evidence["0"]["incoming"]["observed_wall_sec"], 597.5)

    def test_stage4_correction_blocks_100799_aggregate(self):
        self.assert_aggregate_rejected(598.5, 0)
        self.assertEqual(self.plan["spent_sec"] + 4 * (598.5 + 598) + 15, 100801)
        with self.assertRaisesRegex(ValueError, "contradiction"):
            dispatch.completed(self.scip, self.plan)

    def test_late_exit_142_blocks_aggregate_settlement(self):
        self.assert_aggregate_rejected(598, 142)

    def assert_retry_rejected(self, wall, code):
        correction = self.request(self.scip, wall, code)
        a, b = self.overlap(self.request(self.highs, 95920), correction)
        a.result()
        with self.assertRaisesRegex(ValueError, "over-budget"):
            b.result()
        with self.assertRaisesRegex(ValueError, "contradiction"):
            dispatch.finish(self.request(self.scip, 588))
        self.assert_stored(correction, wall)
        self.assertFalse((self.stage / "settlement.json").exists())
        with self.assertRaises(FileNotFoundError):
            dispatch.admit_stage("aggregate", "pin", [[0, 1, 1]])
        self.assertFalse((self.root / "aggregate").exists())
        suite.finish_stage.assert_not_called()

    def test_stage3_retry_cannot_drop_100808_and_settle_at_100744(self):
        self.assert_retry_rejected(604, 0)
        self.assertEqual(self.plan["spent_sec"] + 4 * (604 + 598), 100808)
        with self.assertRaisesRegex(ValueError, "contradiction"):
            dispatch.completed(self.scip, self.plan)

    def test_stage3_retry_cannot_drop_failed_exit(self):
        self.assert_retry_rejected(588, 142)

    def test_evidence_survives_rejected_predecessor_and_admission_checks(self):
        marker = self.root / self.highs / "interrupted.partial"
        marker.touch()
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            dispatch.finish(self.request(self.scip, 598))
        marker.unlink()
        failed = self.request(self.scip, 588, 142)
        failed.admission = "stale"
        with self.assertRaisesRegex(ValueError, "admission mismatch"):
            dispatch.finish(failed)
        with self.assertRaisesRegex(ValueError, "contradiction"):
            dispatch.finish(self.request(self.scip, 588))
        self.assert_stored(self.request(self.scip, 598, 142), 598)
        suite.finish_stage.assert_not_called()

    def test_clean_correction_after_sealing_never_republishes(self):
        a, b = self.overlap(self.request(self.scip, 588), self.request(self.scip, 598),
                            during_seal=True)
        a.result()
        with self.assertRaisesRegex(ValueError, "contradiction"):
            b.result()
        with self.assertRaisesRegex(ValueError, "contradiction"):
            dispatch.finish(self.request(self.scip, 588))
        suite.finish_stage.assert_called_once_with(self.out, self.scip, 100744)
        seal = (self.out / f"{self.scip}.json").read_bytes()
        record = json.loads((self.stage / "settlement.json").read_bytes())
        self.assertEqual(record["seal"], dispatch.digest(seal))
        self.assertEqual(record["spent_sec"], 100744)
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            dispatch.admit_stage("aggregate", "pin", [[0, 1, 1]])

    def test_lower_final_retry_is_also_a_contradiction(self):
        a, b = self.overlap(self.request(self.scip, 598), self.request(self.scip, 588),
                            during_seal=True)
        a.result()
        with self.assertRaisesRegex(ValueError, "contradiction"):
            b.result()
        suite.finish_stage.assert_called_once_with(self.out, self.scip, 100784)
        with self.assertRaisesRegex(ValueError, "contradiction"):
            dispatch._stage_inputs("aggregate", "pin")

    def test_single_observation_read_and_immutable_seal_on_retry(self):
        path = self.stage / "observed-wall.json"
        read, reads = Path.read_bytes, []

        def track(file):
            if file == path:
                reads.append(file)
            return read(file)

        args = self.request(self.scip, 588)
        with patch.object(Path, "read_bytes", track):
            dispatch.finish(args)
        self.assertEqual(reads, [path])
        record = (self.stage / "settlement.json").read_bytes()
        self.assertEqual(json.loads(record)["observed_wall_sha256"], dispatch.digest(path.read_bytes()))
        seal = self.out / f"{self.scip}.json"
        changed = seal.read_bytes() + b" "
        seal.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "^changed settlement$"):
            dispatch.finish(args)
        self.assertEqual(seal.read_bytes(), changed)
        self.assertEqual((self.stage / "settlement.json").read_bytes(), record)
        suite.finish_stage.assert_called_once()

    def test_shared_reads_and_exclusive_publication(self):
        args = self.request(self.scip, 588)
        flock, modes = fcntl.flock, []

        def track(file, mode):
            if Path(file.name) == self.root / ".ledger.lock":
                modes.append(mode)
            flock(file, mode)

        with patch.object(fcntl, "flock", track):
            dispatch._stage_inputs(self.scip, "pin")
            self.assertEqual(dispatch.check_admission(args), self.plan)
            self.assertTrue(dispatch.completed(self.highs, self.highs_plan))
        self.assertEqual(modes, [fcntl.LOCK_SH, fcntl.LOCK_SH, fcntl.LOCK_SH | fcntl.LOCK_NB])

        save = dispatch.save

        def publish(path, record):
            self.assertEqual(dispatch.completed(self.highs, self.highs_plan), [])
            save(path, record)

        with patch.object(dispatch, "save", side_effect=publish) as publish_mock:
            dispatch.finish(args)
            geometry = [[0, 1, 1]]
            with self.assertRaisesRegex(ValueError, "stage changed"):
                dispatch.admit_stage("aggregate", "pin", geometry, "stale")
            self.assertFalse((self.root / "aggregate").exists())
            dispatch.admit_stage("aggregate", "pin", geometry)
        self.assertEqual([c.args[0].name for c in publish_mock.call_args_list],
                         ["settlement.json", "admission.json"])


@unittest.skipUnless(sys.platform == "linux", "Linux prctl and /proc are required")
class ProcessTreeTests(unittest.TestCase):
    # Real parent, --pool CLI and spawn initializer. Only allocation I/O and
    # the one scheduled item are replaced. No solver is imported or launched.
    sleeper = """
import ctypes, os, signal, subprocess, sys, time
from pathlib import Path
from experiments import dispatch_or_upgrade_cluster as d
cap = int(os.environ["OR_TEST_CAP_SEC"])
case = os.environ["OR_TEST_CASE"]

def report(name):
    death = ctypes.c_int()
    if ctypes.CDLL(None).prctl(2, ctypes.byref(death), 0, 0, 0) != 0:  # PR_GET_PDEATHSIG
        raise OSError("cannot read parent death signal")
    d.save(Path(name), [os.getpid(), os.getppid(), death.value,
                        signal.getitimer(signal.ITIMER_REAL)[0], os.getpgrp()])

if __name__ == "__mp_main__" and case == "delayed":
    # spawn imports the main module before it can enter the initializer.
    report("worker")
    time.sleep(30)
    Path("late").touch()

def check(args):
    report("pool")
    args.release_ok_sha256 = "offline"
    args.task_id = os.environ["SCHEDULEURM_TASK_ID"]
    return dict(n_target=48, total=1), "offline"

def sleep_item(*args):
    report("worker")
    if case == "descendant":
        child = subprocess.Popen(["/bin/sh", "-c", "trap '' TERM; sleep 30; touch late"])
        d.save(Path("descendant"), [child.pid, os.getpgid(child.pid)])
        child.wait()
    if case == "complete":
        return
    time.sleep(30)
    Path("late").touch()

if __name__ == "__main__":
    d.LEDGER = Path.cwd()
    if "--pool" in sys.argv:
        d._check_allocation, d._run_item = check, sleep_item
        d.main()
    else:
        (d.LEDGER / "aggregate").mkdir()
        d.save(d.LEDGER / "aggregate/start-0.json", dict(release_ok_sha256="offline", task_id="t1"))
        cmd = [sys.executable, "-B", __file__, "--shard",
               "--stage", "aggregate", "--start", "0", "--end", "1", "--workers", "1",
               "--allocation-plan", d.encode([[0, 1, 1, cap]]).decode()]
        began = d._allocation_began(time.monotonic())
        d.save(Path("began"), [began, os.getpid(), os.getpgrp()])
        d._run_guarded(cmd, began, dict(cap_sec=cap, success=False))
"""

    @staticmethod
    def live(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1][0] != "Z"
        except FileNotFoundError:
            return False

    def exercise(self, signum, case="worker", *, outer=False):
        cap = dispatch.MIN_CAP_SEC + 2  # Three seconds for spawn even on a cold interpreter.
        deadline = cap - dispatch.SUPERVISOR_SLACK_SEC
        # Adopt and reap only this pool's orphans, including the spawn tracker.
        libc = ctypes.CDLL(None)
        prior = ctypes.c_int()
        self.assertEqual(libc.prctl(37, ctypes.byref(prior), 0, 0, 0), 0)
        self.assertEqual(libc.prctl(36, 1, 0, 0, 0), 0)  # PR_SET_CHILD_SUBREAPER
        self.addCleanup(libc.prctl, 36, prior.value, 0, 0, 0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            driver = root / "driver.py"
            driver.write_text(self.sleeper)
            env = dict(os.environ, PYTHONPATH=str(dispatch.ROOT), OR_TEST_CAP_SEC=str(cap),
                       OR_TEST_CASE=case, SCHEDULEURM_TASK_ID="t1")
            cmd = [sys.executable, "-B", str(driver)]
            if outer:
                with patch.object(dispatch, "environment", return_value=cmd):
                    batch = dispatch.batch_command("aggregate", 48, "pin", "admission", [[0, 1, 1, cap]])
                template = batch[batch.index("--cmd-template") + 1]
                cmd = ["bash", "-c", template.format(start=0, end=1, workers=1) + "; exit $?"]
            with (root / "stderr").open("w") as log:
                parent = subprocess.Popen(cmd, cwd=root, env=env, start_new_session=True, stderr=log)
            try:
                limit = time.monotonic() + deadline + 1
                ready = "descendant" if case == "descendant" else "worker"
                while not (root / ready).exists():
                    self.assertIsNone(parent.poll(), (root / "stderr").read_text())
                    self.assertLess(time.monotonic(), limit)
                    time.sleep(.005)
                began, shard, shard_group = json.loads((root / "began").read_bytes())
                pool, guard, psig, ptimer, pgid = json.loads((root / "pool").read_bytes())
                worker, wppid, wsig, wtimer, group = json.loads((root / "worker").read_bytes())
                self.assertEqual((wppid, psig, group), (pool, signal.SIGKILL, pgid))
                if outer:
                    self.assertEqual(shard_group, pgid)
                if case == "complete":
                    self.assertEqual(parent.wait(timeout=3), 0)
                    return
                self.assertEqual(os.getpgid(guard), pgid)
                self.assertTrue(os.path.samefile(f"/proc/{pgid}/exe", "/usr/bin/timeout"))
                watched = [guard, pool, worker]
                if case == "delayed":
                    self.assertEqual((wsig, wtimer), (0, 0.))
                else:
                    self.assertEqual(wsig, signal.SIGKILL)
                    self.assertTrue(0 < wtimer <= ptimer <= cap - dispatch.SUPERVISOR_SLACK_SEC)
                if case == "descendant":
                    descendant, group = json.loads((root / "descendant").read_bytes())
                    self.assertEqual(group, pgid)
                    watched.append(descendant)
                time.sleep(.05)
                sent = time.monotonic()
                os.kill(shard, signum)
                while any(self.live(pid) for pid in watched):
                    self.assertLess(time.monotonic(), began + deadline + 1.)
                    time.sleep(.005)
                elapsed = time.monotonic() - began
                if signum == signal.SIGKILL:
                    self.assertLess(time.monotonic() - sent, .4)
                    self.assertLess(elapsed, deadline)
                else:
                    if not outer:
                        self.assertIsNone(parent.poll())
                    self.assertGreaterEqual(elapsed, deadline - .05)
                self.assertLess(elapsed, cap)
                self.assertFalse((root / "late").exists())
            finally:
                if not outer:
                    parent.kill()
                parent.wait(timeout=2)
                if (root / "pool").exists():
                    pgid = json.loads((root / "pool").read_bytes())[-1]
                    self.assertNotEqual(pgid, os.getpgrp())
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        while True:
                            os.waitpid(-pgid, 0)
                    except ChildProcessError:
                        pass

    def test_parent_sigkill_kills_pool_and_spawned_worker_immediately(self):
        self.exercise(signal.SIGKILL)

    def test_parent_sigstop_leaves_independent_kernel_deadline(self):
        self.exercise(signal.SIGSTOP)
        self.exercise(signal.SIGSTOP, outer=True)

    def test_sigkill_cannot_leave_an_ordinary_worker_descendant(self):
        for outer in (False, True):
            with self.subTest(outer=outer):
                self.exercise(signal.SIGKILL, "descendant", outer=outer)

    def test_sigkill_before_spawn_initializer_kills_delayed_worker(self):
        for outer in (False, True):
            with self.subTest(outer=outer):
                self.exercise(signal.SIGKILL, "delayed", outer=outer)

    def test_normal_pool_and_tracker_exit_cleanly(self):
        self.exercise(None, "complete", outer=True)

    def test_child_refuses_changed_parent_during_spawn(self):
        code = """from experiments import dispatch_or_upgrade_cluster as d
import os, time
d._arm_child(-1, os.getpid(), time.monotonic(), 10)"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=dispatch.ROOT,
                                timeout=3, start_new_session=True)
        self.assertEqual(result.returncode, 124)

    def test_exhausted_epoch_exits_before_allocation_io(self):
        command = [sys.executable, "-B", dispatch.__file__, "--shard", "--stage", "aggregate",
                   "--start", "0", "--end", "1", "--workers", "1",
                   "--allocation-plan", "[[0,1,1,16]]"]
        result = subprocess.run(command, start_new_session=True, timeout=3, capture_output=True,
                                env=dict(os.environ, OR_ALLOCATION_STARTED_AT=str(time.time() - 12)))
        self.assertEqual(result.returncode, 124, result.stderr)

    def test_dry_run_shell_syntax(self):
        for n in (32, 48):
            plan = json.loads(subprocess.check_output(
                [sys.executable, "-B", dispatch.__file__, "--dry-run", "--n-target", str(n)]))
            for stage_name, batch in plan["commands"].items():
                template = batch[batch.index("--cmd-template") + 1]
                tokens = shlex.split(template)
                supervisor_body = tokens[2]
                shard_args = tokens[7:]
                env_name = "p3-scip-py310" if stage_name == "stage4-target-scip" else "bmp-py310-20261129"
                expected_py = f"/home/zhengliang01/scheduleurm_work/conda_envs/{env_name}/bin/python"
                self.assertIn("/usr/bin/timeout --kill-after=1 -s TERM", template)
                self.assertNotIn("/usr/bin/python3", template)
                self.assertIn(f"clock_py={expected_py};", supervisor_body)
                self.assertIn('test -x /usr/bin/timeout && test -x "$clock_py" || exit 127;', supervisor_body)
                self.assertIn(expected_py, shard_args)
                self.assertNotIn("--foreground", template)
                self.assertIn("--wait-for-file-template", batch)
                for cmd in (template, supervisor_body):
                    subprocess.run(["/bin/sh", "-n", "-c", cmd], check=True)
                # Verify installed scheduleurm inject_python_u does not corrupt supervisor tests.
                if dispatch.SKILL.is_dir():
                    sys.path.insert(0, str(dispatch.SKILL))
                    try:
                        from scheduler_launch.command import inject_python_u
                    finally:
                        sys.path.remove(str(dispatch.SKILL))
                    rewritten = inject_python_u(template)
                    rewritten_tokens = shlex.split(rewritten)
                    self.assertEqual(rewritten_tokens[2], supervisor_body)
                    self.assertIn("-u", rewritten_tokens[7:])
                    for shell_cmd in (["/bin/sh", "-n", "-c"], ["/bin/bash", "--posix", "-n", "-c"]):
                        subprocess.run([*shell_cmd, rewritten], check=True)
                        subprocess.run([*shell_cmd, rewritten_tokens[2]], check=True)

    def test_stopped_shard_cannot_exceed_last_16_seconds_including_scheduler_delay(self):
        spent = 96000 + 2 * 4 * 598
        cap = dispatch.worker_cap_sec(spent, 1, 1, 1)
        self.assertEqual((spent, cap), (100784, 16))
        sleeper = 'echo started; kill -STOP $$; sleep 30'
        with patch.object(dispatch, "environment", return_value=["/bin/sh", "-c", sleeper]):
            batch = dispatch.batch_command("aggregate", 48, "pin", "admission", [[0, 1, 1, cap]])
        template = batch[batch.index("--cmd-template") + 1]
        command = template.format(start=0, end=1, workers=1)
        for delay in (2., 10.):
            with self.subTest(delay=delay), tempfile.TemporaryDirectory() as tmp:
                env = dict(os.environ, STATUS=str(Path(tmp) / "status"))
                # Model both sources of delay. One starts after setsid (the
                # session leader clock), the other precedes even log open.
                before_shell = delay == 2.
                began = time.monotonic()
                if before_shell:
                    time.sleep(delay)
                    env["OR_ALLOCATION_STARTED_AT"] = str(time.time() - (time.monotonic() - began))
                    prefix = ""
                else:
                    env.pop("OR_ALLOCATION_STARTED_AT", None)
                    prefix = f"sleep {delay}; "
                wrapper = (prefix + command
                           + '; rc=$?; printf "%s" "$rc" > "$STATUS.tmp"; '
                             'mv "$STATUS.tmp" "$STATUS"; exit "$rc"')
                result = subprocess.run(["bash", "-c", wrapper], cwd=dispatch.ROOT, env=env,
                                        capture_output=True, timeout=cap, start_new_session=True)
                duration = time.monotonic() - began
                self.assertEqual(result.returncode, 124, result.stderr)
                self.assertEqual(Path(env["STATUS"]).read_text(), "124")
                self.assertEqual(result.stdout, b"started\n" if delay == 2. else b"")
                self.assertLessEqual(duration, cap)
                self.assertLessEqual(spent + math.ceil(duration), dispatch.BUDGET_SEC)
                self.assertLess(duration, cap - dispatch.LAUNCH_BOOKKEEPING_SLACK_SEC + 1.5)

    def test_offline_shell_supervisor_uses_exact_slot_cap(self):
        self.assertTrue(os.access("/usr/bin/timeout", os.X_OK))
        witness = """import json, os, sys
from pathlib import Path
def argv(pid):
    return Path(f"/proc/{pid}/cmdline").read_bytes().decode().split(chr(0))[:6]
print(json.dumps([argv(os.getpgrp()), argv(os.getppid()), sys.argv[-6:]]))"""
        with patch.object(dispatch, "environment", return_value=[sys.executable, "-B", "-c", witness]):
            batch = dispatch.batch_command("stage3-target-highs", 48, "pin", "admission",
                                           [[0, 120, 2, 16], [120, 480, 6, 17]], slots=8)
        template = batch[batch.index("--cmd-template") + 1]
        self.assertIn("/usr/bin/timeout --kill-after=1 -s TERM", template)
        self.assertIn(shlex.quote(sys.executable), template)
        for cmd in (template, shlex.split(template)[2]):
            subprocess.run(["/bin/sh", "-n", "-c", cmd], check=True)
        commands_to_test = [(template, False)]
        if dispatch.SKILL.is_dir():
            sys.path.insert(0, str(dispatch.SKILL))
            try:
                from scheduler_launch.command import inject_python_u
            finally:
                sys.path.remove(str(dispatch.SKILL))
            commands_to_test.append((inject_python_u(template), True))
        for tpl, rewritten in commands_to_test:
            for shell_bin in (["/bin/sh", "-c"], ["/bin/bash", "--posix", "-c"]):
                for a, b, workers, cap in [(0, 2, 2, 16), (2, 8, 6, 17), (0, 2, 3, None)]:
                    command = tpl.replace("{start}", str(a)).replace("{end}", str(b))
                    command = command.replace("{workers}", str(workers))
                    p = subprocess.run([*shell_bin, command], cwd=dispatch.ROOT, capture_output=True,
                                       start_new_session=True, timeout=3)
                    if cap is None:
                        self.assertEqual(p.returncode, 125)
                        continue
                    self.assertEqual(p.returncode, 0, p.stderr)
                    supervisor, early, args = json.loads(p.stdout)
                    self.assertEqual(early, supervisor)
                    self.assertEqual(supervisor[:4], ["/usr/bin/timeout", "--kill-after=1", "-s", "TERM"])
                    self.assertTrue(cap - 6 < float(supervisor[4]) <= cap - 5)
                    self.assertEqual(supervisor[5], sys.executable)
                    self.assertEqual(args, ["--start", str(60 * a), "--end", str(60 * b),
                                            "--workers", str(workers)])
