"""Offline dispatcher tests. All scheduler and transport processes are mocked."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import shlex
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import dispatch_or_upgrade_cluster as dispatch
from experiments import run_or_upgrade_suite as suite


def proposal(geometry):
    return dict(total_items=480, plan=[dict(start=a, end=b, workers=w) for a, b, w in geometry])


class AdmissionTests(unittest.TestCase):
    stage = "stage3-target-highs"
    inputs = dict(stage=stage, n_target=48, total=480, spent_sec=99800, prior="prior", release="pin")

    def test_uniform_and_mixed_infeasible_plans_never_open_the_stage(self):
        # The two cpu-plan outputs for live free cores [16]*6 and [14,6,22,6,22,22].
        cases = [
            ([(i, i + 80, 16) for i in range(0, 480, 80)], [10] * 6),
            ([(0, 73, 13), (73, 104, 6), (104, 219, 20), (219, 250, 6),
              (250, 365, 20), (365, 480, 20)], [11, 10, 11, 10, 11, 11]),
        ]
        for geometry, caps in cases:
            self.assertEqual([1000 * (b - a) // (480 * w) for a, b, w in geometry], caps)
            args = ["dispatch", "--stage", self.stage]
            with (self.subTest(caps=caps), tempfile.TemporaryDirectory() as tmp,
                  patch.object(dispatch, "LEDGER", Path(tmp)),
                  patch.object(dispatch, "verify_release"),
                  patch.object(dispatch, "_stage_inputs_locked", return_value=self.inputs),
                  patch.object(dispatch, "release_archive", return_value=(b"", "pin")),
                  patch.object(dispatch.subprocess, "check_output", side_effect=[
                      dispatch.encode(self.inputs), dispatch.encode(proposal(geometry))]) as query,
                  patch.object(dispatch.subprocess, "run") as launch):
                with (patch.object(sys, "argv", args + ["--submit"]),
                      self.assertRaisesRegex(ValueError, "insufficient worker-seconds")):
                    dispatch.main()
                self.assertEqual(query.call_count, 2)
                self.assertIn("--stage-inputs", query.call_args_list[0].args[0][-1])
                self.assertEqual(query.call_args_list[1].args[0], dispatch.cpu_plan_command(480))
                launch.assert_not_called()
                with (patch.object(sys, "argv", args + ["--admit", "--release", "pin",
                                                         "--geometry", json.dumps(geometry)]),
                      self.assertRaisesRegex(ValueError, "insufficient worker-seconds")):
                    dispatch.main()
                self.assertFalse((Path(tmp) / self.stage).exists())

    def test_missing_malformed_overlapping_and_partial_plans(self):
        for geometry in (None, [], [(0, 479, 1)], [(1, 480, 1)], [(0, 481, 1)],
                         [(0, 100, 1), (101, 480, 1)], [(0, 110, 1), (109, 480, 1)],
                         [(0, 480, 0)], [(0, 480, True)], [(0, 480, 1.0)], [(0, 480)]):
            with self.subTest(geometry=geometry), self.assertRaises(ValueError):
                dispatch.allocation_plan(99800, 480, geometry)

    def test_admitted_partition_binds_startup_caps_and_command(self):
        geometry = [[0, 240, 10], [240, 480, 10]]
        plan = dict(self.inputs, geometry=geometry)
        pin = dispatch.digest(dispatch.encode(plan))
        with (tempfile.TemporaryDirectory() as tmp, patch.object(dispatch, "LEDGER", Path(tmp)),
              patch.object(dispatch, "_stage_inputs_locked", return_value=self.inputs),
              patch.object(dispatch, "verify_release"), patch("builtins.print"),
              patch.object(dispatch.subprocess, "check_output", side_effect=[
                  dispatch.encode(self.inputs), dispatch.encode(proposal(geometry[::-1])),
                  dispatch.encode(plan)]) as query,
              patch.object(dispatch.subprocess, "run") as launch):
            dispatch._submit(self.stage, "pin")
            remote_args = shlex.split(query.call_args_list[-1].args[0][-1])
            with patch.object(sys, "argv", remote_args[remote_args.index(dispatch.SCRIPT):]):
                dispatch.main()
            args = SimpleNamespace(stage=self.stage, admission=pin, release="pin")
            self.assertEqual(dispatch.check_admission(args), plan)
            command = launch.call_args.args[0]
            self.assertIn("submit-cpu-batch", command)
            self.assertIn(",".join(dispatch.NODES), command)
            template = shlex.split(command[command.index("--cmd-template") + 1])
            self.assertEqual(template[template.index("--admission") + 1], pin)
            self.assertEqual(json.loads(template[template.index("--allocation-plan") + 1]),
                             [[0, 240, 10, 50], [240, 480, 10, 50]])
            path = Path(tmp) / self.stage / "admission.json"
            plan["geometry"][0][2] = 11
            path.write_bytes(dispatch.encode(plan))
            with self.assertRaisesRegex(ValueError, "admission mismatch"):
                dispatch.check_admission(args)

    def test_finish_forwards_scheduler_observations(self):
        obs = {"0": dict(observed_wall_sec=123.4, exit_code=0),
               "240": dict(observed_wall_sec=567.8, exit_code=142)}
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
        self.plan = self.publish(self.scip, [[0, 96, 4], [96, 192, 4]], [588, 604])
        self.assertEqual(self.plan["spent_sec"], 96000)
        self.stage = self.root / self.scip
        suite.finish_stage.reset_mock()

    @staticmethod
    def seal(root, name, spent):
        data = dict(stage=name, n_target=48, micro=False, spent_sec=spent)
        suite._save(root / f"{name}.json", dispatch.encode(data))
        return data

    def publish(self, name, geometry, walls):
        plan = dispatch.admit_stage(name, "pin", geometry)
        stage = self.root / name
        completed = []
        for (start, end, workers), wall in zip(geometry, walls):
            width = end - start
            cap = dispatch.worker_cap_sec(plan["spent_sec"], plan["total"], width, workers)
            row = dict(start=start, end=end, workers=workers, cap_sec=cap, success=False,
                       admission=dispatch.digest(dispatch.encode(plan)))
            dispatch.save(stage / f"start-{start}.json", row)
            row["cap_sec"] = dispatch.worker_cap_sec(
                plan["spent_sec"], plan["total"], width, workers, completed)
            elapsed = wall - dispatch.SHUTDOWN_MARGIN_SEC
            with patch.object(dispatch, "time", SimpleNamespace(monotonic=lambda: elapsed)):
                dispatch._publish_shard(stage / f"done-{start}.json", 0., dict(row, success=True))
            completed.append((width, wall * workers))
        return plan

    def request(self, stage, wall, code=0):
        updates = {"0": dict(observed_wall_sec=wall, exit_code=code)}
        if stage == self.scip:
            updates["96"] = dict(observed_wall_sec=604, exit_code=0)
        return SimpleNamespace(stage=stage, release="pin", admission=None, observed_wall_sec=updates)

    def overlap(self, first, second, *, during_seal=False):
        """Require real kernel contention while the first transaction owns the ledger."""
        paused, waiting = Event(), Event()
        flock = fcntl.flock
        owner, method = (suite, "finish_stage") if during_seal else (dispatch, "_charges")
        original = getattr(owner, method)

        def pause(*args):
            if not paused.is_set():
                paused.set()
                self.assertTrue(waiting.wait(3))
            return original(*args)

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
        dispatch.finish(self.request(self.scip, 592))
        aggregate = self.publish("aggregate", [[0, 1, 1]], [15])
        self.assertEqual(aggregate["spent_sec"] + 15, 100799)
        suite.finish_stage.reset_mock()
        correction = self.request(self.scip, wall, code)
        a, b = self.overlap(correction, self.request("aggregate", 15))
        with self.assertRaisesRegex(ValueError, "incomplete" if code else "changed settlement"):
            a.result()
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            b.result()
        self.assertEqual(json.loads((self.stage / "observed-wall.json").read_bytes()),
                         correction.observed_wall_sec)
        self.assertFalse((self.root / "aggregate/settlement.json").exists())
        self.assertFalse((self.out / "aggregate.json").exists())
        suite.finish_stage.assert_not_called()

    def test_stage4_correction_blocks_100799_aggregate(self):
        self.assert_aggregate_rejected(592.5, 0)
        charges = dispatch.completed(self.scip, self.plan)
        self.assertEqual(self.plan["spent_sec"] + sum(c for _, c in charges) + 15, 100801)

    def test_late_exit_142_blocks_aggregate_settlement(self):
        self.assert_aggregate_rejected(592, 142)

    def assert_retry_rejected(self, wall, code):
        correction = self.request(self.scip, wall, code)
        a, b = self.overlap(self.request(self.highs, 95920), correction)
        a.result()
        with self.assertRaisesRegex(ValueError, "over-budget"):
            b.result()
        with self.assertRaisesRegex(ValueError, "over-budget"):
            dispatch.finish(self.request(self.scip, 588))
        self.assertEqual(json.loads((self.stage / "observed-wall.json").read_bytes()),
                         correction.observed_wall_sec)
        self.assertFalse((self.stage / "settlement.json").exists())
        with self.assertRaises(FileNotFoundError):
            dispatch.admit_stage("aggregate", "pin", [[0, 1, 1]])
        self.assertFalse((self.root / "aggregate").exists())
        suite.finish_stage.assert_not_called()

    def test_stage3_retry_cannot_drop_100808_and_settle_at_100768(self):
        self.assert_retry_rejected(598, 0)
        charges = dispatch.completed(self.scip, self.plan)
        self.assertEqual(self.plan["spent_sec"] + sum(c for _, c in charges), 100808)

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
        with self.assertRaisesRegex(ValueError, "incomplete"):
            dispatch.finish(self.request(self.scip, 588))
        self.assertEqual(json.loads((self.stage / "observed-wall.json").read_bytes()),
                         self.request(self.scip, 598, 142).observed_wall_sec)
        suite.finish_stage.assert_not_called()

    def test_clean_correction_after_sealing_never_republishes(self):
        a, b = self.overlap(self.request(self.scip, 588), self.request(self.scip, 592),
                            during_seal=True)
        a.result()
        with self.assertRaisesRegex(ValueError, "^changed settlement$"):
            b.result()
        with self.assertRaisesRegex(ValueError, "^changed settlement$"):
            dispatch.finish(self.request(self.scip, 588))
        suite.finish_stage.assert_called_once_with(self.out, self.scip, 100768)
        seal = (self.out / f"{self.scip}.json").read_bytes()
        record = json.loads((self.stage / "settlement.json").read_bytes())
        self.assertEqual(record["seal"], dispatch.digest(seal))
        self.assertEqual(record["spent_sec"], 100768)
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            dispatch.admit_stage("aggregate", "pin", [[0, 1, 1]])

    def test_clean_higher_wall_first_makes_lower_retry_idempotent(self):
        a, b = self.overlap(self.request(self.scip, 592), self.request(self.scip, 588),
                            during_seal=True)
        a.result()
        b.result()
        suite.finish_stage.assert_called_once_with(self.out, self.scip, 100784)
        self.assertEqual(dispatch._stage_inputs("aggregate", "pin")["spent_sec"], 100784)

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
