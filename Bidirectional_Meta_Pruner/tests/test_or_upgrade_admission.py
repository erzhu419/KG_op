"""Offline dispatcher tests. All scheduler and transport processes are mocked."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import fcntl
import json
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

    def test_admitted_partition_binds_startup_caps_and_command(self):
        slots = [[0, 2, 2], [2, 4, 2], [4, 5, 1], [5, 6, 1], [6, 7, 1], [7, 8, 1]]
        geometry = [[60 * a, 60 * b, w] for a, b, w in slots]
        plan = dict(self.inputs, geometry=geometry, allocations=[[*g, 237] for g in geometry])
        pin = dispatch.digest(dispatch.encode(plan))
        with (tempfile.TemporaryDirectory() as tmp, patch.object(dispatch, "LEDGER", Path(tmp)),
              patch.object(dispatch, "_stage_inputs_locked", return_value=self.inputs),
              patch.object(dispatch, "verify_release"), patch("builtins.print"),
              patch.object(dispatch.subprocess, "check_output", side_effect=[
                  dispatch.encode(self.inputs), dispatch.encode(proposal(slots[::-1])),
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
                             plan["allocations"])
            self.assertEqual(query.call_args_list[1].args[0], dispatch.cpu_plan_command(8))
            self.assertEqual(command[command.index("--items") + 1], "8")
            self.assertEqual([i for a, b, w in plan["geometry"] for i in range(a, b)], list(range(480)))
            path = Path(tmp) / self.stage / "admission.json"
            plan["allocations"][0][3] += 1
            path.write_bytes(dispatch.encode(plan))
            with self.assertRaisesRegex(ValueError, "admission mismatch"):
                dispatch.check_admission(args)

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
        for (start, end, workers, cap), wall in zip(plan["allocations"], walls):
            row = dict(start=start, end=end, workers=workers, cap_sec=cap, success=False,
                       admission=dispatch.digest(dispatch.encode(plan)))
            dispatch.save(stage / f"start-{start}.json", row)
            elapsed = wall - dispatch.SHUTDOWN_MARGIN_SEC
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
        dispatch.finish(self.request(self.scip, 598))
        aggregate = self.publish("aggregate", [[0, 1, 1]], [15])
        self.assertEqual(aggregate["spent_sec"] + 15, 100799)
        suite.finish_stage.reset_mock()
        correction = self.request(self.scip, wall, code)
        a, b = self.overlap(correction, self.request("aggregate", 15))
        with self.assertRaisesRegex(ValueError, "contradiction"):
            a.result()
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            b.result()
        self.assertEqual(json.loads((self.stage / "observed-wall.json").read_bytes()),
                         correction.observed_wall_sec)
        self.assertFalse((self.root / "aggregate/settlement.json").exists())
        self.assertFalse((self.out / "aggregate.json").exists())
        suite.finish_stage.assert_not_called()

    def test_round_two_600_second_reservations_and_upward_correction(self):
        # Reproduce the old partition exactly for the accounting layer. The new
        # live planner additionally reserves 11 for aggregate, so now caps at 598.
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
        self.assertEqual(dispatch.worker_cap_sec(final, 1, 1, 1), 12)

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
        with self.assertRaisesRegex(ValueError, "over-budget"):
            dispatch.finish(self.request(self.scip, 588))
        self.assertEqual(json.loads((self.stage / "observed-wall.json").read_bytes()),
                         correction.observed_wall_sec)
        self.assertFalse((self.stage / "settlement.json").exists())
        with self.assertRaises(FileNotFoundError):
            dispatch.admit_stage("aggregate", "pin", [[0, 1, 1]])
        self.assertFalse((self.root / "aggregate").exists())
        suite.finish_stage.assert_not_called()

    def test_stage3_retry_cannot_drop_100808_and_settle_at_100744(self):
        self.assert_retry_rejected(604, 0)
        self.assertEqual(self.plan["spent_sec"] + 4 * (604 + 598), 100808)
        self.assertEqual(dispatch.completed(self.scip, self.plan), [])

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
        self.assertEqual(json.loads((self.stage / "observed-wall.json").read_bytes()),
                         self.request(self.scip, 598, 142).observed_wall_sec)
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

    def test_clean_higher_wall_first_makes_lower_retry_idempotent(self):
        a, b = self.overlap(self.request(self.scip, 598), self.request(self.scip, 588),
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


@unittest.skipUnless(sys.platform == "linux", "Linux prctl and /proc are required")
class ProcessTreeTests(unittest.TestCase):
    # Real parent, --pool CLI and spawn initializer. Only allocation I/O and
    # the one scheduled item are replaced. No solver is imported or launched.
    sleeper = """
import ctypes, os, signal, sys, time
from pathlib import Path
from experiments import dispatch_or_upgrade_cluster as d
cap = int(os.environ["OR_TEST_CAP_SEC"])
d.SHUTDOWN_MARGIN_SEC = cap - 1

def report(name):
    death = ctypes.c_int()
    if ctypes.CDLL(None).prctl(2, ctypes.byref(death), 0, 0, 0) != 0:  # PR_GET_PDEATHSIG
        raise OSError("cannot read parent death signal")
    d.save(Path(name), [os.getpid(), os.getppid(), death.value,
                        signal.getitimer(signal.ITIMER_REAL)[0]])

def check(args):
    report("pool")
    return dict(n_target=48, total=1), "offline"

def sleep_item(*args):
    report("worker")
    time.sleep(11.4)
    Path("late").touch()

if __name__ == "__main__":
    if "--pool" in sys.argv:
        d._check_allocation, d._run_item = check, sleep_item
        d.main()
    else:
        cmd = [sys.executable, "-B", __file__, "--shard",
               "--stage", "aggregate", "--start", "0", "--end", "1", "--workers", "1",
               "--allocation-plan", d.encode([[0, 1, 1, cap]]).decode()]
        began = time.monotonic()
        d.save(Path("began"), began)
        d._run_guarded(cmd, began, dict(cap_sec=cap, success=False))
"""

    @staticmethod
    def live(pid):
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1][0] != "Z"
        except FileNotFoundError:
            return False

    def exercise(self, signum, cap):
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
            env = dict(os.environ, PYTHONPATH=str(dispatch.ROOT), OR_TEST_CAP_SEC=str(cap))
            parent = subprocess.Popen([sys.executable, "-B", str(driver)], cwd=root, env=env)
            try:
                limit = time.monotonic() + 3
                while not (root / "worker").exists():
                    self.assertIsNone(parent.poll(), "worker failed to start")
                    self.assertLess(time.monotonic(), limit)
                    time.sleep(.005)
                began = json.loads((root / "began").read_bytes())
                pool, ppid, psig, ptimer = json.loads((root / "pool").read_bytes())
                worker, wppid, wsig, wtimer = json.loads((root / "worker").read_bytes())
                self.assertEqual((ppid, wppid, psig, wsig), (parent.pid, pool, signal.SIGKILL,
                                                           signal.SIGKILL))
                self.assertTrue(0 < wtimer <= ptimer <= 1.)
                time.sleep(.05)
                sent = time.monotonic()
                parent.send_signal(signum)
                while self.live(pool) or self.live(worker):
                    self.assertLess(time.monotonic(), began + 2.)
                    time.sleep(.005)
                elapsed = time.monotonic() - began
                if signum == signal.SIGKILL:
                    self.assertLess(time.monotonic() - sent, .4)
                    self.assertLess(elapsed, 1.)
                else:
                    self.assertIsNone(parent.poll())
                    self.assertGreaterEqual(elapsed, .95)
                self.assertLess(elapsed, cap)
                self.assertFalse((root / "late").exists())
            finally:
                parent.kill()
                parent.wait(timeout=2)
                if (root / "pool").exists():
                    pgid = json.loads((root / "pool").read_bytes())[0]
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
        self.exercise(signal.SIGKILL, 11)

    def test_parent_sigstop_leaves_independent_kernel_deadline(self):
        self.exercise(signal.SIGSTOP, 2)

    def test_child_refuses_changed_parent_during_spawn(self):
        code = """from experiments import dispatch_or_upgrade_cluster as d
import os, time
d._arm_child(-1, os.getpid(), time.monotonic(), 10)"""
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=dispatch.ROOT,
                                timeout=3, start_new_session=True)
        self.assertEqual(result.returncode, 124)

    def test_dry_run_shell_syntax(self):
        for n in (32, 48):
            plan = json.loads(subprocess.check_output(
                [sys.executable, "-B", dispatch.__file__, "--dry-run", "--n-target", str(n)]))
            for batch in plan["commands"].values():
                template = batch[batch.index("--cmd-template") + 1]
                self.assertIn("/usr/bin/timeout --kill-after=1 -s KILL", template)
                for cmd in (template, shlex.split(template)[2]):
                    subprocess.run(["/bin/sh", "-n", "-c", cmd], check=True)

    def test_stopped_shard_retains_exit_slack_under_external_supervision(self):
        sleeper = "import os, signal; os.kill(os.getpid(), signal.SIGSTOP)"
        with patch.object(dispatch, "environment", return_value=[sys.executable, "-B", "-c", sleeper]):
            batch = dispatch.batch_command("aggregate", 48, "pin", "admission", [[0, 1, 1, 2]])
        template = batch[batch.index("--cmd-template") + 1]
        command = template.format(start=0, end=1, workers=1)
        began = time.monotonic()
        result = subprocess.run(["/bin/sh", "-c", command], capture_output=True, timeout=3)
        self.assertLess(time.monotonic() - began, 2.)
        self.assertEqual(result.returncode, 124)  # inner GNU timeout expired

    def test_offline_shell_supervisor_uses_exact_slot_cap(self):
        self.assertTrue(os.access("/usr/bin/timeout", os.X_OK))
        witness = """import json, os, sys
from pathlib import Path
def argv(pid):
    return Path(f"/proc/{pid}/cmdline").read_bytes().decode().split(chr(0))[:6]
print(json.dumps([argv(os.getpgrp()), argv(os.getppid()), sys.argv[-6:]]))"""
        with patch.object(dispatch, "environment", return_value=[sys.executable, "-B", "-c", witness]):
            batch = dispatch.batch_command("stage3-target-highs", 48, "pin", "admission",
                                           [[0, 120, 2, 11], [120, 480, 6, 17]], slots=8)
        template = batch[batch.index("--cmd-template") + 1]
        self.assertIn("/usr/bin/timeout --kill-after=1 -s KILL", template)
        for cmd in (template, shlex.split(template)[2]):
            subprocess.run(["/bin/sh", "-n", "-c", cmd], check=True)
        for a, b, workers, cap in [(0, 2, 2, 11), (2, 8, 6, 17), (0, 2, 3, None)]:
            command = template.replace("{start}", str(a)).replace("{end}", str(b))
            command = command.replace("{workers}", str(workers))
            p = subprocess.run(["/bin/sh", "-c", command], capture_output=True, timeout=3)
            if cap is None:
                self.assertEqual(p.returncode, 125)
                continue
            self.assertEqual(p.returncode, 0, p.stderr)
            supervisor, early, args = json.loads(p.stdout)
            self.assertEqual(supervisor, ["/usr/bin/timeout", "--kill-after=1", "-s", "KILL",
                                          str(cap), "/usr/bin/timeout"])
            self.assertEqual(early, ["/usr/bin/timeout", "--foreground", "-s", "KILL",
                                     str(cap - 1), sys.executable])
            self.assertEqual(args, ["--start", str(60 * a), "--end", str(60 * b),
                                    "--workers", str(workers)])
