"""Offline dispatcher tests. All scheduler and transport processes are mocked."""
import json
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import dispatch_or_upgrade_cluster as dispatch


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
                  patch.object(dispatch, "_stage_inputs", return_value=self.inputs),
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
              patch.object(dispatch, "_stage_inputs", return_value=self.inputs),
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
