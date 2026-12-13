"""Non-formal, single-worker regression tests for the OR v2 delivery contract."""
import base64
from dataclasses import asdict, replace
from hashlib import sha256
import zlib
from fractions import Fraction
from functools import partial
from itertools import chain, repeat
import json
import math
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
import warnings
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import dispatch_or_upgrade_cluster as dispatch
from experiments import run_or_upgrade_suite as suite
from src.benchmarks import first_delivery_runner as fd
from src.benchmarks import solver_backends as sb
from src.benchmarks.optionc_loose_lp_families import MCNFInstance
from src.benchmarks.public_or_topologies import generate_public_mcnf_instance
from src.stalactite import or_upgrade as upgrade


def toy():
    # Sending one unit costs 99. Outsourcing it costs 100.
    return MCNFInstance("toy", 999000, 2, 1, 1, np.array([0]), np.array([1]),
                        np.array([98.]), np.array([1.]), np.array([2.]), np.array([0]),
                        np.array([1]), np.array([1.]), 100.)


def trace(**kwargs):
    return sb._Trace("highs", 0, 1., start=0., inst=toy(), **kwargs)


class DeliveryTests(unittest.TestCase):
    def test_audit_vector_constraints_and_exact_price(self):
        check = sb.verify_mcnf_primal_solution
        for cols in ([], [1, 1], [1, 1, 0, 0], [1, np.nan, 0], [1, np.inf, 0],
                     [1.1, 1, 0], [2, 0, 1], [0, 1, 0], [1, 1.01, 0],
                     [1, -.01, 1.01], [1, 1.01, -.01]):
            with self.subTest(cols=cols):
                self.assertFalse(check(toy(), cols)["primal_verified"])
        self.assertFalse(check(toy(), [1, 1, 0], [0], [0])["valid"])
        cap = replace(toy(), arc_cap=np.array([.5]))
        self.assertFalse(check(cap, [1, 1, 0])["valid"])
        a = check(toy(), [1, 1 - 1e-7, 0])
        self.assertTrue(a["valid"])
        self.assertIsNotNone(a["repaired_witness"])
        self.assertGreaterEqual(Fraction(a["cost"]), 99 + 99 * (1 - Fraction(1 - 1e-7)))
        self.assertEqual(check(toy(), [0, 0, 1])["cost"], 100)

    def test_aggregate_capacity_and_strong_forcing_independently(self):
        inst = replace(toy(), n_comm=2, comm_o=np.array([0, 0]), comm_d=np.array([1, 1]),
                       comm_dem=np.ones(2), arc_cap=np.array([1.5]))
        self.assertFalse(sb.verify_mcnf_primal_solution(inst, [1, 1, 1, 0, 0])["valid"])
        cycle = replace(toy(), n_arcs=2, arc_u=np.array([0, 1]), arc_v=np.array([1, 0]),
                        fixed_cost=np.ones(2), var_cost=np.ones(2), arc_cap=np.full(2, 4.))
        self.assertFalse(sb.verify_mcnf_primal_solution(cycle, [1, 1, 2, 1, 0])["valid"])

    def test_late_terminal_cannot_lend_a_vector_or_replace_receipt(self):
        for initial in (None, [0, 1, 1], [0, 0, 1]):
            t = trace()
            with patch.object(sb, "monotonic", return_value=.9):
                t.record(99., 100., col_values=initial)
            expected = initial == [0, 0, 1]
            if initial:
                initial[:] = [1, 1, 0]
            with patch.object(sb, "monotonic", return_value=1.1):
                r = t.finish("Optimal", 99., 99., col_values=[1, 1, 0])
            first = r.first_delivery
            self.assertEqual(first.issued, expected)
            self.assertEqual(r.certified_in_budget, expected)
            self.assertEqual(first.return_wall_sec, 1.1)
            self.assertEqual(r.y_final, [1])
            if expected:
                self.assertEqual(first.issue_time_sec, .9)
                self.assertEqual(first.col_values, (0., 0., 1.))
                self.assertEqual(first.u_verified, 100.)
                with self.assertRaises(TypeError):
                    first.y_vec[0] = 1
            else:
                self.assertTrue(first.overdue_suppressed)
                self.assertIsNone(first.col_values)

    def test_post_inference_clock_and_domain(self):
        t = trace(cs_callback=lambda *args: ("conformal_early_stop", .2))
        with patch.object(sb, "monotonic", side_effect=[.9, 1.01]):
            t.record(99., 100., col_values=[0, 0, 1])
        self.assertFalse(t.first_delivery.issued)
        with self.assertRaises(ValueError):
            trace().record(99., 100., bound_scope="restricted_domain")
        with self.assertRaises(ValueError):
            trace(restricted_domain=True, cs_callback=lambda *args: (None, None))
        for lower, prediction, issued in ((101, .1, False), (90, -.01, False), (99, .1, True)):
            t = trace(cs_callback=lambda *args: ("conformal_early_stop", prediction))
            with patch.object(sb, "monotonic", return_value=.3):
                t.record(lower, 100., col_values=[0, 0, 1])
            self.assertEqual(t.first_delivery.issued, issued)
            if issued:
                self.assertEqual(t.first_delivery.cert_type, "deterministic_global")

    def test_exact_predicates(self):
        self.assertTrue(fd.certified(102, 100))
        self.assertFalse(fd.certified(math.nextafter(102., math.inf), 100))
        self.assertFalse(fd.certified(102, 103))
        self.assertFalse(fd.certified(102, 101, restricted=True))
        for lo, expected in ((100., False), (101., True), (0., False)):
            self.assertEqual(fd.certified(102, lo, restricted=True, bound_scope="restricted_domain"),
                             expected)
            self.assertEqual(sb.delivery_gap_ok(102, lo, True), expected)

    def test_numpy_integer_predicates_do_not_overflow(self):
        u, l = np.int64(10**17), np.int64(1)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for fixed in (True, False):
                scope = "restricted_domain" if fixed else "full_domain"
                self.assertFalse(sb.delivery_gap_ok(u, l, fixed))
                self.assertFalse(fd.certified(u, l, restricted=fixed, bound_scope=scope))
            self.assertFalse(sb._certified_gap(u, l, 2 / 102))

    def test_absolute_service_probe_and_paired_clocks(self):
        inst = toy()
        ref = dict(ref_valid=True, l_ref=99., u_ref=99.)

        def feasible(*args):
            return args[-1].finish("Optimal", 99., 99., col_values=[1, 1, 0])

        # Previously the solver reset elapsed to .01 at absolute time 31
        # and awarded GOOD for a feasible terminal vector at 31.1.
        with (patch.object(fd, "time", SimpleNamespace(monotonic=iter([0., .01]).__next__)),
              patch.object(sb, "monotonic", side_effect=chain([31.], repeat(31.1))),
              patch.object(sb, "_highs", side_effect=feasible) as native):
            run = fd.online_run(inst, "Cold", None, inst.seed)
        native.assert_not_called()
        suite._audit_run(inst, run)
        self.assertFalse(run["first_delivery"]["issued"])
        self.assertEqual(run["return_wall_sec"], 31.1)
        score = fd.grade_run(run, ref)
        self.assertEqual((score["grade"], score["service_sec"]), ("UNCERTIFIED", 30.))

        # Replay 29s of Stage 3. Both the paired-input check and backend
        # entry take place on the same absolute clock starting at 100 - 29.
        shared = dict(run["shared_input"], pre_elapsed_sec=29.)
        with (patch.object(fd, "time", SimpleNamespace(monotonic=iter([100., 100.01]).__next__)),
              patch.object(sb, "monotonic", side_effect=[101., 101.1]),
              patch.object(sb, "_optional", return_value=object()),
              patch.object(sb, "_pyscipopt") as scip):
            paired = fd.online_run(inst, "Cold", None, inst.seed, shared_input=shared)
        scip.assert_not_called()
        self.assertFalse(paired["first_delivery"]["issued"])
        self.assertAlmostEqual(paired["return_wall_sec"], 30.1)

        row = dict(ref, inst=inst, p_arc=np.array([.5]), solver_seed=inst.seed,
                   instance_sha256=sb.instance_sha256(inst))
        with (patch.object(fd, "time", SimpleNamespace(monotonic=iter([0., 1.1]).__next__)),
              patch.object(sb, "monotonic", side_effect=[1., 1.1]),
              patch.object(sb, "_highs", side_effect=feasible) as native):
            result = fd.probe_row(row, 15)
        native.assert_not_called()
        self.assertTrue(result["overdue"])
        self.assertIsNone(result["u_best"])

    def test_full_bracket_contradiction_and_restricted_dual(self):
        inst = replace(toy(), outsource_penalty=100.5)
        ref = dict(l_ref=100., u_ref=100., ref_valid=True)
        for restricted in (False, True):
            t = sb._Trace("highs", int(restricted), 30., start=0., inst=inst,
                          ub=np.array([0. if restricted else 1.]))
            with patch.object(sb, "monotonic", return_value=.2):
                r = t.finish("Optimal", 100.5, 100.5, col_values=[0, 0, 1])
            run = dict(first_delivery=asdict(r.first_delivery))
            self.assertTrue(r.first_delivery.issued)
            score = fd.grade_run(run, ref)
            self.assertEqual(score["grade"], "GOOD" if restricted else "AMBIGUOUS")
            self.assertEqual(score["service_sec"], .2 if restricted else 30.)
            self.assertEqual(score["first"]["loss"], [0., 0.] if restricted else [0., 1.])
            below = math.nextafter(100.5, -math.inf)
            above = math.nextafter(100.5, math.inf)
            for bound in ([above] if restricted else [below, above]):
                s = fd.grade_run(run, dict(ref, l_ref=bound, u_ref=bound))
                self.assertEqual((s["grade"], s["service_sec"], s["first"]["loss"]),
                                 ("AMBIGUOUS", 30., [0., 1.]))

    def test_first_crossing_sources_and_reconstruction(self):
        for initial, restricted, source in ((99., False, "initial_full_lp"),
                                            (90., False, "native_full_dual"),
                                            (None, True, "native_restricted_dual")):
            t = trace(initial_full_lp_bound=initial, restricted_domain=restricted)
            with patch.object(sb, "monotonic", return_value=.1):
                t.record(-math.inf, 100., col_values=[0, 0, 1], callback=False)
            with patch.object(sb, "monotonic", return_value=.2):
                t.record(90., math.inf)
            with patch.object(sb, "monotonic", return_value=.3):
                t.record(100., math.inf)
            with patch.object(sb, "monotonic", return_value=1.5):
                result = t.finish("Time limit reached")
            receipt = result.first_delivery
            self.assertEqual(receipt.l_source, source)
            self.assertEqual(receipt.issue_time_sec, .2 if initial == 99 else .3)
            matching = [e for e in result.crossing_history
                        if sb.delivery_gap_ok(e["u"], e["l"], restricted)]
            self.assertEqual(len(matching), 1)
            self.assertTrue(matching[0]["certified"])
            self.assertEqual(matching[0]["l_source"], receipt.l_source)
            self.assertEqual(matching[0]["elapsed_sec"], receipt.issue_time_sec)
            json.dumps(result.crossing_history, allow_nan=False)

    def test_audit_rejects_regressing_history_and_mismatched_crossing(self):
        u = 261655.1994877344
        inst = replace(toy(), fixed_cost=np.array([261654.]), outsource_penalty=u)
        t = sb._Trace("highs", 0, 30., start=0., inst=inst)
        with patch.object(sb, "monotonic", side_effect=[.1, .11, .2, .21, .3, .31, .4]):
            t.record(150000., u, col_values=[0, 0, 1])
            t.record(200000., u)
            t.record(259688.73040619242, u)
            result = t.finish()
        history = result.crossing_history
        receipt = asdict(result.first_delivery)
        run = dict(backend="highs", arm="UB-CRC-Probed", crossing_history=history,
                   first_delivery=receipt, shared_input=dict(lb=[0], ub=[1], z_lp=None))
        suite._audit_run(inst, run)
        for index, change in ((0, dict(u=260000.)), (0, dict(l=220000.)),
                              (1, dict(u=None)), (1, dict(l=None, l_source=None)),
                              (1, dict(bound_scope="restricted_domain")),
                              (-1, dict(cert_type="deterministic_restricted")),
                              (-1, dict(trigger_source="terminal")), (-1, dict(prediction=.345))):
            with self.subTest(index=index, change=change), patch.dict(history[index], change):
                with self.assertRaises(ValueError):
                    suite._audit_run(inst, run)
        for change in (dict(cert_type="conformal_early_stop"), dict(l_verified=259688.),
                       dict(u_verified=261655.), dict(pred_gap_at_issue=.345)):
            with self.subTest(change=change), patch.dict(receipt, change):
                with self.assertRaises(ValueError):
                    suite._audit_run(inst, run)

    def test_separate_grades_and_expected_loss(self):
        t = trace()
        with patch.object(sb, "monotonic", return_value=.8):
            t.record(99., 100., col_values=[0, 0, 1])
        run = dict(first_delivery=asdict(t.first_delivery), terminal_verified_u=99)
        for lower, upper, valid, grade in ((99, 99, True, "GOOD"), (98, 99, True, "AMBIGUOUS"),
                                            (98, 98, True, "AMBIGUOUS"), (99, 99, False, "AMBIGUOUS")):
            ref = dict(l_ref=lower, u_ref=upper, ref_valid=valid)
            s = fd.grade_run(run, ref)
            self.assertEqual(s["grade"], grade)
            self.assertEqual(s["service_sec"], .8 if grade == "GOOD" else 30.)
        fixed = trace(restricted_domain=True)
        with patch.object(sb, "monotonic", return_value=.8):
            fixed.record(100., 100., col_values=[0, 0, 1])
        bad = fd.grade_run(dict(run, first_delivery=asdict(fixed.first_delivery)),
                           dict(l_ref=98, u_ref=98, ref_valid=True))
        self.assertEqual((bad["grade"], bad["service_sec"]), ("BAD", 30.))
        exact = (Fraction(100, 98) - Fraction(102, 100)) * Fraction(1010, 102)
        self.assertEqual(Fraction(bad["first"]["loss_exact"][1]), exact)
        self.assertEqual(bad["terminal"]["loss"], [0., 0.])
        loss = fd._severity(103, 100, 100, True)["loss"][1]
        self.assertGreaterEqual(Fraction(loss), Fraction(101, 1020))
        self.assertEqual(loss, upgrade.ub_crc_online_delivery_loss(103, 100, True))
        run["first_delivery"]["l_source"] = "restricted_domain"
        with self.assertRaises(ValueError):
            fd.grade_run(run, ref)
        run["first_delivery"] = asdict(trace().first_delivery)
        score = fd.grade_run(run, ref)
        self.assertEqual((score["grade"], score["expected_delivery_loss"]), ("UNCERTIFIED", 0.))

    def test_aggregate_loss_endpoints_round_outward_after_exact_averaging(self):
        runs = []
        for u in (103., 106.):
            inst = replace(toy(), fixed_cost=np.array([99.]), outsource_penalty=u)
            t = sb._Trace("highs", 1, 30., start=0., inst=inst, ub=np.array([0.]))
            with patch.object(sb, "monotonic", return_value=.2):
                result = t.finish("Optimal", u, u, col_values=[0, 0, 1])
            runs.append(dict(first_delivery=asdict(result.first_delivery),
                             warm_start_accepted=None, terminal_verified_u=u))
        ref = dict(l_ref=100, u_ref=100, ref_valid=True)
        exact = Fraction(101, 408)
        self.assertGreater(Fraction(float(exact)), exact)
        for n in (2, 32, 48):
            summary = suite._arm_summary(runs * (n // 2), [ref] * n)
            for field in ("loss_bracket", "terminal_loss_bracket"):
                lo, hi = summary[field]
                self.assertLessEqual(Fraction(lo), exact)
                self.assertGreaterEqual(Fraction(hi), exact)
                self.assertEqual(math.nextafter(lo, math.inf), hi)

    def test_missing_terminal_solver_failure_and_hint_rejection_are_distinct(self):
        ref = dict(l_ref=99, u_ref=99, ref_valid=True)
        cold = dict(first_delivery=asdict(trace().first_delivery), status="Time limit reached",
                    warm_start_accepted=None, terminal_verified_u=None, has_verified_incumbent=False)
        summary = suite._arm_summary([cold], [ref])
        self.assertFalse(summary["scores"][0]["terminal_verified"])
        self.assertEqual(summary["loss_bracket"], [0., 0.])
        self.assertEqual(summary["terminal_loss_bracket"], [0., 1.])
        self.assertEqual(summary["terminal_missing_count"], 1)
        self.assertEqual(summary["solver_failure_count"], 1)
        self.assertEqual(summary["warm_hint_rejected_count"], 0)
        for run, expected in (
                (dict(cold, warm_start_accepted=False, terminal_verified_u=99.), (1, 0, 0)),
                (dict(cold, has_verified_incumbent=True), (0, 0, 1)),
                (dict(cold, status="Solve error", terminal_verified_u=99.), (0, 1, 0))):
            s = suite._arm_summary([run], [ref])
            self.assertEqual((s["warm_hint_rejected_count"], s["solver_failure_count"],
                              s["terminal_missing_count"]), expected)

    def test_predual_safe_only_and_strict_crossing(self):
        tick = dict(elapsed=.1, u_best=100, l_best=-math.inf, g_hat=None, bound_scope="full_domain")
        self.assertEqual(fd.compute_safe_cs_warm_score([tick], 99, 100), math.inf)
        self.assertEqual(fd.compute_safe_cs_warm_score([tick], 90, 100), 0.)
        first = dict(tick, u_best=110, l_best=90, g_hat=.2)
        second = dict(tick, elapsed=.2, l_best=92, g_hat=.1)
        self.assertEqual(fd.compute_safe_cs_warm_score([first, second], 99, 100), .1)
        for bad in (dict(elapsed=.05), dict(elapsed=30.001), dict(g_hat=-.1), dict(l_best=101),
                    dict(g_hat=None), dict(bound_scope="restricted_domain")):
            self.assertEqual(fd.compute_safe_cs_warm_score([first, dict(second, **bad)], 99, 100), 0.)
        for gap in (-.1, .2, None, math.nan, math.inf):
            self.assertIsNone(fd.cs_warm_should_stop(110, 100, gap, .2))
        self.assertEqual(fd.cs_warm_should_stop(110, 100, .19, .2), "conformal_early_stop")
        self.assertIsNone(fd.cs_warm_should_stop(110, 111, .19, .2))
        self.assertEqual(fd.cs_threshold(list(range(1, 60))), 3)
        self.assertEqual(fd.cs_threshold([math.inf] * 6), 0.)

    def test_required_scip_and_preprocessing_timeout(self):
        with patch.object(sb, "_optional", return_value=None), self.assertRaises(ImportError):
            sb.solve_mcnf_unified(toy(), backend="scip", require_pyscipopt=True, time_limit=0)
        r = sb.solve_mcnf_unified(toy(), time_limit=1., pre_elapsed_sec=1.01)
        self.assertFalse(r.first_delivery.issued)
        self.assertGreaterEqual(r.wall_sec, 1.01)

    def test_real_lstm_interrupt_and_native_warm_start(self):
        import torch
        from src.baselines.conformal_early_stopping import ClarkeStellatoGapNet
        from src.stalactite.mcnf_localization import extract_mcnf_predecision_features

        inst = generate_public_mcnf_instance("canad_r02.1", 999200)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(inst.seed)
            model = SimpleNamespace(net=ClarkeStellatoGapNet(13).eval(),
                                    feat_mu=np.zeros(13), feat_sd=np.ones(13), dt=.25)
        backends = ["highs"]
        if sb.available_backends()["pyscipopt"]:
            import pyscipopt
            self.assertEqual(pyscipopt.__version__, "6.2.1")
            backends.append("scip")
        for backend in backends:
            with self.subTest(backend=backend):
                start = time.monotonic()
                lp = extract_mcnf_predecision_features(inst).z_lp
                monitor = fd.CSWarmFixed(model, lp, kappa=1., origin_mono=start)
                r = sb.solve_mcnf_unified(
                    inst, backend, warm_start_y=np.ones(inst.n_arcs), solver_seed=inst.seed,
                    cs_callback=monitor, initial_full_lp_bound=lp, require_pyscipopt=True,
                    origin_mono=start)
                first = r.first_delivery
                self.assertEqual(r.solver_seed, inst.seed)
                self.assertTrue(r.warm_start_accepted and r.has_preterminal_events)
                self.assertGreater(r.warm_start_lp_obj, 0)
                self.assertTrue(first.issued and first.primal_verified)
                self.assertEqual(first.cert_type, "conformal_early_stop")
                self.assertEqual(first.trigger_source, "callback")
                self.assertTrue(0 <= first.pred_gap_at_issue < 1)
                self.assertFalse(fd.certified(first.u_verified, first.l_verified))
                self.assertLess(first.issue_time_sec, first.return_wall_sec)
                audit = sb.verify_mcnf_primal_solution(inst, first.col_values)
                self.assertTrue(audit["primal_verified"])
                self.assertEqual(audit["cost"], first.u_verified)
                self.assertIn("interrupt", r.status.lower())

    def test_live_fixed_domain(self):
        inst = generate_public_mcnf_instance("canad_r02.1", 999201)
        mask = np.ones(inst.n_arcs)
        r = sb.solve_mcnf_unified(inst, fixed_lb=mask, solver_seed=inst.seed)
        self.assertEqual(r.first_delivery.bound_scope, "restricted_domain")
        self.assertEqual(r.first_delivery.cert_type, "deterministic_restricted")
        self.assertEqual(r.first_delivery.y_vec, mask.tolist())


def archive(n, idx=15, upper=100):
    return [dict(instance_id=f"row-{i}", ref_valid=True, u_ref=upper, l_ref=100,
                 idx_wit=idx) for i in range(n)]


def reply(i, j, u=100):
    return dict(instance_id=f"row-{i}", grid_idx=j, u_best=u, wall_sec=.125,
                primal_verified=u is not None, mask_sha256="a" * 64, overdue=False)


class AcquisitionTests(unittest.TestCase):
    def test_binary_screen_and_deferred_first_hit(self):
        rows = archive(59)
        for r in rows[4:]:
            r["idx_wit"] = 0
        rows[0]["ref_valid"] = False
        rows[2]["u_ref"] = rows[3]["u_ref"] = 103

        def purchase(i, j):
            return reply(i, j, u=100 if i == 1 else None)

        plans = {a: fd.calibrate(rows, a, purchase) for a in fd.BINARY_ORDERS}
        self.assertTrue(all(r["cutoff_idx"] == 15 for r in plans.values()))
        self.assertEqual(plans["Grid"]["k"], 57)
        self.assertEqual(plans["Screened-Whole"]["probe_count"], 0)
        self.assertEqual(plans["Whole"]["valid_wide_bracket"], 2)
        self.assertEqual(plans["Whole"]["invalid_ref"], 1)
        self.assertEqual(plans["Whole"]["verified_mapped_full"], 1)
        deferred = plans["DeferDF"]
        self.assertEqual(sum(t["i"] == 1 for t in deferred["trace"]), 1)
        self.assertLess(deferred["probe_count"], plans["Whole"]["probe_count"])
        self.assertLessEqual(deferred["probe_count"], plans["Partial"]["probe_count"])
        self.assertEqual(deferred["probe_wall_sec"], .125 * deferred["probe_count"])
        rows = archive(19)
        resumed = fd.calibrate(rows, "DeferDF", reply)
        self.assertEqual(resumed["cutoff_idx"], 0)
        self.assertEqual([r["i"] for r in resumed["trace"][:19]], list(range(19)))
        calls = [(r["i"], r["grid_idx"]) for r in resumed["trace"]]
        self.assertEqual(len(set(calls)), len(calls))

    def test_crc_buys_binary_misses_and_rejects_bad_evidence(self):
        rows = archive(59, idx=0)
        for r in rows[:3]:
            r["idx_wit"] = 15
        self.assertEqual(fd.calibrate(rows, "UB-CRC-Grid")["cutoff_idx"], 15)
        plan = fd.calibrate(rows, "UB-CRC-Probed", lambda i, j: reply(i, j, 101.5))
        self.assertEqual(plan["probe_count"], 3)
        self.assertEqual(plan["cutoff_idx"], 14)
        self.assertTrue(all(not t["hit"] and t["u_best"] == 101.5 for t in plan["trace"]))
        for bad in (dict(u_best=99), dict(primal_verified=False), dict(overdue=True),
                    dict(grid_idx=1), dict(instance_id="wrong")):
            with self.assertRaises(ValueError):
                fd.calibrate(rows, "UB-CRC-Probed", lambda i, j: dict(reply(i, j), **bad))
        for a in ("Whole", "UB-CRC-Probed"):
            plan = fd.calibrate(rows, a, lambda i, j: dict(reply(i, j, None), inverted=True))
            self.assertEqual((plan["cutoff_idx"], plan["probe_count"]), (15, 1))
            self.assertTrue(plan["contradicted"])

    def test_fold_partition(self):
        for micro, n, folds in ((True, 12, 3), (False, 60, 6)):
            split = list(fd.voi_fold_indices(n, 1776, micro))
            self.assertEqual(split, list(fd.voi_fold_indices(n, 1776, micro)))
            self.assertEqual(len(split), folds)
            val = []
            for f in split:
                self.assertEqual(sorted(f["P"] + f["A"] + f["V"]), list(range(n)))
                self.assertEqual(tuple(len(f[k]) for k in ("P", "A", "V")), (n//2, n//3, n//6))
                val += f["V"]
            self.assertEqual(len(set(val)), folds * n//6)

    def test_cv_isolation_billing_and_target_erasure(self):
        # Synthesize only clocks and solves. Run real six-fold scheduling, receipt
        # aggregation, bootstrap, both purchase decisions and hash serialization.
        from itertools import count

        rows = [dict(r, inst=replace(toy(), instance_id=r["instance_id"]),
                     solver_seed=i, wall_sec=1.) for i, r in enumerate(archive(60))]

        def fit(items, seed, micro):
            self.assertEqual(len(items), 30)
            return dict(ids=[r["instance_id"] for r in items], retrieval_setup_sec=.01)

        def prepare(row, model):
            self.assertNotIn(row["instance_id"], model["ids"])
            return row

        def online(inst, a, model, seed, cutoff_idx):
            self.assertNotIn(inst.instance_id, model["ids"])
            service = {"Cold": 8, "Retrieval": 7, "Grid": 3, "Screened-Whole": 4}.get(a, 5)
            return dict(z_lp=90, fix_frac=.75, return_wall_sec=service)

        def purchase(row, j):
            return dict(reply(0, j), instance_id=row["instance_id"])

        def run():
            ticks = count()
            with (patch.object(fd, "fit_predictor", side_effect=fit),
                  patch.object(fd, "calibration_row", side_effect=prepare),
                  patch.object(fd, "online_run", side_effect=online),
                  patch.object(fd, "grade_run", side_effect=lambda run, ref: dict(
                      service_sec=run["return_wall_sec"])),
                  patch.object(fd, "probe_row", side_effect=purchase),
                  patch.object(fd.time, "perf_counter", side_effect=lambda: next(ticks) / 1000)):
                cv = fd.run_in_training_voi_cv(rows)
            folds = cv.pop("folds")
            self.assertEqual(cv["est_probe_gain_sec"], -1.)
            self.assertEqual(cv["est_cal_ref_sec"], 59.)
            self.assertGreater(cv["est_probe_cost_sec"], .125 * 59)
            self.assertGreater(cv["oof_sim_wall_sec"], 0)
            for f in folds:
                self.assertLess(f["physical_probe_calls"],
                                sum(p["probe_count"] for j in f["jobs"] for p in j["plans"].values()))
                for j in f["jobs"]:
                    self.assertTrue(set(j["draws"]) <= set(f["A"]))
            return dict(cv=cv, train_sec=60., fit_sec=5., retrieval_sec=.01)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            family = suite.GRAPHS[0]
            fake = root / suite.STAGES[4] / "secret-target.json"
            fake.parent.mkdir()
            fake.write_text("must never be parsed")
            train = run()
            stage1 = suite.selector_seal(train)
            decision = suite.selector_seal(train, dict(pinned=3))
            suite._save(root / "decisions" / f"{family}.json", suite._json(decision))
            hashes = suite.replay_selector(root, family)
            fake.unlink()
            fake.parent.rmdir()
            train2 = run()
            self.assertEqual(stage1["sha256"], suite.selector_seal(train2)["sha256"])
            self.assertEqual(decision["sha256"], suite.selector_seal(train2, dict(pinned=3))["sha256"])
            self.assertEqual(hashes, suite.replay_selector(root, family))
            key = "binary_marginal/200/train_only"
            self.assertEqual(stage1["choices"][key]["action"], "Grid")
            second = decision["choices"][key]
            self.assertTrue(second["buy_cal"])
            self.assertEqual(second["action"], "Retrieval")
            self.assertEqual(second["policy_fee"], train["cv"]["oof_sim_wall_sec"] + 5.)
            self.assertEqual(len(decision["choices"]), 24)


class ProtocolTests(unittest.TestCase):
    def test_component_measurements_keep_only_the_shared_fit_and_cs_loads(self):
        family = suite.GRAPHS[0]
        row = dict(inst=toy(), wall_sec=1., map_sec=2., load_sec=3., cs_score=0.,
                   cs_run=dict(return_wall_sec=4., ticks=[]))
        bundle = dict(retrieval_index_sec=2., retrieval_setup_sec=2.5)
        with (patch.object(suite, "_load", return_value=row),
              patch.object(suite, "_recover", side_effect=lambda row, *_: row),
              patch.object(suite, "time", SimpleNamespace(monotonic=iter([1., 8.]).__next__)),
              patch.object(fd, "run_in_training_voi_cv", return_value={"folds": []}),
              patch.object(fd, "fit_predictor", return_value=bundle),
              patch.object(fd, "fit_cs", return_value=SimpleNamespace(train_wall_sec=1.)),
              patch.object(suite, "selector_seal", return_value={})):
            fit = suite._train(None, family, True)
        train = fit["train"]
        self.assertEqual((train["fit_sec"], train["eb_fit_sec"], train["retrieval_sec"]),
                         (7., 5., 2.5))
        with (tempfile.TemporaryDirectory() as d,
              patch.object(suite, "_load", side_effect=[fit] + [row] * 6),
              patch.object(suite, "_recover", side_effect=lambda row, *_: row),
              patch.object(suite, "selector_seal", return_value={}),
              patch.object(fd, "calibrate", return_value=dict(n_pinned=0, cutoff_idx=15))):
            cal = suite._calibrate(Path(d), family, True)
        self.assertEqual((cal["cal_load_sec"], cal["cal_map_sec"], cal["cs_cal_sec"]),
                         (18., 30., 24.))

    def test_selector_boundary_and_deployment_expenses(self):
        cv = dict(n_cal=59, est_cal_ref_sec=8., oof_sim_wall_sec=4., oof_outside_wall_sec=1.,
                  est_cold_sec=1.25, est_retrieval_sec=1.5, mean_lp_gap=.1,
                  est_loc_grid_sec=1.5, est_probe_gain_sec=.6,
                  est_probe_cost_sec=19.99999999999999, oof_expected_fix_frac=.5,
                  est_ub_grid_sec=1., est_ub_probe_gain_sec=1.,
                  est_ub_probe_cost_sec=10., oof_ub_expected_fix_frac=.5)
        train = dict(cv=cv, train_sec=10., fit_sec=7., eb_fit_sec=5., retrieval_sec=2., cs_fit_sec=11.)
        key = "binary_marginal/200/train_and_cal"
        seal = suite.selector_seal(train, dict(pinned=0))
        pre = suite.selector_seal(train)["choices"][key]
        self.assertEqual(pre["action"], "Screened-Whole")
        self.assertEqual(suite._standalone_v2(pre["context"]), ("screened_whole", "probe_saving"))
        tie = dict(pre["context"], est_probe_cost_sec=20.)
        self.assertEqual(suite._standalone_v2(tie), ("cold", "insufficient_saving"))
        plans = {a: dict(wall_sec=2.) for a in fd.BINARY_ORDERS + fd.CRC_ORDERS}
        cal = dict(policy=seal, plans=plans, cal_sec=8., cal_map_sec=9.,
                   cal_load_sec=6., cs_cal_sec=13.)
        scores = {a: dict(service_sec=1., ambiguity_as_good=1.) for a in suite.ARMS}
        ledger = suite._economics(cal, scores, 3.)
        self.assertEqual(len(ledger), 24)
        for name, _, n, owner in suite._settings():
            row = ledger[name]
            residual = row["policy_total"] - (1. + sum(row["setup_increments"]) / n)
            self.assertEqual(residual, 0.)
            self.assertEqual(row["setup_increments"][-1],
                             0. if row["action"] in ("Cold", "Retrieval") else 3.)
            fees = row["fixed_arm_costs"]
            training = 10. if owner == "none" else 0.
            refs = 0. if owner == "train_and_cal" else 8.
            eb = training + (7. - 2.) + 3.
            self.assertEqual(fees["WarmFullDomain"], 1. + eb / n)
            self.assertEqual(fees["Retrieval"], 1. + (training + 2.) / n)
            if "CS-Warm-Fixed" in fees:
                self.assertEqual(fees["CS-Warm-Fixed"], 1. + (eb + refs + 11. + 6. + 13.) / n)
            for grid, probed in (("Grid", "Screened-Whole"), fd.CRC_ORDERS):
                if grid in fees:
                    self.assertEqual(fees[grid], 1. + (eb + refs + 9. + 2.) / n)
                    self.assertEqual(fees[probed], 1. + (eb + refs + 9. + 4.) / n)
        self.assertEqual(ledger[key]["setup_increments"], [11., 11., 2., 3.])
        cal["policy"] = suite.selector_seal(train, dict(pinned=3))
        abstain = suite._economics(cal, scores, 3.)[key]
        self.assertEqual(abstain["action"], "Cold")
        self.assertEqual(abstain["setup_increments"], [11., 11., 0., 0.])

    def test_roadmap_tied_minimizers_and_saturated_bound(self):
        # At zero acquisition cost and gain the interior n=20 ties n=19.
        losses = [n * 0. / 200 + 0. * upgrade.collapse_cliff_probability(n, .05, .01)
                  for n in (19, 20, 39)]
        choice = upgrade.optimal_calibration_size(200, .05, .01, 0, 0, 19, 39)
        self.assertEqual(losses, [choice["min_expected_loss_sec"]] * 3)
        self.assertEqual(choice["recommended_n_cal"], 0)
        for total_gap, sharp, markov in ((2, Fraction(1, 3), .5), (6, Fraction(1, 15), .1),
                                         (11, Fraction(1, 20), .05)):
            excess = Fraction(total_gap, 100) - upgrade.R_CUT_EXACT
            self.assertEqual(upgrade.ub_crc_sharp_tail_bound(59, excess_tau=excess), sharp)
            self.assertEqual(upgrade.ub_crc_markov_tail_bound(excess_tau=excess), markov)

    def test_gates_and_design(self):
        self.assertEqual(suite.target_gate(1000., 500.)[0], 48)
        self.assertEqual(suite.target_gate(60000., 900.)[0], 32)
        self.assertEqual(suite.target_gate(90000., 900.)[0], 0)
        with self.assertRaises(ValueError):
            suite.target_gate(100801., 1)
        for n in (48, 32):
            for stage, count in dispatch.stage_counts(n).items():
                items = suite.stage_items(stage, n)
                self.assertEqual(len(set(items)), count)
        self.assertIn("canad_r08.9", suite.SCIP_GRAPHS)
        graphs = set()
        for g in suite.GRAPHS:
            inst = suite._instance(g, "train", 0, False)
            graphs.add(frozenset(zip(inst.arc_u.tolist(), inst.arc_v.tolist())))
        self.assertEqual(len(graphs), 10)
        seeds = {suite.seed_for(g, s, i) for g in suite.GRAPHS
                 for s in ("train", "cal", "target") for i in range(99)}
        self.assertEqual(len(seeds), 2970)
        self.assertTrue(seeds.isdisjoint({0, 1000, 999000}))

    def test_dispatcher_offline_only(self):
        cmd = [sys.executable, "-B", dispatch.__file__, "--dry-run"]
        p = subprocess.run(cmd, capture_output=True, check=True, text=True)
        data = json.loads(p.stdout)
        self.assertTrue(data["dry_run"])
        self.assertEqual((data["budget_core_hours"], data["vram"]), (28, 0))
        self.assertEqual(data["nodes"], [f"node{i:03}" for i in range(1, 7)])
        for stage, argv in data["commands"].items():
            self.assertIn("submit-cpu-batch", argv)
            self.assertIn(",".join(data["nodes"]), argv)
            self.assertIn("p3-scip-py310" if stage == suite.STAGES[5] else "bmp-py310-20261129",
                          " ".join(argv))
            for k in ("OPENBLAS", "OMP", "MKL"):
                self.assertIn(f"{k}_NUM_THREADS=1", " ".join(argv))
        self.assertNotEqual(subprocess.run(cmd + ["--budget-hours", "28.001"],
                                           capture_output=True).returncode, 0)
        with self.assertRaises(ValueError):
            dispatch.worker_cap_sec(100800, 600, 100, 10)

    def test_idempotence_barriers_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            g = suite.GRAPHS[0]
            with self.assertRaises(FileNotFoundError):
                suite.run_item(root, suite.STAGES[4], g, 0, micro=True)
            with patch.object(suite, "_compute", return_value={"ok": True}) as compute:
                for i in range(12):
                    suite.run_item(root, suite.STAGES[0], g, i, micro=True)
                suite.run_item(root, suite.STAGES[0], g, 0, micro=True)
                self.assertEqual(compute.call_count, 12)
            seal = suite.finish_stage(root, suite.STAGES[0], 10., micro=True)
            self.assertEqual(seal, suite.finish_stage(root, suite.STAGES[0], 10., micro=True))
            self.assertEqual(suite._load(root, suite.STAGES[0], g), dict(ok=True))
            suite._path(root, suite.STAGES[0], g, 0).with_suffix(".pkl").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                suite._load(root, suite.STAGES[0], g)
            barrier = root / f"{suite.STAGES[0]}.json"
            barrier.write_bytes(barrier.read_bytes().replace(b"10.0", b"11.0"))
            with self.assertRaises(ValueError):
                suite._read_seal(root, suite.STAGES[0])

    def test_smoke_isolated_training_and_24_expenses(self):
        data = json.loads(suite.SMOKE_FILE.read_bytes())
        replay = data["stage1_only_replay"]
        self.assertEqual(replay["selector"], "ExAntePolicySelectorV2")
        self.assertEqual(replay["before_cal"], data["selector_before_targets"]["before_cal"])
        self.assertTrue(data["selector_invariant"] and replay["matches_saved"])
        self.assertEqual(replay["scenario_count"], 24)
        self.assertEqual(replay["later_stage_files"], 0)
        self.assertEqual(set(replay["root_entries"]),
                         {"stage1-train", "stage1-fit", "stage1-train.json", "stage1-fit.json", "before_cal"})
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in replay["root_entries"]:
                (root / name).touch()
            (root / "stage2-cal").mkdir()
            with self.assertRaisesRegex(ValueError, "isolated training"):
                suite._stage1_only_replay(root, data["family"])

        bills = data["expense_reconciliation_24"]
        self.assertEqual(len(bills), 24)
        for key, c, n, owner in suite._settings():
            row = bills[key]
            self.assertEqual((row["contract"], row["N"], row["ownership"]), (c, n, owner))
            self.assertEqual(len(row["setup_increments"]), 4)
            self.assertEqual(sum(row["setup_increments"]), row["setup_sec"])
            self.assertEqual(row["service_sec"] + row["setup_sec"] / n, row["policy_total"])
            self.assertEqual((row["setup_residual"], row["policy_total_residual"]), (0., 0.))
        for field in ("setup_sec", "policy_total"):
            key = next(suite._settings())[0]
            bill = bills[key]
            board = suite.CONTRACTS[1] if bill["action"] in fd.CRC_ORDERS else suite.CONTRACTS[0]
            graph = {"economics": bills, board: {bill["action"]: bill}}
            with patch.dict(bill, {field: bill[field] + 1.}), self.assertRaisesRegex(
                    ValueError, "expense reconciliation failed"):
                suite._expense_reconciliation(graph)

    def test_smoke_restricted_control_probes_and_pair(self):
        data = json.loads(suite.SMOKE_FILE.read_bytes())
        control = data["restricted_domain_control"]
        self.assertFalse(control["formal"])
        self.assertEqual((control["n_cal"], control["h"], control["distinct_cal_rows"]), (19, 1, 6))
        self.assertEqual(control["cyclic_archive_seeds"], [999100 + i % 6 for i in range(19)])
        self.assertEqual(control["seed"], 999200)
        self.assertTrue(0 < control["cutoff_idx"] < 15)
        self.assertEqual(control["n_fixed"], sum(bit != "." for bit in control["mask"]))
        self.assertEqual(control["gamma"], fd.OPTSET_GAMMA_GRID[control["cutoff_idx"]])

        def verify(seed, mask, record, objective):
            inst = generate_public_mcnf_instance(data["family"], seed)
            vector = record.get("audit", record)
            raw = zlib.decompress(base64.b64decode(vector["columns_f64le_zlib_base64"]))
            self.assertEqual(sha256(raw).hexdigest(), vector["columns_sha256"])
            cols = np.frombuffer(raw, "<f8")
            lb, ub = np.array(list(mask)) == "1", np.array(list(mask)) != "0"
            self.assertTrue(np.any(lb == ub))
            self.assertEqual(sb.mask_sha256(lb, ub), record["mask_sha256"])
            self.assertEqual(sb.instance_sha256(inst), record["instance_sha256"])
            audit = sb.verify_mcnf_primal_solution(inst, cols, lb, ub)
            self.assertTrue(audit["primal_verified"])
            self.assertEqual(audit["cost"], objective)
            self.assertEqual(audit["y_vec"], vector["y_vec"])
            return inst, cols, dict(lb=lb, ub=ub, z_lp=None)

        self.assertEqual(control["probe_limit_sec"], 1.)
        charges = []
        for reply in control["probes"]:
            self.assertTrue(reply["primal_verified"])
            self.assertTrue(0 <= reply["elapsed_sec"] <= 1.)
            self.assertEqual(reply["audit"]["elapsed_sec"], reply["elapsed_sec"])
            self.assertGreaterEqual(reply["u_best"], reply["l_ref"])
            verify(reply["seed"], reply["mask"], reply, reply["u_best"])
            for slot in reply["charged_slots"]:
                self.assertEqual(control["cyclic_archive_seeds"][slot], reply["seed"])
                charges.append(reply["wall_sec"])
        self.assertTrue(0 < len(charges) <= fd.CRC_PROBE_LIMIT)
        self.assertEqual(len(charges), control["charged_probe_count"])
        self.assertEqual(math.fsum(charges), control["charged_probe_wall_sec"])
        rows = {r["seed"]: r for r in control["calibration_rows"]}
        archive = [rows[seed] for seed in control["cyclic_archive_seeds"]]
        replies = {(i, r["grid_idx"]): r for r in control["probes"] for i in r["charged_slots"]}
        replay = fd.calibrate(archive, control["arm"], lambda i, j: replies[i, j])
        self.assertEqual(replay["probe_count"], len(charges))
        self.assertEqual(replay["cutoff_idx"], control["cutoff_idx"])
        self.assertEqual(control["scip"]["pyscipopt_version"], "6.2.1")
        for backend in ("highs", "scip"):
            entry = control[backend]
            r = entry["receipt"]
            self.assertTrue(r["issued"] and r["primal_verified"])
            self.assertEqual(r["bound_scope"], "restricted_domain")
            self.assertEqual(r["cert_type"], "deterministic_restricted")
            self.assertEqual(r["l_source"], "native_restricted_dual")
            self.assertIsNone(r["initial_full_lp_bound"])
            self.assertLessEqual(101 * Fraction(r["u_verified"]), 102 * Fraction(r["l_verified"]))
            inst, cols, shared = verify(control["seed"], control["mask"], r, r["u_verified"])
            suite._audit_run(inst, dict(first_delivery=dict(r, col_values=cols),
                                        shared_input=shared, backend=backend, arm=control["arm"],
                                        crossing_history=entry["crossing_history"]))

    def test_smoke_receipt(self):
        data = json.loads(suite.SMOKE_FILE.read_bytes())
        self.assertEqual(data["code_hash"], suite._code_hash())
        self.assertIs(data["v2_selector_active"], True)
        parent = data["code_hash"]
        for stage in suite.STAGES:
            seal = dict(data["stage_summaries"][stage])
            signature = seal.pop("sha256")
            self.assertEqual(signature, data["stage_sha256"][stage])
            self.assertEqual(suite.digest(seal), signature)
            self.assertEqual(seal["code"], data["code_hash"])
            self.assertEqual(seal["parent"], parent)
            self.assertTrue(seal["micro"])
            keys = {suite._key(*item) for item in suite.stage_items(stage, 4, micro=True)}
            self.assertEqual(set(seal["items"]), keys)
            self.assertEqual(set(seal["telemetry"]), keys)
            parent = signature
        self.assertEqual([data[k] for k in ("formal", "seed_base", "n_trn", "n_cal", "n_target")],
                         [False, 999000, 12, 6, 4])
        self.assertEqual(data["selector_before_targets"], data["selector_after_targets"])
        self.assertEqual(data["cs_kappa"], 0.)
        for name in ("cs_control", "scip_cs_control"):
            control = data[name]
            self.assertFalse(control["formal"])
            self.assertEqual(control["receipt"]["cert_type"], "conformal_early_stop")
            self.assertEqual(control["receipt"]["trigger_source"], "callback")
        self.assertEqual(data["scip_cs_control"]["pyscipopt_version"], "6.2.1")
        self.assertEqual(data["backends"][suite.STAGES[5]]["pyscipopt_version"], "6.2.1")
        self.assertLess(data["wall_sec"], 60)
        for b in data["backends"].values():
            self.assertGreater(b["issued"], 0)
            for entry in b["entries"]:
                r = entry["receipt"]
                if r["issued"]:
                    history = entry["crossing_history"]
                    self.assertEqual([t["elapsed_sec"] for t in history if t["certified"]],
                                     [r["issue_time_sec"]])
                    self.assertEqual(history[-1]["l_source"], r["l_source"])
                    self.assertIn(r["l_source"], ("initial_full_lp", "native_full_dual",
                                                  "native_restricted_dual"))
                    self.assertEqual(r["n_columns"], 935)
                    self.assertTrue(r["primal_verified"])
                    raw = zlib.decompress(base64.b64decode(r["columns_f64le_zlib_base64"]))
                    self.assertEqual(sha256(raw).hexdigest(), r["columns_sha256"])
                    inst = generate_public_mcnf_instance(data["family"], entry["seed"])
                    mask = np.array(list(entry["mask"]))
                    lb, ub = mask == "1", mask != "0"
                    self.assertEqual(sb.mask_sha256(lb, ub), r["mask_sha256"])
                    a = sb.verify_mcnf_primal_solution(inst, np.frombuffer(raw, "<f8"), lb, ub)
                    self.assertEqual(a["cost"], r["u_verified"])
                    self.assertEqual(a["y_vec"], r["y_vec"])
                    suite._audit_run(inst, dict(
                        first_delivery=dict(r, col_values=np.frombuffer(raw, "<f8")),
                        shared_input=dict(lb=lb, ub=ub, z_lp=r["initial_full_lp_bound"]),
                        arm=entry["arm"], backend=r["solver_backend"], kappa=data["cs_kappa"],
                        crossing_history=history))


def scheduler_result(wall, code=0, *, start=0):
    return {str(start): dict(observed_wall_sec=wall, exit_code=code, final=True)}


def stored_final(wall, code=0, *, attested=None):
    return dict(observed_wall_sec=wall, exit_code=code, final=True,
                attested_final_wall_sec=wall if attested is None else attested)


def legacy_accounting():
    return patch.object(dispatch, "_stage_inputs_locked",
                        partial(dispatch._stage_inputs_locked, allow_legacy_v2_chain=True))


def publish_release(path, plan):
    pin = dispatch.digest(dispatch.encode(plan))
    dispatch.save(path / "release.ok", dict(admission=pin, geometry=plan["geometry"],
                                             task_ids=[f"t{i}" for i in range(len(plan["geometry"]))]))
    return pin


def shard_identity(path, index=0):
    raw = (path / "release.ok").read_bytes()
    return dict(release_ok_sha256=dispatch.digest(raw), task_id=json.loads(raw)["task_ids"][index])


def publish_single_shard_receipts(path, plan, pin, wall):
    initial = dict(start=0, end=plan["total"], workers=1, cap_sec=plan["allocations"][0][3],
                   success=False, admission=pin, **shard_identity(path))
    done = dict(initial, success=True, reaped_sec=wall - dispatch.SUPERVISOR_SLACK_SEC,
                reaped_wall_sec=wall)
    dispatch.save(path / "start-0.json", initial)
    dispatch.save(path / "done-0.json", done)
    dispatch.save(path / "settled-0.json", dict(done, settled_wall_sec=done["reaped_sec"], wall_sec=wall))


def seal_predecessors(root, stages, spent, n=48, width=96):
    # Give each synthetic predecessor a complete, independently chargeable shard.
    prior = None
    for i, stage in enumerate(stages):
        path = root / stage
        total = dispatch.stage_counts(n)[stage]
        plan = dispatch.admit_stage(stage, "pin", [[0, total, 1]])
        pin = publish_release(path, plan)
        data = dict(stage=stage, n_target=n if i >= 3 else 48,
                    spent_sec=spent if stage == stages[-1] else (i + 1) * dispatch.MIN_CAP_SEC)
        wall = data["spent_sec"] - plan["spent_sec"]
        publish_single_shard_receipts(path, plan, pin, wall)
        if stage == "stage2-seal":
            data["max_workers"] = dispatch.target_workers(n, width)
        seal = dispatch.encode(dict(data, micro=False))
        (root / f"{stage}.json").write_bytes(seal)
        observed = dispatch.encode({"0": stored_final(wall)})
        (path / "observed-wall.json").write_bytes(observed)
        raw = dispatch.encode(dict(data, prior=prior, release="pin", seal=dispatch.digest(seal),
                                   release_ok_sha256=dispatch.digest((path / "release.ok").read_bytes()),
                                   observed_wall_sha256=dispatch.digest(observed)))
        (path / "settlement.json").write_bytes(raw)
        prior = dispatch.digest(raw)


def interrupt_publication(stage, marker):
    # Use a real kernel timer. Delay acknowledgement after the filesystem unlink.
    code = """from experiments import dispatch_or_upgrade_cluster as d
import json, signal, sys, time
root = d.Path(sys.argv[1])
start = root / "start-0.json"
d._hold_until_exit(start)
row = dict(json.loads(start.read_bytes()), success=True)
timer, unlink = signal.setitimer, d.Path.unlink
def speed_up(which, left):
    if not 8 < left <= 9:
        raise ValueError("lost the exit margin")
    timer(which, .25)
def hang(path, *args, **kwargs):
    unlink(path, *args, **kwargs)
    if path.name == sys.argv[2]:
        signal.pause()
signal.setitimer, d.Path.unlink = speed_up, hang
d._publish_shard(root / "done-0.json", time.monotonic() - 573., row, d._arm_parent_deadline)
"""
    result = subprocess.run([sys.executable, "-B", "-c", code, str(stage), marker],
                            cwd=ROOT, timeout=3, stdout=subprocess.DEVNULL)
    if result.returncode != -dispatch.signal.SIGALRM:
        raise AssertionError(f"expected SIGALRM, got {result.returncode}")
    return 128 - result.returncode


class SettlementTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.stage = root / "aggregate"
        self.stage.mkdir()
        self.args = SimpleNamespace(stage="aggregate", release="pin", observed_wall_sec=None)
        self.plan = dict(stage="aggregate", total=1, spent_sec=100200, prior=None, n_target=48, geometry=[[0, 1, 1]],
                         allocations=[[0, 1, 1, 600]])
        dispatch.save(self.stage / "admission.json", self.plan)
        publish_release(self.stage, self.plan)
        self.row = dict(admission=dispatch.digest(dispatch.encode(self.plan)), start=0, end=1,
                        workers=1, cap_sec=600, success=True, **shard_identity(self.stage))
        self.clock = 584.
        for mock in (patch.object(dispatch, "LEDGER", root), patch.object(dispatch, "OUT", root),
                     patch.object(dispatch, "check_admission", return_value=self.plan),
                     patch.object(dispatch, "time", SimpleNamespace(monotonic=lambda: self.clock)),
                     patch("builtins.print")):
            mock.start()
            self.addCleanup(mock.stop)
        self.done = self.stage / "done-0.json"
        self.settled = self.stage / "settled-0.json"
        dispatch.save(self.stage / "start-0.json", dict(self.row, success=False))

    def assert_blocked(self):
        try:
            charges = dispatch.completed("aggregate", self.plan)
        except ValueError:
            pass
        else:
            self.assertEqual(charges, [])
        with patch.object(suite, "finish_stage") as seal, self.assertRaises(ValueError):
            dispatch.finish(self.args)
        seal.assert_not_called()
        self.assertFalse((self.stage / "settlement.json").exists())

    def test_six_second_save_and_six_second_locked_close_cannot_settle(self):
        from contextlib import contextmanager

        save, open_file = dispatch.save, Path.open

        def slow_save(path, row):
            save(path, row)
            if path == self.done:
                self.clock += 6

        @contextmanager
        def slow_close(path, mode="r", *args, **kwargs):
            with open_file(path, mode, *args, **kwargs) as f:
                yield f
            if path == self.done and mode == "r+b":
                self.clock += 6

        with (patch.object(dispatch, "save", side_effect=slow_save),
              patch.object(Path, "open", slow_close), self.assertRaises(TimeoutError)):
            dispatch._publish_shard(self.done, 0., self.row)
        self.assertEqual(self.clock + dispatch.LAUNCH_BOOKKEEPING_SLACK_SEC, 601.)
        self.assertFalse(self.settled.exists())
        self.assertFalse(self.row["success"])
        self.assert_blocked()

    def test_crash_during_overrun_or_incomplete_start_never_refunds(self):
        dispatch.save(self.stage / "observed-wall.json", scheduler_result(599))
        self.assert_blocked()
        dispatch._publish_shard(self.done, 0., self.row)
        self.assertEqual(dispatch.completed("aggregate", self.plan), [(1, 599)])
        for name in ("unrelated.partial", "unrelated.overrun", "failed-start-0.json"):
            marker = self.stage / name
            marker.touch()
            self.assert_blocked()
            marker.unlink()
        # An interrupted overrun write must invalidate even a fully formed
        # new settlement. Also reproduce the old link-only crash exactly.
        self.done.with_suffix(".partial").write_bytes(b"{")
        self.assert_blocked()
        self.settled.unlink()
        dispatch.os.link(self.done, self.done.with_suffix(".settled"))
        self.assert_blocked()

    def test_failed_settlement_close_and_interrupted_overrun_write(self):
        from contextlib import contextmanager

        open_file = Path.open

        @contextmanager
        def crash(path, *args, **kwargs):
            with open_file(path, *args, **kwargs) as f:
                if path == self.done.with_suffix(".partial") and self.done.exists():
                    raise OSError("crash writing overrun marker")
                yield f
            if path == self.settled.with_suffix(".partial"):
                self.clock += 12

        with patch.object(Path, "open", crash), self.assertRaisesRegex(OSError, "crash"):
            dispatch._publish_shard(self.done, 0., self.row)
        self.assertTrue(self.done.with_suffix(".partial").exists())
        self.assertFalse(self.settled.exists())
        self.assert_blocked()

    def test_verify_matching_settlement_and_wait_for_parent_exit(self):
        dispatch._publish_shard(self.done, 0., self.row)
        self.assert_blocked()
        dispatch.save(self.stage / "observed-wall.json", scheduler_result(599))
        with (self.stage / "start-0.json").open("r+b") as parent:
            dispatch.fcntl.flock(parent, dispatch.fcntl.LOCK_EX)
            self.assert_blocked()
        self.assertEqual(dispatch.completed("aggregate", self.plan), [(1, 599)])
        for mutation in (dict(settled_wall_sec=601.), dict(wall_sec=584.), dict(workers=2),
                         dict(admission="other"), dict(settled_wall_sec=583.)):
            self.settled.write_bytes(dispatch.encode(dict(self.row, **mutation)))
            self.assert_blocked()

    def test_reconcile_scheduler_walls_and_retain_over_budget_observations(self):
        dispatch._publish_shard(self.done, 0., self.row)
        for obs in ({"1": 599}, {"0": -1}, {"0": math.nan}, {"0": True}, {"0": math.inf},
                    scheduler_result(599, False), scheduler_result(599, "0"), {"0": {"exit_code": 0}}):
            self.args.observed_wall_sec = obs
            with self.assertRaises(ValueError):
                dispatch.finish(self.args)
        self.args.observed_wall_sec = {"0": dict(observed_wall_sec=598., exit_code=0)}
        self.assert_blocked()
        for observed in (598., 599.01, 600.):
            self.args.observed_wall_sec = scheduler_result(observed)
            expected = 100200 + math.ceil(max(599., observed))
            (self.stage.parent / "aggregate.json").write_bytes(b"seal")
            with patch.object(suite, "finish_stage",
                              return_value=dict(n_target=48, spent_sec=expected)) as finish:
                dispatch.finish(self.args)
                finish.assert_called_once_with(self.stage.parent, "aggregate", expected)
            record = json.loads((self.stage / "settlement.json").read_bytes())
            self.assertEqual(record["observed_wall_sha256"], dispatch.digest(
                (self.stage / "observed-wall.json").read_bytes()))
            for name in ("settlement.json", "observed-wall.json"):
                (self.stage / name).unlink()
        self.args.observed_wall_sec = scheduler_result(math.nextafter(600., math.inf))
        with self.assertRaisesRegex(ValueError, "over-budget"):
            dispatch.finish(self.args)
        self.args.observed_wall_sec = None
        with self.assertRaisesRegex(ValueError, "over-budget"):
            dispatch.finish(self.args)

    def test_pool_deadline_does_not_depend_on_sibling_reads(self):
        self.clock = 582.
        row = dict(cap_sec=600, success=False)
        with (patch.object(dispatch.subprocess, "Popen") as start,
              patch.object(dispatch, "completed", side_effect=AssertionError("sibling read"))):
            start.return_value.wait.return_value = 0
            dispatch._run_guarded(["pool"], 0., row)
        start.return_value.wait.assert_called_once_with(timeout=3.)
        self.assertFalse(start.call_args.kwargs.get("start_new_session"))
        self.assertTrue(callable(start.call_args.kwargs["preexec_fn"]))
        pool_cmd = start.call_args.args[0]
        self.assertEqual(pool_cmd[:5], ["/usr/bin/timeout", "--kill-after=1", "-s", "TERM", "3.000"])
        self.assertIn("--pool", pool_cmd)
        self.assertEqual(pool_cmd[pool_cmd.index("--shard-began") + 1], "0.0")
        self.assertEqual(pool_cmd[pool_cmd.index("--child-deadline-sec") + 1], "585")
        self.assertEqual(row, dict(cap_sec=600, success=True))

    def test_kernel_deadline_survives_hung_publication_and_cleanup(self):
        self.assertGreater(dispatch.PARENT_EXIT_SLACK_SEC, 0)
        self.assertEqual(interrupt_publication(self.stage, "settled-0.partial"), 142)
        self.assertTrue(self.settled.exists())
        self.assertTrue((self.stage / "publishing-0.partial").exists())
        self.assert_blocked()

    def test_replanned_workers_fail_before_io_and_leave_a_charge(self):
        args = SimpleNamespace(stage="aggregate", start=0, end=480, workers=96,
                               allocation_plan=[[0, 480, 1, 1000]], admission="pin", pool=False)
        with (patch.object(dispatch, "_allocation_began", return_value=self.clock),
              patch.object(dispatch, "_arm_parent_deadline") as arm,
              patch.object(dispatch, "_check_allocation") as verify,
              self.assertRaisesRegex(ValueError, "unadmitted")):
            dispatch.shard(args, self.clock)
        verify.assert_not_called()
        self.assertLessEqual(arm.call_args.args[1] * 96, 1000.)
        failure = json.loads((self.stage / "failed-start-0.json").read_bytes())
        self.assertEqual(failure["charged_sec"], 1000.)
        self.assert_blocked()


class SchedulerReconciliationTests(unittest.TestCase):
    def prepare(self, stage="stage4-target-scip", *, publish=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for mock in (legacy_accounting(), patch.object(dispatch, "LEDGER", root), patch.object(dispatch, "OUT", root),
                     patch("builtins.print")):
            mock.start()
            self.addCleanup(mock.stop)
        self.stage = root / stage
        self.stage.mkdir()
        spent = 100200 if stage == "aggregate" else 96000
        seal_predecessors(root, suite.STAGES[:suite.STAGES.index(stage)], spent)
        geometry = [[0, 1, 1]] if stage == "aggregate" else [[0, 96, 4], [96, 192, 4]]
        self.plan = dispatch.admission(stage, "pin", geometry)
        dispatch.save(self.stage / "admission.json", self.plan)
        publish_release(self.stage, self.plan)
        self.previous = {}
        for i, (start, end, workers, cap) in enumerate(self.plan["allocations"]):
            row = dict(admission=dispatch.digest(dispatch.encode(self.plan)), start=start, end=end,
                       workers=workers, cap_sec=cap, success=False, **shard_identity(self.stage, i))
            dispatch.save(self.stage / f"start-{start}.json", row)
            if start == 0 and not publish:
                continue
            # All stage 4 caps stay at 598 after the aggregate floor is reserved.
            reaped = 584 if stage == "aggregate" else (583 if start else 573)
            with patch.object(dispatch, "time", SimpleNamespace(monotonic=lambda: reaped)):
                dispatch._publish_shard(self.stage / f"done-{start}.json", 0., dict(row, success=True))
        if len(geometry) == 2:
            self.previous = {"96": stored_final(598)}
            with self.assertRaisesRegex(ValueError, "incomplete"):
                dispatch.finish(SimpleNamespace(stage=stage, release="pin", admission=None,
                                                observed_wall_sec=scheduler_result(598, start=96)))
            self.assertEqual(dispatch.completed(stage, self.plan), [])

    def request(self, wall, code=0):
        return SimpleNamespace(stage=self.stage.name, release="pin", admission=None,
                               observed_wall_sec=scheduler_result(wall, code))

    @staticmethod
    def seal(root, stage, spent):
        data = dict(stage=stage, n_target=48, spent_sec=spent, micro=False)
        dispatch.save(root / f"{stage}.json", data)
        return data

    def assert_blocked(self, expected, *, contradiction=False):
        actual = json.loads((self.stage / "observed-wall.json").read_bytes())
        self.assertEqual(actual, self.previous | {"0": expected})
        if contradiction:
            with self.assertRaisesRegex(ValueError, "contradiction"):
                dispatch.completed(self.stage.name, self.plan)
        else:
            self.assertEqual(dispatch.completed(self.stage.name, self.plan), [])
        self.assertFalse((self.stage / "settlement.json").exists())
        if self.stage.name != "aggregate":
            with self.assertRaises(FileNotFoundError):
                dispatch.admission("aggregate", "pin", [[0, 1, 1]])

    def overlap(self, stage, low, high, before, after):
        from concurrent.futures import ThreadPoolExecutor
        import threading

        self.prepare(stage)
        waiting = threading.Event()
        flock = dispatch.fcntl.flock

        def contend(lock, mode):
            if mode == dispatch.fcntl.LOCK_EX:
                with self.assertRaises(BlockingIOError):
                    flock(lock, mode | dispatch.fcntl.LOCK_NB)
                waiting.set()
            flock(lock, mode)

        def during_seal(root, name, spent):
            self.assertEqual(spent, before)
            with patch.object(dispatch.fcntl, "flock", contend):
                self.retry = pool.submit(dispatch.finish, self.request(high))
                self.assertTrue(waiting.wait(3))
                self.assertEqual(json.loads((self.stage / "observed-wall.json").read_bytes()),
                                 self.previous | {"0": stored_final(low)})
            return self.seal(root, name, spent)

        with (ThreadPoolExecutor(max_workers=1) as pool,
              patch.object(suite, "finish_stage", side_effect=during_seal) as seal):
            dispatch.finish(self.request(low))
            with self.assertRaisesRegex(ValueError, "contradiction"):
                self.retry.result(timeout=3)
            seal.assert_called_once()
        actual = json.loads((self.stage / "observed-wall.json").read_bytes())
        self.assertEqual(actual, self.previous | {"0": stored_final(high, attested=low)})
        record = json.loads((self.stage / "settlement.json").read_bytes())
        self.assertNotEqual(record["observed_wall_sha256"],
                            dispatch.digest((self.stage / "observed-wall.json").read_bytes()))
        if stage == "aggregate":
            self.assertEqual(self.plan["spent_sec"] + high, after)
            with self.assertRaisesRegex(ValueError, "contradiction"):
                dispatch.finish(self.request(low))
        else:
            self.assertEqual(self.plan["spent_sec"] + 4 * (high + 598), after)
            with self.assertRaisesRegex(ValueError, "unconfirmed"):
                dispatch.admission("aggregate", "pin", [[0, 1, 1]])

    def test_aggregate_overlapping_observations(self):
        self.overlap("aggregate", 599, 601, 100799, 100801)

    def test_stage4_overlapping_observations_block_aggregate(self):
        self.overlap("stage4-target-scip", 588, 604, 100744, 100808)

    def test_lower_retry_cannot_erase_100808_and_settle_at_100744(self):
        self.prepare()
        with patch.object(suite, "finish_stage") as seal:
            for wall, error in ((604, "over-budget"), (588, "contradiction")):
                with self.assertRaisesRegex(ValueError, error):
                    dispatch.finish(self.request(wall))
                self.assert_blocked(stored_final(604), contradiction=error == "contradiction")
            seal.assert_not_called()

    def test_late_failure_invalidates_previously_clean_settlement(self):
        self.prepare()
        with patch.object(suite, "finish_stage", side_effect=self.seal):
            dispatch.finish(self.request(588))
        plan = dispatch.admission("aggregate", "pin", [[0, 1, 1]])
        self.assertEqual(plan["spent_sec"], 100744)
        with self.assertRaises(ValueError):
            dispatch.finish(self.request(587, 142))
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            dispatch.admission("aggregate", "pin", [[0, 1, 1]])

    def test_sigalrm_after_unlink_cannot_release_or_advance(self):
        self.prepare(publish=False)
        code = interrupt_publication(self.stage, "publishing-0.partial")
        self.assertEqual(code, 142)
        self.assertFalse(list(self.stage.glob("*.partial")))
        for kind in ("done", "settled"):
            self.assertTrue(json.loads((self.stage / f"{kind}-0.json").read_bytes())["success"])
        self.assertEqual(dispatch.completed(self.stage.name, self.plan), [])
        with patch.object(suite, "finish_stage") as seal:
            for request, error in ((self.request(579, code), "incomplete"),
                                   (self.request(578), "contradiction")):
                with self.assertRaisesRegex(ValueError, error):
                    dispatch.finish(request)
                self.assert_blocked(stored_final(579, code), contradiction=error == "contradiction")
            seal.assert_not_called()


class AllocationTests(unittest.TestCase):
    @staticmethod
    def released_seal(root, ledger, stage, spent):
        plan = dispatch._plan(dict(stage=stage, total=10, spent_sec=0, n_target=48, max_workers=None),
                              [[0, 10, 1]])
        path = ledger / stage
        path.mkdir()
        dispatch.save(path / "admission.json", plan)
        pin = publish_release(path, plan)
        publish_single_shard_receipts(path, plan, pin, spent)
        dispatch.save(path / "observed-wall.json", scheduler_result(20))
        return suite.dispatcher_execution_context(
            root, stage=stage, ledger_root=ledger, admission_pin=pin,
            release_ok_sha256=dispatch.digest((path / "release.ok").read_bytes()), action="finish_stage")

    def test_stage2_seals_joint_decision_before_target_creation(self):
        stage = suite.STAGES[3]
        cv = dict(mean_return_by_arm=dict.fromkeys(suite.PAIRED, 0.))
        blob = pickle.dumps(dict(policy=dict(train=dict(cv=cv)), scores=[0.],
                                 cal_sec=2., cs_cal_sec=0., cal_map_sec=0.))
        read = Path.read_bytes
        for spent, n, width in ((98800, 48, 4), (99200, 32, 4), (99500, 0, 0)):
            with (self.subTest(spent=spent), tempfile.TemporaryDirectory() as d,
                  tempfile.TemporaryDirectory() as ledger,
                  patch.object(dispatch, "OUT", Path(d)), patch.object(dispatch, "LEDGER", Path(ledger)),
                  self.released_seal(Path(d), Path(ledger), stage, spent),
                  patch.object(suite, "_barrier", return_value=dict(
                      n_target=48, spent_sec=0, sha256="training-and-calibration")),
                  patch.object(Path, "read_bytes", lambda p: blob if p.suffix == ".pkl" else read(p)),
                  patch.object(suite, "_item_metadata", return_value=dict(digest=sha256(blob).hexdigest(), round_sec=2))):
                root = Path(d)
                suite.finish_stage(root, stage, spent)
                seal = suite._read_seal(root, stage)
                self.assertEqual((seal["round_sec"], seal["n_target"]), (20., n))
                self.assertEqual(seal["max_workers"], dispatch.target_workers(n, width) if n else {})
                self.assertEqual(list(root.iterdir()), [root / "stage2-seal.json"])

    def test_late_startup_cannot_revive_expired_allocation(self):
        args = SimpleNamespace(stage="stage1-fit", start=0, end=1, workers=1,
                               pool=False, release="pin",
                               allocation_plan=[[0, 1, 1, 600], [1, 10, 1, 5400]])
        env = dict.fromkeys(dispatch.THREADS, "1")
        env.update(SCHEDULEURM_CPU_SHARD_START="0", SCHEDULEURM_CPU_SHARD_END="1",
                   SCHEDULEURM_CPU_WORKERS="1", SCHEDULEURM_TASK_ID="t0")
        plan = dict(total=10, n_target=48, spent_sec=94800, geometry=[[0, 1, 1], [1, 10, 1]],
                    allocations=args.allocation_plan)
        # Two seconds elapsed before Python entered the shard.
        clock = [2.]

        def late(*args):
            clock[0] = 600. - suite.SUPERVISOR_SLACK_SEC

        with (tempfile.TemporaryDirectory() as d, patch.object(dispatch, "LEDGER", Path(d)),
              patch.dict(dispatch.os.environ, env), patch.object(dispatch.signal, "signal"),
              patch.object(dispatch.socket, "gethostname", return_value="node001"),
              patch.object(dispatch, "_allocation_began", return_value=0.),
              patch.object(dispatch, "_arm_parent_deadline"),
              patch.object(dispatch, "_hold_until_exit", side_effect=late),
              patch.object(dispatch, "verify_release"),
              patch.object(dispatch, "check_admission", return_value=plan),
              patch.object(dispatch, "time", SimpleNamespace(monotonic=lambda: clock[0])),
              patch.object(dispatch.subprocess, "Popen") as start, patch("builtins.print")):
            stage = Path(d) / args.stage
            stage.mkdir()
            args.admission = publish_release(stage, plan)
            with self.assertRaises(TimeoutError):
                dispatch.shard(args, clock[0])
            start.assert_not_called()
            failed = json.loads((stage / "done-0.json").read_bytes())
            self.assertFalse(failed["success"])
            self.assertEqual((failed["reaped_sec"], failed["reaped_wall_sec"], failed["cap_sec"]),
                             (585, 600, 600))

    def test_stage_admission_uses_joint_seal_even_at_full_predecessor_spend(self):
        for spent, expected_n, width in ((98800, 48, 4), (99003, 48, 1), (99004, 32, 12),
                                         (99200, 32, 4), (99387, 32, 1), (99388, 0, 0)):
            n, projection, caps = suite.target_gate(spent, 20)
            self.assertEqual(n, expected_n)
            if not n:
                self.assertEqual(caps, {})
                continue
            self.assertEqual(caps, dict(zip(suite.STAGES[4:], (width, width, 1))))
            self.assertLessEqual(projection[str(n)] + 15 * sum(caps.values()), 100800)
            for full in (False, True):
                cumulative = spent
                for index, stage in enumerate(suite.STAGES[4:], 4):
                    with (self.subTest(stage=stage, full=full, spent=spent),
                          tempfile.TemporaryDirectory() as d,
                          legacy_accounting(),
                          patch.object(dispatch, "LEDGER", Path(d)),
                          patch.object(dispatch, "OUT", Path(d))):
                        seal_predecessors(Path(d), suite.STAGES[:index], cumulative, n, width)
                        total = dispatch.stage_counts(n)[stage]
                        if spent == 98800 and index == 4:
                            with self.assertRaisesRegex(ValueError, "worker cap"):
                                dispatch.admission(stage, "pin", [(i, i + 80, 16) for i in range(0, 480, 80)])
                        w = caps[stage]
                        # Force uneven rounding of slot boundaries whenever possible.
                        parts = [[i, i + 1, 1] for i in range(w)]
                        geometry = dispatch.scheduler_geometry(total, w, parts)
                        plan = dispatch.admission(stage, "pin", geometry)
                        self.assertEqual(plan["max_workers"], caps)
                        self.assertTrue(all(cap >= 16 for *_, cap in plan["allocations"]))
                        upper = dispatch.reservation_upper(plan["allocations"])
                        reserve = dispatch.downstream_reserve_sec(stage, n, caps)
                        self.assertEqual(reserve, 16 * sum(caps[s] for s in suite.STAGES[index + 1:]))
                        self.assertLessEqual(cumulative + upper + reserve, 100800)
                        cumulative += upper if full else 16 * w
                        if spent == 98800 and full:
                            self.assertEqual((reserve, upper // w, cumulative), (
                                (80, 480, 100720), (16, 16, 100784), (0, 16, 100800))[index - 4])
        self.assertEqual(suite.target_gate(100, 1, max_pool_workers=42)[2][suite.STAGES[4]], 32)
        with self.assertRaises(ValueError):
            dispatch.worker_cap_sec(100800 - 15, 1, 1, 1)
        self.assertEqual(dispatch.worker_cap_sec(100800 - 16, 1, 1, 1), 16)

    def test_parent_kills_and_reaps_group_at_fixed_deadline(self):
        row = dict(cap_sec=600, success=False)
        with (patch.object(dispatch, "time", SimpleNamespace(monotonic=lambda: 0.)),
              patch.object(dispatch.subprocess, "Popen") as start,
              patch.object(dispatch.os, "killpg") as kill):
            pool = start.return_value
            pool.wait.side_effect = [subprocess.TimeoutExpired("pool", 585.), -9]
            with self.assertRaises(TimeoutError):
                dispatch._run_guarded(["pool"], 0., row)
            self.assertEqual(pool.wait.call_args_list[0].kwargs, dict(timeout=585.))
            self.assertEqual(pool.wait.call_count, 2)
            kill.assert_called_once_with(pool.pid, dispatch.signal.SIGKILL)
        self.assertEqual(row, dict(cap_sec=600, success=False))

    def test_late_success_cannot_extend_cap(self):
        for slack in (1, 0):
            clock = [0.]
            row = dict(cap_sec=600, success=False)

            def wait(timeout=None):
                if timeout is not None:
                    clock[0] = timeout - slack
                return 0

            proc = SimpleNamespace(pid=123, wait=wait)
            with (patch.object(dispatch, "time", SimpleNamespace(monotonic=lambda: clock[0])),
                  patch.object(dispatch.subprocess, "Popen", return_value=proc),
                  patch.object(dispatch.os, "killpg") as kill):
                if slack:
                    dispatch._run_guarded(["pool"], 0., row)
                    kill.assert_not_called()
                    self.assertEqual(row, dict(cap_sec=600, success=True))
                else:
                    with self.assertRaises(TimeoutError):
                        dispatch._run_guarded(["pool"], 0., row)
                    kill.assert_called_once()
                    self.assertEqual(row, dict(cap_sec=600, success=False))

    def test_six_second_publication_is_charged_and_overrun_fails_closed(self):
        plan = dict(total=1, spent_sec=100200, geometry=[[0, 1, 1]],
                         allocations=[[0, 1, 1, 600]])
        save = dispatch.save
        for reaped, delay in ((582, 6), (592, 6), (584, 12)):
            clock = [float(reaped)]
            row = dict(admission=dispatch.digest(dispatch.encode(plan)), start=0, end=1,
                       workers=1, cap_sec=600, success=True)
            def publish(path, data):
                save(path, data)
                if path.name == "done-0.json":
                    if data["success"]:
                        self.assertEqual(dispatch.completed("aggregate", plan), [])
                    clock[0] += delay

            with (tempfile.TemporaryDirectory() as d,
                  patch.object(dispatch, "LEDGER", Path(d)),
                  patch.object(dispatch, "time", SimpleNamespace(monotonic=lambda: clock[0])),
                  patch.object(dispatch, "save", side_effect=publish),
                  patch("builtins.print")):
                path = Path(d) / "aggregate" / "done-0.json"
                path.parent.mkdir()
                publish_release(path.parent, plan)
                row.update(shard_identity(path.parent))
                save(path.parent / "start-0.json", dict(row, success=False))
                if reaped + delay + dispatch.LAUNCH_BOOKKEEPING_SLACK_SEC <= 600:
                    dispatch._publish_shard(path, 0., row)
                    self.assertEqual(row["settled_wall_sec"], reaped + delay)
                    self.assertEqual(row["reaped_wall_sec"], reaped + 15)
                    self.assertGreaterEqual(row["wall_sec"], clock[0] + 5)
                    self.assertEqual(dispatch.completed("aggregate", plan), [])
                    save(path.parent / "observed-wall.json", scheduler_result(clock[0]))
                    self.assertEqual(dispatch.completed("aggregate", plan), [(1, row["wall_sec"])])
                else:
                    with self.assertRaises(TimeoutError):
                        dispatch._publish_shard(path, 0., row)
                    self.assertFalse(row["success"])
                    self.assertEqual(row["wall_sec"], clock[0])
                    with self.assertRaises(ValueError):
                        dispatch.completed("aggregate", plan)

    def test_refund_waits_for_settlement_acknowledgement(self):
        clock = [584.]
        plan = dict(total=1, spent_sec=100200, geometry=[[0, 1, 1]],
                         allocations=[[0, 1, 1, 600]])
        row = dict(admission=dispatch.digest(dispatch.encode(plan)), start=0, end=1,
                   workers=1, cap_sec=600, success=True)
        link = dispatch.os.link

        def delayed_ack(source, target):
            link(source, target)
            if target.name == "settled-0.json":
                self.assertEqual(dispatch.completed("aggregate", plan), [])
                clock[0] += 12

        with (tempfile.TemporaryDirectory() as d, patch.object(dispatch, "LEDGER", Path(d)),
              patch.object(dispatch, "time", SimpleNamespace(monotonic=lambda: clock[0])),
              patch.object(dispatch.os, "link", side_effect=delayed_ack), patch("builtins.print")):
            path = Path(d) / "aggregate" / "done-0.json"
            path.parent.mkdir()
            publish_release(path.parent, plan)
            row.update(shard_identity(path.parent))
            dispatch.save(path.parent / "start-0.json", dict(row, success=False))
            with self.assertRaises(TimeoutError):
                dispatch._publish_shard(path, 0., row)
            self.assertFalse(row["success"])
            with self.assertRaises(ValueError):
                dispatch.completed("aggregate", plan)

    def test_pool_spawns_with_registered_item_order(self):
        args = SimpleNamespace(stage=suite.STAGES[4], start=6, end=12, workers=2,
                               admission="admission-pin", release_ok_sha256="release-pin",
                               shard_began=37., child_deadline_sec=18)
        with patch("multiprocessing.get_context") as context:
            dispatch.run_pool(args, dict(n_target=32, total=320))
        context.assert_called_once_with("spawn")
        context.return_value.Pool.assert_called_once_with(
            2, initializer=dispatch._init_worker, initargs=(dispatch.os.getpid(), 37., 18))
        pool = context.return_value.Pool.return_value.__enter__.return_value
        jobs = [(args.stage, *item, "admission-pin", "release-pin", (6, 12, 2))
                for item in suite.stage_items(args.stage, 32)[6:12]]
        pool.starmap.assert_called_once_with(dispatch._run_item, jobs, chunksize=1)


if __name__ == "__main__":
    unittest.main()
