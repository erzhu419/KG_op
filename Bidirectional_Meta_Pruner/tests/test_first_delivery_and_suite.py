"""Non-formal, single-worker regression tests for the OR v2 delivery contract."""
import base64
from dataclasses import asdict, replace
from hashlib import sha256
import zlib
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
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

    def test_separate_grades_and_expected_loss(self):
        t = trace()
        with patch.object(sb, "monotonic", return_value=.8):
            t.record(99., 100., col_values=[0, 0, 1])
        run = dict(first_delivery=asdict(t.first_delivery), terminal_verified_u=99)
        for lower, upper, valid, grade in ((99, 99, True, "GOOD"), (98, 99, True, "AMBIGUOUS"),
                                            (98, 98, True, "BAD"), (99, 99, False, "AMBIGUOUS")):
            ref = dict(l_ref=lower, u_ref=upper, ref_valid=valid)
            s = fd.grade_run(run, ref)
            self.assertEqual(s["grade"], grade)
            self.assertEqual(s["service_sec"], .8 if grade == "GOOD" else 30.)
            if grade == "BAD":
                exact = (Fraction(100, 98) - Fraction(102, 100)) * Fraction(1010, 102)
                self.assertEqual(Fraction(s["first"]["loss_exact"][1]), exact)
                self.assertEqual(s["terminal"]["loss"], [0., 0.])
        run["first_delivery"]["l_source"] = "restricted_domain"
        with self.assertRaises(ValueError):
            fd.grade_run(run, ref)
        run["first_delivery"] = asdict(trace().first_delivery)
        score = fd.grade_run(run, ref)
        self.assertEqual((score["grade"], score["expected_delivery_loss"]), ("UNCERTIFIED", 0.))

    def test_predual_safe_only_and_strict_crossing(self):
        tick = dict(elapsed=.1, u_best=100, l_best=-math.inf, g_hat=None, bound_scope="full_domain")
        self.assertEqual(fd.compute_safe_cs_warm_score([tick], 99), math.inf)
        self.assertEqual(fd.compute_safe_cs_warm_score([tick], 90), 0.)
        first = dict(tick, u_best=110, l_best=90, g_hat=.2)
        second = dict(tick, elapsed=.2, l_best=92, g_hat=.1)
        self.assertEqual(fd.compute_safe_cs_warm_score([first, second], 99), .1)
        for bad in (dict(elapsed=.05), dict(elapsed=30.001), dict(g_hat=-.1), dict(l_best=101),
                    dict(g_hat=None), dict(bound_scope="restricted_domain")):
            self.assertEqual(fd.compute_safe_cs_warm_score([first, dict(second, **bad)], 99), 0.)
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
                monitor = fd.CSWarmFixed(model, lp, kappa=1.)
                r = sb.solve_mcnf_unified(
                    inst, backend, warm_start_y=np.ones(inst.n_arcs), solver_seed=inst.seed,
                    cs_callback=monitor, initial_full_lp_bound=lp, require_pyscipopt=True,
                    pre_elapsed_sec=time.monotonic() - start)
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
        self.assertEqual(r.first_delivery.cert_type, "restricted_conformal")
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

    def test_smoke_receipt(self):
        data = json.loads(suite.SMOKE_FILE.read_bytes())
        self.assertEqual([data[k] for k in ("formal", "seed_base", "n_trn", "n_cal", "n_target")],
                         [False, 999000, 12, 6, 4])
        self.assertEqual(data["selector_before_targets"], data["selector_after_targets"])
        self.assertEqual(data["cs_kappa"], 0.)
        for name in ("cs_control", "scip_cs_control"):
            control = data[name]
            self.assertEqual(control["receipt"]["cert_type"], "conformal_early_stop")
            self.assertEqual(control["receipt"]["trigger_source"], "callback")
        self.assertEqual(data["backends"][suite.STAGES[5]]["pyscipopt_version"], "6.2.1")
        self.assertLess(data["wall_sec"], 60)
        for b in data["backends"].values():
            self.assertGreater(b["issued"], 0)
            for entry in b["entries"]:
                r = entry["receipt"]
                if r["issued"]:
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


if __name__ == "__main__":
    unittest.main()
