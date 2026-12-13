"""Public source integrity, recurring FC-MCNF draws and single-thread solver checks."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import postseal_external
from src.benchmarks import solver_backends as solvers
from src.benchmarks.optionc_loose_lp_families import MCNFInstance, build_mcnf_highs, solve_lp_value
from src.benchmarks.public_or_topologies import (
    PUBLIC_TOPOLOGY_REGISTRY,
    generate_canad_instance,
    generate_public_mcnf_instance,
    generate_sndlib_instance,
    list_public_topologies,
    load_canad_base,
    load_siouxfalls_instance,
    load_sndlib_base,
    topology_metadata,
    verify_raw_manifest,
)
from src.benchmarks.solver_backends import available_backends, solve_mcnf_unified
from src.stalactite.mcnf_localization import extract_mcnf_predecision_features


FAST = ("canad_r02.1", "sndlib_abilene")


def graph(inst):
    return csr_matrix((np.ones(inst.n_arcs), (inst.arc_u, inst.arc_v)),
                      shape=(inst.n_nodes, inst.n_nodes))


class PublicTopologyTests(unittest.TestCase):
    def test_manifest_and_registry(self):
        manifest = verify_raw_manifest()
        self.assertEqual(len(manifest), 20)
        expected = (set(manifest) - {"siouxfalls"}) | {
            "siouxfalls_original", "siouxfalls_hop_scaled",
        }
        self.assertEqual(len(expected), 21)
        self.assertCountEqual(list_public_topologies(), expected)
        self.assertEqual(set(PUBLIC_TOPOLOGY_REGISTRY), expected)
        for family in expected:
            source = "siouxfalls" if family.startswith("siouxfalls_") else family
            info = topology_metadata(family)
            self.assertEqual(info["family"], family)
            self.assertEqual(info["sha256"], manifest[source]["sha256"])

    def test_same_size_digest_mismatch(self):
        read = Path.read_bytes

        def corrupted(path):
            data = read(path)
            return b"!" + data[1:] if path.name == "sndlib_ta1.txt" else data

        with patch.object(Path, "read_bytes", corrupted):
            with self.assertRaises(ValueError):
                verify_raw_manifest()
            with self.assertRaises(ValueError):
                load_sndlib_base("ta1")

    def test_all_recurring_instances(self):
        directed_graphs = set()
        for family in list_public_topologies():
            with self.subTest(family=family):
                inst = generate_public_mcnf_instance(family, 1000)
                self.assertIsInstance(inst, MCNFInstance)
                self.assertEqual(inst.seed, 1000)
                np.testing.assert_equal(vars(inst), vars(generate_public_mcnf_instance(family, 1000)))
                info = topology_metadata(family)
                for field in ("n_nodes", "n_arcs", "n_comm"):
                    self.assertEqual(getattr(inst, field), info[field])
                for a, b, n in ((inst.arc_u, inst.arc_v, inst.n_arcs),
                                (inst.comm_o, inst.comm_d, inst.n_comm)):
                    self.assertEqual(a.shape, (n,))
                    self.assertEqual(b.shape, (n,))
                    self.assertTrue(np.all(a != b))
                    for nodes in (a, b):
                        self.assertTrue(np.issubdtype(nodes.dtype, np.integer))
                        self.assertTrue(np.all((nodes >= 0) & (nodes < inst.n_nodes)))
                arcs = list(zip(inst.arc_u, inst.arc_v))
                self.assertEqual(len(set(arcs)), inst.n_arcs)
                directed_graphs.add((inst.n_nodes, frozenset(arcs)))
                if family.startswith("sndlib_"):
                    self.assertEqual(arcs, sorted((v, u) for u, v in arcs))
                    self.assertLessEqual(inst.n_comm, 36)
                self.assertEqual(connected_components(graph(inst), connection="strong")[0], 1)
                for costs in (inst.fixed_cost, inst.var_cost, inst.arc_cap):
                    self.assertEqual(costs.shape, (inst.n_arcs,))
                self.assertEqual(inst.comm_dem.shape, (inst.n_comm,))
                for values in (inst.fixed_cost, inst.var_cost, inst.arc_cap,
                               inst.comm_dem, inst.outsource_penalty):
                    self.assertTrue(np.all(np.isfinite(values) & (values > 0)))
        self.assertEqual(len(directed_graphs), 16)

    def test_canad_nominal_native_rows(self):
        for path in sorted((ROOT / "data/public_or_raw").glob("canad_*.dow")):
            with self.subTest(name=path.stem):
                inst = generate_canad_instance(path.stem, seed=0)
                v, e, k = np.loadtxt(path, dtype=int, skiprows=1, max_rows=1)
                self.assertEqual((inst.n_nodes, inst.n_arcs, inst.n_comm), (v, e, k))
                arcs = np.column_stack((inst.arc_u + 1, inst.arc_v + 1, inst.var_cost,
                                        inst.arc_cap, inst.fixed_cost))
                ods = np.column_stack((inst.comm_o + 1, inst.comm_d + 1, inst.comm_dem))
                np.testing.assert_array_equal(arcs, np.loadtxt(path, skiprows=2, max_rows=e)[:, :5])
                np.testing.assert_array_equal(ods, np.loadtxt(path, skiprows=2 + e))

    def test_canad_perturbation_stream(self):
        nominal = load_canad_base("r02.1")
        draw = generate_canad_instance("r02.1", 123)
        rng = np.random.default_rng(123)
        np.testing.assert_allclose(draw.comm_dem, nominal.comm_dem * rng.lognormal(0, .25, 25))
        np.testing.assert_allclose(draw.var_cost, nominal.var_cost * rng.uniform(.92, 1.08, 35))
        np.testing.assert_allclose(draw.fixed_cost, nominal.fixed_cost * rng.uniform(.92, 1.08, 35))
        np.testing.assert_allclose(draw.arc_cap, nominal.arc_cap * rng.uniform(.95, 1.05, 35))

    def test_sndlib_demands_and_parallel_links(self):
        # Three demands tie at 198. The first two by node index must survive.
        polska = load_sndlib_base("polska", max_k=2)
        self.assertEqual(list(zip(polska.comm_o, polska.comm_d, polska.comm_dem)),
                         [(0, 5, 198), (1, 6, 198)])
        pdh = generate_sndlib_instance("pdh", seed=0)
        self.assertEqual((pdh.n_nodes, pdh.n_arcs, pdh.n_comm), (11, 68, 24))
        self.assertEqual(pdh.comm_dem.sum(), 4621)
        ta1 = load_sndlib_base("ta1")
        self.assertEqual((ta1.n_nodes, ta1.n_arcs, ta1.n_comm), (24, 102, 36))
        self.assertEqual(ta1.comm_dem.sum(), 6871803)
        # Repeated OD records are separate commodities even on a single directed arc.
        np.testing.assert_array_equal(ta1.comm_dem[(ta1.comm_o == 1) & (ta1.comm_d == 14)],
                                      [819678, 206431])

    def test_sndlib_native_link_economics(self):
        for name, head, expected in (("pdh", 8, 691901), ("polska", 10, 156 + 468),
                                     ("atlanta", 5, 1090000)):
            with self.subTest(name=name):
                inst = load_sndlib_base(name)
                arc = (inst.arc_u == 0) & (inst.arc_v == head)
                np.testing.assert_array_equal(inst.fixed_cost[arc], [expected])
                if name == "atlanta":
                    np.testing.assert_array_equal(inst.var_cost, np.full(inst.n_arcs, 67.8))
                else:
                    self.assertAlmostEqual(inst.var_cost.mean() * inst.comm_dem.mean(),
                                           np.median(inst.fixed_cost))

    def test_sioux_against_sealed_generator_and_actual_hops(self):
        original = load_siouxfalls_instance(1000, "original")
        reference = postseal_external._instance(postseal_external._links(), 1000)
        np.testing.assert_equal(vars(original), vars(reference))
        scaled = load_siouxfalls_instance(1000)
        for field in ("arc_u", "arc_v", "comm_o", "comm_d", "comm_dem", "var_cost"):
            np.testing.assert_array_equal(getattr(scaled, field), getattr(original, field))
        hops = shortest_path(graph(original), unweighted=True)[original.comm_o, original.comm_d]
        self.assertEqual(hops.mean(), 77 / 26)
        # Each capacity is independently rounded to cents after scaling.
        np.testing.assert_allclose(scaled.arc_cap, original.arc_cap * hops.mean(), rtol=0, atol=.02)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            load_sndlib_base("pdh", max_k=0)
        with self.assertRaises(ValueError):
            generate_canad_instance("r02.1", 7, cost_jitter=1.5)
        with self.assertRaises(ValueError):
            load_siouxfalls_instance(1000, "unknown")

    def test_predecision_features(self):
        for family in FAST + ("siouxfalls_original", "siouxfalls_hop_scaled"):
            with self.subTest(family=family):
                inst = generate_public_mcnf_instance(family, 1000)
                features = extract_mcnf_predecision_features(inst)
                self.assertEqual(features.arc_features.shape, (inst.n_arcs, 35))
                self.assertTrue(np.isfinite(features.arc_features).all())
                self.assertTrue(0 < features.z_lp < np.inf)


class UnifiedSolverTests(unittest.TestCase):
    def exact(self, inst, backend, **kwargs):
        result = solve_mcnf_unified(inst, backend, time_limit=10., mip_rel_gap=0., **kwargs)
        self.assertEqual(result.backend, backend)
        self.assertEqual(result.status, "Optimal")
        self.assertEqual(result.time_limit, 10.)
        if kwargs.get("warm_start_y") is None:
            self.assertIsNone(result.warm_start_accepted)
        self.assertTrue(0 < result.u_final < np.inf)
        self.assertAlmostEqual(result.l_final / result.u_final, 1., delta=1e-6)
        self.assertAlmostEqual(result.rel_gap, 0., delta=1e-6)
        self.assertEqual(len(result.y_final), inst.n_arcs)
        self.assertTrue(set(result.y_final) <= {0, 1})
        for events in (result.incumbent_events, result.bound_events):
            self.assertTrue(events)
            times = [event[0] for event in events]
            self.assertEqual(times, sorted(times))
            self.assertTrue(0 <= times[0] <= times[-1] <= min(result.wall_sec, result.time_limit))
        self.assertEqual(result.in_budget_u_final, result.incumbent_events[-1][1])
        self.assertEqual(result.in_budget_l_final, result.bound_events[-1][1])
        return result

    def test_native_gap_settings(self):
        import highspy

        for gap in (0., .0197):
            with self.subTest(gap=gap):
                highs = highspy.Highs()
                solvers._configure_highs_gap(highs, gap)
                self.assertEqual(highs.getOptionValue("mip_rel_gap")[1], gap)
                self.assertEqual(highs.getOptionValue("mip_abs_gap")[1], 0.)
                converted = gap / (1. - gap)
                scip = Mock()
                solvers._configure_scip_gap(scip, gap)
                scip.setRealParam.assert_any_call("limits/gap", converted)
                scip.setRealParam.assert_any_call("limits/absgap", 0.)
                model, params = Mock(), Mock()
                solvers._configure_ortools_gap(model, params, gap)
                params.SetDoubleParam.assert_any_call(params.RELATIVE_MIP_GAP, converted)
                native = model.SetSolverSpecificParametersAsString.call_args.args[0]
                settings = dict(line.replace(" ", "").split("=") for line in native.splitlines())
                self.assertEqual(float(settings["limits/gap"]), converted)
                self.assertEqual(float(settings["limits/absgap"]), 0.)
        inst = load_canad_base("r02.1")
        for gap in (-.01, 1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                solve_mcnf_unified(inst, mip_rel_gap=gap, time_limit=0.)

    def test_exact_gap_certificate(self):
        # 3 / 10 rounds down to the float .3, so a rounded gap would pass incorrectly.
        for lower, upper, gap, expected in ((100., 102., .0197, True), (7., 10., .3, False),
                                            (0., 10., .9, False), (11., 10., 0., False)):
            with self.subTest(lower=lower, upper=upper, gap=gap):
                trace = solvers._Trace("highs", 0, 1., gap=gap)
                result = trace.finish("Optimal", lower, upper)
                self.assertIs(result.certified_gap_ok, expected)
                self.assertIs(result.certified_in_budget, expected)

    def test_in_budget_events_exclude_late_improvements(self):
        trace = solvers._Trace("highs", 0, 1., start=0., gap=.02)
        with patch.object(solvers, "monotonic", side_effect=[1., 1.01, 1.02]):
            trace.record(90., 100.)  # Exactly on the deadline.
            trace.record(95., 99.)
            result = trace.finish("Optimal", 98., 98.)
        self.assertEqual(result.wall_sec, 1.02)
        self.assertEqual((result.l_final, result.u_final), (98., 98.))
        self.assertEqual(result.bound_events, [(1., 90., 0)])
        self.assertEqual(result.incumbent_events, [(1., 100.)])
        self.assertEqual((result.in_budget_l_final, result.in_budget_u_final), (90., 100.))
        self.assertEqual(result.in_budget_rel_gap, .1)
        self.assertFalse(result.certified_gap_ok)
        self.assertFalse(result.certified_in_budget)

    def test_late_terminal_only_scip_has_no_evidence(self):
        trace = solvers._Trace("scip", 0, 1., start=0., gap=.02, scip_binding="ortools_scip")
        with patch.object(solvers, "monotonic", return_value=1.01):
            result = trace.finish("Optimal", 100., 100.)
        self.assertEqual(result.wall_sec, 1.01)
        self.assertFalse(result.has_preterminal_events)
        self.assertFalse(result.incumbent_events or result.bound_events)
        self.assertEqual(result.in_budget_l_final, -np.inf)
        self.assertEqual(result.in_budget_u_final, np.inf)
        self.assertEqual(result.in_budget_rel_gap, np.inf)
        self.assertFalse(result.certified_in_budget)
        self.assertFalse(result.certified_gap_ok)

    def test_no_incumbent_on_exhausted_budget(self):
        inst = load_canad_base("r02.1")
        for backend in ("highs", "scip"):
            with self.subTest(backend=backend):
                result = solve_mcnf_unified(inst, backend, time_limit=0.)
                self.assertIsNone(result.y_final)
                self.assertEqual(result.u_final, np.inf)
                self.assertEqual(result.l_final, -np.inf)
                self.assertEqual(result.rel_gap, np.inf)
                self.assertFalse(result.incumbent_events)
                self.assertFalse(result.bound_events)
                self.assertFalse(result.certified_in_budget)

    def test_nominal_no_outsourcing(self):
        for family in FAST:
            with self.subTest(family=family):
                inst = generate_public_mcnf_instance(family, 0)
                result = self.exact(inst, "highs")
                self.assertAlmostEqual(result.outsource_total, 0., delta=1e-6)

    def test_all_nominal_networks_have_a_cheaper_internal_routing(self):
        # A feasible all-open LP witness rules out an all-outsourced optimum
        # without requiring an unrestricted MILP proof on each hard family.
        for family in list_public_topologies():
            if family.startswith("siouxfalls_"):
                continue
            with self.subTest(family=family):
                inst = generate_public_mcnf_instance(family, 0)
                model, _ = build_mcnf_highs(inst, fixed_y=np.ones(inst.n_arcs))
                value, cols = solve_lp_value(model, time_limit=8.)
                self.assertLess(value, inst.outsource_penalty * inst.comm_dem.sum())
                np.testing.assert_allclose(cols[-inst.n_comm:], 0., atol=1e-6)

    def test_cross_solver_equivalence_and_partial_fixing(self):
        available = available_backends()
        self.assertTrue(available["highspy"])
        self.assertTrue(available["pyscipopt"] or available["ortools_scip"])
        for family in FAST:
            with self.subTest(family=family):
                inst = generate_public_mcnf_instance(family, 1000)
                highs = self.exact(inst, "highs")
                scip = self.exact(inst, "scip")
                self.assertIsNone(highs.scip_binding)
                if available["pyscipopt"]:
                    self.assertEqual(scip.scip_binding, "pyscipopt")
                    self.assertTrue(scip.has_preterminal_events)
                    self.assertGreater(scip.n_primal_callbacks, 0)
                    self.assertGreater(scip.n_dual_callbacks, 0)
                    self.assertLess(scip.incumbent_events[0][0], scip.wall_sec)
                    self.assertLess(scip.bound_events[0][0], scip.wall_sec)
                else:
                    self.assertEqual(scip.scip_binding, "ortools_scip")
                    self.assertFalse(scip.has_preterminal_events)
                self.assertLess(abs(highs.u_final / scip.u_final - 1.), 1e-4)
                self.assertEqual((highs.n_fixed_binaries, scip.n_fixed_binaries), (0, 0))
                # Force both masks to bind against the unrestricted HiGHS solution.
                lb, ub = np.zeros(inst.n_arcs), np.ones(inst.n_arcs)
                lb[highs.y_final.index(0)] = 1
                ub[highs.y_final.index(1)] = 0
                restricted = []
                for backend in ("highs", "scip"):
                    result = self.exact(inst, backend, fixed_lb=lb, fixed_ub=ub)
                    self.assertEqual(result.n_fixed_binaries, 2)
                    self.assertTrue(np.all(lb <= result.y_final) and np.all(result.y_final <= ub))
                    self.assertGreaterEqual(result.u_final / highs.u_final, 1. - 1e-6)
                    restricted.append(result.u_final)
                self.assertLess(abs(restricted[0] / restricted[1] - 1.), 1e-4)

    def test_scip_accepts_fixed_y_lp_witnesses(self):
        for family in FAST:
            with self.subTest(family=family):
                inst = generate_public_mcnf_instance(family, 1000)
                warm = np.ones(inst.n_arcs)
                lp, _ = build_mcnf_highs(inst, fixed_y=warm)
                obj, _ = solve_lp_value(lp, time_limit=8.)
                result = self.exact(inst, "scip", warm_start_y=warm)
                self.assertIs(result.warm_start_accepted, True)
                self.assertAlmostEqual(result.warm_start_lp_obj, obj, delta=1e-6)
                self.assertLessEqual(result.u_final, obj + 1e-6 * max(1., obj))

    def test_ortools_scip_receives_full_hint_without_highspy(self):
        if not available_backends()["ortools_scip"]:
            self.skipTest("OR-Tools SCIP unavailable")
        from ortools.linear_solver import pywraplp

        optional = solvers._optional
        set_hint = pywraplp.Solver.SetHint

        def only_ortools(name):
            return None if name in ("pyscipopt", "highspy") else optional(name)

        def record_hint(model, variables, values):
            hints.append(([var.index() for var in variables], list(values)))
            return set_hint(model, variables, values)

        for family in FAST:
            with self.subTest(family=family):
                hints = []
                inst = generate_public_mcnf_instance(family, 1000)
                warm = np.ones(inst.n_arcs)
                warm[::3] = 0
                lp, meta = build_mcnf_highs(inst, fixed_y=warm)
                obj, _ = solve_lp_value(lp, time_limit=8.)
                with (
                    patch.object(solvers, "_optional", side_effect=only_ortools),
                    patch.object(pywraplp.Solver, "SetHint", record_hint),
                ):
                    result = self.exact(inst, "scip", warm_start_y=warm)
                self.assertEqual(result.scip_binding, "ortools_scip")
                self.assertFalse(result.has_preterminal_events)
                self.assertEqual((result.n_primal_callbacks, result.n_dual_callbacks), (0, 0))
                self.assertIs(result.warm_start_accepted, True)
                self.assertAlmostEqual(result.warm_start_lp_obj / obj, 1., delta=1e-8)
                self.assertEqual(len(hints), 1)
                indices, values = hints[0]
                self.assertEqual(len(values), meta["n_cols"])
                self.assertEqual(indices, list(range(meta["n_cols"])))
                np.testing.assert_array_equal(values[:inst.n_arcs], warm)
                x = np.asarray(values[inst.n_arcs:-inst.n_comm]).reshape(inst.n_arcs, inst.n_comm)
                v = np.asarray(values[-inst.n_comm:])
                self.assertTrue(np.all(x.sum(axis=1) <= warm * inst.arc_cap + 1e-6))
                balance = np.zeros((inst.n_nodes, inst.n_comm))
                np.add.at(balance, inst.arc_u, x)
                np.add.at(balance, inst.arc_v, -x)
                balance[inst.comm_o, np.arange(inst.n_comm)] -= inst.comm_dem - v
                balance[inst.comm_d, np.arange(inst.n_comm)] += inst.comm_dem - v
                np.testing.assert_allclose(balance, 0., atol=1e-6)
                cost = (warm @ inst.fixed_cost + x.sum(axis=1) @ inst.var_cost
                        + inst.outsource_penalty * v.sum())
                self.assertAlmostEqual(cost / obj, 1., delta=1e-8)

    def test_warm_start_and_complete_recourse(self):
        inst = load_canad_base("r02.1")
        closed = np.zeros(inst.n_arcs)
        all_outsourced = inst.comm_dem.sum() * inst.outsource_penalty
        warm = self.exact(inst, "highs", warm_start_y=closed)
        self.assertIs(warm.warm_start_accepted, True)
        self.assertAlmostEqual(warm.warm_start_lp_obj, all_outsourced, delta=1e-6)
        self.assertAlmostEqual(warm.incumbent_events[0][1], all_outsourced, delta=1e-6)
        self.assertLess(warm.u_final, all_outsourced)
        for backend in ("highs", "scip"):
            with self.subTest(backend=backend):
                result = self.exact(inst, backend, fixed_ub=closed)
                self.assertEqual(result.n_fixed_binaries, inst.n_arcs)
                self.assertAlmostEqual(result.outsource_total, inst.comm_dem.sum(), delta=1e-6)
                self.assertAlmostEqual(result.u_final, all_outsourced, delta=1e-6)
                with self.assertRaises(ValueError):
                    solve_mcnf_unified(inst, backend, fixed_lb=1 - closed, fixed_ub=closed)
