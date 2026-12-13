"""Deterministic checks of the OR upgrade, including a solver-free sealed replay."""
from dataclasses import fields, replace
from fractions import Fraction
import gzip
import itertools
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stalactite.mcnf_localization import OPTSET_GAMMA_GRID, export_optset_gamma_cuts
from src.stalactite.or_upgrade import (
    ExAnteContext, ExAntePolicySelector, calibrate_ub_crc, classify_collapse_regime,
    collapse_cliff_probability, compute_safe_cs_warm_score, compute_ub_crc_loss_curve,
    conformal_rank, cs_warm_should_stop, is_relative_gap_certified,
    optimal_calibration_size, replay_screened_whole_on_block,
    stochastic_call_vs_clock_comparison, ub_crc_markov_tail_bound,
    witness_grid_index_unconditional, witness_min_gamma_unconditional,
    zero_voi_screen_indices,
)


class CollapseCliff(unittest.TestCase):
    def test_brute_force_every_failure_pattern(self):
        self.assertEqual(conformal_rank(60, .05), 58)
        for n in range(1, 9):
            counts = [sum(bits) for bits in itertools.product((0, 1), repeat=n)]
            for delta in (.05, .125, .25, .5, .8):
                k = conformal_rank(n, delta)
                self.assertEqual(k, n + 1 - math.floor((n + 1) * delta))
                for p in (0., .01, .3, .95, 1.):
                    expected = math.fsum(p**j * (1-p)**(n-j) for j in counts if n-j < k)
                    self.assertAlmostEqual(collapse_cliff_probability(n, delta, p), expected)

    def test_invalid_parameters(self):
        for n, delta in ((0, .1), (-1, .1), (5, 0.), (5, 1.), (5, math.nan)):
            with self.assertRaises(ValueError):
                conformal_rank(n, delta)
        for p in (-.001, 1.001, math.nan):
            with self.assertRaises(ValueError):
                collapse_cliff_probability(60, .05, p)

    def test_numerical_tails(self):
        self.assertAlmostEqual(collapse_cliff_probability(1999, .5, .5), .5, places=10)
        # Bound the tiny upper tail by its first term and a geometric majorant.
        # Complement subtraction would return zero here.
        first = math.comb(2000, 100) * 999**1900 / 1000**2000
        ratio = 1900 / (101 * 999)
        tail = collapse_cliff_probability(2000, .05, .001)
        self.assertGreater(tail, first)
        self.assertLess(tail, first / (1-ratio))

    def test_regimes_at_matched_sawtooth_edges(self):
        for p, delta, label, limit, near in (
                (.01, .05, "subcritical", 0., False),
                (0., 1e-13, "subcritical", 0., True),
                (.05 - 1e-13, .05, "subcritical", 0., True),
                (.05, .05, "critical", .5, True),
                (.05 + 1e-13, .05, "supercritical", 1., True),
                (.1, .05, "supercritical", 1., False)):
            result = classify_collapse_regime(p, delta)
            self.assertEqual((result["regime"], result["limit"], result["near_critical"]),
                             (label, limit, near))
            if p < delta:
                self.assertGreater(result["kl_divergence"], 0.)
            else:
                self.assertEqual(result["kl_divergence"], 0. if p == delta else None)
        kl = .05 * math.log(5.) + .95 * math.log(.95 / .99)
        self.assertAlmostEqual(classify_collapse_regime(.01, .05)["kl_divergence"], kl)
        self.assertEqual(classify_collapse_regime(0., .05)["kl_divergence"], math.inf)
        edges = (19, 39, 59, 99, 199, 399, 999, 1999)
        sup = [collapse_cliff_probability(n, .05, .1) for n in edges]
        self.assertTrue(all(a < b for a, b in zip(sup, sup[1:])))
        self.assertGreater(sup[-1], .999999)
        for n in edges:
            self.assertLess(collapse_cliff_probability(n, .05, .01), math.exp(-n * kl))
        # Crossing a tooth can locally *reduce* risk even above criticality.
        self.assertLess(collapse_cliff_probability(59, .05, .1),
                        collapse_cliff_probability(58, .05, .1))

    def test_sizing_against_exhaustive_loss_and_skip(self):
        for horizon in (1, 200, 1000):
            losses = [10.]
            for n in range(1, 121):
                tail = math.fsum(math.comb(n, i) * .01**i * .99**(n-i)
                                 for i in range((n + 1) // 20, n + 1))
                losses.append(n / horizon + 10 * tail)
            result = optimal_calibration_size(horizon, .05, .01, 1., 10., n_max=120)
            idx = losses.index(min(losses))
            self.assertEqual(result["recommended_n_cal"], idx)
            self.assertEqual(result["should_buy_calibration"], horizon > 1)
            self.assertAlmostEqual(result["min_expected_loss_sec"], losses[idx])
            if idx:
                self.assertTrue(result["on_sawtooth_edge"])
                self.assertEqual((idx + 1) % 20, 0)
        # A truncated search interval need not begin at a tooth.
        result = optimal_calibration_size(1000, .05, 0., 1., 10., n_min=21, n_max=30)
        self.assertEqual(result["recommended_n_cal"], 21)
        self.assertFalse(result["on_sawtooth_edge"])


class ScreeningAndAcquisition(unittest.TestCase):
    def test_invalid_or_unverified_rows_are_pinned(self):
        rows = [dict(ref_valid=True, verified_1pct=True, idx_wit=2) for _ in range(5)]
        rows[1]["verified_1pct"] = False
        rows[4]["ref_valid"] = False
        result = zero_voi_screen_indices(rows, 7, 3)
        self.assertFalse(result["short_circuit_fallback"])
        self.assertEqual(result["n_unrescuable"], 2)
        self.assertEqual(list(result["unrescuable_bracket"]), [1, 4])
        self.assertEqual(list(result["lo"]), [0, 7, 0, 0, 7])
        self.assertEqual(list(result["hi"]), [2, 7, 2, 2, 7])
        for k in (4, 6):
            stopped = replay_screened_whole_on_block(rows, [], k=k, full_idx=7)
            self.assertTrue(stopped["short_circuit_fallback"])
            self.assertEqual(stopped["cutoff_idx"], 7)
            self.assertEqual(stopped["probe_count"], 0)

    def test_sealed_r12_replay(self):
        with gzip.open(ROOT / "replication_package/data/blocks.json.gz", "rt") as stream:
            blocks = json.load(stream)
        self.assertEqual(len(blocks["cal"]), 8)
        fallbacks, counts = [], []
        for record in blocks["cal"]:
            block = record["block"]
            rows = sorted((x for x in blocks["refs"] if x["block"] == block),
                          key=lambda x: x["i"])
            whole = record["arms"]["whole"]
            screened = replay_screened_whole_on_block(rows, whole["trace"])
            self.assertEqual(screened["cutoff_idx"], whole["idx"])
            retained = [p for p in whole["trace"] if rows[p["i"]]["verified_1pct"]]
            self.assertEqual(screened["probe_count"], len(retained))
            self.assertAlmostEqual(screened["wall_sec"], math.fsum(p["step_sec"] for p in retained))
            self.assertAlmostEqual(screened["probe_wall_sec"],
                                   math.fsum(p["wall_sec"] for p in retained))
            counts.append(len(retained))
            if whole["idx"] == 15:
                fallbacks.append(block)
                self.assertTrue(screened["short_circuit_fallback"])
                self.assertEqual((screened["probe_count"], screened["wall_sec"]), (0, 0.))
            # Independently reconstruct both archived binary cutoffs from
            # feasible witnesses, including valid but wide references.
            grid_curves, whole_curves = [], []
            for row in rows:
                idx = (witness_grid_index_unconditional(row["p"], row["y_ref"])
                       if row["ref_valid"] else None)
                if row["verified_1pct"]:
                    self.assertEqual(idx, row["idx_wit"])
                witnesses = [(p["grid_idx"], p["u_best"]) for p in whole["trace"]
                             if p["i"] == row["i"] and p["feasible"]]
                reference = row["l_ref"], row["u_ref"], row["ref_valid"], idx
                grid_curves.append(compute_ub_crc_loss_curve(*reference, m_sev=0.))
                whole_curves.append(compute_ub_crc_loss_curve(*reference, witnesses, m_sev=0.))
            for arm, curves in (("grid", grid_curves), ("whole", whole_curves)):
                self.assertEqual(calibrate_ub_crc(np.asarray(curves))["idx"], record["indices"][arm])
        self.assertEqual(fallbacks, [0, 2, 4, 5, 6])
        self.assertEqual(sum(counts), 75)

    def test_missing_probe_is_not_a_miss(self):
        rows = [dict(ref_valid=True, verified_1pct=True, idx_wit=3)]
        with self.assertRaises(ValueError):
            replay_screened_whole_on_block(rows, [], k=1, full_idx=7)

    def test_all_miss_closed_form(self):
        for m, r, depth in ((5, 1, 4), (7, 7, 2), (9, 3, 1)):
            result = stochastic_call_vs_clock_comparison(
                m, r, depth, [0.] * depth + [1.], 1., 7., n_mc=100)
            for name, calls in (("whole", r * depth), ("partial", (depth-1)*m + r)):
                self.assertAlmostEqual(result[name + "_calls"], calls)
                self.assertAlmostEqual(result[name + "_wall"], 7 * calls)
            self.assertFalse(result["reversal_detected"])

    def test_extremely_rare_conditioning_event(self):
        # P(F >= 10) is below the float64 range. Given the event there
        # are exactly ten full failures to machine precision.
        rare = stochastic_call_vs_clock_comparison(
            12, 10, 3, [1., 0., 0., 1e-60], 1., 6., n_mc=3000, seed=787)
        self.assertAlmostEqual(rare["whole_calls"], 3 * (10 + 20/11))
        self.assertAlmostEqual(rare["partial_calls"], 32.)
        self.assertAlmostEqual(rare["mc"]["whole_calls"], rare["whole_calls"], delta=.15)
        self.assertEqual(rare["mc"]["partial_calls"], 32.)
        with self.assertRaises(ValueError):
            stochastic_call_vs_clock_comparison(12, 10, 3, [1., 0., 0., 0.], 1., 6.)

    def test_reversal_against_exact_conditional_enumeration(self):
        m, r, depth = 4, 2, 3
        pmf = [.6, .1, .05, .25]
        # A success at depth d persists through the rest of Whole's bisection.
        # Partial stops visiting that row. Both stop on the r-th full failure.
        totals = np.zeros(4)
        mass = 0.
        for outcome in itertools.product(range(1, depth+2), repeat=m):
            if outcome.count(depth+1) < r:
                continue
            prob = math.prod(pmf[d-1] for d in outcome)
            mass += prob
            for j, order in enumerate((itertools.product(outcome, range(1, depth+1)),
                                       ((d, t) for t in range(1, depth+1) for d in outcome
                                        if t <= d))):
                failures = 0
                for d, t in order:
                    totals[j] += prob
                    totals[j+2] += prob * (1 if t >= d else 6)
                    failures += int(t == depth and d > depth)
                    if failures == r:
                        break
        expected = totals / mass
        result = stochastic_call_vs_clock_comparison(m, r, depth, pmf, 1., 6., seed=246)
        for key, mean in zip(("whole_calls", "partial_calls", "whole_wall", "partial_wall"),
                             expected):
            self.assertAlmostEqual(result[key], mean)
            self.assertAlmostEqual(result["mc"][key], mean, delta=.2)
        self.assertTrue(result["reversal_detected"])
        w, p, wt, pt = expected
        self.assertLess(p, w)
        self.assertGreater(pt, wt)
        misses_difference = ((pt-p) - (wt-w)) / 5
        threshold = 1 + (w-p) / misses_difference
        self.assertAlmostEqual(result["critical_ratio"], threshold)
        cheaper_misses = stochastic_call_vs_clock_comparison(
            m, r, depth, pmf, 1., threshold-.01, n_mc=100)
        self.assertFalse(cheaper_misses["reversal_detected"])


class UpperBoundCRC(unittest.TestCase):
    def assert_rounded_up(self, actual, exact):
        self.assertGreaterEqual(Fraction(float(actual)), exact)
        self.assertLess(Fraction(math.nextafter(actual, -math.inf)), exact)

    def test_exact_binary_cutoff_and_upward_loss_rounding(self):
        binary = compute_ub_crc_loss_curve(
            3., 3., True, 1, [(0, 3.0300000000000002)], grid_len=2, m_sev=0.)
        np.testing.assert_array_equal(binary, [1., 0.])
        t = math.ulp(0.)
        curve = compute_ub_crc_loss_curve(
            51*t, 51*t, True, 1, [(0, 52*t)], grid_len=2, m_sev=.1)
        # Cancel the common subnormal unit before computing the reference value.
        self.assert_rounded_up(curve[0], (Fraction(1, 51) - Fraction(.01)) / Fraction(.1))
        self.assertEqual(curve[1], 0.)
        self.assertEqual(calibrate_ub_crc(np.tile(curve, (19, 1)))["idx"], 1)
        # The nearest float to 1/3 is too small, also for a reference witness.
        third = compute_ub_crc_loss_curve(3., 4., True, 0, grid_len=2, r_cut=0., m_sev=1.)
        self.assert_rounded_up(third[0], Fraction(1, 3))

    def test_exact_add_one_risk_is_invariant_to_row_order(self):
        column = [1., 1., .05] + [1e-16] * 57
        matrix = np.column_stack((column, np.zeros(60)))
        risk = (3 + Fraction(.05) + 57 * Fraction(1e-16)) / 61
        self.assertGreater(risk, Fraction(.05))
        forward = calibrate_ub_crc(matrix)
        reverse = calibrate_ub_crc(matrix[::-1])
        self.assertEqual((forward["idx"], reverse["idx"]), (1, 1))
        curve = forward["emp_risk_upper_curve"]
        np.testing.assert_array_equal(curve, reverse["emp_risk_upper_curve"])
        self.assert_rounded_up(curve[0], risk)
        self.assert_rounded_up(curve[1], Fraction(1, 61))

    def test_witness_strict_padding_and_export(self):
        from src.stalactite import mcnf_localization as sealed, or_upgrade
        for name in ("OPTSET_GAMMA_GRID", "EPS_FP", "PROB_CLAMP"):
            self.assertEqual(getattr(or_upgrade, name), getattr(sealed, name))
        self.assertEqual(witness_min_gamma_unconditional(np.array([0., .5, 1.]), "011"), 0.)
        self.assertAlmostEqual(witness_min_gamma_unconditional(np.array([0., 1.]), "11"),
                               math.log(999.))
        # A disagreement just inside the padding still excludes this witness.
        for shift, expected in ((0., 3), (-.5e-9, 3), (-1.5e-9, 2)):
            p = np.array([1 / (1 + math.exp(-1-shift)), .8])
            self.assertAlmostEqual(witness_min_gamma_unconditional(p, "01"), 1 + shift,
                                   places=13)
            self.assertEqual(witness_grid_index_unconditional(p, "01"), expected)
        rng = np.random.default_rng(527)
        for _ in range(100):
            p = rng.random(12)
            y = rng.integers(2, size=len(p))
            idx = witness_grid_index_unconditional(p, y)
            for j, gamma in enumerate(OPTSET_GAMMA_GRID):
                lo, hi, _ = export_optset_gamma_cuts(p, gamma)
                self.assertEqual(bool(np.all((lo <= y) & (y <= hi))), j >= idx)

    def test_partial_losses_invalid_refs_and_dominated_probes(self):
        probes = [(3, 102.), (2, 112.), (1, 105.), (3, None), (0, -1.)]
        curve = compute_ub_crc_loss_curve(100., 104., True, 2, probes, grid_len=6)
        np.testing.assert_allclose(curve, [1., .4, .3, .1, .1, 0.])
        np.testing.assert_array_equal(
            compute_ub_crc_loss_curve(100., 104., True, 2, probes[::-1], grid_len=6), curve)
        for lower, upper, valid in ((None, None, False), (100., 100., False),
                                    (0., 100., True), (101., 100., True)):
            lost = compute_ub_crc_loss_curve(lower, upper, valid, 0, [(0, 101.)], grid_len=3)
            np.testing.assert_array_equal(lost, [1., 1., 0.])
        self.assertEqual(curve.dtype, np.float64)

    def test_adversarial_dominance_and_out_of_sample_risk(self):
        # Every feasible cost at j is >= z*_j, and z*_j >= z*_m for m >= j.
        # Replacing z* by L <= z* also increases each normalized upper bound.
        # Taking the minimum across feasible witnesses preserves dominance.
        rng = np.random.default_rng(1729)
        trials, width, alpha = 2000, 16, .05
        curves = np.empty((trials, width))
        truth = np.empty_like(curves)
        for i in range(trials):
            optimum = rng.uniform(5., 1000.)
            # Nested optima include abrupt severing and a flat safe region.
            pivot = rng.integers(2, width)
            restricted = np.full(width, optimum)
            restricted[:pivot] *= 1 + np.sort(rng.uniform(.01, .4, pivot))[::-1]
            truth[i] = np.clip((restricted - 1.01 * optimum) / (.10 * optimum), 0., 1.)
            lower = optimum * rng.uniform(.994, 1.)
            if i % 103 == 0:
                lower *= .7
            j = rng.integers(width)
            upper = restricted[j] + optimum * rng.uniform(0., .05)
            probes = [(int(t), restricted[t] + optimum * rng.uniform(0., .01))
                      for t in rng.integers(width, size=10)]
            if i % 97 == 0:
                curves[i] = compute_ub_crc_loss_curve(None, None, False, None, probes)
            else:
                curves[i] = compute_ub_crc_loss_curve(lower, upper, True, int(j), probes)
        self.assertTrue(np.all(curves >= truth - 1e-13))
        self.assertTrue(np.all((0. <= curves) & (curves <= 1.)))
        self.assertTrue(np.all(np.diff(curves, axis=1) <= 0.))
        self.assertTrue(np.all(curves[:, -1] == 0.))
        # Evaluate the selected index on disjoint test rows. CRC is marginal
        # over calibration draws, so individual splits can exceed alpha.
        losses, selected = [], []
        for _ in range(trials):
            indices = rng.choice(trials, size=80, replace=False)
            cutoff = calibrate_ub_crc(curves[indices[:60]], alpha)["idx"]
            selected.append(cutoff)
            losses.append(truth[indices[60:], cutoff].mean())
        self.assertLess(np.mean(selected), width-1)
        self.assertGreater(np.mean(losses), 0.)
        self.assertLessEqual(np.mean(losses), alpha)

    def test_binary_limit_matches_order_statistic(self):
        rng = np.random.default_rng(602)
        for draw in range(100):
            n = (17, 19, 39, 60, 100)[draw % 5]
            scores, curves = [], []
            for _ in range(n):
                valid = rng.random() > .025
                idx, probe = map(int, rng.integers(7, size=2))
                upper = rng.choice([101., 103.])
                probe_u = rng.choice([101., 104.])
                score = min(idx if upper <= 101. else 15, probe if probe_u <= 101. else 15)
                scores.append(score if valid else 15)
                curves.append(compute_ub_crc_loss_curve(
                    100., upper, valid, idx, [(probe, probe_u)], m_sev=0.))
            expected = sorted(scores + [15])[conformal_rank(n, .05) - 1]
            result = calibrate_ub_crc(np.array(curves), alpha=.05)
            self.assertEqual(result["idx"], expected)
            self.assertEqual(result["fell_back_to_full"], expected == 15)
            empirical = (np.sum(curves, axis=0) + 1) / (n + 1)
            np.testing.assert_allclose(result["emp_risk_upper_curve"], empirical)
            misses = sum(score > expected for score in scores)
            self.assert_rounded_up(result["emp_risk_upper_at_idx"], Fraction(misses + 1, n + 1))

    def test_binary_recovery_at_fractional_boundaries(self):
        # The rank convention uses the rounded ratio. CRC instead compares the
        # exact add-one risk with the supplied float, even when it rounded down.
        for n in range(2, 32):
            mat = np.tri(n, n+1, dtype=float)
            for m in range(1, n+1):
                level = m / (n+1)
                for alpha, rank in ((level, n+1-m), (math.nextafter(level, 0.), n+2-m)):
                    self.assertEqual(conformal_rank(n, alpha), rank)
                    crc_rank = n + 1 - math.floor(Fraction(alpha) * (n + 1))
                    self.assertEqual(calibrate_ub_crc(mat, alpha)["idx"], min(n, crc_rank))

    def test_large_loss_scale_preserves_dominance(self):
        # The product m_sev * L overflows float64 here, although the loss is finite.
        curve = compute_ub_crc_loss_curve(1e308, 1.5e308, True, 0, grid_len=2,
                                           r_cut=0., m_sev=2.)
        np.testing.assert_allclose(curve, [.25, 0.])

    def test_malformed_matrix_is_rejected(self):
        for bad in ([], [[.2, .3, 0.]], [[1., .1]], [[math.nan, 0.]], [[1.01, 0.]],
                    [[-.01, 0.]], np.empty((0, 3))):
            with self.assertRaises(ValueError):
                calibrate_ub_crc(np.asarray(bad))

    def test_tail_bound_respects_loss_saturation(self):
        self.assertEqual(ub_crc_markov_tail_bound(.05, .1, .01, .001), 1.)
        self.assertAlmostEqual(ub_crc_markov_tail_bound(.05, .1, .01, .04), .125)
        # A mass alpha of arbitrarily bad solutions saturates loss at one.
        # No tau above m_sev can imply a bound smaller than alpha.
        for severity in (.1, 0.):
            self.assertAlmostEqual(ub_crc_markov_tail_bound(.05, severity, .01, 1.), .05)


class ExAnteSelector(unittest.TestCase):
    def setUp(self):
        self.selector = ExAntePolicySelector()
        self.context = ExAnteContext(
            proof_contract="marginal_stat", refs_owned="train_and_cal", horizon_N=48,
            train_setup_sec=500., cal_setup_sec=600., score_cap_sec=30.,
            est_cold_sec=20., est_retrieval_sec=15., est_outside_sec=15.,
            est_loc_service_sec=10., mean_lp_gap=.04, oof_expected_fix_frac=.25,
            p_fail_ref=.01, delta=.05, n_cal=60, allow_ub_crc_fallback=False,
            stage2_n_unverified=2, stage2_grid_fix_frac=.2,
            stage2_est_probe_cost_per_job=1., stage2_est_probe_service_gain=3.,
            mu_miss=10., mu_hit=1.)

    def choose(self, **kwargs):
        context = replace(self.context, **kwargs)
        decision = self.selector.select(context)
        self.assertEqual(decision, self.selector.select(context))
        self.assertTrue(decision.reason)
        return decision.policy

    def test_only_predecision_inputs(self):
        allowed = """
            proof_contract refs_owned horizon_N train_setup_sec cal_setup_sec score_cap_sec
            est_cold_sec est_retrieval_sec est_outside_sec est_loc_service_sec
            mean_lp_gap oof_expected_fix_frac p_fail_ref delta n_cal allow_ub_crc_fallback
            stage2_n_unverified stage2_grid_fix_frac stage2_est_probe_cost_per_job
            stage2_est_probe_service_gain mu_miss mu_hit
        """.split()
        self.assertEqual({field.name for field in fields(ExAnteContext)}, set(allowed))
        self.assertEqual(self.choose(), "screened_whole")

    def test_global_proof_strict_break_even(self):
        for ownership in ("train_only", "train_and_cal"):
            self.assertEqual(self.choose(proof_contract="global_det", refs_owned=ownership),
                             "retrieval")
        for horizon, expected in ((48, "cold"), (100, "cold"), (101, "retrieval")):
            self.assertEqual(self.choose(proof_contract="global_det", refs_owned="none",
                                         horizon_N=horizon), expected)

    def test_horizon_lp_and_mcnf_b_abstention(self):
        self.assertEqual(self.choose(refs_owned="none"), "cold")
        self.assertEqual(self.choose(refs_owned="train_only"), "retrieval")
        self.assertEqual(self.choose(refs_owned="none", horizon_N=1000), "screened_whole")
        self.assertEqual(self.choose(mean_lp_gap=.02), "retrieval")
        self.assertEqual(self.choose(oof_expected_fix_frac=.039), "retrieval")
        self.assertEqual(self.choose(oof_expected_fix_frac=.15), "screened_whole")
        self.assertEqual(self.choose(est_loc_service_sec=14.751), "retrieval")
        self.assertEqual(self.choose(est_loc_service_sec=14.75), "screened_whole")

    def test_risk_and_zero_voi_gates(self):
        self.assertEqual(self.choose(stage2_n_unverified=3), "retrieval")
        self.assertEqual(self.choose(stage2_est_probe_service_gain=1.25), "grid")
        self.assertEqual(self.choose(stage2_est_probe_service_gain=1.25,
                                     stage2_grid_fix_frac=None), "screened_whole")
        self.assertEqual(self.choose(proof_contract="expected_risk",
                                     stage2_n_unverified=3), "ub_crc_probed")
        self.assertEqual(self.choose(allow_ub_crc_fallback=True, p_fail_ref=.05,
                                     stage2_est_probe_service_gain=1.), "ub_crc_grid")

    def test_missing_training_forecast_and_stage_priority(self):
        for ownership, outside in (("none", "cold"), ("train_and_cal", "retrieval")):
            ctx = replace(self.context, refs_owned=ownership, horizon_N=1000,
                          mean_lp_gap=None, stage2_n_unverified=60)
            decision = self.selector.select(ctx)
            self.assertEqual((decision.policy, decision.reason), (outside, "missing_training_forecast"))
        # Favorable signals can never override the upfront cost ceiling.
        self.assertEqual(self.choose(refs_owned="none", proof_contract="expected_risk",
                                     est_loc_service_sec=0.), "cold")


class FrozenSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "experiments/or_upgrade_frozen_replay_summary.json"
        cls.summary = json.loads(path.read_text(encoding="utf-8"))

    def test_selector_decisions_survive_removing_all_targets(self):
        from experiments import replay_or_upgrade_r12 as replay

        data, _ = replay.archives()
        # Remove all service menus, target records and R12 probe outcomes. Keep
        # only development, setup, pilot and pre-probe calibration information.
        families = {
            name: dict(archives=[
                {k: row[k] for k in ("s1_60_trn_refs_sec", "s1_120_refs_sec")}
                for row in family["archives"]])
            for name, family in data["setup"]["families"].items()}
        stripped = dict(
            cflp=dict(stage2_archive_receipts=data["cflp"]["stage2_archive_receipts"]),
            dev=dict(grid_summaries=data["dev"]["grid_summaries"]),
            setup=dict(families=families),
            indices=[row[:5] for row in data["indices"]],
            sioux=dict(cal=[dict(verified_1pct=r["verified_1pct"]) for r in data["sioux"]["cal"]]),
            pilot=dict(ref=data["pilot"]["ref"], cutoff=data["pilot"]["cutoff"]),
            r12=dict(refs=data["r12"]["refs"],
                     cal=[dict(block=r["block"]) for r in data["r12"]["cal"]]))
        selector = ExAntePolicySelector()
        plans, decisions = replay.selector_decisions(stripped, selector)
        self.assertEqual((plans, decisions), replay.selector_decisions(data, selector))
        audit = self.summary["ex_ante_selector_audit"]
        self.assertEqual(plans, audit["planning_inputs"])
        count = 0
        for name, rows in decisions.items():
            for row, graded in zip(rows, audit["decisions"][name], strict=True):
                for prefix in ("", "optimistic_", "no_probe_gain_"):
                    for field in ("policy", "reason"):
                        self.assertEqual(row[prefix + field], graded[prefix + field])
                    count += 1
        self.assertEqual(count, 504)

    def test_unobserved_cutoffs_and_sioux_bounds(self):
        crc = self.summary["ub_crc_r12_replay"]["severity"]
        self.assertEqual(set(crc), {"0.05", "0.10", "0.15"})
        for case in crc.values():
            self.assertEqual(case["sioux_falls"]["idx_even_if_all_witnesses_at_zero"], 15)
            for variant in ("witness", "probed"):
                self.assertEqual(case["rescued_" + variant], [5, 6])
                for i in (5, 6):
                    block = case["blocks"][i]
                    self.assertEqual(block["idx_ub_crc_" + variant], 12)
                    fixing = block["fixing_ub_crc_" + variant]
                    self.assertGreater(fixing["expected_fraction"], 0.)
                    self.assertIsNone(fixing["target_fraction"])
            self.assertEqual({r["n"] for r in case["realized_all_targets"].values()}, {384})
            target = case["block_1_target_37"]["arms"]
            self.assertLess(target["grid"]["loss"], target["whole"]["loss"])
            self.assertEqual(target["partial"]["loss"], 1.)

    def test_recorded_and_replayed_costs(self):
        audit = self.summary["zero_voi_r12_replay"]
        sf = audit["sioux_falls"]
        self.assertEqual([sf[a]["probes"] for a in ("recorded_search", "whole", "partial",
                                                     "screened_whole")], [240, 12, 180, 0])
        self.assertEqual(audit["totals"]["saved_vs_whole"]["probes"], 52)
        reversal = self.summary["stochastic_reversal_audit"]
        self.assertTrue(reversal["observed"]["reversal_detected"])
        self.assertGreater(reversal["cost_ratio"],
                           reversal["observed"]["critical_ratio_at_pooled_prices"])
        self.assertTrue(any(r["reversal_detected"] for r in reversal["conditional_models"]))

    def test_menu_availability_and_sunk_fees(self):
        audit = self.summary["ex_ante_selector_audit"]
        design = set(itertools.product((48, 200, 500, 1000), ("none", "train_only", "train_and_cal")))
        for name, rows in audit["decisions"].items():
            self.assertEqual({(r["N"], r["ownership"]) for r in rows}, design)
            for row in rows:
                measured = row["policy"] in audit["service_and_fee_sec"][name]
                self.assertEqual(row["policy_agrees"] is not None, measured)
        sf = next(r for r in audit["decisions"]["sioux_falls"]
                  if r["N"] == 1000 and r["ownership"] == "none")
        self.assertEqual(sf["optimistic_reason"], "fallback_zero_voi")
        self.assertGreater(sf["optimistic_policy_regret_sec"], 0.)


class SafeWarmScore(unittest.TestCase):
    def test_exact_certification_before_and_after_dual_arrival(self):
        u = 102.00000000010002
        ticks = [dict(u_best=u, l_best=-math.inf, g_hat=0.),
                 dict(u_best=u, l_best=90., g_hat=.01)]
        self.assertFalse(is_relative_gap_certified(u, 100., .02, 1e-12))
        self.assertEqual(compute_safe_cs_warm_score(ticks, 100.), 0.)
        # A usable dual at the same boundary must also fail certification.
        self.assertEqual(compute_safe_cs_warm_score([dict(ticks[1], l_best=100.)], 90.), 0.)
        self.assertIsNone(cs_warm_should_stop(u, 100., .01, .01))
        self.assertIsNone(cs_warm_should_stop(u, 90., .01, 0.))
        self.assertEqual(cs_warm_should_stop(u, 90., .01, math.inf), "conformal_early_stop")
        self.assertEqual(cs_warm_should_stop(102., 100., .01, math.inf), "deterministic_gap")
        for invalid in (0., -1., math.inf, -math.inf, math.nan):
            for upper, lower in ((u, invalid), (invalid, 100.)):
                self.assertFalse(is_relative_gap_certified(upper, lower))
                self.assertIsNone(cs_warm_should_stop(upper, lower, .01, math.inf))

    def test_predual_safe_start_has_empty_unsafe_set(self):
        # Since L_ref <= z*, u_0 <= (1+eps)L_ref certifies every later
        # incumbent. The infimum over eligible unsafe ticks is +infinity.
        for lower in (-math.inf, math.nan, 0., -1.):
            ticks = [dict(u_best=102., l_best=lower, g_hat=0.),
                     dict(u_best=101., l_best=100., g_hat=.001)]
            self.assertEqual(compute_safe_cs_warm_score(ticks, 100.), math.inf)

    def test_unsafe_start_then_finite_dual(self):
        ticks = [dict(u_best=120., l_best=-math.inf, g_hat=0.),
                 dict(u_best=115., l_best=80., g_hat=.012),
                 dict(u_best=105., l_best=90., g_hat=.009),
                 dict(u_best=101., l_best=95., g_hat=.02)]
        self.assertEqual(compute_safe_cs_warm_score(ticks, 100.), .009)
        self.assertEqual(compute_safe_cs_warm_score(ticks[:-1], 100.), 0.)

    def test_exact_leave_one_out_strict_crossing_with_ties(self):
        # Exchangeability makes the held-out index uniform. An unsafe stop
        # requires an eligible predictor strictly below the calibration
        # threshold. A tie at that threshold cannot cause a stop.
        traces = [[dict(u_best=100., l_best=-math.inf, g_hat=0.)] for _ in range(5)]
        for i in range(15):
            traces.append([dict(u_best=113., l_best=-math.inf, g_hat=0.),
                           dict(u_best=111., l_best=90., g_hat=(i//2 + 1) / 1000),
                           dict(u_best=101., l_best=95., g_hat=.02)])
        scores = [compute_safe_cs_warm_score(t, 100.) for t in traces]
        rank = conformal_rank(len(traces)-1, .10)
        errors = 0
        for i, ticks in enumerate(traces):
            calibration = sorted(scores[:i] + scores[i+1:])
            kappa = calibration[len(calibration)-rank]
            self.assertGreater(kappa, 0.)
            errors += any(t["u_best"] > 102. and
                          cs_warm_should_stop(**t, kappa=kappa) == "conformal_early_stop"
                          for t in ticks)
        self.assertEqual(errors, 2)
        self.assertLessEqual(errors / len(traces), .10)

    def test_numpy_int_fraction_and_tail_bound_upward_rounding(self):
        # Regression for Fraction(np.int64(16)) fixed-width int64 overflow.
        curve_sev = compute_ub_crc_loss_curve(
            15., 15., True, 1, [(0, np.int64(16))], grid_len=2, m_sev=.1
        )
        self.assertGreaterEqual(curve_sev[0], 0.5666666666666666)
        self.assertEqual(curve_sev[1], 0.)
        curve_bin = compute_ub_crc_loss_curve(
            np.int64(15), np.int64(15), True, 1, [(0, np.int64(16))], grid_len=2, m_sev=0.
        )
        self.assertEqual(curve_bin.tolist(), [1., 0.])
        self.assertFalse(is_relative_gap_certified(np.int64(16), np.int64(15), .02, 1e-12))
        # Directed upward rounding on Markov tail bound where exact probability is 1.
        self.assertEqual(ub_crc_markov_tail_bound(.41, .67, 0., .2747), 1.0)


if __name__ == "__main__":
    unittest.main()
