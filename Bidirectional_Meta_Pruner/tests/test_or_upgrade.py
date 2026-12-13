"""Deterministic checks of the OR upgrade, including a solver-free sealed replay."""
from collections import Counter
from dataclasses import fields, replace
from fractions import Fraction
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stalactite.mcnf_localization import OPTSET_GAMMA_GRID, export_optset_gamma_cuts
from src.stalactite.or_upgrade import (
    ALPHA_EXACT, DELTA_EXACT, D_RESTRICTED_EXACT, M_SEV_EXACT, R_CUT_EXACT, R_TARGET_EXACT,
    TOL_EXACT, ExAnteContextV2, ExAntePolicySelectorV2, _exact_fraction, bernoulli_kl,
    collapse_cliff_kl_upper_bound, deferred_hit_df_replay, is_restricted_gap_certified,
    optimal_multilevel_calibration_size, ub_crc_aligned_binary_alpha,
    ub_crc_online_delivery_loss, ub_crc_sharp_tail_bound, ub_crc_sharp_tail_metadata,
    ExAnteContext, ExAntePolicySelector, calibrate_ub_crc, classify_collapse_regime,
    collapse_cliff_probability, compute_safe_cs_warm_score, compute_ub_crc_loss_curve,
    conformal_rank, cs_warm_should_stop, is_relative_gap_certified,
    optimal_calibration_size, replay_screened_whole_on_block,
    stochastic_call_vs_clock_comparison, ub_crc_markov_tail_bound,
    witness_grid_index_unconditional, witness_min_gamma_unconditional,
    zero_voi_screen_indices,
)


class CollapseCliff(unittest.TestCase):
    def test_integer_kl_bound_directed_up_even_under_binary64_underflow(self):
        for n, delta, p in ((1, .5, .003), (59, .05, 1e-150), (59, .05, .01),
                            (38, .05, .001), (99, .05, .05)):
            h = n + 1 - conformal_rank(n, delta)
            q, p = Fraction(h, n), Fraction(p)
            exact = (p / q) ** h
            if h < n:
                exact *= ((1 - p) / (1 - q)) ** (n - h)
            bound = collapse_cliff_kl_upper_bound(n, delta, float(p))
            self.assertGreater(bound, 0.)
            self.assertGreaterEqual(Fraction(bound), exact)
            self.assertLessEqual(bound, math.nextafter(float(exact), math.inf))

    def test_integer_kl_threshold_inside_tooth(self):
        p = .001
        exact = 1 - Fraction(999, 1000)**38
        self.assertEqual(39 - conformal_rank(38), 1)
        self.assertAlmostEqual(collapse_cliff_probability(38, DELTA_EXACT, p), float(exact))
        wrong = math.exp(-38 * classify_collapse_regime(p, DELTA_EXACT)["kl_divergence"])
        bound = collapse_cliff_kl_upper_bound(38, DELTA_EXACT, p)
        self.assertLess(wrong, exact)
        self.assertLessEqual(exact, bound)
        self.assertAlmostEqual(bound, math.exp(-38 * bernoulli_kl(1/38, p)))
        for n, rate, expected in ((18, 0., 1.), (19, 0., 0.), (19, 1., 1.),
                                  (38, .05, 1.), (59, .051, 1.)):
            self.assertEqual(collapse_cliff_kl_upper_bound(n, DELTA_EXACT, rate), expected)
        for n in (1, 18, 19, 20, 38, 39, 58, 59, 60, 98, 99):
            for rate in (0., .01, .04, .05, .10, 1.):
                self.assertLessEqual(collapse_cliff_probability(n, DELTA_EXACT, rate),
                                     collapse_cliff_kl_upper_bound(n, DELTA_EXACT, rate))
        self.assertAlmostEqual(collapse_cliff_kl_upper_bound(1, .5, .2), .2)

    def test_zero_cost_and_critical_sizing(self):
        for p in (0., .01, .05, .1, 1.):
            sizes = range(25, 81)
            risks = [1.] + [collapse_cliff_probability(n, DELTA_EXACT, p) for n in sizes]
            choice = optimal_calibration_size(100, DELTA_EXACT, p, 0, 1, 25, 80)
            self.assertEqual(choice["recommended_n_cal"], [0, *sizes][risks.index(min(risks))])
            self.assertFalse(optimal_calibration_size(100, DELTA_EXACT, p, 0, 0)["should_buy_calibration"])

    def test_multilevel_sizing_against_every_three_level_path(self):
        # The middle mask is cheaper than either extreme. Counting equiprobable
        # atoms independently also checks repeated CDF values and forced full.
        for atoms in ((0, 0, 1, 2), (0, 2), (1, 1, 1), (2,)):
            cdf = [Fraction(sum(a <= j for a in atoms), len(atoms)) for j in range(3)]
            prices = (8, 1, 6)
            for delta in (Fraction(1, 4), Fraction(2, 3)):
                options = [(Fraction(9), 0)]
                for n in range(1, 7):
                    k = n + 1 - int((n+1) * delta)
                    counts = Counter(sorted((*x, 2))[k-1]
                                     for x in itertools.product(atoms, repeat=n))
                    pmf = [Fraction(counts[j], len(atoms)**n) for j in range(3)]
                    expected = sum(c*w for c, w in zip(prices, pmf)) + Fraction(n, 10)
                    options.append((expected, n))
                    result = optimal_multilevel_calibration_size(10, delta, cdf, prices, 1, 9, n, n)
                    self.assertEqual(result["cutoff_probabilities"], list(map(float, pmf)))
                    self.assertEqual(result["min_expected_loss_sec"], float(expected))
                result = optimal_multilevel_calibration_size(10, delta, cdf, prices, 1, 9, 1, 6)
                self.assertEqual(result["recommended_n_cal"], min(options)[1])
        tie = optimal_multilevel_calibration_size(1, DELTA_EXACT, [1], [1], 0, 1)
        self.assertEqual(tie["recommended_n_cal"], 0)
        for bad in ([], [.3, .9], [.8, .1, 1.], [-.1, 1.]):
            with self.assertRaises(ValueError):
                optimal_multilevel_calibration_size(10, DELTA_EXACT, bad, [1]*len(bad), 0, 2)

    def test_nonmonotone_prices_can_beat_both_jump_edges(self):
        # With prices (1,0,1), service costs one unless the order statistic
        # lands in the middle level. h jumps from 1 to 2 at n=39.
        a, b = Fraction(97, 100), Fraction(99, 100)
        costs = {n: 1 + a**n - b**n for n in range(19, 39)}
        costs[39] = 1 + a**38 * (39 - 38*a) - b**38 * (39 - 38*b)
        self.assertTrue(all(costs[38] < costs[n] for n in costs if n != 38))
        result = optimal_multilevel_calibration_size(
            1, DELTA_EXACT, (a, b, 1), (1, 0, 1), 0, 2, 19, 39)
        self.assertEqual(result["recommended_n_cal"], 38)
        self.assertEqual(result["min_expected_loss_sec"], float(costs[38]))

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
        self.assertEqual(result["n_pinned"], 2)
        self.assertEqual(result["pinned_by_policy"], [1, 4])
        self.assertNotIn("unrescuable_bracket", result)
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
            lookup = {(p["i"], p["grid_idx"]): p for p in whole["trace"]}
            self.assert_deferred_parity(rows, lookup)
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
        rows = [dict(ref_valid=True, verified_1pct=True, idx_wit=3, l_ref=100, u_ref=100)]
        with self.assertRaises(ValueError):
            replay_screened_whole_on_block(rows, [], k=1, full_idx=7)
        with self.assertRaises(ValueError):
            deferred_hit_df_replay(rows, {}, k=1, full_idx=7)

    def test_policy_pinning_does_not_freeze_verified_full_rows(self):
        rows = [dict(ref_valid=False), dict(ref_valid=True, verified_1pct=False),
                dict(ref_valid=True, verified_1pct=True, idx_wit=7)]
        state = zero_voi_screen_indices(rows, 7, 1)
        self.assertEqual([state[name] for name in ("n_invalid_ref", "n_valid_wide_bracket",
                                                  "n_verified_mapped_full", "n_pinned")],
                         [1, 1, 1, 2])
        self.assertEqual(state["pinned_by_policy"], [0, 1])
        self.assertEqual(state["lo"], [7, 7, 0])
        self.assertFalse(state["short_circuit_fallback"])

    @staticmethod
    def saved_reply(i, mid, hit):
        return dict(i=i, grid_idx=mid, feasible=hit, wall_sec=1 if hit else 6,
                    probe_status="found" if hit else "unresolved", u_best=100 if hit else None)

    def assert_deferred_parity(self, rows, lookup, full=15):
        from src.benchmarks import first_delivery_runner as runner

        def buy(i, j):
            saved = lookup[i, j]
            upper = saved["u_best"]
            return dict(instance_id=i, grid_idx=j, u_best=upper, mask_sha256="a"*64,
                        wall_sec=saved["wall_sec"], overdue=False, primal_verified=upper is not None)

        archive = [dict(row, instance_id=i) for i, row in enumerate(rows)]
        replay = deferred_hit_df_replay(rows, lookup, k=conformal_rank(len(rows)), full_idx=full)
        with patch.object(runner, "OPTSET_GAMMA_GRID", OPTSET_GAMMA_GRID[:full+1]):
            formal = runner.calibrate(archive, "DeferDF", buy)
        for key in ("cutoff_idx", "probe_count", "phase1_probe_count", "lo", "hi",
                    "contradicted", "probe_wall_sec"):
            self.assertEqual(replay[key], formal[key], key)
        self.assertEqual([(p["i"], p["grid_idx"], p["hit"]) for p in replay["trace"]],
                         [(p["i"], p["grid_idx"], p["hit"]) for p in formal["trace"]])
        return replay

    def test_saved_found_at_rounded_one_percent_boundary_is_an_exact_miss(self):
        lower = 52.
        upper = 1.01 * lower
        self.assertEqual(upper, 52.52)
        self.assertGreater(Fraction(upper), Fraction(101 * 52, 100))
        rows = [dict(ref_valid=True, l_ref=lower, u_ref=lower, idx_wit=15 if i < 3 else 0)
                for i in range(59)]
        lookup = {(i, j): dict(self.saved_reply(i, j, True), u_best=upper)
                  for i in range(3) for j in range(15)}
        replay = self.assert_deferred_parity(rows, lookup)
        self.assertEqual((replay["probe_count"], replay["cutoff_idx"]), (12, 15))
        self.assertTrue(all(p["probe_status"] == "found" and not p["hit"]
                            for p in replay["trace"]))

    def test_failed_primal_evidence_cannot_turn_numeric_bounds_into_hits(self):
        from src.benchmarks import first_delivery_runner as runner

        rows = [dict(instance_id=i, ref_valid=True, l_ref=100, u_ref=100,
                     idx_wit=15 if i < 3 else 0) for i in range(59)]

        def reply(i, j, **evidence):
            return dict(self.saved_reply(i, j, True), l_ref=100, instance_id=i, mask_sha256="a"*64,
                        overdue=False, primal_verified=True) | evidence

        for status in ("unresolved", "proven_excluded", "infeasible", "failed", "error", "invalid"):
            with self.subTest(status=status):
                lookup = {(i, j): reply(i, j, probe_status=status, feasible=False,
                                        primal_verified=False, audit=dict(valid=False))
                          for i in range(3) for j in range(15)}
                saved = deferred_hit_df_replay(rows, lookup, k=conformal_rank(len(rows)))
                formal = runner.calibrate(rows, "DeferDF", lambda i, j: lookup[i, j])
                for result in (saved, formal):
                    self.assertEqual((result["probe_count"], result["cutoff_idx"]), (12, 15))
                    self.assertEqual(result["probe_wall_sec"], 12)
                    self.assertFalse(any(p["hit"] for p in result["trace"]))

        for bad in (dict(primal_verified=False), dict(feasible=False), dict(primal_audit_ok=False),
                    dict(audit_ok=False), dict(audit=dict(valid=False)),
                    dict(audit=dict(primal_verified=False))):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "inconsistent probe"):
                    deferred_hit_df_replay(rows, {(0, 7): reply(0, 7, **bad)},
                                           k=conformal_rank(len(rows)))
                with self.assertRaisesRegex(ValueError, "inconsistent probe"):
                    runner.calibrate(rows, "DeferDF", lambda i, j: reply(i, j, **bad))

    def test_saved_found_requires_numeric_evidence(self):
        row = dict(ref_valid=True, idx_wit=15, l_ref=100, u_ref=100)
        probe = self.saved_reply(0, 7, True)
        for bad_row, bad_probe in ((dict(row, l_ref=None), probe), (row, dict(probe, u_best=None))):
            with self.assertRaisesRegex(ValueError, "numeric evidence"):
                deferred_hit_df_replay([bad_row], {(0, 7): bad_probe}, k=1)

    def test_deferred_eleven_calls_and_inverted_witness_void_both_schedules(self):
        rows = [dict(ref_valid=True, verified_1pct=True, l_ref=100, u_ref=100,
                     idx_wit=15 if i < 3 else 0) for i in range(59)]
        lookup = {(i, j): self.saved_reply(i, j, j >= 10) for i in range(3) for j in range(15)}
        # A twelfth purchase would encounter this contradictory witness.
        lookup[0, 10] = dict(lookup[0, 10], u_best=99)
        replay = self.assert_deferred_parity(rows, lookup)
        self.assertEqual((replay["cutoff_idx"], replay["probe_count"]), (10, 11))
        self.assertFalse(replay["contradicted"])
        lookup[0, 7] = dict(self.saved_reply(0, 7, True), u_best=99)
        replay = self.assert_deferred_parity(rows, lookup)
        self.assertTrue(replay["contradicted"])
        self.assertEqual((replay["cutoff_idx"], replay["probe_count"], replay["wall_sec"]),
                         (15, 1, 1.))
        self.assertEqual(replay["lo"], [15] * 59)

    def test_noncollapse_reordering_can_cost_more_than_whole_and_partial(self):
        from src.benchmarks import first_delivery_runner as runner

        rows = [dict(instance_id=i, ref_valid=True, idx_wit=15, l_ref=100, u_ref=100)
                for i in range(59)]

        def buy(i, j):
            return dict(instance_id=i, grid_idx=j, mask_sha256="a"*64, wall_sec=1.,
                        u_best=100 if i < 57 else None, primal_verified=i < 57, overdue=False)

        for order, count in (("Whole", 228), ("Partial", 230), ("DeferDF", 236)):
            with self.subTest(order=order):
                result = runner.calibrate(rows, order, buy)
                self.assertEqual((result["k"], result["cutoff_idx"]), (57, 0))
                self.assertEqual((result["probe_count"], result["probe_wall_sec"]), (count, count))

    def test_exact_deferred_dominance_with_both_whole_price_models(self):
        rows = [dict(ref_valid=True, verified_1pct=False, idx_wit=7, l_ref=100, u_ref=102)] * 4
        totals = [0] * 6
        mass = 0
        for path in itertools.product((0, 1), repeat=4):
            failures = sum(path)
            if failures < 2:
                continue
            w = 3**(4 - failures)
            mass += w
            stop = next(i for i in range(2, 5) if sum(path[:i]) == 2)
            successes = stop - 2
            # Deliberately omit post-hit steps. They cannot be requested.
            lookup = {(i, j): self.saved_reply(i, j, not miss)
                      for i, miss in enumerate(path) for j in ((3, 5, 6) if miss else (3,))}
            df = deferred_hit_df_replay(rows, lookup, k=3, full_idx=7)
            # Thirty-five zero rows preserve the active rank of three in
            # the formal 5% design, with the same depth-three bisection.
            formal_rows = rows + [dict(ref_valid=True, idx_wit=0, u_ref=100, l_ref=100)] * 35
            paired = self.assert_deferred_parity(formal_rows, lookup, full=7)
            self.assertEqual((paired["trace"], paired["wall_sec"]), (df["trace"], df["wall_sec"]))
            self.assertEqual((df["cutoff_idx"], df["probe_count"], df["phase1_probe_count"]),
                             (7, 6 + successes, 6 + successes))
            wm, wh = 6, 3 * successes
            pm, ph = 2 * failures + 2, 4 - failures
            values = [wm+wh, pm+ph, 6*wm+wh, 6*pm+ph, 6*(wm+2*successes)+successes,
                      int(df["wall_sec"])]
            self.assertEqual(df["wall_sec"], 36 + successes)
            self.assertLessEqual(values[-1], min(values[2:5]))
            totals = [a + w*b for a, b in zip(totals, values)]
        means = [Fraction(t, mass) for t in totals]
        self.assertEqual(means, [Fraction(x, 67) for x in (636, 550, 2646, 2700, 3426, 2490)])
        self.assertTrue(means[1] < means[0] and means[5] < means[2] < means[3] < means[4])
        model = stochastic_call_vs_clock_comparison(4, 2, 3, [.75, 0, 0, .25], 1, 6)
        for key, value in zip(("whole_calls", "partial_calls", "whole_wall", "partial_wall",
                               "defer_df_wall", "defer_df_calls"), means[:4]+[means[5], means[5]-30]):
            self.assertAlmostEqual(model[key], float(value))
            self.assertAlmostEqual(model["mc"][key], float(value), delta=.15)

    def test_deferred_resumption_and_invalid_pins(self):
        # The first hit pauses row 0 at [0,3]. Row 1 misses then hits at 5.
        # Row 2 is invalid. For k=2, row 1 can now resolve the rank by itself.
        rows = [dict(ref_valid=True, idx_wit=7, l_ref=100, u_ref=100)] * 2 + [dict(ref_valid=False)]
        keys = [(0, 3), (1, 3), (1, 5), (1, 4)]
        trace = [self.saved_reply(i, j, hit) for (i, j), hit in zip(keys, (1, 0, 1, 0))]
        lookup = dict(zip(keys, trace))
        df = deferred_hit_df_replay(rows, lookup, k=2, full_idx=7)
        self.assertEqual(df["trace"], [dict(p, hit=bool(p["feasible"]), inverted=False) for p in trace])
        self.assertEqual(df["phase1_probe_count"], 3)
        self.assertEqual((df["cutoff_idx"], df["lo"], df["hi"]), (5, [0, 5, 7], [3, 5, 7]))
        for k in (3, 4):
            self.assertEqual(deferred_hit_df_replay(rows, {}, k, 7)["probe_count"], 0)
        for bad in (dict(overdue=True), dict(grid_idx=4), dict(feasible=False), dict(wall_sec=-1)):
            with self.assertRaises(ValueError):
                deferred_hit_df_replay(rows, {**lookup, keys[0]: dict(trace[0], **bad)}, 2, 7)

    def test_deferred_stops_mid_record_when_rank_is_resolved(self):
        rows = [dict(ref_valid=True, idx_wit=j, l_ref=100, u_ref=100) for j in (7, 5)]
        steps = [(0, 3, True), (1, 2, True), (1, 0, False), (1, 1, False), (0, 1, True)]
        lookup = {(i, mid): self.saved_reply(i, mid, hit) for i, mid, hit in steps}
        result = deferred_hit_df_replay(rows, lookup, k=2, full_idx=7)
        self.assertEqual((result["cutoff_idx"], result["probe_count"]), (2, 5))
        self.assertEqual((result["lo"], result["hi"]), ([0, 2], [1, 2]))

    def test_all_depth_three_reply_paths_resolve_the_exact_rank(self):
        # Every bisection bit string is represented by one threshold in 0..7.
        # Include later misses, noncollapse, and ranks other than the median.
        rows = [dict(ref_valid=True, idx_wit=7, l_ref=100, u_ref=100)] * 3
        for scores in itertools.product(range(8), repeat=3):
            lookup = {(i, j): self.saved_reply(i, j, score <= j)
                      for i, score in enumerate(scores) for j in range(7)}
            for k in range(1, 4):
                replay = deferred_hit_df_replay(rows, lookup, k=k, full_idx=7)
                self.assertEqual(replay["cutoff_idx"], sorted(scores)[k-1])
                self.assertEqual(sorted(replay["lo"])[k-1], sorted(replay["hi"])[k-1])
                paid = [(p["i"], p["grid_idx"]) for p in replay["trace"]]
                self.assertEqual(len(paid), len(set(paid)))

    def test_all_miss_closed_form(self):
        for m, r, depth in ((5, 1, 4), (7, 7, 2), (9, 3, 1)):
            result = stochastic_call_vs_clock_comparison(
                m, r, depth, [0.] * depth + [1.], 1., 7., n_mc=100)
            for name, calls in (("whole", r * depth), ("partial", (depth-1)*m + r),
                                ("defer_df", r * depth)):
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
        totals = np.zeros(6)
        mass = 0.
        for outcome in itertools.product(range(1, depth+2), repeat=m):
            if outcome.count(depth+1) < r:
                continue
            prob = math.prod(pmf[d-1] for d in outcome)
            mass += prob
            prefix = next(i for i in range(1, m+1) if outcome[:i].count(depth+1) == r)
            hits = prefix - r
            misses = sum(d-1 for d in outcome[:prefix])
            totals[4] += prob * (hits + misses)
            totals[5] += prob * (hits + 6*misses)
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
        for key, mean in zip(("whole_calls", "partial_calls", "whole_wall", "partial_wall",
                              "defer_df_calls", "defer_df_wall"), expected):
            self.assertAlmostEqual(result[key], mean)
            self.assertAlmostEqual(result["mc"][key], mean, delta=.2)
        self.assertTrue(result["reversal_detected"])
        w, p, wt, pt = expected[:4]
        self.assertLess(p, w)
        self.assertGreater(pt, wt)
        misses_difference = ((pt-p) - (wt-w)) / 5
        threshold = 1 + (w-p) / misses_difference
        self.assertAlmostEqual(result["critical_ratio"], threshold)
        cheaper_misses = stochastic_call_vs_clock_comparison(
            m, r, depth, pmf, 1., threshold-.01, n_mc=100)
        self.assertFalse(cheaper_misses["reversal_detected"])


class UpperBoundCRC(unittest.TestCase):
    def test_exact_fraction_cells_at_59_row_add_one_boundary(self):
        from src.benchmarks.first_delivery_runner import calibrate
        rows = [dict(ref_valid=True, l_ref=100, u_ref=102 if i < 20 else 100, idx_wit=0)
                for i in range(59)]
        curves = np.stack([compute_ub_crc_loss_curve(100, r["u_ref"], True, 0) for r in rows])
        self.assertEqual(curves[0, 0], Fraction(1, 10))
        self.assertEqual((1 + sum(curves[:, 0])) / 60, ALPHA_EXACT)
        replay = calibrate_ub_crc(curves)
        formal = calibrate(rows, "UB-CRC-Grid")
        self.assertEqual((replay["idx"], formal["cutoff_idx"]), (0, 0))
        self.assertEqual(replay["emp_risk_upper_curve"].tolist(), formal["emp_risk_upper_curve"])

    def test_aligned_binary_guards_and_exact_tail_budget(self):
        for n, kwargs in ((18, dict(delta=.05)), (59, dict(margin_s=.01, m_sev=.01)),
                          (59, dict(margin_s=.02, m_sev=.01)), (59, dict(margin_s=0))):
            with self.assertRaises(ValueError):
                ub_crc_aligned_binary_alpha(n, **kwargs)
        for n in (19, 59, 60, 99):
            for s in (1e-50, R_CUT_EXACT, Fraction(99, 1000)):
                alpha = ub_crc_aligned_binary_alpha(n, margin_s=s)
                self.assertLessEqual(ub_crc_sharp_tail_bound(n, alpha, M_SEV_EXACT, s), DELTA_EXACT)

    def assert_rounded_up(self, actual, exact):
        self.assertGreaterEqual(Fraction(float(actual)), exact)
        self.assertLess(Fraction(math.nextafter(actual, -math.inf)), exact)

    def test_exact_binary_cutoff_and_upward_loss_rounding(self):
        binary = compute_ub_crc_loss_curve(
            3., 3., True, 1, [(0, 3.0300000000000002)], grid_len=2, m_sev=0.)
        np.testing.assert_array_equal(binary, [1., 0.])
        t = math.ulp(0.)
        curve = compute_ub_crc_loss_curve(
            51*t, 51*t, True, 1, [(0, 52*t)], grid_len=2, m_sev=.1, rounded=True)
        # Cancel the common subnormal unit before computing the reference value.
        self.assert_rounded_up(curve[0], (Fraction(1, 51) - R_CUT_EXACT) / Fraction(.1))
        self.assertEqual(curve[1], 0.)
        self.assertEqual(calibrate_ub_crc(np.tile(curve, (19, 1)))["idx"], 1)
        # The nearest float to 1/3 is too small, also for a reference witness.
        third = compute_ub_crc_loss_curve(3., 4., True, 0, grid_len=2, r_cut=0., m_sev=1., rounded=True)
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
        curve = compute_ub_crc_loss_curve(100., 104., True, 2, probes, grid_len=6, rounded=True)
        np.testing.assert_allclose(curve, [1., .4, .3, .1, .1, 0.])
        np.testing.assert_array_equal(
            compute_ub_crc_loss_curve(100., 104., True, 2, probes[::-1], grid_len=6, rounded=True), curve)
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
            empirical = (np.sum(curves, axis=0, dtype=float) + 1) / (n + 1)
            np.testing.assert_allclose(result["emp_risk_upper_curve"], empirical)
            misses = sum(score > expected for score in scores)
            self.assert_rounded_up(result["emp_risk_upper_at_idx"], Fraction(misses + 1, n + 1))

    def test_binary_recovery_at_fractional_boundaries(self):
        for level, idx in ((Fraction(1, 3), 0), (1/3, 1)):
            self.assertEqual(conformal_rank(2, level), 2 + idx)
            self.assertEqual(calibrate_ub_crc(np.zeros((2, 2)), level)["idx"], idx)
        for n in range(2, 32):
            mat = np.tri(n, n+1, dtype=float)
            for m in range(1, n+1):
                level = m / (n+1)
                for alpha in (Fraction(m, n+1), level, math.nextafter(level, 0.)):
                    rank = n + 1 - math.floor(Fraction(alpha) * (n + 1))
                    self.assertEqual(conformal_rank(n, alpha), rank)
                    self.assertEqual(calibrate_ub_crc(mat, alpha)["idx"], min(n, rank))

    def test_exact_decimal_and_numpy_contracts(self):
        self.assertEqual((R_CUT_EXACT, R_TARGET_EXACT, M_SEV_EXACT, ALPHA_EXACT,
                          DELTA_EXACT, TOL_EXACT, D_RESTRICTED_EXACT),
                         tuple(map(Fraction, ("1/100", "1/50", "1/10", "1/20", "1/20", "0", "102/101"))))
        self.assertEqual(_exact_fraction(R_CUT_EXACT), R_CUT_EXACT)
        for value in (np.float32(.05), np.float64(.05), np.longdouble("0.05")):
            self.assertEqual(_exact_fraction(value), Fraction(*value.as_integer_ratio()))
            self.assertEqual(conformal_rank(59, value), 60 - int(_exact_fraction(value)*60))
        for kwargs in ({}, dict(r_cut=R_CUT_EXACT, m_sev=M_SEV_EXACT)):
            result = compute_ub_crc_loss_curve(11, 12, True, 0, rounded=True, **kwargs)
            self.assert_rounded_up(result[0], Fraction(89, 110))
        with self.assertRaises(ValueError):
            compute_ub_crc_loss_curve(100, 101, True, 1, [(0, 99)])
        with self.assertRaises(ValueError):
            witness_grid_index_unconditional([.5], "1", grid=[.4, .7])

    def test_wrapped_numpy_fraction_cannot_overflow_certification_or_cutoffs(self):
        from src.benchmarks import first_delivery_runner as fd, solver_backends as sb

        upper, lower = Fraction(np.int64(10**17)), Fraction(np.int64(1))
        rows = [dict(ref_valid=True, idx_wit=0, l_ref=lower, u_ref=upper)] * 59
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for convert in (_exact_fraction, sb._evidence_fraction, fd._cal_number):
                value = convert(Fraction(np.int64(10**17), np.int64(3)))
                self.assertIs(type(value.numerator), int)
                self.assertIs(type(value.denominator), int)
            self.assertIs(sb.delivery_gap_ok(upper, lower), False)
            self.assertIs(fd.certified(upper, lower), False)
            self.assertIs(is_relative_gap_certified(upper, lower), False)
            tiny = Fraction(np.int64(1), np.int64(10**17 + 1))
            self.assertLessEqual(Fraction(fd._fraction_to_float_down(tiny)), Fraction(1, 10**17 + 1))
            self.assertGreaterEqual(Fraction(fd._fraction_to_float_up(tiny)), Fraction(1, 10**17 + 1))
            large = Fraction(np.int64(10**17), np.int64(10**17 + 3))
            self.assertEqual(calibrate_ub_crc([[large, tiny, 0]] * 59)["idx"], 1)
            with self.assertRaises(ValueError):
                calibrate_ub_crc([[tiny, large, 0]] * 59)
            for order in ("Grid", "UB-CRC-Grid"):
                self.assertEqual(fd.calibrate(rows, order)["cutoff_idx"], 15)

    def test_decimal_add_one_contract_leave_one_out(self):
        lower, upper = 10**15 - 1, 101 * 10**13 - 1
        tiny = (Fraction(upper, lower) - 1 - R_CUT_EXACT) / M_SEV_EXACT
        self.assertEqual(tiny, Fraction(1, 10*lower))
        curves = ([compute_ub_crc_loss_curve(100, 100, True, 1, grid_len=3)] * 3
                  + [compute_ub_crc_loss_curve(lower, upper, True, 0, grid_len=3)]
                  + [compute_ub_crc_loss_curve(100, 100, True, 0, grid_len=3)] * 56)
        truth = [[1, 0, 0]] * 3 + [[tiny, tiny, 0]] + [[0, 0, 0]] * 56
        risks = []
        for kwargs in ({}, dict(alpha=.05)):
            losses = [row[calibrate_ub_crc(np.delete(curves, i, axis=0), **kwargs)["idx"]]
                      for i, row in enumerate(truth)]
            risks.append(sum(map(Fraction, losses)) / 60)
        self.assertLessEqual(risks[0], ALPHA_EXACT)
        self.assertEqual(risks[1], (3 + tiny) / 60)
        self.assertTrue(ALPHA_EXACT < risks[1] <= Fraction(.05))

    def test_expected_loss_can_issue_above_two_percent_on_every_task(self):
        restricted, issued = Fraction(1013, 10), Fraction(1022, 10)
        curve = compute_ub_crc_loss_curve(100, restricted, True, 0, grid_len=2)
        self.assertEqual(curve[0], Fraction(3, 100))
        display = compute_ub_crc_loss_curve(100, restricted, True, 0, grid_len=2, rounded=True)
        self.assert_rounded_up(display[0], curve[0])
        for n in (59, 99):
            self.assertEqual(calibrate_ub_crc(np.tile(curve, (n, 1)))["idx"], 0)
            self.assertTrue(is_restricted_gap_certified(issued, restricted))
            self.assertFalse(is_relative_gap_certified(issued, 100))
        actual = ub_crc_online_delivery_loss(issued, 100, True)
        self.assert_rounded_up(actual, Fraction(1, 500) / (D_RESTRICTED_EXACT * M_SEV_EXACT))
        self.assertLessEqual(actual, curve[0])
        self.assertEqual(ub_crc_online_delivery_loss(None, None, False), 0.)
        for lower in (None, -1, 0, 103, math.inf, math.nan):
            self.assertEqual(ub_crc_online_delivery_loss(issued, lower, True), 1.)
        self.assertEqual(ub_crc_online_delivery_loss(None, 100, True), 1.)
        self.assertEqual(ub_crc_online_delivery_loss(102, 100, True), 0.)
        self.assertEqual(ub_crc_online_delivery_loss(103, 100, True, m_sev=0), 1.)
        self.assertEqual(ub_crc_online_delivery_loss(200, 100, True), 1.)

    def test_sharp_tail_issued_delivery_ratio_at_strict_boundary(self):
        for pct, denominator in ((1, 3), (5, 15), (10, 20)):
            s = Fraction(pct, 100)
            event = ub_crc_sharp_tail_metadata(59, s)
            self.assertEqual(event["excess_above_rcut"], s)
            self.assertEqual(event["sharp_tail_bound"], Fraction(1, denominator))
            restricted = event["restricted_opt_gap_threshold"]
            online = event["online_delivery_gap_threshold"]
            self.assertEqual(restricted, Fraction(101, 100) + s)
            self.assertEqual(online, Fraction(102, 100) + Fraction(102, 101) * s)
            self.assertEqual(online, Fraction(102, 101) * restricted)
            self.assertTrue(is_restricted_gap_certified(online, restricted))
            self.assertFalse(is_restricted_gap_certified(online + Fraction(1, 10**30), restricted))
        with self.assertRaises(ValueError):
            ub_crc_sharp_tail_metadata(59, 0)

    def test_sharp_tail_and_binary_alignment(self):
        # The audit script uses b=.1 and .5 (1% and 5% excess), hence
        # 2% and 6% *total* gaps after adding the 1% retention allowance.
        for n, excess, total in ((59, ("1/6", "1/15", "1/20"), ("1/3", "1/15", "1/20")),
                                 (99, ("1/5", "7/100", "1/20"), ("2/5", "2/25", "1/20"))):
            for offset, expected in ((0, excess), (R_CUT_EXACT, total)):
                for pct, bound in zip((2, 6, 11), expected):
                    result = ub_crc_sharp_tail_bound(n, excess_tau=Fraction(pct, 100) - offset)
                    self.assertIsInstance(result, Fraction)
                    self.assertEqual(result, Fraction(bound))
            alpha = ub_crc_aligned_binary_alpha(n)
            self.assertEqual(ub_crc_sharp_tail_bound(n, alpha, excess_tau=R_CUT_EXACT), DELTA_EXACT)
            self.assertGreater(ub_crc_sharp_tail_bound(n, alpha + Fraction(1, 10**30),
                                                       excess_tau=R_CUT_EXACT), DELTA_EXACT)
        self.assertEqual(ub_crc_aligned_binary_alpha(60), Fraction(13, 610))
        self.assertEqual(ub_crc_sharp_tail_bound(18), 0)
        self.assertEqual(ub_crc_sharp_tail_bound(19), Fraction(1, 20))
        self.assertEqual(ub_crc_sharp_tail_bound(59, m_sev=0), Fraction(1, 20))
        self.assertEqual(ub_crc_sharp_tail_bound(59, excess_tau=Fraction(1, 10000)), 1)
        with self.assertRaises(ValueError):
            ub_crc_sharp_tail_bound(59, excess_tau=0)

    def test_exchangeable_tail_attainment_by_exact_two_column_populations(self):
        for total in (60, 100):
            for b in map(Fraction, ("1/10", "1/5", "1/2", "3/5", "1", "11/10", "2")):
                bound = ub_crc_sharp_tail_bound(total-1, excess_tau=b*M_SEV_EXACT)
                k = int(total*bound)
                # Randomly permute k bad rows and total-k good ones. With
                # saturation, true excess can exceed tau even though loss is 1.
                if b >= 1:
                    severity = b + 1
                else:
                    ceiling = min(Fraction(1), (total*ALPHA_EXACT-1)/(k-1)) if k > 1 else 1
                    severity = (b + ceiling) / 2
                self.assertGreater(severity, b)
                loss = min(Fraction(1), severity)
                curves = np.array([[loss, 0]] * k + [[0, 0]] * (total-k), dtype=object)
                # All bad holdouts are equivalent. Good holdouts never miss.
                idx = calibrate_ub_crc(curves[1:])["idx"]
                self.assertEqual(Fraction(k if idx == 0 else 0, total), bound)
                if k < total:
                    self.assertEqual(calibrate_ub_crc(curves[:-1])["idx"], 1)

    def test_large_loss_scale_preserves_dominance(self):
        # The product m_sev * L overflows float64 here, although the loss is finite.
        curve = compute_ub_crc_loss_curve(1e308, 1.5e308, True, 0, grid_len=2,
                                           r_cut=0., m_sev=2., rounded=True)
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


class ExAnteSelectorV2(unittest.TestCase):
    def setUp(self):
        self.selector = ExAntePolicySelectorV2()
        self.ctx = ExAnteContextV2(
            refs_owned="none", horizon_N=200, train_setup_sec=400., oof_sim_sec=100.,
            cal_setup_sec=600., est_cold_sec=15., est_retrieval_sec=12.,
            est_loc_grid_sec=8., est_probe_gain_sec=2., est_probe_cost_sec=200.,
            mean_lp_gap=.07, oof_expected_fix_frac=.35)

    def choose(self, **kwargs):
        context = replace(self.ctx, **kwargs)
        decision = self.selector.select(context)
        self.assertEqual(decision.version, "v2")
        self.assertEqual(decision, self.selector.select(context))
        return decision

    def test_fixed_design_and_exact_postselection_counterexample(self):
        self.assertEqual(self.ctx.n_cal, 59)
        self.assertEqual((conformal_rank(59), conformal_rank(99)), (57, 95))
        with self.assertRaises(ValueError):
            self.choose(n_cal=99)
        self.assertEqual({f.name for f in fields(self.ctx)}, set("""
            contract refs_owned horizon_N n_cal train_setup_sec oof_sim_sec cal_setup_sec
            est_cold_sec est_retrieval_sec est_loc_grid_sec est_probe_gain_sec est_probe_cost_sec
            mean_lp_gap oof_expected_fix_frac stage2_n_pinned stage2_grid_fix_frac
            delta alpha min_net_saving_sec lp_gap_tight_thresh min_expected_fix_frac
        """.split()))

        def pmf(n, k, p):
            return math.comb(n, k) * p**k * (1-p)**(n-k)

        # Coupled archives share 59 rows. Mixing the smaller observed cutoff
        # gives X<=2 or X+Y<=4, with Y from the 40 new rows.
        risk = Fraction(0)
        fixed = [Fraction(0), Fraction(0)]
        for j in range(1, 16):
            p = Fraction(j, 100)
            short = sum(pmf(59, k, p) for k in range(3))
            fixed[0] += short / 100
            fixed[1] += sum(pmf(99, k, p) for k in range(5)) / 100
            extra = sum(pmf(59, k, p) * sum(pmf(40, t, p) for t in range(5-k)) for k in (3, 4))
            risk += (short + extra) / 100
        self.assertLessEqual(max(fixed), DELTA_EXACT)
        self.assertGreater(risk, DELTA_EXACT)
        self.assertAlmostEqual(float(risk), .05167801457316, places=13)

    def test_stage_zero_outside_pricing_and_ties(self):
        ctx = ExAnteContextV2(contract="global_det", refs_owned="none", train_setup_sec=400.,
                              est_cold_sec=14., est_retrieval_sec=12.)
        for n, owner, expected, price, unpaid in ((200, "none", "cold", 14., 0.),
                                                  (400, "none", "retrieval", 13., 1.),
                                                  (200, "train_only", "retrieval", 12., 0.)):
            decision = self.selector.select(replace(ctx, horizon_N=n, refs_owned=owner))
            self.assertEqual((decision.stage, decision.policy, decision.outside_policy),
                             (0, expected, expected))
            self.assertEqual((decision.outside_total_per_job, decision.unpaid_incremental_per_job,
                              decision.projected_total_per_job, decision.incurred_setup_sec),
                             (price, unpaid, price, 0.))
        no_prices = self.selector.select(ExAnteContextV2())
        self.assertEqual(no_prices.policy, "cold")
        self.assertIsNone(no_prices.projected_total_per_job)

    def test_frozen_v1_and_owned_cold_is_faster(self):
        owned = dict(refs_owned="train_and_cal", est_cold_sec=3., est_retrieval_sec=20.,
                     mean_lp_gap=.01, oof_expected_fix_frac=.4)
        legacy = ExAntePolicySelector()
        self.assertEqual(legacy.select(ExAnteContext(**owned)).policy, "retrieval")
        missing = ExAnteContext(refs_owned="train_and_cal", est_loc_service_sec=3.,
                                mean_lp_gap=.07, oof_expected_fix_frac=.4)
        self.assertEqual(legacy.select(missing).policy, "screened_whole")
        for contract in ("global_det", "binary_marginal", "ub_crc_expected"):
            decision = self.choose(contract=contract, **owned)
            self.assertEqual((decision.outside_policy, decision.policy), ("cold", "cold"))
            self.assertEqual(decision.outside_total_per_job, 3.)

    def test_stage_one_sunk_forecasts_and_strict_amortized_gate(self):
        # 12 outside, Grid 8 plus 3 unpaid cal per job. An expected
        # paired improvement of 2 costs 1, giving projected 10 + 500/200.
        d = self.choose()
        self.assertEqual((d.stage, d.policy, d.incurred_setup_sec), (1, "screened_whole", 500.))
        self.assertEqual((d.unpaid_incremental_per_job, d.projected_total_per_job), (4., 12.5))
        decline = self.choose(est_loc_grid_sec=8.75, est_probe_gain_sec=-1.)
        self.assertEqual((decline.policy, decline.reason), ("retrieval", "insufficient_saving"))
        self.assertEqual((decline.incurred_setup_sec, decline.projected_total_per_job), (500., 14.5))
        self.assertEqual(self.choose(est_loc_grid_sec=8.75).policy, "screened_whole")
        for name, value, reason in (("mean_lp_gap", .02, "tight_lp"),
                                     ("oof_expected_fix_frac", .1, "low_fixing"),
                                     ("est_loc_grid_sec", None, "missing_training_forecast")):
            self.assertEqual(self.choose(**{name: value}).reason, reason)

    def test_stage_two_binary_fallback_preserves_each_expense(self):
        for owner, incurred in (("none", 1100.), ("train_only", 700.), ("train_and_cal", 100.)):
            for cold, outside in ((15., "retrieval"), (10., "cold")):
                d = self.choose(refs_owned=owner, est_cold_sec=cold, stage2_n_pinned=3)
                self.assertEqual((d.stage, d.policy, d.outside_policy, d.reason),
                                 (2, outside, outside, "fallback_pinned"))
                self.assertEqual(d.unpaid_incremental_per_job, 0.)
                self.assertEqual(d.incurred_setup_sec, incurred)
                self.assertEqual(d.projected_total_per_job, min(cold, 12.) + incurred/200)
        # The calibration purchase already happened. A sunk fee cannot
        # determine whether to probe at this checkpoint.
        active = self.choose(stage2_n_pinned=2, cal_setup_sec=9000., est_probe_gain_sec=-2.)
        self.assertEqual((active.policy, active.projected_total_per_job), ("grid", 55.5))

    def test_stage_two_signed_probe_gain_and_contract_separation(self):
        for contract, pins, grid, paid in (("binary_marginal", 2, "grid", "screened_whole"),
                                            ("ub_crc_expected", 59, "ub_crc_grid", "ub_crc_probed")):
            for gain, cost in ((-1., 0.), (1.25, 200.), (None, 0.), (2., None), (2., 200.)):
                d = self.choose(contract=contract, stage2_n_pinned=pins, est_probe_gain_sec=gain,
                                est_probe_cost_sec=cost)
                buy = (gain, cost) == (2., 200.)
                self.assertEqual(d.policy, paid if buy else grid)
                self.assertEqual(d.unpaid_incremental_per_job, 1. if buy else 0.)
                self.assertEqual(d.projected_total_per_job, 12.5 if buy else 13.5)
        for invalid in (dict(contract="marginal_stat"), dict(horizon_N=0),
                        dict(est_probe_gain_sec=math.nan), dict(est_probe_cost_sec=-1),
                        dict(oof_sim_sec=-1), dict(stage2_n_pinned=60),
                        dict(stage2_grid_fix_frac=1.1), dict(alpha=1), dict(delta=0)):
            with self.assertRaises(ValueError):
                self.choose(**invalid)


class FrozenSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "experiments/or_upgrade_frozen_replay_summary.json"
        cls.summary = json.loads(path.read_text(encoding="utf-8"))

    def test_archived_inputs_and_audited_smoke_slice(self):
        digests = self.summary["input_sha256"]
        self.assertEqual(len(digests), 9)
        self.assertEqual(hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest(),
                         "7304adad3017d27be1405cc6a2ca7b962d6ca678a6deeb297effbefa4b1897e9")
        for name, digest in digests.items():
            raw = (ROOT / "replication_package/data" / name).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), digest)
        smoke = json.loads((ROOT / "experiments/public_or_smoke_summary.json").read_text())
        # The original audit inspected twelve configurations, including
        # ta1 and r05.9. These are historical checks of the archived smoke.
        chosen = """canad_r02.1 sndlib_abilene sndlib_polska canad_r07.5 sndlib_pdh sndlib_geant
                    sndlib_ta1 canad_r05.5 canad_r05.9 canad_r08.9 sndlib_france
                    siouxfalls_hop_scaled""".split()
        regimes = Counter(r["regime"] for r in smoke["topologies"] if r["family"] in chosen)
        self.assertEqual(regimes, dict(easy_tight=3, medium_consolidatable=7, hard_timeout=2))
        errors = [r["relative_error"] for r in smoke["cross_solver"]]
        self.assertEqual((len(errors), errors.count(0.)), (4, 2))
        self.assertAlmostEqual(max(errors), 5.7665815181126056e-5)
        raw = ROOT / "data/public_or_raw"
        manifest = (raw / "RAW_SOURCES_MANIFEST.json").read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(), smoke["manifest_sha256"])
        for entry in json.loads(manifest).values():
            self.assertEqual(hashlib.sha256((raw / entry["file"]).read_bytes()).hexdigest(),
                             entry["sha256"])

    def test_r12_point_estimate_and_binomial_uncertainty(self):
        cliff = self.summary["collapse_cliff_audit"]
        self.assertEqual((cliff["n_unverified"], cliff["n"], cliff["timeout_count"],
                          cliff["optimal_inversions"]), (31, 480, 26, 5))
        self.assertEqual(cliff["p_fail"], 31/480)
        lo, hi = cliff["clopper_pearson_95"]
        self.assertLess(lo, .05)
        self.assertGreater(hi, .05)

        def upper_tail(p, k):
            return math.fsum(math.comb(480, j)*p**j*(1-p)**(480-j) for j in range(k, 481))

        self.assertAlmostEqual(upper_tail(lo, 31), .025)
        self.assertAlmostEqual(upper_tail(hi, 32), .975)
        self.assertAlmostEqual(cliff["one_sided_p_value_vs_delta"], upper_tail(.05, 31))
        self.assertAlmostEqual(cliff["one_sided_p_value_vs_delta"], .0903, places=4)

    def test_r12_tail_matching_and_exact_target_37_brackets(self):
        crc = self.summary["ub_crc_r12_replay"]
        matched = crc["tail_matched_r12"]
        self.assertEqual(Fraction(matched["alpha_exact"]), Fraction(13, 610))
        for i, risk in ((5, .02195427790333582), (6, .028847568414938025)):
            row = matched["blocks"][i]
            self.assertEqual(crc["severity"]["0.10"]["blocks"][i]["idx_ub_crc_witness"], 12)
            self.assertEqual(row["idx_ub_crc_witness"], 15)
            self.assertEqual(matched["witness_index_changes_from_alpha_0_05"][f"B{i}"], "12 -> 15")
            self.assertAlmostEqual(row["risk_at_12"], risk)
            self.assertGreater(row["risk_at_12"], matched["alpha"])
        for n in ("59", "99"):
            for pct, event in zip((1, 5, 10), crc["sharp_tail_events"][n], strict=True):
                expected = ub_crc_sharp_tail_metadata(int(n), Fraction(pct, 100))
                self.assertEqual({k: Fraction(v) for k, v in event["exact"].items()}, expected)
                for key, ratio in expected.items():
                    if key == "sharp_tail_bound":
                        self.assertLessEqual(ratio, Fraction(event[key]))
                        self.assertLess(Fraction(math.nextafter(event[key], 0.)), ratio)
                    else:
                        self.assertEqual(event[key], float(ratio))
            for table, offset in (("sharp_tail_bounds", 0),
                                  ("sharp_tail_bounds_total_gap", R_CUT_EXACT)):
                for gap in ("0.02", "0.06", "0.11"):
                    self.assertEqual(Fraction(crc[table][n][gap]),
                                     ub_crc_sharp_tail_bound(int(n), excess_tau=Fraction(gap)-offset))
        case = crc["severity"]["0.10"]
        t = case["block_1_target_37"]
        self.assertEqual((case["blocks"][1]["idx_ub_crc_witness"],
                          case["blocks"][1]["idx_ub_crc_probed"]), (11, 9))
        for name, a in t["arms"].items():
            self.assertEqual(a["score_s"], 30.)
            ratios = [Fraction(a["l_final"]) / Fraction(t["u_ref"]),
                      Fraction(a["u_final"]) / Fraction(t["l_ref"])]
            bracket = [min(1, (r - 1 - R_CUT_EXACT)/M_SEV_EXACT) for r in ratios]
            self.assertEqual(list(map(Fraction, a["restricted_ratio_bracket_exact"])), ratios)
            self.assertEqual(list(map(Fraction, a["restricted_optimum_loss_bracket_exact"])), bracket)
            self.assertEqual(Fraction(a["loss_exact"]), bracket[1])
            self.assertAlmostEqual(a["relative_gap"], .038397 if name == "grid" else 1.257506,
                                   places=6)
            first = Fraction(a["first_claim_u"]) / Fraction(t["u_ref"])
            delivery = min(1, (first-1-R_TARGET_EXACT)/(D_RESTRICTED_EXACT*M_SEV_EXACT))
            self.assertEqual(list(map(Fraction, a["first_claim_delivery_loss_bracket_exact"])),
                             [delivery, delivery])
        self.assertEqual(crc["archived_delivery"]["whole"]["terminal"]["count_above_pct"]["100"], 1)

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
        self.assertEqual(audit["comparisons"]["policy"], dict(match=45, miss=19, unobserved=104))
        reasons = Counter(r["reason"] for rows in decisions.values() for r in rows)
        self.assertEqual(reasons, dict(missing_training_forecast=126, setup_ceiling=31, tight_lp=11))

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
        fields = ("n_invalid_ref", "n_valid_wide_bracket", "n_verified_mapped_full",
                  "n_pinned", "final_full")
        self.assertEqual([audit["totals"][field] for field in fields], [5, 26, 0, 31, 31])
        for field in fields:
            self.assertEqual(audit["totals"][field], sum(r[field] for r in audit["blocks"]))
        sf = audit["sioux_falls"]
        self.assertEqual([sf[a]["probes"] for a in ("recorded_search", "whole", "partial",
                                                     "screened_whole")], [240, 12, 180, 0])
        self.assertEqual(audit["totals"]["saved_vs_whole"]["probes"], 52)
        self.assertEqual(sf["defer_df"], sf["whole"])
        self.assertEqual(sf["defer_df_idx"], 15)
        self.assertEqual(audit["totals"]["defer_df"], audit["totals"]["whole"])
        self.assertAlmostEqual(audit["totals"]["screened_whole"]["wall_sec"], 71.8820678088814)
        for r in audit["blocks"]:
            self.assertEqual(r["indices"]["defer_df"], r["indices"]["whole"])
            self.assertEqual(r["n_invalid_ref"] + r["n_valid_wide_bracket"], r["n_pinned"])
        for stratum, w, p in (("fallback_totals", (40, 360.072), (79, 641.556)),
                              ("nonfallback_totals", (87, 160.939), (44, 69.014))):
            for arm, (calls, wall) in (("whole", w), ("partial", p)):
                self.assertEqual(audit[stratum][arm]["probes"], calls)
                self.assertAlmostEqual(audit[stratum][arm]["wall_sec"], wall, places=3)
        projected = audit["screened_service_projection"]
        self.assertEqual(projected["favorable_blocks"], 5)
        self.assertAlmostEqual(projected["mean_screened_minus_grid_sec_per_job"], -.9094435674681639)
        self.assertAlmostEqual(projected["mean_shared_sec_per_job"], 75.2948481090037)
        reversal = self.summary["stochastic_reversal_audit"]
        observed = reversal["observed"]
        self.assertEqual((observed["within_block_reversals"], observed["n_blocks"]), (0, 8))
        post = observed["whole_post_hit_calls"]
        self.assertEqual((post["misses"], post["hits"]), (22, 14))
        self.assertAlmostEqual(observed["partial_minus_whole_sec"], 189.56, places=2)
        self.assertAlmostEqual(observed["pooled_price_delta_sec"], 32.215, places=3)
        self.assertAlmostEqual(observed["pooled_price_delta_sec"],
                               7 * reversal["mu_miss"] - 11 * reversal["mu_hit"])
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
    @staticmethod
    def tick(u_best, l_best, g_hat):
        return dict(elapsed=.1, bound_scope="full_domain", u_best=u_best, l_best=l_best, g_hat=g_hat)

    def test_contradictory_full_domain_tick_disables_cs_threshold(self):
        from experiments import run_or_upgrade_suite as suite
        from src.benchmarks import first_delivery_runner as fd

        reference = dict(ref_valid=True, l_ref=100, u_ref=100)
        tick = dict(self.tick(104, 103, .005), elapsed=.01, decision_sec=.02)
        with patch.object(suite, "_instance", return_value=SimpleNamespace(seed=1)), \
             patch.object(suite, "_load_model", return_value=({}, 0.)), \
             patch.object(fd, "make_reference", return_value=reference), \
             patch.object(fd, "calibration_row", side_effect=lambda row, model: row), \
             patch.object(fd, "online_run", return_value={"ticks": [tick]}):
            score = suite._cal_row(None, "test", 0, False)["cs_score"]
        self.assertEqual(score, 0.)
        others = [0., 0.] + [.02] * 56
        self.assertEqual(fd.cs_threshold(others + [.005]), .005)
        self.assertEqual(fd.cs_threshold(others + [score]), 0.)
        # A later contradiction voids even a previously certified prefix.
        for scorer in (compute_safe_cs_warm_score, fd.compute_safe_cs_warm_score):
            self.assertEqual(scorer([tick], 100, 103), .005)
            self.assertEqual(scorer([tick], 100, 103 - Fraction(1, 10**40)), 0.)
            self.assertEqual(scorer([self.tick(99, 99, .005)], 100, 100), 0.)
            self.assertEqual(scorer([self.tick(101, 100, .01), self.tick(101, 101, .005)],
                                    100, 100), 0.)

    def test_scoring_rejects_late_and_restricted_ticks_in_both_paths(self):
        from src.benchmarks import first_delivery_runner as runner

        tick = self.tick(100, 99, .001)
        self.assertEqual(compute_safe_cs_warm_score([tick], 99, 100), .001)
        self.assertEqual(compute_safe_cs_warm_score([tick], 99, 100, time_limit_sec=.05), 0.)
        for change in (dict(elapsed=31.), dict(decision_sec=31.), dict(elapsed=None),
                       dict(bound_scope="restricted_domain"), dict(bound_scope=None)):
            ticks = [dict(tick, **change)]
            self.assertEqual(compute_safe_cs_warm_score(ticks, 99, 100), 0.)
            self.assertEqual(runner.compute_safe_cs_warm_score(ticks, 99, 100), 0.)

    def test_strict_contracts_invalid_ticks_and_negative_predictions(self):
        for upper, lower in ((110, 111), (110, 0), (math.inf, 100), (100, math.nan)):
            self.assertFalse(is_relative_gap_certified(upper, lower))
            self.assertFalse(is_restricted_gap_certified(upper, lower))
            self.assertIsNone(cs_warm_should_stop(upper, lower, 0., .01))
        for pred in (-1., math.nan, math.inf, None):
            self.assertIsNone(cs_warm_should_stop(110, 100, pred, .01))
            self.assertEqual(compute_safe_cs_warm_score([
                self.tick(110, 100, pred), self.tick(101, 100, .05)], 100, 100), 0.)
        self.assertEqual(cs_warm_should_stop(110, 100, 0., .01), "conformal_early_stop")
        self.assertIsNone(cs_warm_should_stop(110, 100, .01, .01))
        self.assertTrue(is_relative_gap_certified(102, 100))
        self.assertTrue(is_restricted_gap_certified(102, 101))
        for u in (math.nextafter(102., math.inf), 102.00000000005, 102 + Fraction(1, 10**40)):
            self.assertFalse(is_relative_gap_certified(u, 100))
            self.assertFalse(is_restricted_gap_certified(u, 101))
            self.assertIsNone(cs_warm_should_stop(u, 100, .05, .01))
            self.assertEqual(compute_safe_cs_warm_score([self.tick(u, 100, .05)], 100, 100), 0.)

    def test_late_terminal_is_distinct_from_the_in_budget_incumbent(self):
        from src.benchmarks import solver_backends as backend

        self.assertFalse(backend._certified_gap(111, 110, .02))
        with patch.object(backend, "monotonic", side_effect=[.9, 1.1]):
            trace = backend._Trace("highs", 0, 1., start=0., gap=.02)
            trace.record(99, 100)
            result = trace.finish("Optimal", 99, 99, [1], [0])
        self.assertEqual((result.in_budget_u_final, result.u_final), (100, 99))
        self.assertGreater(result.wall_sec, 1.)
        self.assertEqual(result.incumbent_events, [(.9, 100)])
        self.assertTrue(is_relative_gap_certified(result.in_budget_u_final,
                                                  result.in_budget_l_final))

    def test_exact_certification_before_and_after_dual_arrival(self):
        u = 102.00000000010002
        ticks = [self.tick(u, -math.inf, None), self.tick(u, 90., .01)]
        self.assertFalse(is_relative_gap_certified(u, 100., .02, 1e-12))
        self.assertEqual(compute_safe_cs_warm_score(ticks, 100., 100.), 0.)
        # A usable dual at the same boundary must also fail certification.
        self.assertEqual(compute_safe_cs_warm_score([dict(ticks[1], l_best=100.)], 90., 100.), 0.)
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
        for lower in (-math.inf, 0., -1.):
            ticks = [self.tick(102., lower, None), self.tick(101., 100., .001)]
            self.assertEqual(compute_safe_cs_warm_score(ticks, 100., 100.), math.inf)
        for bad in (self.tick(102., math.nan, None), self.tick(102., -math.inf, 0.)):
            self.assertEqual(compute_safe_cs_warm_score([bad], 100., 100.), 0.)

    def test_unsafe_start_then_finite_dual(self):
        ticks = [self.tick(120., -math.inf, None), self.tick(115., 80., .012),
                 self.tick(105., 90., .009), self.tick(101., 95., .02)]
        self.assertEqual(compute_safe_cs_warm_score(ticks, 100., 100.), .009)
        self.assertEqual(compute_safe_cs_warm_score(ticks[:-1], 100., 100.), 0.)

    def test_exact_leave_one_out_strict_crossing_with_ties(self):
        # Exchangeability makes the held-out index uniform. An unsafe stop
        # requires an eligible predictor strictly below the calibration
        # threshold. A tie at that threshold cannot cause a stop.
        traces = [[self.tick(100., -math.inf, None)] for _ in range(5)]
        for i in range(15):
            traces.append([self.tick(113., -math.inf, None),
                           self.tick(111., 90., (i//2 + 1) / 1000), self.tick(101., 95., .02)])
        scores = [compute_safe_cs_warm_score(t, 100., 100.) for t in traces]
        rank = conformal_rank(len(traces)-1, .10)
        errors = 0
        for i, ticks in enumerate(traces):
            calibration = sorted(scores[:i] + scores[i+1:])
            kappa = calibration[len(calibration)-rank]
            self.assertGreater(kappa, 0.)
            errors += any(t["u_best"] > 102. and
                          cs_warm_should_stop(t["u_best"], t["l_best"], t["g_hat"], kappa)
                          == "conformal_early_stop"
                          for t in ticks)
        self.assertEqual(errors, 2)
        self.assertLessEqual(errors / len(traces), .10)

    def test_numpy_int_fraction_and_tail_bound_upward_rounding(self):
        # Regression for Fraction(np.int64(16)) fixed-width int64 overflow.
        curve_sev = compute_ub_crc_loss_curve(
            15., 15., True, 1, [(0, np.int64(16))], grid_len=2, m_sev=.1
        )
        self.assertEqual(curve_sev[0], (Fraction(16, 15) - 1 - R_CUT_EXACT) / Fraction(.1))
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
