"""Precision regressions for the published table and scalar diagnostic inputs."""

from fractions import Fraction

import numpy as np
import pytest

from shared_rule_simopt.baselines.simple_baselines import DirectAdaptiveRaceCRN
from shared_rule_simopt.discovery.two_stage_solver import GuardPlan, GuardReport, SolveResult
from shared_rule_simopt.structural_rules.grammar import diagnose_patterns
from shared_rule_simopt.theory.certificates import (
    binary_kl,
    chord_growth,
    clopper_pearson_upper,
    correctness_kl,
    finite_certificate,
    grouped_lower_bound,
    sensitivity_table,
    solve_information_lp,
)


def test_every_published_theorem_2_column_at_display_precision():
    rows = sensitivity_table()
    assert [
        (row.M, row.n0, row.n1, f"{row.clean:.6f}", f"{row.cap:.2f}",
         f"{row.one_flip_lower:.6f}", f"{row.robust:.6f}", f"{row.uniform_lower:.6f}")
        for row in rows
    ] == [
        (16, 416, 544, "17.639756", "17.64", "12.590762", "168.389036", "522.855364"),
        (32, 520, 592, "21.799969", "21.80", "127.983361", "350.146195", "1045.710727"),
        (64, 624, 665, "25.959996", "25.96", "899.495651", "754.387988", "2091.421454"),
        (128, 728, 752, "30.120000", "30.12", "5083.788449", "1646.480094", "4182.842908"),
    ]
    # Cubing a fixed-width context count can wrap before it reaches the solver.
    assert finite_certificate(np.int8(16)) == rows[0]


def test_fixed_width_theory_inputs_match_native_rationals():
    d = Fraction(np.int8(1), np.int8(23))
    native = Fraction(1, 23)
    assert binary_kl(d) == binary_kl(native)
    assert chord_growth(d) == chord_growth(native) > 0
    assert grouped_lower_bound(16, 1, 16**3, d) == grouped_lower_bound(16, 1, 16**3, native)
    exposure = Fraction(np.int8(5), np.int8(3))
    assert grouped_lower_bound(16, 1, exposure, d) == 5 / 192
    assert clopper_pearson_upper(1, 8, d) == clopper_pearson_upper(1, 8, float(native))
    assert correctness_kl(np.float32(0.2)) == correctness_kl(float(np.float32(0.2)))
    assert solve_information_lp([np.int8(1)], [[d]], d).dual_weights == (Fraction(23),)
    # This illegal coefficient becomes negative zero in the float LP matrix.
    with pytest.raises(ValueError):
        solve_information_lp([1, 1], [[1, -Fraction(1, 2**1075)]])


def test_fixed_width_visit_counts_cannot_wrap_in_reports():
    count = np.int8(80)
    guard = GuardReport(GuardPlan(2, count, Fraction(1, 20), Fraction(10), True),
                        np.int8(2), "INCONSISTENT", None)
    result = SolveResult((1,), (1,), (count,), (count,), guard)
    assert guard.blocks == 160 and result.blocks == 320


def test_baseline_and_pattern_diagnostics_normalize_scalars():
    race = DirectAdaptiveRaceCRN(np.int8(2), np.int8(2), np.float32(0.1))
    assert type(race.min_blocks) is type(race.max_blocks) is int
    assert type(race.z) is float
    result = race.run(["a"], lambda _, i: Fraction(np.int8((-1)**i), np.int8(23)))["a"]
    radius = float(np.float32(0.1)) / 23
    assert result.interval == (-radius, radius)
    patterns = diagnose_patterns([[np.float32(1)], [Fraction(np.int8(-1))]]).patterns
    assert patterns == ((1,), (-1,))
    assert all(type(row[0]) is int for row in patterns)
