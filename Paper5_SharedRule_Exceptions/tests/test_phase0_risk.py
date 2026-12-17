"""Boundary and restart checks for independent validation and exact risk accounts."""

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

from shared_rule_simopt.contracts.rule_contract import GlobalRuleRegistry, exact_number
from shared_rule_simopt.decision_risk.gates_and_reuse import (
    BudgetedNegativeTransferGuard,
    FactorialAttributionAuditor,
    FlatFIFOMargin,
    RootCoverage,
    SimultaneousConfidenceReuse,
    TreatmentEvent,
    ValidationDesign,
    ValidationLedger,
    check_nonvacuous_coverage,
)


def test_numpy_scalars_are_exact_native_rationals():
    for value, expected in (
        (np.int8(-7), Fraction(-7)),
        (np.uint64(2**64 - 1), Fraction(2**64 - 1)),
        (np.float32(0.35), Fraction(float(np.float32(0.35)))),
        (np.finfo(np.longdouble).eps + np.longdouble(1),
         1 + Fraction(1, 2**int(np.finfo(np.longdouble).nmant))),
    ):
        result = exact_number(value)
        assert result == expected
        assert type(result.numerator) is type(result.denominator) is int
    for invalid in (True, np.bool_(False), np.float32(np.nan), np.float64(np.inf),
                    np.timedelta64(1, "ns"), np.complex64(1), np.array(1)):
        with pytest.raises(ValueError):
            exact_number(invalid)


def test_fixed_width_margins_overheads_and_factorial_differences():
    def small(n, d):
        return Fraction(np.int8(n), np.int8(d))

    # Comparing these fractions directly multiplies 7 by 23 in int8.
    assert FlatFIFOMargin.renew(small(7, 11), small(11, 23))
    audit = FactorialAttributionAuditor
    comparison = audit.compare((), (), small(1, 11), small(1, 23))
    assert comparison.overhead_delta == Fraction(-12, 253)

    traces = {
        "F00": (TreatmentEvent("x", "A", "keep"),),
        "H10": (TreatmentEvent("x", "B", "keep"),),
        "F01": (TreatmentEvent("x", "A", "switch"),),
        "G11": (TreatmentEvent("x", "B", "switch"),),
    }
    result = audit.audit(traces, None, {
        "F00": small(1, 11), "H10": small(1, 23), "F01": np.int8(0), "G11": np.float32(0.5),
    })
    assert result.effects == {"H_at_V0": Fraction(-12, 253), "V_at_H0": Fraction(-1, 11),
                              "interaction": Fraction(1, 2) + Fraction(12, 253)}


def _design(**changes):
    return replace(ValidationDesign(
        design_id="first", original_reference_weights={"left": 0.5, "right": 0.5},
        complete_policy_id="patch+fallback", reference_policy_id="direct",
        protected_strata=frozenset(), law_version="law",
        fixed_stratum_counts={"left": 64, "right": 64},
        bound_L=1, margin=0, allocated_validation_alpha=0.05,
    ), **changes)


def _receipts(prefix="first"):
    return {s: tuple(f"{prefix}-{s}-{i}" for i in range(64)) for s in ("left", "right")}


def _panel(ids, value):
    return {key: value for keys in ids.values() for key in keys}


def test_g2_budget_policy_and_receipt_scope_survive_restart(tmp_path):
    path = tmp_path / "validation.sqlite"
    registry = GlobalRuleRegistry(path)
    ledger = ValidationLedger(registry, alpha_V=0.1)
    counts = {"left": 64, "right": 64}
    weights = {"left": 0.5, "right": 0.5}
    design = _design(original_reference_weights=weights, fixed_stratum_counts=counts)
    ledger.register(design)
    weights["left"] = 0
    counts["right"] = 1
    assert design.original_reference_weights["left"] == 0.5
    assert design.fixed_stratum_counts["right"] == 64
    with pytest.raises(FrozenInstanceError):
        design.margin = 1
    with pytest.raises(TypeError):
        design.fixed_stratum_counts["right"] = 1
    with pytest.raises(ValueError, match="already registered"):
        ledger.register(replace(design, margin=1))
    with pytest.raises(ValueError, match="reference weights"):
        ledger.register(_design(design_id="renamed", complete_policy_id="other+fallback",
                                original_reference_weights={"left": 0.25, "right": 0.75}))
    ids = _receipts()
    with pytest.raises(ValueError, match="fresh"):
        ledger.reserve("first", {**ids, "right": ids["left"]})
    ledger.reserve("first", ids)

    restarted = ValidationLedger(GlobalRuleRegistry(path), alpha_V=0.1)
    with pytest.raises(ValueError, match="restart"):
        ValidationLedger(registry, alpha_V=0.2)
    assert restarted.spent == Fraction(0.05)
    restarted.register(_design(design_id="second"))
    with pytest.raises(ValueError, match="fresh"):
        restarted.reserve("second", ids)
    with pytest.raises(ValueError, match="exhausted"):
        restarted.register(_design(design_id="third", allocated_validation_alpha=5e-324))
    restarted.reserve("second", _receipts("second"))
    assert ledger.spent == Fraction(0.1)
    panel = _panel(ids, -1)
    with pytest.raises(ValueError, match="reserved paired"):
        restarted.validate("second", panel)
    with pytest.raises(ValueError, match="reserved paired"):
        restarted.validate("first", {**panel, "extra": -1})
    with pytest.raises(ValueError, match="reserved paired"):
        restarted.validate("first", {k: v for k, v in panel.items() if k != ids["left"][0]})
    assert restarted.validate("first", panel).decision == "CERTIFIED"
    with pytest.raises(ValueError, match="RESERVED"):
        ledger.validate("first", panel)

    policy = dict(design_id="first", complete_policy_id="patch+fallback", law_version="law",
                  reference_policy_id="direct", original_reference_weights={"left": 0.5, "right": 0.5},
                  protected_strata=(), margin=0)
    with registry.transaction() as db:
        ledger.require_certified(db, **policy)
        for mismatch in (
            {"design_id": "second"}, {"complete_policy_id": "patch+other-fallback"},
            {"law_version": "other"}, {"reference_policy_id": "other"},
            {"original_reference_weights": {"left": 0.25, "right": 0.75}},
            {"protected_strata": ("right",)}, {"margin": 1},
        ):
            with pytest.raises(ValueError):
                ledger.require_certified(db, **{**policy, **mismatch})


def test_g2_subnormal_positive_excess_cannot_certify_as_zero(tmp_path):
    ledger = ValidationLedger(GlobalRuleRegistry(tmp_path / "g2.sqlite"), alpha_V=0.05)
    least = 5e-324
    ledger.register(_design(bound_L=least))
    ids = _receipts()
    ledger.reserve("first", ids)
    result = ledger.validate("first", _panel(ids, least))
    assert result.mean == Fraction(least)
    assert 0 < result.lower < result.mean < result.upper and result.decision == "INFERIOR"
    with localcontext() as ctx:
        ctx.prec = 150
        # For two equal strata of size 64, sum p_j^2/n_j = 1/128.
        truth = (2 * (2 / Decimal(0.05)).ln() / 128).sqrt()
        scaled = (result.upper - result.mean) / Fraction(least)
        assert Fraction(truth) < scaled < Fraction(truth) + Fraction(1, 10**75)
        assert result.mean - result.lower == result.upper - result.mean


def test_g1_one_ulp_omission_fails_all_three_unit_thresholds():
    weights = {"a": 0.5, "b": 0.5 - 2**-54, "c": 2**-54}
    root = RootCoverage(weights, {(j,): w for j, w in weights.items()}, weights)
    result = check_nonvacuous_coverage(root, ("a", "b"), eta_X=1, eta_W=1, eta_H=1)
    assert not result.passed
    assert result.point_mass == result.exposure_mass == result.tuple_mass == 1 - Fraction(1, 2**54)
    assert check_nonvacuous_coverage(root, weights, eta_X=1, eta_W=1, eta_H=1).passed


def test_sub_ulp_exposure_risk_spending_and_displacement_are_not_lost():
    guard = BudgetedNegativeTransferGuard(tau=0, gamma=1, beta=0, B=1, H=1, B0=1, b=2**-54)
    switches = [(1, 1), (2**-54, 1)]
    for case in (guard, replace(guard, gamma=2), replace(guard, H=2)):
        refused = case.evaluate(0, switches, lambda budget: 0)
        assert refused.exposure_charge == 1 + Fraction(1, 2**54)
        assert not refused.allowed and refused.bound is refused.total_bound is None
    admitted = replace(guard, gamma=0).evaluate(0, [], lambda budget: 10 if budget < 1 else 0)
    assert admitted.allowed and admitted.direct_budget == 1 - Fraction(1, 2**54)
    assert admitted.bound == 0 and admitted.total_bound == admitted.displacement == 10
    # The binary 0.4 exceeds the exact rational 2/5.
    over = replace(guard, H=10, gamma=4).evaluate(0, [(10, 0.4)], lambda budget: 0)
    assert over.exposure_charge == 10 * Fraction(0.4) > 4 and not over.allowed


def test_version_updates_invalidate_full_dependency_inventory():
    reuse = SimultaneousConfidenceReuse([(1, 1)], model_version="shared-v1")
    reuse.update_model_version("cost-v1", model_id="cost")
    actions = {"a": (0,), "b": (1,)}
    assert reuse.register_decision("local", "a", actions, dependencies={"cost"})
    assert reuse.register_decision("both", "a", actions, dependencies={"cost", "shared"})
    assert reuse.register_decision("other", "a", actions)
    with pytest.raises(ValueError):
        reuse.register_decision("both", "a", actions, dependencies=set())
    assert reuse.update_model_version("cost-v2", model_id="cost") == {"local", "both"}
    assert not reuse.update_model_version("cost-v2", model_id="cost")
    assert reuse.is_certified("other")
    assert reuse.update_model_version("shared-v2") == {"other", "both"}
    assert reuse.recheck({}, ()) == {"local": False, "both": False, "other": False}
    assert reuse.recheck({"both": ("a", actions)}, ()) == {
        "both": True, "local": False, "other": False,
    }


def test_factorial_changes_without_overlap_do_not_identify_an_interaction():
    x = TreatmentEvent("x", "A", "keep")
    y = TreatmentEvent("y", "A", "keep")
    x1 = replace(x, schedule="B")
    y1 = replace(y, action="switch")
    traces = {"F00": (x, y), "H10": (x1, y), "F01": (x, y1), "G11": (x1, y1)}
    losses = {"F00": 10, "H10": 8, "F01": 7, "G11": 4}
    audit = FactorialAttributionAuditor.audit
    inactive = audit(traces, None, losses)
    assert inactive.activity == {"F00": 0, "H10": 1, "F01": 1, "G11": 0}
    assert not inactive.attributable and not inactive.effects
    reordered = audit({**traces, "H10": (y, x)}, None, losses)
    assert not reordered.attributable and reordered.activity["H10"] == 0
    with pytest.raises(ValueError, match="unique recorded"):
        audit({**traces, "H10": (x, x1)}, None, losses)


@pytest.mark.parametrize("invalid", [1.01, float("nan")])
def test_complete_invalid_panel_cannot_be_replaced_with_favorable_losses(tmp_path, invalid):
    registry = GlobalRuleRegistry(tmp_path / "invalid.sqlite")
    ledger = ValidationLedger(registry, alpha_V=0.05)
    ledger.register(_design())
    ids = _receipts()
    ledger.reserve("first", ids)
    bad = _panel(ids, -1)
    bad[ids["right"][-1]] = invalid
    with pytest.raises(ValueError):
        ledger.validate("first", bad)
    restarted = ValidationLedger(registry, alpha_V=0.05)
    with pytest.raises(ValueError, match="RESERVED"):
        restarted.validate("first", _panel(ids, -1))
    assert restarted.spent == Fraction(0.05)
