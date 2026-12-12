"""Scheduled preflight of the Single fallback against frozen EC-KG.

Only three fixed policies and prescribed moments. No simulator, random task,
model fit, prior restoration or terminal verification is involved.
"""

from types import SimpleNamespace

import numpy as np


def _scheduled():
    from . import execution
    return execution._scheduled()


def _backend():
    from . import adapters
    adapters._guard()
    return adapters


def _fixture(kg, n_observed, new_mean, new_variance):
    # An observed status quo (cost 2) and its better incumbent (cost 1).
    # All constraints are deeply feasible so both gate powers saturate at 1.
    candidates = [np.array([x]) for x in (.25, .5, .75)]
    exposures = [kg.NominalTrajectoryExposure(psi=np.zeros(12), A_local=np.zeros(2),
                                               N_shared=np.zeros(3)) for _ in candidates]
    means = np.array([2., 1., new_mean])
    variances = np.array([0., 0., new_variance])
    pred = kg.JointPosteriorPrediction(
        mean_obj=means, cov_obj=np.diag(variances), std_obj=np.sqrt(variances),
        mean_con=np.full(3, -2.), cov_con=np.zeros((3, 3)), std_con=np.zeros(3),
        aleatoric_var_obj=np.full(3, 1e-4), aleatoric_var_con=np.full(3, 1e-4),
        ucb_aleatoric_var_con=np.full(3, 1e-4), r_perp_con=np.zeros(3))
    records = [kg.SufficientStatsRecord(
        x_norm=candidates[i], n_reps=2, mean_obj=float(means[i]), ssq_obj=1e-4,
        mean_con=-2., ssq_con=1e-4, violation_count=0, exposure=exposures[i])
        for i in range(n_observed)]
    view = SimpleNamespace(unique_records=records, _policy_key=kg.TemperedHierarchicalHVDModel._policy_key)
    return pred, view, candidates, exposures


def _require(ok, message):
    if not ok:
        raise RuntimeError(f"Fallback parity failed on {message}")


def _probe(a, name, observed, new_mean, variance):
    args = _fixture(a.kg, observed, new_mean, variance)
    kwargs = dict(alpha=.05, batch_reps=2, status_quo_obj=2.)
    single = a.kg.score_gate_power_vkg(args[0], common_target_screen=False, **kwargs)
    cascade = a.kg.score_eligible_cascade_kg
    raw, diag = cascade(*args, return_diagnostics=True, **kwargs)
    direct = cascade(*args, return_diagnostics=False, **kwargs)
    fallback = a._fallback(*args, **kwargs)
    for values in (single, raw, direct, fallback):
        _require(values.shape == (3,) and np.isfinite(values).all(), name)
    calls = []

    def shared():
        calls.append(True)
        return fallback

    used, trace = a.select_single(single, shared)
    trigger = bool(np.max(single) <= 1e-14)
    _require(trace["fallback"] == trigger and len(calls) == int(trigger)
             and trace["chosen_query"] == int(used.argmax())
             and np.array_equal(used, fallback if trigger else single), name)
    if observed == 0:
        _require(not diag and single.max() > 1e-14 and
                 all(np.array_equal(v, single) for v in (raw, direct, fallback)), name)
    else:
        _require(diag["chosen_query"] == int(direct.argmax()) and
                 np.all(fallback[:observed] == 0.), name)
        if name in ("zero_innovation_revisit", "all_zero"):
            _require(trigger and raw.max() <= 1e-14 and np.array_equal(direct, fallback), name)
            if name == "all_zero":
                _require(not np.any(used) and trace["chosen_query"] == 0, name)
            else:
                _require(used[2] > 0. and trace["chosen_query"] == 2, name)
        elif name == "positive_single":
            _require(not trigger and trace["chosen_query"] == 2, name)
        else:
            # With zero innovations the gain is admission only. The new cost
            # .5 beats the incumbent by .5. The unmasked tie score also includes
            # the Stage A backup bonus .02 * .08 * (status quo - new cost).
            expected = 1e-9 * (.5 + .02 * .08 * 1.5)
            _require(trigger and raw[2] > 1e-14 and np.array_equal(direct, raw)
                     and not np.array_equal(direct, fallback)
                     and np.isclose(fallback[2], expected, rtol=1e-12, atol=0.), name)
    return dict(single=single.tolist(), cascade_raw=raw.tolist(), cascade_returned=direct.tolist(),
                stage_a=fallback.tolist(), selected=used.tolist(), **trace)


def run():
    """Return a JSON-safe preflight receipt or raise on any unexercised branch."""
    owner = _scheduled()
    a = _backend()
    cases = {
        "zero_innovation_revisit": _probe(a, "zero_innovation_revisit", 2, 1.5, 0.),
        "all_zero": _probe(a, "all_zero", 3, 1.5, 0.),
        "positive": {
            "single": _probe(a, "positive_single", 2, 1.5, 1.),
            "admission": _probe(a, "positive_admission", 2, .5, 0.),
        },
        "no_eligible": _probe(a, "no_eligible", 0, 1.5, 1.),
    }
    return dict(status="complete", owner=owner, v2_or=a.c.SEALED, cases=cases,
                simulation_calls=0, fits=0, direct_scores_are_unconditional_fallback=False)


def validate_cases(cases):
    """Independently recheck the numerical witness, including the fallback cutoff."""
    if set(cases) != {"zero_innovation_revisit", "all_zero", "positive", "no_eligible"}:
        raise ValueError("Incomplete parity cases")
    if set(cases["positive"]) != {"single", "admission"}:
        raise ValueError("Incomplete positive parity cases")
    for name, observed, row in (
        ("zero_innovation_revisit", 2, cases["zero_innovation_revisit"]),
        ("all_zero", 3, cases["all_zero"]),
        ("positive_single", 2, cases["positive"]["single"]),
        ("positive_admission", 2, cases["positive"]["admission"]),
        ("no_eligible", 0, cases["no_eligible"]),
    ):
        fields = ("single", "cascade_raw", "cascade_returned", "stage_a", "selected")
        if not isinstance(row, dict) or not set(fields) <= row.keys():
            raise ValueError(f"Missing parity vectors for {name}")
        values = [np.asarray(row[field], dtype=float) for field in fields]
        if any(v.shape != (3,) or not np.isfinite(v).all() for v in values):
            raise ValueError(f"Invalid parity vector for {name}")
        single, raw, direct, fallback, selected = values
        triggered = bool(single.max() <= 1e-14)
        valid = (row.get("fallback") is triggered and
                 row.get("raw_max") == float(single.max()) and
                 row.get("raw_query") == int(single.argmax()) and
                 row.get("chosen_query") == int(selected.argmax()) and
                 np.array_equal(selected, fallback if triggered else single) and
                 np.all(fallback[:observed] == 0.))
        if name == "no_eligible":
            valid &= not triggered and all(np.array_equal(single, v) for v in (raw, direct, fallback))
        elif name in ("zero_innovation_revisit", "all_zero"):
            valid &= triggered and raw.max() <= 1e-14 and np.array_equal(direct, fallback)
            valid &= not np.any(selected) if observed == 3 else selected[2] > 0.
        elif name == "positive_single":
            valid &= not triggered and selected.argmax() == 2
        else:
            valid &= (triggered and raw[2] > 1e-14 and np.array_equal(direct, raw)
                      and not np.array_equal(direct, fallback)
                      and np.isclose(fallback[2], 5.024e-10, rtol=1e-12, atol=0.))
        if not valid:
            raise ValueError(f"Inconsistent numerical parity for {name}")
