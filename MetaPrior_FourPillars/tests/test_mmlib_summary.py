"""Synthetic development-only tests for the complete summary and its failure paths."""
import os
import runpy
import sys

import numpy as np
import pytest

from metaprior_mmlib import categorical_transfer, controls, dev_gate
from metaprior_mmlib.manifest import ROOT, dev_templates


@pytest.fixture
def summary(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.setenv(name, os.environ.get(name, "1"))
    return runpy.run_path(str(ROOT / "scripts/summarize_mmlib_dev.py"))


@pytest.fixture
def full(summary, monkeypatch):
    """Construct all 150 pinned identities without simulation or confirmation outcomes."""
    rows = dev_templates()
    provenance = dict(producer="digest", mmlib_source_digest="digest", git_dirty=False,
                      git_commit="a"*40, numpy_version="numpy", scipy_version="scipy",
                      scheduler_backend="c_compiled", cpu_identifier="CPU", compiler_version="gcc")
    monkeypatch.setattr(dev_gate, "producer_provenance", lambda: provenance)
    losses = dict(mean=[1]*4, quantile=[1]*4, es=[[1]*4]*4)
    penalties, tuning = dev_gate.tuning_lock([
        dict(r, namespace="dev_penalty_tune", smoke=False, calls=3584*3, losses=losses)
        for r in rows])
    cap, timing = dev_gate.timing_lock([
        dict(r, namespace="dev_timing_calibration", smoke=False, calls=4096*9,
             preprocessing_seconds=1.2, common_preprocessing_ms=1200.,
             primary_specific_setup_ms=[30.]*9, warmup_calls=4096, primary_ms=[99.5]*9)
        for r in rows])
    lock = dict(penalties=penalties, tuning=tuning, timing=timing, timing_cap_ms=cap,
                lock_digest=dev_gate.lock_digest(penalties, tuning, timing, cap))
    budgets, regimes, depths, names = summary["_design"](False, "full_45cell")
    archive = dict(feasible_rectangles=1, estimable_rectangles=1, common_to_all=0,
                   reversing_rectangles=0, reversing_all=0, source_ranks=[1]*12)
    base = dict(provenance, **lock, seed=7, smoke=False, mode="full_45cell", n_pool=2048,
                n_menu=64, menu=list(range(64)), D=33, truth_size=4096, truth_panel_size=4096,
                truth_rows=list(range(64)), oracle_namespace="oracle_selection_panel",
                oracle_selection_panel_size=4096, preprocessing_seconds=.25, common_preprocessing_ms=250.,
                aliasing=dict(max_canonical_correlation=0.9),
                archives={f"{b}_{s}": archive for b in budgets for s in depths})
    shards = []
    for row in rows:
        cells = []
        for b in budgets:
            calls = dict(NominalSchedule=0, PrecedenceCP=0, OracleMomentDiagnostic=0,
                         IncrementalCold=4096-12*b)
            calls[categorical_transfer.COLD] = 4096-12*b
            for h in controls.HORIZONS:
                calls[f"Race_H{h}"] = controls.amortized_budget(b, h) // 8 * 8
            for r in regimes:
                delta = -.04 + row["class_id"] / 100_000
                policies = {}
                for name in names:
                    same = name in ("Primary", categorical_transfer.PRIMARY, "TimedPrimary",
                                    f"Depth_{dev_gate.INVARIANT[b]}_4")
                    if name == "KnownScale":
                        same = dev_gate.INVARIANT[b] == dev_gate.KNOWN[b]
                    effect = 0. if same else delta
                    cost = calls.get(name, 4096)
                    policies[name] = dict(choice=int(not same), calls=cost, paid_calls=cost,
                                          fallback=False, elapsed_seconds=.05,
                                          conservative=effect, ordinary=effect, cvar=1-effect,
                                          score=1, congestion=0.)
                # The final batch was late, but a valid earlier race result was retained.
                policies["TimedPrimary"].update(cap_ms=cap, elapsed_ms=50., valid_elapsed_ms=50.,
                                                primary_specific_setup_ms=20.)
                policies["TimedRace"].update(elapsed_seconds=.101, finalists_seconds=.049,
                                              result_seconds=.099, cap_ms=cap, elapsed_ms=101.,
                                              valid_elapsed_ms=99.)
                cells.append(dict(bs=b, regime=r, policies=policies, wall_cap_ms=cap,
                                  timed_order=dev_gate.timed_order(row["sha256"], 7, r, b),
                                  share_contrasts={str(k): dict(conservative=0., ordinary=0.)
                                                   for k in budgets if k != b}))
        shards.append(dict(row, **base, decisions=cells))
    return shards


def test_full_gate_and_report(full, summary):
    result = summary["summarize"](full)
    assert result["joint_gate_eligible"] and not result["ineligibility_reasons"]
    assert result["joint_gate_passed"]
    assert result["confirmation_release_ready"] is True
    assert result["power_adequate_78class"] is result["power_adequate_25comp"] is True
    assert result["power_adequate"] is True
    assert not result["fast_gate_diagnostic_only"] and not result["gate_7_incomplete"]
    assert result["power"]["effective_n"] == 78
    assert result["power"]["cluster"]["effective_n"] == 25
    assert result["power"]["cluster"]["standardized_80"] > result["power"]["standardized_80"]
    for gate in result["gates"]:
        cluster = gate["cluster_uncertainty"]
        assert cluster["n_components"] == 8 and cluster["bootstrap_se"] > 0
        assert cluster["mean"] == pytest.approx(gate["class"]["conservative"]["mean"])
        assert gate["cluster_power"]["sigma"] >= gate["power"]["sigma"]
    assert result["timing"]["fallbacks"] == dict(TimedPrimary=0, TimedRace=0)
    assert result["timing"]["timing_cap_ms"] == 100
    assert result["timing"]["common_preprocessing_ms"] == 250.
    assert result["timing"]["primary_specific_setup_ms"] == 20.
    assert result["timing"]["calibration"]["primary_specific_setup_ms"] == [30.]*1350
    assert sum(result["timing"]["ran_first"].values()) == 1350
    assert result["delayed_menu"]["by_budget"]["256"]["budget"] == 1024
    text = summary["render"](result)
    assert "confirmation release check passed" in text and "Power adequate for 25 DAG" in text
    assert "0.2840" in text and "0.4466" in text and "25 independent DAG" in text
    assert "dev_penalty_tune" in text and "1,612,800" in text
    assert "quantile misspecification" in result["es_penalty_objective"]
    assert "pseudo-response" in text and "population CVaR squared error" in text
    assert "empirical dev-grid crossing" in text and "Delayed-menu comparison" in text


@pytest.mark.parametrize("defect, reason", [
    ("all_dirty", "git_dirty must be False"),
    ("early_primary", "TimedPrimary premature fallback"),
    ("same_timed_choice", "TimedRace vs TimedPrimary identical choices"),
])
def test_auditor_defects_individually_block_joint_gate(full, summary, defect, reason):
    if defect == "all_dirty":
        dev_gate.producer_provenance()["git_dirty"] = True  # matching dirty checkout
        for shard in full:
            shard["git_dirty"] = True
    elif defect == "early_primary":
        policies = full[-1]["decisions"][-1]["policies"]
        nominal = policies["NominalSchedule"]
        policies["TimedPrimary"].update(choice=nominal["choice"], calls=1, paid_calls=1,
                                        fallback=True, valid_elapsed_ms=None,
                                        conservative=nominal["conservative"], ordinary=nominal["ordinary"])
        policies["TimedRace"].update(conservative=0., ordinary=0.)
    else:
        for shard in full:
            for decision in shard["decisions"]:
                policies = decision["policies"]
                policies["TimedRace"]["choice"] = policies["TimedPrimary"]["choice"]
    result = summary["summarize"](full)
    assert result["joint_gate_eligible"] is result["joint_gate_passed"] is False
    assert result["confirmation_release_ready"] is False
    assert any(reason in msg for msg in result["ineligibility_reasons"])


def test_timed_deadlines_and_identical_untimed_contrasts(full, summary):
    cells = [row["decisions"][0] for row in full]
    # The first stage can exhaust its own deadline with no complete round.
    race = cells[0]["policies"]["TimedRace"]
    race.update(fallback=True, calls=64, paid_calls=64, result_seconds=None, finalists_seconds=None,
                elapsed_seconds=.051, elapsed_ms=51., valid_elapsed_ms=None,
                fallback_reason="no_complete_first_round")
    primary = cells[1]["policies"]["TimedPrimary"]
    primary.update(fallback=True, choice=1, calls=0, paid_calls=0, elapsed_seconds=.1,
                   elapsed_ms=100., primary_specific_setup_ms=100., valid_elapsed_ms=None)
    cells[1]["policies"]["TimedRace"].update(conservative=0., ordinary=0.)
    cells[2]["policies"]["Primary"].update(conservative=1e-12, ordinary=-1e-12)
    # Wall-time race may legally exceed 4,096 calls before hitting its cap fallback.
    cells[11]["policies"]["TimedRace"].update(
        fallback=True, choice=1, calls=6344, paid_calls=6344,
        elapsed_seconds=.1015, elapsed_ms=101.5, valid_elapsed_ms=None,
        finalists_seconds=.0495, result_seconds=None, conservative=0., ordinary=0.)
    cells[11]["policies"]["TimedPrimary"].update(choice=1)
    assert summary["validate_full_gate_eligibility"](full)["joint_gate_eligible"]

    race.update(elapsed_seconds=.049, elapsed_ms=49.)
    primary.update(calls=1, paid_calls=1)
    cells[2]["policies"]["Primary"]["ordinary"] = -1.01e-12
    cells[3]["policies"]["DirectSAA"].update(choice=0, ordinary=0.)
    cells[4]["share_contrasts"]["128"]["ordinary"] = .1
    cells[5]["policies"]["TimedPrimary"].update(cap_ms=101)
    cells[6]["policies"]["TimedRace"].update(cap_ms=101)
    cells[7]["policies"]["TimedRace"].update(valid_elapsed_ms=100., result_seconds=.100,
                                             elapsed_ms=100., elapsed_seconds=.100)
    cells[8]["policies"]["TimedRace"].update(fallback=True, calls=-8, paid_calls=-8,
                                            valid_elapsed_ms=None, result_seconds=None)
    cells[9]["policies"]["TimedPrimary"].update(fallback=True, valid_elapsed_ms=None,
                                               elapsed_ms=101., elapsed_seconds=.101)
    cells[10]["policies"]["TimedPrimary"].update(calls=3584, paid_calls=3584)
    cells[12]["policies"]["TimedPrimary"].update(elapsed_ms=100., elapsed_seconds=.100,
                                                 valid_elapsed_ms=100.)
    result = summary["validate_full_gate_eligibility"](full)
    assert result["joint_gate_eligible"] is False
    reasons = " ".join(result["ineligibility_reasons"])
    for reason in ("TimedRace premature fallback", "TimedPrimary unreachable fallback",
                   "Primary vs Primary identical choices (0) require zero ordinary",
                   "DirectSAA vs Primary identical choices (0) require zero conservative",
                   "share_contrasts vs B_s=128 identical choices (0) require zero ordinary",
                   "TimedPrimary cap_ms", "TimedRace cap_ms", "TimedRace invalid or late valid_elapsed_ms",
                   "TimedPrimary invalid or late valid_elapsed_ms",
                   "TimedRace fallback requires nonnegative", "TimedPrimary fallback must select",
                   "TimedPrimary invalid primary call count", "TimedPrimary setup exhausted"):
        assert reason in reasons


@pytest.mark.parametrize("spread, class_adequate", [(.025, True), (.060, False)])
def test_release_uses_planning_power_and_reports_cluster_sensitivity(full, summary, spread,
                                                                    class_adequate):
    # Strong development means still pass all upper limits. Only dispersion
    # changes the projected power at the fixed .010 planning alternative.
    classes = sorted({s["class_id"] for s in full})
    for shard in full:
        effect = -.1 + (spread if classes.index(shard["class_id"]) % 2 else -spread)
        for decision in shard["decisions"]:
            decision["policies"]["DirectSAA"].update(conservative=effect, ordinary=effect)
    result = summary["summarize"](full)
    assert result["joint_gate_eligible"] is result["joint_gate_passed"] is True
    assert result["power"]["joint_lower_at_dev_mean"] >= .80
    assert (result["power"]["joint_lower_at_alternative"] >= .80) is class_adequate
    assert result["power"]["cluster"]["joint_lower_at_alternative"] < .80
    assert result["power_adequate_78class"] is class_adequate
    assert result["power_adequate_25comp"] is result["power_adequate"] is False
    assert result["confirmation_release_ready"] is class_adequate


def test_all_shards_checked_before_clearance(full, summary):
    # Distinct defects on different shards must all be reported in one pass.
    full[0]["timing"]["primary_ms"][-100:] = [150.]*100
    full[1]["timing_cap_ms"] = 0
    full[2]["decisions"][0]["timed_order"].reverse()
    full[3]["decisions"][0]["policies"]["TimedPrimary"]["elapsed_seconds"] = .101
    full[4]["decisions"][0]["policies"]["TimedRace"].update(calls=73, paid_calls=73)
    full[5]["decisions"][0]["policies"]["DirectSAA"].update(calls=1, paid_calls=1)
    full[6]["decisions"][0]["policies"].pop("Depth_8_8")
    full[7]["mode"] = "fast_gate"
    full[8]["D"] = 0
    full[9]["scheduler_backend"] = "python_fallback"
    full[10]["git_commit"] = "stale"
    full[11]["n_pool"] = 64
    full[12]["truth_panel_size"] = 1
    full[13]["oracle_namespace"] = "truth"
    full[14]["compiler_version"] = "other"
    full[15]["cpu_identifier"] = "other"
    full[16]["n_menu"] = 1
    full[17]["numpy_version"] = "stale"
    full[18]["scipy_version"] = "stale"
    full[19]["mmlib_source_digest"] = "stale"
    full[20]["git_dirty"] = True
    full[21]["decisions"][0]["policies"]["TimedRace"]["result_seconds"] = .101
    full[22]["decisions"][0]["policies"]["TimedRace"]["finalists_seconds"] = .050
    full[-1] = full[-2]
    result = summary["summarize"](full)
    assert not result["joint_gate_eligible"] and not result["joint_gate_passed"]
    assert not result["power_adequate"] and not result["confirmation_release_ready"]
    assert not result["power_adequate_78class"] and not result["power_adequate_25comp"]
    assert result["gate_7_incomplete"] and result["fast_gate_diagnostic_only"]
    assert result["family"] == dict(all_points=False, all_uppers=False)
    reasons = " ".join(result["ineligibility_reasons"])
    for reason in ("calibration p95", "lock_digest", "timing_cap_ms", "timed_order",
                   "TimedPrimary", "TimedRace", "DirectSAA", "Depth_8_8", "D > 0",
                   "fast_gate_diagnostic_only", "duplicate", "n_pool", "truth_panel_size",
                   "n_menu", "result_seconds", "finalists_seconds", "oracle_namespace",
                   *summary["PROVENANCE"]):
        assert reason in reasons


def test_bootstrap_preserves_sampled_class_weights(summary):
    # Check each random replicate against explicit repetition of the sampled classes.
    classes = [[0., 0., 0., 0.], [.6], [.9]]
    aggregate = dict(component=dict(conservative=dict(values={"a": 0., "b": .6, "c": .9})),
                     component_class_counts={"a": 4, "b": 1, "c": 1})
    result = summary["_cluster_uncertainty"](aggregate)
    draws = np.random.default_rng(419).integers(3, size=(summary["BOOTSTRAPS"], 3))
    means = [np.mean([x for g in draw for x in classes[g]]) for draw in draws]
    assert result["mean"] == pytest.approx(.25)
    assert result["bootstrap_upper_95"] == pytest.approx(np.quantile(means, .95))
    assert result["bootstrap_se"] == pytest.approx(np.std(means, ddof=1))
