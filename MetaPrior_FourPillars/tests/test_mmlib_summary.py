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
             preprocessing_seconds=1.2, warmup_calls=4096, primary_ms=[99.5]*9) for r in rows])
    lock = dict(penalties=penalties, tuning=tuning, timing=timing, timing_cap_ms=cap,
                lock_digest=dev_gate.lock_digest(penalties, tuning, timing, cap))
    budgets, regimes, depths, names = summary["_design"](False, "full_45cell")
    archive = dict(feasible_rectangles=1, estimable_rectangles=1, common_to_all=0,
                   reversing_rectangles=0, reversing_all=0, source_ranks=[1]*12)
    base = dict(provenance, **lock, seed=7, smoke=False, mode="full_45cell", n_pool=2048,
                n_menu=64, menu=list(range(64)), D=33, truth_size=4096, truth_panel_size=4096,
                truth_rows=list(range(64)), oracle_namespace="oracle_selection_panel",
                oracle_selection_panel_size=4096, preprocessing_seconds=.25,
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
                policies["TimedRace"].update(elapsed_seconds=.101, finalists_seconds=.049,
                                              result_seconds=.099)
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
    assert sum(result["timing"]["ran_first"].values()) == 1350
    assert result["delayed_menu"]["by_budget"]["256"]["budget"] == 1024
    text = summary["render"](result)
    assert "0.2840" in text and "0.4466" in text and "25 independent DAG" in text
    assert "dev_penalty_tune" in text and "1,612,800" in text
    assert "quantile misspecification" in result["es_penalty_objective"]
    assert "pseudo-response" in text and "population CVaR squared error" in text
    assert "empirical dev-grid crossing" in text and "Delayed-menu comparison" in text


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
