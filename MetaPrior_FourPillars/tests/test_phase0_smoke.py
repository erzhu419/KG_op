"""One paired smoke block plus deterministic checks using hand-constructed losses."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pytest
from scipy.stats import t

from metaprior_var.benchmarks import (
    EXPERIMENTS, MENU, N_EVAL, Target, _var_regret,
)
from metaprior_var.shards import COUNT, completed, encode, filename, pack
from metaprior_var.summary import interval, report, summarize
from metaprior_var.theory import theorem1

ROOT = Path(__file__).resolve().parents[1]


def test_smoke_and_summary():
    with TemporaryDirectory(dir=ROOT / "tests") as directory:
        start = perf_counter()
        out = Path(directory)
        cli = [sys.executable, str(ROOT / "scripts/run_phase0_pilot.py"), "--smoke", "--out-dir", directory]
        subprocess.run(cli, check=True, timeout=15)
        path, = out.glob("phase0_*.json")
        assert completed(path)
        shard = json.loads(path.read_text())
        assert shard["n_eval"] == 256 and shard["smoke"] and len(shard["rows"]) == 2
        plus, minus = shard["rows"]
        assert plus["archive_hash"] == minus["archive_hash"]
        assert {"JointRaw", "GammaEB", "Signed2SlopeGamma", "GlobalWarmCold", "Protected",
                "SKIMFA_Gamma", "LogVarGaussian_OAK", "BlockOracle"} <= set(plus["mse"])
        subprocess.run([sys.executable, str(ROOT / "scripts/summarize_phase0.py"),
                        "--out-dir", directory], check=True, timeout=15)
        summary = json.loads((out / "phase0_summary.json").read_text())
        elapsed = perf_counter() - start
        assert elapsed < 15
        assert "Theorem diagnostics" in (out / "phase0_report.md").read_text()
        json.dumps([summary, shard], allow_nan=False)
        assert summary["shards"] == 1 and len(summary["theorem2"]) == 1
        assert summary["theorem2"][0]["contrast"]["error"] == pytest.approx(0.13941, abs=5e-6)
        for cell in summary["cells"]:
            assert cell["theorem3"]["Protected"]["analytic_ok"]
            assert cell["paired_mse"]["GammaEB"]["Signed2SlopeGamma"]["ucb95"] is None
        print(f"Paired smoke and summary {elapsed:.3f}s, {len(plus['mse'])} methods, "
              f"archive {plus['archive_hash']}, max gaps {summary['max_quadrature_error']}")
        # Check the runner's actual resume predicate without repeating the smoke fit.
        path.write_text(path.read_text()[:-20])
        assert not completed(path)


def test_expected_grid_and_shard_validation():
    assert list(COUNT.values()) == [24, 16, 40, 18]
    with TemporaryDirectory(dir=ROOT / "tests") as directory:
        path = Path(directory) / filename(EXPERIMENTS[0], 0, False)
        path.write_text(encode(pack(EXPERIMENTS[0], 0, False, [])))
        assert not completed(path)
        assert not completed(path.with_name("absent.json"))


def test_inference_uses_paired_block_losses():
    x = np.array([1., 3., 5.])
    checks = interval(x)
    np.testing.assert_allclose(checks["ci95"], 3 + t.ppf([.025, .975], 2) * 2 / np.sqrt(3))
    assert checks["ucb95"] == pytest.approx(3 + t.ppf(.95, 2) * 2 / np.sqrt(3))
    records = []
    for i, v in enumerate(x):
        row = dict(cell={"n_s": 1, "r_s": 32, "polarity": "random_sign", "b": .25, "B": 32},
                   mse={"GammaEB": 2 * v, "TargetOnlyOAK": v},
                   theorem1=dict(**theorem1(1, 32, .25, 0), recovered=0, statistic_recovered=0, screened=0))
        records.append(pack(EXPERIMENTS[2], i, True, [row]))
    summary = summarize(records, margin=0.2)
    cell, = summary["cells"]
    diff = cell["paired_mse"]["GammaEB"]["TargetOnlyOAK"]
    assert diff["mean"] == 3 and diff["ci95"] == checks["ci95"]
    assert diff["harm_ucb95"] == pytest.approx(0.8 * checks["ucb95"])
    assert "J=0" in report(summary)
    assert cell["theorem1"]["compatible"]
    with pytest.raises(ValueError, match="duplicate"):
        summarize(records * 2)


def test_fixed_menu_regret_and_oracle_mean():
    X = np.ones((3, 2))
    test = np.ones((N_EVAL + MENU, 2))
    target = Target(X, np.zeros((3, 2)), test)
    g = np.r_[-.7, np.full(MENU - 1, .7)]
    f = np.zeros(MENU)
    f[0] = .1
    estimates = {"correct": np.r_[np.zeros(N_EVAL), g], "reversed": np.r_[np.zeros(N_EVAL), -g]}
    costs = _var_regret(estimates, target, g, f)
    assert costs["correct"] == dict(fitted=0., oracle=0.)
    for value in costs["reversed"].values():
        assert value == pytest.approx(2 * 1.64485 * np.sinh(.35) - .1)
