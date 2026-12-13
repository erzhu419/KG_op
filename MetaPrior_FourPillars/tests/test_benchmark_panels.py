"""End-to-end scoring, schema and paired-report checks on independent source draws."""
import json

import numpy as np
import pytest

from metaprior_var import benchmarks as bench
from metaprior_var.shards import COUNT, encode, filename, load_shards, pack
from metaprior_var.summary import report, summarize


@pytest.fixture(scope="module")
def panels():
    # Reversal has a separate CLI smoke test. Exercise both parts of the mixed shard.
    shards = [pack(e, 0, False, bench.run_block(e, 0)) for e in bench.EXPERIMENTS[1:]]
    summary = json.loads(encode(summarize(shards)))
    cells = {encode(group["cell"]): group for group in summary["cells"]}
    assert len(cells) == sum(COUNT[e] for e in bench.EXPERIMENTS[1:])
    return {s["experiment"]: s["rows"] for s in shards}, cells, report(summary)


def test_clipping_scores_only_the_fresh_panel(monkeypatch):
    panel = np.linspace(-1, 1, bench.N_EVAL)
    truth = np.r_[panel, np.zeros(bench.MENU)]
    target = bench.Target(np.ones((3, 1)), np.ones((3, 2)), truth[:, None])
    predictions = {"A": np.r_[3 * panel, np.full(bench.MENU, 1e6)], "B": -truth}
    monkeypatch.setattr(bench, "_predict", lambda *args: (predictions, {}, {}))
    row, original = bench._evaluate(None, target, lambda X: X[:, 0], 2., ("cold", "cold"))
    np.testing.assert_array_equal(original["A"][:len(panel)], 3 * panel)
    assert row["mse"]["A"] == pytest.approx(np.mean((3 * panel - panel)**2))
    expected = np.mean((np.clip(3 * panel, -1, 1) - panel)**2)
    assert row["mse_clipped"]["A"] == pytest.approx(expected)
    assert row["mse_clipped"]["B"] == row["mse"]["B"]


@pytest.mark.parametrize("experiment", ["partial_transfer", "spectral_and_contamination"])
def test_complete_paired_tables_and_screening(experiment, panels):
    rows, cells, markdown = panels
    for row in rows[experiment]:
        cell = row["cell"]
        group = cells[encode(cell)]
        spectral = cell.get("part") == "spectral"
        methods = set(row["mse"])
        assert set(row["mse_clipped"]) == methods
        if spectral:
            assert methods == {"raw_oak", "raw_oak_depnorm", "dct_flat", "dct_decay",
                               "dct_permuted", "DCT8", "FPCA8"}
            candidates = ("dct_decay", "raw_oak_depnorm")
        else:
            assert {"Signed1SlopeGamma", "Signed2SlopeGamma", "Signed1SlopeGammaReg",
                    "Signed2SlopeGammaReg", "Isotropic_Gamma"} <= methods
            candidates = ("GammaEB", "Protected")
            for part, limit in (("main", 6), ("pair", 8)):
                ranks = row["screen_ranks"][part]
                assert row["screen_recall"][part] == sum(x <= limit for x in ranks) / len(ranks)
                assert group["screen_recall"][part] == row["screen_recall"][part]
                assert group["screen_ranks"][part] == ranks
        for method in methods:
            assert row["mse_clipped"][method] <= row["mse"][method] + 1e-14
        for metric in ("mse", "mse_clipped"):
            for method in candidates:
                diffs = group["paired_" + metric][method]
                assert set(diffs) == methods - {method}
                for ref, diff in diffs.items():
                    assert diff["mean"] == pytest.approx(row[metric][method] - row[metric][ref])
                    assert f"| {metric} | {method} | {group['r' + metric][method]:.4g} | {ref} |" in markdown


def test_reported_random_sign_recall_and_shift_use_true_target_terms(panels):
    rows = panels[0]["partial_transfer"]
    random_sign = [r for r in rows if r["cell"]["regime"] == "main_signed_pair_support_random_sign"]
    assert len(random_sign) == 4
    for row in random_sign:
        assert row["screen_recall"] == {"main": 2 / 3, "pair": 2 / 3}
        assert row["screen_ranks"] == {"main": [1, 13, 6], "pair": [1, 66, 8]}
    shifted = [r for r in rows if r["cell"]["regime"] == "support_shift_matched_var"]
    assert all(row["screen_recall"]["pair"] == 0 for row in shifted)


def test_every_regret_comparator_uses_all_three_means(panels):
    rows, cells, markdown = panels
    for row in rows["spectral_and_contamination"]:
        if row["cell"]["part"] == "spectral":
            continue
        group = cells[encode(row["cell"])]
        assert set(group["regret"]) == {"fitted_full_d", "fitted_known_support", "oracle"}
        for key, data in group["regret"].items():
            assert data["mean"] == {m: row["regret"][m][key] for m in row["mse"]}
            for method in ("GammaEB", "Protected"):
                assert set(data["paired"][method]) == set(row["mse"]) - {method}
                assert f"| {key} | {method} |" in markdown


def test_allocation_dual_panels_and_paired_contrasts(panels):
    rows, cells, markdown = panels
    allocation = rows["allocation_sqrt2b"]
    methods = {"GammaEB", "TargetOnlyOAK", "DecodedGamma", "DecodedLog"}
    sections = {s.partition(" (")[0]: s for s in markdown.split("\n### ")
                if s.startswith("allocation_sqrt2b ")}
    assert len(allocation) == len(sections) == 85
    improved = set()
    for row in allocation:
        group = cells[encode(row["cell"])]
        label = ", ".join(f"{k}={v}" for k, v in group["cell"].items())
        table = sections[f"allocation_sqrt2b {label}"]
        assert set(row["mse"]) == set(row["mse_clipped"]) == methods
        for method in methods:
            raw, clipped = row["mse"][method], row["mse_clipped"][method]
            assert clipped <= raw + 1e-12
            if clipped < raw - 1e-12:
                improved.add(method)
        for metric in ("mse", "mse_clipped"):
            scores, paired = group["r" + metric], group["paired_" + metric]
            assert set(scores) == set(paired) == methods
            for method in methods:
                assert scores[method] == pytest.approx(np.sqrt(row[metric][method]))
                assert set(paired[method]) == methods - {method}
                for ref, diff in paired[method].items():
                    delta = row[metric][method] - row[metric][ref]
                    assert diff["mean"] == pytest.approx(delta)
                    assert (f"| {metric} | {method} | {scores[method]:.4g} | {ref} | "
                            f"{scores[ref]:.4g} | {delta:.4g} ") in table
    assert improved == methods


@pytest.mark.parametrize("index, side", [(0, 0), (1, 1), (4, -1)], ids=["inside", "above", "below"])
def test_decoded_log_unclipped_and_theorem_estimator(panels, index, side):
    row = panels[0]["allocation_sqrt2b"][index]
    assert row["theorem1"]["recovered"]
    b = row["cell"]["b"]
    source, design, noise, *_ = bench._streams("allocation_sqrt2b", 0, index)
    pair = source.choice(60, size=2, replace=False)
    phi = bench.cube(design, 16, 60)[:, pair].prod(axis=1)
    y = bench.sample_variance(bench._raw(noise, b * phi, 2))
    beta = np.mean(phi * bench.corrected_log_variance(y, 2)[0])
    clipped = np.clip(beta, -b, b)
    assert np.sign(beta - clipped) == side
    # On the recovered Walsh term, squared prediction error equals coefficient error squared.
    assert row["mse"]["DecodedLog"] == pytest.approx((beta - b)**2)
    assert row["mse_clipped"]["DecodedLog"] == pytest.approx((clipped - b)**2)


def test_allocation_grids_and_optimum_labels(panels):
    rows, cells, markdown = panels
    allocation = rows["allocation_sqrt2b"]
    for B in (32, 64, 128):
        grid = [r["cell"] for r in allocation if r["cell"]["B"] == B]
        assert {c["r_s"] for c in grid} == {2, 4, 8, 16, 32}
        assert all(c["n_s"] * c["r_s"] == B for c in grid)
        for law in ("signed", "random_sign"):
            amplitudes = {c["b"] for c in grid if c["polarity"] == law}
            assert .25 in amplitudes
            if B < 128:
                assert .45 in amplitudes and any(.25 < b < .45 for b in amplitudes)
    for row in allocation:
        cell = row["cell"]
        result = cells[encode(cell)]
        info = result["theorem1"]
        assert info["analytic_ok"] and "r_star" not in info
        assert ("r_star_weak_random_sign" in info) == (cell["polarity"] == "random_sign")
        if cell["b"] == .1:
            assert 0 < info["error_lower"] < 1
        if cell["n_s"] == 1:
            assert row["mse"]["TargetOnlyOAK"] == row["mse"]["GammaEB"]
    assert "r_star_weak_random_sign=15.508" in markdown
    assert all("r_star" not in line for line in markdown.splitlines() if line.startswith("- T1 signed"))
    assert "supplemental affinity=" in markdown


def test_mixed_modes_rejected_even_across_distinct_blocks(panels, tmp_path):
    experiment = "partial_transfer"
    rows = panels[0][experiment]
    for block, smoke, panel in [(0, False, rows), (1, True, rows[:1])]:
        path = tmp_path / filename(experiment, block, smoke)
        path.write_text(encode(pack(experiment, block, smoke, panel)))
    with pytest.raises(ValueError, match="mixed smoke and full"):
        list(load_shards(tmp_path))
