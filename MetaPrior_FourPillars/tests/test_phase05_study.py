"""Study boundary, paired inference and publication checks. No confirmation draws."""
from copy import deepcopy
from dataclasses import fields
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.fft import dct
from scipy.stats import t

from metaprior_var import benchmarks as bench
from metaprior_var import phase05 as study
from metaprior_var import phase05_summary as stats
from metaprior_var import shards
from metaprior_var.archive import fit_source_archive

ROOT = Path(__file__).resolve().parents[1]
A, B, C, D = study.EXPERIMENTS


def test_frozen_design_and_provenance():
    assert shards.VERSION == 2 and study.PHASE05_VERSION == 3
    assert study.COUNT == {A: 40, B: 40, C: 24, D: 2}
    assert study.ARCHIVE_BUDGETS == tuple((b, b // r, r) for b in (64, 128) for r in (2, 4, 8, 16, 32))
    assert study.STRONG_ARM_B == dict(B=128, n_s=16, r_s=8, b=.4)
    assert study.HIGH_RECALL_THRESHOLD == .8
    for exp, count in study.COUNT.items():
        grid = study.cells(exp)
        assert len({shards.encode(c) for c in grid}) == count
        assert all(c in grid for c in study.cells(exp, True))
        assert all(c["n_s"] * c["r_s"] == c["B"] for c in grid if "B" in c)
    assert [len(m) for m in (study.METHODS_A, study.METHODS_B, study.METHODS_C, study.METHODS_D)] == [
        9, 26, 29, 9]
    for methods in study.METHODS_B, study.METHODS_C:
        assert {"Signed2SlopeGamma", "Signed2SlopeGammaReg", "UnconditionalPool_Skew",
                "FullQ_3State_Cal_Skew", "DiagQ_3State_Fixed_Skew"} <= set(methods)
    assert len([c for c in study.cells(C) if "regime" in c]) == 8
    producer = shards.code_provenance()
    for field in producer:
        change = not producer[field] if field == "git_dirty" else "changed"
        other = dict(producer, **{field: change})
        assert shards.producer_fingerprint(producer) != shards.producer_fingerprint(other)
        assert study.phase05_config_fingerprint(A, True, producer) != study.phase05_config_fingerprint(
            A, True, other)


def test_source_digest_and_frozen_cluster_manifest(monkeypatch, tmp_path):
    names = ("scripts/run_phase05_study.py", "scripts/summarize_phase05.py",
             "src/metaprior_var/nested/module.py", "src/metaprior_var/shards.py")
    digest = sha256()
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"pass\n")
        digest.update(name.encode() + b"\0pass\n\0")
    monkeypatch.setattr(shards, "__file__", str(path))
    assert shards.source_digest() == digest.hexdigest()
    manifest = path.with_name("PRODUCER_MANIFEST.json")
    manifest.write_text(json.dumps(dict(git_commit="be783e36", git_dirty=False,
                                        source_digest=digest.hexdigest(), numpy_version="wrong")))
    frozen = shards.code_provenance()
    assert frozen["git_commit"] == "be783e36" and frozen["git_dirty"] is False
    assert frozen["numpy_version"] == np.__version__
    for name in names:
        (tmp_path / name).write_bytes(b"changed")
        with pytest.raises(ValueError, match="^stale PRODUCER_MANIFEST.json$"):
            shards.code_provenance()
        (tmp_path / name).write_bytes(b"pass\n")


@pytest.mark.parametrize("start,flags,error", [
    (32, ["--smoke"], "reserved"), (63, ["--smoke", "--allow-dev-blocks"], "reserved"),
    (0, [], "--allow-dev-blocks"), (31, ["--block-count", "2"], "--allow-dev-blocks"),
])
def test_cli_protects_confirmation_and_requires_explicit_development(tmp_path, start, flags, error):
    out = tmp_path / "study"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_phase05_study.py"),
                             "--block-start", str(start), "--out-dir", str(out), *flags],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 2 and error in result.stderr.split("error:")[-1]
    assert not out.exists()


def test_cluster_provenance_without_git(monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError("no git on this node")

    monkeypatch.setattr(subprocess, "check_output", unavailable)
    producer = shards.code_provenance()
    assert producer["git_commit"] == "unknown" and producer["git_dirty"] is None
    assert producer["source_digest"] == shards.source_digest()
    assert len(producer["source_digest"]) == 64
    assert producer["numpy_version"] == np.__version__


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    out = tmp_path_factory.mktemp("phase05")
    for name in ("run_phase05_study", "summarize_phase05"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / f"{name}.py"),
                        "--smoke", "--out-dir", str(out)], check=True, timeout=20)
    return out, {s["experiment"]: s for s in study.load_shards(out)}


def test_phase05_end_to_end_and_coupling(smoke):
    out, data = smoke
    summary = json.loads((out / "phase05_summary.json").read_text())
    report = (out / "phase05_report.md").read_text()
    assert summary["shards"] == len(data) == 4
    assert len(summary["cells"]) == sum(len(study.cells(e, True)) for e in data)
    assert "P0-09 materiality gate" in report and "NO DECISION" in report
    gate = summary["materiality"]
    assert len(gate["contrasts"]) == 21
    assert gate["delta_op"] == gate["adverse_tol"] == .025
    assert gate["passed"] is None and not gate["eligible"]
    assert all(row["ucb95"] is None for row in gate["contrasts"])
    assert summary["source_digest"] == shards.source_digest()
    for exp, shard in data.items():
        producer = shard["provenance"]
        assert shard["version"] == 3 and shard["smoke"] and shard["block"] == 0
        assert producer["source_digest"] == summary["source_digest"]
        assert producer["solver_version"] == "newton2d_v1_skew_v1"
        assert producer.keys() == shards.code_provenance().keys()
        assert shard["config_fingerprint"] == study.phase05_config_fingerprint(exp, True)
        assert not any(out.glob(".*.lock"))
    assert len({r["target_hash"] for r in data[A]["rows"]}) == 1
    for scale in study.SCALES:
        first, second = [r for r in data[A]["rows"] if r["cell"]["scale_regime"] == scale]
        assert first["target_hash"] == second["target_hash"]
        assert first["archive_hash"] != second["archive_hash"]
        assert first["mse"]["TargetOnlyOAK_Skew"] == second["mse"]["TargetOnlyOAK_Skew"]
        assert first["rmse"]["FixedZeroBaseline"] == first["cell"]["b"]
    x, y = data[B]["rows"]
    assert x["archive_hash"] == y["archive_hash"] and x["target_hash"] != y["target_hash"]
    arm = summary["experiments"][B]["strong_arm"]
    assert arm["pair_recall"]["mean"] == x["screen_recall"]["pair"]
    assert arm["high_recall"] == (arm["pair_recall"]["mean"] >= .8)
    assert "0.80 threshold" in report
    for exp in B, C:
        scores = summary["experiments"][exp]
        assert len(stats.LADDER) == 7
        for m, ref in stats.LADDER:
            assert f"| {m} | {ref} |" in report
            for metric in scores["mse"], scores["mse_clipped"], scores["regret"][stats.ENDPOINT]:
                assert metric["paired"][m][ref]["mean"] == pytest.approx(
                    metric["mean"][m] - metric["mean"][ref])
    for row in data[B]["rows"] + data[C]["rows"]:
        for method, mse in row["mse"].items():
            assert row["level_bias"][method]**2 + row["spatial_mse"][method] == pytest.approx(mse)
            assert row["mse_clipped"][method] <= mse + 1e-12
            assert "fitted_full_d" in row["regret"][method]
        for diag in row["protected"].values():
            assert diag["max_curvature"] < 0 and diag["max_mgf"] <= 1 + 1e-12
    for row in data[B]["rows"]:
        b = row["cell"]["b"]
        assert row["pair_subspace_mse"]["FixedZeroBaseline"] == pytest.approx(3 * b**2)
        assert row["rank1_lower_bound"] == pytest.approx(2 * b**2)
        assert row["pair_subspace_mse"]["DiagQ_4State_CenteredSkew"] == pytest.approx(
            row["pair_subspace_mse"]["DiagQ_4State_Skew"])
    assert {row["cell"]["part"] for row in data[C]["rows"]} == {"partial_transfer", "contamination"}
    assert all(set(costs) == set(bench.MEAN_MODELS)
               for row in data[C]["rows"] for costs in row["regret"].values())


def test_reject_damaged_stale_or_overlapping_inputs(smoke, tmp_path):
    _, data = smoke
    duplicate = data[A]
    with pytest.raises(ValueError, match="duplicate"):
        stats.summarize([duplicate, duplicate])
    relabeled = study.pack(A, 1, True, duplicate["rows"], duplicate["provenance"])
    with pytest.raises(ValueError, match="overlapping data"):
        stats.summarize([duplicate, relabeled])
    for sub in ("one", "two"):
        directory = tmp_path / sub
        directory.mkdir()
        path = directory / study.filename(A, 0, True)
        path.write_text(shards.encode(duplicate))
    with pytest.raises(ValueError, match="duplicate"):
        list(study.load_shards(tmp_path))
    bad = deepcopy(duplicate)
    bad["rows"][0]["mse"]["FixedZeroBaseline"] = 1.
    with pytest.raises(ValueError, match="checksum"):
        study.validate(bad)
    for exp, forge in [
        (A, lambda s: s["rows"][1].update(target_hash="0" * 64)),
        (B, lambda s: s["rows"][1].update(archive_hash="0" * 64)),
        (C, lambda s: s["rows"][1]["q"]["DiagQ_4State_Skew"][0].pop()),
        (C, lambda s: s["rows"][0]["regret"].pop("Bayesian2SlopeGamma_Skew")),
        (C, lambda s: s["rows"][0]["protected"]["Protected_4State_Skew"].update(eta=0.)),
        (B, lambda s: s["rows"][0]["protected"]["Protected_4State_Skew"]["expert_kl"].reverse()),
        (A, lambda s: s["provenance"].update(source_digest="f" * 64)),
    ]:
        fake = deepcopy(data[exp])
        forge(fake)
        forged = study.pack(exp, 1, True, fake["rows"], fake["provenance"])
        with pytest.raises(ValueError):
            stats.summarize([duplicate, forged])


@pytest.mark.parametrize("key", ["git_commit", "git_dirty", "python_version", "numpy_version",
                                 "scipy_version", "solver_version"])
def test_reject_mixed_producers_even_with_fresh_checksums(smoke, key):
    _, data = smoke
    original = data[B]
    producer = original["provenance"].copy()
    producer[key] = (not producer[key] if key == "git_dirty" else
                     "deadbeef" if key == "git_commit" else "0")
    forged = study.pack(B, 0, True, original["rows"], producer)
    assert forged["config_fingerprint"] != original["config_fingerprint"]
    with pytest.raises(ValueError, match="provenance"):
        stats.summarize([data[A], forged])
    forged["config_fingerprint"] = original["config_fingerprint"]
    forged["sha256"] = shards._digest({k: v for k, v in forged.items() if k != "sha256"})
    with pytest.raises(ValueError, match="config_fingerprint|provenance"):
        study.validate(forged)


@pytest.mark.parametrize("exp,d", [(A, 60), (B, 100)])
def test_archive_and_target_draws_are_indexed_across_allocation_variants(monkeypatch, exp, d):
    """Inspect the actual pre-variance batches, including common site and replicate prefixes."""
    grid = [c for c in study.cells(exp) if (c["B"], c["r_s"], c["b"]) in
            {(128, 2, .25), (64, 8, .25), (128, 8, .40), (64, 32, .40)}]
    captured, targets = [], []
    make_tasks, hash_target = study._ArchivePool.tasks, study._target_hash

    def record_tasks(pool, n, r, b, scale, pairs, mains=None):
        batches = []

        def observe(y):
            batches.append(y.copy())
            return bench.sample_variance(y)

        with monkeypatch.context() as spy:
            spy.setattr(study, "sample_variance", observe)
            tasks = make_tasks(pool, n, r, b, scale, pairs, mains)
        captured.append((pool, pairs, mains, n, r, b, scale))
        sites = np.stack([x for x, _, _ in tasks])
        np.testing.assert_array_equal(sites, pool.X_pool[:, :n])
        logvar = np.broadcast_to(scale * pool.alpha_z[:, None], (bench.M, n)).copy()
        for j, (i, k) in enumerate(pairs):
            sign = pool.signs.reshape(bench.M, -1)[:, j]
            logvar += b * sign[:, None] * sites[:, :, i] * sites[:, :, k]
        if mains is not None:
            logvar += .15 * sites[:, :, mains].sum(axis=-1)
        z = np.stack(batches) / np.exp(.5 * logvar[:, :, None])
        np.testing.assert_allclose(z, pool.Z_pool[:, :n, :r], rtol=1e-14, atol=0)
        return tasks

    def record_target(target):
        targets.append(target)
        return hash_target(target)

    monkeypatch.setattr(study._ArchivePool, "tasks", record_tasks)
    monkeypatch.setattr(study, "_target_hash", record_target)
    rows = list((study._allocation if exp == A else study._multipair)(3, grid))
    assert [r["cell"] for r in rows] == grid
    first, pairs, mains, *_ = captured[0]
    assert first.X_pool.shape == (bench.M, 64, d) and first.Z_pool.shape == (bench.M, 64, 32)
    assert first.signs.shape == ((bench.M,) if exp == A else (bench.M, 3))
    assert first.alpha_z.shape == (bench.M,)
    assert len(captured) == len(grid) // (1 if exp == A else 2)
    for (pool, active, main, n, r, b, scale), c in zip(captured, grid if exp == A else grid[::2]):
        assert pool is first
        np.testing.assert_array_equal(active, pairs)
        np.testing.assert_array_equal(main, mains)
        assert (n, r, b) == (c["n_s"], c["r_s"], c["b"])
        assert scale == (float(c["scale_regime"] == "unknown_scale") if exp == A else .5)

    # Recover the target's standard-normal noise independently of the archive transform.
    latent, _, noise, *_ = study._streams(3, 1 if exp == A else 2)
    if exp == B:
        latent.choice(98, 9, replace=False)
        latent.choice([-1., 1.], (bench.M, 3))
        np.testing.assert_array_equal(first.alpha_z, latent.normal(size=bench.M))
        target_signs = latent.choice([-1., 1.], 3)
    z = noise.normal(size=(16, 2 if exp == A else 4))
    assert len(targets) == len(grid)
    for target, c in zip(targets, grid):
        X = target.X
        assert np.shares_memory(X, targets[0].X) and target.test is targets[0].test
        terms = X[:, pairs].prod(axis=2)
        if exp == A:
            g, mean = c["b"] * terms[:, 0], 0.
        else:
            g = .15 * X[:, mains].sum(axis=1) + c["b"] * (terms @ target_signs)
            mean = study._mean(X)[:, None]
        np.testing.assert_allclose((target.Y - mean) / np.exp(.5 * g[:, None]),
                                   z[:c["N"], :c["r"]], atol=1e-14)


def test_spectral_matched_decay_equal_rank_and_gate_exclusion(smoke):
    _, data = smoke
    summary = stats.summarize([data[D]])
    assert summary["experiments"][D]["negative_control"] is True
    assert summary["materiality"]["passed"] is None and not summary["materiality"]["contrasts"]
    assert "negative control" in stats.report(summary)
    assert {r["cell"]["frequency"] for r in data[D]["rows"]} == {"low", "high"}
    for row in data[D]["rows"]:
        assert row["cell"]["negative_control"] and set(row["mse"]) == set(study.METHODS_D)
    rng = np.random.default_rng(222)
    scores = rng.uniform(-1, 1, (41, 64))
    # Rotating back to DCT coordinates must reproduce both matched models.
    grams = study._spectral_grams(scores, 28, dct(np.eye(64), norm="ortho", axis=1))
    for a, b in (("dct_decay", "rand_rot_decay"), ("DCT8", "RandRot8")):
        np.testing.assert_allclose(grams[a], grams[b], atol=1e-12, rtol=0)
    random, _ = np.linalg.qr(rng.normal(size=(64, 64)))
    grams = study._spectral_grams(scores, 28, random)
    assert not np.allclose(grams["dct_decay"], grams["rand_rot_decay"])
    for name in ("DCT8", "FPCA8", "RandRot8"):
        gram = grams[name][:28] - 4
        assert np.linalg.matrix_rank(gram) == 8
        assert gram.diagonal().mean() == pytest.approx(1.)


def test_strong_arm_keeps_low_recall_blocks_and_counts_each_archive_once():
    def block(recall):
        return [dict(cell=c, screen_recall={"pair": recall if c["B"] == 128 else 0.})
                for c in study.cells(B)]

    arm = stats._strong_arm([block(1.), block(1. / 3)])
    assert arm["pair_recall"]["mean"] == pytest.approx(2. / 3)
    assert arm["pair_recall"]["ucb95"] == pytest.approx(2. / 3 + t.ppf(.95, 1) / 3)
    assert arm["high_recall"] is False
    assert stats._strong_arm([block(1.)] * 4 + [block(0.)])["high_recall"] is True


def test_exact_walsh_projection_with_cold_and_off_support_components():
    rng = np.random.default_rng(np.random.SeedSequence(302))
    X, Z = bench.cube(rng, 5, 12), bench.cube(rng, bench.N_EVAL, 12)
    src = fit_source_archive([(X, np.arange(1., 6.), 4)])
    pairs = np.array([[1, 2], [3, 4], [5, 6]])
    theta, alpha = rng.normal(size=3), rng.normal(size=len(X))
    estimated = np.array([.12, .02, -.3])
    values = (34. + 17 * Z[:, 8] + Z[:, pairs].prod(axis=2) @ estimated
              + .5 * ((Z @ X.T)**2 - 12) @ alpha)
    expected = estimated + X[:, pairs].prod(axis=2).T @ alpha
    target = bench.Target(X, np.zeros((len(X), 2)), Z)
    got = study._pair_subspace_mse(src, target, {"fixture": values}, pairs, theta)
    assert got["fixture"] == pytest.approx(np.sum((expected - theta)**2), abs=1e-10, rel=0)


def test_scoring_truth_and_diagnostic_mask_do_not_affect_deployable_predictions(monkeypatch):
    rng = np.random.default_rng(np.random.SeedSequence(824))
    X, Z = bench.cube(rng, 5, 10), bench.cube(rng, bench.N_EVAL + bench.MENU, 10)
    src = fit_source_archive([(X, np.arange(1., 6.), 4)])
    target = bench.Target(X, rng.normal(size=(len(X), 2)), Z)
    assert [f.name for f in fields(target)] == ["X", "Y", "test"]
    capture = []
    original = study._score

    def spy(paid, surface, pred, seq, L):
        assert paid is target
        capture.append(pred)
        return original(paid, surface, pred, seq, L)

    monkeypatch.setattr(study, "_score", spy)
    one = study._confirmation_row(src, target, lambda x: .4 * x[:, 0], 2.4, ("cold", "cold"))
    two = study._confirmation_row(src, target, lambda x: -.4 * x[:, 0], 2.4, ("signed", "signed"))
    assert one["q"] == two["q"]
    assert one["level_bias"] != two["level_bias"]
    for m in study.METHODS_C:
        if m != "BlockOracle_DiagQ_Skew":
            np.testing.assert_array_equal(capture[0][m], capture[1][m])
    args = target.contrasts
    for name, mode, masks in (("DiagQ_3State_Fixed_Skew", "diag_Q", None),
                              ("FullQ_3State_Cal_Skew", "full_Q", study.MASKS_3_CAL)):
        model = study.BlockwiseGammaTransfer(src, masks, structure_mode=mode, merge_duplicates=True)
        expected = model.predict_eb(*args, skew_correct=True).mean
        np.testing.assert_array_equal(capture[0][name], expected)
    for name, ridge in (("Signed2SlopeGamma", 1e-6), ("Signed2SlopeGammaReg", .5)):
        model = study.controls.Signed2SlopeGamma(src, ridge=ridge)
        np.testing.assert_array_equal(capture[0][name], model.predict(*args))


def test_materiality_uses_independent_block_means_and_holm():
    np.testing.assert_allclose(stats._holm_adjust([.04, .001, .025, .002]), [.05, .004, .05, .006])
    labels = [{"regime": "support_shift_matched_var"}] + [
        dict(kind=kind, rho=.25) for kind in bench.CONTAMINATION]

    def row(c, difference):
        costs = {m: {"fitted_full_d": .5} for m in stats.CONTROLS}
        costs.update({m: {"fitted_full_d": .5 + difference} for m in stats.CHALLENGERS})
        return dict(cell=c, regret=costs)

    values = np.array([-.05, -.07, -.12])
    blocks = [[row(c, v + j * .01) for j, c in enumerate(labels)] for v in values]
    gate = stats._materiality(blocks, [32, 33, 34], False)
    item = gate["contrasts"][0]
    mean = values.mean() + .02
    se = values.std(ddof=1) / np.sqrt(3)
    assert item["mean"] == pytest.approx(mean)
    np.testing.assert_allclose(item["ci95"], mean + se * t.ppf([.025, .975], 2))
    assert item["ucb95"] == pytest.approx(mean + se * t.ppf(.95, 2))
    assert item["p"] == pytest.approx(t.cdf((mean + .025) / se, 2))
    assert item["p_holm"] == pytest.approx(min(1., 21 * item["p"]))
    assert gate["passed"] is None
    ids = list(range(32, 64))
    synthetic = [[row(c, -.1) for c in study.cells(C)] for _ in ids]
    assert stats._materiality(synthetic, ids, False)["passed"]
    assert stats._materiality(synthetic, list(range(32)), False)["passed"] is None
    for block in synthetic:
        for i, entry in enumerate(block):
            if entry["cell"].get("regime") == labels[0]["regime"]:
                block[i] = row(entry["cell"], .03)
    gate = stats._materiality(synthetic, ids, False)
    assert all(c["passed"] for c in gate["contrasts"])
    assert not gate["passed"]  # adverse support-shift check vetoes the favorable pooled difference


def _synthetic_gate(loss):
    rows = []
    for cell in study.cells(C):
        regret = {m: {"fitted_full_d": .5} for m in stats.CONTROLS}
        regret.update({m: {"fitted_full_d": loss(m, cell)} for m in stats.CHALLENGERS})
        rows.append(dict(cell=cell, regret=regret))
    return stats._materiality([rows] * 32, list(range(32, 64)), False)


def test_materiality_rejects_floating_point_equality():
    gate = _synthetic_gate(lambda m, c: .475)
    assert gate["passed"] is False
    for contrast in gate["contrasts"]:
        assert contrast["ucb95"] == pytest.approx(-.025)
        assert contrast["p_raw"] == contrast["p_holm"] == 1.0
        assert contrast["passed"] is False
    assert _synthetic_gate(lambda m, c: .475 - 1e-10)["passed"] is True


@pytest.mark.parametrize("kind", [None, *bench.CONTAMINATION])
def test_full_contamination_veto_survives_favorable_group_means(kind):
    def loss(m, c):
        return .65 if c.get("rho") == 1. and kind in (None, c["kind"]) else .4

    gate = _synthetic_gate(loss)
    assert all(x["passed"] for x in gate["contrasts"])
    assert len(gate["adverse"]) == 5 and len(gate["full_contamination"]) == 4
    assert all(g[stats.PRIMARY]["passed"] for g in gate["adverse"].values())
    vetoes = {k for k, g in gate["full_contamination"].items() if not g[stats.PRIMARY]["passed"]}
    assert vetoes == (set(bench.CONTAMINATION) if kind is None else {kind})
    assert gate["passed"] is False and not any(gate["candidates"].values())


def test_only_four_state_primary_can_decide_materiality():
    gate = _synthetic_gate(lambda m, c: .4 if m == "DiagQ_3State_Cal_Skew" else .6)
    assert gate["primary"] == "DiagQ_4State_Skew"
    assert gate["candidates"] == {"DiagQ_4State_Skew": False, "DiagQ_3State_Cal_Skew": True,
                                  "Protected_4State_Skew": False}
    assert gate["passed"] is False
    assert _synthetic_gate(lambda m, c: .4 if m == stats.PRIMARY else .6)["passed"] is True


def test_adverse_boundary_is_symmetric_under_floating_point_rounding():
    for cold_val, chal_val in ((.500, .525), (.125, .150)):
        rows = []
        for cell in study.cells(C):
            regret = {m: {"fitted_full_d": cold_val} for m in stats.CONTROLS}
            regret.update({m: {"fitted_full_d": chal_val if cell.get("rho") == 1.0 else cold_val - .1}
                           for m in stats.CHALLENGERS})
            rows.append(dict(cell=cell, regret=regret))
        gate = stats._materiality([rows] * 32, list(range(32, 64)), False)
        assert all(g[stats.PRIMARY]["passed"] for g in gate["full_contamination"].values())
        assert gate["passed"] is True


def test_decode_pair_invariant_b8_scale_tie_invariance():
    from metaprior_var.theory import decode_pair_invariant
    X = np.array([[1, 1, -1], [1, -1, -1], [1, 1, 1], [1, -1, 1], [1, 1, 1], [1, -1, -1]], float)
    S2 = np.array([1e-9, 5e-9, 1.0, 1e-9, 0.4, 1e-9])
    assert [decode_pair_invariant([(X, scale * S2, 4)], 8.0, 0.0) for scale in (1.0, 0.1, 1e-5, 1e5)] == [(0, 1)] * 4


def test_cli_interval_reservation_and_clean_producer_guard(tmp_path):
    import subprocess, sys
    from metaprior_var.shards import is_clean_producer
    root = Path(__file__).resolve().parents[1]
    run05 = [sys.executable, str(root / "scripts" / "run_phase05_study.py"), "--out-dir", str(tmp_path)]
    run00 = [sys.executable, str(root / "scripts" / "run_phase0_pilot.py"), "--out-dir", str(tmp_path)]
    for cmd in (
        [*run05, "--allow-dev-blocks", "--block-start", "31", "--block-count", "2"],
        [*run05, "--block-start", "63", "--block-count", "2"],
        [*run05, "--block-start", "64", "--block-count", "1"],
        [*run00, "--smoke", "--experiment", "partial_transfer", "--block-start", "32"],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode != 0, f"expected failure for {cmd}"
    assert is_clean_producer(dict(git_commit="21967f96", git_dirty=False)) is True
    assert is_clean_producer(dict(git_commit="21967f96", git_dirty=True)) is False
    assert is_clean_producer(dict(git_commit="unknown", git_dirty=False)) is False


def test_smoke_report_wording_matches_actual_blocks_and_experiments(smoke):
    _, data = smoke
    shard0 = data[D]
    shard1 = study.pack(D, 1, True, study.run_block(D, 1, True), shard0["provenance"])
    summary = stats.summarize([shard0, shard1])
    text = stats.report(summary)
    assert "from 2 development blocks." in text
    assert "state probabilities" not in text
    assert "diagnostic mean models" not in text
    mixed = stats.summarize([data[A], shard1])
    assert "from 2 development blocks." in stats.report(mixed)


def test_summarize_rejects_dirty_or_unknown_producer_on_any_confirmation_intersection(smoke):
    _, data = smoke
    rows = study.run_block(D, 0, False)
    clean_p = data[D]["provenance"]
    for bad_p in (dict(clean_p, git_dirty=True), dict(clean_p, git_commit="unknown", git_dirty=None)):
        for block_id in (32, 63):
            shard = study.pack(D, block_id, False, rows, bad_p)
            with pytest.raises(ValueError, match="clean, committed producer"):
                stats.summarize([shard])
