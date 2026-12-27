"""Offline checks for the hedging simulator and source-only G0 audit."""
from dataclasses import replace
from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from metaprior_hedging import data_custodian as data
from metaprior_hedging import g0_audit as audit
from metaprior_hedging import phase0
from metaprior_hedging.adapter import TrackEvaluator, sampled_paths
from metaprior_hedging.menu_and_features import build_menu
from metaprior_hedging.planning import resource_plan
from metaprior_hedging.whitebox_controls import (
    empirical_cvar, projected_tracking_proxy, score_historical,
)
from metaprior_hedging.simulator import simulate_batch, simulate_reference


_BASKETS = tuple((i,) for i in range(5)) + tuple(tuple(range(i, 49, 7)) for i in range(5, 12))
_STATIC = np.array([1 / 24] * 12 + [.020] * 12 + [.25] * 12 + [.20])
_ACTIVE = np.array([.05] * 12 + [.0025] * 12 + [.5] * 12 + [.05])


def _fee(amount):
    return .00001 + .0005 * amount + .001 * amount**2


@pytest.mark.parametrize("multiplier", [0., .5, 1., 2.])
def test_flat_ledger_entry_funding_and_unwind(multiplier):
    row = simulate_reference(_STATIC, np.zeros((60, 55)), _BASKETS, initial_rf=0,
                             cost_multiplier=multiplier)
    fees = 24 * multiplier * _fee(1 / 24)
    loss = fees + 60 * (.15 + .50) * .005 / 252
    assert row["ledger_error"] <= 1e-12
    assert row["fees"] == pytest.approx(fees, abs=1e-12)
    assert row["turnover"] == pytest.approx(1.0)
    assert row["terminal_wealth"] == pytest.approx(1 - loss, abs=1e-12)
    assert row["loss_bp"] == pytest.approx(10000 * loss, abs=1e-10)
    assert row["trace"][-1]["gross"] == 0


def test_lagged_rf_and_no_next_close_lookahead():
    paths = np.zeros((2, 60, 55))
    paths[:, 0, 54] = .003
    paths[1, 1, :49] = .02
    a, b = [simulate_reference(_ACTIVE, path, _BASKETS, initial_rf=.001)["trace"]
            for path in paths]
    assert a[0] == b[0]
    cash = .15 - 12 * _fee(1 / 24)
    for t, rf in enumerate((.001, .003)):
        carry = (cash + .5 - .15) * rf - (.5 + .15) * .005 / 252
        assert a[t]["carry"] == pytest.approx(carry, abs=1e-12)
        cash += carry
    assert not any(a[0]["executed"]) and all(a[0]["signals"])
    assert a[1]["executed"] == b[1]["executed"] == a[0]["signals"]
    assert a[1]["signals"] != b[1]["signals"]


def test_mandatory_closeout_and_voluntary_stop_are_distinct():
    path = np.zeros((60, 55))
    path[0, :49] = .10
    forced = simulate_reference(_ACTIVE, path, _BASKETS, initial_rf=0)
    assert forced["margin_breach"] and not forced["voluntary_stop"]
    assert forced["trace"][0]["fees"] == pytest.approx(12 * _fee(.55 / 12) + .005 * .55)
    assert all(day["gross"] == 0 for day in forced["trace"])
    assert forced["turnover"] == pytest.approx(1.05)
    path[0, :49] = -.12
    voluntary = simulate_reference(_ACTIVE, path, _BASKETS, initial_rf=0)
    assert voluntary["voluntary_stop"] and not voluntary["margin_breach"]
    t, next_t = voluntary["trace"][:2]
    assert t["voluntary_stop"] and not any(t["executed"])
    assert next_t["gross"] == pytest.approx(.40 * t["wealth"])


def test_nonpositive_wealth_books_deficit_and_terminates():
    policy = _STATIC.copy()
    policy[:12] = [.1] * 5 + [0.] * 7
    path = np.zeros((60, 55))
    path[0, :5], path[0, 5:49] = 1., -1.
    row = simulate_reference(policy, path, _BASKETS, initial_rf=0)
    assert len(row["trace"]) == 1 and row["bankrupt"]
    assert row["loss_bp"] > 10000 and row["ledger_error"] <= 1e-12
    batch = simulate_batch([policy], [path], _BASKETS, initial_rf=0)
    assert batch["loss_bp"][0, 0] == pytest.approx(row["loss_bp"], abs=1e-12)


@pytest.mark.parametrize("options", [{}, {"maint_frac": .25, "cost_multiplier": 2},
                                    {"cost_multiplier": 0, "liquidation": False}])
def test_c99_matches_scalar_ledger(options):
    paths = np.random.default_rng(419).normal(0, .022, (4, 60, 55))
    paths[:, :, 54] *= .001
    paths[0, 3, :49] = .25
    paths[1, 3, :49] = -.25
    policies = [_STATIC, _ACTIVE]
    rf = np.arange(len(paths)) * .0001
    batch = simulate_batch(policies, paths, _BASKETS, initial_rf=rf, **options)
    for i, policy in enumerate(policies):
        for s, path in enumerate(paths):
            row = simulate_reference(policy, path, _BASKETS, initial_rf=rf[s], **options)
            assert row["ledger_error"] <= 1e-12
            assert int(batch["fingerprint"][i, s]) == row["fingerprint"]
            for name, values in batch.items():
                if name != "fingerprint":
                    assert values[i, s] == pytest.approx(float(row[name]), abs=1e-12)


def test_invalid_basket_mapping_rejected_before_c():
    with pytest.raises(ValueError, match="partition"):
        simulate_batch([_STATIC], np.zeros((1, 60, 55)), ((49,),) + _BASKETS[1:], initial_rf=0)


@pytest.fixture(scope="module")
def panel():
    return data.synthetic_panel()


@pytest.fixture(scope="module")
def track(panel):
    evaluator = TrackEvaluator(panel, replay=8)
    origin = data.origins(panel, "source")[0]
    return evaluator, origin, evaluator.context(origin)


def test_custodian_archive_vintage_alignment_and_sentinels(tmp_path, monkeypatch):
    """Exercise the production ZIP parser offline, including the cutoff byte."""
    names = tuple(f"ind{i}" for i in range(49))
    bad = "20010102,this,row,must,never,be,parsed"
    tables = {}
    for filename, columns in zip(data.ARCHIVES, (names, data.FACTORS)):
        buffer = BytesIO()
        with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
            rows = ["Average Value Weighted Returns -- Daily", "," + ",".join(columns)]
            for day in range(3, 25):
                values = ["0.1"] * len(columns)
                if columns == names:
                    if day == 3:
                        continue
                    if day in (4, 5):
                        values[0] = "-99.99" if day == 4 else "-999"
                rows.append(f"200001{day:02d}," + ",".join(values))
            archive.writestr("daily.csv", "\n".join(rows + [bad]))
        tables[data.BASE_URL + filename] = buffer.getvalue()

    def response(url, timeout):
        f = BytesIO(tables[url])
        f.headers = {"Last-Modified": "Sun, 08 Mar 2026 04:00:00 GMT"}
        return f

    monkeypatch.setattr(data, "urlopen", response)
    p = data.load_panel(tmp_path, end_year=2000)
    assert len(p.dates) == 19
    assert p.metadata["missing_per_column"][0] == 2
    assert p.metadata["only_factors"] == 1
    np.testing.assert_allclose(p.rows[:, :49], .001)
    np.testing.assert_allclose(p.market_total, .002)
    for pin in p.metadata["archives"].values():
        assert pin["vintage"] == "2026-03-08" and len(pin["sha256"]) == 64
    path = tmp_path / data.ARCHIVES[0]
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(ValueError, match="verification"):
        data.load_panel(tmp_path, end_year=2000)


def test_calendar_rejects_insufficient_year_and_freezes_baskets(panel):
    for split, count in (("validation", 4), ("source", 24), ("dev", 28)):
        calendar = data.origins(panel, split)
        assert len(calendar) == count
        for origin in calendar:
            index = origin.index
            year = origin.origin_id[:4]
            offset = index - np.searchsorted(panel.dates, np.datetime64(year + "-01-01"))
            assert offset in ((0, 120) if split == "source" else (0, 60, 120, 180))
            assert str(panel.dates[index + 59])[:4] == year
    short = replace(panel, dates=panel.dates[:-45], rows=panel.rows[:-45])
    with pytest.raises(ValueError, match="forward"):
        data.origins(short, "dev")
    baskets = data.frozen_baskets(panel)
    assert len(baskets) == 12 and sorted(i for b in baskets for i in b) == list(range(49))
    changed = panel.rows.copy()
    changed[panel.dates >= np.datetime64("1998-01-01")] = 0
    assert data.frozen_baskets(replace(panel, rows=changed)) == baskets


def test_seal_cannot_be_overridden(panel, track, monkeypatch):
    evaluator, _, context = track
    monkeypatch.setattr(data, "_acquire", lambda *_: pytest.fail("Archive opened"))
    for year in range(2018, 2026):
        with pytest.raises(PermissionError):
            data.load_panel(end_year=year)
        with pytest.raises(PermissionError):
            data.bootstrap_indices(f"{year}-01-01", 0, 0)
    for flag in (False, True):
        with pytest.raises(PermissionError):
            data.origins(panel, "confirmation", allow_confirmation=flag)
    with pytest.raises(PermissionError):
        data.load_panel(allow_confirmation=True)
    with pytest.raises(PermissionError):
        evaluator.eval_batch(replace(context, split="confirmation"), [0], [0])
    with pytest.raises(PermissionError):
        evaluator.eval_batch(replace(context, origin_id="2018-01-01"), [0], [0])
    with pytest.raises(PermissionError):
        evaluator.eval_batch(context, [0], [("2018-01-01", 8, 2)])


def test_window_embargo_joint_stationary_bootstrap_and_prefix_invariance(panel, track):
    evaluator, origin, context = track
    past = data.history(panel, origin)
    s = origin.index
    np.testing.assert_array_equal(past, panel.rows[s - 1265:s - 5])
    changed = panel.rows.copy()
    changed[:s - 1265] = -.1
    changed[s - 5:] = .1
    alternate = replace(panel, rows=changed)
    other = build_menu(data.history(alternate, origin), evaluator.reference)
    np.testing.assert_array_equal(context.features, other.features)
    np.testing.assert_array_equal(context.proxy_scores, other.proxy_scores)
    for length in (5, 10, 20):
        samples = []
        for k in range(100):
            idx = data.bootstrap_indices(origin.origin_id, 7, k, length)
            assert idx.shape == (60,) and idx.min() >= 0 and idx.max() < 1260
            keys = (origin, 7, k, length)
            raw = data.bootstrap_rows(alternate, *keys, vol_filter="none")
            np.testing.assert_array_equal(raw, past[idx])
            samples.append((np.diff(idx) % 1260) != 1)
        assert abs(np.mean(samples) - 1 / length) < .025
        paths = sampled_paths(past, origin.origin_id, 7, range(4), length)
        for k, path in enumerate(paths):
            np.testing.assert_array_equal(path, data.bootstrap_rows(alternate, origin, 7, k, length))


def test_ewma94_forward_recursion_and_ledger(panel, track):
    ev, origin, ctx = track
    past = data.history(panel, origin)
    book = past[:, :49].mean(axis=1)
    # Scalar reference with an initial population variance and no outside rows.
    v = [np.var(book[:60])]
    for r in book:
        v.append(.94 * v[-1] + .06 * r**2)
    draws = data.bootstrap_indices(origin.origin_id, 8, 23)
    expected = past[draws].copy()
    current = v[-1]
    for day, idx in enumerate(draws):
        z = past[idx, :54] / np.sqrt(v[idx])
        expected[day, :54] = np.maximum(np.nextafter(-.99, 0.), np.sqrt(current) * z)
        current = .94 * current + .06 * expected[day, :49].mean()**2

    paths = sampled_paths(past, origin.origin_id, 8, [23, 24])
    np.testing.assert_allclose(paths[0], expected, atol=1e-15, rtol=1e-14)
    np.testing.assert_array_equal(paths[0, :, 54], past[draws, 54])
    assert not np.array_equal(paths[0, :, :54], past[draws, :54])
    results = ev.eval_batch(ctx, [0, 12], [23, 24]).scalar_losses
    for i, policy in enumerate(ctx.policy_metadata["policies"][[0, 12]]):
        for j, path in enumerate(paths):
            ref = simulate_reference(policy, path, ev.baskets, initial_rf=past[-1, 54])
            assert ref["ledger_error"] <= 1e-12
            assert results[i, j] == pytest.approx(ref["loss_bp"], rel=0, abs=1e-12)
    with pytest.raises(ValueError, match="vol_filter"):
        sampled_paths(past, origin.origin_id, 8, [23], vol_filter="invalid")


def test_ewma94_clamps_shocks_before_next_variance_update(panel, track):
    _, origin, _ = track
    past = data.history(panel, origin).copy()
    past[200, :54] = -1.
    past[-1, :49] = .5
    indices = np.arange(200, 260)[None]
    filtered = data.resample(past, indices)[0]
    assert (filtered[:, :54] > -.99).all()
    np.testing.assert_array_equal(filtered[0, :54], np.nextafter(-.99, 0.))
    np.testing.assert_array_equal(filtered[:, 54], past[200:260, 54])
    v = past[:60, :49].mean(axis=1).var()
    for day, r in enumerate(past[:, :49].mean(axis=1)):
        v = .94 * v + .06 * r**2
        if day == 200:
            next_scale = np.sqrt(v)
    after_clamp = np.sqrt(.94 * v + .06 * filtered[0, :49].mean()**2)
    np.testing.assert_allclose(filtered[1, :54], past[201, :54] / next_scale * after_clamp)


def test_frozen_menu_proxy_anchors_and_crn_calls(panel, track):
    ev, origin, ctx = track
    past = data.history(panel, origin)
    policies = ctx.policy_metadata["policies"]
    assert policies.shape == (2048, 37) and len(set(map(bytes, policies))) == ctx.menu_size
    assert ctx.policy_metadata["raw_columns"] == 80
    assert tuple(ctx.feature_names[i] for i in ctx.mean_anchor_cols) == (
        "expected_turnover", "market_beta")
    assert ctx.features.shape == (2048, ctx.policy_metadata["rank"])
    assert ctx.policy_metadata["condition_number"] <= 1e6
    assert ctx.policy_metadata["min_relative_residual"] >= 1e-6
    assert list(ctx.policy_metadata["strata"].values()) == [512] * 4
    assert ctx.incumbent_idx == int(ctx.proxy_scores.argmin())
    proxy = projected_tracking_proxy(past, ev.baskets)
    np.testing.assert_array_equal(policies[ctx.incumbent_idx], proxy.policy)
    np.testing.assert_allclose(policies[ctx.policy_metadata["static_idx"]], _STATIC)
    # Exercise the simulator bounds check on every policy.
    simulate_batch(policies, past[None, :60], ev.baskets, initial_rf=0.)
    ids, keys = [3, 0, 1012], [9, 5, 8, 11]
    a = ev.eval_batch(ctx, ids, keys)
    b = ev.eval_batch(ctx, ids[::-1], [(ctx.origin_id, 8, i) for i in keys[::-1]])
    assert a.calls_charged == b.calls_charged == 12 and a.weighted_ru_data is None
    assert a.scalar_losses.dtype == np.float64 and a.scalar_losses.shape == (3, 4)
    assert a.wall_seconds > 0
    np.testing.assert_array_equal(a.scalar_losses, b.scalar_losses[::-1, ::-1])
    assert np.max(np.abs(a.scalar_losses - b.scalar_losses[::-1, ::-1])) == 0.
    np.testing.assert_allclose(a.aux_metrics["mean_pnl_bp"], -a.scalar_losses.mean(axis=1))
    assert not np.array_equal(a.scalar_losses, ev.eval_batch(ctx, ids, [(7, i) for i in keys]).scalar_losses)
    result = score_historical(policies[ids], past, ev.baskets)
    assert result["calls_charged"] == 3 * 21
    assert result["winner_idx"] == result["cvar_bp"].argmin()


def test_counterexample_accounting_and_truth():
    example = audit.check_nonconvexity(_BASKETS)
    assert example["passed"] and example["fee_loss_bp"] == [.1, .1, 0]
    assert example["midpoint_gap_bp"] > 0
    assert audit.check_accounting(_BASKETS)["passed"]
    assert empirical_cvar(np.arange(20)) == 19
    assert empirical_cvar(np.arange(32)) == pytest.approx((31 + .6 * 30) / 1.6)
    loss = np.random.default_rng(19).normal(size=(2, 2, 80))
    g = audit.truth_gain(loss)
    assert g["conservative_bp"] <= g["ordinary_bp"]
    assert all(x == 0 for x in audit.truth_gain(loss, identical_decision=True).values())


def _replay_fixture(gain):
    row = {"timeouts": {"128": 0., "256": 0.},
           "horizon_risks_bp": {k: [100, 100 + gain] for k in phase0.CURVE},
           "g3": {k: dict(origins=28, catastrophe=False, harm_bp=-gain,
                          net_return_harm_bp=-gain, worst_harm_bp=-gain,
                          worst_ordinary_harm_bp=-gain) for k in phase0.G3}}
    for family, keys in (("g1", phase0.G1), ("g2", phase0.G2), ("horizon", phase0.CURVE)):
        for measure in ("gains", "ordinary"):
            row[f"{family}_{measure}_bp"] = dict.fromkeys(keys, gain)
    return row


def test_resource_arithmetic_and_shards(tmp_path):
    plan = resource_plan(1000., 125., 20)
    for n in (16, 80):
        estimates = plan[str(n)]
        assert estimates["archive_calls"] == 6144 * n
        assert estimates["truth_calls"] == n * 28 * 20 * 8192
        assert estimates["loss_storage_bytes"] == 8 * estimates["total_calls"]

    called = []

    def run(i):
        called.append(i)
        return _replay_fixture(10 + i % 2)

    shard = phase0.run_shard
    shard(tmp_path, "futility16", 0, 2, "abc", run)
    shard(tmp_path, "futility16", 0, 2, "abc", run)
    assert len(called) == 8
    with pytest.raises(RuntimeError, match="Finish"):
        shard(tmp_path, "dev80", 0, 1, "abc", run)
    assert not shard(tmp_path, "futility16", 1, 2, "abc", run)["stop_for_futility"]
    stats = shard(tmp_path, "dev80", 0, 1, "abc", run)
    assert stats["replays"] == 80 and stats["confirmation"] == "sealed"
    assert stats["lower_97_5"]["advance_H4/128/persistent"]["margin_bp"] == 5.
    assert stats["lower_97_5"]["timed_advance_H64/256/batched"]["margin_bp"] == 5.
    assert stats["g2"]["random"]["margin_bp"] == 1.25
    assert stats["g3"]["256/high_vol"]["harm_bp"]["bound_bp"] < 10
    assert sorted(called) == list(range(80))
    with pytest.raises(RuntimeError, match="Incompatible"):
        shard(tmp_path, "futility16", 0, 1, "def", run)
    path = tmp_path / "g0.json"
    path.write_text(json.dumps(dict(eligible_for_dev=False)))
    with pytest.raises(RuntimeError, match="blocked"):
        phase0.require_g0(path)


def test_source_only_validation_and_ablations(panel, track, monkeypatch):
    # Reduced row counts exercise the calendar, tail and independent scoring paths.
    monkeypatch.setattr(audit, "VALIDATION_ROWS", 8)
    monkeypatch.setattr(audit, "SELECTION_ROWS", 20)
    monkeypatch.setattr(audit, "TRUTH_ROWS", 32)
    ev, origin, ctx = track
    window = ev.window(ctx)
    assert not window.flags.writeable
    np.testing.assert_array_equal(window, data.history(panel, origin))
    validation = audit.validate_1998(panel)
    assert validation["vol_filter"] == "ewma94"
    assert validation["by_vol_filter"]["ewma94"] == validation["by_block_mean"]
    assert set(validation["by_vol_filter"]["none"]) == {"5", "10", "20"}
    assert all(day.startswith("1998-") for day in validation["origins"])
    assert set(validation["by_block_mean"]) == {"5", "10", "20"}
    base = validation["by_block_mean"]["10"]
    assert base["simulated"] != validation["by_vol_filter"]["none"]["10"]["simulated"]
    assert set(base["by_origin"]) == set(validation["origins"])
    assert validation["passed"] == (max(base["relative_error"].values()) <= .25)
    result = audit._case(panel, origin, ev.reference, ev.baskets)
    ablated = result["ablations"]["no_fees_or_margin"]
    assert ablated["mean_fees_bp"] == ablated["triggers"]["margin_breach"]["overall"] == 0.
    assert result["calls_charged"] == (6 * 20 * result["candidates"]
                                       + result["held_out"]["calls_charged"])
    with pytest.raises(PermissionError):
        audit._case(panel, data.origins(panel, "dev")[0], ev.reference, ev.baskets)


def test_futility_stops_and_missing_shared_package_is_graceful(tmp_path, monkeypatch):
    def missing(module):
        raise ModuleNotFoundError(module)

    monkeypatch.setattr(phase0, "import_module", missing)
    with pytest.raises(RuntimeError, match="unavailable"):
        phase0.resolve_runner("metaprior_sivar.phase0:run_replay")

    def weak(i):
        return _replay_fixture(i % 2)

    with pytest.raises(ValueError, match="Incomplete"):
        phase0.run_shard(tmp_path, "futility16", 0, 1, "x", lambda i: {})
    result = phase0.run_shard(tmp_path, "futility16", 0, 1, "x", weak)
    assert result["stop_for_futility"]
    with pytest.raises(RuntimeError, match="stopped"):
        phase0.run_shard(tmp_path, "dev80", 0, 1, "x", weak)
    assert not (tmp_path / "replay-16.json").exists()


def test_strict_gates_zero_spread_empty_stress_and_battery_vetoes():
    records = [_replay_fixture(8 + i % 2) for i in range(80)]
    for record in records:
        # Constant wins cannot establish a positive gain.
        record["g2_gains_bp"]["challenger"] = 7.
        record["g3"]["256/high_vol"] = dict(
            origins=0, harm_bp=None, net_return_harm_bp=None, worst_harm_bp=None,
            worst_ordinary_harm_bp=None, catastrophe=False)
        record["timeouts"]["128"] = .02
    for name in ("128/double_cost", "256/maint_25"):
        records[0]["g3"][name].update(catastrophe=True, worst_harm_bp=60.,
                                     worst_ordinary_harm_bp=51.)
    result = phase0._contrast_limits(records)
    assert result["stop"] and result["catastrophic_replays"] == 1
    assert result["g2"]["challenger"]["bound_bp"] is None
    assert "G3/256/high_vol" in result["unresolved"]
    assert result["ordinary_panel_breaches"] == ["128/double_cost", "256/maint_25"]
    assert result["timeout_rates"]["128"] > .01
