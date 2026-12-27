"""Offline checks for the hedging simulator and source-only G0 audit."""
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from metaprior_hedging import data_custodian as data
from metaprior_hedging import g0_audit as audit
from metaprior_hedging import phase0, simulator
from metaprior_hedging.adapter import TrackEvaluator, build_context, sampled_paths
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
    for year in range(2018, 2027):
        label = f"{year}-01-01"
        forged = SimpleNamespace(origin_id=label, split="dev", index=0)
        invalid = replace(context, origin_id=label)
        for fn, args, kwargs in (
            (data.guard_origin, [label], {}),
            (data.load_panel, [], {"end_year": year}),
            (data.synthetic_panel, [], {"end_year": year}),
            (data.Panel, [np.array([label], dtype="datetime64[D]"),
                          np.zeros((1, 55)), panel.industry_names], {}),
            (data.Origin, [label, "dev", 0], {}),
            (data.origins, [panel, "confirmation"], {}),
            (data.history, [panel, forged], {}),
            (data.bootstrap_panel, [label, [(0, 0)]], {}),
            (data.bootstrap_indices, [label, 0, 0], {}),
            (data.bootstrap_rows, [panel, forged, 0, 0], {}),
            (build_context, [panel, forged], {}),
            (sampled_paths, [None, label, 0, [0]], {}),
            (evaluator.context, [forged], {}),
            (evaluator.window, [invalid], {}),
            (evaluator.trailing_vol, [invalid], {}),
            (evaluator.eval_batch, [invalid, [0], [0]], {}),
            (evaluator.eval_batch, [context, [0], [(label, 8, 2)]], {}),
        ):
            with pytest.raises(PermissionError):
                fn(*args, **kwargs)
            with pytest.raises(TypeError, match="allow_confirmation"):
                fn(*args, **kwargs, allow_confirmation=True)
    with pytest.raises(TypeError, match="allow_confirmation"):
        TrackEvaluator(panel, allow_confirmation=True)
    with pytest.raises(PermissionError):
        evaluator.eval_batch(replace(context, split="confirmation"), [0], [0])


def test_prevalidation_deadlines_and_partial_accounting(track, monkeypatch):
    ev, _, ctx = track
    invoked = []

    def interrupted(*args):
        invoked.append((args[0], args[1], args[-1]))
        return 3  # Interrupt after one scenario and half the second.

    monkeypatch.setattr(simulator, "_kernel", lambda: interrupted)
    for policies, keys, deadline, error in (
            ([0, 2048], [1], None, ValueError),
            ([0], [1, ("2018-01-01", 0, 2)], None, PermissionError),
            ([0], [1], 0, TimeoutError)):
        with pytest.raises(error) as exc:
            ev.eval_batch(ctx, policies, keys, deadline_ns=deadline)
        assert exc.value.completed_calls == 0 and exc.value.wall_seconds >= 0
        assert not invoked
    with pytest.raises(ValueError) as exc:
        simulate_batch([_STATIC], np.zeros((1, 60, 55)), _BASKETS, initial_rf=np.nan)
    assert exc.value.completed_calls == 0 and exc.value.wall_seconds >= 0 and not invoked
    deadline = 2**63 - 1
    with pytest.raises(TimeoutError) as exc:
        ev.eval_batch(ctx, [1, 2], [3, 4, 5], deadline_ns=deadline)
    assert invoked == [(2, 3, deadline)]
    assert exc.value.completed_calls == 3 and exc.value.wall_seconds > 0


def test_native_clock_stops_before_first_path(monkeypatch):
    # Skip the Python clock guard so only C99 can observe the expired deadline.
    monkeypatch.setattr(simulator, "perf_counter_ns", lambda: 0)
    with pytest.raises(TimeoutError, match="path deadline") as exc:
        simulate_batch([_STATIC], np.zeros((1, 60, 55)), _BASKETS,
                       initial_rf=0., deadline_ns=1)
    assert exc.value.completed_calls == 0


def test_native_hedge_rejects_unsafe_batches_before_writing():
    kernel = simulator._kernel()
    policies = _STATIC[None].copy()
    paths = np.zeros((2, 60, 55))
    indices = np.array([i for group in _BASKETS for i in group], dtype=np.intc)
    sizes = np.array(list(map(len, _BASKETS)), dtype=np.intc)
    rf = np.zeros(2)
    out = np.full((2, 1, 10), -1.)
    hashes = np.zeros(2, dtype=np.uint64)

    def rejected(k=1, n=2, maintenance=.20, multiplier=1.):
        completed = kernel(k, n, policies, paths, indices, sizes, rf, maintenance,
                           multiplier, 1, 1, 1, out, hashes, 0)
        assert completed == 0 and (out == -1.).all() and not hashes.any()

    limit = np.iinfo(np.uintp).max
    rejected(k=limit)
    rejected(n=limit)
    # Each input would fit individually, but the policy × path outputs overflow.
    rejected(k=limit // (37 * 8), n=4)
    rejected(maintenance=np.inf)
    rejected(multiplier=np.nan)
    for array, index, bad in ((policies, (0, 36), np.nan), (paths, (1, 59, 52), np.inf),
                              (rf, 1, np.nan), (sizes, 0, 50), (indices, 0, 49)):
        original = array[index]
        array[index] = bad
        rejected()
        array[index] = original


@pytest.mark.parametrize("failed_length", [None, "5", "10", "20"])
def test_all_primary_block_lengths_enter_calibration(panel, monkeypatch, failed_length):
    def forecasts(panel, dates, actual, observed, vol_filter):
        return {str(length): {"passed": vol_filter != "none" and str(length) != failed_length}
                for length in audit.BLOCK_MEANS}

    monkeypatch.setattr(audit, "_validation_forecasts", forecasts)
    assert audit.validate_1998(panel)["passed"] is (failed_length is None)


def test_held_forward_quarters_are_source_only_and_gate_g0(monkeypatch):
    monkeypatch.setattr(audit, "VALIDATION_ROWS", 8)
    panel = data.synthetic_panel(end_year=2010)
    validation = audit._calibration(panel)
    refinement = validation["calibration_refinement_1998"]
    held = validation["held_forward_1999_2000"]
    assert "dynamic EWMA" in refinement["selection_history"]
    assert held["label"] == "held_forward_1999_2000"
    assert len(held["origins"]) == 8
    assert len(data.origins(panel, "source")) == 24
    assert set(held["by_block_mean"]) == {"5", "10", "20"}
    for i, day in enumerate(held["origins"]):
        year = 1999 + i // 4
        start = panel.dates.searchsorted(np.datetime64(f"{year}-01-01")) + 60 * (i % 4)
        assert str(panel.dates[start]) == day
        for cell in held["by_block_mean"].values():
            assert cell["by_origin"][day]["last_observation"] == str(panel.dates[start - 6])
            assert cell["passed"] == (max(cell["relative_error"].values()) <= .25)
    assert validation["by_block_mean"] == held["by_block_mean"]
    with pytest.raises(ValueError, match="source-only"):
        audit.validate_1999_2000(data.synthetic_panel(end_year=2011))

    # A pass on the previously inspected period cannot rescue any failed block.
    def forecasts(panel, dates, actual, observed, vol_filter):
        return {str(length): {"passed": dates[0].split == "validation" or length != 20}
                for length in audit.BLOCK_MEANS}

    monkeypatch.setattr(audit, "_validation_forecasts", forecasts)
    validation = audit._calibration(panel)
    assert validation[audit.REFINEMENT]["passed"]
    assert not validation[audit.HELD_FORWARD]["passed"] and not validation["passed"]


def test_historical_batch_charges_completed_prefix(panel, track, monkeypatch):
    ev, origin, _ = track
    elapsed = []
    original = simulator.simulate_batch

    def fail_second(*args, **kwargs):
        if elapsed:
            error = TimeoutError("injected partial historical batch")
            error.completed_calls = 3
            raise error
        elapsed.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(simulator, "simulate_batch", fail_second)
    with pytest.raises(TimeoutError) as exc:
        score_historical([_STATIC, _ACTIVE], data.history(panel, origin), ev.baskets, stride=1)
    assert exc.value.completed_calls == 2 * 64 + 3 and exc.value.wall_seconds > 0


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


def test_hw_ewma94_causal_scaling_and_ledger(panel, track):
    ev, origin, ctx = track
    past = data.history(panel, origin)
    book = past[:, :49].mean(axis=1)
    # Independent scalar recursion. The first observation has a fixed prior.
    v = [.01**2]
    for r in book:
        v.append(.94 * v[-1] + .06 * r**2)
    assert data.VOL_FILTER == "hw_ewma94"
    np.testing.assert_allclose(data._opening_variance(book), v)
    alternate = book.copy()
    alternate[7:] = 2 * alternate[7:]
    np.testing.assert_array_equal(data._opening_variance(alternate)[:8],
                                  data._opening_variance(book)[:8])
    unit = np.std(book / np.sqrt(v[:-1]))
    draws = data.bootstrap_indices(origin.origin_id, 8, 23)
    expected = past[draws].copy()
    for day, idx in enumerate(draws):
        z = past[idx, :54] / np.sqrt(v[idx]) / unit
        expected[day, :54] = np.maximum(np.nextafter(-.99, 0.), np.sqrt(v[-1]) * z)
    filtered = data.filter_window(past)
    assert filtered[:, :49].mean(axis=1).std() == pytest.approx(np.sqrt(v[-1]), rel=1e-13)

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


def test_hw_ewma94_clamps_shocks_without_forward_feedback(panel, track):
    _, origin, _ = track
    past = data.history(panel, origin).copy()
    past[200, :54] = -1.
    past[-1, :49] = .5
    indices = np.arange(200, 260)[None]
    filtered = data.resample(past, indices)[0]
    assert (filtered[:, :54] > -.99).all()
    np.testing.assert_array_equal(filtered[0, :54], np.nextafter(-.99, 0.))
    np.testing.assert_array_equal(filtered[:, 54], past[200:260, 54])
    # Replace the first draw on this path by an ordinary observation. It must
    # have no effect on later rescaling, even when the old first shock clipped.
    indices[0, 0] = 102
    other = data.resample(past, indices)[0]
    assert not np.array_equal(filtered[0], other[0])
    np.testing.assert_array_equal(filtered[1:], other[1:])
    with pytest.raises(ValueError, match="normalize"):
        data.resample(np.zeros_like(past), indices)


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


_MINI = phase0.protocol_manifest(("2011-06-20",), ("2011-06-20",), synthetic=True)


def _decision_fixture(spec):
    name, calls = spec.name, spec.calls
    # Direct entrants and ablations choose policy 0. The primary chooses 1.
    policy = int(name.startswith(("primary/", "timed_primary/", "G3/")))
    if spec.law != "base" and name.startswith("G3/256/"):
        policy = 2  # Separate the two budgets for single-cell harm injections.
    stages = []

    def purchase(role, indices, rows):
        count = len(indices) * rows
        stages.append(dict(role=role, indices=indices, rows=rows,
                           calls=count, requested_calls=count, status="completed"))

    if name.endswith("/opt_design"):
        n = min(128, calls // 16)
        rows = calls // (4*n)
        for r in range(2):
            purchase(f"design:{r}", list(range(1, n+1)), rows)
        purchase("duel", [0, 1], (calls-2*n*rows) // 2)
    elif name.endswith("/hist_enum"):
        purchase("hist_enum", list(range(2048)), 21)
    elif name.endswith("/batched"):
        purchase("timed-0", list(range(8)), 4)
    elif calls:
        purchase("sample", [0, 1, 2, 3], calls // 4)
    decision = dict(policy_idx=policy, calls_charged=calls, unused_calls=0, fallback=None,
                    wall_seconds=.5, log=dict(stages=stages))
    if name in ("primary/256", "random"):
        decision["challenger_idx"] = 1 if name == "primary/256" else 2
    if spec.clock_budget is not None:
        decision.update(allowance_seconds=1., total_seconds=.5)
        if not name.startswith("timed_primary/"):
            decision["unused_calls"] = None
    return decision


def _replay_fixture(gain, i, manifest=_MINI):
    from metaprior_sivar.phase0 import _summarize
    from metaprior_sivar.protocol import reused_decision
    from metaprior_sivar.streams import Stream
    battery = {}
    for key in phase0.G3:
        budget, stress = key.split("/")
        ids = manifest.high_origins if stress == "high_vol" else manifest.expected_origins
        rng = Stream("p4v2", "hedging", stress, i, f"battery-{budget}").generator()
        battery[key] = dict(eligible=list(ids), drawn_origin=str(rng.choice(ids)) if ids else None)
    result = dict(replay_id=i, synthetic=manifest.synthetic, protocol_sha256=manifest.sha256,
                  archive_calls=6144, research_archive_calls=0, depth_archives={},
                  clock_caps={"128": 1., "256": 1.}, archive_cpu_seconds=0.,
                  truth_rows=manifest.truth_rows, battery=battery, origins={})
    purchases = {spec.name: _decision_fixture(spec)
                 for spec in manifest.expected_decisions if not spec.reuse}
    online = sum(d["calls_charged"] for d in purchases.values())

    def risk(score):
        return dict(within=score, crossed=score, mean_pnl_bp=-score, disagreement=0.)

    for origin in manifest.expected_origins:
        decisions = purchases.copy()
        if origin in manifest.high_origins:
            for b in (128, 256):
                decisions[f"G3/{b}/high_vol"] = reused_decision(decisions, f"primary/{b}")
        panels = {law: {"0": risk(100+gain), "1": risk(100.), "2": risk(100.)}
                  for law in ("base", "double_cost", "maint_25")}
        panels["base"]["2"] = risk(100+gain)  # Random nominee.
        result["origins"][origin] = dict(
            decisions=decisions, setup_seconds=0., panel_risks=panels,
            truth_calls=9*2*manifest.truth_rows, online_calls=online,
            timeouts={"128": False, "256": False},
            horizon_risks=dict.fromkeys(phase0.CURVE, [100, 100+gain]),
            horizon=dict.fromkeys(phase0.CURVE, [gain, gain]),
            g1=dict.fromkeys(phase0.G1, [gain, gain]),
            g2=dict.fromkeys(phase0.G2, [gain, gain]),
            g3={k: dict(policy_idx=decisions["G3/"+k]["policy_idx"],
                        catastrophe=False, harm_bp=-gain, ordinary_harm_bp=-gain,
                        net_return_harm_bp=-gain)
                for k, draw in battery.items() if origin in draw["eligible"]})
    _summarize(result)
    return result


def test_hedging_manifest_rejects_partial_cells_and_fake_aggregates(panel):
    from metaprior_hedging.inference import summarize, validate_checkpoint
    ids = tuple(o.origin_id for o in data.origins(panel, "dev"))
    manifest = phase0.protocol_manifest(ids, ids[:3])
    assert len(manifest.expected_origins) == 28
    assert len(manifest.expected_g1_contrasts) == 160
    assert {key for key in manifest.expected_g1_contrasts if key.endswith("/hist_enum")} == {
        f"timed_{access}/{b}/hist_enum"
        for access in ("delayed", "advance_H4", "advance_H64") for b in (128, 256)}
    assert "timed_advance_H4/128/opt_design" in manifest.expected_g1_contrasts
    assert "cold_var_only" in manifest.expected_g2_contrasts
    result = _replay_fixture(30., 0, manifest)
    validate_checkpoint(result, manifest)
    row = result["origins"][ids[0]]
    forged = replace(manifest, expected_origins=ids[:1], high_origins=ids[:1])
    with pytest.raises(ValueError):
        validate_checkpoint(_replay_fixture(30., 0, forged), forged)
    partial = dict(result, origins={ids[0]: row})
    with pytest.raises(ValueError):
        summarize([partial]*80, manifest=manifest)
    for family, key in (("g1", "delayed/128/opt_design"), ("g2", "cold_var_only"),
                        ("g3", "128/high_vol"), ("timeouts", "128")):
        value = row[family].pop(key)
        with pytest.raises(ValueError):
            validate_checkpoint(result, manifest)
        row[family][key] = value
    result["g1_gains_bp"]["delayed/128/opt_design"] = 1e6
    with pytest.raises(ValueError):
        validate_checkpoint(result, manifest)


@pytest.mark.parametrize("attack", ["zero_work", "archive", "opt_design", "hist_enum", "stage",
                                    "truth", "g1", "g2", "g3", "horizon", "horizon_risks"])
def test_hedging_checkpoint_rejects_forged_execution_even_with_matching_totals(panel, attack):
    from metaprior_sivar.phase0 import _summarize
    from metaprior_sivar.protocol import verify_smoke_calls

    manifest = _MINI
    if attack == "zero_work":
        ids = tuple(o.origin_id for o in data.origins(panel, "dev"))
        manifest = phase0.protocol_manifest(ids, ids[:3])
    record = _replay_fixture(30., 0, manifest)
    phase0.validate_checkpoint(record, manifest)
    row = record["origins"][manifest.expected_origins[0]]
    if attack == "zero_work":
        record["archive_calls"] = 0
        for origin in record["origins"].values():
            origin.update(decisions={}, panel_risks={}, online_calls=0, truth_calls=0)
    elif attack == "archive":
        record["archive_calls"] -= 1
    elif attack in ("opt_design", "hist_enum"):
        key = "delayed/128/opt_design" if attack == "opt_design" else "timed_advance_H4/256/hist_enum"
        row["online_calls"] -= row["decisions"].pop(key)["calls_charged"]
    elif attack == "stage":
        row["decisions"]["primary/128"]["log"]["stages"][0]["rows"] += 1
    elif attack == "truth":
        row["truth_calls"] -= 2 * manifest.truth_rows
    elif attack == "g3":
        row["g3"]["128/high_vol"]["harm_bp"] = -31.
    else:
        key = {"g1": "timed_delayed/128/hist_enum", "g2": "challenger"}.get(
            attack, "H4/256/opt_design")
        row[attack][key] = [31., 31.]
    _summarize(record)
    with pytest.raises(ValueError):
        phase0.validate_checkpoint(record, manifest)
    if attack in ("zero_work", "archive", "opt_design", "hist_enum", "stage", "truth"):
        with pytest.raises(ValueError):
            verify_smoke_calls(record, manifest)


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
        return _replay_fixture(10 + i % 2, i)

    from functools import partial
    shard = partial(phase0.run_shard, manifest=_MINI)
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
    for name in ("joint_mean_var", "frozen_sign", "no_protection"):
        assert "holm_p" in stats["g2"][name]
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
    assert validation["vol_filter"] == "hw_ewma94"
    assert validation["by_vol_filter"]["hw_ewma94"] == validation["by_block_mean"]
    assert set(validation["by_vol_filter"]["none"]) == {"5", "10", "20"}
    assert all(day.startswith("1998-") for day in validation["origins"])
    assert set(validation["by_block_mean"]) == {"5", "10", "20"}
    base = validation["by_block_mean"]["10"]
    assert base["simulated"] != validation["by_vol_filter"]["none"]["10"]["simulated"]
    assert set(base["by_origin"]) == set(validation["origins"])
    assert validation["passed"] == all(
        max(cell["relative_error"].values()) <= .25
        for cell in validation["by_block_mean"].values()
    )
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
        return _replay_fixture(i % 2, i)

    with pytest.raises(ValueError, match="Incomplete"):
        phase0.run_shard(tmp_path, "futility16", 0, 1, "x", lambda i: {}, manifest=_MINI)
    result = phase0.run_shard(tmp_path, "futility16", 0, 1, "x", weak, manifest=_MINI)
    assert result["stop_for_futility"]
    with pytest.raises(RuntimeError, match="stopped"):
        phase0.run_shard(tmp_path, "dev80", 0, 1, "x", weak, manifest=_MINI)
    assert not (tmp_path / "replay-16.json").exists()


def test_strict_gates_zero_spread_empty_stress_and_battery_vetoes(panel):
    from metaprior_sivar.phase0 import _summarize
    ids = tuple(o.origin_id for o in data.origins(panel, "dev"))
    manifest = phase0.protocol_manifest(ids, ())
    records = [_replay_fixture(8 + i % 2, i, manifest) for i in range(80)]
    for record in records:
        for origin, row in record["origins"].items():
            row["panel_risks"]["base"]["2"].update(within=107., crossed=107.)
            row["g2"]["challenger"] = [7., 7.]
            if origin == ids[0]:
                row["timeouts"]["128"] = True
                row["decisions"]["timed_primary/128"] = dict(
                    row["decisions"]["timed_primary/128"], policy_idx=0,
                    fallback="TimeoutError", total_seconds=1., wall_seconds=1.)
                for key in row["g1"]:
                    if key.startswith("timed_") and "/128/" in key:
                        row["g1"][key] = [0., 0.]
        _summarize(record)
    for name in ("128/double_cost", "256/maint_25"):
        origin = records[0]["battery"][name]["drawn_origin"]
        row = records[0]["origins"][origin]
        cell = row["g3"][name]
        panel = row["panel_risks"][name.split("/")[1]]
        baseline = panel["0"]["within"]
        panel[str(cell["policy_idx"])].update(within=baseline+51., crossed=baseline+60.)
        cell.update(catastrophe=True, harm_bp=60., ordinary_harm_bp=51.)
    _summarize(records[0])
    result = phase0._contrast_limits(records, manifest)
    assert result["stop"] and result["catastrophic_replays"] == 1
    assert result["g2"]["challenger"]["bound_bp"] is None
    assert "G3/256/high_vol" in result["unresolved"]
    assert result["ordinary_panel_breaches"] == ["128/double_cost", "256/maint_25"]
    assert result["timeout_rates"]["128"] > .01
