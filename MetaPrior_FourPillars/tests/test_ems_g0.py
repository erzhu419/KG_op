"""Offline checks on generated CAD rows and marked shifts only."""
from dataclasses import replace
from datetime import date, timedelta
import gzip
from io import BytesIO
import json
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from metaprior_ems import data_custodian as data
from metaprior_ems import g0_audit, simulator
from metaprior_ems.geography import road_matrix
from metaprior_ems.menu_and_features import build_context
from metaprior_ems.simulator import EMSEvaluator, _local_hours, c_available
from metaprior_sivar.metrics import weighted_ru_cvar
from metaprior_sivar.sivar_race import SIVARRace


@pytest.fixture(scope="module")
def mini():
    model = data.synthetic_mini()
    return model, build_context(model, "2022-01-01")


def test_seal_before_io_or_generation(mini, tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(data.urllib.request, "urlopen", no_network)
    model, ctx = mini
    sealed = replace(ctx, origin_id="2024-01-01")
    for entry, args in (
        (data.guard_year, (2024,)), (data.guard_year, (2025,)),
        (data.origin_ids, ("confirmation",)),
        (data.stage_year, (tmp_path, 2024)), (data.stage_month, (tmp_path, 2024, 1)),
        (data.load_staged, (tmp_path, 2024)), (model.library, (sealed.origin_id,)),
        (build_context, (model, sealed.origin_id)),
        (EMSEvaluator().eval_batch, (sealed, [0], [1])),
        (EMSEvaluator().eval_batch, (replace(ctx, split="confirmation"), [0], [1])),
    ):
        with pytest.raises(PermissionError):
            entry(*args)
        with pytest.raises(TypeError, match="allow_confirmation"):
            entry(*args, allow_confirmation=True)
    assert not list(tmp_path.iterdir())


def test_offline_staging_resume_and_hash(tmp_path, monkeypatch):
    header = ",".join(data.COLUMNS) + "\n"
    valid = "a,2021-01-02T10:00:00,2,A,10001,82,Y,Y,20,330,,,\n"
    invalid = "b,2021-01-02T10:00:00,5,A,,90,N,N,,,,,\n"
    offsets = []

    def page(url, **kwargs):
        offsets.append(int(parse_qs(urlsplit(url).query)["$offset"][0]))
        if len(offsets) == 2:
            raise OSError("simulated interruption")
        body = valid + valid if offsets[-1] == 0 else invalid if offsets[-1] == 2 else ""
        return BytesIO((header + body).encode())

    monkeypatch.setattr(data.urllib.request, "urlopen", page)
    with pytest.raises(OSError, match="simulated interruption"):
        data.stage_month(tmp_path, 2021, 1)
    result = data.stage_month(tmp_path, 2021, 1)
    assert data.stage_month(tmp_path, 2021, 1) == result
    assert offsets == [0, 2, 2, 3]
    assert result["rows"] == 3 and len(result["sha256"]) == 64
    for name in ("cancelled", "invalid_response", "missing_response", "duplicate"):
        assert result["audit"][name] == 1
    with next(tmp_path.glob("*.csv.gz")).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="vintage"):
        data.stage_month(tmp_path, 2021, 1)


def test_staged_cache_verifies_inputs_before_reuse(tmp_path, monkeypatch):
    roads = dict(vintage="2021-09-03",
                 zips={str(i): dict(borough="A", node=i, neighbors=[]) for i in range(24)},
                 arcs=[(i, (i+1) % 24, 10., "W") for i in range(24)])
    road_path = tmp_path / "roads.json"
    road_path.write_text(json.dumps(roads))
    for year in (2021, 2022):
        for month in range(1, 13):
            first = date(year, month, 1)
            path, manifest = data._paths(tmp_path, year, month)
            rows = [f"{s},{first}T10:00:00,{s},A,{s},82,Y,Y,20,330,"
                    f"{first}T10:06:00,{first}T10:12:00,{first}T10:19:00\n" for s in (1, 5)]
            path.write_bytes(gzip.compress((",".join(data.COLUMNS) + "\n" + "".join(rows)).encode()))
            _, audit = data._read_month(path, first)
            manifest.write_text(json.dumps(dict(month=first.strftime("%Y-%m"),
                                                sha256=data._sha256(path), audit=audit)))

    cold = data.load_staged(tmp_path, through_year=2022)
    cache, = (tmp_path / ".cache").glob("staged_2022-12-31_*.pkl")
    with monkeypatch.context() as m:
        m.setattr(data, "_read_month", lambda *_: pytest.fail("reparsed cached month"))
        warm = data.load_staged(tmp_path, through_year=2022)
        # The last source file must still be hashed before any cache hit.
        original = path.read_bytes()
        path.write_bytes(original + b"changed")
        with pytest.raises(ValueError, match="vintage"):
            data.load_staged(tmp_path, through_year=2022)
        path.write_bytes(original)

    def check_array(a, b):
        assert not a.flags.writeable and not b.flags.writeable
        assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()

    assert warm.audit == cold.audit
    assert tuple(warm.days) == tuple(cold.days)
    for key, day in cold.days.items():
        assert warm.days[key].date == day.date
        for field in ("arrival", "zone", "severity", "response"):
            check_array(getattr(day, field), getattr(warm.days[key], field))
    for field, a in vars(cold).items():
        if field in ("days", "audit"):
            continue
        b = getattr(warm, field)
        if field in ("scene_seconds", "transport_seconds"):
            for x, y in zip(a, b, strict=True):
                check_array(x, y)
        elif isinstance(a, np.ndarray):
            check_array(a, b)
        else:
            assert a == b

    road_path.write_text(json.dumps(dict(roads, vintage="2021-09-04")))
    with pytest.raises(ValueError, match="2021-09-03"):
        data.load_staged(tmp_path, through_year=2022)
    road_path.write_text(json.dumps(roads))
    # An intact cache for a different released prefix is also a miss.
    prefix = data._fit_prefix(warm)
    assert max(prefix.days) == data.FIT_END.isoformat()
    prefix_cache, = cache.parent.glob(f"staged_{data.FIT_END.isoformat()}_*.pkl")
    cache.write_bytes(prefix_cache.read_bytes())
    assert data.load_staged(tmp_path, through_year=2022).audit == cold.audit
    cache.write_bytes(b"truncated")
    with monkeypatch.context() as m:
        def deny_write(**kwargs):
            raise PermissionError("read-only staging directory")

        m.setattr(data.tempfile, "TemporaryDirectory", deny_write)
        assert data.load_staged(tmp_path, through_year=2022).audit == cold.audit
        assert cache.read_bytes() == b"truncated"
    assert data.load_staged(tmp_path, through_year=2022).audit == cold.audit
    info = json.loads(manifest.read_text())
    info["audit"]["rows"] += 1
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="audit"):
        data.load_staged(tmp_path, through_year=2022)


def test_calendar_prefix_and_size_bias(mini):
    model, ctx = mini
    assert len(data.origin_ids("source")) == 24
    assert len(data.origin_ids("dev")) == 48
    assert len(model.source_days) == 246 and len(model.validation_days) == 92
    assert model.audit["fit_end"] == model.source_days[-1].date == "2021-09-03"
    for day in model.validation_days:
        lag = (date.fromisoformat(day.date) - timedelta(days=28)).isoformat()
        assert model.audit["fit_end"] <= lag
        assert max(trace.date for trace in model.library(day.date).days) <= lag
    # Rebuild demand, receiving capacity, fleet, links and the feature fit.
    prefix = data._fit_prefix(model)
    assert max(prefix.days) == "2021-09-03"
    assert prefix.audit["source_vintage"] == model.audit["source_vintage"]
    full = build_context(model, "2021-10-01")
    rebuilt = build_context(prefix, "2021-10-01")
    np.testing.assert_array_equal(full.proxy_scores, rebuilt.proxy_scores)
    np.testing.assert_array_equal(full.features, rebuilt.features)
    assert max(day.date for day in model.library("2021-12-23").days) < "2021-10-01"
    lib = ctx.policy_metadata["library"]
    assert lib.fallback == "weekday"  # New Year's Day has too few holiday peers
    assert all("2021-01-03" <= d.date <= "2021-12-04" for d in lib.days)
    history = {k: v for k, v in model.days.items() if k <= "2021-12-04"}
    past = replace(model, days=history).library(ctx.origin_id)
    np.testing.assert_array_equal(lib.workload, past.workload)
    counts = np.array([d.high_count for d in lib.days])
    np.testing.assert_array_equal(lib.probabilities, counts / counts.sum())
    assert lib.forecast_load == counts.mean()
    leaked = replace(lib, days=(model.days["2021-12-05"], *lib.days[1:]))
    with pytest.raises(PermissionError):
        EMSEvaluator().eval_batch(ctx, [0], [1], library=leaked)


def test_staged_geometry_and_service_fit_end():
    import pandas as pd

    # A busier ZIP after September 3 would move the selected representative
    # and change all priority-dependent service parameters if it were read.
    rows = pd.DataFrame([
        dict(time=pd.Timestamp("2021-09-03 12:00"), zipcode=str(i), borough="A",
             severity=1+i%2*4, travel=210.+i, scene=360.+i, transport=420.+i,
             transported=float(i%3 == 0))
        for i in range(25)])
    late = rows.iloc[[0]].assign(time=pd.Timestamp("2021-09-04 00:00"),
                                 travel=9000., scene=4000., transport=3000., transported=0.)
    roads = dict(vintage="2021-09-03",
                 zips={str(i): dict(borough="A", node=i, neighbors=[str((i+1)%25)])
                       for i in range(25)},
                 arcs=[(i, (i+1)%25, 10., "W") for i in range(25)])
    reference = data._fit_inputs(rows, roads)
    full = data._fit_inputs(pd.concat([rows, late], ignore_index=True), roads)
    assert full[:2] == reference[:2]
    for a, b in zip(full[2:], reference[2:]):
        if isinstance(a, tuple):
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)
        else:
            np.testing.assert_array_equal(a, b)


def test_borough_contiguity_and_directed_routes():
    # Physical adjacency is a chain. A one-way ring supplies the road times.
    zips = {str(i): {"borough": str(i // 6), "node": i,
                     "neighbors": [str(i+1)] if i < 29 else []} for i in range(30)}
    roads = dict(vintage="2021-01-01", zips=zips,
                 arcs=[(i, (i+1) % 30, 10., "W") for i in range(30)])
    with pytest.raises(ValueError, match="2021-09-03"):
        road_matrix(dict(roads, vintage="2021-09-04"), {})
    labels, borough, times = road_matrix(roads, {k: 1. for k in zips})
    assert len(borough) == len(set(labels.values())) == 24
    assert times.shape == (24, 24) and not np.array_equal(times, times.T)
    for zone in range(24):
        ids = sorted(int(k) for k, v in labels.items() if v == zone)
        assert ids == list(range(ids[0], ids[-1]+1))
        assert all(str(i // 6) == borough[zone] for i in ids)


def test_elapsed_clock_at_daylight_saving_boundaries():
    assert _local_hours("2021-03-14", 9).tolist() == [23, 0, 1, 3, 4, 5, 6, 7, 8]
    assert _local_hours("2021-11-07", 9).tolist() == [1, 1, 2, 3, 4, 5, 6, 7, 8]


def test_menu_and_reference(mini):
    model, ctx = mini
    md = ctx.policy_metadata
    assert len(set(model.corridors)) == 32
    assert model.fleet == max(48, int(np.ceil(model.workload.sum() / (480 * .75))))
    assert ctx.menu_size == 2048 and ctx.incumbent_idx == 0
    assert np.all(ctx.proxy_scores >= ctx.proxy_scores[0])
    assert tuple(ctx.feature_names[k] for k in ctx.mean_anchor_cols) == (
        "largest_deficit", "second_coverage")
    assert md["diagnostics"]["raw_count"] == 88
    assert md["diagnostics"]["rank"] == ctx.features.shape[1] < 88
    assert md["diagnostics"]["condition_number"] <= 1e6
    stock, reserve = md["stock"], md["reserve"]
    assert np.all((stock >= 1) & (reserve >= 0) & (reserve <= stock))
    assert np.all(stock.sum(axis=1) == model.fleet)
    assert np.unique(md["family"], return_counts=True)[1].tolist() == [512] * 4
    action = np.column_stack([stock, reserve, md["trigger"]])
    assert len(set(map(bytes, action))) == 2048


@pytest.mark.parametrize("stress", [{}, {"mutual_aid": False, "fleet_factor": .9,
                                         "offload_mean": 40}])
def test_event_parity_crn_and_complete_patient_law(mini, stress):
    _, ctx = mini
    ids, keys = [0, 887, 1938], [3, 67, 2**63+5]
    engine = EMSEvaluator(backend="c" if c_available() else "python", **stress)
    forward = engine.eval_batch(ctx, ids, keys)
    backward = engine.eval_batch(ctx, ids[::-1], keys[::-1])
    reference = EMSEvaluator(backend="python", **stress).eval_batch(ctx, ids, keys)
    assert forward.calls_charged == backward.calls_charged == reference.calls_charged == 9
    assert forward.wall_seconds > 0
    np.testing.assert_array_equal(forward.scalar_losses, backward.scalar_losses[::-1, ::-1])
    np.testing.assert_array_equal(forward.scalar_losses, reference.scalar_losses)
    aux = forward.aux_metrics
    for name, metric in aux.items():
        if isinstance(metric, np.ndarray):
            np.testing.assert_array_equal(metric, reference.aux_metrics[name])
    for name in ("warm_busy", "warm_queue", "warm_fingerprint"):
        assert np.all(np.ptp(aux[name], axis=0) == 0)
    assert np.all(aux["dispatch_count"] == aux["high_count"] + aux["ordinary_count"])
    for i, row in enumerate(forward.weighted_ru_data):
        assert np.isfinite(weighted_ru_cvar(row))
        for j, (times, weights) in enumerate(row):
            assert len(times) == aux["high_count"][j]
            assert np.all(weights == 1./len(times))
            assert times[aux["tag_index"][j]] == forward.scalar_losses[i, j]
            np.testing.assert_array_equal(times, reference.weighted_ru_data[i][j][0])
            np.testing.assert_array_equal(times, backward.weighted_ru_data[-1-i][-1-j][0])


def _one_day(ctx, severity):
    n = len(severity)
    day = data.DayTrace("2021-08-01", np.full(n, 57599), np.zeros(n, int),
                        np.array(severity), np.full(n, np.nan))
    return data.Library((day,), np.ones(1), "none", ctx.policy_metadata["library"].workload,
                        float(day.high_count))


@pytest.mark.parametrize("mutual_aid", (True, False))
def test_overloaded_shift_exact_parity(mini, monkeypatch, mutual_aid):
    model, ctx = mini
    md = ctx.policy_metadata
    stock, reserve, trigger = (md[k].copy() for k in ("stock", "reserve", "trigger"))
    stock[0], reserve[0] = model.fleet // 24, 0
    stock[1:3] = 1
    stock[1:3, -1] = model.fleet - 23
    reserve[1:3] = stock[1:3]
    reserve[2, -1] = 0  # permit donations from the one heavily staffed zone
    trigger[:3] = 1
    ctx = replace(ctx, policy_metadata=dict(md, stock=stock, reserve=reserve, trigger=trigger,
                                            model=replace(model, transport_prob=np.ones(2))))
    # Interleave tied calls across zones in non-numeric order. Reordering any
    # successful dispatch changes the fingerprint, even at the same clock time.
    offsets = [-10, 0, 100, 599, 600, 601, 1801, 5000, 13000, 20000, 27500]
    day = data.DayTrace("2021-08-01", data.SHIFT + np.repeat(offsets, 9),
                        np.tile([2, 0, 2, 1, 0, 3, 0, 0, 0], len(offsets)),
                        np.tile([1, 1, 1, 1, 1, 3, 4, 4, 7], len(offsets)),
                        np.full(9*len(offsets), np.nan))
    lib = data.Library((day,), np.ones(1), "none", md["library"].workload, day.high_count)
    raw = {"c": [], "python": []}
    simulate = EMSEvaluator._day

    def capture(engine, *args, **kwargs):
        waits, stats = simulate(engine, *args, **kwargs)
        raw[engine.backend].append((waits, stats))
        return waits, stats

    monkeypatch.setattr(EMSEvaluator, "_day", capture)
    native, reference = [EMSEvaluator(backend=k, mutual_aid=mutual_aid).eval_batch(
        ctx, [1, 2], [0, 7], library=lib) for k in ("c", "python")]
    for (wait, stats), (ref_wait, ref_stats) in zip(raw["c"], raw["python"], strict=True):
        np.testing.assert_array_equal(wait, ref_wait)  # includes warm-up and ordinary calls
        np.testing.assert_array_equal(stats, ref_stats)
    np.testing.assert_array_equal(native.scalar_losses, reference.scalar_losses)
    np.testing.assert_array_equal(native.weighted_ru_data, reference.weighted_ru_data)
    aux = native.aux_metrics
    for name, metric in aux.items():
        if name != "backend":
            np.testing.assert_array_equal(metric, reference.aux_metrics[name], err_msg=name)
    assert native.calls_charged == reference.calls_charged == 4
    assert aux["retry_count"] > 0 and aux["reserve_overrides"].any()
    assert aux["diversions"].any() and aux["offload_wait"].any()
    if mutual_aid:
        assert aux["relocations"].any()
    else:
        assert aux["warm_queue"].any() and aux["queue_peak"].max() > model.fleet


@pytest.mark.parametrize("mutual_aid", (True, False))
def test_pending_home_diversion_and_landing(mutual_aid):
    # Both units begin returning from hospital 1 to zone 0 at 28799, then
    # acquire home 2. One diverts before landing, the other completes both
    # legs. Reserve applies at the current destination, even with aid off.
    req = np.array([[28795, 0, 1], [28795, 0, 1], [28801, 2, 5], [29001, 2, 1]], np.int32)
    marks = np.array([[1., 1., 1., 1.], [1., 1., 1., 1.], [1., 300., 0., 0.], [1., 1., 0., 0.]])
    roads = np.full((20, 24, 24), 100.)
    roads[:, np.arange(24), np.arange(24)] = 1.
    actions = np.zeros((2, 49), np.int32)
    actions[0, 0] = actions[1, 2] = actions[1, 24+2] = 2
    actions[:, -1] = 1
    args = req, marks, roads, np.ones(24, np.int32), np.zeros(24, np.int32), actions, 0.
    wait, stats = EMSEvaluator(backend="c", mutual_aid=mutual_aid)._day(*args)
    ref_wait, ref_stats = EMSEvaluator(backend="python", mutual_aid=mutual_aid)._day(*args)
    np.testing.assert_array_equal(wait, ref_wait)
    np.testing.assert_array_equal(stats, ref_stats)
    assert wait.tolist() == [[1., 1., 102., 1.]]
    assert stats[0, simulator._STATS.index("diversions")] == 1


def test_rounded_diversion_tie_at_shift_boundary():
    # Car 0 returns from zone 2 exactly at SHIFT. A second later the
    # reverse leg plus 2**54 rounds to the stationary car's ETA. The lower
    # ID wins, and the zero travel multiplier leaves just its access leg.
    req = np.array([[data.SHIFT-1, 2, 1], [data.SHIFT+1, 3, 1]], np.int32)
    marks = np.array([[1., 0., 0., 0.], [0., 0., 0., 0.]])
    roads = np.full((20, 24, 24), 10.)
    roads[:, 0, 2], roads[:, :, 3] = 1., 2.**54
    actions = np.zeros((3, 49), np.int32)
    actions[:, :2] = actions[:, -1] = 1
    zeros = np.zeros(24, np.int32)
    args = req, marks, roads, zeros, zeros, actions, 0.
    reference = EMSEvaluator(backend="python")._day(*args)
    np.testing.assert_array_equal(reference[0], np.ones((2, 2)))
    # Exercise both the common warm-up and the clock-limited path.
    for deadline in (None, 2**63-1):
        actual = EMSEvaluator(backend="c")._day(*args, deadline_ns=deadline)
        for result, expected in zip(actual, reference, strict=True):
            np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("backend", ("python", "c"))
def test_rebase_preserves_active_leg(backend):
    # The first call reaches zone 1 at 28,798. After one second of care,
    # the only car returns towards 0 and receives a pending home of 2.
    req = np.array([[28698, 1, 1], [28801, 1, 1]], dtype=np.int32)
    marks = np.array([[1., 1., 0., 0.], [1., 1., 0., 0.]])
    roads = np.full((20, 24, 24), 100.)
    for road in roads:
        np.fill_diagonal(road, 1.)
    actions = np.zeros((3, 49), np.int32)
    actions[:2, 0], actions[2, 2], actions[:, -1] = 1, 1, 1
    zeros = np.zeros(24, np.int32)
    ev = EMSEvaluator(backend=backend)
    times, stats = ev._day(req, marks, roads, zeros, zeros, actions, 0.)
    assert times[:, 1].tolist() == [3., 3.]
    assert stats[:, simulator._STATS.index("diversions")].tolist() == [1., 1.]
    # Without diversion, relocation starts when the 1 -> 0 leg actually lands.
    _, stats = ev._day(req[:1], marks[:1], roads, zeros, zeros, actions, 0.)
    assert stats[:, simulator._STATS.index("travel_seconds")].tolist() == [200., 300.]
    assert stats[:, simulator._STATS.index("drain_end")].tolist() == [28899., 28999.]


@pytest.mark.parametrize("backend", ("python", "c"))
def test_long_drain_suffix_conservation(mini, backend, monkeypatch):
    _, ctx = mini
    lib = _one_day(ctx, [3]*9)
    lib = replace(lib, days=(replace(lib.days[0], arrival=np.full(9, 55899)),))
    engine = EMSEvaluator(backend=backend)
    day, batches = engine._day, []

    def counted(*args, **kwargs):
        times, stats = day(*args, **kwargs)
        batches.append((len(args[5])-1, len(times)))
        return times, stats

    monkeypatch.setattr(engine, "_day", counted)
    forward = engine.eval_batch(ctx, [1846, 175], [0], library=lib)
    assert batches == [(2, 1), (1, 1)]
    batches.clear()
    backward = engine.eval_batch(ctx, [175, 1846], [0], library=lib)
    assert batches == [(2, 0), (2, 2)]
    np.testing.assert_array_equal(forward.scalar_losses, backward.scalar_losses[::-1])
    for result in (forward, backward):
        assert result.calls_charged == result.aux_metrics["completed_calls"] == 2
        assert result.aux_metrics["retry_count"] == 1


@pytest.mark.parametrize("change", [
    dict(transport_prob=np.full(2, np.nan)), dict(transport_prob=np.array([.5, 1.1])),
    dict(scene_seconds=(np.array([np.inf]), np.ones(1))),
    dict(transport_seconds=(np.ones(2), np.array([]))),
    dict(hour_factor=np.full(24, np.inf)), dict(area_factor=np.zeros(24)),
    dict(travel_residuals=np.array([-1.])), dict(recovery_seconds=np.nan),
    dict(servers=np.full(24, 2**32+1, dtype=np.int64)),
])
def test_invalid_model_rejected_before_native_dispatch(mini, change, monkeypatch):
    model, ctx = mini
    ev = EMSEvaluator(backend="c")
    monkeypatch.setattr(ev, "_day", lambda *a, **kw: pytest.fail("unexpected dispatch"))
    bad = replace(ctx, policy_metadata=dict(ctx.policy_metadata, model=replace(model, **change)))
    with pytest.raises(ValueError, match="invalid EMS") as error:
        ev.eval_batch(bad, [0], [0])
    assert error.value.completed_calls == 0


def test_validation_cache_only_reuses_immutable_models(mini, monkeypatch):
    model, ctx = mini
    model = replace(model)  # fresh identity independent of previous tests
    positive = simulator._positive
    scans = []

    def counted(array, *args, **kwargs):
        if array is model.travel_residuals:
            scans.append(1)
        return positive(array, *args, **kwargs)

    monkeypatch.setattr(simulator, "_positive", counted)
    simulator._validate_model(model)
    simulator._validate_model(model)
    assert len(scans) == 1

    residuals = model.travel_residuals.copy()
    mutable = replace(model, travel_residuals=residuals)
    view = replace(model, travel_residuals=residuals.view())
    view.travel_residuals.flags.writeable = False
    simulator._validate_model(mutable)
    simulator._validate_model(view)
    residuals[-1] = np.nan
    frozen = replace(model, travel_residuals=np.frombuffer(residuals.tobytes(), float))
    ev = EMSEvaluator(backend="c")
    monkeypatch.setattr(ev, "_day", lambda *a, **kw: pytest.fail("unexpected dispatch"))
    for candidate in (mutable, view, frozen):
        bad = replace(ctx, policy_metadata=dict(ctx.policy_metadata, model=candidate))
        with pytest.raises(ValueError, match="invalid EMS travel model"):
            ev.eval_batch(bad, [0], [0])


def test_verify_all_selected_shifts_before_dispatch(mini, monkeypatch):
    _, ctx = mini
    ev = EMSEvaluator()
    valid = _one_day(ctx, [2]).days[0]
    invalid = replace(valid, zone=np.array([2**32 + 1]))
    lib = data.Library((valid, invalid), np.array([.5, .5]), "none", np.ones(24), 1.)
    monkeypatch.setattr(ev, "_day", lambda *a, **kw: pytest.fail("unexpected dispatch"))
    with pytest.raises(ValueError, match="invalid marked shift") as error:
        ev.eval_batch(ctx, [0, 1, 2, 3], range(16), library=lib)
    assert error.value.completed_calls == 0 and error.value.wall_seconds > 0
    with pytest.raises(ValueError, match="library"):
        ev.eval_batch(ctx, [0], [0], library=replace(lib, probabilities=np.array([2., -1.])))


@pytest.mark.parametrize("backend", ("python", "c"))
def test_partial_batch_deadline_and_failed_ledger(mini, monkeypatch, backend):
    _, ctx = mini
    ev = EMSEvaluator(backend=backend)
    day = ev._day
    clock = [0]
    def stop_after_one(*args, **kwargs):
        if clock[0]:
            raise ValueError("interrupted second path")
        result = day(*args, **kwargs)
        clock[0] = 2**63-1
        return result

    monkeypatch.setattr(ev, "_day", stop_after_one)
    result = SIVARRace(range(4)).run(ctx, ev, 64)
    assert result.fallback.startswith("ValueError")
    assert result.calls_charged == 4 and result.unused_calls == 60
    stage, = result.log["stages"]
    assert stage["status"] == "failed" and stage["calls"] == 4 and stage["eval_seconds"] > 0
    clock[0] = 0
    monkeypatch.setattr(simulator, "perf_counter_ns", lambda: clock[0])
    with pytest.raises(TimeoutError) as error:
        ev.eval_batch(ctx, [0, 1], range(8), deadline_ns=2**63-1)
    assert error.value.completed_calls == 2 and error.value.wall_seconds > 0


def test_native_deadline_expires_inside_shift(mini, monkeypatch):
    _, ctx = mini
    # Bypass only the host check so the native monotonic clock sees expiry.
    monkeypatch.setattr(simulator, "perf_counter_ns", lambda: 0)
    with pytest.raises(TimeoutError) as error:
        EMSEvaluator(backend="c").eval_batch(ctx, [0, 1], [2, 3], deadline_ns=1)
    assert error.value.completed_calls == 0 and error.value.wall_seconds > 0


def test_reserve_override_and_fcfs_drain(mini):
    model, ctx = mini
    md = ctx.policy_metadata
    reserved = replace(ctx, policy_metadata=dict(md, reserve=md["stock"]))
    a = EMSEvaluator().eval_batch(reserved, [0], [0], library=_one_day(ctx, [5, 3]))
    assert a.aux_metrics["reserve_overrides"][0, 0] == 1
    assert a.aux_metrics["ordinary_delay"][0, 0] >= 600
    transported = replace(model, transport_prob=np.ones(2))
    overloaded = replace(ctx, policy_metadata=dict(md, model=transported))
    lib = _one_day(ctx, [3] * (model.fleet + 1))
    busy = EMSEvaluator().eval_batch(overloaded, [0], [0], library=lib)
    free = EMSEvaluator(unlimited_servers=True, offload_mean=15).eval_batch(
        overloaded, [0], [0], library=lib)
    assert busy.aux_metrics["offloads"][0, 0] == model.fleet + 1
    assert busy.aux_metrics["offload_wait"][0, 0] > 0
    assert free.aux_metrics["offload_wait"][0, 0] == 0
    assert busy.aux_metrics["drain_end"][0, 0] > 57600
    assert len(busy.weighted_ru_data[0][0][0]) == model.fleet + 1


def test_uniform_days_include_zero_mass_shifts(mini):
    _, ctx = mini
    empty, positive = (_one_day(ctx, [s]).days[0] for s in (5, 3))
    lib = data.Library((empty, positive), np.array([0., 1.]), "none", np.ones(24), .5)
    ev = EMSEvaluator()
    biased = ev.eval_batch(ctx, [0], range(12), library=lib)
    uniform = ev.eval_batch(ctx, [0], range(12), library=lib, mode="uniform")
    assert np.all(biased.aux_metrics["high_count"] == 1)
    zero = uniform.aux_metrics["high_count"] == 0
    assert zero.any() and not zero.all()
    assert np.isnan(uniform.scalar_losses[0, zero]).all()
    assert uniform.calls_charged == biased.calls_charged == 12


def test_g0_paired_truth_cache_and_resource_accounting(mini):
    _, ctx = mini
    policies = [0, 0, 1024, 0]
    risks, calls = g0_audit.truth_panels(ctx, EMSEvaluator(), policies, 7, rows=4)
    assert calls == 2 * 2 * 4
    assert set(risks) == set(policies)
    assert all(r.crossed >= r.within for r in risks.values())
    rates = g0_audit.resource_estimate(100., distinct=2, patients_per_trace=5, online_calls=128)
    for n in (16, 80):
        audit = rates[str(n)]
        truth = n * 48 * 2 * 2 * 4096
        total = truth + n * (6144 + 48 * 128)
        assert audit["truth_calls"] == truth and audit["total_calls"] == total
        assert audit["retained_truth_bytes"] == truth * (8 + 16 * 5)
        assert audit["kernel_cpu_hours"] == pytest.approx(total / 360000.)
    assert rates["16"]["mde_in_replay_sd"] > rates["80"]["mde_in_replay_sd"] > 0


def test_stress_costs_and_complete_schedule():
    # Nominal buys no paths. Aside from the clock cells the full grid costs
    # 211,472 online calls per origin when every stress stratum applies.
    costs = g0_audit.resource_estimate(1000., stress_cases=4*48, stress_distinct=3,
                                        clock_seconds_per_origin=1.)["16"]
    assert costs["online_calls"] == 16*48*211472
    assert costs["truth_calls"] == 16*48*(20+4*3)*2*4096
    assert costs["ordinary_calls"] == 16*48*4*3*4096
    assert costs["additional_clock_hours"] == pytest.approx(16*48/3600)


def test_source_graph_controls_and_validation_sensitivities(mini):
    model, ctx = mini
    links = g0_audit._rewire(model.corridors)
    assert links == g0_audit._rewire(model.corridors)
    assert len(set(links)) == 32 and set(links) != set(model.corridors)
    np.testing.assert_array_equal(np.bincount(np.ravel(links)), np.bincount(np.ravel(model.corridors)))
    audit = g0_audit.run_g0(model)
    assert audit["prefix_invariant"] and audit["calls_conserved"]
    assert audit["rewired_links"] == links
    assert audit["support_permutation"] == g0_audit.freeze_permutation("ems", ctx.feature_names)
    assert audit["hardware"]["cpu"] and audit["hardware"]["compiler"]
    assert audit["canary"]["method"] == "IncumbentNeighborDuel"
    assert audit["canary"]["includes_setup"] and audit["canary"]["includes_ru"]
    diagnostic = audit["source_headroom"][0]
    assert diagnostic["proxy_neighborhood"]["selected"] in np.argsort(ctx.proxy_scores, kind="stable")[:4]
    rank = diagnostic["ranking_controls"]
    assert rank["additional_calls"] == 3*8*8
    assert set(rank["results"]) == {"mutual_aid", "no_mutual_aid"}
    for families in rank["results"].values():
        assert set(families) == {"physical", "main_effects", "rewired"}
        for scopes in families.values():
            assert set(scopes) == {"all", "proxy_neighborhood"}
            assert set(scopes["proxy_neighborhood"]) == {"variance", "cvar"}
    validation = audit["calibration"]
    assert set(validation["sensitivities"]) == {"fleet_minus_10", "fleet_plus_10", "offload_15",
                                                "offload_40", "unlimited_servers"}
    assert validation["total_calls"] == 6*92*4


def test_checkpoint_identity_resume_and_planned_look(mini, tmp_path, monkeypatch):
    """Exercise both aggregation boundaries with cheap artificial portfolio means."""
    from metaprior_ems import phase0
    model, _ = mini
    with pytest.raises(PermissionError):
        phase0.run_stage(model, "confirmation", tmp_path)
    with pytest.raises(PermissionError):
        phase0.run_stage(replace(model, synthetic=False), "smoke", tmp_path)
    with pytest.raises(PermissionError):
        phase0.run_stage(model, "futility16", tmp_path)
    phase0._publish(tmp_path/"g0.json", dict(code_hash=phase0.code_hash(),
                    source_vintage=model.audit["source_vintage"], synthetic=True, passed=False,
                    load_q75=model.high_load_threshold,
                    canary=dict(p95_seconds={"128": 1., "256": 1.})))
    with pytest.raises(PermissionError):
        phase0.run_stage(model, "dev80", tmp_path)
    called = []
    setups = []
    def contexts(data, manifest):
        setups.append(manifest)
        return (), (), 0.
    monkeypatch.setattr(phase0, "_contexts", contexts)

    def fake_replay(source, targets, audit, replay, **kwargs):
        called.append(replay)
        return _ems_replay(kwargs["manifest"], replay)

    monkeypatch.setattr(phase0, "run_replay", fake_replay)
    for stage, n in (("futility16",16), ("dev80",80)):
        for i in (1,0):
            report = phase0.run_stage(model, stage, tmp_path, shard_index=i, num_shards=2)
        assert report["completed"] == n and not report["stop"]
        assert sorted(called) == list(range(n)) and len(setups) == n
        assert phase0.run_stage(model, stage, tmp_path, num_shards=2)["assigned"] == 0
    with pytest.raises(ValueError, match="identity"):
        phase0.run_stage(model, "futility16", tmp_path, num_shards=1)
    first = tmp_path/"shard-0000"/"replay-000.json"
    first.write_text(first.read_text().replace("30.0", "31.0"))
    with pytest.raises(ValueError, match="checksum"):
        phase0.run_stage(model, "dev80", tmp_path, num_shards=2)


def _ems_purchase(spec):
    name, calls = spec.name, spec.calls
    idx = int("/primary" in name or name.startswith("G3/"))
    stages = []

    def purchase(role, ids, rows):
        count = len(ids)*rows
        stages.append(dict(role=role, indices=ids, rows=rows, requested_calls=count,
                           calls=count, status="completed"))

    if name.endswith("/opt_design"):
        n = min(128, calls//16)
        depth = calls//(4*n)
        for r in range(2):
            purchase(f"design:{r}", list(range(1, n+1)), depth)
        purchase("duel", [0, 1], (calls-2*n*depth)//2)
    elif name.endswith("/batched"):
        purchase("timed-0", list(range(8)), 4)
    elif calls:
        purchase("duel", [0, 1], calls//2)
    d = dict(policy_idx=idx, calls_charged=calls, unused_calls=0, wall_seconds=.5,
             fallback=None, log=dict(stages=stages))
    if name in ("256/primary", "random"):
        d["challenger_idx"] = 1 if idx else 2
    if spec.clock_budget is not None:
        d.update(allowance_seconds=1., total_seconds=.5)
        if not name.endswith("/primary/clock"):
            d["unused_calls"] = None
    return d


def _ems_replay(manifest, replay):
    from metaprior_ems.inference import expected_battery, required_margins
    from metaprior_sivar.protocol import reused_decision
    battery = expected_battery(manifest, replay)
    g = 30. + replay % 3
    result = dict(replay_id=replay, synthetic=manifest.synthetic,
                  protocol_sha256=manifest.sha256, battery=battery,
                  margins=required_margins(manifest), origins={}, archive_calls=6144,
                  research_archive_calls=0, depth_archives={}, truth_rows=manifest.truth_rows,
                  archive_cpu_seconds=0., clock_caps={"128": 1., "256": 1.})
    purchases = {d.name: _ems_purchase(d) for d in manifest.expected_decisions if not d.reuse}
    online = sum(d["calls_charged"] for d in purchases.values())

    def risk(value):
        return dict(within=value, crossed=value, ordinary_delay=value, disagreement=0.)

    for origin in manifest.expected_origins:
        cells = set(result["margins"]).union(manifest.horizons, manifest.secondary)
        if origin not in manifest.high_origins:
            cells = {k for k in cells if "/high_load" not in k}
        decisions = purchases.copy()
        if origin in manifest.high_origins:
            for b in (128, 256):
                decisions[f"G3/{b}/high_load"] = reused_decision(decisions, f"{b}/primary")
        panels = {law: {"0": risk(100+g), "1": risk(100.)} for law in ("base", "fleet", "offload")}
        panels["base"]["2"] = risk(100+g)
        result["origins"][origin] = dict(
            setup_seconds=0., decisions=decisions, panel_risks=panels, online_calls=online,
            truth_calls=7*2*manifest.truth_rows, ordinary_calls=6*manifest.truth_rows,
            contrasts=dict.fromkeys(cells, [g, g]), catastrophe=False,
            timeouts=dict.fromkeys(manifest.expected_timeout_keys, False))
    return result


def test_ems_manifest_rejects_incomplete_calendar_and_contrasts():
    from metaprior_ems import inference
    ids = data.origin_ids("dev")
    manifest = inference.protocol_manifest(ids[:3])
    assert len(manifest.expected_origins) == 48
    record = _ems_replay(manifest, 0)
    inference.validate_checkpoint(record, manifest)
    row = record["origins"][ids[0]]
    forged = replace(manifest, expected_origins=ids[:1], high_origins=ids[:1])
    with pytest.raises(ValueError):
        inference.validate_checkpoint(_ems_replay(forged, 0), forged)
    partial = dict(record, origins={ids[0]: row})
    with pytest.raises(ValueError):
        inference.summarize([partial]*80, manifest=manifest, futility=False)
    for key in ("G1/128/delayed/opt_design", "G2/cold_var_only", "G3/128/high_load"):
        value = row["contrasts"].pop(key)
        with pytest.raises(ValueError):
            inference.validate_checkpoint(record, manifest)
        row["contrasts"][key] = value
    row["timeouts"].clear()
    with pytest.raises(ValueError, match="timeout"):
        inference.validate_checkpoint(record, manifest)
    row["contrasts"] = {"G1/test": [30., 30.]}
    with pytest.raises(ValueError):
        inference.summarize([record]*80, manifest=manifest, futility=False)


@pytest.mark.parametrize("attack", ["zero_work", "opt_design", "budget", "stage", "truth",
                                    "panel", "timeout", "alias", "archive"])
def test_ems_checkpoint_rejects_forged_execution(attack):
    from metaprior_ems import inference
    from metaprior_sivar.protocol import verify_smoke_calls
    manifest = inference.protocol_manifest(data.origin_ids("dev")[:3], synthetic=attack != "zero_work")
    record = _ems_replay(manifest, 0)
    inference.validate_checkpoint(record, manifest)
    row = record["origins"][manifest.expected_origins[0]]
    decisions = row["decisions"]
    if attack == "zero_work":
        record["archive_calls"] = 0
        for cell in record["origins"].values():
            cell.update(decisions={}, panel_risks={}, truth_calls=0, online_calls=0, ordinary_calls=0)
    elif attack == "opt_design":
        row["online_calls"] -= decisions.pop("128/delayed/opt_design")["calls_charged"]
    elif attack == "budget":
        decision = decisions["128/primary"]
        decision["log"]["stages"][0].update(calls=126, rows=63, requested_calls=126)
        decision["calls_charged"] = 126
        row["online_calls"] -= 2
    elif attack == "stage":
        decisions["256/clock/H64/opt_design"]["log"]["stages"][0]["rows"] += 1
    elif attack == "truth":
        row["truth_calls"] -= 2*manifest.truth_rows
    elif attack == "panel":
        row["panel_risks"]["base"]["3"] = row["panel_risks"]["base"]["1"]
        row["truth_calls"] += 2*manifest.truth_rows
    elif attack == "timeout":
        decisions["128/primary/clock"]["fallback"] = "TimeoutError"
    elif attack == "alias":
        decisions["G3/256/high_load"]["policy_idx"] = 0
    else:
        record["archive_calls"] -= 1
    with pytest.raises(ValueError):
        inference.validate_checkpoint(record, manifest)
    with pytest.raises(ValueError):
        verify_smoke_calls(record, manifest)


@pytest.mark.parametrize("label", ["G1/128/delayed/opt_design", "G1/256/clock/H64/persistent",
                                   "G2/challenger", "G3/128/high_load", "G3/256/fleet/delay",
                                   "G3/128/permuted", "secondary/mean_score", "horizon/128/H1/saa"])
def test_ems_reconstructs_gains_for_every_family(label):
    from metaprior_ems import inference
    manifest = inference.protocol_manifest(data.origin_ids("dev")[:3])
    record = _ems_replay(manifest, 0)
    row = record["origins"][manifest.expected_origins[0]]
    row["contrasts"][label] = [30., 30.000000002]
    with pytest.raises(ValueError, match="disagree"):
        inference.validate_checkpoint(record, manifest)


def test_ems_high_load_reuses_primary_and_permuted_shares_base_panels(monkeypatch):
    from types import SimpleNamespace
    from metaprior_ems import phase0
    from metaprior_sivar.metrics import PanelRisk
    from metaprior_sivar.sivar_race import RaceResult
    from metaprior_sivar.streams import Stream

    c = SimpleNamespace(origin_id="2023-01-12", incumbent_idx=0)
    base = object()
    actions = {"128/primary": 768, "256/primary": 4}
    row = dict(decisions={key: dict(policy_idx=idx) for key, idx in actions.items()},
               contrasts={}, truth_calls=0, ordinary_calls=0, catastrophe=False)
    supports = {"primary": (13, 22, 46, 50), "permuted": (0, 1, 2, 3)}
    battery = {s: {"eligible": [c.origin_id], "128": c.origin_id, "256": c.origin_id}
               for s in ("high_load", "permuted", "fleet", "offload")}
    base_runs, panels, ordinary = [], [], []

    def select(self, context, evaluator, budget, *, replay_id, study_id):
        if evaluator is base:
            base_runs.append((budget, self.support, study_id))
            idx = 768 if budget == 128 else 6  # one cached policy, one new policy
        else:
            idx = 4
        return RaceResult(idx, budget, 0, None, 1., 0., None, {})

    def truth(context, evaluator, ids, replay, rows, *, study_id):
        panels.append((evaluator, set(ids), study_id))
        return {i: PanelRisk(float(i), float(i+1), 0.) for i in ids}, len(ids)*2*rows

    def uniform(self, evaluator, context, ids, keys, *, mode):
        assert mode == "uniform"
        if evaluator is base:
            ordinary.append((ids, keys))
        calls = len(ids)*len(keys)
        self.calls += calls
        return SimpleNamespace(calls_charged=calls, aux_metrics={
            "ordinary_delay": np.zeros((len(ids), len(keys)))})

    monkeypatch.setattr(SIVARRace, "run", select)
    monkeypatch.setattr(phase0, "truth_panels", truth)
    monkeypatch.setattr(phase0.decoder.ResearchLedger, "buy", uniform)
    phase0._score(c, base, 1, row, {}, supports, battery, 16, actions,
                  {"base": ("128/primary", "256/primary")})
    assert base_runs == [(b, supports["permuted"], "p4v2") for b in (128, 256)]
    assert len(panels) == 3 and panels[0] == (base, {0, 4, 6, 768}, "p4v2")
    assert ordinary == [([0, 4, 6, 768], Stream("p4v2", "ems", c.origin_id, 1, "ordinary").keys(16))]
    for b in (128, 256):
        decision = row["decisions"][f"G3/{b}/high_load"]
        idx = actions[f"{b}/primary"]
        assert decision["policy_idx"] == idx and decision["calls_charged"] == 0
        assert row["contrasts"][f"G3/{b}/high_load"] == [-idx-1, -idx]
    assert row["contrasts"]["G3/128/permuted"] == row["contrasts"]["G3/128/high_load"]
    assert row["truth_calls"] == 2*16*(4+2+2) and row["ordinary_calls"] == 16*(4+2+2)
