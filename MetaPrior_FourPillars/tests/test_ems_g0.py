"""Offline checks on generated CAD rows and marked shifts only."""
from dataclasses import replace
from io import BytesIO
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from metaprior_ems import data_custodian as data
from metaprior_ems import g0_audit
from metaprior_ems.geography import road_matrix
from metaprior_ems.menu_and_features import build_context
from metaprior_ems.simulator import EMSEvaluator, _local_hours, c_available
from metaprior_sivar.metrics import weighted_ru_cvar


@pytest.fixture(scope="module")
def mini():
    model = data.synthetic_mini()
    return model, build_context(model, "2022-01-01")


def test_seal_before_io_or_generation(mini, tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("unexpected network request")

    monkeypatch.setattr(data.urllib.request, "urlopen", no_network)
    with pytest.raises(PermissionError):
        data.origin_ids("confirmation")
    with pytest.raises(PermissionError):
        data.stage_year(tmp_path, 2024)
    with pytest.raises(PermissionError):
        data.load_staged(tmp_path, through_year=2024)
    assert not list(tmp_path.iterdir())
    _, ctx = mini
    with pytest.raises(PermissionError):
        EMSEvaluator().eval_batch(replace(ctx, split="confirmation"), [0], [1])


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


def test_calendar_prefix_and_size_bias(mini):
    model, ctx = mini
    assert len(data.origin_ids("source")) == 24
    assert len(data.origin_ids("dev")) == 48
    assert len(model.source_days) == 273 and len(model.validation_days) == 92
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


def test_borough_contiguity_and_directed_routes():
    # Physical adjacency is a chain. A one-way ring supplies the road times.
    zips = {str(i): {"borough": str(i // 6), "node": i,
                     "neighbors": [str(i+1)] if i < 29 else []} for i in range(30)}
    roads = dict(vintage="2021-01-01", zips=zips,
                 arcs=[(i, (i+1) % 30, 10., "W") for i in range(30)])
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
    # 191,776 online calls per origin when every stress stratum applies.
    costs = g0_audit.resource_estimate(1000., stress_cases=4*48, stress_distinct=3,
                                        clock_seconds_per_origin=1.)["16"]
    assert costs["online_calls"] == 16*48*191776
    assert costs["truth_calls"] == 16*48*(20+4*3)*2*4096
    assert costs["ordinary_calls"] == 16*48*4*3*4096
    assert costs["additional_clock_hours"] == pytest.approx(16*48/3600)


def test_checkpoint_identity_resume_and_planned_look(mini, tmp_path, monkeypatch):
    """Exercise both aggregation boundaries with cheap artificial portfolio means."""
    from metaprior_ems import phase0
    model, _ = mini
    with pytest.raises(PermissionError):
        phase0.run_stage(model, "confirmation", tmp_path)
    with pytest.raises(PermissionError):
        phase0.run_stage(model, "futility16", tmp_path)
    phase0._publish(tmp_path/"g0.json", dict(code_hash=phase0.code_hash(),
                    source_vintage=model.audit["source_vintage"], synthetic=True, passed=False))
    with pytest.raises(PermissionError):
        phase0.run_stage(model, "dev80", tmp_path)
    called = []
    monkeypatch.setattr(phase0, "_contexts", lambda data: ((), (), 0.))

    def fake_replay(source, targets, audit, replay, **kwargs):
        called.append(replay)
        g = 30.+replay%3
        row = dict(contrasts={"G1/test": [g, g]}, timeouts={"clock":False}, catastrophe=False)
        return dict(replay_id=replay, origins={"2023-01-02": row}, margins={"G1/test": 18.75})

    monkeypatch.setattr(phase0, "run_replay", fake_replay)
    for stage, n in (("futility16",16), ("dev80",80)):
        for i in (1,0):
            report = phase0.run_stage(model, stage, tmp_path, shard_index=i, num_shards=2)
        assert report["completed"] == n and not report["stop"]
        assert sorted(called) == list(range(n))
        assert phase0.run_stage(model, stage, tmp_path, num_shards=2)["assigned"] == 0
    with pytest.raises(ValueError, match="identity"):
        phase0.run_stage(model, "futility16", tmp_path, num_shards=1)
    first = tmp_path/"shard-0000"/"replay-000.json"
    first.write_text(first.read_text().replace("30.0", "31.0"))
    with pytest.raises(ValueError, match="checksum"):
        phase0.run_stage(model, "dev80", tmp_path, num_shards=2)
