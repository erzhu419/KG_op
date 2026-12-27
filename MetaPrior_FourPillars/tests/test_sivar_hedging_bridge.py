"""Offline integration checks for the financial replay and GIS staging helper."""
from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from metaprior_hedging import data_custodian as data, phase0, simulator, whitebox_controls
from metaprior_hedging.adapter import TrackEvaluator
from metaprior_sivar import EvalBatchResult, baselines, phase0 as shared
from metaprior_sivar.protocol import DEPTHS, freeze_permutation, permuted_support, verify_smoke_calls
from metaprior_sivar.streams import Stream


ENTRY = "metaprior_sivar.phase0:run_replay"


def test_smoke_archive_budgets_panels_stresses_and_resume(tmp_path, monkeypatch):
    # Use a deliberately expired online clock. Advance still receives actual
    # archive CPU/H. Avoid the 440 canary trials in this offline integration test.
    monkeypatch.setattr(phase0, "source_canary", lambda *args: {
        str(b): dict(cap_seconds=1e-9) for b in (128, 256)})
    monkeypatch.setattr(data, "_acquire", lambda *_: pytest.fail("unexpected French data read"))
    smoke = phase0.run_smoke(ENTRY, tmp_path)
    assert not smoke["resumed"] and not smoke["eligible_for_dev"]
    assert smoke["calls_conserved"] and smoke["manifest_validated"]
    path = Path(smoke["checkpoint"])
    payload = path.read_bytes()
    result = json.loads(payload)["result"]
    assert result["archive_calls"] == 24 * 256
    assert set(result["supports"]) == {
        "primary", "mean", "random", "signed", "multitask", "log_variance", "unnormalized",
        "joint_mean_var", "permuted"}
    assert all(len(set(s)) == 4 for s in result["supports"].values())
    assert len(result["origins"]) == 1
    origin, row = next(iter(result["origins"].items()))
    decisions = row["decisions"]
    manifest = phase0.protocol_manifest([origin], [origin], synthetic=True)
    with pytest.raises(ValueError, match="stage count"):
        decisions["primary/256"]["calls_charged"] += 1
        verify_smoke_calls(result, manifest)
    decisions["primary/256"]["calls_charged"] -= 1
    assert result["truth_rows"] == 16
    assert result["truth_calls"] == 32 * sum(map(len, row["panel_risks"].values()))
    assert result["online_calls"] == sum(d["calls_charged"] for d in decisions.values())
    assert set(row["panel_risks"]) == {"base", "double_cost", "maint_25"}
    assert set(result["g2_gains_bp"]) == {
        "cold", "one_shot", "random", "mean", "signed", "multitask", "challenger",
        "duel96", "mean_score", "unnormalized", "log_variance", "cold_var_only",
        "joint_mean_var", "no_protection", "frozen_sign"}
    assert result["hardware"]["cpu"] and result["hardware"]["compiler"]
    assert result["research_setup"] == "measured per replay"
    assert result["permutation_sha256"] == json.loads(payload)["fixture"]["manifest"][
        "support_permutation"]["sha256"]
    for name in ("joint_mean_var", "no_protection", "frozen_sign", "cold_var_only"):
        assert decisions[name]["fallback"] is None and decisions[name]["calls_charged"] == 256
    assert [s["rows"] for s in decisions["duel96"]["log"]["stages"]] == [4, 96]
    assert [s["rows"] for s in decisions["one_shot"]["log"]["stages"]] == [16]
    assert result["g2_gains_bp"]["cold"] == result["g1_gains_bp"]["delayed/256/cold"]
    risks = row["panel_risks"]["base"]
    p, q = (str(decisions[name]["challenger_idx"]) for name in ("primary/256", "random"))
    assert result["g2_gains_bp"]["challenger"] == (
        0 if p == q else risks[q]["within"] - risks[p]["crossed"])
    for budget in (128, 256):
        assert decisions[f"primary/{budget}"]["calls_charged"] == budget
        assert result["timeouts"][str(budget)] == 1
        assert decisions[f"timed_primary/{budget}"]["policy_idx"] == 0
        for h in baselines.HORIZONS:
            access = "delayed" if h == np.inf else f"advance_H{h}"
            methods = ("nominal", *phase0.DIRECT) + (("persistent",) if h == 4 else ())
            for method in methods:
                key = f"{access}/{budget}/{method}"
                d = decisions[key]
                assert d["fallback"] is None
                assert d["calls_charged"] == (0 if method == "nominal" else budget + int(6144 // h))
                assert result["horizon_gains_bp"][f"H{h}/{budget}/{method}"] == row["horizon"][
                    f"H{h}/{budget}/{method}"][0]
                if h in (4, 64, np.inf):
                    assert key in result["g1_gains_bp"] and "timed_"+key in result["g1_gains_bp"]
            if h in (4, 64, np.inf):
                timed = decisions[f"timed_{access}/{budget}/batched"]
                assert timed["unused_calls"] is None
                assert timed["allowance_seconds"] == pytest.approx(
                    1e-9 + result["archive_cpu_seconds"] / h)
                history = f"timed_{access}/{budget}/hist_enum"
                assert history in manifest.expected_g1_contrasts and history in row["g1"]
                assert decisions[history]["allowance_seconds"] == timed["allowance_seconds"]
                assert decisions[history]["unused_calls"] is None
                assert decisions[history]["wall_seconds"] >= 0
                assert f"{access}/{budget}/hist_enum" not in decisions
        for stress in ("high_vol", "permuted", "double_cost", "maint_25"):
            key = f"{budget}/{stress}"
            assert result["battery"][key] == dict(eligible=[origin], drawn_origin=origin)
            cell = result["g3"][key]
            law = stress if stress in ("double_cost", "maint_25") else "base"
            scores = row["panel_risks"][law]
            idx = str(row["g3"][key]["policy_idx"])
            harm = 0 if idx == "0" else scores[idx]["crossed"] - scores["0"]["within"]
            assert cell["harm_bp"] == harm
            assert cell["catastrophe"] == (harm > 50)
            assert cell["net_return_harm_bp"] == scores["0"]["mean_pnl_bp"] - scores[idx]["mean_pnl_bp"]

    monkeypatch.setattr(data, "synthetic_panel", lambda: pytest.fail("recomputed completed replay"))
    assert phase0.run_smoke(ENTRY, tmp_path)["resumed"]
    assert path.read_bytes() == payload and not (tmp_path / "g0.json").exists()
    for family, cell in (("g1_gains_bp", "advance_H4/128/persistent"),
                         ("g1_gains_bp", "timed_advance_H64/256/batched"),
                         ("g2_gains_bp", "challenger"), ("g3", "128/maint_25")):
        partial = {**result, family: result[family].copy()}
        del partial[family][cell]
        with pytest.raises(ValueError, match="Incomplete"):
            phase0._validated_gains(partial, manifest)


def test_timed_historical_enumeration_complete_and_interrupted(monkeypatch):
    panel = data.synthetic_panel()
    ev = TrackEvaluator(panel)
    origin = data.origins(panel, "source")[0]
    c = ev.context(origin)
    past = data.history(panel, origin)
    run = ev.historical_enumeration().run
    native = simulator.simulate_batch
    losses = []

    def measured(policies, paths, baskets, **options):
        assert options["deadline_ns"] > 0
        np.testing.assert_array_equal(policies, c.policy_metadata["policies"])
        np.testing.assert_array_equal(paths, past.reshape(21, 60, 55))
        np.testing.assert_array_equal(options["initial_rf"], np.r_[0., past[59:-1:60, -1]])
        out = native(policies, paths, baskets, **options)
        losses.append(out["loss_bp"])
        return out

    monkeypatch.setattr(simulator, "simulate_batch", measured)
    result = run(c, ev, sys.maxsize, track="hedging", timeout=30.)
    assert result.fallback is None and len(losses) == 1
    assert result.policy_idx == whitebox_controls.empirical_cvar(losses[0]).argmin()
    assert result.calls_charged == 2048 * 21 and 0 < result.wall_seconds < 30.
    stage, = result.log["stages"]
    assert stage["role"] == "hist_enum" and stage["indices"] == list(range(2048))
    assert stage["rows"] == 21 and stage["calls"] == result.calls_charged

    def interrupted(*args, **kwargs):
        error = TimeoutError("injected historical clock expiry")
        error.completed_calls = 2049
        raise error

    monkeypatch.setattr(simulator, "simulate_batch", interrupted)
    partial = run(c, ev, sys.maxsize, track="hedging", timeout=30.)
    assert partial.policy_idx == c.incumbent_idx and partial.fallback.startswith("Timeout")
    assert partial.calls_charged == partial.log["stages"][0]["calls"] == 2049
    assert partial.log["stages"][0]["status"] == "failed"


def test_hedging_proxy_and_residual_offsets_are_in_basis_points(monkeypatch):
    panel = data.synthetic_panel()
    ev = TrackEvaluator(panel, replay=8)
    origin = data.origins(panel, "source")[1]
    c = ev.context(origin)
    past = data.history(panel, origin)
    basket = whitebox_controls.basket_returns(past, ev.baskets)
    book = past[:, :49].mean(axis=1)
    assert 100 < c.proxy_scores.min() < c.proxy_scores.max() < 1000
    for i in (0, 600, 1500, 2047):
        w, band, reset = np.split(c.policy_metadata["policies"][i, :36], 3)
        tracking = book - basket @ w
        mean_loss = -60 * (tracking.mean() + w.sum() * past[:, -1].mean())
        order = band * reset
        hits = 60 * basket.var(axis=0, ddof=1) * (w / band)**2
        fees = (2 * (.00001 + .0005 * w + .001 * w**2).sum()
                + 60 * .005 / 252 * (.15 + w.sum())
                + hits @ (.00001 + .0005 * order + .001 * order**2))
        tail = 2.0627 * np.sqrt(60 * tracking.var(ddof=1))
        assert c.proxy_scores[i] == pytest.approx((mean_loss + tail + fees) * 10000.)

    # Hold the realized calibration data and site selection fixed, varying only
    # the residual offset used by the registered cross-fitted comparator.
    crossfit = baselines.crossfit_risk
    differences = {}

    def measure(context, x, sites, batch, model):
        fitted = crossfit(context, x, sites, batch, model)
        zeroed = replace(context, proxy_scores=np.zeros(context.menu_size))
        differences[model] = np.max(abs(fitted - crossfit(zeroed, x, sites, batch, model)))
        return fitted

    monkeypatch.setattr(baselines, "crossfit_risk", measure)
    for model in ("es", "mean_scale"):
        race = baselines.NominalSeededResidualRiskRace(.25, model)
        out = race.run(c, ev, 256, track="hedging", replay_id=8)
        assert out.fallback is None and differences[model] > 1.


def test_truth_deduplication_crn_and_replay_isolation():
    panels = []

    def evaluate(context, ids, keys):
        assert ids == [1, 4] and len(keys) == 4096
        panels.append(keys)
        losses = np.array(ids)[:, None] + np.arange(len(keys))
        return EvalBatchResult(losses, None, {"mean_pnl_bp": -losses.mean(1)}, losses.size, 0.)

    c = SimpleNamespace(origin_id="2011-01-03")
    for replay in (0, 1):
        _, log, charged = shared._truth(c, SimpleNamespace(eval_batch=evaluate), [4, 1, 1],
                                       replay, "hedging", 4096)
        assert charged == 2 * 2 * 4096 and set(log) == {"1", "4"}
        for role in ("duel", "calibration", "challenger"):
            online = Stream("p4v2", "hedging", c.origin_id, replay, role).keys(64)
            assert set(online).isdisjoint(k for panel in panels for k in panel)
    assert len({k for panel in panels for k in panel}) == 4 * 4096


def test_reset_boundary_empty_stratum_and_seals(monkeypatch):
    panel = data.synthetic_panel()
    ev = TrackEvaluator(panel)
    src, dev = data.origins(panel, "source"), data.origins(panel, "dev")
    template = ev.context(src[0])
    source = [replace(template, origin_id=o.origin_id) for o in src]
    targets = [replace(template, origin_id=o.origin_id, split="dev") for o in dev[:5]]
    mapping = freeze_permutation("hedging", template.feature_names)
    audit = dict(manifest=dict(data=panel.metadata, support_permutation=mapping, clock={
        str(b): dict(cap_seconds=.01) for b in (128, 256)}), summary=dict(trailing_vol_q75=1.))
    with pytest.raises(PermissionError):
        shared.run_replay(0, source, [replace(targets[0], split="confirmation")], ev, audit)
    with pytest.raises(ValueError, match="chronological"):
        shared.run_replay(0, source, targets[::-1], ev, audit)
    assert ev.stressed("double_cost").cost_multiplier == 2 and ev.cost_multiplier == 1
    assert ev.stressed("maint_25").maint_frac == .25 and ev.maint_frac == .20
    blocks = []

    def collect(c, evaluator, variants, replay, track, result, caps, persistent):
        blocks.append(persistent)
        return {}

    monkeypatch.setattr(shared, "_origin", collect)
    monkeypatch.setattr(shared, "_archive", lambda *_: {})
    monkeypatch.setattr(shared, "_summarize", lambda *_: None)
    result = shared.run_replay(0, source, targets, ev, audit)
    assert all(block is blocks[0] for block in blocks[:4])
    assert len(set(blocks[0].values()) | set(blocks[4].values())) == 8
    assert result["battery"]["128/high_vol"] == {"eligible": [], "drawn_origin": None}
    for name, draw in result["battery"].items():
        if "high_vol" not in name:
            assert draw["drawn_origin"] in draw["eligible"]


def test_roads_dry_run_and_download_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_ems_roads as roads

    dest = tmp_path / "dry"
    monkeypatch.setattr(roads.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("network"))
    roads.main(["--output-dir", str(dest), "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["vintage"] == "2021-08-31" and not dest.exists()
    assert set(plan["sources"]) == {"lion", "modzcta"}
    assert roads.borough_for_zip("10463") == "BRONX"
    assert roads.borough_for_zip("11004") == "QUEENS"
    assert roads.borough_for_zip("10314") == "RICHMOND / STATEN ISLAND"
    with pytest.raises(ValueError):
        roads.borough_for_zip("99999")

    part, path = tmp_path / "file.part", tmp_path / "file"
    part.write_bytes(b"abc")
    digest = hashlib.sha256(b"abcdef").hexdigest()

    def resume(request, timeout):
        assert request.get_header("Range") == "bytes=3-"
        response = BytesIO(b"def")
        response.status = 206
        response.headers = {"Content-Range": "bytes 3-5/6"}
        return response

    monkeypatch.setattr(roads.urllib.request, "urlopen", resume)
    roads._download("https://example.invalid/", path, digest)
    assert path.read_bytes() == b"abcdef" and not part.exists()
    roads._download("https://example.invalid/", path, digest)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        roads._download("https://example.invalid/", path, digest)


def test_roads_assignments_are_order_invariant(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import prepare_ems_roads as roads
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import box

    areas = gpd.GeoDataFrame(
        dict(modzcta=["10463", "11208", "10314", "99999"], pop_est=[20, 30, 5, 0]),
        geometry=[box(i, 0, i+1, 1) for i in range(4)], crs=2263)
    streets = gpd.GeoDataFrame(dict(LZip=["10463", "11208", "11208"], LBoro=[1, 4, 4],
                                    RZip=["10463", "11208", "10463"], RBoro=[2, 3, 2]))
    for order in (streets, streets.iloc[::-1]):
        frame, audit = roads._polygons(areas, order)
        assert dict(zip(frame.zipcode, frame.borough)) == {
            "10463": "BRONX", "11208": "QUEENS", "10314": "RICHMOND / STATEN ISLAND"}
        assert audit["prefix_fallback"] == ["10314"]
        assert audit["excluded_unpopulated"] == 1
        assert set(audit["cross_borough"]) == {"10463", "11208"}


@pytest.mark.parametrize("track", ["hedging", "ems"])
def test_frozen_intervention_independent_signs_and_paid_depths(track):
    from metaprior_sivar import decoder, OperationalContext

    class Track:
        def __init__(self):
            self.seen = set()

        def eval_batch(self, context, indices, keys):
            assert not self.seen.intersection(keys)
            self.seen.update(keys)
            y = np.array([[key % 101 for key in keys]], float) + indices[0]
            return EvalBatchResult(y, None, {}, y.size, 0.)

    x = np.random.default_rng(7).normal(size=(200, 9))
    ids = tuple("abcdefghi")
    c = OperationalContext("source", "source", len(x), x, ids, x[:, 0], (1, 2))
    mapping = json.loads(json.dumps(freeze_permutation(track, ids)))
    with pytest.raises(ValueError):
        permuted_support(dict(mapping, sha256="forged"), track, ids, (1,))
    with pytest.raises(ValueError):
        permuted_support(mapping, track, ids[::-1], (1,))
    ev = Track()
    for replay in (0, 1):
        tasks = decoder.buy_archive([c], ev, replay, track=track)
        primary = decoder.decode(tasks)
        controls = decoder.archive_controls(tasks, primary, ev, replay, track, mapping, DEPTHS)
        assert controls["permutation_sha256"] == mapping["sha256"]
        assert controls["supports"]["permuted"] == tuple(mapping["order"][j]
                                                        for j in primary.support())
        assert controls["research_archive_calls"] == 4 * 256
        assert len(ev.seen) == (replay+1)*5*256
        assert controls["frozen_sign"] == np.sign(
            primary.projections.mean((0, 1))[list(primary.support())]).tolist()
        assert set(controls["depth_archives"]) == {"depth_2", "depth_4", "depth_16", "depth_32"}
        assert len(controls["supports"]["joint_mean_var"]) == 4
        counts = controls["sign_replication"]["independent_halves"]
        np.testing.assert_array_equal(np.sum(list(counts.values()), axis=0), np.ones(len(ids)))


def test_finance_measures_setup_per_replay(monkeypatch, tmp_path):
    """Exercise orchestration with a synthetic calendar and no real data or executions."""
    panel = data.synthetic_panel()
    panel.metadata["archives"] = {}
    ev = TrackEvaluator(panel)
    manifest = dict(data={"archives": {}}, trailing_vol_q75=.01, clock={},
                    reference_sha256=ev.reference.digest)
    monkeypatch.setattr(phase0, "require_g0", lambda _: dict(
        manifest_sha256="fixture", manifest=manifest))
    monkeypatch.setattr(data, "load_panel", lambda *args, **kwargs: panel)
    measured = []

    def timed_context(self, origin):
        measured.append((self.replay, origin.origin_id))
        return origin

    def replay(**kwargs):
        assert len(kwargs["dev_contexts"]) == 28 and len(kwargs["source_contexts"]) == 24
        return {}

    def shard(root, stage, index, total, run_id, callback, *, manifest, clock=None):
        assert clock == {}
        for i in (0, 1):
            result = callback(i)
            assert result["protocol_sha256"] == manifest.sha256
            assert [o for r, o in measured if r == i] == [
                o.origin_id for split in ("source", "dev") for o in data.origins(panel, split)]

    monkeypatch.setattr(TrackEvaluator, "context", timed_context)
    monkeypatch.setattr(phase0, "resolve_runner", lambda _: replay)
    monkeypatch.setattr(phase0, "run_shard", shard)
    args = SimpleNamespace(sivar_runner=ENTRY, stage="futility16", data_dir=tmp_path,
                           shard_index=0, num_shards=1, source_depths=())
    phase0.run_development(args, tmp_path)
    assert len(measured) == 2*(24+28)
