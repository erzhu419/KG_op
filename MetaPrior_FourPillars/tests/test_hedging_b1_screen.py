"""Offline custody, causality and paired-purchase checks for the B1 screen."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.stats import t
from threadpoolctl import threadpool_limits

from metaprior_hedging import b1_source_screen as b1
from metaprior_hedging import data_custodian as data
from metaprior_hedging.whitebox_controls import projected_tracking_proxy
from metaprior_sivar.decoder import standardized
from metaprior_sivar.protocol import freeze_permutation, permuted_support
from metaprior_sivar.streams import Stream


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture(scope="module")
def panel():
    return data.synthetic_panel(end_year=2010)


@pytest.fixture(scope="module")
def prepared(panel):
    return b1.prepare_source(panel)


def test_panel_date_guard(panel):
    b1.guard_source("2010-12-31")
    with pytest.raises(PermissionError):
        b1.guard_source("2011-01-01")
    dates = panel.dates.copy()
    dates[-1] = np.datetime64("2011-01-01")
    with pytest.raises(PermissionError):
        b1.prepare_source(replace(panel, dates=dates))


@pytest.mark.parametrize("date,split", [
    ("2011-01-01", "source"), ("2011-01-03", "dev"), ("2018-01-02", "confirmation"),
])
def test_reject_future_origin_before_any_purchase(prepared, monkeypatch, date, split):
    ev, source = prepared
    bad = replace(source[7], origin_id=date, split=split)
    train = (*source[:7], bad)
    monkeypatch.setattr(ev, "eval_batch", lambda *a: pytest.fail("unexpected purchase"))
    monkeypatch.setattr(ev, "window", lambda *a: pytest.fail("unexpected history access"))
    with pytest.raises(PermissionError):
        b1.buy_archive(train, ev, 0)
    with pytest.raises(PermissionError):
        b1.filtered_moment_proxy(bad, ev)
    with pytest.raises(PermissionError):
        b1.ResidCVaRRace("full").run(bad, ev, 256, study_id="p4v2-b1", track="hedging")
    with pytest.raises(PermissionError):
        b1.run_replay((*source[:-1], bad), ev, 0)


def test_first_prefix_unchanged_by_future_histories(panel, prepared):
    ev, source = prepared
    origins = data.origins(panel, "source")
    assert len(source) == 24 and [c.origin_id for c in source] == [o.origin_id for o in origins]
    # Even the five embargoed sessions of the last warm-up origin can change.
    rows = panel.rows.copy()
    rows[origins[7].index - 5:, :49] *= 1.15
    other, changed = b1.prepare_source(replace(panel, rows=rows))
    assert all(ev.trailing_vol(a) != other.trailing_vol(b)
               for a, b in zip(source[8:], changed[8:]))
    archive = b1.buy_archive(source[:20], ev, 0)
    perturbed = b1.buy_archive(changed[:20], other, 0)
    for a, b in zip(archive[:8], perturbed[:8]):
        np.testing.assert_array_equal(a.indices, b.indices)
        np.testing.assert_array_equal(a.losses, b.losses)
        assert a.scenario_keys_sha256 == b.scenario_keys_sha256
    assert not np.array_equal(archive[8].losses, perturbed[8].losses)
    first = b1.fit_prefix(source[:8], archive[:8], ev, 0)
    second = b1.fit_prefix(changed[:8], perturbed[:8], other, 0)
    expected = np.quantile([ev.trailing_vol(c) for c in source[:8]], .75)
    assert first.prefix_q75 == second.prefix_q75 == expected
    assert first.supports == second.supports and first.hist_idx == second.hist_idx
    np.testing.assert_array_equal(first.lowrank, second.lowrank)

    menus = [standardized(c.features) for c in source[:8]]
    corr = [x.T @ standardized(c.proxy_scores) / len(x) for x, c in zip(menus, source)]
    top = np.argsort(-np.mean(np.square(corr), axis=0), kind="stable")[:4]
    np.testing.assert_array_equal(first.supports["b1_proxy_only_sup"], top)
    v = np.linalg.svd(np.vstack(menus), full_matrices=False)[2][:4].T
    np.testing.assert_allclose(first.lowrank @ first.lowrank.T, v @ v.T, atol=1e-11)
    names = source[0].feature_names
    perm = freeze_permutation("hedging", names)
    assert tuple(first.supports["b1_permuted_sup"]) == permuted_support(
        perm, "hedging", names, first.supports["b1_resid_cvar"])
    with pytest.raises(ValueError, match="prefix"):
        b1.fit_prefix(source[1:9], archive[1:9], ev, 0)
    with pytest.raises(ValueError, match="next four"):
        b1.evaluate_origin(source[7], ev, first)


def test_archive_has_two_independent_shared_panels_per_origin(prepared, monkeypatch):
    ev, source = prepared
    buy = ev.eval_batch
    receipts = []

    def record(c, ids, keys):
        batch = buy(c, ids, keys)
        receipts.append((c.origin_id, tuple(ids), tuple(keys), batch.calls_charged))
        return batch

    monkeypatch.setattr(ev, "eval_batch", record)
    archive = b1.buy_archive(source[:20], ev, 0)
    assert len(archive) == 20 and len(receipts) == 40
    for i, task in enumerate(archive):
        origin = source[i].origin_id
        rng = Stream("p4v2-b1", "hedging", origin, 0, "archive-crn:8").generator()
        ids = rng.integers(2048, size=32)
        np.testing.assert_array_equal(task.indices, ids)
        assert task.losses.shape == (32, 8)
        halves = receipts[2*i:2*i+2]
        for (name, sites, keys, calls), expected in zip(halves, ids.reshape(2, 16)):
            assert name == origin and sites == tuple(expected)
            assert len(keys) == 8 and calls == 128
            assert keys == tuple(rng.bit_generator.random_raw(8))
        assert len({key for _, _, keys, _ in halves for key in keys}) == 16


def test_centered_product_scores_and_flat_halves(prepared):
    ev, source = prepared
    archive = b1.buy_archive(source[:8], ev, 0)
    products = []
    flat = []
    for task in archive:
        proxy = task.context.proxy_scores[task.indices]
        residual = task.losses.max(axis=1) - proxy
        variance = task.losses.var(axis=1, ddof=1)
        halves = []
        for ix in (slice(16), slice(16, 32)):
            x, r, v = task.phi[ix], residual[ix], variance[ix]
            y = np.array([(r - r.mean()) / r.std(), (v - v.mean()) / v.mean()])
            halves.append(y @ (x - x.mean(axis=0)) / 16)
        products.append(halves[0] * halves[1])
        flat.append(replace(task, losses=np.repeat(proxy[:, None], 8, axis=1)))
    np.testing.assert_allclose(b1.archive_scores(archive), np.mean(products, axis=0), atol=1e-13)
    np.testing.assert_array_equal(b1.archive_scores(tuple(flat)), np.zeros_like(products[0]))
    tied = b1.fit_prefix(source[:8], tuple(flat), ev, 0)
    for arm in ("b1_resid_cvar", "b1_centered_var"):
        assert tuple(tied.supports[arm]) == (0, 1, 2, 3)


def test_filtered_proxy_preserves_original_menu(prepared, monkeypatch):
    ev, source = prepared
    c = source[8]
    policies = c.policy_metadata["policies"].copy()
    proxy = c.proxy_scores.copy()
    past = ev.window(c)
    filter_window = data.filter_window
    filtered = filter_window(past, vol_filter=data.VOL_FILTER)
    expected = projected_tracking_proxy(filtered, ev.baskets).score(policies)
    seen = []

    def observe(window, *, vol_filter):
        np.testing.assert_array_equal(window, past)
        seen.append(vol_filter)
        return filter_window(window, vol_filter=vol_filter)

    monkeypatch.setattr(data, "filter_window", observe)
    monkeypatch.setattr(ev, "eval_batch", lambda *a: pytest.fail("proxy bought paths"))
    idx = b1.filtered_moment_proxy(c, ev)
    assert seen == [data.VOL_FILTER] and 0 <= idx < 2048
    assert idx == expected.argmin()
    assert c.incumbent_idx == 0
    np.testing.assert_array_equal(c.policy_metadata["policies"], policies)
    np.testing.assert_array_equal(c.proxy_scores, proxy)


def test_history_ranks_recurring_ids_across_origins(prepared):
    ev, source = prepared
    tasks = b1.buy_archive(source[:2], ev, 0)
    archive = []
    for k, task in enumerate(tasks):
        ids = np.arange(32) + 100 * (k + 1)
        # A unique winner appears twice on one origin only. Among the recurring
        # IDs, 9 beats 7 and ties 11. The smaller ID wins the tie.
        ids[:6] = [100 + k, 100 + k, 0, 11, 9, 7]
        losses = np.arange(32., dtype=float)
        losses[:6] = [-10, -10, -15, -5, -5, -4]
        archive.append(replace(task, indices=ids, losses=np.repeat(losses[:, None], 8, axis=1)))
    assert b1.historical_winner(archive) == 9


def test_paired_race_allocations_and_unpenalized_duel(prepared, monkeypatch):
    ev, source = prepared
    c = source[8]
    buy = ev.eval_batch
    keys_seen = []

    def record(context, ids, keys):
        keys_seen.append(tuple(keys))
        batch = buy(context, ids, keys)
        if len(keys) == 64:
            assert ids[0] == 0
            # Exact tie first, then a small strict improvement on the same paths.
            losses = np.zeros((2, 64))
            if len(keys_seen) > 3:
                losses[1] -= 1e-6
            return replace(batch, scalar_losses=losses)
        return batch

    monkeypatch.setattr(ev, "eval_batch", record)
    plan = [("calibration", 16, 4), ("challenger", 2, 32), ("duel", 2, 64)]
    stream = ("p4v2-b1", "hedging", c.origin_id, 0)
    for basis in ((0, 1, 2, 3), "full", np.eye(c.features.shape[1], 4)):
        out = b1.ResidCVaRRace(basis).run(c, ev, 256, replay_id=0,
                                         study_id="p4v2-b1", track="hedging")
        assert out.fallback is None and out.calls_charged == 256 and out.challenger_idx
        assert out.policy_idx == (0 if len(keys_seen) == 3 else out.challenger_idx)
        assert [(s["role"], len(s["indices"]), s["rows"]) for s in out.log["stages"]] == plan
        assert keys_seen[-3:] == [Stream(*stream, role).keys(n) for role, _, n in plan]


def test_real_loader_is_bounded_and_bad_checkpoint_preempts_load(tmp_path, panel, monkeypatch):
    calls = []

    def load(root, *, end_year):
        calls.append((root, end_year))
        dates = panel.dates.copy()
        dates[-1] = np.datetime64("2011-01-01")
        return replace(panel, dates=dates)

    monkeypatch.setattr(data, "load_panel", load)
    with pytest.raises(PermissionError):
        b1.run_shard(tmp_path, data_dir=tmp_path)
    assert calls == [(tmp_path, 2010)]
    (tmp_path / "replay-01.json").write_text(json.dumps({"archive": {}, "origins": {"2011-01-01": {}}}))
    with pytest.raises(PermissionError):
        b1.run_shard(tmp_path, data_dir=tmp_path, num_shards=2, shard_index=0)
    assert calls == [(tmp_path, 2010)]


def test_truth_panels_include_rejected_nominees_once(prepared, monkeypatch):
    ev, source = prepared
    c = source[8]
    buy = ev.eval_batch
    panels = []

    def record(context, ids, keys):
        assert ids == [0, 21, 77]
        panels.append(keys)
        return buy(context, ids, keys)

    monkeypatch.setattr(ev, "eval_batch", record)
    decisions = {"a": dict(policy_idx=0, challenger_idx=21),
                 "b": dict(policy_idx=77, challenger_idx=77),
                 "c": dict(policy_idx=0, challenger_idx=21)}
    risks, calls = b1._truth(c, ev, decisions, 16)
    assert set(risks) == {"0", "21", "77"} and calls == 2 * 3 * 16
    assert panels == [Stream("p4v2-b1", "hedging", c.origin_id, 0, role).keys(16)
                      for role in ("truth-A", "truth-B")]
    assert set(panels[0]).isdisjoint(panels[1])


def test_strict_mean_hurdles_and_matched_attribution():
    means = {k: {"g_minus": {"mean": 7.}} for k in b1.CONTRASTS[b1.PRIMARY]}
    contrasts = {b1.PRIMARY: means}
    assert all(b1.decisions_for(contrasts).values())
    for flag, (margin, controls) in b1.HURDLES.items():
        for name in controls:
            means[name]["g_minus"]["mean"] = margin
            assert [k for k, v in b1.decisions_for(contrasts).items() if not v] == [flag]
            means[name]["g_minus"]["mean"] = 7.
    for name in b1.ATTRIBUTION:
        means[name]["g_minus"]["mean"] = 0.
        assert not any(b1.decisions_for(contrasts).values())
        means[name]["g_minus"]["mean"] = 7.


def test_two_shard_cli_smoke(tmp_path, prepared, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_hedging_b1_source_screen.py"
    summary = tmp_path / "b1_source_screen_summary.json"

    def shard(k):
        args = [sys.executable, str(script), "--synthetic", "--num-shards", "2",
                "--shard-index", str(k), "--replays", "4", "--output-dir", str(tmp_path),
                "--data-dir", str(tmp_path / "unused")]
        return json.loads(subprocess.check_output(args, text=True))

    assert shard(0) == {"completed": 2, "required": 4}
    assert not summary.exists()
    assert sorted(p.name for p in tmp_path.glob("*.json")) == ["replay-00.json", "replay-02.json"]
    first = (tmp_path / "replay-00.json").read_bytes()
    assert shard(1)["nominee_coverage"] == 1
    assert not (tmp_path / "unused").exists() and not list(tmp_path.glob(".partial-*"))
    assert (tmp_path / "replay-00.json").read_bytes() == first
    report = json.loads(summary.read_text())
    records = [json.loads((tmp_path / f"replay-{i:02d}.json").read_text()) for i in range(4)]
    json.dumps([report, records], allow_nan=False)
    assert report["synthetic"] and report["replays"] == 4
    assert len(report["arms"]) == 23 and len(report["nominee_quality"]) == 21
    assert report["nominee_coverage"] == 1
    assert report["costs"]["full_offer_calls"] == 6144
    assert report["costs"]["direct_budgets"] == {"delayed": 256, "advance_H64": 352, "advance_H4": 1792}
    assert report["high_vol_origins"] and report["normal_vol_origins"]
    assert report["arms"]["vg_b1_resid_cvar"]["normal_vol"]["g_minus"] == 0
    assert report["arms"]["vg_b1_resid_cvar"]["normal_vol"]["average_calls"] == 0
    ev, source = prepared
    days = [c.origin_id for c in source]
    assert report["forward_origins"] == days[8:]
    for m in (8, 12, 16, 20):
        block = report["prefixes"][str(m)]
        assert block["train"] == days[:m] and block["targets"] == days[m:m+4]
        assert block["prefix_q75"] == np.quantile([ev.trailing_vol(c) for c in source[:m]], .75)
        assert block["archive_calls"] == m * 256
        for stability in block["support_stability"].values():
            assert sum(stability["feature_counts"].values()) == 4 * 4
            assert 0 <= stability["mean_pairwise_jaccard"] <= 1
    gains, nominees = [], []
    for i, record in enumerate(records):
        assert record["replay"] == i and record["run_id"] == report["run_id"]
        assert record["truth_rows"] == 16 and sorted(record["origins"]) == days[8:]
        assert sorted(record["archive"]) == days[:20] and record["archive_calls"] == 5120
        assert record["online_calls"] == 109568
        per_origin = []
        for day, row in record["origins"].items():
            decisions, panel = row["decisions"], row["panel_risks"]
            assert set(decisions) == set(report["arms"])
            assert row["high_vol"] == (day in report["high_vol_origins"])
            ids = set()
            for name, d in decisions.items():
                if name.startswith("vg_"):
                    if row["high_vol"]:
                        assert d == decisions[name[3:]]
                    else:
                        assert d == dict(policy_idx=0, challenger_idx=None, calls_charged=0)
                else:
                    assert d["calls_charged"] == b1.BASE_COSTS[name]
                ids.add(str(d["policy_idx"]))
                if d["calls_charged"]:
                    assert d["challenger_idx"] is not None
                    ids.add(str(d["challenger_idx"]))
            assert set(panel) == ids and row["truth_calls"] == 32 * len(ids)
            pick = decisions["b1_resid_cvar"]
            nominee = panel[str(pick["challenger_idx"])]
            nominees.append(panel["0"]["within"] - nominee["within"])
            left, right = pick["policy_idx"], decisions["delayed_es25"]["policy_idx"]
            per_origin.append([0., 0.] if left == right else [
                panel[str(right)]["within"] - panel[str(left)][field] for field in ("crossed", "within")])
        gains.append(np.mean(per_origin, axis=0))
    for x in report["nominee_quality"].values():
        assert x["scored"] == x["expected"] > 0 and x["coverage"] == 1
    quality = report["nominee_quality"]["b1_resid_cvar"]
    assert quality["scored"] == 64 and quality["mean_gain_bp"] == pytest.approx(np.mean(nominees))
    for j, key in enumerate(("g_minus", "g_ord")):
        x = np.array(gains)[:, j]
        stats = report["contrasts"]["b1_resid_cvar"]["delayed_es25"][key]
        assert stats["mean"] == pytest.approx(x.mean())
        assert stats["sd"] == pytest.approx(x.std(ddof=1))
        assert stats["lcl_97p5"] == pytest.approx(x.mean() - t.ppf(.975, 3) * x.std(ddof=1) / 2)

    # Resume from all four receipts without buying another replay.
    monkeypatch.setattr(b1, "run_replay", lambda *a: pytest.fail("checkpoint recomputed"))
    original = summary.read_bytes()
    b1.run_shard(tmp_path, synthetic=True, num_shards=2, shard_index=1)
    assert summary.read_bytes() == original
    with pytest.raises(ValueError, match="Incompatible"):
        b1.run_shard(tmp_path, synthetic=True, replays=5, num_shards=5, shard_index=4)
