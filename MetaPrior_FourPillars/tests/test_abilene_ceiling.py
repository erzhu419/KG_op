"""Independent checks for the source-only Abilene screen."""
import importlib.util
from io import BytesIO
from itertools import product
from pathlib import Path
import tarfile

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import linprog

import metaprior_abilene.data_and_bounds as ab
from metaprior_sivar.metrics import cvar


def _runner():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_abilene_ceiling.py"
    spec = importlib.util.spec_from_file_location("run_abilene_ceiling", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def abilene_capacities():
    """Installed capacities in native node order, independent of the parser."""
    cap = np.zeros((12, 12))
    for i, j in [(0, 1), (1, 4), (1, 5), (1, 11), (2, 5), (2, 8),
                 (3, 6), (3, 9), (3, 10), (4, 6), (4, 7), (5, 6),
                 (7, 9), (8, 11), (9, 10)]:
        cap[i, j] = cap[j, i] = 2480 if (i, j) == (1, 5) else 9920
    return cap


def _full_od_lp(demand, cap, model):
    """Reference LP with independent *amounts* on every arc for each OD."""
    n = len(cap)
    s, t = np.nonzero(~np.eye(n, dtype=bool))
    u, v = np.nonzero(np.triu(cap))
    identity = np.eye(n)
    incidence = (identity[u] - identity[v]).T
    balance = sparse.kron(sparse.eye(len(s)), np.c_[incidence, -incidence])
    supplies = (identity[s] - identity[t]) * demand[s, t, None]
    limits = cap[u, v]
    if model == "directed":
        resource = np.eye(2 * len(u))
        limits = np.tile(limits, 2)
    else:
        resource = np.tile(np.eye(len(u)), (1, 2))
    links = sparse.kron(np.ones((1, len(s))), resource)
    result = linprog(
        np.r_[np.zeros(balance.shape[1]), 1.0],
        A_eq=sparse.hstack([balance, np.zeros((len(s) * n, 1))]),
        b_eq=supplies.ravel(),
        A_ub=sparse.hstack([links, -limits[:, None]]),
        b_ub=np.zeros(len(limits)),
        method="highs",
    )
    assert result.success, result.message
    return result.fun


@pytest.mark.parametrize("model", ["directed", "undirected"])
def test_source_aggregation_matches_all_132_od_commodities(model):
    rng = np.random.default_rng(2024)
    cap = abilene_capacities()
    for demand in rng.uniform(0, 500, (5, 12, 12)):
        np.fill_diagonal(demand, 0)
        expected = _full_od_lp(demand, cap, model)
        assert abs(ab.mcf_lp_lower_bound(demand, cap, model) - expected) < 1e-9


@pytest.mark.parametrize("model", ["directed", "undirected"])
def test_random_cut_lp_and_fixed_routing_order(model):
    rng = np.random.default_rng(2025)
    for n in (3, 4, 5):
        upper = np.triu(rng.uniform(1, 10, (n, n)), 1)
        cap = upper + upper.T
        for epoch in rng.uniform(0, 3, (3, 3, n, n)):
            for demand in epoch:
                np.fill_diagonal(demand, 0)
            cut = ab.cut_lower_bound(epoch, cap)
            # Enumerate directed subsets independently, including both complements.
            ratios = []
            for subset in product((False, True), repeat=n):
                if any(subset) and not all(subset):
                    mask = np.outer(subset, np.logical_not(subset))
                    ratios.append(epoch[:, mask].sum(axis=1) / cap[mask].sum())
            np.testing.assert_allclose(cut, np.max(ratios, axis=0), atol=1e-12, rtol=0)
            lp = np.array([ab.mcf_lp_lower_bound(d, cap, model) for d in epoch])
            fixed = ab.constant_lp_lower_bound(epoch, cap, model)
            # Each OD uses its direct edge in all three intervals.
            loads = epoch if model == "directed" else epoch + epoch.transpose(0, 2, 1)
            peak = (loads[:, cap > 0] / cap[cap > 0]).max()
            assert (cut >= 0).all() and (cut <= lp + 1e-9).all()
            assert lp.max() <= fixed + 1e-9
            assert fixed <= peak + 1e-9


@pytest.mark.parametrize("model, expected", [("directed", 7 / 6), ("undirected", 1.5)])
def test_constant_lp_strictly_tighter_on_diamond(model, expected):
    # Unit 0->3 can switch branches to dodge alternating local traffic.
    # A fixed split must put x >= 1/2 on one branch. When busy, its two
    # local ODs each need detours >= 1 + x - lambda via the other branch.
    # Thus lambda >= 1 + x/3. With shared links the busy branch carries
    # at least 2 + 2x in total. Symmetric splits attain both bounds.
    cap = np.zeros((4, 4))
    cap[0, 1:3] = cap[1:3, 3] = 1
    cap += cap.T
    epoch = np.zeros((3, 4, 4))
    epoch[:, 0, 3] = 1
    epoch[0, 0, 1] = epoch[0, 1, 3] = 1
    epoch[1, 0, 2] = epoch[1, 2, 3] = 1
    adaptive = max(ab.mcf_lp_lower_bound(d, cap, model) for d in epoch)
    assert abs(adaptive - 1) < 1e-9
    assert abs(ab.constant_lp_lower_bound(epoch, cap, model) - expected) < 1e-9


def _native(path):
    names = ("ATLAM5 ATLAng CHINng DNVRng HSTNng IPLSng KSCYng LOSAng "
             "NYCMng SNVAng STTLng WASHng").split()
    lines = ["NODES (", *(f"  {name} ( 0 0 )" for name in names), ")", "LINKS ("]
    cap = abilene_capacities()
    for i, j in zip(*np.nonzero(np.triu(cap))):
        lines.append(f"  l{i}_{j} ( {names[i]} {names[j]} ) {cap[i,j]} 0 0 0 ( 40000 1 )")
    # Even decoding the static demand section would raise.
    path.write_bytes("\n".join(lines).encode() + b"\n)\nDEMANDS (\n\xff\n")
    return tuple(names)


def test_only_installed_native_capacity(tmp_path):
    path = tmp_path / "abilene.txt"
    expected = _native(path)
    names, cap = ab.read_topology(path)
    assert names == expected and len(names) == 12
    np.testing.assert_array_equal(cap, abilene_capacities())
    assert sorted(cap[np.triu(cap) > 0]) == [2480] + [9920] * 14
    staged = Path.home() / ".cache/metaprior_abilene_data/abilene.txt"
    if staged.exists():
        actual, installed = ab.read_topology(staged)
        assert actual == names
        np.testing.assert_array_equal(installed, cap)


def _archive(path, value):
    with tarfile.open(path, "w:gz") as tar:
        # Deliberately reversed order, uninformative filenames, invalid
        # reserve demands and one sparse, asymmetric source OD.
        for i, stamp in enumerate(("20040615-0000", "20040614-2355", "20040614-2350")):
            amount = "sealed" if i == 0 else str(value * i)
            xml = (f'<network xmlns="urn:test"><meta><time>{stamp}</time></meta>'
                   '<demands><demand><source>ATLAng</source><target>IPLSng</target>'
                   f'<demandValue>{amount}</demandValue></demand></demands></network>').encode()
            info = tarfile.TarInfo(f"{i}.xml")
            info.size = len(xml)
            tar.addfile(info, BytesIO(xml))


def test_xml_sorted_cache_custody_and_both_hashes(tmp_path, monkeypatch):
    path = tmp_path / "abilene.txt"
    _native(path)
    _archive(tmp_path / ab.ARCHIVE, 2.5)
    data = ab.load_source(tmp_path)
    assert data.total_matrices == 3 and data.demands.shape == (2, 12, 12)
    np.testing.assert_array_equal(data.timestamps_epoch_s, [ab.CUTOFF-600, ab.CUTOFF-300])
    assert data.at(ab.CUTOFF-600)[1, 5] == 5
    assert data.at(ab.CUTOFF-300)[5, 1] == 0
    for future in (ab.CUTOFF, ab.CUTOFF+300, ab.CUTOFF+10**7):
        with pytest.raises(PermissionError):
            data.at(future)
        with pytest.raises(PermissionError):
            list(ab.epoch_runs(np.array([ab.CUTOFF-600, ab.CUTOFF-300, future]),
                               np.zeros((3, 12, 12))))
    with monkeypatch.context() as patch:
        patch.setattr(ab, "_read_archive", lambda *_: pytest.fail("cache missed"))
        np.testing.assert_array_equal(data.demands, ab.load_source(tmp_path).demands)
    path.write_bytes(path.read_bytes() + b"# changed fingerprint\n")
    np.testing.assert_array_equal(data.demands, ab.load_source(tmp_path).demands)
    _archive(tmp_path / ab.ARCHIVE, 7)
    assert ab.load_source(tmp_path).at(ab.CUTOFF-300)[1, 5] == 7
    caches = list((tmp_path / ".cache").glob("abilene_parsed_*.npz"))
    assert len(caches) == 3
    for path in caches:
        with np.load(path, allow_pickle=False) as cache:
            assert cache["demands"].shape[0] == 2
            assert np.all(cache["timestamps_epoch_s"] < ab.CUTOFF)


def test_run_local_grouping_warmup_and_gap_logging():
    # A dangling pair before a gap and a dangling singleton after it.
    times = np.r_[np.arange(482), np.arange(490, 971)] * 300
    assert ab.gap_intervals(times) == [(482*300, 490*300)]
    runs = list(ab.epoch_runs(times, times[:, None, None]))
    assert [len(t) for t, _ in runs] == [160, 160]
    for starts, epochs in runs:
        np.testing.assert_array_equal(epochs[:, :, 0, 0], starts[:, None] + [0, 300, 600])
        assert list(ab.blocks(len(starts), ab.HISTORY)) == [slice(96, 160)]
    assert runs[1][0][0] == 490 * 300
    assert list(ab.blocks(159, ab.HISTORY)) == []
    for bad in ([300, 300], [300, 299], [300, 690]):
        with pytest.raises(ValueError):
            list(ab.contiguous_runs(bad))


def test_documented_outages_must_be_fully_covered(tmp_path):
    readme = tmp_path / "abilene-rm.txt"
    readme.write_text("15.03.2004 ... 01.04.2004\n16.04.2004 ... 21.04.2004\n"
                      "29.04.2004 ... 30.04.2004\n20.08.2004\n")
    outages = [(int(np.datetime64(a, "s").astype(int)), int(np.datetime64(b, "s").astype(int)))
               for a, b in [("2004-03-15", "2004-04-02"), ("2004-04-16", "2004-04-22"),
                            ("2004-04-29", "2004-05-01"), ("2004-08-20", "2004-08-21")]]
    ab.verify_outages(readme, outages)
    with pytest.raises(ValueError):
        ab.verify_outages(readme, [*outages[:-1], (outages[-1][0]+300, outages[-1][1])])


@pytest.mark.parametrize("model, resources", [("directed", 30), ("undirected", 15)])
def test_paths_and_epoch_certificates(model, resources):
    cap = abilene_capacities()
    lp = ab.SourceLP(cap, model)
    assert lp.A_eq.shape == (144, 361) and lp.A_ub.shape == (resources, 361)
    paths = ab.Paths(cap, model, stretch=2)
    assert paths.incidence.shape == (resources, 446)
    assert len(paths.min_hop) == 132
    for j, path in enumerate(paths.nodes):
        assert len(set(path)) == len(path)
        assert len(path) <= len(paths.nodes[paths.min_hop[paths.owner[j]]]) + 2
        assert paths.incidence[:, j].sum() == len(path) - 1
    epoch = np.random.default_rng(827).uniform(0, 100, (3, 12, 12))
    for d in epoch:
        np.fill_diagonal(d, 0)
    bounds, _ = ab.epoch_bounds(epoch[None], cap, model)
    assert bounds["lp_const"][0] == pytest.approx(
        ab.constant_lp_lower_bound(epoch, cap, model), abs=1e-9)
    assert bounds["lp"][0] == pytest.approx(max(lp.solve(d) for d in epoch), abs=1e-9)
    assert 0 < bounds["cut"][0] <= bounds["lp"][0]+1e-9


def _brute_descent(router, observed, initial):
    """No pruning. Rebuild the entire OD routing matrix at every proposal."""
    paths = router.paths
    route = initial.copy()

    def score(r):
        utilization = observed @ paths.incidence[:, r].T / paths.capacities
        return cvar(utilization.max(axis=(-1, -2)).reshape(-1), tau=.05)

    while True:
        before = score(route)
        best, updated = before, None
        for alt, od in enumerate(paths.owner):
            if alt != route[od]:
                trial = route.copy()
                trial[od] = alt
                value = score(trial)
                if value < best - before * 1e-13:
                    best, updated = value, trial
        if updated is None:
            return route
        route = updated


@pytest.mark.parametrize("model", ["directed", "undirected"])
def test_exact_steepest_peak_and_fractional_ru_descent(model):
    cap = np.ones((4, 4)) - np.eye(4)
    cap[0, 1] = cap[1, 0] = .35
    router = ab.Routing(cap, model)
    p = router.paths
    observed = np.random.default_rng(46).lognormal(size=(96, 3, 12))
    for past in (observed, observed[-1], observed.mean(axis=(0, 1))[None]):
        np.testing.assert_array_equal(router.greedy(past),
                                      _brute_descent(router, past, p.inv_cap))
    forecast = np.percentile(observed, 95, axis=(0, 1))[None]
    selected = router.forecast_route(forecast)
    np.testing.assert_array_equal(p.owner[selected], np.arange(12))
    assert router.peak(selected, forecast) <= router.peak(router.greedy(forecast), forecast)


def test_policy_uses_past_only_and_respects_changes_and_stretch():
    rng = np.random.default_rng(224)
    router = ab.Routing(abilene_capacities(), "directed")
    epochs = rng.lognormal(size=(99, 3, 12, 12))
    values, counts = router.evaluate_run(epochs)
    altered = epochs.copy()
    altered[-1] *= 3
    again, updated = router.evaluate_run(altered)
    for k in ab.PROXIES + ab.CANDIDATES:
        np.testing.assert_array_equal(updated[k], counts[k])
        np.testing.assert_array_equal(again[k][:-1], values[k][:-1])
        assert again[k][-1] == pytest.approx(3 * values[k][-1])
        if k.endswith("_chg16"):
            assert counts[k].max() <= 16
    with pytest.raises(ValueError):
        router.decide(router.paths.od_demands(epochs[:95]), {})
    assert all(len(x) == 3 for x in values.values())


def test_forward_choice_is_frozen_and_bootstrap_is_paired(monkeypatch):
    runner = _runner()
    blocks = np.arange(4*64).reshape(4, 64)
    loss = {p: np.ones(256) for p in ab.PROXIES}
    loss.update({k: np.full(256, .8) for k in ab.BOUNDS})
    a, b = ab.CANDIDATES
    loss[a] = np.repeat([.5, .95], 128)
    loss[b] = np.repeat([.9, .2], 128)
    original = runner.bootstrap
    monkeypatch.setattr(runner, "bootstrap",
                        lambda *args: original(*args, repeats=20))
    result = runner.forward_test(loss, blocks)
    assert result["policy"] == a
    assert result["gain"] == pytest.approx(.05)
    assert result["bootstrap"]["margin_lcl95"] == pytest.approx(-.1)
    assert not result["pass_feasible_gate"]
    # Switching proxy leaders between entire blocks requires refitting
    # the comparator in each resample. Every draw must use paired indices.
    loss[ab.PROXIES[0]] = np.repeat([.4, .6], 128)
    loss[ab.PROXIES[1]] = np.repeat([.6, .3], 128)
    loss["lp"] = loss["lp_const"] = np.repeat([.2, .15], 128)
    actual = original(loss, blocks, repeats=100)
    assert actual["ceiling_lp_ucl95"] == pytest.approx(1 - .2/.6)
    assert actual["ceiling_lp_const_ucl95"] == pytest.approx(1 - .2/.6)


@pytest.mark.parametrize("model", ["directed", "undirected"])
def test_indivisible_demand_floor_survives_perfect_fractional_split(model):
    cap = np.zeros((4, 4))
    cap[0, 1:3] = cap[1:3, 3] = 10
    cap += cap.T
    epochs = np.zeros((2, 3, 4, 4))
    epochs[0, :, 0, 3] = [6, 8, 10]
    # Simultaneous local loads reverse the ordering of the two floors.
    epochs[1, :, 0, 1:3] = 8
    epochs[1, :, 0, 3] = 8
    bounds, _ = ab.epoch_bounds(epochs, cap, model)
    np.testing.assert_allclose(bounds["lp_const"], [.5, 1.2], atol=1e-10)
    np.testing.assert_allclose(bounds["unsplittable"], [1., 1.2], atol=1e-10)
    router = ab.Routing(cap, model)
    routed = [router.peak(router.paths.inv_cap, d) for d in router.paths.od_demands(epochs)]
    assert np.all(bounds["unsplittable"] <= routed)
    # The extra floor diagnoses feasibility without changing the LP gate.
    scaled, _ = ab.epoch_bounds(epochs * 5, cap, model)
    for k in bounds:
        np.testing.assert_allclose(scaled[k], 5 * bounds[k], atol=1e-10)


def test_opposite_directions_have_distinct_capacity_models():
    cap = np.array([[0, 10], [10, 0]])
    epoch = np.tile([[0, 6], [4, 0]], (3, 1, 1))
    np.testing.assert_allclose(ab.cut_lower_bound(epoch, cap), .6)
    for model, expected in [("directed", .6), ("undirected", 1.)]:
        router = ab.Routing(cap, model)
        assert router.peak(router.paths.inv_cap, router.paths.od_demands(epoch)) == pytest.approx(expected)
        assert ab.constant_lp_lower_bound(epoch, cap, model) == pytest.approx(expected)
        assert ab.mcf_lp_lower_bound(epoch[0], cap, model) == pytest.approx(expected)
