"""Independent checks of the bounded Study 3 design, policies and replay."""
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.special import fdtr

from metaprior_study3 import controls as ctl, protocol as p, runner as runner, summary as sm


@pytest.mark.parametrize("L", [2, 4])
@pytest.mark.parametrize("sign", [1, -1])
def test_menu_by_enumeration(L, sign):
    order = np.arange(L)[::-1]
    for special in range(L):
        oracle = ctl.CostedTargetOracle(L, L, order, special, sign, lambda stream, t: 1.)
        history = ctl.MenuHistory((L,))
        brute = np.zeros((2, L))
        low = np.empty((2, L, L), dtype=bool)
        for m in order:
            high = sign * (1 - 2 * int(m == special)) == 1
            assert ctl.regret(m, special, sign) == int(high)
            y = oracle.query_group(m)
            assert y == math.exp(0.2 if high else -0.2)
            history.update(m, y)
            for row, s in enumerate((1, -1)):
                for j in range(L):
                    var = math.exp(s * (-0.4 if m == j else 0.4))
                    brute[row, j] -= (math.log(var) + y*y / var) / 2
                    low[row, j] = [s * (-1 if k == j else 1) < 0 for k in range(L)]
            log_post = history.log_post()
            post = ctl.posterior(log_post)
            q = ctl.low_probabilities(post)
            weights = np.exp(brute)
            all_high = -(history.total_n * .4 + history.total_y2 * math.exp(-.4)) / 2
            assert_allclose(log_post, brute - all_high, rtol=0, atol=2e-15)
            assert_allclose(post, weights / weights.sum(), rtol=0, atol=1e-15)
            assert abs(post.sum() - 1) < 1e-14
            assert np.all((q >= 0) & (q <= 1))
            for k in range(L):
                assert abs(q[k] - weights[low[:, :, k]].sum() / weights.sum()) < 1e-14


@pytest.mark.parametrize("L", [2, 8, 32, 128])
def test_distinct_actions_and_checked_collapse(L):
    menu = p.make_menu(L, p.cell_id(L, 32), 7)
    x, g, h = menu.matrix, menu.g, menu.h
    assert x.shape == (128, 256) and np.all(abs(x) == 1)
    assert len(set(map(bytes, x))) == 128
    for partition in (g, h):
        assert_array_equal(np.bincount(partition), np.full(L, 128 // L))
    chi = x[:, 0::2] * x[:, 1::2]
    assert_array_equal(chi, 1 - 2 * (h[:, None] == g[None, :]))
    assert len(set(map(bytes, chi))) == menu.L == L
    assert_array_equal(h[menu.representatives], np.arange(L))
    assert_array_equal(chi[menu.representatives[h]], chi)
    broken = x.copy()
    broken[0] = x[np.flatnonzero(h != h[0])[0]]
    with pytest.raises(ValueError):
        p.collapse_menu(broken, h, L)


@pytest.mark.parametrize("sign,special", [(1, 3), (-1, 1)])
def test_untested_are_identical_and_eligible(sign, special):
    history = ctl.MenuHistory((4,))
    history.update(1, 5.)
    post = ctl.posterior(history.log_post())
    q = ctl.low_probabilities(post)
    assert post[:, 0].tobytes() == post[:, 2].tobytes() == post[:, 3].tobytes()
    assert q[0] == q[2] == q[3] > q[1]
    for policy in p.MENU_CONTROLS:
        oracle = ctl.CostedTargetOracle(4, 1, [1, 3, 2, 0], special, sign, lambda *args: 5.)
        assert getattr(ctl, policy)(oracle) == 3


def test_ties_and_counts():
    order = np.array([2, 0, 3, 1])
    q = np.array([.5, .5, .5 - 5e-15, .5])
    assert ctl._best(q, order) == 2
    assert ctl._adaptive(q, np.array([2, 0, 1, 0]), order) == 3
    assert ctl._adaptive(q, np.zeros(4), order) == 2
    q[2] = .5 - 2e-14
    assert ctl._best(q, order) == 0
    assert ctl._adaptive(q, np.zeros(4), order) == 0


@pytest.mark.parametrize("rule", p.MENU_CONTROLS)
@pytest.mark.parametrize("batch", [False, True])
def test_identical_histories_have_bitwise_equal_probabilities(rule, batch):
    order = np.arange(8)
    if batch:
        order = np.tile(order, (2, 1))
    history = ctl.MenuHistory(order.shape)

    class ConstantResponses:
        L, C, b, group_order = 8, 224, .4, order

        def query_group(self, m):
            y = np.full(2, 3.) if batch else 3.
            history.update(m, y)
            return y

    oracle = ConstantResponses()
    choice = ctl.run_batched(oracle, rule) if batch else getattr(ctl, rule)(oracle)
    assert_array_equal(choice, [0, 0] if batch else 0)
    assert_array_equal(history.counts, 28)
    assert_array_equal(history.sum_y2, 252.)
    for values in (history.log_post(), history.probabilities()):
        assert values.tobytes() == np.repeat(values[..., :1], 8, axis=-1).tobytes()


@pytest.mark.parametrize("rule", p.MENU_CONTROLS + p.CUBE_CONTROLS)
@pytest.mark.parametrize("batch", [False, True])
def test_fixed_policies_ignore_hidden_truth_given_same_paid_responses(rule, batch):
    cube = rule in p.CUBE_CONTROLS
    L = 128 if cube else 8
    shape = (2,) if batch else ()
    order = np.broadcast_to(np.arange(L), (*shape, L))
    menu = p.make_menu(L, "test", 0).matrix if cube else None
    if batch and cube:
        menu = np.stack([menu, menu])

    def play(group, sign):
        trace = []
        oracle = ctl.CostedTargetOracle(L, 12, order, np.full(shape, group), np.full(shape, sign),
                                        lambda *_: np.zeros(shape), menu_matrix=menu)
        name = "query_cube" if cube else "query_group"
        query = getattr(oracle, name)

        def paid(action):
            trace.append(np.asarray(action).tobytes())
            return query(action)  # Same zero observation for either true variance.

        setattr(oracle, name, paid)
        bits = lambda t: np.full((*shape, 256), (-1)**t, np.int8)
        if batch:
            choice = ctl.run_batched(oracle, rule, bits if cube else None)
        else:
            choice = getattr(ctl, rule)(oracle, bits) if cube else getattr(ctl, rule)(oracle)
        assert oracle.calls_used == len(trace) == 12
        return trace, np.asarray(choice).tobytes()

    assert play(0, 1) == play(L - 1, -1)


@pytest.mark.parametrize("L,C", [(128, 32), (8, 19), (16, 17)])
@pytest.mark.parametrize("policy", p.MENU_CONTROLS)
def test_spending_and_truncated_rounds(policy, L, C):
    visited = []
    order = np.arange(L)[::-1]

    def noise(stream, t):
        m = int(stream.removeprefix("menu_group_"))
        assert t == visited.count(m)
        visited.append(m)
        return 0. if len(visited) <= C // 2 else 5.

    oracle = ctl.CostedTargetOracle(L, C, order, 1, 1, noise)
    choice = getattr(ctl, policy)(oracle)
    assert 0 <= choice < L and oracle.calls_used == len(visited) == C
    with pytest.raises(ctl.BudgetExceededError):
        oracle.query_group(0)
    assert oracle.calls_used == len(visited) == C
    if policy == "balanced_likelihood":
        assert_array_equal(visited, np.resize(order, C))
        assert L - len(set(visited)) == max(0, L - C)
    if policy == "two_stage_race":
        first = C // 2
        assert_array_equal(visited[:first], np.resize(order, first))
        finalists = visited[first:first + 8]
        assert len(set(finalists)) == 8
        assert_array_equal(visited[first:], np.resize(finalists, C - first))
        if L == 16:
            # Stage one favored the eight tested groups. All then look bad.
            assert_array_equal(finalists, order[:8])
            assert choice == order[8]


def test_delayed_reveal_order_and_independence(monkeypatch):
    events = []
    generator = p.generator

    def record(cell, draw, stream, *, mode):
        events.append(stream)
        return generator(cell, draw, stream, mode=mode)

    monkeypatch.setattr(p, "generator", record)

    def reveal(archive, draw):
        events.clear()
        built, menu = p.delayed_reveal(lambda: events.append("built") or archive, 8, draw)
        assert built is archive
        assert events == ["built", "partition_g", "partition_h"]
        return menu

    a, b, c = reveal([1], 3), reveal([-2, 0], 3), reveal([1], 4)
    for name in ("g", "h", "matrix"):
        assert_array_equal(getattr(a, name), getattr(b, name))
        assert not np.array_equal(getattr(a, name), getattr(c, name))


@pytest.mark.parametrize("cube", [False, True])
def test_paired_prefixes_and_poison_unqueried_draws(cube):
    L, C = (128, 13) if cube else (8, 13)
    cell, w = p.cell_id(L, C), 6
    order = p.generator(cell, w, "tie_order").permutation(L)
    menu = p.make_menu(L, cell, w).matrix if cube else None
    streams = ("cube_obs",) if cube else tuple(f"menu_group_{m}" for m in range(L))
    bank = {s: p.normals(cell, w, s, 0, C + 1) for s in streams}

    def play(name, table):
        trace, probes = [], []

        def noise(stream, index):
            z = table[stream][index]
            assert np.isfinite(z)
            trace.append((stream, index, z.tobytes()))
            return z

        oracle = ctl.CostedTargetOracle(L, C, order, 2, -1, noise, menu_matrix=menu)
        if cube:
            stream = "cube_iid_probes" if name == "cube_iid_map" else "cube_greedy_tiebits"
            bits = p.probe_bits(cell, w, stream, 0, C)
            query = oracle.query_cube
            oracle.query_cube = lambda x: probes.append(x.tobytes()) or query(x)
            choice = getattr(ctl, name)(oracle, lambda t: bits[t])
            with pytest.raises(ctl.BudgetExceededError):
                oracle.query_cube(menu[0])
        else:
            choice = getattr(ctl, name)(oracle)
        assert len(trace) == oracle.calls_used == C
        assert len({(s, t) for s, t, _ in trace}) == C
        return trace, probes, choice

    traces = []
    for name in p.CUBE_CONTROLS if cube else p.MENU_CONTROLS:
        result = play(name, bank)
        trace = result[0]
        poisoned = {s: np.full(C + 1, np.nan) for s in streams}
        for s, t, _ in trace:
            poisoned[s][t] = bank[s][t]
        assert play(name, poisoned) == result
        traces.append(trace)
    for a, b in combinations(traces, 2):
        for s in streams:
            left, right = [[x for x in path if x[0] == s] for path in (a, b)]
            n = min(len(left), len(right))
            assert left[:n] == right[:n]
            for _, t, z in left:
                assert z == p.normals(cell, w, s, t, 1)[0].tobytes()


def test_two_group_equivalence_for_every_support():
    e = float(fdtr(15, 15, math.exp(-0.8)))
    assert abs(sm.matched_target_only(2) - e) < 1e-15
    exact = sm.matched_target_only_dec(2)
    for rho in np.linspace(0, 1, 101):
        for M in (12, 48):
            assert sm.transfer_bounds_dec(2, rho, M) == [exact, exact]
    # The entire vector of log variances has the same two equiprobable
    # values for every J, hence also under every inheritance mixture.
    chi = p.characters(p.make_menu(2, p.cell_id(2, 32), 3).matrix)
    orientations = [{tuple(v), tuple(-v)} for v in chi.T]
    assert len(orientations[0]) == 2
    assert all(pair == orientations[0] for pair in orientations)


def test_greedy_balance_and_signed_cube_likelihood():
    cell = p.cell_id(128, 224)
    order = p.generator(cell, 4, "tie_order").permutation(128)
    coins = p.probe_bits(cell, 4, "cube_greedy_tiebits", 0, 2)[:, :128]
    assert not np.array_equal(coins[0], coins[1])
    for bits in coins:
        assert_array_equal(ctl.greedy_signs(np.zeros(128), order, bits), bits)
    d = np.zeros(128)
    d[order[:6]] = [.125, -.25, .125, .375, -.0625, 1e-16]
    chi = ctl.greedy_signs(d, order, coins[0])
    running = 0.
    for j in sorted(order, key=lambda j: -abs(d[j])):
        alternatives = [abs(running + sign*d[j]) for sign in (-1, 1)]
        if abs(alternatives[0] - alternatives[1]) <= 1e-15:
            assert chi[j] == coins[0, j]
        running += d[j] * chi[j]
        assert abs(running) <= min(alternatives) + 1e-15
    x = ctl.realize(chi)
    assert x.shape == (256,) and np.all(abs(x) == 1)
    assert_array_equal(x[::2] * x[1::2], chi)
    log_post = np.zeros((2, 128))
    ctl.update_cube(log_post, chi, -1.25)
    for row, s in enumerate([1, -1]):
        for j in range(128):
            log_var = s * 0.4 * chi[j]
            target = -0.5 * (log_var + 1.25**2 / math.exp(log_var))
            assert abs(log_post[row, j] - target) < 1e-15


@pytest.mark.parametrize("L,C,cube", [(L, C, False) for L, C in p.MENU_CELLS] + [(128, 224, True)])
def test_scalar_vs_vectorized_all_cells(L, C, cube):
    fast = runner.run_cell(L, C, 11, 14, cube=cube)
    reference = runner.run_cell(L, C, 11, 14, cube=cube, scalar=True)
    assert tuple(fast) == tuple(reference) == (p.CUBE_CONTROLS if cube else p.MENU_CONTROLS)
    for name, row in fast.items():
        assert row["calls"] == reference[name]["calls"] == C * 3
        for key in ("choices", "regrets"):
            assert row[key].tobytes() == reference[name][key].tobytes()


@pytest.mark.parametrize("cube", [False, True])
def test_isolation_across_draws_and_shard_boundaries(monkeypatch, cube):
    original = runner._truth
    isolated = runner.run_cell(128, 224, 13, 14, cube=cube)

    def perturb(cell, w, g, *, mode):
        j, s = original(cell, w, g, mode=mode)
        return (j, s) if w == 13 else ((j + 1) % 128, -s)

    monkeypatch.setattr(runner, "_truth", perturb)
    together = runner.run_cell(128, 224, 12, 15, cube=cube)
    for name in together:
        for key in ("choices", "regrets"):
            assert together[name][key][1].tobytes() == isolated[name][key].tobytes()


def test_philox_query_addressing():
    cell, w = p.cell_id(128, 224), 3
    for stream in ("cube_obs", "menu_group_0", "menu_group_127"):
        prefix = p.normals(cell, w, stream, 0, 224)
        assert_array_equal(prefix[19:34], p.normals(cell, w, stream, 19, 15))
        assert not np.array_equal(prefix, p.normals(cell, w + 1, stream, 0, 224))
    iid = p.probe_bits(cell, w, "cube_iid_probes", 0, 224)
    greedy = p.probe_bits(cell, w, "cube_greedy_tiebits", 0, 224)
    assert set(np.unique(iid)) == {-1, 1}
    assert len(set(map(bytes, iid)) | set(map(bytes, greedy))) == 448
    assert_array_equal(iid[127:131], p.probe_bits(cell, w, "cube_iid_probes", 127, 4))


def test_philox_modes_and_superseded_draft_have_distinct_keys():
    # Inspect the initialized key only, on a fictitious cell. Never sample official outcomes.
    args = ["test_cell", 4, "test_stream"]
    keys = []
    for mode in ("smoke", "official"):
        state = p.philox(*args, mode=mode).state["state"]
        key = state["key"].astype("<u8").tobytes()
        address = json.dumps([p.STUDY_ID, mode, *args], separators=(",", ":"))
        assert key == sha256(address.encode()).digest()[:16]
        keys.append(key)
    draft = json.dumps([p.STUDY_ID, *args], separators=(",", ":"))
    assert len({*keys, sha256(draft.encode()).digest()[:16]}) == 3
    assert p.philox(*args).state["state"]["key"].astype("<u8").tobytes() == keys[0]


@pytest.mark.parametrize("mode", [None, False, "test", "OFFICIAL", []])
def test_invalid_mode_rejected_before_any_work(mode):
    args = ("test", 0, "stream")
    for fn, params in [
        (p.philox, args), (p.generator, args), (p.normals, (*args, 0, 1)),
        (p.probe_bits, (*args, 0, 1)), (p.pair_partition, (8, "test", 0)),
        (p.make_menu, (8, "test", 0)), (p.delayed_reveal, (pytest.fail, 8, 0)),
        (runner.run_cell, (8, 32, 0, 1)), (runner.archive_sample, (12, 0)),
        (runner.decoder_check, ()),
    ]:
        with pytest.raises(ValueError, match="mode"):
            fn(*params, mode=mode)


@pytest.mark.parametrize("m", [12, 48])
def test_archive_map_exact_mixture_and_task_scale_invariance(m):
    _, design, variances = runner.archive_sample(m, 0)
    scales = runner.archive_scales(m)
    assert_array_equal(scales[:2], [math.exp(0.5), math.exp(-0.5)])
    assert_array_equal(scales, np.tile(scales[:2], m // 2))
    scores = runner.archive_map_scores(design, variances)
    # Keep guard digits when forming arbitrary products. Pre-rounding input
    # variances to binary64 can itself change the proportions by an ulp.
    for factors in (scales, np.geomspace(.03, 3400, m), np.exp(np.sin(np.arange(m)))):
        scaled = runner.archive_map_scores(design, variances * factors[:, None])
        assert scaled.tobytes() == scores.tobytes()
    props = variances / variances.sum(axis=1, keepdims=True)
    terms = []
    for sign in (1, -1):
        g = sign * .4 * design
        terms.append(-3.5 * g.sum(axis=1) - 112 * np.log(
            (props[:, :, None] * np.exp(-g)).sum(axis=1)))
    brute = (np.logaddexp(*terms) - math.log(2)).sum(axis=0)
    assert_allclose(scores, brute, rtol=0, atol=1e-12)


def test_rational_moment_table():
    rows = sm.lemma4_table()
    assert len(rows) == 30
    assert [r["r"] for r in rows if r["winner"]] == [8, 8, 16, 4, 8, 8]
    for row in rows:
        assert f"{float(Fraction(row['rational'])):.6f}" == row["score"]
    assert [r["score"] for r in rows if r["law"] == "Laplace" and r["B"] == 128
            and r["r"] in (4, 8)] == ["0.678191", "0.678920"]


def test_numerical_endpoints_and_decision_boundaries():
    h = sm.half_width(16384)
    assert abs(h - math.sqrt(math.log(2 * 29 / .05) / (2 * 16384))) < 1e-17
    assert sm.half_width_dec(16384) <= Decimal.from_float(h) < Decimal(".014675")
    assert sm.decision([.2, .4], [.16, .18]) == "unresolved"
    assert sm.decision([.16, .18], [.2, .4]) == "unresolved"
    assert sm.decision([.201, .4], [.16, .18]) == "material_gain"
    assert sm.decision([.16, .18], [.201, .4]) == "material_loss"
    assert 0 < sm.archive_error_bound(48) < 1.6e-19
    assert sm.transfer_bounds(128, 1, 12)[1] < .067005
    assert sm.matched_target_only(128) == pytest.approx(.4932226332, abs=1e-10)
    for m in (48, 12):
        factor = 2 * math.exp(.125) * (1 + .8 * math.sqrt(112))
        upper = 127 * (factor * ((1 + math.cosh(.4)**-3.5) / 2)**32)**m
        assert sm.archive_error_bound(m) == pytest.approx(upper, rel=5e-13, abs=0)
        for L in p.GROUPS:
            e = sm.matched_target_only(2)
            for rho in p.RHOS:
                expected = [e + (.5 - e) * (L-2) / (L-1) *
                            (rho * pg + (1-rho) * (1 - 1/L)) for pg in (0, upper)]
                assert_allclose(sm.transfer_bounds(L, rho, m), expected, rtol=0, atol=1e-15)


def test_decimal_certification_and_outward_bounds():
    for k in (1, 3, 7, 15, 27, 95, 193):
        assert abs(float(sm.f_cdf_dec(k)) - fdtr(k, k, math.exp(-.8))) < 1e-15
    # Independent values from the finite integral of cos(z)^(k-1).
    e = Decimal("0.0662485225888185815854872464269350702870692359957650393973300789")
    f95 = Decimal("0.0000618827778333939644489047519756616202533201647512830361156105328")
    assert abs(sm.f_cdf_dec(15) - e) < Decimal("1e-63")
    assert abs(sm.f_cdf_dec(95) - f95) < Decimal("1e-66")
    with localcontext() as ctx:
        ctx.prec = 72
        h = (Decimal(1160).ln() / 32768).sqrt()
        assert abs(sm.half_width_dec(16384) - h) < Decimal("1e-70")
        for m in (12, 48):
            b = Decimal("0.4")
            sech = 2 / (b.exp() + (-b).exp())
            a = (1 + (sech**7).sqrt()) / 2
            k = 2 * Decimal(".125").exp() * (1 + 2*b*Decimal(112).sqrt())
            upper = 127 * (k * a**32)**m
            assert abs(sm.archive_error_bound_dec(m) / upper - 1) < Decimal("1e-65")
            lo, hi = sm.transfer_bounds_dec(128, 1, m)
            width = (Decimal(".5") - e) * 126 / 127 * upper
            assert abs((hi - lo) / width - 1) < Decimal("1e-59")
            low, high = sm.transfer_bounds(128, 1, m)
            assert Decimal.from_float(low) <= lo < hi <= Decimal.from_float(high)
            assert Decimal(str(low)) <= lo < hi <= Decimal(str(high))


def test_continuous_crossing_keeps_sub_ulp_archive_uncertainty():
    rho = 0.06843509085574635
    risks = sm._confidence_intervals(dict(n_draws=16384, risks=[dict(errors=7860)]))
    estimates = {(32, 224, name): risks[0] for name in p.MENU_CONTROLS}
    row = sm._advance(32, 64, rho, 48, estimates)
    d_lo, d_hi = row["decision_bounds"]
    t_lo, t_hi = row["transfer"]
    assert d_lo - t_lo > Decimal(".02") > d_lo - t_hi
    assert row["decision"] == sm.decision([d_lo, d_hi], [t_lo, t_hi]) == "unresolved"
    crossing = row["rho_star"]
    cutoff = crossing["material_gain_above"]
    assert cutoff == math.nextafter(rho, math.inf) > rho
    assert Decimal.from_float(cutoff) >= Decimal("0.0684350908557463527601172041")
    # A caller supplying an already rounded interval must not get a stronger claim.
    risk = 7860 / 16384
    width = sm.half_width(16384)
    rounded = dict(estimate=risk, bounds=[risk - width, risk + width])
    fallback = sm._advance(32, 64, rho, 48, {(32, 224, p.MENU_CONTROLS[0]): rounded})
    assert fallback["decision"] == "unresolved"
    assert fallback["rho_star"]["material_gain_above"] >= cutoff
    with localcontext() as ctx:
        ctx.prec = 72
        a0 = sm.matched_target_only_dec(32)
        s_max = a0 - sm.matched_target_only_dec(2)
        s_min = a0 - sm.transfer_bounds_dec(32, 1, 48)[1]
        assert crossing["lower"] <= (a0 - d_hi) / s_max
        assert crossing["upper"] >= (a0 - d_lo) / s_min
        assert crossing["point"] >= (a0 - Decimal(7860) / 16384) / s_max
        assert cutoff >= (a0 - d_lo + Decimal(".02")) / s_min
        assert crossing["material_loss_below"] <= (a0 - d_hi - Decimal(".02")) / s_max


def test_payback_decimal_integer_boundary_and_uncertainty():
    exact = sm._economics([.3, .3], [.2, .2], 10, 12288)
    assert exact["payback_weak"] == [10, 10]
    assert exact["payback_strict"] == [11, 11]
    assert exact["net_value"] == [0, 0]
    transfer = [Decimal(".199999999999999999999"), Decimal(".200000000000000000001")]
    interval = sm._economics([.3, .3], transfer, 10, 12288)
    assert interval["payback_weak"] == interval["payback_strict"] == [10, 11]
    assert interval["net_value"][0] < 0 < interval["net_value"][1]


def test_clipping_crossing_and_inclusive_control_sets():
    risks = [dict(L=L, C=C, control=name, errors=16384, calls=16384*C) for L, C, name in p.RISKS]
    risks[0]["errors"] = 0
    # Ensure an unrestricted comparison can be won by a menu rule.
    for row in risks:
        if (row["L"], row["C"], row["control"]) == (128, 224, "adaptive_likelihood"):
            row["errors"] = 4096
    table = sm.build_summary(dict(n_draws=16384, risks=risks))
    assert table["risks"][0]["bounds"][0] == 0
    assert table["risks"][1]["bounds"][1] == 1
    for name, count in (("menu_only", 4), ("unrestricted", 6)):
        row = table["primary"][name]
        assert len(row["controls"]) == count
        assert row["best_named"] == row["controls"]["adaptive_likelihood"]
        a0 = sm.matched_target_only(128)
        low, high = row["controls"]["matched_target_only"]["bounds"]
        assert low <= sm.matched_target_only_dec(128) <= high
        assert high - low <= 2 * math.ulp(a0)
        crossing = row["rho_star"]
        lower, upper = row["best_named"]["bounds"]
        slope = a0 - sm.matched_target_only(2)
        assert crossing["point"] == pytest.approx((a0 - .25) / slope)
        assert crossing["lower"] == pytest.approx((a0 - upper) / slope)
        assert crossing["upper"] == pytest.approx((a0 - lower) / slope)
        assert crossing["material_gain_above"] == pytest.approx((a0 - lower + .02) / slope)
        assert crossing["material_loss_below"] == pytest.approx((a0 - upper - .02) / slope)


def _cli(script, *args, check=True):
    return subprocess.run([sys.executable, "-B", str(p.ROOT / "scripts" / script), *args],
                          check=check, text=True, capture_output=True)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    directory = tmp_path_factory.mktemp("study3")
    for k in range(2):
        _cli("run_study3.py", "--out-dir", directory, "--smoke", "--num-shards", "2",
             "--shard-index", str(k), *(["--run-code-check"] if k == 0 else []))
    _cli("summarize_study3.py", "--smoke", "--in-dir", directory)
    return directory


def test_cli_and_read_only_replay(smoke, tmp_path):
    outputs = [smoke / name for name in ("study3_summary.json", "study3_report.md")]
    saved = [f.stat().st_mtime_ns for f in outputs]
    _cli("summarize_study3.py", "--in-dir", smoke, "--smoke", "--verify-only")
    assert saved == [f.stat().st_mtime_ns for f in outputs]
    summary = json.loads(outputs[0].read_text())
    assert summary["smoke"] and summary["n_draws"] == 32 and summary["num_shards"] == 2
    assert len(summary["risks"]) == 29 and len(summary["input_checksums"]) == 3
    assert summary["mode"] == "smoke" and summary["freeze_manifest_sha256"] is None
    assert not (smoke / "code_check.json").exists()
    for name, digest in summary["input_checksums"].items():
        record = runner.read_record(smoke / name)
        assert record["status"] == "completed" and record["mode"] == "smoke"
        assert digest == runner._digest(record)
    assert len(summary["advance_access"]) == len(summary["delayed_access"]) == 240
    assert summary["provenance"]["protocol_sha256"] == sha256((p.ROOT / p.PREREGISTRATION).read_bytes()).hexdigest()
    assert summary["provenance"]["study3_producer_digest"] == p.study3_producer_digest()
    check = summary["code_check"]
    assert check["code_verification_only"] is True and check["n_draws"] == 256
    assert [r["M"] for r in check["results"]] == [48, 12]
    assert "CODE VERIFICATION ONLY" in outputs[1].read_text()
    assert outputs[1].read_text().count("\n## ") == 6
    for i, risk in enumerate(summary["risks"]):
        raw = [runner.read_record(smoke / runner.shard_name(k, True))["risks"][i] for k in range(2)]
        assert risk["errors"] == sum(r["regrets"].count("1") for r in raw)
        assert risk["calls"] == risk["C"] * 32
    for row in summary["advance_access"]:
        assert row["C"] == 32 + (0 if row["H"] == "inf" else row["M"] * 256 // row["H"])
        if row["L"] == 2:
            assert row["rho_star"] is None and row["basis"] == "exact_equivalence"
        elif row["C"] not in (800, 224, 32):
            assert row["basis"] == "analytical_D_menu" and row["rho_star"]["point"] is None
    positive = summary["analytical_endpoints"]["positive"]
    assert positive["H1_direct_ub"] < .003961 < .021078 < positive["archive_genie_lb"]
    assert positive["H256_menu_lb"] == .18359375
    assert positive["H256_cube_lb"] == pytest.approx(.09881256, abs=1e-8)
    delayed = next(r for r in summary["delayed_access"]
                   if (r["M"], r["L"], r["rho"], r["H"]) == (48, 128, 1., 4))
    assert delayed["net_value"][0] > .21938
    assert delayed["payback_strict"] == delayed["payback_weak"] == [3, 4]
    assert_allclose(delayed["price_ceiling"], np.array(delayed["G"]) * 4 / 12288)
    assert_allclose(delayed["sunk_net"], np.array(delayed["net_value"]) + 1)
    (tmp_path / "study3_summary.json").write_text("{}")
    mismatch = _cli("summarize_study3.py", "--smoke", "--in-dir", smoke, "--out-dir", tmp_path,
                    "--verify-only", check=False)
    assert mismatch.returncode and "replay disagrees" in mismatch.stderr
    missing = _cli("summarize_study3.py", "--in-dir", smoke, "--verify-only", check=False)
    assert missing.returncode and "--manifest" in missing.stderr


@pytest.mark.parametrize("change", [
    "missing", "duplicate", "overlap", "dirty", "failed_draws", "protocol_sha256",
    "study3_producer_digest", "study_id", "numpy_version", "total_calls", "errors",
    "choices", "regrets", "calls", "missing_rule", "checksum", "code_check",
    "extra_field", "row_extra", "mode", "status", "completed_draws",
])
def test_replay_rejects_invalid_shards(smoke, tmp_path, change):
    for file in smoke.glob("*.json"):
        shutil.copy(file, tmp_path)
    path = tmp_path / runner.shard_name(0 if change == "dirty" else 1, True)
    if change == "missing":
        path.unlink()
    elif change == "duplicate":
        shutil.copy(path, tmp_path / "duplicate.json")
    elif change == "checksum":
        path.write_text(path.read_text().replace('"checksum":"', '"checksum":"x'))
    else:
        if change == "code_check":
            path = tmp_path / "smoke_code_check.json"
        record = runner.read_record(path)
        if change == "code_check":
            record["code_verification_only"] = False
        elif change == "dirty":
            record["git_dirty"] = not record["git_dirty"]
        elif change == "row_extra":
            record["risks"][0]["other"] = 0
        elif change == "overlap":
            record["draw_start"] -= 1
        elif change in ("failed_draws", "total_calls"):
            record[change] += 1
        elif change == "missing_rule":
            record["risks"].pop()
        elif change in ("choices", "regrets", "errors", "calls"):
            row = record["risks"][0]
            if change == "choices":
                row["choices"] = "ff" + row["choices"][2:]
            elif change == "regrets":
                # Preserve the bit count to exercise independent pairing checks.
                row = next(r for r in record["risks"] if len(set(r["regrets"])) == 2)
                row["regrets"] = row["regrets"][1:] + row["regrets"][0]
            else:
                row[change] += 1
        else:
            record[change] = "changed"
        path.unlink()
        runner.write_record(path, record)  # corruptions survive a fresh checksum
    with pytest.raises(ValueError, match="git_dirty" if change == "dirty" else None):
        runner.replay_shards(tmp_path, smoke=True)


def test_manifest_only_without_git(monkeypatch, tmp_path):
    # Some sandboxes put a read-only .git placeholder even in /tmp.
    # Isolate the fixture's ancestors, leaving its own .git check real.
    exists = Path.exists
    outside = {parent / ".git" for parent in tmp_path.parents}
    monkeypatch.setattr(Path, "exists", lambda path: path not in outside and exists(path))
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "study3_producer_digest", lambda: "a"*64)
    monkeypatch.setattr(runner, "protocol_sha256", lambda: "b"*64)
    path = tmp_path / "src/metaprior_study3/PRODUCER_MANIFEST.json"
    path.parent.mkdir(parents=True)
    assert runner.producer_provenance()["git_dirty"] is None
    manifest = dict(git_commit="abcd0123"*5, git_dirty=False, study3_producer_digest="a"*64)
    path.write_text(json.dumps(manifest))
    assert runner.producer_provenance()["git_commit"] == "abcd0123"*5
    path.write_text(json.dumps(dict(manifest, study3_producer_digest="stale")))
    with pytest.raises(ValueError, match="stale"):
        runner.producer_provenance()
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: b"deadbeef")
    provenance = runner.producer_provenance()
    assert provenance["git_commit"] == "deadbeef" and provenance["git_dirty"] is True


def test_failed_run_retained_and_record_immutable(tmp_path, monkeypatch):
    path = tmp_path / runner.shard_name(0, True)

    def fail(*args, **kwargs):
        assert runner.read_record(path)["status"] == "in_progress"
        raise RuntimeError("injected failure")
    monkeypatch.setattr(runner, "run_cell", fail)
    with pytest.raises(RuntimeError):
        runner.run_shard(tmp_path, 0, 1, smoke=True)
    record = runner.read_record(path)
    assert record["status"] == "failed" and record["completed_draws"] == 0
    assert record["failed_draws"] == 32 and "injected failure" in record["failure"]
    with pytest.raises(FileExistsError):
        runner.run_shard(tmp_path, 0, 1, smoke=True)
    with pytest.raises(FileExistsError):
        runner.write_record(path, {})
    with pytest.raises(ValueError, match="failed_draws"):
        runner.replay_shards(tmp_path, smoke=True)


@pytest.mark.parametrize("decoder", [False, True])
def test_abrupt_exit_leaves_immutable_reservation(tmp_path, decoder):
    # Exit from inside the evaluator without running any exception or cleanup handler.
    program = """
import os, sys
sys.path.insert(0, sys.argv[1])
from metaprior_study3 import runner
runner.run_cell = runner.decoder_check = lambda *args, **kwargs: os._exit(17)
if sys.argv[3] == "decoder":
    runner.run_code_check(sys.argv[2], smoke=True)
else:
    runner.run_shard(sys.argv[2], 0, 1, smoke=True)
"""
    result = subprocess.run([sys.executable, "-B", "-c", program, p.ROOT / "src", tmp_path,
                             "decoder" if decoder else "shard"])
    assert result.returncode == 17
    path = tmp_path / ("smoke_code_check.json" if decoder else runner.shard_name(0, True))
    record = runner.read_record(path)
    assert record["status"] == "in_progress" and record["completed_draws"] == 0
    assert record["failed_draws"] == (256 if decoder else 32)
    with pytest.raises(FileExistsError):
        if decoder:
            runner.run_code_check(tmp_path, smoke=True)
        else:
            runner.run_shard(tmp_path, 0, 1, smoke=True)
    assert runner.read_record(path) == record


def _rewrite(path, record):
    """Simulate corruption by someone who can also refresh the checksum."""
    path.write_text(json.dumps(dict(record, checksum=runner._digest(record))))


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """Exercise official gates with synthetic records. Forbid any random address."""
    def forbidden(*args, **kwargs):
        pytest.fail("official tests must never initialize a random stream")

    monkeypatch.setattr(p, "philox", forbidden)
    live = dict(runner.producer_provenance(), git_commit="ab" * 20, git_dirty=False)
    monkeypatch.setattr(runner, "producer_provenance", lambda: live.copy())
    monkeypatch.setattr(runner.socket, "gethostname", lambda: "node003.cluster")
    freeze = runner.write_freeze_manifest(tmp_path / "freeze.json", 2)
    directory = tmp_path / "records"

    def cell(L, C, start, end, *, cube, mode, on_complete):
        assert mode == "official"
        size = end - start
        if on_complete:
            on_complete(size)
        return {name: dict(choices=np.zeros(size, np.uint8), regrets=np.zeros(size, np.int8),
                           calls=C * size)
                for name in (p.CUBE_CONTROLS if cube else p.MENU_CONTROLS)}

    def decoder(*, mode, on_complete):
        assert mode == "official"
        on_complete(256)
        return dict(code_verification_only=True, n_draws=256,
                    results=[dict(M=m, errors=0, regrets="0"*256) for m in (48, 12)])

    def truth(L, C, start, end, *, mode):
        assert mode == "official"
        return np.zeros(end - start, int), np.ones(end - start, int)

    monkeypatch.setattr(runner, "run_cell", cell)
    monkeypatch.setattr(runner, "decoder_check", decoder)
    monkeypatch.setattr(runner, "_replay_truth", truth)
    return directory, freeze, live


def test_freeze_schema_runtime_overrides_and_cli(cluster, monkeypatch):
    directory, path, live = cluster
    manifest = json.loads(path.read_text())
    assert manifest == runner.build_freeze_manifest(2)
    assert manifest.pop("checksum") == runner._digest(manifest)
    assert manifest.pop("run_manifest_sha256") == runner._digest(manifest)
    assert manifest == dict(live, mode="official", num_shards=2, n_draws=16384, check_draws=256,
                            approved_hosts=[f"node{i:03d}" for i in range(1, 7)],
                            risks=[list(r) for r in p.RISKS], alpha=.05, materiality=.02,
                            family_size=29)
    with pytest.raises(FileExistsError):
        runner.write_freeze_manifest(path, 32)
    other = path.with_name("cluster_versions.json")
    script = str(p.ROOT / "scripts/run_study3.py")
    monkeypatch.setattr(sys, "argv", [script, "--freeze-manifest", str(other), "--num-shards", "32",
                                     "--python-version", "3.11.9", "--numpy-version", "2.1.0",
                                     "--scipy-version", "1.15.0"])
    runpy.run_path(script, run_name="__main__")
    versions = runner.read_record(other)
    assert [versions[k] for k in ("python_version", "numpy_version", "scipy_version",
                                  "num_shards")] == ["3.11.9", "2.1.0", "1.15.0", 32]
    assert not directory.exists()
    for invalid in (dict(git_dirty=True), dict(git_dirty=None), dict(git_dirty=0),
                    dict(git_commit="abcd"), dict(git_commit="unknown")):
        monkeypatch.setattr(runner, "producer_provenance", lambda: dict(live, **invalid))
        with pytest.raises(ValueError):
            runner.build_freeze_manifest(32)


@pytest.mark.parametrize("change", [
    "missing_manifest", "host", "study_id", "protocol_sha256", "study3_producer_digest",
    "git_commit", "git_dirty", "python_version", "numpy_version", "scipy_version",
    "checksum", "extra", "missing_key", "dirty_freeze", "short_revision", "mode",
    "wrong_risk_type", "wrong_checks", "run_manifest_sha256", "empty_hosts", "shard_count",
])
def test_official_gates_precede_both_evaluators(cluster, monkeypatch, change):
    directory, path, live = cluster

    def forbidden(*args, **kwargs):
        pytest.fail("evaluator reached before validating the freeze")

    for fn in ("run_cell", "decoder_check", "_replay_truth"):
        monkeypatch.setattr(runner, fn, forbidden)
    if change == "missing_manifest":
        path = None
    elif change == "host":
        monkeypatch.setattr(runner.socket, "gethostname", lambda: "workstation")
    elif change in live:
        live[change] = {"git_dirty": 0, "git_commit": "cd"*20}.get(change, "mismatch")
    elif change == "checksum":
        path.write_text(path.read_text().replace('"checksum":"', '"checksum":"x'))
    elif change != "shard_count":
        manifest = runner.read_record(path)
        if change == "missing_key":
            del manifest["alpha"]
        elif change == "wrong_risk_type":
            manifest["risks"][0][0] = 8.0
        else:
            manifest.update({
                "extra": dict(unexpected=True), "dirty_freeze": dict(git_dirty=True),
                "short_revision": dict(git_commit="abcd"), "mode": dict(mode="smoke"),
                "wrong_checks": dict(check_draws=255), "empty_hosts": dict(approved_hosts=[]),
                "run_manifest_sha256": dict(run_manifest_sha256="0"*64),
            }[change])
        if change != "run_manifest_sha256":
            del manifest["run_manifest_sha256"]
            manifest["run_manifest_sha256"] = runner._digest(manifest)
        _rewrite(path, manifest)
    count = 3 if change == "shard_count" else 2
    with pytest.raises(ValueError):
        runner.run_shard(directory, 0, count, manifest_path=path)
    with pytest.raises(ValueError):
        runner.run_code_check(directory, num_shards=count, manifest_path=path)
    assert not directory.exists()
    if change not in ("host", "shard_count", "git_commit", "git_dirty",
                      "python_version", "numpy_version", "scipy_version"):
        with pytest.raises(ValueError) as exc:
            runner.replay_shards(directory, manifest_path=path)
        assert "unexpected shard" not in str(exc.value)


@pytest.fixture
def synthetic_shards(cluster):
    directory, path, live = cluster
    for k in (0, 1):
        runner.run_shard(directory, k, 2, manifest_path=path)
    return cluster


def test_official_decoder_failure_rejected_and_not_retryable(synthetic_shards, monkeypatch):
    directory, freeze, _ = synthetic_shards
    path = directory / "code_check.json"

    def fail(*, mode, on_complete):
        pending = runner.read_record(path)
        assert pending["mode"] == mode == "official" and pending["status"] == "in_progress"
        assert pending["failed_draws"] == 256 and pending["completed_draws"] == 0
        on_complete(7)
        raise RuntimeError("decoder failed")

    monkeypatch.setattr(runner, "decoder_check", fail)
    with pytest.raises(RuntimeError, match="decoder failed"):
        runner.run_code_check(directory, manifest_path=freeze)
    failed = runner.read_record(path)
    assert failed["status"] == "failed" and "decoder failed" in failed["failure"]
    assert failed["completed_draws"] == 7 and failed["failed_draws"] == 249
    with pytest.raises(ValueError, match="failed_draws"):
        runner.replay_shards(directory, manifest_path=freeze)
    with pytest.raises(FileExistsError):
        runner.run_code_check(directory, manifest_path=freeze)
    assert runner.read_record(path) == failed


def test_official_replay_uses_freeze_and_full_receipts(synthetic_shards, monkeypatch):
    directory, freeze, live = synthetic_shards
    with pytest.raises(ValueError, match="missing independent decoder"):
        runner.replay_shards(directory, manifest_path=freeze)
    runner.run_code_check(directory, manifest_path=freeze)
    frozen = live.copy()
    # A separate reviewer can use a different runtime with matching sources.
    live.update(git_commit="cd"*20, git_dirty=True, numpy_version="different")
    monkeypatch.setattr(runner.socket, "gethostname", lambda: "reviewer")
    replay = runner.replay_shards(directory, manifest_path=freeze)
    assert replay["mode"] == "official" and replay["provenance"] == frozen
    assert replay["freeze_manifest_sha256"] == json.loads(freeze.read_text())["checksum"]
    assert replay["run_manifest_sha256"] == runner.read_record(freeze)["run_manifest_sha256"]
    assert replay["input_checksums"] == {f.name: runner._digest(runner.read_record(f))
                                         for f in directory.glob("*.json")}
    assert len(replay["input_checksums"]) == 3 and all(r["errors"] == 0 for r in replay["risks"])
    assert sum(r["calls"] for r in replay["risks"]) == 163053568
    with pytest.raises(ValueError, match="manifest"):
        runner.replay_shards(directory)


def test_coherent_first_shard_provenance_substitution(synthetic_shards):
    directory, freeze, _ = synthetic_shards
    runner.run_code_check(directory, manifest_path=freeze)
    # Consistently re-hash the substitute plan, including every shard and decoder.
    fake = runner.read_record(freeze)
    fake.update(git_commit="abcd", numpy_version="unverified")
    del fake["run_manifest_sha256"]
    fake["run_manifest_sha256"] = runner._digest(fake)
    for name in ("shard_00000.json", "shard_00001.json", "code_check.json"):
        path = directory / name
        record = runner.read_record(path)
        for name in ("git_commit", "numpy_version", "run_manifest_sha256"):
            record[name] = fake[name]
        record["freeze_manifest_sha256"] = runner._digest(fake)
        _rewrite(path, record)
        if path.name == "shard_00000.json":
            with pytest.raises(ValueError, match="git_commit"):
                runner.replay_shards(directory, manifest_path=freeze)
    with pytest.raises(ValueError, match="git_commit"):
        runner.replay_shards(directory, manifest_path=freeze)


@pytest.mark.parametrize("change", [
    "mode", "status", "failure", "check_draws", "missing", "row_extra", "extra_row",
    "bad_M", "code_verification_only", "completed_draws", "failed_draws", "num_shards",
    "run_manifest_sha256", "freeze_manifest_sha256", "numpy_version", "shard_mode",
])
def test_official_schema_rejects_rechecksummed_records(synthetic_shards, change):
    directory, freeze, _ = synthetic_shards
    path = runner.run_code_check(directory, manifest_path=freeze)
    if change == "shard_mode":
        path = directory / "shard_00001.json"
    record = runner.read_record(path)
    if change == "row_extra":
        record["results"][0]["other"] = True
    elif change == "missing":
        del record["results"][0]["errors"]
    elif change == "extra_row":
        record["results"].append(record["results"][0])
    elif change == "bad_M":
        record["results"][0]["M"] = 48.0
    elif change in ("mode", "shard_mode"):
        record["mode"] = "smoke"
    elif change == "check_draws":
        record["n_draws"] = 16384
    else:
        record[change] = {"failed_draws": False, "code_verification_only": 1,
                          "status": "in_progress"}.get(change, "changed")
    _rewrite(path, record)
    with pytest.raises(ValueError):
        runner.replay_shards(directory, manifest_path=freeze)


def test_decoder_failure_tampering_rejected_by_replay_and_verify_only(synthetic_shards, monkeypatch):
    directory, freeze, _ = synthetic_shards
    path = runner.run_code_check(directory, manifest_path=freeze)
    script = str(p.ROOT / "scripts/summarize_study3.py")
    argv = [script, "--in-dir", str(directory), "--manifest", str(freeze)]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(script, run_name="__main__")
    monkeypatch.setattr(sys, "argv", [*argv, "--verify-only"])
    runpy.run_path(script, run_name="__main__")
    _rewrite(path, dict(runner.read_record(path), failed_draws=256, failure="test error"))
    with pytest.raises(ValueError, match="failed_draws"):
        runner.replay_shards(directory, manifest_path=freeze)
    with pytest.raises(ValueError, match="failed_draws"):
        runpy.run_path(script, run_name="__main__")


def test_two_group_delayed_infinite_horizon_exact_zero_gain_upper_bound():
    row = sm._delayed(sm._advance(2, math.inf, Decimal("0.9"), 48, {}), math.inf)
    assert row["G"][1] == 0.0
    assert row["price_ceiling"][1] == 0.0
    assert row["net_value"][1] == -1.0
    assert row["sunk_net"][1] == 0.0
    assert row["payback_weak"] == ["inf", "inf"]
    assert row["payback_strict"] == ["inf", "inf"]
