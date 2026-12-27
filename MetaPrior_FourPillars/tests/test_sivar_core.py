"""Offline checks of the shared API, inference, archive and call contracts."""
from dataclasses import replace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from metaprior_sivar import EvalBatchResult, OperationalContext, TrackEvaluator
from metaprior_sivar import baselines as b, decoder as d, grammar, metrics as m
from metaprior_sivar.sivar_race import (Ledger, SIVARRace, greedy_design, ridge_predict,
                                        signed_ridge_predict)
from metaprior_sivar.streams import Stream


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    with threadpool_limits(limits=1):
        yield


def context(n=180):
    x = np.random.default_rng(423).normal(size=(n, 8))
    return OperationalContext("2022-01-01", "source", n, x, tuple("abcdefgh"),
                              abs(x[:, 2]), (1, 4))


class MockTrack:
    def __init__(self):
        self.panels = []

    def eval_batch(self, context, policy_indices, scenario_keys, *, mode="scalar_or_weighted",
                   deadline_ns=None):
        self.panels.append((tuple(policy_indices), tuple(scenario_keys)))
        x = context.features[list(policy_indices)]
        z = np.array([(k % 1009)/1009-.5 for k in scenario_keys])
        y = x[:, :1] + (x[:, 1:2]**2 + .4)*z
        return EvalBatchResult(y, None, {}, y.size, 0.)


def test_contract_and_philox():
    assert isinstance(MockTrack(), TrackEvaluator)
    with pytest.raises(ValueError):
        EvalBatchResult(np.zeros((2, 2)), None, {}, 3, .1)
    c = context()
    with pytest.raises(ValueError):
        replace(c, incumbent_idx=(c.incumbent_idx+1) % c.menu_size)
    stream = Stream("a", "b", "2022-01-01", 3, "truth")
    assert isinstance(stream.generator().bit_generator, np.random.Philox)
    assert stream.keys(100)[:5] == stream.keys(5)
    assert stream.keys(5) != replace(stream, role="duel").keys(5)
    assert stream.keys(5) != replace(stream, replay_id=4).keys(5)


def test_ru_fractional_lower_boundary_and_size_bias():
    assert m.ru_minimum(np.arange(20)) == (19., 18.)
    assert m.cvar(np.arange(25)) == pytest.approx((24+.25*23)/1.25)
    assert m.cvar([-100, -10, -5]) == -5
    y = np.array([4.]+[0.]*99)
    traces = [(np.array([1.]), np.ones(1)), (y, np.ones(100)/100)]
    assert m.weighted_ru_cvar(traces) == pytest.approx(1.3)
    assert m.weighted_ru_cvar(traces) != m.cvar(np.r_[1,y])
    with pytest.raises(ValueError):
        m.weighted_ru_cvar([(y, np.ones(100))])
    a, b_ = np.zeros(20), np.ones(20)
    gains = m.dual_panel_gains(a, b_, b_, b_)
    assert gains.g_minus < gains.g_ord == .5
    assert m.dual_panel_gains(a,b_,a,b_,identical=True) == (0., 0.)
    assert m.dual_panel_gains(traces, traces, traces, traces, weighted=True) == (0., 0.)


def test_full_weighted_truth_lower_boundary_and_mixed_denominators():
    n = 4096 * 790
    a = np.zeros(n)
    a[:n // 20] = 100.
    w = np.full(n, 1 / 790)
    assert m.ru_minimum(a, w) == (100., 0.)
    panel = m.panel_risk(a, np.zeros(n), weights_a=w, weights_b=w)
    assert panel.within == panel.crossed == 50.
    # 1/2 + 3/6 is one twentieth of the total trace mass.
    weights = np.concatenate([np.full(k, 1/k) for k in [2, 6] + [17]*18])
    values = np.zeros(len(weights))
    values[[0, 2, 3, 4]] = 100.
    assert m.ru_minimum(values, weights)[1] == 0.
    # A tiny genuine excess must not get treated as a boundary tie.
    weights[0] += 1e-15
    assert m.ru_minimum(values, weights)[1] == 100.


def test_replay_inference():
    y = 3 + np.linspace(-1,1,80)
    x = np.stack((y,-y), axis=1)
    assert m.iut(x, [2.,-2.], upper=[False,True])
    assert not m.iut(x, [2.,-4.], upper=[False,True])
    assert not m.iut(np.ones(80), 0.)
    assert m.iut(np.ones(80), 0., deterministic=True)
    assert not m.iut(np.ones(80), 1., deterministic=True)
    draws = m.paired_bootstrap(x)
    assert draws.shape == (10000, 2)
    np.testing.assert_array_equal(draws.sum(1), 0.)
    assert m.joint_power(x, [2,-2],upper=[False, True]) > .8
    assert m.joint_power(np.ones(80), 0.) == 0.
    np.testing.assert_allclose(m.holm([.07,.001,.03]), [.07,.003,.06])
    assert m.rank_bound([1,.02,.02], 2) == .04


def test_projection_halves_and_independent_archive(caplog):
    x = np.array([[[1., -1], [2, 0], [3, 1], [4, 2]]])
    v = np.array([[1., 2., 3., 4.]])
    out = d.split_half_projection(x, v)
    np.testing.assert_allclose(out.scores, [5*25/21, -11/21])
    z = d.split_half_projection(x, v*0)
    assert z.ranking == (0, 1) and len(z.zero_denominators) == 2 and caplog.records
    c, e = context(), MockTrack()
    tasks = d.buy_archive([c, replace(c, origin_id="2022-01-15")], e, 0)
    assert len(set(k for _, keys in e.panels for k in keys)) == 512
    scaled = (replace(tasks[0], losses=tasks[0].losses*1000), tasks[1])
    np.testing.assert_allclose(d.decode(tasks).scores, d.decode(scaled).scores)
    assert d.unnormalized_projection(tasks).ranking == d.common_scale_global(tasks).ranking
    for control in (d.mean_only_support, d.random_support, d.standardized_multitask_ridge,
                    d.centered_log_var, d.signed_pooling):
        assert len(set(control(tasks).support())) == 4
    with pytest.raises(PermissionError):
        d.buy_archive([replace(c, split="dev")], e, 0)


def test_greedy_and_ridge_against_explicit_matrices():
    c = context(30)
    x = np.c_[np.ones(30), c.features[:, :3]]
    ids = greedy_design(x, 8, [7])
    for n in range(1,8):
        a = x[ids[:n]]
        info = a.T @ a + .001*np.eye(4)
        det = np.array([np.linalg.slogdet(info+np.outer(v,v))[1] for v in x])
        det[ids[:n]] = -np.inf
        assert ids[n] == np.argmax(det)
    a = x[ids]
    response = np.arange(8.)
    beta = np.linalg.solve(a.T@a + np.diag([0,.8,.8,.8]), a.T@response)
    np.testing.assert_allclose(ridge_predict(x[:,1:], ids, response), x@beta)


@pytest.mark.parametrize("width", [6, 24])
def test_vectorized_design_full_menu_matches_regularized_leverage(width, monkeypatch):
    x = np.random.default_rng(337).normal(size=(2048, width))
    chosen = [9]
    for _ in range(15):
        info = .001*np.eye(width) + x[chosen].T @ x[chosen]
        leverage = np.sum(x * np.linalg.solve(info, x.T).T, axis=1)
        leverage[chosen] = -np.inf
        chosen.append(int(np.argmax(leverage)))
    for name in ("inv", "solve", "det", "slogdet"):
        monkeypatch.setattr(np.linalg, name, lambda *_: pytest.fail("unexpected matrix solve"))
    np.testing.assert_array_equal(greedy_design(x, 16, [9]), chosen)


@pytest.mark.parametrize("budget,shape", [(64, [(4,4),(2,24)]),
    (128, [(8,4),(2,48)]), (256, [(16,4),(2,32),(2,64)])])
def test_static_and_protected_races(budget, shape):
    e, c = MockTrack(), context()
    result = SIVARRace(range(4)).run(c, e, budget)
    assert not result.fallback and result.calls_charged == budget
    assert [(len(x),len(y)) for x,y in e.panels] == shape
    assert e.panels[0][0][0] == e.panels[-1][0][0] == c.incumbent_idx
    assert len({k for _, keys in e.panels for k in keys}) == sum(r for _,r in shape)
    for method in (b.DirectSAA(), b.IncumbentNeighborDuel(), b.TopProxyDirectRace(),
                   b.ColdFullFeatureScreenDuel(), b.ColdDSPBO_CVaR(), b.OptDesignLinearRace(),
                   b.NominalSeededResidualRiskRace(0), b.NominalSeededResidualRiskRace(.5),
                   b.NominalSeededResidualRiskRace(.25, "es")):
        out = method.run(c, e, budget)
        assert out.calls_charged == budget and out.fallback is None
    assert b.ZeroCallNominal().run(c,e,budget).calls_charged == 0


def test_large_budget_and_fixed_ablations():
    c, e = context(), MockTrack()
    for horizon, budget in zip(b.HORIZONS, (6400,1792,640,352,280,256)):
        assert b.direct_budget(256, horizon) == budget
        out = b.NominalSeededResidualRiskRace(.5,"es").run(c,e,budget)
        first = out.log["stages"][0]
        assert len(first["indices"]) <= 128 and first["rows"] >= 4
        assert not out.unused_calls and not out.fallback
    for cls, expected in ((b.StaticOneShotSurrogate,[16]), (b.SingleDuel96,[4,96])):
        out = cls(range(4)).run(c,e,256)
        assert [s["rows"] for s in out.log["stages"]] == expected
        assert out.calls_charged == 256
    bad = c.features.copy()
    bad[0, 0] = np.nan
    for out in (SIVARRace([999]).run(c,e,128), SIVARRace().run(c,e,256,timeout=0),
                SIVARRace([0]).run(replace(c, features=bad),e,128),
                SIVARRace([1.2]).run(c,e,64)):
        assert out.fallback and out.policy_idx == c.incumbent_idx
        assert not out.calls_charged


def test_build_seal_and_gate_isolation():
    c = context(40)
    contexts = [replace(c, origin_id=f"2022-01-{i+1:02d}") for i in range(16)]
    build = d.buy_archive(contexts, MockTrack(), 0, study_id="p4v2-r1-build", track="r1")
    g = b.RecursiveR1Grammar()
    e = MockTrack()
    with pytest.raises(ValueError, match="provenance"):
        b.RecursiveR1Grammar().seal(build, e, replay_id=1)
    with pytest.raises(ValueError, match="provenance"):
        b.RecursiveR1Grammar().seal(d.buy_archive(contexts, MockTrack(), 0), e)
    with pytest.raises(ValueError, match="provenance"):
        forged = replace(build[0], scenario_keys_sha256="0"*64)
        b.RecursiveR1Grammar().seal((forged, *build[1:]), e)
    assert not e.panels
    def provider():
        yield from build
        pytest.fail("Build consumed the Gate iterator")
    candidate = g.seal(provider(), e, truth_rows=4)
    assert candidate.build_calls == 4096 + sum(len(i)*len(k) for i,k in e.panels)
    assert 0 < len(candidate.terms) <= 36 and len(candidate.support) <= 4
    assert candidate.expand(c).features.shape[1] <= 120
    with pytest.raises(RuntimeError):
        g.seal(build, e)
    with pytest.raises(ValueError):
        b.RecursiveR1Grammar().seal(build[::-1], e)
    with pytest.raises(ValueError):
        g.gate([], iter(()), e, None, incremental_cost=0, delta=15)
    for budget in (64,128,256):
        out = candidate.run(c, e, budget)
        assert out.calls_charged == budget and not out.fallback


def test_gate_verifies_every_replay_and_restarts_persistent_direct(monkeypatch):
    c = context(40)
    source = [replace(c, origin_id=f"2022-01-{i:02d}") for i in range(1, 25)]
    # Isolate Gate from search and truth scoring. Keep actual archive purchases,
    # seals, online decision histories and the full 80 x 8 chronology.
    monkeypatch.setattr(grammar, "_path", lambda *_: ())
    monkeypatch.setattr(grammar, "_compare", lambda *_: ([0.]*5, 0))
    kinds = (b.RecursiveR1Grammar, b.BuildMatchedStatic, b.OneShotGrammarUnion,
             b.RandomExpansion, b.NoPruning)
    offers = []
    for replay in range(80):
        track = MockTrack()
        archive = d.buy_archive(source[:16], track, replay, study_id="p4v2-r1-build", track="r1")
        row = tuple(cls() for cls in kinds)
        for offer in row:
            offer.seal(archive, track, replay_id=replay)
        offers.append(row)

    gate = b.RecursiveR1Grammar.gate
    evaluator = MockTrack()
    kwargs = dict(incremental_cost=0., delta=15.)
    # Reject reuse across replays, invalid costs, and a changed key digest in
    # any control before consuming Gate contexts or spending an online call.
    original = offers[1][0]._sealed
    first = offers[0][0]._sealed
    for changes in (dict(archive_sha256=first.archive_sha256), dict(archive_calls=4095),
                    dict(scenario_keys_sha256=first.scenario_keys_sha256)):
        offers[1][0]._sealed = replace(original, **changes)
        with pytest.raises(ValueError):
            gate(offers, source[16:], evaluator, b.PersistentDirect, **kwargs)
        offers[1][0]._sealed = original
    with pytest.raises(ValueError, match="factory"):
        gate(offers, source[16:], evaluator, b.PersistentDirect(), **kwargs)
    assert not evaluator.panels
    decisions = []

    class Direct(b.PersistentDirect):
        def run(self, *args, **kwargs):
            out = super().run(*args, **kwargs)
            decisions.append((kwargs["replay_id"], out.calls_charged, out.fallback))
            return out

    result = gate(offers, source[16:], evaluator, direct_factory=Direct, **kwargs)
    assert decisions[:16] == [(0, 256, None)]*8 + [(1, 256, None)]*8
    assert len(decisions) == 80*8 and result["fallbacks"] == []
    assert result["calls_charged"] == 80*(4096 + 8*6*256)
    assert result["calls_charged"] == 80*4096 + sum(
        len(i)*len(k) for i, k in evaluator.panels)
    with pytest.raises(RuntimeError, match="spent"):
        gate(offers, source[16:], evaluator, Direct, **kwargs)


def test_final_duel_uses_every_patient_and_protects_ties():
    class TraceTrack(MockTrack):
        def eval_batch(self, context, policy_indices, scenario_keys, *, mode="scalar_or_weighted"):
            n, r = len(policy_indices), len(scenario_keys)
            # Every tag favors the challenger. All-patient RU favors the incumbent.
            y = np.zeros((n, r))
            data = []
            for i, idx in enumerate(policy_indices):
                a = np.array([2., 2.]) if idx == context.incumbent_idx else np.array([1., 10.])
                data.append([(a, np.array([.5, .5]))] * r)
                y[i] = a[0]
            return EvalBatchResult(y, data, {}, n*r, 0.)
    c = context()
    result = SIVARRace((0,1,2,3)).run(c,TraceTrack(),256)
    assert result.policy_idx == c.incumbent_idx and result.calls_charged == 256
    np.testing.assert_allclose(result.log["duel_risk"], [2., 10.])
    assert result.log["challenger_risk"] == [10., 10.]


@pytest.mark.parametrize("budget", [128, 256])
def test_optimal_linear_elimination_and_call_conservation(budget):
    c = context(2048)
    psi = np.column_stack((np.ones(c.menu_size), d.standardized(c.proxy_scores),
                           d.standardized(c.features)))
    eligible = np.flatnonzero(np.arange(c.menu_size) != c.incumbent_idx)
    for h in b.HORIZONS:
        price = b.direct_budget(budget, h)
        evaluator = MockTrack()
        result = b.OptDesignLinearRace().run(c, evaluator, price)
        assert not result.fallback and not result.unused_calls
        assert result.calls_charged == sum(len(i)*len(k) for i, k in evaluator.panels) == price
        first, second, duel = evaluator.panels
        expected = greedy_design(psi[eligible], min(128, price//16), [])
        np.testing.assert_array_equal(first[0], eligible[expected])
        r1, r2 = result.log["elimination"]
        assert r1["eligible"] > r1["retained"] == r2["eligible"] >= len(second[0])
        assert r2["retained"] == 1 and duel[0][0] == c.incumbent_idx
        assert len({k for _, keys in evaluator.panels for k in keys}) == sum(
            len(keys) for _, keys in evaluator.panels)


def test_cold_control_frozen_sign_and_unprotected_slots():
    c, ev = context(), MockTrack()
    support = (0, 2, 3, 4)
    methods = (SIVARRace(support), b.ColdVarianceOnlyScreenDuel(), b.ColdFullFeatureScreenDuel())
    primary, matched, full = [method.run(c, ev, 256) for method in methods]
    assert primary.log["mean_slopes"] == matched.log["mean_slopes"] == 3
    assert matched.log["variance_slopes"] == full.log["variance_slopes"] == c.features.shape[1]
    assert full.log["mean_slopes"] == 1 + c.features.shape[1]
    assert all(r.calls_charged == 256 for r in (primary, matched, full))
    signs = np.array([-1, 1, 0, -1])
    fitted = SIVARRace(support, frozen_sign=signs).run(c, ev, 256)
    slopes = np.asarray(fitted.log["variance_beta"])
    assert fitted.calls_charged == 256 and (slopes*signs >= 0).all() and slopes[2] == 0
    x = np.arange(8.)[:, None]
    pred, beta = signed_ridge_predict(x, np.arange(8), x[:, 0], [-1])
    assert beta[0] == 0 and (pred == 3.5).all()

    class ReverseProxy(MockTrack):
        def eval_batch(self, context, policy_indices, scenario_keys, **kwargs):
            losses = np.tile(-context.proxy_scores[policy_indices, None], (1, len(scenario_keys)))
            return EvalBatchResult(losses, None, {}, losses.size, 0.)

    unprotected = SIVARRace(support, no_protection=True).run(c, ReverseProxy(), 256)
    assert unprotected.calls_charged == 256 and not unprotected.fallback
    calibration, challenge, duel = unprotected.log["stages"]
    assert calibration["indices"][0] == c.incumbent_idx
    assert c.incumbent_idx not in challenge["indices"] + duel["indices"]
    assert [s["rows"] for s in (calibration, challenge, duel)] == [4, 32, 64]


@pytest.mark.parametrize("error", [TimeoutError, RuntimeError, ValueError])
def test_partial_batch_failure_and_absolute_deadline(error):
    class Partial(MockTrack):
        def eval_batch(self, context, policy_indices, scenario_keys, *, deadline_ns):
            assert isinstance(deadline_ns, int)
            if not self.panels:
                self.deadline = deadline_ns
                return super().eval_batch(context, policy_indices, scenario_keys)
            assert self.deadline == deadline_ns
            failure = error("partial simulation")
            failure.completed_calls = 4
            failure.retry_count = 1
            raise failure

    c = context()
    out = SIVARRace(range(4)).run(c, Partial(), 256, timeout=10.)
    assert out.fallback.startswith(error.__name__) and out.policy_idx == c.incumbent_idx
    assert out.calls_charged == 68 and out.unused_calls == 188
    first, partial = out.log["stages"]
    assert first["status"] == "completed" and partial["status"] == "failed"
    assert partial["calls"] == 4 and partial["retry_count"] == 1 and partial["eval_seconds"] > 0
    assert out.wall_seconds - out.overhead_seconds == pytest.approx(
        first["eval_seconds"] + partial["eval_seconds"])


def test_ledger_rejects_invalid_indices_before_dispatch():
    c, ev = context(), MockTrack()
    ledger = Ledger(c, ev, 64, 0, "test", "mock", None)
    for bad in (-1, 2.4, c.menu_size, True):
        with pytest.raises(ValueError):
            ledger.buy([bad], 4, "invalid")
    assert not ev.panels and not ledger.spent
    assert all(s["status"] == "failed" and s["calls"] == 0 for s in ledger.log["stages"])


@pytest.mark.parametrize("track", ["ems", "hedging"])
@pytest.mark.parametrize("purchase, expected", [("archive", 12), ("truth", 8196)])
def test_research_failure_preserves_full_and_partial_batches(track, purchase, expected):
    from metaprior_ems.g0_audit import truth_panels
    from metaprior_sivar.phase0 import _truth

    class Interrupted(MockTrack):
        def eval_batch(self, context, policy_indices, scenario_keys):
            if self.panels:
                error = RuntimeError("interrupted second batch")
                error.completed_calls = 4
                raise error
            batch = super().eval_batch(context, policy_indices, scenario_keys)
            batch.aux_metrics["mean_pnl_bp"] = -batch.scalar_losses.mean(axis=1)
            return batch

    c, ev = context(), Interrupted()
    with pytest.raises(RuntimeError, match="interrupted second batch") as failure:
        if purchase == "archive":
            d.buy_archive([c], ev, 0, track=track)
        elif track == "ems":
            truth_panels(c, ev, [0, 1], 0, 4096)
        else:
            _truth(c, ev, [0, 1], 0, track, 4096)
    assert failure.value.completed_calls == 4
    assert failure.value.calls_charged == expected


def test_research_failure_preserves_completed_ems_truth_chunks():
    from metaprior_ems.g0_audit import truth_panels

    class Interrupted(MockTrack):
        def eval_batch(self, context, policy_indices, scenario_keys):
            if len(self.panels) == 3:
                raise TimeoutError("last panel")
            return super().eval_batch(context, policy_indices, scenario_keys)

    with pytest.raises(TimeoutError, match="last panel") as failure:
        truth_panels(context(), Interrupted(), [0, 1, 2], 0, rows=16)
    assert failure.value.calls_charged == (2 + 2 + 1) * 16
