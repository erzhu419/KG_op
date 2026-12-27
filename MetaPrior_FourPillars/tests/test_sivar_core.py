"""Offline checks of the shared API, inference, archive and call contracts."""
from dataclasses import replace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from metaprior_sivar import EvalBatchResult, OperationalContext, TrackEvaluator
from metaprior_sivar import baselines as b, decoder as d, metrics as m
from metaprior_sivar.sivar_race import SIVARRace, greedy_design, ridge_predict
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

    def eval_batch(self, context, policy_indices, scenario_keys, *, mode="scalar_or_weighted"):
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
                   b.ColdFullFeatureScreenDuel(), b.ColdDSPBO_CVaR(),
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
    build = d.buy_archive([replace(c, origin_id=f"2022-{i:02d}") for i in range(16)],
                          MockTrack(), 0)
    g = b.RecursiveR1Grammar()
    e = MockTrack()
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
