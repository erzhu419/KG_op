"""Source-only support calibration and cold fallback regressions."""
from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from metaprior_var import benchmarks
from metaprior_var.archive import fit_source_archive
from metaprior_var.baselines import TargetOnlyOAK
from metaprior_var.transfer import MASKS, PRIOR, BlockwiseGammaTransfer


def test_mad_screen_matches_explicit_walsh_statistics():
    rng = np.random.default_rng(985)
    d = 8
    tasks = [(benchmarks.cube(rng, n, d), rng.lognormal(size=n), rng.integers(2, 7, n))
             for n in (4, 6, 5, 9, 7)]
    # A one-site task contributes neither a moment nor a denominator.
    src = fit_source_archive(tasks + [(np.ones((1, d)), [1e8], 3)], top_main=3, top_pair=5)
    offsets = np.zeros(d)
    for size, block, limit in ((1, src.main, 3), (2, src.pair, 5)):
        terms = list(combinations(range(d), size))
        signed, energy = [], []
        for X, y, r in tasks:
            a = (r - 1) / 2
            adjusted = y * np.exp(-(X @ offsets))
            t = adjusted / np.average(adjusted, weights=a)
            residual = t - 1
            if size == 2:
                residual = 2 * (t - 1) / (t + 1)
                residual -= np.average(residual, weights=a)
            w = a * residual / a.mean()
            contributions = np.array([w * X[:, term].prod(axis=1) for term in terms])
            signed.append(contributions.mean(axis=1))
            energy.append(np.mean([left * right for left, right in combinations(contributions.T, 2)],
                                  axis=0))
        s, e = np.mean(signed, axis=0), np.mean(energy, axis=0)

        def mad(v):
            return max(1.4826 * np.median(abs(v - np.median(v))), 1e-12)

        score = np.maximum(abs(s) / mad(s), np.maximum(e, 0) / mad(e))
        order = np.argsort(-score, kind="stable")
        assert_array_equal([block.ranks[term] for term in terms], np.argsort(order) + 1)
        keep = order[:limit]
        assert_array_equal(block.indices, np.array(terms)[keep])
        assert_allclose(block.activity, (s**2 + np.maximum(e, 0))[keep], atol=1e-14)
        assert not block.ranks.flags.writeable
        if size == 1:
            offsets[keep] = s[keep]


def test_block_zero_random_sign_improves_pair_recall_using_only_source_tasks():
    regime = benchmarks.REGIMES.index("main_signed_pair_support_random_sign")
    source, *_ = benchmarks._streams("partial_transfer", 0, regime)
    tasks = []
    for _ in range(benchmarks.M):
        signs = source.choice([-1., 1.], 3)
        tasks.append(benchmarks._source(source, 100, lambda X: benchmarks._effects(X, 1, signs)))
    # Reconstruct the pre-audit eight-pair selection on exactly these source draws.
    upper = np.triu_indices(100, 1)
    signed, energy = [], []
    for X, y, _ in tasks:
        w = y / y.mean() - 1
        corr = ((X.T * w) @ X)[upper]
        signed.append(corr / len(X))
        energy.append((corr**2 - w @ w) / (len(X) * (len(X) - 1)))
    legacy = np.mean(signed, axis=0)**2 + np.maximum(0, np.mean(energy, axis=0))
    old = np.column_stack(upper)[np.argsort(-legacy)[:8]]
    src = fit_source_archive(tasks)
    truth = {(3, 4), (5, 6), (7, 8)}
    assert len(truth.intersection(map(tuple, old))) == 1
    assert len(src.pair.indices) == 8
    assert len(truth.intersection(map(tuple, src.pair.indices))) == 2
    assert_array_equal(src.main.ranks[:3], [1, 13, 6])
    assert_array_equal([src.pair.ranks[pair] for pair in sorted(truth)], [1, 66, 8])


@pytest.mark.parametrize("n", [1, 10])
def test_uninformative_sources_match_target_only_exactly(n):
    rng = np.random.default_rng(51)
    tasks = [(benchmarks.cube(rng, n, 60), 1 + rng.standard_normal(n) * 1e-16, 32)
             for _ in range(24)]
    src = fit_source_archive(tasks)
    assert len(src.main.indices) == len(src.pair.indices) == 0
    X, test = benchmarks.cube(rng, 16, 60), benchmarks.cube(rng, 64, 60)
    model = BlockwiseGammaTransfer(src)
    priors = model._priors(X, test)
    for mean, kernel in priors:
        assert_array_equal(mean, 0.)
        assert_array_equal(kernel, priors[0][1])
    args = X, rng.lognormal(size=len(X)), 2, test
    result = model.predict_eb(*args)
    assert_array_equal(result.mean, TargetOnlyOAK().predict(*args))
    assert_array_equal(result.weights, PRIOR)
    assert_array_equal(result.log_Z, result.log_Z[0])


@pytest.mark.parametrize("empty", [0, 1])
def test_empty_block_falls_back_independently(empty):
    rng = np.random.default_rng(722)
    X = benchmarks.cube(rng, 12, 8)
    src = fit_source_archive([(X, rng.lognormal(size=len(X)), 4)],
                             top_main=0 if empty == 0 else 3, top_pair=0 if empty == 1 else 3)
    priors = dict(zip(MASKS, BlockwiseGammaTransfer(src)._priors(X, X[:2])))
    for mask, (mean, kernel) in priors.items():
        cold = list(mask)
        cold[empty] = "cold"
        assert_array_equal(mean, priors[tuple(cold)][0])
        assert_array_equal(kernel, priors[tuple(cold)][1])
