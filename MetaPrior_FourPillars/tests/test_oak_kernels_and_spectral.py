"""Independent projection, combinatorial and spectral controls."""

from itertools import combinations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.fft import idct
from scipy.special import roots_legendre

from metaprior_var.kernels import (
    SPECTRAL_CONTROLS,
    oak_blocks,
    pair_integral,
    projected_kernel,
    raw_oak_deployment_variance,
    spectral_kernel,
    spectral_weights,
)


def check_psd(K):
    assert_allclose(K, K.T, rtol=0, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() > -1e-12


@pytest.mark.parametrize(
    "measure,scale", [("sign_cube", 1.0), ("uniform_cube", 1.0), ("uniform_cube", 0.18)]
)
def test_scalar_projection(measure, scale):
    if measure == "sign_cube":
        z, w = np.array([-1.0, 1.0]), np.array([0.5, 0.5])
    else:
        # A different integration order from the construction.
        z, w = roots_legendre(93)
        w /= 2
    q = projected_kernel(z, z, measure, scale)
    check_psd(q)
    assert np.max(np.abs(q @ w)) < 1e-12
    assert abs(w @ q.diagonal() - 1) < 1e-12
    if measure == "sign_cube":
        np.testing.assert_array_equal(q, [[1, -1], [-1, 1]])
    else:
        k = np.exp(-0.5 * ((z[:, None] - z) / scale) ** 2)
        m = k @ w
        centered = k - np.outer(m, m) / (w @ m)
        assert_allclose(q, centered / (w @ centered.diagonal()), rtol=0, atol=1e-12)


@pytest.mark.parametrize("rank", [1, 3])
@pytest.mark.parametrize("measure", ["sign_cube", "uniform_cube"])
def test_pair_recurrence_matches_all_pairs(rank, measure):
    rng = np.random.default_rng(208)
    d = 7
    X = rng.uniform(-1, 1, (23, d))
    if measure == "sign_cube":
        X = np.sign(X)
    p, b, gamma = rng.random(d), rng.random((rank, d)), rng.random(rank)
    p[0] = 0  # Coordinate 0 may still have interaction mass.
    main, pairs = oak_blocks(X, X, p, b, gamma, measure)
    q = [projected_kernel(x, x, measure) for x in X.T]
    expected = np.zeros_like(pairs)
    mass = 0.0
    for j, k in combinations(range(d), 2):
        weight = sum(gamma[l] * b[l, j] * b[l, k] for l in range(rank))
        mass += weight
        expected += weight * q[j] * q[k]
    assert abs(pair_integral(b, gamma) - mass) < 1e-12
    assert_allclose(main, sum(w * kernel for w, kernel in zip(p, q)), rtol=0, atol=1e-12)
    assert_allclose(pairs, expected, rtol=0, atol=1e-12)
    cross = oak_blocks(X[:3], X[3:], p, b, gamma, measure)
    for gram, block in zip((main, pairs), cross):
        check_psd(gram)
        assert_allclose(block, gram[:3, 3:], rtol=0, atol=1e-12)


def test_interaction_without_mains_and_unequal_scales():
    x = [[1, 1], [1, -1]]
    b = [1e20, 1e-20]  # Square-and-subtract loses all pair mass.
    main, interaction = oak_blocks(x, x, [0, 0], b)
    assert pair_integral(b) == 1.0
    np.testing.assert_array_equal(main, np.zeros((2, 2)))
    np.testing.assert_array_equal(interaction, [[1, -1], [-1, 1]])
    with pytest.raises(ValueError):
        oak_blocks(x, x, [0, 0], [-1, 1])


def test_four_fixed_spectra_on_ordered_schedules():
    d = 64
    flat = np.full(d, 1 / d)
    for control in ("raw_oak", "dct_flat"):
        np.testing.assert_array_equal(spectral_weights(d, control), flat)
    decay = spectral_weights(d, "dct_decay")
    shuffled = spectral_weights(d, "dct_permuted")
    np.testing.assert_array_equal(shuffled, spectral_weights(d, "dct_permuted"))
    np.testing.assert_array_equal(np.sort(shuffled), np.sort(decay))
    assert not np.array_equal(shuffled, decay)
    assert_allclose(decay / decay[0], 1 / (1 + np.arange(d) ** 2), rtol=1e-14)
    assert abs(decay.sum() - 1) < 1e-14
    scores = np.random.default_rng(917).uniform(-1, 1, size=(31, d))
    X = idct(scores, type=2, axis=1, norm="ortho")
    for control in SPECTRAL_CONTROLS:
        kernel = spectral_kernel(X, X, control)
        check_psd(kernel)
        weights = spectral_weights(d, control)
        coords = X if control == "raw_oak" else scores
        main, pairs = oak_blocks(coords, coords, weights, weights, measure="uniform_cube")
        expected = (main + pairs / pair_integral(weights)) / 2
        assert_allclose(kernel, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("control", SPECTRAL_CONTROLS)
def test_integrated_trace_under_declared_final_reference(control):
    # Integrate the actual spectral kernel, including its basis change.
    z, w = roots_legendre(13)
    scores = np.stack(np.meshgrid(z, z, z, indexing="ij"), axis=-1).reshape(-1, 3)
    law = np.einsum("i,j,k->ijk", w, w, w).ravel() / 8
    X = scores if control == "raw_oak" else idct(scores, type=2, norm="ortho", axis=1)
    diag = np.concatenate([
        spectral_kernel(rows, rows, control).diagonal() for rows in np.array_split(X, 32)
    ])
    assert abs(law @ diag - 1) < 1e-12


@pytest.mark.parametrize("d,fraction", [(2, 0.25), (3, 0.5)])
def test_raw_oak_deployment_normalization_matches_direct_quadrature(d, fraction):
    # Independently integrate over the generating scores, before basis change.
    z, w = roots_legendre(15)
    scores = np.stack(np.meshgrid(*([z] * d), indexing="ij"), axis=-1).reshape(-1, d)
    law = np.prod(np.meshgrid(*([w / 2] * d), indexing="ij"), axis=0).ravel()
    X = idct(scores, type=2, norm="ortho", axis=1)
    for control, expected in (("raw_oak", raw_oak_deployment_variance(d, fraction)),
                              ("raw_oak_depnorm", 1.0)):
        diag = np.concatenate([
            spectral_kernel(rows, rows, control, main_fraction=fraction).diagonal()
            for rows in np.array_split(X, 32)
        ])
        assert abs(law @ diag - expected) < 1e-12


def test_deployment_normalized_cross_kernel_matches_audit_at_d64():
    # The audit integrated all 2,016 raw pairs independently.
    scale = raw_oak_deployment_variance(64)
    assert abs(scale - 0.891020013) < 5e-10
    X = idct(np.random.default_rng(371).uniform(-1, 1, (30, 64)), type=2, norm="ortho")
    raw = spectral_kernel(X, X[:12], "raw_oak")
    matched = spectral_kernel(X, X[:12], "raw_oak_depnorm")
    assert_allclose(matched, raw / scale, rtol=0, atol=1e-13)
    check_psd(matched[:12])
