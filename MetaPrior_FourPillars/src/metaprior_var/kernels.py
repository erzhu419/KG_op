"""Orthogonal additive and pair kernels under a product reference law.

Each scalar projection uses the reference law of its *final* coordinate.
The raw and rotated controls need not have the same deployment distribution.
"""

from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import dct, idct
from scipy.special import erf, roots_legendre


Array = NDArray[np.float64]
Measure = Literal["sign_cube", "uniform_cube"]
Control = Literal["raw_oak", "dct_flat", "dct_decay", "dct_permuted", "raw_oak_depnorm"]
# These four controls use unit variance under their declared product references.
SPECTRAL_CONTROLS = ("raw_oak", "dct_flat", "dct_decay", "dct_permuted")
RAW_CONTROLS = ("raw_oak", "raw_oak_depnorm")


def _rbf_mean(s: Array, lengthscale: float) -> Array:
    """Integrate the unit-amplitude RBF over a uniform [-1, 1] variable."""
    scale = np.sqrt(2.0) * lengthscale
    return np.sqrt(np.pi / 8) * lengthscale * (
        erf((1 - s) / scale) + erf((1 + s) / scale)
    )


@lru_cache(maxsize=32)
def _projection(lengthscale: float) -> tuple[float, float]:
    if not np.isfinite(lengthscale) or lengthscale <= 0:
        raise ValueError("RBF lengthscale must be finite and positive")
    # Both integrands are even, so E[f] = integral from 0 to 1 of f.
    # Resolve the boundary layer near 1 even for very short lengthscales.
    nodes, weights = roots_legendre(64)
    edge = max(0.0, 1 - 10 * lengthscale)
    cuts = np.array([0.0, edge, 1.0]) if edge else np.array([0.0, 1.0])
    half = np.diff(cuts)[:, None] / 2
    s = cuts[:-1, None] + half * (nodes + 1)
    m = _rbf_mean(s, lengthscale)
    c = float(np.sum(half * weights * m))
    tau = float(np.sum(half * weights * (1 - m * m / c)))
    if not (c > 0 and tau > 0):
        raise ValueError("Degenerate RBF projection at this lengthscale")
    return c, tau


def projected_kernel(
    s: ArrayLike, t: ArrayLike, measure: Measure = "sign_cube", lengthscale: float = 1.0
) -> Array:
    """Pairwise scalar q(s, t), centered with unit integrated diagonal."""
    x = np.asarray(s, dtype=float).reshape(-1)
    y = np.asarray(t, dtype=float).reshape(-1)
    if measure == "sign_cube":
        return np.outer(x, y)
    if measure != "uniform_cube":
        raise ValueError(f"Unknown reference measure {measure!r}")
    c, tau = _projection(lengthscale)
    k = np.exp(-0.5 * ((x[:, None] - y) / lengthscale) ** 2)
    return (k - np.outer(_rbf_mean(x, lengthscale), _rbf_mean(y, lengthscale)) / c) / tau


def _nonnegative(x: Array) -> bool:
    return bool(np.all(np.isfinite(x)) and np.all(x >= 0))


def _factors(b: ArrayLike, gamma: ArrayLike | None) -> tuple[Array, Array]:
    loadings = np.atleast_2d(np.asarray(b, dtype=float))
    rank = len(loadings)
    scale = np.ones(rank) if gamma is None else np.atleast_1d(np.asarray(gamma, dtype=float))
    if loadings.ndim != 2 or rank < 1 or scale.shape != (rank,):
        raise ValueError("Expected b with shape (d,) or (R, d) and gamma of length R")
    if not (_nonnegative(loadings) and _nonnegative(scale)):
        raise ValueError("Interaction weights must be finite and nonnegative")
    return loadings, scale


def pair_integral(b: ArrayLike, gamma: ArrayLike | None = None) -> float:
    """Integrated pair diagonal, sum_l gamma_l sum_{j<k} b_lj b_lk."""
    loadings, scale = _factors(b, gamma)
    e1 = np.zeros_like(scale)
    e2 = np.zeros_like(scale)
    for t in loadings.T:
        e2 += e1 * t
        e1 += t
    return float(scale @ e2)


def oak_blocks(
    X: ArrayLike,
    Y: ArrayLike,
    p: ArrayLike,
    b: ArrayLike,
    gamma: ArrayLike | None = None,
    measure: Measure = "sign_cube",
    *,
    lengthscale: float = 1.0,
) -> tuple[Array, Array]:
    """Return main and pair cross-covariances in O(R d) work per entry.

    Main weights p and interaction loadings b are independent. Integrated
    diagonals are sum(p) and pair_integral(b, gamma), respectively.
    """
    x, y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    weights = np.asarray(p, dtype=float)
    loadings, scale = _factors(b, gamma)
    rank, d = loadings.shape
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != d or y.shape[1] != d:
        raise ValueError("X and Y must be matrices with d columns")
    if weights.shape != (d,) or not _nonnegative(weights):
        raise ValueError("Expected d finite nonnegative main weights")
    main = np.zeros((len(x), len(y)))
    e1 = np.zeros((rank, len(x), len(y)))
    e2 = np.zeros_like(e1)
    for j in range(d):
        q = projected_kernel(x[:, j], y[:, j], measure, lengthscale)
        main += weights[j] * q
        t = loadings[:, j, None, None] * q
        e2 += e1 * t
        e1 += t
    return main, np.einsum("r,rij->ij", scale, e2)


def spectral_weights(
    d: int, control: Control, decay: float = 1.0, seed: int = 739
) -> Array:
    """Fixed mode ratios with angular frequencies measured in DCT index units."""
    if d < 1 or control not in (*SPECTRAL_CONTROLS, "raw_oak_depnorm"):
        raise ValueError("Expected a positive dimension and a known spectral control")
    if control in RAW_CONTROLS or control == "dct_flat":
        return np.full(d, 1 / d)
    if not np.isfinite(decay) or decay <= 0:
        raise ValueError("Expected positive finite spectral decay")
    omega = np.arange(d, dtype=float)
    weights = (1 + omega**2) ** (-decay)
    weights /= weights.sum()
    if control == "dct_permuted":
        return np.random.default_rng(seed).permutation(weights)
    return weights


@lru_cache(maxsize=32)
def raw_oak_deployment_variance(
    d: int, main_fraction: float = 0.5, lengthscale: float = 1.0
) -> float:
    """Integrate the raw non-intercept diagonal for X = IDCT(U), U iid uniform.

    Cosine quadrature expands q(x,x) on the full support |x| <= sqrt(d).
    For a cosine at frequency pi*v the exact expectation over U is
    prod_k sinc(v_k). Pair terms use cos(a)cos(b) = (cos(a+b)+cos(a-b))/2,
    preserving the dependence of the raw coordinates.
    """
    if d < 1 or not 0 <= main_fraction <= 1 or (d == 1 and main_fraction < 1):
        raise ValueError("Invalid dimension or main fraction for raw OAK")
    c, tau = _projection(lengthscale)
    # Extend to the flat tail of the squared RBF mean. Its Fourier envelope
    # at the cutoff is at most exp(-(4*pi)^2/4).
    radius = max(np.sqrt(d), 1 + 7 * lengthscale)
    order = int(np.ceil(4 * radius / lengthscale))
    nodes = (np.arange(order) + 0.5) * radius / order
    diagonal = (1 - _rbf_mean(nodes, lengthscale)**2 / c) / tau
    weights = dct(diagonal, type=2) / order
    weights[0] /= 2
    basis = idct(np.eye(d), type=2, norm="ortho", axis=0)
    freq = basis[:, None, :] * (np.arange(order) / radius)[:, None]
    main = np.mean(np.sinc(freq).prod(axis=-1) @ weights)
    if main_fraction == 1:
        return float(main)

    # For d a power of two, multiplying frequency indices by any odd
    # (2*i+1) modulo 2*d and reflecting into [0,d) permutes the U's up
    # to signs and takes row 0 to row i. Thus all row averages coincide.
    rows = 1 if d & (d - 1) == 0 else d
    pairs = []
    for i in range(rows):
        for j in range(i + 1, d):
            plus = np.sinc(freq[i, :, None] + freq[j]).prod(axis=-1)
            minus = np.sinc(freq[i, :, None] - freq[j]).prod(axis=-1)
            pairs.append(weights @ ((plus + minus) / 2) @ weights)
    return float(main_fraction * main + (1 - main_fraction) * np.mean(pairs))


def spectral_kernel(
    X: ArrayLike,
    Y: ArrayLike,
    control: Control,
    *,
    main_fraction: float = 0.5,
    decay: float = 1.0,
    seed: int = 739,
    lengthscale: float = 1.0,
) -> Array:
    """Non-intercept kernel on raw schedules.

    raw_oak_depnorm has unit variance under the generating schedule law.
    The original four controls use their respective final uniform references.
    """
    x, y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    weights = spectral_weights(x.shape[1], control, decay, seed)
    if control not in RAW_CONTROLS:
        x = dct(x, type=2, axis=1, norm="ortho")
        y = dct(y, type=2, axis=1, norm="ortho")
    kernel = weighted_spectral_kernel(x, y, weights, main_fraction, lengthscale)
    if control == "raw_oak_depnorm":
        kernel /= raw_oak_deployment_variance(x.shape[1], main_fraction, lengthscale)
    return kernel


def weighted_spectral_kernel(x: Array, y: Array, weights: Array,
                             main_fraction: float = 0.5, lengthscale: float = 1.0) -> Array:
    """Apply the same OAK spectrum in any supplied final coordinate system."""
    if not 0 <= main_fraction <= 1:
        raise ValueError("Main fraction must lie in [0, 1]")
    pair_mass = pair_integral(weights)
    if not pair_mass and main_fraction < 1:
        raise ValueError("Pair variance requires at least two nonzero loadings")
    pair_scale = (1 - main_fraction) / pair_mass if pair_mass else 0.0
    main, pairs = oak_blocks(
        x, y, main_fraction * weights, weights, pair_scale,
        measure="uniform_cube", lengthscale=lengthscale,
    )
    return main + pairs
