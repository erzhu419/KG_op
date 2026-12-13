"""Orthogonal additive and pair kernels under a product reference law.

Each scalar projection uses the reference law of its *final* coordinate.
The raw and rotated controls need not have the same deployment distribution.
"""

from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import dct
from scipy.special import erf, roots_legendre


Array = NDArray[np.float64]
Measure = Literal["sign_cube", "uniform_cube"]
Control = Literal["raw_oak", "dct_flat", "dct_decay", "dct_permuted"]
SPECTRAL_CONTROLS = ("raw_oak", "dct_flat", "dct_decay", "dct_permuted")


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
    if d < 1 or control not in SPECTRAL_CONTROLS:
        raise ValueError("Expected a positive dimension and a known spectral control")
    if control in ("raw_oak", "dct_flat"):
        return np.full(d, 1 / d)
    if not np.isfinite(decay) or decay <= 0:
        raise ValueError("Expected positive finite spectral decay")
    omega = np.arange(d, dtype=float)
    weights = (1 + omega**2) ** (-decay)
    weights /= weights.sum()
    if control == "dct_permuted":
        return np.random.default_rng(seed).permutation(weights)
    return weights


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
    """Unit integrated variance under each control's final uniform reference.

    Inputs are raw schedules, including when their generating scores are
    independent uniforms. The raw control uses a declared reference law only.
    """
    x, y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    weights = spectral_weights(x.shape[1], control, decay, seed)
    if not 0 <= main_fraction <= 1:
        raise ValueError("Main fraction must lie in [0, 1]")
    if control != "raw_oak":
        x = dct(x, type=2, axis=1, norm="ortho")
        y = dct(y, type=2, axis=1, norm="ortho")
    pair_mass = pair_integral(weights)
    if not pair_mass and main_fraction < 1:
        raise ValueError("Pair variance requires at least two nonzero loadings")
    pair_scale = (1 - main_fraction) / pair_mass if pair_mass else 0.0
    main, pairs = oak_blocks(
        x, y, main_fraction * weights, weights, pair_scale,
        measure="uniform_cube", lengthscale=lengthscale,
    )
    return main + pairs
