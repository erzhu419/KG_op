"""Outcome-free policy construction and a frozen, named feature dictionary."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from .whitebox_controls import basket_returns, project_targets, projected_tracking_proxy


MENU_SEED = 19971231
STRATA = ("proxy_efficient", "band_stop", "neighbors", "space_filling")
STRATUM_SIZE = 512
ANCHORS = ("expected_turnover", "market_beta")
GLOBALS = ("gross_target", *ANCHORS, "expected_rebalance_fee_bp", "stop_threshold",
           "expected_band_hits", "concentration", "stop_distance")
RESIDUAL_FLOOR = 1e-6
CONDITION_LIMIT = 1e6


@dataclass(frozen=True)
class FeatureReference:
    baskets: tuple[tuple[int, ...], ...]
    pairs: tuple[tuple[int, int], ...]
    parent_coefficients: np.ndarray
    keep: tuple[int, ...]
    center: np.ndarray
    scale: np.ndarray
    digest: str

    @property
    def feature_names(self):
        names = _names(self.pairs)
        return tuple(names[j] for j in self.keep)


@dataclass(frozen=True)
class Menu:
    policies: np.ndarray
    features: np.ndarray
    feature_names: tuple[str, ...]
    mean_anchor_cols: tuple[int, int]
    proxy_scores: np.ndarray
    incumbent_idx: int
    static_idx: int
    metadata: dict


def _generate(proxy):
    """Generate four fixed strata. The same draws apply to every as-of menu."""
    n = STRATUM_SIZE
    rng = np.random.default_rng(MENU_SEED)
    lower = np.r_[np.full(12, .0025), np.full(12, .25), .05]
    upper = np.r_[np.full(12, .0200), np.ones(12), .20]

    def perturb(base, share_sd, control_sd):
        shares = project_targets(base[:, :12] + rng.normal(0, share_sd, (len(base), 12)))
        noise = rng.normal(0, control_sd, (len(base), 25))
        controls = (base[:, 12:] + noise * (upper - lower)).clip(lower, upper)
        return np.column_stack([shares, controls])

    # Screen a fourfold proposal pool by the convex objective only. The
    # analytical incumbent always has the first ID and wins score ties.
    pool = perturb(np.tile(proxy.policy, (4 * n, 1)), .016, .20)
    best = np.argsort(proxy.score(pool), kind="stable")[:n - 1]
    efficient = np.vstack([proxy.policy, pool[best]])

    thresholds = efficient.copy()
    thresholds[:, 12:24] = rng.uniform(.0025, .0200, (n, 12))
    thresholds[:, -1] = rng.uniform(.05, .20, n)
    neighbors = perturb(efficient[np.arange(n) % 32], .003, .045)

    # Latin hypercube including a separate gross coordinate, projected onto
    # the capped simplex. Reserve three rows for the static and both endpoints.
    u = np.column_stack([rng.permutation(n) for _ in range(38)])
    u = (u + rng.random(u.shape)) / n
    shares = project_targets(.10 * u[:, :12], gross=.40 + .20 * u[:, -1])
    space = np.column_stack([shares, lower + (upper - lower) * u[:, 12:-1]])
    # The no-discretion reference enters equally and uses the common required
    # rules with the widest bands, smallest resets and highest stop threshold.
    space[:3, :12] = project_targets(np.tile([.50, .40, .60], (12, 1)).T / 12)
    space[:3, 12:24], space[:3, 24:36], space[:3, -1] = .020, .25, .20
    policies = np.vstack([efficient, thresholds, neighbors, space])
    if len(set(map(bytes, policies))) != len(policies):
        raise ArithmeticError("Duplicate policy in deterministic proposal sequence")
    return policies


def _names(pairs):
    controls = tuple(f"{name}_{j:02d}" for name in (
        "share", "band", "reset", "risk_contribution", "volatility_to_band"
    ) for j in range(12))
    return controls + tuple(f"product_{i:02d}_{j:02d}" for i, j in pairs) + GLOBALS


def _parents(shares, i, j):
    return np.column_stack([np.ones(len(shares)), shares[:, i], shares[:, j]])


def _raw(policies, proxy, pairs, coefficients):
    w, band, reset = np.split(policies[:, :36], 3, axis=1)
    stop = policies[:, 36]
    cov = proxy.covariance
    # Signed Euler contributions to residual daily variance from the shorts.
    risk = w * (w @ cov[1:, 1:] - cov[0, 1:])
    ratio = w * np.sqrt(np.diag(cov)[1:]) / band
    products = np.column_stack([
        w[:, i] * w[:, j] - _parents(w, i, j) @ coef
        for (i, j), coef in zip(pairs, coefficients)
    ])

    # Diffusion first-exit approximation, capped at one hit per day. These
    # are analytic covariates and never depend on a simulated trajectory.
    hits = 60 * np.minimum(1, ratio**2)
    order = band * reset
    turnover = 1 + (hits * order).sum(axis=1)  # entry + unwind of .50 each
    fees = 1e4 * (hits * (.00001 + .0005 * order + .001 * order**2)).sum(axis=1)
    beta = proxy.market_beta[0] - w @ proxy.market_beta[1:]
    exposure = np.column_stack([np.ones(len(w)), -w])
    variance = ((exposure @ cov) * exposure).sum(axis=1)
    distance = stop / np.sqrt(60 * np.maximum(variance, 1e-16))
    summary = np.column_stack([w.sum(axis=1), turnover, beta, fees, stop,
                               hits.sum(axis=1), (w * w).sum(axis=1), distance])
    return np.column_stack([policies[:, :36], risk, ratio, products, summary])


def _independent(raw, names, center, scale):
    """Prioritize mean anchors over their exact linear identities with shares."""
    anchors = [names.index(key) for key in ANCHORS]
    order = anchors + [j for j in range(len(names)) if j not in anchors]
    # Compress once by an orthogonal map before the greedy residual/condition
    # tests. This preserves norms and singular values without a Gram inverse.
    packed = np.linalg.qr((raw - center) / np.where(scale > 0, scale, 1), mode="r")
    norms = np.linalg.norm(raw, axis=0)
    keep = []
    for j in order:
        block = np.linalg.qr(packed[:, keep + [j]], mode="r")
        norm = abs(block[-1, -1]) * scale[j]
        if norm <= 0 or norm < RESIDUAL_FLOOR * norms[j]:
            continue
        if np.linalg.cond(block) <= CONDITION_LIMIT:
            keep.append(j)
    if not set(anchors).issubset(keep):
        raise ValueError("Reference does not identify both fixed mean effects")
    return tuple(sorted(keep))


def fit_reference(rows, baskets):
    """Fit once on the custodian's 1990–1997 view, before any origin menus.

    Freeze the 12 most correlated basket pairs across the full reference.
    Use a reference menu at the end of 1997 for parent regressions, units and
    rank decisions, applying the same 1,260-row covariance rule as at origins.
    """
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 55 or len(rows) < 1260 or not np.isfinite(rows).all():
        raise ValueError("Incomplete frozen reference")
    baskets = tuple(tuple(map(int, b)) for b in baskets)
    corr = np.corrcoef(basket_returns(rows, baskets), rowvar=False)
    if not np.isfinite(corr).all():
        raise ValueError("Reference contains a constant basket")
    links = [(i, j) for i in range(12) for j in range(i + 1, 12)]
    pairs = tuple(sorted(links, key=lambda ij: (-abs(corr[ij]), ij))[:12])
    proxy = projected_tracking_proxy(rows[-1260:], baskets)
    policies = _generate(proxy)
    w = policies[:, :12]
    coefficients = np.empty((12, 3))
    for k, (i, j) in enumerate(pairs):
        parents = _parents(w, i, j)
        if np.linalg.cond(parents) > CONDITION_LIMIT:
            raise ValueError("Ill-conditioned reference parent regression")
        coefficients[k] = np.linalg.lstsq(parents, w[:, i] * w[:, j], rcond=RESIDUAL_FLOOR)[0]
    raw = _raw(policies, proxy, pairs, coefficients)
    center, scale = raw.mean(axis=0), raw.std(axis=0)
    names = _names(pairs)
    keep = _independent(raw, names, center, scale)
    digest = sha256(json.dumps([MENU_SEED, baskets, names, keep]).encode())
    for arr in (coefficients, center, scale):
        digest.update(arr.astype("<f8", copy=False).tobytes())
        arr.setflags(write=False)
    return FeatureReference(baskets, pairs, coefficients, keep, center, scale, digest.hexdigest())


def build_menu(history, reference):
    """Apply the frozen dictionary. Fail closed if it loses rank at an origin."""
    proxy = projected_tracking_proxy(history, reference.baskets)
    policies = _generate(proxy)
    scores_bp = proxy.score(policies)
    if not np.isfinite(scores_bp).all() or scores_bp.argmin() != 0:
        raise ArithmeticError("Menu beats the projected tracking minimum")
    raw = _raw(policies, proxy, reference.pairs, reference.parent_coefficients)
    ids = list(reference.keep)
    features = (raw[:, ids] - reference.center[ids]) / reference.scale[ids]
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite menu feature")
    centered = features - features.mean(axis=0)
    q, r = np.linalg.qr(centered, mode="reduced")
    singular = np.linalg.svd(r, compute_uv=False)
    residual = abs(np.diag(r)) * reference.scale[ids]
    norms = np.linalg.norm(raw[:, ids], axis=0)
    if (np.any(residual < RESIDUAL_FLOOR * norms) or singular[-1] <= 0
            or singular[0] > CONDITION_LIMIT * singular[-1]):
        raise ValueError("Frozen feature dictionary fails origin rank guard")
    weights = singular**2 / (singular @ singular)
    all_names = _names(reference.pairs)
    names = reference.feature_names
    anchors = tuple(names.index(key) for key in ANCHORS)
    metadata = {
        "menu_seed": MENU_SEED, "strata": dict.fromkeys(STRATA, STRATUM_SIZE),
        "proxy_units": "60-session CVaR in bp of initial NAV",
        "reference_sha256": reference.digest, "feature_names": names,
        "raw_columns": len(all_names), "rank": len(ids),
        "dropped": [name for name in all_names if name not in names],
        "singular_values": singular.tolist(),
        "condition_number": float(singular[0] / singular[-1]),
        "effective_rank": float(np.exp(-weights @ np.log(weights))),
        "max_leverage": float((q * q).sum(axis=1).max() + 1 / len(q)),
        "min_relative_residual": float((residual / norms).min()),
    }
    return Menu(policies, features, names, anchors, scores_bp, 0, 3 * STRATUM_SIZE, metadata)
