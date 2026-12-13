"""Outcome-free categorical design, source Gamma EM and global target experts.

Every row index here refers to the same ordered feasible pool. Training responses
are unbiased sample variances of makespans already divided by D_i.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax

from metaprior_var.likelihood import (
    _positive_definite, _solve_sites, contrast_data, corrected_log_variance, fit_gamma_laplace,
)

from .feasible_pool import (
    CACHE_SCHEMA_VERSION, _cache_identity, _cache_path, _load_cache, _save_cache,
)


HELMERT = np.array([[-1., -1.], [1., -1.], [0., 2.]]) / np.sqrt([2., 6.])
_PRODUCTS = np.kron(HELMERT, HELMERT)  # (3*m_j + m_k, 2*a + b)
_CORNERS = np.array([[3*i + k, 3*i + l, 3*j + k, 3*j + l]
                     for i, j in zip(*np.triu_indices(3, 1))
                     for k, l in zip(*np.triu_indices(3, 1))])
PRIMARY = "GlobalWarmCold_Skew"
COLD = "Cold_OAK_Skew"
RAW = "GlobalWarmCold_Raw"
POOL = "UnconditionalPool_Skew"
CAL = "GlobalCalibrated_Skew"
DIAG = "DiagRE_Gamma_Skew"
METHODS = (PRIMARY, RAW, POOL, CAL, DIAG, COLD)


@dataclass(frozen=True)
class CategoricalDesign:
    modes: np.ndarray
    pairs: np.ndarray
    main: np.ndarray
    pair: np.ndarray
    main_rank: np.ndarray
    pair_rank: np.ndarray
    cold: np.ndarray
    feasible_rectangles: np.ndarray
    diagnostics: dict


def _whiten(prob, table):
    """Whiten all groups in one batched eigendecomposition of small covariances."""
    centered = table[None] - (prob @ table)[:, None]
    cov = centered.transpose(0, 2, 1) @ (centered * prob[:, :, None])
    val, vec = np.linalg.eigh(cov)
    keep = (val > 0) & (val >= 1e-10 * val[:, -1:])
    lookup = centered @ (vec / np.sqrt(np.where(keep, val, 1.))[:, None, :])
    return lookup, keep


def _encode(modes, groups, lookup, keep):
    active = np.flatnonzero(keep.ravel())
    encoded = np.empty((len(modes), len(active)))
    # Expand the at-most-nine distinct values per group in bounded row chunks.
    ids = np.arange(len(groups))
    for pos in range(0, len(modes), 128):
        rows = modes[pos:pos + 128]
        codes = rows if groups.ndim == 1 else 3*rows[:, groups[:, 0]] + rows[:, groups[:, 1]]
        block = lookup[ids, np.ascontiguousarray(codes)].reshape(len(rows), -1)
        encoded[pos:pos + len(rows)] = (block if len(active) == block.shape[1]
                                        else np.take(block, active, axis=1))
    return encoded, keep.sum(axis=1)


def _canonical(blocks, smoke):
    """Largest canonical correlation for each unordered pair of active groups.

    The within-group Gram is identity. Block the *cross* Grams to bound memory
    and batch SVDs of equal shapes. Smoke reports a labeled systematic subset.
    """
    active = sum(np.count_nonzero(r) for _, r in blocks)
    take = np.arange(active)
    if smoke and active > 128:
        take = np.linspace(0, active - 1, 128, dtype=int)
    chunks, count = [], 0
    for X, rank in blocks:
        ids = np.flatnonzero(rank)
        chosen = ids[take[(take >= count) & (take < count + len(ids))] - count]
        count += len(ids)
        starts = rank.cumsum() - rank
        for width in np.unique(rank[chosen]):
            group = chosen[rank[chosen] == width]
            for pos in range(0, len(group), 320):
                columns = starts[group[pos:pos + 320], None] + np.arange(width)
                chunks.append((X, columns.ravel(), width))

    total = maximum = 0.
    for i, (X, cols, a) in enumerate(chunks):
        left = X[:, cols].T
        for j, (Y, other, b) in enumerate(chunks[:i + 1]):
            gram = left @ (left.T if i == j else Y[:, other]) / len(X)
            groups = gram.reshape(len(cols)//a, a, len(other)//b, b).transpose(0, 2, 1, 3)
            if i == j:
                groups = groups[np.triu_indices(len(groups), 1)]
            if min(a, b) == 1:
                rho = np.linalg.norm(groups, axis=(-2, -1))
            else:
                rho = np.linalg.svd(groups, compute_uv=False)[..., 0]
            total += rho.sum()
            maximum = max(maximum, rho.max(initial=0.))
    return dict(active_groups=int(active), canonical_groups=len(take),
                mean_canonical_correlation=float(total / max(1, len(take)*(len(take)-1)//2)),
                max_canonical_correlation=float(min(1., maximum)))


def build_design(modes, *, cache_dir=None, smoke=False):
    """Use empirical mode counts for all moments, without looping over 4,950 SVDs.

    The ordered pool identifies the cache of whitening tables, cold Gram and
    diagnostics. Use only the 3 or 9 possible rows per group on disk.
    """
    modes = np.asarray(modes)
    if (modes.ndim != 2 or min(modes.shape) < 2 or not np.isin(modes, (0, 1, 2)).all()):
        raise ValueError("expected a pool of 0-based three-mode assignments")
    modes = np.ascontiguousarray(modes, dtype=np.uint8)
    n, d = modes.shape
    j, k = np.triu_indices(d, 1)
    pairs = np.column_stack((j, k))
    path = None
    if cache_dir is not None:
        pool_hash = hashlib.sha256(modes.tobytes()).hexdigest()
        key = f"helmert-v{CACHE_SCHEMA_VERSION}-{n}-{d}-{int(smoke)}-{pool_hash}"
        identity = _cache_identity(key, "categorical_transfer.py", "feasible_pool.py")
        path = _cache_path(cache_dir, identity)
    cold = None
    if path is not None and path.is_file():
        z = _load_cache(path, identity)
        m_table, m_keep = z["m_table"], z["m_keep"]
        p_table, p_keep = z["p_table"], z["p_keep"]
        rectangles = z["rectangles"]
        cold = z["cold"]
        diagnostics = json.loads(z["diagnostics"].item())
    else:
        indicators = (modes[:, :, None] == np.arange(3)).astype(float)
        joint = indicators.reshape(n, -1)
        prob = (joint.T @ joint / n).reshape(d, 3, d, 3)[j, :, k, :].reshape(len(j), 9)
        rectangles = (prob[:, _CORNERS] > 0).all(axis=-1)
        m_table, m_keep = _whiten(indicators.mean(axis=0), HELMERT)
        p_table, p_keep = _whiten(prob, _PRODUCTS)
    main, mr = _encode(modes, np.arange(d), m_table, m_keep)
    pair, pr = _encode(modes, pairs, p_table, p_keep)
    if cold is None:
        diagnostics = _canonical(((main, mr), (pair, pr)), smoke)
        a, b = main.shape[1], pair.shape[1]
        mm, pp = main @ main.T, pair @ pair.T
        cold = (.5 / max(1, a))*mm + (.5 / max(1, b))*pp
        # Participation ratio of the pooled, unweighted whitened feature spectrum.
        mm += pp
        norm2 = np.einsum("ij,ij->", mm, mm)
        diagnostics.update(main_columns=a, pair_columns=b,
                           dropped_fraction=1 - (a+b)/(2*d + 4*len(j)),
                           effective_rank=float(np.trace(mm)**2/norm2) if norm2 else 0.)
        if path is not None:
            _save_cache(path, identity, diagnostics=json.dumps(diagnostics, allow_nan=False),
                        cold=cold, rectangles=rectangles, m_table=m_table, m_keep=m_keep,
                        p_table=p_table, p_keep=p_keep)
    return CategoricalDesign(modes, pairs, main, pair, mr, pr, cold, rectangles, diagnostics)


def off_diagonal_energy(features, weights):
    """Columnwise mean over i != j of w_i f_i w_j f_j, with no Walsh shortcut."""
    w = np.asarray(weights, float)
    f = np.asarray(features, float)
    if w.ndim != 1 or len(w) < 2 or f.ndim not in (1, 2) or len(f) != len(w):
        raise ValueError("need at least two rows and one weight per row")
    return ((w @ f)**2 - (w*w) @ (f*f)) / (len(w)*(len(w)-1))


def screening_weights(y, a, *, pairs=False):
    """Relative Gamma residuals with the frozen pair-only symmetric clipping."""
    residual = y / np.average(y, weights=a) - 1.
    if pairs:
        residual = 2*residual / (2 + residual)
        residual -= np.average(residual, weights=a)
    return a*residual / a.mean()


def _mad(x):
    return max(1.4826 * np.median(np.abs(x - np.median(x))), 1e-12)


@dataclass(frozen=True)
class _Screen:
    groups: np.ndarray
    columns: np.ndarray
    activity: np.ndarray
    signed: np.ndarray
    ranks: np.ndarray


def _screen(features, rank, tasks, k, main_effect=None):
    active = np.flatnonzero(rank)
    starts = (rank.cumsum() - rank)[active]
    signed = np.zeros(features.shape[1])
    energy = np.zeros_like(signed)
    for rows, y, a in tasks:
        if main_effect is not None:
            # A common log shift cancels when dividing by the weighted mean.
            effect = main_effect[rows]
            y = y * np.exp(effect.min() - effect)
        w = screening_weights(y, a, pairs=main_effect is not None)
        X = features[rows]
        corr = w @ X / len(w)
        signed += corr
        energy += off_diagonal_energy(X, w)
    # Opposite source polarities cancel before the within-group RMS.
    signed /= len(tasks)
    rms = np.sqrt(np.add.reduceat(signed**2, starts) / rank[active])
    energy /= len(tasks)
    group_energy = np.add.reduceat(energy, starts) / rank[active]
    score = np.maximum(rms / _mad(rms), np.maximum(0., group_energy) / _mad(group_energy))
    order = np.argsort(-score, kind="stable")
    ranks = np.zeros_like(rank)
    ranks[active[order]] = np.arange(1, len(order)+1)
    best = order[:k]
    cols = np.concatenate([starts[i] + np.arange(rank[active[i]]) for i in best])
    activity = signed[cols]**2 + np.maximum(0., energy[cols])
    return _Screen(active[best], cols, activity, signed[cols], ranks)


def _random_effects(phi, tasks, activity):
    """Profile intercepts and eliminate task effects by a Schur complement.

    Four posterior second-moment updates followed by one solve at the last
    variance, with the same priors and clipping as the frozen Gamma archive.
    Zero-weight padding lets different site counts share batched linear algebra.
    """
    m, p = len(tasks), len(activity)
    n = max(len(rows) for rows, _, _ in tasks)
    X = np.zeros((m, n, p))
    log_ay = np.full((m, n), -np.inf)
    a = np.zeros((m, n))
    for i, (rows, y, shape) in enumerate(tasks):
        X[i, :len(rows)] = phi[rows]
        a[i, :len(rows)] = shape
        np.log(shape*y, out=log_ay[i, :len(rows)], where=y > 0)
    linear = np.einsum("mn,mnp->mp", a, X)
    mass = a.sum(axis=1)
    theta, mu = np.zeros((m, p)), np.zeros(p)
    var = np.clip(activity, .005, .25)
    eye = np.eye(p)

    def profile(t, u, derivatives=False):
        logits = log_ay - np.einsum("mnp,mp->mn", X, t)
        alpha = np.logaddexp.reduce(logits, axis=1) - np.log(mass)
        loss = (8*(u @ u) + .5*np.sum((t-u)**2 / var)
                + np.sum(linear*t) + mass @ alpha)
        if not derivatives:
            return loss
        weight = np.exp(logits - alpha[:, None])
        v = np.einsum("mn,mnp->mp", weight, X)
        hess = (X.transpose(0, 2, 1) * weight[:, None]) @ X
        hess -= (v[:, :, None] * v[:, None, :]) / mass[:, None, None]
        return loss, linear-v, hess, alpha

    for iteration in range(5):
        D = np.diag(1/var)
        for _ in range(60):
            loss, grad, hess, intercepts = profile(theta, mu, True)
            gt = grad + (theta - mu) / var
            gu = 16*mu - ((theta - mu) / var).sum(axis=0)
            H = np.linalg.solve(hess + D, np.broadcast_to(eye, hess.shape))
            A = H / var
            U = cho_solve(cho_factor(16*eye + m*D - D @ A.sum(axis=0)), eye)
            if max(abs(gt).max(), abs(gu).max()) < 1e-10:
                break
            v = np.einsum("mij,mj->mi", H, gt)
            du = -U @ (gu + v.sum(axis=0) / var)
            dt = A @ du - v
            slope = np.sum(gt*dt) + gu @ du
            step = 1.
            while profile(theta + step*dt, mu + step*du) > (
                    loss + 1e-4*step*slope + 1e-12*(1+abs(loss))):
                step *= .5
                if step < 1e-12:
                    raise ArithmeticError("source Gamma line search stalled")
            theta += step*dt
            mu += step*du
        else:
            raise ArithmeticError("source Gamma random effects did not converge")
        if iteration < 4:
            uncertainty = H + (A-eye) @ U @ (A-eye).transpose(0, 2, 1)
            second = (theta-mu)**2 + uncertainty.diagonal(axis1=1, axis2=2)
            var = np.clip((second.sum(axis=0) + .01)/(m+1), 1e-5, 1.)
    return mu, np.diag(var), (U + U.T)/2, intercepts


def _sign_rectangles(design, tasks):
    """Compare marginal 2x2 mode contrasts on a common set of feasible cells.

    Average corrected log sample variance within each observed cell. A rectangle
    is estimable if at least two sources each observe all four corners. Report
    reversals conditional on estimability and never feed them into screening.
    """
    j, k = design.pairs.T
    shift = np.arange(len(j))*9
    feasible = design.feasible_rectangles
    observed = np.zeros_like(feasible, dtype=int)
    positive, negative = np.zeros_like(feasible), np.zeros_like(feasible)
    for rows, y, a in tasks:
        modes = design.modes[rows]
        code = (shift + 3*modes[:, j] + modes[:, k]).ravel()
        counts = np.bincount(code, minlength=9*len(j))
        corrected, _ = corrected_log_variance(y, 2*a + 1)
        sums = np.bincount(code, np.repeat(corrected, len(j)), minlength=9*len(j))
        cells = np.divide(sums, counts, where=counts > 0, out=np.full_like(sums, np.nan))
        corners = cells.reshape(-1, 9)[:, _CORNERS]
        diff = (corners[..., 0] - corners[..., 1]) - (corners[..., 2] - corners[..., 3])
        observed += np.isfinite(diff)
        positive |= diff > 0
        negative |= diff < 0
    total = int(feasible.sum())
    estimable = int((observed >= 2).sum())
    reversing = int((positive & negative).sum())
    common = observed == len(tasks)
    return dict(feasible_rectangles=total, estimable_rectangles=estimable,
                reversing_rectangles=reversing, common_to_all=int(common.sum()),
                reversing_all=int((common & positive & negative).sum()),
                fraction_estimable=estimable/total if total else None,
                fraction_reversing=reversing/estimable if estimable else None)


@dataclass(frozen=True)
class SourceArchive:
    phi: np.ndarray
    mu: np.ndarray
    C: np.ndarray
    U: np.ndarray
    intercepts: np.ndarray
    main_width: int
    main_ranks: np.ndarray
    pair_ranks: np.ndarray
    diagnostics: dict
    calls: int

    @property
    def V(self):
        return self.C + self.U


def fit_source_archive(design, tasks, *, diagnostics=True):
    """Jointly fit the main and pair coefficients, then freeze two EB blocks.

    As in metaprior_var.archive, retain V_main = C_main + U_main and
    V_pair = C_pair + U_pair on the block diagonal. The joint EM updates
    use the full uncertainty, but only within-block covariance transfers.
    """
    data = []
    for rows, s2, r in tasks:
        rows = np.asarray(rows)
        y, a = contrast_data(s2, r)
        if (rows.ndim != 1 or y.shape != rows.shape or len(rows) < 2 or not np.any(y > 0)
                or not np.issubdtype(rows.dtype, np.integer)
                or np.any(rows < 0) or np.any(rows >= len(design.modes))):
            raise ValueError("expected at least two valid source sites with a finite scale MLE")
        data.append((rows, y, a))
    if not data or not design.main.shape[1] or not design.pair.shape[1]:
        raise ValueError("need source tasks and active main and pair groups")
    main = _screen(design.main, design.main_rank, data, 6)
    X = design.main[:, main.columns]
    pair = _screen(design.pair, design.pair_rank, data, 8, X @ main.signed)
    phi = np.column_stack((X, design.pair[:, pair.columns]))
    mu, C, U, intercepts = _random_effects(phi, data, np.r_[main.activity, pair.activity])
    p = X.shape[1]
    # C is diagonal by construction. Discard only the cross-block entries of U.
    U[:p, p:] = U[p:, :p] = 0.
    report = {}
    if diagnostics:
        ranks = [int(np.linalg.matrix_rank(phi[rows] - phi[rows].mean(axis=0)))
                 for rows, _, _ in data]
        report = dict(selected_main=main.groups.tolist(),
                      selected_pairs=design.pairs[pair.groups].tolist(),
                      source_ranks=ranks, main_ranks=main.ranks.tolist(),
                      pair_ranks=pair.ranks.tolist(), **_sign_rectangles(design, data))
    calls = sum(int((2*a + 1).sum()) for _, _, a in data)
    return SourceArchive(phi, mu, C, U, intercepts, X.shape[1], main.ranks, pair.ranks,
                         report, calls)


@dataclass(frozen=True)
class _Expert:
    raw: np.ndarray
    skew: np.ndarray
    log_Z: float


def predict(design, archive, train, s2, r, test, *, methods=None, cold_fit=None):
    """Predict all requested log variances from shared target data and archive.

    Use uncorrected Laplace evidence for the odds. Apply the dual-safe leading
    skew correction inside each expert before averaging its predictions.
    """
    if methods is None:
        methods = (COLD,) if archive is None else METHODS
    methods = tuple(methods)
    if not methods or not set(methods).issubset(METHODS):
        raise ValueError("unknown or empty categorical transfer method list")
    if archive is None and set(methods) != {COLD}:
        raise ValueError("transfer requires a fitted archive")
    train, test = np.asarray(train), np.asarray(test)
    n = len(train)
    rows = np.r_[train, test]
    K0 = design.cold[np.ix_(rows, train)]
    zero = np.zeros(len(rows))

    def expert(mean, kernel, *, factor=False):
        K = kernel + 4.  # single shared intercept
        # Enforce exact numerical symmetry on the mathematically symmetric n x n
        # training block so BLAS summation rounding never trips likelihood.py's 1e-14 check.
        K_train = 0.5 * (K[:n] + K[:n].T)
        try:
            if factor:
                # The frozen basis control supports a singular prior exactly.
                s, a = contrast_data(s2, r)
                fit = _solve_sites(s, a, mean[:n], K_train)
            else:
                fit = fit_gamma_laplace(s2, r, mean[:n], K_train)
        except RuntimeError:
            # Rare pool modes give large kernel entries. If cancellation in
            # K @ alpha stalls Newton, repeat the same frozen site solve with
            # extended precision products and the original gradient tolerance.
            s, a = contrast_data(s2, r)
            prior, jitter = (K_train, 0.) if factor else _positive_definite(K_train, n, 1e-6)
            fit = _solve_sites(s, a, mean[:n], prior.astype(np.longdouble), jitter)
        raw = mean[n:] + K[n:] @ fit.alpha
        # A test diagonal only enters the unused predictive variance.
        skew, _ = fit.predict_skew(mean[n:], K[n:], 1.)
        return _Expert(raw, skew, fit.log_Z)

    out = {}
    if set(methods) & {COLD, PRIMARY, RAW, CAL}:
        key = (id(design), train.tobytes(), test.tobytes(),
               np.asarray(s2, float).tobytes(), np.asarray(r, float).tobytes())
        if cold_fit is None:
            cold = expert(zero, K0)
        else:
            if key not in cold_fit:
                cold_fit[key] = expert(zero, K0)
            cold = cold_fit[key]
        out[COLD] = cold.skew
    if set(methods) == {COLD}:
        return out

    X = archive.phi[rows]
    mean = X @ archive.mu
    floor = .05*K0
    if set(methods) & {PRIMARY, RAW, POOL, CAL}:
        warm = expert(mean, X @ archive.V @ X[:n].T + floor)
        out[POOL] = warm.skew
    if set(methods) & {PRIMARY, RAW}:
        w = softmax([cold.log_Z, warm.log_Z])
        out[PRIMARY] = w[0]*cold.skew + w[1]*warm.skew
        out[RAW] = w[0]*cold.raw + w[1]*warm.raw
    if CAL in methods:
        # Separate unit-variance slopes on the main and pair source scores.
        p = archive.main_width
        scores = np.column_stack((X[:, :p] @ archive.mu[:p], X[:, p:] @ archive.mu[p:]))
        cal = expert(zero, scores @ scores[:n].T + floor)
        w = softmax(np.log([.5, .25, .25]) + [cold.log_Z, warm.log_Z, cal.log_Z])
        out[CAL] = w[0]*cold.skew + w[1]*warm.skew + w[2]*cal.skew
    if DIAG in methods:
        # Frozen DiagRE has zero mean and independent source second moments.
        basis = X * np.sqrt(np.diag(archive.V) + archive.mu**2)
        diag = expert(zero, basis @ basis[:n].T, factor=True)
        out[DIAG] = diag.skew
    return {method: out[method] for method in methods}
