"""Offline archive operators, conditional Gaussian rank tests and proposal modes."""

from typing import NamedTuple

import numpy as np
from scipy.spatial.distance import cdist


class TailOperatorResult(NamedTuple):
    """Rows count tail observations, while weights count independent base draws.

    Group IDs are global across tasks. Each weight is the sum of row masses
    for one distinct ID in ascending order, including both signs and reuses.
    """

    matrix: np.ndarray
    tail_Z: np.ndarray
    group_weights: np.ndarray
    task_counts: np.ndarray
    n_tail: int


class _SquaredExcess(TailOperatorResult):
    """A block product has no linear weighted-Wishart representation."""


def collect_antithetic_archive(tasks, n_per_task, rng, *, shared_draws=False):
    """Return one (Z, losses, group_ids) triple per task.

    Each task receives 2 * floor(n_per_task / 2) rows. With shared_draws,
    all tasks use the same rows and IDs. Otherwise ID ranges are disjoint.
    """
    if n_per_task < 0:
        raise ValueError("n_per_task must be nonnegative")
    rng = np.random.default_rng(rng)
    n = n_per_task // 2
    archive = []
    for i, task in enumerate(tasks):
        if i and task.d != archive[0][0].shape[1]:
            raise ValueError("All tasks must have the same input dimension")
        if not shared_draws or i == 0:
            half = rng.standard_normal((n, task.d))
            Z = np.vstack((half, -half))
            ids = np.tile(i * n + np.arange(n), 2)
        losses = np.asarray(task.evaluate(Z), dtype=float) if n else np.empty(0)
        archive.append((Z, losses, ids))
    return archive


def _blocks(archive):
    blocks = []
    for Z, losses, ids in archive:
        Z = np.asarray(Z, dtype=float)
        losses = np.asarray(losses, dtype=float)
        ids = np.asarray(ids)
        if Z.ndim != 2 or losses.shape != (len(Z),) or ids.shape != (len(Z),):
            raise ValueError("Each archive block needs a matrix and one loss and ID per row")
        if blocks and Z.shape[1] != blocks[0][0].shape[1]:
            raise ValueError("Inconsistent archive dimensions")
        if not np.isfinite(Z).all() or not np.isfinite(losses).all():
            raise ValueError("Archive draws and losses must be finite")
        blocks.append((Z, losses, ids))
    return blocks


def _group_masses(ids, row_weights):
    _, groups = np.unique(np.concatenate(ids), return_inverse=True)
    return np.bincount(groups, weights=row_weights)


def _linear_delta(archive, q0, cap):
    if not 0 < q0 <= 1:
        raise ValueError("q0 must be in (0, 1]")
    blocks = _blocks(archive)
    d = blocks[0][0].shape[1] if blocks else 0
    tails, ids = [], []
    for Z, losses, groups in blocks:
        cutoff = max(0.0, np.quantile(losses, 1 - q0)) if len(losses) else 0.0
        selected = losses > cutoff
        tails.append(Z[selected])
        ids.append(groups[selected])
    counts = np.array([len(t) for t in tails], dtype=int)
    if not counts.any():
        return TailOperatorResult(np.zeros((d, d)), np.empty((0, d)), np.empty(0), counts, 0)

    if cap is None:
        cap = max(20.0, np.median(counts[counts > 0]))
    if not cap > 0:
        raise ValueError("c_cap must be positive")
    masses = np.minimum(counts, cap)
    row_weights = np.repeat(masses / np.maximum(1, counts), counts) / masses.sum()
    tail_Z = np.concatenate(tails)
    scaled = tail_Z * np.sqrt(row_weights[:, None])
    delta = scaled.T @ scaled - np.eye(d)
    return TailOperatorResult(delta, tail_Z, _group_masses(ids, row_weights), counts, len(tail_Z))


def M1_sample_weighted_delta(archive, q0=0.1):
    """Pool strict positive upper-tail rows with equal mass per row."""
    return _linear_delta(archive, q0, np.inf)


def M1b_capped_task_weighted_delta(archive, q0=0.1, c_cap=None):
    """Cap each task's mass at c_cap, defaulting to max(20, median positive count)."""
    return _linear_delta(archive, q0, c_cap)


def M2_indep_block_symmetrized_sq_excess(archive, threshold=0.0, rng=0):
    """Average symmetrized products at a fixed scalar or per-task threshold.

    Supply cutoffs fixed independently of both blocks. A quantile fitted
    jointly on A and B would couple the two moment estimates. Split whole
    base groups before selecting tails. Tasks with fewer than ten tail rows
    or an empty half contribute zero rows. For descriptive group masses each
    eligible task receives equal mass, split equally between its two blocks.
    """
    blocks = _blocks(archive)
    d = blocks[0][0].shape[1] if blocks else 0
    cutoffs = np.broadcast_to(np.asarray(threshold, dtype=float), (len(blocks),))
    rng = np.random.default_rng(rng)
    counts = np.zeros(len(blocks), dtype=int)
    matrix = np.zeros((d, d))
    tails, ids, weights = [], [], []
    for i, (Z, losses, groups) in enumerate(blocks):
        unique, inverse = np.unique(groups, return_inverse=True)
        in_a = rng.permutation(len(unique))[inverse] < len(unique) // 2
        selected = losses > cutoffs[i]
        a, b = Z[selected & in_a], Z[selected & ~in_a]
        if len(a) + len(b) < 10 or not len(a) or not len(b):
            continue
        delta_a = a.T @ a / len(a) - np.eye(d)
        delta_b = b.T @ b / len(b) - np.eye(d)
        ab = delta_a @ delta_b
        matrix += 0.5 * (ab + ab.T)
        counts[i] = len(a) + len(b)
        tails.append(Z[selected])
        ids.append(groups[selected])
        weights.append(np.where(in_a[selected], 0.5 / len(a), 0.5 / len(b)))

    if not tails:
        return _SquaredExcess(matrix, np.empty((0, d)), np.empty(0), counts, 0)
    masses = _group_masses(ids, np.concatenate(weights) / len(tails))
    return _SquaredExcess(matrix / len(tails), np.concatenate(tails), masses, counts, int(counts.sum()))


def _linear_matrix(result):
    if isinstance(result, _SquaredExcess):
        raise ValueError("Calibrate rank on M1 or M1b before taking positive M2 eigenvalues")
    matrix = result.matrix if isinstance(result, TailOperatorResult) else np.asarray(result)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Expected a square excess moment matrix")
    return matrix


def select_rank_mp(result, n_tail=None, *, k_max=8):
    """Raw MP ablation using the row count before collapsing duplicate groups."""
    matrix = _linear_matrix(result)
    if isinstance(result, TailOperatorResult):
        n_tail = result.n_tail
    if n_tail is None or n_tail < 0 or k_max < 0:
        raise ValueError("Provide nonnegative n_tail and k_max")
    if not n_tail:
        return 0
    edge = (1.0 + np.sqrt(len(matrix) / n_tail)) ** 2 - 1.0
    return min(k_max, int(np.count_nonzero(np.linalg.eigvalsh(matrix) > edge)))


def _wishart_exceedances(rng, dimension, weights, n_mc, observed):
    # Bound the temporary array size even when the archive contains many groups.
    n_groups = len(weights)
    batch = max(1, 1_000_000 // (n_groups * dimension))
    root_weights = np.sqrt(weights)[:, None]
    exceedances = 0
    for start in range(0, n_mc, batch):
        X = rng.standard_normal((min(batch, n_mc - start), n_groups, dimension))
        X *= root_weights
        Xt = X.swapaxes(1, 2)
        gram = X @ Xt if n_groups < dimension else Xt @ X
        exceedances += np.count_nonzero(np.linalg.eigvalsh(gram)[:, -1] >= observed)
    return exceedances


def select_rank_wishart_interlacing(
    result, rng=0, *, group_weights=None, k_max=8, n_mc=400, alpha_rank=0.05
):
    """Return the first rank not rejected by conditional Gaussian interlacing.

    Accept an M1/M1b result or a matrix with explicit group_weights. For
    candidate r, the unobserved orthogonal complement has dimension d - r.
    Its Gaussian coordinates must be independent of the selection and weights.
    """
    matrix = _linear_matrix(result)
    if k_max < 0 or n_mc <= 0 or not 0 < alpha_rank < 1:
        raise ValueError("Invalid rank test parameters")
    if isinstance(result, TailOperatorResult):
        if result.n_tail == 0:
            return 0
        group_weights = result.group_weights
    weights = np.asarray(group_weights, dtype=float)
    if weights.ndim != 1 or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Expected a vector of nonnegative group weights")
    weights = weights[weights > 0]
    if not len(weights):
        return 0
    weights = weights / weights.sum()
    rng = np.random.default_rng(rng)
    eigenvalues = np.linalg.eigvalsh(matrix)[::-1]
    limit = min(k_max, len(matrix))
    for r in range(limit):
        exceedances = _wishart_exceedances(rng, len(matrix) - r, weights, n_mc, 1 + eigenvalues[r])
        if (1 + exceedances) / (n_mc + 1) > alpha_rank:
            return r
    return limit


def leading_subspace(result, k):
    """Extract the leading k eigenvectors, restricting M2 to positive eigenvalues."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    if not k or not result.n_tail:
        return np.empty((len(result.matrix), 0))
    values, vectors = np.linalg.eigh(result.matrix)
    if isinstance(result, _SquaredExcess):
        k = min(k, np.count_nonzero(values > 0))
    return vectors[:, ::-1][:, :k]


def fit_axis_aligned_subspace(Z_tail, k):
    """Select coordinate axes by mean shift and marginal variance distortion."""
    Z_tail = np.asarray(Z_tail, dtype=float)
    if Z_tail.ndim != 2 or k < 0:
        raise ValueError("Expected a tail matrix and nonnegative rank")
    d = Z_tail.shape[1]
    if not len(Z_tail) or not k:
        return np.empty((d, 0))
    scores = Z_tail.mean(axis=0) ** 2 + 0.5 * (Z_tail.var(axis=0) - 1.0) ** 2
    return np.eye(d)[:, np.argsort(-scores, kind="stable")[:k]]


def _ray_distances(Y, centers):
    """Squared distance to the nearer of the two representatives of each ray."""
    return np.minimum(cdist(Y, centers, "sqeuclidean"), cdist(Y, -centers, "sqeuclidean"))


def _ray_signs(Y, assigned):
    """Treat roundoff at exact right angles as a tie in any orthonormal basis."""
    dots = np.einsum("ij,ij->i", Y, assigned)
    scale = np.linalg.norm(Y, axis=1) * np.linalg.norm(assigned, axis=1)
    return np.where(np.abs(dots) <= 16 * Y.shape[1] * np.finfo(float).eps * scale,
                    0.0, np.sign(dots))


def _fit_rays(Y, max_modes, rng):
    """Fit antipodal Lloyd clusters from prefixes of one ray k-means++ seeding."""
    n, k = Y.shape
    choices = [rng.integers(n)]
    distances = np.full(n, np.inf)
    best_score = np.inf
    rtol = 16 * k * np.finfo(float).eps
    for j in range(1, min(max_modes, n) + 1):
        centers = Y[choices]
        distances = np.minimum(distances, _ray_distances(Y, centers[-1:])[:, 0])
        previous = None
        for _ in range(100):
            squared = _ray_distances(Y, centers)
            # Choose the first seed on distance ties, including roundoff after rotation.
            labels = (squared <= (1 + rtol) * squared.min(axis=1, keepdims=True)).argmax(axis=1)
            counts = np.bincount(labels, minlength=j)
            signs = _ray_signs(Y, centers[labels])
            signs[signs == 0] = 1
            assignment = signs * (labels + 1)
            if not counts.all() or np.array_equal(assignment, previous):
                break
            centers = np.zeros((j, k))
            np.add.at(centers, labels, signs[:, None] * Y)
            centers /= counts[:, None]
            previous = assignment
        if counts.all():
            # Classification BIC under unit spherical within-mode covariance.
            residual = _ray_distances(Y, centers)[np.arange(n), labels].sum()
            score = residual - 2 * (counts @ np.log(counts / n)) + (j * k + j - 1) * np.log(n)
            if score < best_score * (1 - rtol):
                best_score = score
                best = centers, labels, counts
        mass = distances.sum()
        if mass == 0 or j == max_modes:
            break
        choices.append(rng.choice(n, p=distances / mass))
    return best


def fit_archive_modes(Z_tail, U_hat, max_modes=6, seed=0):
    """Return J oriented base centers and smoothed pair masses.

    Cluster projected observations by antipodal distance, then orient each
    base center toward its most frequent source sign. The online proposal
    uses the base centers and their negatives as distinct arms. A zero
    center stays at the origin when shrinkage removes the entire shift.
    """
    return _archive_fit(Z_tail, U_hat, max_modes, seed)[:2]


def fit_archive_modes_with_cluster_radii(Z_tail, U, max_modes=6, quantile=0.75, *, seed=0):
    """Return the usual fit plus one projected radial quantile per original ray.

    Labels come directly from the antipodal fit. Reassigning points to the
    oriented, shrunken and capped modes can change cluster membership.
    """
    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be in [0, 1]")
    modes, weights, Y, labels = _archive_fit(Z_tail, U, max_modes, seed)
    norms = np.linalg.norm(Y, axis=1)
    radii = np.array([np.quantile(norms[labels == j], quantile) for j in range(len(modes))])
    return modes, weights, radii


def _archive_fit(Z_tail, U_hat, max_modes, seed):
    if max_modes < 1:
        raise ValueError("max_modes must be positive")
    Y = np.asarray(Z_tail, dtype=float) @ np.asarray(U_hat, dtype=float)
    n, k = Y.shape
    if not k or not n:
        return np.empty((0, k)), np.empty(0), Y, np.empty(0, dtype=int)
    if not np.isfinite(Y).all():
        raise ValueError("Projected tail rows must be finite")
    centers, labels, counts = _fit_rays(Y, max_modes, np.random.default_rng(seed))
    signs = _ray_signs(Y, centers[labels])
    centers[np.bincount(labels, weights=signs) < 0] *= -1
    norm_sq = (centers**2).sum(axis=1)
    shrink = np.maximum(0.0, 1.0 - (k / counts) / np.maximum(norm_sq, 1e-12))
    centers *= shrink[:, None]
    centers /= np.maximum(1.0, np.linalg.norm(centers, axis=1, keepdims=True) / 3.0)
    weights = (counts + 0.5) / (n + 0.5 * len(counts))
    return centers, weights, Y, labels
