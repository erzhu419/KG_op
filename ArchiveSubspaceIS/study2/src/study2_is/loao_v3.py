"""Archive-only fitting, independent-pair LOAO scores and the B1/B2 rules.

The scored proposal is a symmetric surrogate. Scores concern a fixed hinge
or a frozen coefficient, and exclude pilot and coefficient fitting risk.
Only the full fit is passed to target simulation.
"""

from itertools import product
from typing import NamedTuple

import numpy as np

from . import baselines, gates_and_estimators as gates, subspace


PILOTS = {128: 16, 256: 24, 512: 24}
ALPHAS = (0.10, 0.25, 0.50, 0.75)
METRICS = ("hinge", "p_cv", "p_raw")
SCALE = 1.15


class Basis(NamedTuple):
    U: np.ndarray
    modes: np.ndarray
    weights: np.ndarray

    @property
    def nominal(self):
        return self.U.shape[1] == 0 or len(self.modes) == 0


def validate_archive(archive, *, mini=False):
    """Return (group, sign) row indices in deterministic group-ID order."""
    blocks = subspace._blocks(archive)
    if len(blocks) < 2 or (not mini and len(blocks) != 12):
        raise ValueError("LOAO requires twelve tasks")
    seen, pairs = set(), []
    for Z, losses, ids in blocks:
        if (len(Z) < 8 or len(Z) % 4 or not Z.shape[1]
                or (not mini and len(Z) != 4096)):
            raise ValueError("Expected 4096 rows with two equal independent-pair halves")
        if ids.dtype.kind not in "iuUS":
            raise ValueError("Group IDs must be integers or strings")
        groups, counts = np.unique(ids, return_counts=True)
        if not np.all(counts == 2):
            raise ValueError("Each independent group must have exactly two rows")
        if not seen.isdisjoint(groups.tolist()):
            raise ValueError("Archive tasks share base draw group IDs")
        seen.update(groups.tolist())
        pair = np.argsort(ids, kind="stable").reshape(-1, 2)
        if not np.array_equal(Z[pair[:, 0]], -Z[pair[:, 1]]):
            raise ValueError("Broken antithetic pair")
        pairs.append(pair)
    return pairs


def _fit(archive, seed, *, mini, full=False):
    op = subspace.M1_sample_weighted_delta(archive, q0=0.05)
    k = subspace.select_rank_wishart_interlacing(
        op, rng=seed, k_max=8, n_mc=20 if mini else 400, alpha_rank=0.05)
    m = baselines._tune_axis_rank(op.tail_Z, k_max=8)

    def fit(U):
        return Basis(U, *subspace.fit_archive_modes(op.tail_Z, U, max_modes=6, seed=seed))

    fitted = dict(R=fit(subspace.leading_subspace(op, k)),
                  A=fit(subspace.fit_axis_aligned_subspace(op.tail_Z, m)))
    if full:
        matched = fitted["A"] if k == m else fit(subspace.fit_axis_aligned_subspace(op.tail_Z, k))
        fitted.update(tail=op.tail_Z, matched=matched)
    return fitted


def q_sym_sqrt(basis):
    """Expand the smoothed pair masses into positive then negative arms."""
    basis = Basis(*basis)
    if basis.nominal:
        return np.empty((0, basis.U.shape[1])), np.empty(0)
    modes, masses = gates._centers(basis.modes, basis.weights, basis.U.shape[1])
    roots = np.sqrt(masses)
    return np.vstack((modes, -modes)), np.tile(roots / roots.sum() / 2, 2)


def _log_tilt(Z, basis, pi=None):
    if basis.nominal:
        return np.zeros(len(Z))
    centers, symmetric = q_sym_sqrt(basis)
    return gates._log_tilt_ratio(
        Z @ basis.U, centers, symmetric if pi is None else pi,
        np.full(basis.U.shape[1], SCALE))


def ra_density_ratio(Z, R, A, alpha=0.10):
    """Full dQ/dP. Each arm retains a nominal independent orthogonal complement."""
    R, A = Basis(*R), Basis(*A)
    if not 0 < alpha <= 1:
        raise ValueError("A defensive nominal component is required")
    if alpha == 1 or (R.nominal and A.nominal):
        return np.ones(len(Z))
    log_average = np.logaddexp(_log_tilt(Z, R), _log_tilt(Z, A)) - np.log(2)
    return alpha + (1 - alpha) * np.exp(log_average)


def fixed_50_50_ra_mixture(R, A, B, rng, alpha=0.10):
    """No-pilot hedge. Reweight each draw under both arms, regardless of origin."""
    R, A = Basis(*R), Basis(*A)
    if not 0 < alpha <= 1 or R.U.shape[0] != A.U.shape[0]:
        raise ValueError("Invalid defensive mixture")
    if alpha == 1 or (R.nominal and A.nominal):
        return rng.standard_normal((B, R.U.shape[0])), np.ones(B)
    Z = np.empty((B, R.U.shape[0]))
    which = rng.integers(2, size=B)
    for j, arm in enumerate((R, A)):
        rows = which == j
        Z[rows], _ = gates.draw_subspace_mixture(
            arm.U, *q_sym_sqrt(arm), int(rows.sum()), rng, comp_scale=SCALE,
            alpha=1.0 if arm.nominal else alpha)
    return Z, 1.0 / ra_density_ratio(Z, R, A, alpha)


def antithetic_mc(d, B, rng):
    """Interleave signs so that RU cross-fitting keeps whole pairs together."""
    if B <= 0 or B % 4:
        raise ValueError("Each integration half must contain whole pairs")
    base = rng.standard_normal((B // 2, d))
    return np.stack((base, -base), axis=1).reshape(B, d), np.ones(B)


def coord_projected_ce_is(task, B, rng, U_A, Z_tail, **kwargs):
    """The archive CE comparator with its fitted frame fixed to the tuned axes."""
    return baselines.archive_projected_ce_is(task, B, rng, U_A, Z_tail, **kwargs)


def archive_only_policy_selection(policy_losses, premiums=0.0):
    """Zero-target-call decision. Average fitted risks over equally weighted days."""
    losses = np.asarray(policy_losses, dtype=float)
    if losses.ndim != 3 or losses.shape[2] != 6 or not len(losses):
        raise ValueError("Expected archive losses with shape (tasks, draws, 6)")
    weights = np.ones(losses.shape[1])
    costs = np.array([[gates.weighted_ru_cvar(column, weights) for column in day.T]
                      for day in losses]) + np.asarray(premiums, dtype=float)
    if costs.shape != (len(losses), 6) or not np.isfinite(costs).all():
        raise ValueError("One finite cost per archive task and policy required")
    return int(np.argmin(costs.mean(axis=0)))


def leverage_geometry(U, tail, k_axis):
    """Round 5 latent-coordinate statistics, with nulls for undefined ratios."""
    d, k = U.shape
    scores = (tail.mean(axis=0)**2 + 0.5 * (tail.var(axis=0) - 1)**2
              if len(tail) else np.zeros(d))
    order = np.argsort(-scores, kind="stable")
    lev = (U * U).sum(axis=1)
    best = np.argsort(-lev, kind="stable")
    eff = float(k**2 / (lev @ lev)) if k else None
    rows = []
    for m in dict.fromkeys((k, k_axis)):
        axes = order[:m]
        rows.append(dict(
            d=d, k=k, m=m, effective_count=eff, eff_over_d=eff / d if k else None,
            m_over_d=m / d, C_m=float(lev[axes].sum() / k) if k else None,
            C_max=float(lev[best[:m]].sum() / k) if k else None,
            score_share=float(scores[axes].sum() / scores.sum()) if scores.sum() else None))
    return rows


def pair_u_statistic(h, W):
    """Estimate the two variance components using independent antithetic groups.

    Only the cross-group term D uses pair averages. For numerical stability
    mean(h²) - D is evaluated as the average within-pair variance plus the
    unbiased between-pair variance. All moment arithmetic uses long doubles.
    """
    h, W = np.asarray(h, dtype=np.longdouble), np.asarray(W, dtype=np.longdouble)
    if (h.ndim != 2 or h.shape[1] != 2 or W.shape != h.shape or len(h) < 2
            or not np.isfinite(h).all() or not np.isfinite(W).all() or np.any(W <= 0)):
        raise ValueError("Expected at least two pairs with finite rows and positive weights")
    z = h.mean(axis=1)
    G = len(z)
    D = (z.sum()**2 - z @ z) / (G * (G - 1))
    N_P = ((h[:, 0] - h[:, 1])**2).mean() / 4 + z.var(ddof=1)
    squared = h**2
    d = (W * squared).sum(axis=1)
    mass = d.sum()
    N_Q = N_P if np.all(W == 1) else mass / (2 * G) - D
    return dict(D=float(D), N_P=float(N_P), N_Q=float(N_Q),
                contributing_pairs=int(np.count_nonzero(d)),
                pair_ess=float(mass**2 / (d @ d)) if mass else 0.0,
                largest_pair_share=float(d.max() / mass) if mass else 0.0)


def _slope(hit, W, alpha):
    denominator = W.mean() - 1
    if alpha == 1 or denominator <= 1e-12:
        return 0.0
    beta = ((W - 1) * hit).mean() / denominator
    return float(np.clip(beta, 0, min(1.0, hit.mean())))


def _signed_weights(Z, hit, basis):
    """Assign nominal training rows to nearest arms for sign sensitivity only."""
    if basis.nominal:
        return np.empty(0)
    centers, _ = q_sym_sqrt(basis)
    Y = Z @ basis.U
    labels = np.argmax(Y @ centers.T - 0.5 * np.sum(centers**2, axis=1), axis=1)
    counts = np.bincount(labels, minlength=len(centers))
    hits = np.bincount(labels[hit], minlength=len(centers))
    return gates.pilot_arm_weights(
        *np.split(hits, 2), *np.split(counts, 2), basis.weights, "G_C_sqrt")


def _vertex_ratios(Z, basis):
    """Each row is the log tilt for one extreme sign vector."""
    if basis.nominal:
        return np.empty((0, len(Z)))
    centers, symmetric = q_sym_sqrt(basis)
    J = len(basis.weights)
    signs = np.array(list(product((0.01, 0.99), repeat=J)))
    pi = np.hstack((signs, 1 - signs)) * (2 * symmetric)
    Y = Z @ basis.U
    scales = np.full(Y.shape[1], SCALE)
    return np.array([gates._log_tilt_ratio(Y, centers, p, scales) for p in pi])


def _direction(train, test, L, W, eta, alpha):
    b = _slope(L[train] > 0, W[train], alpha)
    y = L[test]
    integrands = dict(hinge=np.maximum(y - eta, 0), p_raw=(y > 0).astype(float),
                      p_cv=(y > 0) - b)
    stats = {key: pair_u_statistic(value, W[test]) for key, value in integrands.items()}
    return dict(eta=eta, slope=b, **stats), integrands


def _envelope(moments):
    """The last row is the additional abstention candidate W = 1."""
    return dict(n_vertices=len(moments) - 1, abstention_included=True,
                **{key: float(value) for key, value in zip(METRICS, moments.max(axis=0))})


def _pool(directions, nominal):
    """Resolve validity only after summing directions. Never average ratios."""
    pooled = {}
    for key in METRICS:
        p = sum(d[key]["N_P"] for d in directions)
        q = sum(d[key]["N_Q"] for d in directions)
        valid = p > 0 and q >= 0 and np.isfinite(p) and np.isfinite(q)
        pooled[key] = dict(N_P=p, N_Q=q, valid=bool(valid))
    scores = {}
    for B, n0 in PILOTS.items():
        factor = 1.0 if nominal else B / (B - n0)
        scores[str(B)] = {
            key: factor * cell["N_Q"] / cell["N_P"] if cell["valid"] else None
            for key, cell in pooled.items()}
    return dict(directions=directions, pooled=pooled, scores=scores)


def _score_arm(basis, Z, L, pair):
    halves = np.split(pair, 2)
    log_tilt = _log_tilt(Z, basis)
    directions = []
    for train, test in (halves, halves[::-1]):
        rows = L[train].ravel()
        _, eta = gates.weighted_ru_cvar(rows, np.ones(len(rows)), return_eta=True)
        pi = _signed_weights(Z[train.ravel()], rows > 0, basis)
        directions.append((train, test, eta, _log_tilt(Z, basis, pi),
                           _vertex_ratios(Z[test.ravel()], basis)))

    grid = {}
    for alpha in ALPHAS:
        W = gates._defensive_weights(log_tilt, alpha)
        primary, signed, vertices = [], [], []
        for train, test, eta, signed_log, vertex_logs in directions:
            stats, integrands = _direction(train, test, L, W, eta, alpha)
            signed_W = gates._defensive_weights(signed_log, alpha)
            signed.append(_direction(train, test, L, signed_W, eta, alpha)[0])
            # Hold both the threshold and the symmetric training slope fixed.
            weights = np.vstack((gates._defensive_weights(vertex_logs, alpha),
                                 np.ones(test.size)))
            squares = np.column_stack([integrands[k].ravel()**2 for k in METRICS])
            moments = weights @ squares / test.size
            vertices.append(moments)
            stats["extreme_sign_envelope"] = _envelope(moments)
            primary.append(stats)
        grid[str(alpha)] = dict(**_pool(primary, basis.nominal),
                                extreme_sign_envelope=_envelope(np.mean(vertices, axis=0)),
                                half_split_signed=_pool(signed, basis.nominal))
    return dict(rank=basis.U.shape[1], n_modes=len(basis.modes),
                nominal=basis.nominal, grid=grid)


def _valid(x):
    return x is not None and np.isfinite(x) and x >= 0


def _mean12(scores):
    if len(scores) != 12 or not all(map(_valid, scores)):
        return None
    return float(np.mean(scores))


def select_basis(r_hinge, a_hinge):
    """Asymmetric decision at the fixed reference budget and alpha."""
    r, a = _mean12(r_hinge), _mean12(a_hinge)
    supported = r is not None and a is not None
    wins = sum(int(y < x) for x, y in zip(r_hinge, a_hinge)
               if _valid(x) and _valid(y))
    switch = supported and a <= 0.90 * r and wins >= 7
    return dict(selected="A" if switch else "R", selection_supported=supported,
                wins_A=wins, R_hinge=r, A_hinge=a)


def route_objectives(grid):
    """Use complete-task means, with None for an unresolved grid cell."""
    candidates = {str(a): grid.get(str(a), grid.get(a, {})) for a in ALPHAS}
    candidates["mc_full"] = dict.fromkeys(METRICS, 1.0)
    p = candidates["0.1"].get("p_cv")
    decoupled = 0.10 if _valid(p) and p < 1 else "mc_full"
    feasible = [a for a in (*ALPHAS, "mc_full")
                if _valid(candidates[str(a)].get("p_cv"))
                and candidates[str(a)]["p_cv"] <= 1.15
                and _valid(candidates[str(a)].get("hinge"))]
    joint = min(feasible, key=lambda a: (candidates[str(a)]["hinge"],
                                         -1.0 if a == "mc_full" else -a))
    return dict(decoupled_p=decoupled, decoupled_cvar=0.10, joint=joint,
                grid=candidates, feasible=feasible)


def fit_loao(archive, seed=0, *, mini=False):
    """Validate, cross-fit each representation, then refit both once.

    A mini fixture relaxes only the archive sizes and Wishart simulation count.
    Results of that fixture never support a confirmatory basis switch.
    """
    archive = subspace._blocks(archive)
    pairs = validate_archive(archive, mini=mini)
    seeds = np.random.SeedSequence(seed).generate_state(len(archive) + 1)
    folds = []
    for t, (Z, L, _) in enumerate(archive):
        fitted = _fit(archive[:t] + archive[t + 1:], int(seeds[t]), mini=mini)
        fold = {arm: _score_arm(basis, Z, L, pairs[t]) for arm, basis in fitted.items()}
        differences = {}
        for alpha in map(str, ALPHAS):
            r, a = (fold[arm]["grid"][alpha]["scores"] for arm in ("R", "A"))
            differences[alpha] = {
                B: {k: r[B][k] - a[B][k] if _valid(r[B][k]) and _valid(a[B][k])
                     else None for k in METRICS} for B in r}
        folds.append(dict(t=t, seed=int(seeds[t]), R_minus_A=differences, **fold))

    def series(arm, alpha, B, key):
        return [f[arm]["grid"][str(alpha)]["scores"][str(B)][key] for f in folds]

    decision = select_basis(*(series(arm, 0.10, 256, "hinge") for arm in ("R", "A")))
    if mini:
        decision.update(selected="R", selection_supported=False)
    routes = {}
    for B in PILOTS:
        grid = {str(a): {k: _mean12(series(decision["selected"], a, B, k))
                         for k in METRICS} for a in ALPHAS}
        routes[str(B)] = route_objectives(grid)
    decision.update(routes=routes, refit_seed=int(seeds[-1]), mini=mini)
    result = _fit(archive, int(seeds[-1]), mini=mini, full=True)
    geometry = leverage_geometry(result["R"].U, result["tail"], result["A"].U.shape[1])
    return dict(**result, decision=decision, folds=folds, geometry=geometry)
