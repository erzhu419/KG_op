"""Source-only support selection. Transfer column IDs in the frozen dictionary."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import logging
from time import process_time

import numpy as np

from .protocol import permuted_support, secondary_names
from .streams import Stream
from .types import OperationalContext


def standardized(x):
    a = np.asarray(x, float)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite design or response")
    x = a - a.mean(axis=0)
    rms = np.sqrt(np.mean(x*x, axis=0))
    return np.divide(x, rms, out=np.zeros_like(x), where=np.ptp(a, axis=0) > 0)


@dataclass(frozen=True)
class SourceTask:
    context: OperationalContext
    indices: np.ndarray
    losses: np.ndarray
    study_id: str
    track: str
    replay_id: int
    depth: int
    scenario_keys_sha256: str

    def __post_init__(self):
        if (self.context.split != "source" or self.losses.ndim != 2
                or self.indices.ndim != 1 or self.indices.dtype.kind not in "iu"
                or np.any(self.indices < 0) or np.any(self.indices >= self.context.menu_size)
                or len(self.indices) != len(self.losses) or len(self.indices) % 2
                or not len(self.indices) or self.losses.shape[1] < 2
                or self.depth != self.losses.shape[1]
                or not np.isfinite(self.losses).all()):
            raise ValueError("need a source task with two iid site halves and replicated losses")

    @property
    def phi(self):
        return standardized(self.context.features)[self.indices]


def archive_draws(stream, menu_size, depth):
    gen = stream.generator()
    indices = gen.integers(menu_size, size=256//depth)
    keys = gen.bit_generator.random_raw((len(indices), depth))
    digest = hashlib.sha256(keys.astype("<u8", copy=False).tobytes()).hexdigest()
    return indices, keys, digest


class ResearchLedger:
    """Carry completed purchases through an exception, including nested purchases."""
    def __init__(self):
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc is not None:
            # completed_calls belongs to the last native batch. Keep it intact.
            partial = getattr(exc, "calls_charged", getattr(exc, "completed_calls", 0))
            exc.calls_charged = self.calls + partial

    def buy(self, evaluator, context, ids, keys, **kwargs):
        expected = len(ids) * len(keys)
        try:
            batch = evaluator.eval_batch(context, ids, keys, **kwargs)
        except Exception as exc:
            count = getattr(exc, "calls_charged", getattr(exc, "completed_calls", 0))
            if not isinstance(count, (int, np.integer)) or not 0 <= count <= expected:
                raise RuntimeError("invalid partial path count") from exc
            raise
        self.calls += batch.calls_charged
        if batch.calls_charged != expected or batch.scalar_losses.shape != (len(ids), len(keys)):
            raise RuntimeError("research batch call mismatch")
        return batch


def buy_archive(contexts, evaluator, replay_id, *, depth=8, study_id="p4v2", track="ems"):
    """Independent sites with replacement. Duplicate actions still buy fresh draws."""
    if depth not in (2, 4, 8, 16, 32):
        raise ValueError("unregistered source replication depth")
    archive = []
    with ResearchLedger() as ledger:
        for c in contexts:
            if c.split != "source":
                raise PermissionError("archive restricted to source")
            seed = Stream(study_id, track, c.origin_id, replay_id, f"archive:{depth}")
            indices, keys, digest = archive_draws(seed, c.menu_size, depth)
            observations = []
            for idx, row in zip(indices, keys):
                result = ledger.buy(evaluator, c, [int(idx)], row.tolist())
                observations.append(result.scalar_losses[0])
            archive.append(SourceTask(c, indices, np.array(observations), study_id, track,
                                      replay_id, depth, digest))
    return tuple(archive)


@dataclass(frozen=True)
class Decoding:
    scores: np.ndarray
    ranking: tuple[int, ...]
    zero_denominators: tuple[tuple[int, int], ...]
    projections: np.ndarray

    def support(self, k=4):
        return self.ranking[:k]


def _rank(q, z, zero=()):
    if not np.isfinite(q).all():
        raise ValueError("nonfinite source scores")
    return Decoding(q, tuple(np.argsort(-q, kind="stable").tolist()), tuple(zero), z)


def split_half_projection(phi, variances):
    """phi is (task, site, feature), already normalized on each full menu."""
    x, v = np.asarray(phi, float), np.asarray(variances, float)
    if (x.ndim != 3 or x.shape[:2] != v.shape or x.shape[1] % 2
            or np.any(v < 0) or not np.isfinite(v).all()):
        raise ValueError("invalid split-half design")
    m, n, p = x.shape
    v = v.reshape(m, 2, n//2)
    raw = np.einsum("maij,mai->maj", x.reshape(m, 2, n//2, p), v)
    totals = v.sum(-1, keepdims=True)
    zero = [tuple(pair) for pair in np.argwhere(totals[..., 0] == 0).tolist()]
    if zero:
        logging.getLogger(__name__).warning("Zero variance sums (task, half) %s", zero)
    z = np.divide(raw, totals, out=np.zeros_like(raw), where=totals > 0)
    return _rank((z[:, 0]*z[:, 1]).mean(0), z, zero)


def _inputs(tasks):
    if not tasks or any(a.context.feature_names != tasks[0].context.feature_names for a in tasks):
        raise ValueError("source feature dictionary changed")
    return (np.stack([a.phi for a in tasks]),
            np.stack([a.losses.var(axis=1, ddof=1) for a in tasks]))


def decode(tasks):
    return split_half_projection(*_inputs(tasks))


def _linear_projection(x, values):
    m, n, p = x.shape
    z = np.einsum("maij,mai->maj", x.reshape(m, 2, n//2, p),
                  values.reshape(m, 2, n//2))/(n//2)
    return _rank((z[:, 0]*z[:, 1]).mean(0), z)


def unnormalized_projection(tasks):
    return _linear_projection(*_inputs(tasks))


def common_scale_global(tasks):
    # A single scale cannot change the unnormalized ordering.
    x, v = _inputs(tasks)
    base = _linear_projection(x, v)
    scale = v.mean() or 1.
    return Decoding(base.scores/scale**2, base.ranking, (), base.projections/scale)


def centered_log_var(tasks):
    x, v = _inputs(tasks)
    scale = v.mean(1, keepdims=True)
    logv = np.log(np.maximum(np.divide(v, scale, out=np.zeros_like(v), where=scale>0), 1e-12))
    return _linear_projection(x, logv - logv.mean(1, keepdims=True))


def mean_only_support(tasks):
    x, _ = _inputs(tasks)
    means = np.stack([standardized(a.losses.mean(1)) for a in tasks])
    return _linear_projection(x, means)


def signed_pooling(tasks):
    base = decode(tasks)
    return _rank(base.projections.mean((0, 1))**2, base.projections, base.zero_denominators)


def random_support(tasks, seed=0):
    p = len(tasks[0].context.feature_names)
    return _rank(np.random.Generator(np.random.Philox(seed)).random(p), np.empty((0, p)))


def standardized_multitask_ridge(tasks, penalty=.1):
    """Task-specific slopes, shared feature ranking by row energy, target refit."""
    x, v = _inputs(tasks)
    betas = []
    for design, response in zip(x, v):
        a = design - design.mean(0)
        # Dual form remains well-conditioned with more columns than sites.
        b = np.linalg.solve(a @ a.T + len(a)*penalty*np.eye(len(a)), standardized(response))
        betas.append(a.T @ b)
    beta = np.asarray(betas)
    return _rank((beta**2).mean(0), beta)


def joint_mean_var(tasks):
    """Give the mean and variance projection rankings equal weight in score units."""
    mean = mean_only_support(tasks)
    variance = decode(tasks)
    scores = .5 * (standardized(mean.scores) + standardized(variance.scores))
    return _rank(scores, np.stack([mean.projections, variance.projections]),
                 variance.zero_denominators)


def sign_replication(primary, seed):
    """Compare independent site halves across every column before support selection.

    Shuffle the source labels of half B for the between-task comparison.
    Report sign counts as well as agreements so zero projections are visible.
    """
    a, b = np.sign(primary.projections).transpose(1, 0, 2)
    order = seed.generator().permutation(len(b))

    def compare(left, right):
        products = left * right
        return dict(agree=(products > 0).sum(0).tolist(),
                    disagree=(products < 0).sum(0).tolist(),
                    zero=(products == 0).sum(0).tolist())

    return dict(independent_halves=compare(a, b), shuffled_sources=compare(a, b[order]),
                permutation=order.tolist())


def archive_controls(tasks, primary, evaluator, replay, track, permutation, depths=()):
    """Recalibration controls share the purchase. Each extra depth costs a full archive."""
    secondary_names(depths)
    start = process_time()
    seed = Stream("p4v2", track, "portfolio", replay, "random-support").keys(1)[0]
    selected = primary.support()
    supports = dict(primary=selected, random=random_support(tasks, seed).support(),
                    mean=mean_only_support(tasks).support(), signed=signed_pooling(tasks).support(),
                    multitask=standardized_multitask_ridge(tasks).support(),
                    unnormalized=unnormalized_projection(tasks).support(),
                    log_variance=centered_log_var(tasks).support(),
                    joint_mean_var=joint_mean_var(tasks).support(),
                    permuted=permuted_support(permutation, track, tasks[0].context.feature_names,
                                               selected))
    signs = np.sign(primary.projections.mean((0, 1))[list(selected)]).astype(int).tolist()
    diagnostics = sign_replication(primary, Stream("p4v2", track, "portfolio", replay, "sign-null"))
    research = {}
    with ResearchLedger() as ledger:
        for depth in sorted(depths):
            tick = process_time()
            extra = buy_archive([task.context for task in tasks], evaluator, replay,
                                depth=depth, track=track)
            calls = sum(t.losses.size for t in extra)
            ledger.calls += calls
            name = f"depth_{depth}"
            supports[name] = decode(extra).support()
            research[name] = dict(calls=calls, cpu_seconds=process_time()-tick,
                                  scenario_keys_sha256=[t.scenario_keys_sha256 for t in extra])
    return dict(supports=supports, frozen_sign=signs, sign_replication=diagnostics,
                permutation_sha256=permutation["sha256"], aliases={"common_scale": "unnormalized"},
                research_decode_seconds=process_time()-start, depth_archives=research,
                research_archive_calls=ledger.calls)
