"""Study 1 controllers. Only the offline selector receives development labels."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
import math
from random import Random

import numpy as np

from shared_rule_simopt.discovery._bounds import ceil_scaled_log, log_interval
from shared_rule_simopt.discovery.e_process import BoundedBetting, ClippingGuard, exposure_gate
from shared_rule_simopt.discovery.two_stage_solver import (
    CovariateGuardLocalizer, GuardPlan, GuardReport, TwoStageExceptionSolver,
)
from shared_rule_simopt.experiments.study1_prereg import (
    ALPHA_F, DELTA, DEV_NAMESPACE, PublicDesign, panel_g_data,
)


@dataclass(frozen=True)
class ZeroSampleFirst:
    def solve(self, design: PublicDesign, tape, rng: Random) -> dict:
        return dict(actions=design.prototypes[0], fitted=None)


@dataclass(frozen=True)
class ZeroSampleFair:
    def solve(self, design: PublicDesign, tape, rng: Random) -> dict:
        return dict(actions=tuple(2 * rng.getrandbits(1) - 1 for _ in range(design.M)),
                    fitted=None)


class _Tunable:
    """Offline scoring is separate from each candidate's public solve interface."""

    @classmethod
    def _dev_paths(cls, design, new_tape, private, grid):
        for candidate in grid:
            tape = new_tape()
            result = candidate.solve(design, tape, private(cls.__name__))
            yield candidate, result["actions"], tape.blocks

    @classmethod
    def tune_on_dev(cls, strata, *, report=None):
        """Score (world, seed) pairs, weighting each nonempty stratum equally.

        The runner provides the preregistered 64 roots per stratum. Small
        fixtures can exercise the identical selector without a campaign.
        """
        grid = None
        roots, spent = [], 0
        for stratum in strata:
            n = 0
            for world, seed in stratum:
                if seed != world.seed or seed.namespace != DEV_NAMESPACE:
                    raise ValueError("Tuning requires matched development roots")
                design = world.public
                if grid is None:
                    grid = cls.grid(design)
                    risk = dict.fromkeys(grid, Fraction())
                    cost = dict.fromkeys(grid, Fraction())
                if n == 0:
                    losses = dict.fromkeys(grid, Fraction())
                    blocks = dict.fromkeys(grid, 0)
                for candidate, actions, paid in cls._dev_paths(
                    design, world.tape, seed.private, grid
                ):
                    losses[candidate] += DELTA**2 * paid + world.terminal_loss(actions)
                    blocks[candidate] += paid
                    spent += paid
                n += 1
            if not n:
                raise ValueError("An empty development stratum has no mean")
            roots.append(n)
            for candidate in grid:
                risk[candidate] += losses[candidate] / n
                cost[candidate] += Fraction(blocks[candidate], n)
        if not roots:
            raise ValueError("At least one development stratum is required")
        winner = min(grid, key=lambda c: (risk[c], cost[c], repr(c)))
        if report is not None:
            report.update(
                winner=repr(winner), roots=roots, offline_blocks=spent,
                tied_minima=sum(risk[c] == risk[winner] for c in grid),
                candidates={
                    repr(c): dict(mean_risk=str(risk[c] / len(roots)),
                                  mean_blocks=str(cost[c] / len(roots))) for c in grid
                },
            )
        return winner


@dataclass(frozen=True)
class BestDevFixed(_Tunable):
    index: int = 0

    @classmethod
    def grid(cls, design: PublicDesign):
        return tuple(cls(i) for i in range(len(design.prototypes)))

    def solve(self, design: PublicDesign, tape, rng: Random) -> dict:
        return dict(actions=design.prototypes[self.index], fitted=None, index=self.index)


_ODDS = (1 + DELTA) / (1 - DELTA)
_ELL = math.log(_ODDS)


@lru_cache(maxsize=256)
def _race_plan(M, x, sensitivity):
    """Return the first crossing in half-units, using rational enclosures."""
    if not x:
        return 0, None
    precision = 48
    while True:
        lo, hi = log_interval(_ODDS, precision)
        if sensitivity:
            # The derivative of the continuous §4 risk vanishes at
            # h + sinh(ell*h)/ell = x/(2*M*Delta). At h=m/2 one can
            # square the positive sinh term and compare rational powers.
            def boundary(ell):
                m = 0
                while (rhs := x / (M * DELTA) - m) > 0:
                    if _ODDS**m + _ODDS**(-m) - 2 >= (ell * rhs)**2:
                        break
                    m += 1
                return m

            m = boundary(hi)
            if m == boundary(lo):
                return m, None
        else:
            k_lo, k_hi = lo / DELTA, hi / DELTA
            b_lo = log_interval(k_lo * x / M, precision)[0]
            b_hi = log_interval(k_hi * x / M, precision)[1]
            # x exp(-b) = M/kappa.
            if b_hi <= 0 or M * (b_lo + lo + 1) / k_hi >= x / 2:
                return 0, float(b_hi)
            if b_lo > 0 and M * (b_hi + hi + 1) / k_lo < x / 2:
                m = math.ceil(2 * b_hi / lo)
                if m == math.ceil(2 * b_lo / hi):
                    return m, float(b_hi)
        precision *= 2


@dataclass(frozen=True)
class DirectAdaptiveRaceCRN:
    unrounded_sensitivity: bool = False

    def solve(self, design: PublicDesign, tape, rng: Random) -> dict:
        m, b = _race_plan(design.M, design.x, self.unrounded_sensitivity)
        levels = dict(b=b, abs_sum=m / 2)
        if not m:
            return dict(**ZeroSampleFair().solve(design, tape, rng), levels=levels)
        actions, exits = [], []
        for j in range(design.M):
            total = count = 0
            while abs(total) < m:
                total += 2 * tape.scalar(j)
                count += 1
            actions.append(1 if total > 0 else -1)
            exits.append(count)
        return dict(actions=tuple(actions), fitted=None, levels=levels,
                    first_crossing=exits, blocks=sum(exits))


@lru_cache(maxsize=256)
def _fit_count(prototypes, r, x):
    return TwoStageExceptionSolver(prototypes, DELTA, r, x, ALPHA_F).plan.fit_blocks


def _fit_sums(tape, counts):
    return tuple(float(np.sum(tape.batch(j, n), dtype=np.float64)) if n else 0
                 for j, n in enumerate(counts))


def _fit_pattern(prototypes, sums):
    # Contrasts are dyadic, and every possible partial sum is exactly
    # representable. max preserves library order on a tied score.
    return max(prototypes, key=lambda row: sum(a * b for a, b in zip(row, sums)))


_FIT_FRACS = (0, 1/8, 1/2, 1)
_MULTS = (1/2, 1, 2)


@lru_cache(maxsize=256)
def _override_level(exposure, mult):
    """Minimum m with ell*m/2 >= max(.25, mult*log(1+x/M))."""
    target = (1 + exposure)**int(2 * mult)
    m = 2  # ell < 1/2 < 2*ell
    while _ODDS**m < target:
        m += 1
    return m


@dataclass(frozen=True)
class PooledPlusLocalOverride(_Tunable):
    fit_frac: float = 1
    upper_mult: float = 1
    lower_mult: float = 1
    skip_override: bool = False

    def __post_init__(self):
        if (self.fit_frac not in _FIT_FRACS or self.upper_mult not in _MULTS
                or self.lower_mult not in _MULTS):
            raise ValueError("Unknown fit fraction or override multiplier")

    @classmethod
    def grid(cls, design: PublicDesign):
        active = tuple(cls(f, u, l) for f, u, l in product(_FIT_FRACS, _MULTS, _MULTS))
        return active + tuple(cls(f, skip_override=True) for f in _FIT_FRACS)

    @staticmethod
    def _fits(design, tape, rng, fractions):
        # A multinomial is the sufficient routing statistic of uniform i.i.d.
        # fitting. Use increments so all four plans share their fit prefixes.
        n = _fit_count(design.prototypes, design.r, design.x)
        routing = np.random.default_rng(rng.getrandbits(128))
        probs = np.full(design.M, 1 / design.M)
        counts = np.zeros(design.M, dtype=int)
        sums = np.zeros(design.M)
        previous = 0
        for f in _FIT_FRACS:
            size = math.ceil(n * f)
            if size > previous:
                increment = routing.multinomial(size - previous, probs)
                counts += increment
                sums += _fit_sums(tape, increment.tolist())
                previous = size
            if f in fractions:
                totals = tuple(sums.tolist())
                yield f, _fit_pattern(design.prototypes, totals), tuple(counts.tolist()), totals
            if f == max(fractions):
                break

    @staticmethod
    def _paths(design, tape, fit, candidates):
        f, fitted, counts, totals = fit
        levels = {c: (_override_level(design.x / design.M, c.upper_mult),
                      _override_level(design.x / design.M, c.lower_mult))
                  for c in candidates if not c.skip_override}
        actions = {c: list(fitted) for c in candidates}
        paid = dict.fromkeys(candidates, sum(counts))
        crossings = {c: [] for c in levels}
        if levels:
            # The grid is Cartesian. Its widest interval contains all
            # others, so run only that path, charging each first exit.
            upper = sorted({u for u, _ in levels.values()})
            lower = sorted({l for _, l in levels.values()})
            stage = "post_fit" if f else "scalar"
            for j, sign in enumerate(fitted):
                score = -2 * sign * totals[j]
                t = 0
                hits = {}
                while True:
                    for u in upper:
                        if score >= u:
                            hits.setdefault(u, t)
                    for l in lower:
                        if score <= -l:
                            hits.setdefault(-l, t)
                    if score >= upper[-1] or score <= -lower[-1]:
                        break
                    score -= 2 * sign * tape.scalar(j, stage)
                    t += 1
                for c, (u, l) in levels.items():
                    up, down = hits.get(u, t + 1), hits.get(-l, t + 1)
                    paid[c] += min(up, down)
                    crossings[c].append(min(up, down))  # zero means at end of fit
                    if up < down:
                        actions[c][j] = -sign
        for c in candidates:
            yield c, dict(actions=tuple(actions[c]), fitted=fitted, fit_visits=counts,
                          levels=dict(half_unit_thresholds=levels.get(c)),
                          blocks=paid[c], first_crossing=crossings.get(c)), paid[c]

    def solve(self, design: PublicDesign, tape, rng: Random) -> dict:
        fit = next(self._fits(design, tape, rng, (self.fit_frac,)))
        return next(self._paths(design, tape, fit, (self,)))[1]

    @classmethod
    def _dev_paths(cls, design, new_tape, private, grid):
        for fit in cls._fits(design, new_tape(), private(cls.__name__), _FIT_FRACS):
            candidates = tuple(c for c in grid if c.fit_frac == fit[0])
            for c, result, paid in cls._paths(design, new_tape(), fit, candidates):
                yield c, result["actions"], paid


@dataclass(frozen=True)
class TunedCUSUM(_Tunable):
    h: int = 4
    horizon: int = 128
    no_inspect: bool = False

    @classmethod
    def grid(cls, design: PublicDesign):
        return (cls(no_inspect=True),) + tuple(
            cls(h, n) for h, n in product((2, 4, 8, 16), (32, 128, 512))
        )

    @staticmethod
    def _paths(design, tape, rng, candidates):
        n = _fit_count(design.prototypes, design.r, design.x)
        counts = [0] * design.M
        for _ in range(n):
            counts[rng.randrange(design.M)] += 1
        fitted = _fit_pattern(design.prototypes, _fit_sums(tape, counts))
        actions = {c: list(fitted) for c in candidates}
        paid = dict.fromkeys(candidates, n)
        active = [c for c in candidates if not c.no_inspect]
        crossings = {c: [] for c in active}
        if active:
            h_max = max(c.h for c in active)
            horizon = max(c.horizon for c in active)
            thresholds = sorted({c.h for c in active})
            for j, sign in enumerate(fitted):
                w, exits = 0, {}
                for t in range(1, horizon + 1):
                    # Ten times the reflected statistic is always integral.
                    w = max(0, w - 10 * sign * tape.scalar(j, "post_fit") - 1)
                    for h in thresholds:
                        if w >= 10 * h:
                            exits.setdefault(h, t)
                    if h_max in exits:
                        break
                for c in active:
                    first = exits.get(c.h, horizon + 1)
                    paid[c] += min(c.horizon, first)
                    crossings[c].append(first if first <= c.horizon else None)
                    if first <= c.horizon:
                        actions[c][j] = -sign
        for c in candidates:
            levels = {} if c.no_inspect else dict(h=c.h, horizon=c.horizon)
            yield c, dict(actions=tuple(actions[c]), fitted=fitted,
                          fit_visits=tuple(counts), levels=levels,
                          blocks=paid[c], first_crossing=crossings.get(c)), paid[c]

    def solve(self, design: PublicDesign, tape, rng: Random) -> dict:
        return next(self._paths(design, tape, rng, (self,)))[1]

    @classmethod
    def _dev_paths(cls, design, new_tape, private, grid):
        rng = private("TwoStageExceptionSolver-v1")
        for c, result, paid in cls._paths(design, new_tape(), rng, grid):
            yield c, result["actions"], paid


_BATCHES = (1, 8, 32, 128)
_BATCH_SIZES = np.array(_BATCHES)[:, None]


@lru_cache(maxsize=1)
def _binomial_tails():
    """Likelihood tails indexed by the excess of positive over negative signs."""
    limit = max(_BATCHES)
    # The final row is the empty tail when no excess can reverse the sign.
    table = np.zeros((limit + 1, 2, len(_BATCHES)))
    for i, n in enumerate(_BATCHES):
        denominator = 2 * 5**n
        for k, (d, u) in enumerate(_count_weights(n), start=n // 2 + 1):
            # Form u-d before rounding. It can be much smaller than u.
            table[2*k - n - 1, :, i] = u / denominator, (u - d) / denominator
    one_minus_cutoffs = 2 / (np.exp(_ELL * np.arange(1, limit + 1)) + 1)
    tails = np.cumsum(table[::-1], axis=0)[::-1].copy()
    return one_minus_cutoffs, tails


def _posterior(prior_logit, sums):
    # The common likelihood factor cancels across rows of the library.
    # Integrate both signs before summing log likelihoods across sites.
    half = (prior_logit + _ELL * sums) / 2
    log_weights = np.logaddexp(half, -half).sum(axis=1)
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    conditional = np.tanh(half)
    means = weights @ conditional
    moments = (conditional.T * weights) @ conditional
    np.fill_diagonal(moments, 1.0)
    return weights, means, moments


def _binary_sum(observations, rng):
    return sum(int(y) if abs(y) == 1 else (1 if rng.random() < (1 + y) / 2 else -1)
               for y in observations)


@lru_cache(maxsize=4)
def _count_weights(size):
    """Integer versions of the paired binomial counts, denominator 2 * 5**size."""
    for_sign = []
    for k in range(size // 2 + 1, size + 1):
        scale = math.comb(size, k)
        plus = scale * 3**k * 2**(size - k)
        minus = scale * 2**k * 3**(size - k)
        for_sign.append((plus - minus, plus + minus))
    return tuple(for_sign)


class _ExactPosterior:
    """Resolve close modal signs, gain ties and stopping decisions with integers."""

    def __init__(self, design, eps, sums):
        # Common likelihood factors cancel. Retain the odds 3:2 to the
        # absolute signed sum, with the larger factor on the observed side.
        flip, den = Fraction(str(eps)).as_integer_ratio()
        factors = [(3**s, 2**s) if s >= 0 else (2**-s, 3**-s) for s in map(int, sums)]
        self.rows = []
        self.means = [0] * design.M
        self.mass = 0
        self.scale = design.x / design.M
        for row in design.prototypes:
            norm, signed = [], []
            for sign, (a, b) in zip(row, factors):
                p = den - flip if sign > 0 else flip
                pos, neg = p * a, (den - p) * b
                norm.append(pos + neg)
                signed.append(pos - neg)
            weight = math.prod(norm)
            self.mass += weight
            first = [weight // v * u for u, v in zip(signed, norm)]
            self.means = [a + b for a, b in zip(self.means, first)]
            self.rows.append((first, signed, norm))

    def net(self, size, i):
        numerator = 0
        for j, mean in enumerate(self.means):
            joint = self.mass if i == j else sum(
                first[i] // norm[j] * signed[j] for first, signed, norm in self.rows
            )
            c, a = abs(joint), abs(mean)
            if c > a:
                numerator += sum(max(0, c * d - a * u) for d, u in _count_weights(size))
        return self.scale * Fraction(numerator, 2 * self.mass * 5**size * size) - DELTA**2


def _purchase(design, eps, sums, gains):
    best = gains.max()
    # Roundoff only selects comparisons for recomputation. It must never
    # turn a strict preference into a tie or zero gain into a purchase.
    tol = 1e-11 * max(1.0, float(design.x))
    if best < -tol:
        return None
    candidates = np.flatnonzero(gains >= best - tol)
    first = int(candidates[0])
    if best > tol and len(candidates) == 1:
        return divmod(first, design.M)
    # Equal library columns and equal counts are exchangeable. Keep the
    # first candidate in batch-major order for each such equivalence class.
    distinct = {}
    for idx in candidates:
        b, j = divmod(int(idx), design.M)
        key = b, sums[j], tuple(row[j] for row in design.prototypes)
        distinct.setdefault(key, (b, j))
    if best > tol and len(distinct) == 1:
        return divmod(first, design.M)
    exact = _ExactPosterior(design, eps, sums)
    scores = {choice: exact.net(_BATCHES[choice[0]], choice[1]) for choice in distinct.values()}
    winner = max(scores, key=lambda choice: (scores[choice], -choice[0], -choice[1]))
    return winner if scores[winner] > 0 else None


@dataclass(frozen=True)
class ContextualRS(_Tunable):
    """Bayesian allocation with a finite prototype mixture and independent flips."""

    eps: float | None = None
    pilot: int = 0

    @classmethod
    def grid(cls, design: PublicDesign):
        m, r = design.M, design.r
        priors = (1 / (2*m), r / m, 2*r / m, 0.1)
        distinct = sorted({min(0.25, max(1 / (2*m), p)) for p in priors})
        return tuple(cls(p, b) for p, b in product(distinct, (0, 1)))

    def _prior(self, design):
        p = design.r / design.M if self.eps is None else float(self.eps)
        eps = min(0.25, max(1 / (2 * design.M), p))
        return eps, math.log((1 - eps) / eps) * np.asarray(design.prototypes)

    def posterior(self, design: PublicDesign, sums):
        """Return posterior prototype probabilities, E[theta] and E[theta theta']."""
        return _posterior(self._prior(design)[1], np.asarray(sums))

    @staticmethod
    def evsi(means, moments):
        """Exact binomial integration for each batch size and purchase site.

        At site i let u,d be half the sum and difference of the two sign
        likelihoods of a count. The unnormalized mean at j becomes
        u*E[theta_j] + d*E[theta_i theta_j]. Pair the two reflected counts:
        the reduction in probability of error is the positive part of
        |d*E[theta_i theta_j]| - |u*E[theta_j]|. Since d/u increases with
        the excess of positive signs, one tail lookup integrates all counts.
        """
        one_minus_cutoffs, tails = _binomial_tails()
        a, c = np.abs(means), np.abs(moments)
        i, j = np.nonzero(c > a)
        corr, margin = c[i, j], a[j]
        # Keep counts with 1 - d/u < gap. Using complements preserves the
        # tiny tails even when d/u rounds to one.
        gap = (corr - margin) / corr
        index = len(one_minus_cutoffs) - np.searchsorted(one_minus_cutoffs[::-1], gap)
        values = tails[index]
        gains = values[:, 0] * (corr - margin)[:, None] - values[:, 1] * corr[:, None]
        np.maximum(gains, 0, out=gains)
        return np.array([np.bincount(i, row, minlength=len(means)) for row in gains.T])

    def solve(self, design: PublicDesign, tape, rng: Random) -> dict:
        if self.pilot not in (0, 1):
            raise ValueError("The uniform pilot is zero or one observation per context")
        eps, prior = self._prior(design)
        cap = math.ceil(design.x / DELTA**2)
        scale = float(design.x / design.M)
        # The pilot is uniform. When the cap excludes it, report the
        # prior recommendation without purchasing a partial pilot.
        pilot_size = self.pilot * design.M
        paid = pilot_size if pilot_size <= cap else 0
        sums = np.zeros(design.M, dtype=np.int64)
        for j in range(paid):
            sums[j] = _binary_sum((tape.scalar(j),), rng)
        steps = 0
        while True:
            weights, means, moments = _posterior(prior, sums)
            if pilot_size > cap:
                reason = "CAP"
                break
            gains = scale * self.evsi(means, moments) / _BATCH_SIZES - float(DELTA**2)
            choice = _purchase(design, eps, sums, gains)
            if choice is None:
                reason = "NONPOSITIVE_GAIN"
                break
            i, j = choice
            size = _BATCHES[i]
            if paid + size > cap:
                reason = "CAP"
                break
            sums[j] += _binary_sum(tape.batch(j, size), rng)
            paid += size
            steps += 1
        actions = np.sign(means)
        close = np.flatnonzero(np.abs(means) <= 1e-11)
        ties = 0
        if close.size:
            exact = _ExactPosterior(design, eps, sums)
            for j in close:
                mean = exact.means[j]
                ties += mean == 0
                actions[j] = design.prototypes[0][j] if not mean else (1 if mean > 0 else -1)
        return dict(actions=tuple(map(int, actions)), fitted=None, blocks=paid,
                    ties=ties,
                    levels=dict(eps=eps, pilot=self.pilot, cap=cap),
                    posterior_weights=weights.tolist(), batches=steps, stop=reason)


# Panel E. The menu is identical even for a procedure buying only one type.
def lower_float(value: Fraction) -> float:
    """Round a rational lower bound toward minus infinity for JSON output."""
    rounded = float(value)
    return math.nextafter(rounded, -math.inf) if rounded > value else rounded


@lru_cache(maxsize=None)
def _vector_plan(m, price, error):
    # D*w <= 1 and M*D*w <= p. Single-coordinate alternatives suffice
    # by additivity. Round the common feasible dual weight and bound down.
    odds = (1 + DELTA) / (1 - DELTA)
    d_upper = DELTA * log_interval(odds)[1]
    weight = min(1, Fraction(price) / m) / d_upper
    kl_lower = (1 - 2 * error) * log_interval((1 - error) / error)[0]
    lower = m * weight * kl_lower
    h, likelihood = 0, Fraction(1)
    while likelihood < m / error:
        likelihood *= odds
        h += 1
    n = ceil_scaled_log(m / error, 2 / DELTA**2)
    return h, n, weight, lower_float(lower)


def _vector_procedure(design, tape, rng, acquisition):
    m = design.M
    h, n, weight, lower = _vector_plan(m, design.price, design.error)
    totals = np.zeros(m, dtype=np.int64)
    exits = np.zeros(m, dtype=np.int64)
    if acquisition == "singles":
        for j in range(m):
            total = count = 0
            while abs(total) < h:
                total += tape.scalar(j)
                count += 1
            totals[j], exits[j] = total, count
        cost = blocks = int(exits.sum())
    elif acquisition == "joint_fixed":
        for _ in range(n):
            totals += tape.joint()
        blocks = n
        cost = design.price * n
    else:
        blocks = 0
        active = np.ones(m, dtype=bool)
        while active.any():
            totals += active * tape.joint()
            blocks += 1
            newly_frozen = active & (np.abs(totals) >= h)
            exits[newly_frozen] = blocks
            active[newly_frozen] = False
        cost = design.price * blocks
    actions = tuple(1 if s > 0 else -1 if s < 0 else 2 * rng.getrandbits(1) - 1
                    for s in totals)
    return dict(actions=actions, blocks=blocks, cost=float(cost), acquisition=acquisition,
                first_crossing=None if acquisition == "joint_fixed" else exits.tolist(),
                levels={"fixed_n": n} if acquisition == "joint_fixed" else {"abs_sum": h},
                feasible=True, dual_exact=str(weight), dual_weight=lower_float(weight),
                dual_multiplicity=m,
                lower_bound=lower, ratio=float(cost) / lower, ties=int((totals == 0).sum()))


def panel_e_independent_llr(design, tape, rng):
    return _vector_procedure(design, tape, rng, "singles")


def panel_e_joint_hoeffding(design, tape, rng):
    return _vector_procedure(design, tape, rng, "joint_fixed")


def panel_e_joint_llr_freeze(design, tape, rng):
    return _vector_procedure(design, tape, rng, "joint_freeze")


def panel_e_menu_choice(design, tape, rng):
    procedure = (panel_e_joint_llr_freeze if design.price < design.M
                 else panel_e_independent_llr)
    return procedure(design, tape, rng)


# Panel F. Both alternatives plug into the unmodified v1 solve() path.
class SingletonPresenceSweep(CovariateGuardLocalizer):
    """Buy every eligible singleton test unless the outside test fails."""

    def __init__(self, cells, gamma, always_attempt=False):
        super().__init__(cells, gamma)
        self.always_attempt = always_attempt

    def plan(self, solver):
        base = super().plan(solver)
        tests = len(self.covered) + int(len(self.covered) < solver.M)
        n = ceil_scaled_log(tests / base.rho, 2 / self.gamma**2)
        cap = solver.delta**2 * tests * n
        gate = cap <= solver.M * log_interval(1 + solver.plan.y)[0]
        attempt = solver.plan.sample and solver.plan.y > 1 and (gate or self.always_attempt)
        return GuardPlan(tests, n, base.rho, cap, attempt)

    def search(self, solver, fitted, probe):
        plan = self.plan(solver)
        if not plan.admissible:
            return GuardReport(plan, 0, "BYPASSED", None)
        outside = tuple(j for j in range(solver.M) if j not in self.covered)

        def positive(indices):
            total = 0
            for _ in range(plan.blocks_per_test):
                y = probe(indices, fitted)
                if y not in (-1, 1):
                    raise ValueError("Expected a paid binary group sign")
                total += y
            return total > 0

        if outside and positive(outside):
            return GuardReport(plan, 1, "OUTSIDE", None)
        flips = tuple(j for j in sorted(self.covered) if positive((j,)))
        if len(flips) > solver.r:
            return GuardReport(plan, plan.max_tests, "INCONSISTENT", None)
        return GuardReport(plan, plan.max_tests, "LOCALIZED", flips)


class RandomPartitionLocalizer(CovariateGuardLocalizer):
    """Repartition the public union, keeping the ordered cell sizes fixed."""

    def __init__(self, cells, gamma, rng):
        members = [j for cell in cells for j in cell]
        rng.shuffle(members)
        partition = []
        for cell in cells:
            partition.append(tuple(members.pop() for _ in cell))
        super().__init__(partition, gamma)


# Panel G. A crossing remains registered after subsequent ruin.
def _fair_crossing(signs):
    positive = negative = 1
    for t, y in enumerate(signs, 1):
        positive *= 1 + y
        negative *= 1 - y
        if positive >= 40 or negative >= 120:
            return dict(claim="positive" if positive else "negative", round=t)
    return None


def enumerate_fair():
    return Fraction(sum(_fair_crossing(path) is not None
                        for path in product((-1, 1), repeat=7)), 128)


@lru_cache(maxsize=1)
def _clipping_factors():
    # E|Z|^2 = .99 + .01 * 99^2 = 99. The registered moment correction
    # increases the required envelope from 2 to 2 + 99/2.
    guard = ClippingGuard(2, moment_order=2, moment_bound=99, bias_allowance=Fraction(99, 2))
    factors = {}
    for z in (1, -99):
        clipped = max(-2, z)
        factors[z] = tuple(BoundedBetting.increment(bound, Fraction(1, 2), value)
                           for bound, value in ((3, clipped - Fraction(97, 100)),
                                                (guard.L, guard.contrast(z)), (2, clipped)))
    return factors


def run_panel_g(test: str, rng: Random) -> dict:
    """One independent root. Only true claims of the primary arm count."""
    observations = panel_g_data(test, rng)
    diagnostics = {}
    first = None
    blocks = len(observations)
    if test == "fair":
        levels = ("1/40", "1/120")
        first = _fair_crossing(observations)
    elif test == "child":
        levels = ("1/40", "1/40")
        # The false parent doubles on each deterministic positive sign.
        parent = 1
        while parent < 40:
            parent *= 2
            blocks += 1
        diagnostics["false_parent_crossing"] = blocks - len(observations)
        wealth = Fraction(1)
        for t, y in enumerate(observations, 1):
            wealth *= Fraction(2 + y, 2)
            if first is None and wealth >= 40:
                first = dict(claim="child", round=t)
    elif test == "select":
        levels = ("1/160",) * 8
        start = next((j for j, y in enumerate(observations[:8]) if y > 0), 0)
        order = tuple((start + j) % 8 for j in range(8))
        diagnostics["registered_order"] = order
        wealth = [Fraction(1)] * 8
        for t, y in enumerate(observations[8:], 1):
            j = max(order, key=wealth.__getitem__)
            wealth[j] *= Fraction(2 + y, 2)
            if first is None and wealth[j] >= 160:
                first = dict(claim=j, round=t)
    elif test == "clip":
        levels = ("1/20",)
        factors = _clipping_factors()
        wealth = [Fraction(1)] * 3
        times = [None] * 3
        for t, z in enumerate(observations, 1):
            for j, factor in enumerate(factors[z]):
                wealth[j] *= factor
                if times[j] is None and wealth[j] >= 20:
                    times[j] = t
        if times[0] is not None:
            first = dict(claim="exact_bias", round=times[0])
        diagnostics.update(exact_bias="97/100", moment_corrected=times[1] is not None,
                           moment_first=times[1], invalid_uncorrected=times[2] is not None,
                           invalid_first=times[2])
    else:
        raise ValueError("Unknown Panel G environment")
    return dict(denominator=1, primary_fwer=first is not None, first_crossing=first,
                blocks=blocks, levels=levels, diagnostics=diagnostics)


def run_static_fixtures():
    """Matched opportunities outside the stochastic matrix, with no scheduling credit."""
    from shared_rule_simopt.decision_risk.gates_and_reuse import (
        FlatFIFOMargin, FlatSignedExactRecomputer, SimultaneousConfidenceReuse,
    )

    box = ((Fraction(29, 10), Fraction(31, 10)), (-4, -2))
    weights = (Fraction(1, 5), Fraction(1, 2), Fraction(4, 5), Fraction(29, 69), Fraction(31, 51))
    signed = FlatSignedExactRecomputer(box)

    def fifo(queue):
        unresolved = FlatFIFOMargin.revisit(
            (key, box[0][0], w * (box[0][1] - box[1][0])) for key, w in queue.items()
        )
        return {key: "UNRESOLVED" if key in unresolved else "RETAIN" for key in queue}

    # The same two actions start at weight zero for both decisions. A
    # global refit reverses the ordering outside the syntactic guard.
    refit = {"inside": Fraction(1, 5), "outside": Fraction(4, 5)}
    region = SimultaneousConfidenceReuse(box)
    for key in refit:
        region.register_decision(key, "incumbent", {"incumbent": (0, 0), "rival": (1, 0)})
    region.update_model_version("global-refit")
    policies = {key: ("incumbent", {"incumbent": (0, 0), "rival": (1 - w, w)})
                for key, w in refit.items()}
    global_refit = {
        "SimultaneousConfidenceReuse": region.recheck(policies, guard=("inside",)),
        "Flat-FIFO-Margin": fifo(refit),
        "Flat-Signed-Exact": {key: signed.weight_shift(w).decision for key, w in refit.items()},
    }
    # The factual law is identical under two distinct counterfactual costs.
    support = ((0, 0), (1, 2))
    factual = sum(sum(v) for v in support) / Fraction(2)
    laws = ((Fraction(1, 2),) * 2,) * 2
    return {
        "ScopeVeto-Only": tuple(exposure_gate(h, "known_schedule").decision for h in (0, 1)),
        "Flat-Signed-Exact": tuple(signed.weight_shift(w).decision for w in weights),
        "Flat-FIFO-Margin": tuple(fifo(dict(enumerate(weights))).values()),
        "global_refit": global_refit,
        "factual_zero_row": laws[0] == laws[1] and 1 < factual < 2,
    }
