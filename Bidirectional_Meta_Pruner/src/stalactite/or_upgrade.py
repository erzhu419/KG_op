"""Solver-free calibration, acquisition and pre-service decisions for nested masks.

All indices are zero based except the conformal rank k. A pinned upper index
is conservative even if a better primal solution exists. No search failure is
interpreted as mathematical exclusion.

Theorems C and D require conditional exchangeability of the entire true
loss curve across calibration and test tasks given the training history.
For a fixed sample size, predictor, nested grid and contract, every candidate
must pathwise dominate a common benchmark by returning at least the ideal
rank cutoff for binary risk or the ideal CRC column for expected loss.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, MAX_EMAX, MIN_EMIN, ROUND_CEILING, localcontext
from fractions import Fraction
from typing import Callable, Literal, Mapping, Sequence

import numpy as np

Scalar = int | float | Fraction | np.integer | np.floating
R_CUT_EXACT = Fraction(1, 100)
R_TARGET_EXACT = Fraction(2, 100)
M_SEV_EXACT = Fraction(1, 10)
ALPHA_EXACT = Fraction(1, 20)
DELTA_EXACT = Fraction(1, 20)
TOL_EXACT = Fraction(0)
D_RESTRICTED_EXACT = Fraction(102, 101)

# Mirror the sealed exports without importing torch, HiGHS or a model at replay.
EPS_FP = 1e-9
PROB_CLAMP = 1e-3
OPTSET_GAMMA_GRID = (0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8,
                     4.4, 5.0, 5.8, 6.8, math.inf)


def _integer(x: int, low: int = 1) -> None:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < low:
        raise ValueError(f"expected integer >= {low}, got {x!r}")


def _exact_fraction(value: Scalar) -> Fraction:
    """Preserve the supplied number, including the exact bits of NumPy floats."""
    if isinstance(value, Fraction):
        # Fraction(np.int64(...)) can retain the fixed-width scalar.
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        return Fraction(*value.as_integer_ratio())
    raise ValueError(f"expected a finite real scalar, got {value!r}")


def _nonnegative(*values: Scalar) -> None:
    if any(_exact_fraction(v) < 0 for v in values):
        raise ValueError("expected finite nonnegative values")


def _levels(delta: Scalar, p: Scalar) -> None:
    if not 0 < _exact_fraction(delta) < 1 or not 0 <= _exact_fraction(p) <= 1:
        raise ValueError("require 0 < delta < 1 and 0 <= probability <= 1")


def conformal_rank(n_cal: int, delta: Scalar = DELTA_EXACT) -> int:
    """ceil((n+1)(1-delta)). Allow n-k misses, with k=n+1 forcing full."""
    _integer(n_cal)
    _levels(delta, 0)
    n = int(n_cal) + 1
    m = int(n * _exact_fraction(delta))
    return n - m


def _binomial_weights(n: int, p: float, start: int = 0) -> list[float]:
    """Weights for f=start,...,n, proportional to comb(n,f)p^f(1-p)^(n-f).

    Adjacent coefficient ratios, scaled at the conditional mode, keep every
    weight <= 1. Even a vanishingly rare conditioning event can be normalized.
    """
    mode = max(start, min(n, int((n + 1) * p)))
    weights = [0.] * (n + 1 - start)
    weights[mode - start] = 1.
    if p == 0 or p == 1:
        return weights
    q = 1. - p
    for i in range(mode, start, -1):
        weights[i - start - 1] = weights[i - start] * (i * q / ((n - i + 1) * p))
    for i in range(mode, n):
        weights[i - start + 1] = weights[i - start] * ((n - i) * p / ((i + 1) * q))
    return weights


def collapse_cliff_probability(n_cal: int, delta: Scalar, p_fail: float) -> float:
    """Exact binomial upper tail, summed directly without CDF subtraction."""
    _levels(delta, p_fail)
    critical = int(n_cal) + 1 - conformal_rank(n_cal, delta)
    if critical == 0 or p_fail == 1:
        return 1.
    if p_fail == 0:
        return 0.
    w = _binomial_weights(n_cal, p_fail)
    return math.fsum(w[critical:]) / math.fsum(w)


def bernoulli_kl(q: Scalar, p: Scalar) -> float:
    """D(q || p) in nats, including the two degenerate Bernoulli laws."""
    q, p = _exact_fraction(q), _exact_fraction(p)
    if not (0 <= q <= 1 and 0 <= p <= 1):
        raise ValueError("expected probabilities")
    if q == p:
        return 0.
    if p in (0, 1):
        return math.inf
    # The two first-order terms can nearly cancel even for adjacent floats.
    with localcontext() as ctx:
        bits = q.denominator.bit_length() + p.denominator.bit_length()
        ctx.prec = 60 + math.ceil(bits * math.log10(2))

        def term(a: Fraction, b: Fraction) -> Decimal:
            if not a:
                return Decimal(0)
            ratio = a / b
            return (Decimal(a.numerator) / a.denominator *
                    (Decimal(ratio.numerator) / ratio.denominator).ln())

        return float(term(q, p) + term(1 - q, 1 - p))


def collapse_cliff_kl_upper_bound(n_cal: int, delta: Scalar, p_fail: float) -> float:
    """Finite-n Chernoff bound at the integer failure threshold h."""
    _levels(delta, p_fail)
    k = conformal_rank(n_cal, delta)
    n = int(n_cal)
    h = n + 1 - k
    if h <= 0 or p_fail >= 1:
        return 1.
    if p_fail == 0:
        return 0.
    q, p = Fraction(h, n), _exact_fraction(p_fail)
    if q <= p:
        return 1.
    # exp(-n D(q||p)) = (p/q)^h ((1-p)/(1-q))^(n-h). Integer
    # powers allow directed rounding throughout, including when h == n.
    with localcontext() as ctx:
        ctx.prec = 60
        # The two factors can be far outside binary64 even when their
        # product is near one for a large n and p close to the threshold.
        ctx.Emin, ctx.Emax = MIN_EMIN, MAX_EMAX
        ctx.rounding = ROUND_CEILING

        def power(ratio: Fraction, exponent: int) -> Decimal:
            return (Decimal(ratio.numerator) / ratio.denominator) ** exponent

        bound = power(p / q, h)
        if h < n:
            bound *= power((1 - p) / (1 - q), n - h)
        rounded = float(min(bound, Decimal(1)))
        if Decimal.from_float(rounded) < bound and rounded < 1.:
            rounded = math.nextafter(rounded, math.inf)
        return rounded


def classify_collapse_regime(p_fail: float, delta: Scalar = DELTA_EXACT) -> dict:
    """Large-n limit and subcritical Bernoulli relative entropy in nats."""
    _levels(delta, p_fail)
    p_fail, delta = _exact_fraction(p_fail), _exact_fraction(delta)
    near_critical = bool(abs(delta - p_fail) <= 1e-12)
    if p_fail == delta:
        return dict(regime="critical", limit=.5, kl_divergence=0., near_critical=near_critical)
    if p_fail > delta:
        return dict(regime="supercritical", limit=1., kl_divergence=None,
                    near_critical=near_critical)
    return dict(regime="subcritical", limit=0., kl_divergence=bernoulli_kl(delta, p_fail),
                near_critical=near_critical)


def optimal_calibration_size(horizon_N: int, delta: Scalar, p_fail: float,
                             ref_cost_sec: float, gain_per_job_sec: float,
                             n_min: int = 1, n_max: int = 400) -> dict:
    """Minimize amortized regret, breaking ties toward fewer purchases.

    Between jumps in floor((n+1)delta) an added trial only increases the tail.
    Thus the left boundary and the first n of each new tooth suffice, even
    when p_fail exceeds delta. Skipping forgoes the entire service gain.
    """
    _integer(horizon_N)
    _integer(n_min)
    _integer(n_max, n_min)
    _nonnegative(ref_cost_sec, gain_per_job_sec)
    regime = classify_collapse_regime(p_fail, delta)
    best, chosen, prob, edge = gain_per_job_sec, 0, 1., False
    previous = 0 if n_min == 1 else n_min - conformal_rank(n_min - 1, delta)
    for n in range(n_min, n_max + 1):
        m = n + 1 - conformal_rank(n, delta)
        if n == n_min or m > previous:
            tail = collapse_cliff_probability(n, delta, p_fail)
            loss = n * ref_cost_sec / horizon_N + tail * gain_per_job_sec
            if loss < best:
                best, chosen, prob, edge = loss, n, tail, m > previous
        previous = m
    return dict(recommended_n_cal=chosen, should_buy_calibration=chosen > 0,
                min_expected_loss_sec=best, skip_loss_sec=gain_per_job_sec,
                collapse_prob_at_opt=prob, regime=regime["regime"],
                on_sawtooth_edge=edge, max_allowed_misses=(
                    chosen - conformal_rank(chosen, delta) if chosen else None))


def optimal_multilevel_calibration_size(
    horizon_N: int, delta: Scalar, cdf_levels: Sequence[Scalar],
    service_costs: Sequence[Scalar], ref_cost_sec: Scalar, outside_cost_sec: Scalar,
    n_min: int = 1, n_max: int = 400,
) -> dict:
    """Enumerate all purchase sizes, including skip, for arbitrary service prices.

    F_j is the row CDF through level j, ending in one at the full domain.
    For each proper level maintain P(Bin(n,F_j) >= k) and the mass at k-1.
    On adding a row, k either stays fixed (gain successes at the boundary)
    or increases by one (lose failures there). The full domain also receives
    the forced fallback at k=n+1. Integer weights keep even cost ties exact.

    Between jumps of floor((n+1)delta) the cutoff is stochastically
    nondecreasing. With service costs nondecreasing in cutoff index, at
    least one minimizer lies among skip, n_min and jump edges. Nonmonotone
    costs can favor an interior point strictly. Enumeration remains exact.
    """
    _integer(horizon_N)
    _integer(n_min)
    _integer(n_max, n_min)
    cdf = list(map(_exact_fraction, cdf_levels))
    prices = list(map(_exact_fraction, service_costs))
    if (not cdf or len(cdf) != len(prices) or cdf[0] < 0 or cdf[-1] != 1
            or any(a > b for a, b in zip(cdf, cdf[1:]))):
        raise ValueError("expected a complete CDF and one service cost per level")
    _nonnegative(ref_cost_sec, outside_cost_sec, *prices)
    fee = _exact_fraction(ref_cost_sec) / int(horizon_N)
    best = _exact_fraction(outside_cost_sec)
    chosen, service, probabilities = 0, best, None
    scale = math.lcm(*(x.denominator for x in cdf))
    successes = [int(x * scale) for x in cdf[:-1]]
    tails, boundary = [0] * len(successes), [1] * len(successes)
    total, previous_k = 1, 1
    for n in range(1, n_max + 1):
        k = conformal_rank(n, delta)
        total *= scale
        for j, p in enumerate(successes):
            if k == previous_k:
                tails[j] = tails[j] * scale + boundary[j] * p
                boundary[j] = boundary[j] * n * (scale - p) // (n - k + 1)
            else:
                boundary[j] = boundary[j] * n * p // (k - 1)
                # New boundary mass with a failure in the last position
                # previously passed at k-1, but now misses the raised rank.
                tails[j] = tails[j] * scale - boundary[j] * (n - k + 1) // n
        previous_k = k
        if n < n_min:
            continue
        weights = [b - a for a, b in zip([0] + tails, tails + [total])]
        expected = sum(w * cost for w, cost in zip(weights, prices)) / total
        cost = expected + n * fee
        if cost < best:
            best, chosen, service = cost, n, expected
            probabilities = [w / total for w in weights]
    return dict(recommended_n_cal=chosen, should_buy_calibration=chosen > 0,
                min_expected_loss_sec=float(best), skip_loss_sec=float(outside_cost_sec),
                expected_service_sec=float(service), cutoff_probabilities=probabilities)


def zero_voi_screen_indices(rows: Sequence[dict], full_idx: int, k: int) -> dict:
    """Freeze unusable brackets. Unverified does not prove inner-set emptiness."""
    _integer(full_idx, 0)
    _integer(k)
    n = len(rows)
    if n == 0 or k > n + 1:
        raise ValueError("rank out of range")
    pinned, lo, hi = [], [], []
    invalid = wide = mapped_full = 0
    for i, row in enumerate(rows):
        if not row["ref_valid"]:
            invalid += 1
        elif not row["verified_1pct"]:
            wide += 1
        elif row["idx_wit"] == full_idx:
            mapped_full += 1
        unusable = not row["ref_valid"] or not row["verified_1pct"]
        idx = full_idx if unusable else row["idx_wit"]
        _integer(idx, 0)
        if idx > full_idx:
            raise ValueError("witness index beyond full domain")
        if unusable:
            pinned.append(i)
        lo.append(full_idx if unusable else 0)
        hi.append(idx)
    stop = len(pinned) >= n - k + 1
    return dict(pinned_by_policy=pinned, n_pinned=len(pinned), lo=lo, hi=hi,
                n_invalid_ref=invalid, n_valid_wide_bracket=wide,
                n_verified_mapped_full=mapped_full,
                short_circuit_fallback=stop, cutoff_idx=full_idx if stop else None,
                probe_count=0, wall_sec=0.)


def probe_has_witness(probe: Mapping, *, saved: bool) -> bool:
    """Archived probes require 'found'. Live probes require primal_verified."""
    status = probe.get("probe_status", None if saved else "found")
    found = status == "found"
    if not found and status not in ("unresolved", "proven_excluded", "infeasible",
                                    "failed", "error", "invalid"):
        raise ValueError("unknown probe status")
    if found != probe.get("feasible", found):
        raise ValueError("inconsistent probe evidence")
    if not found:
        return False
    audit = probe.get("audit", {})
    if not (probe.get("primal_verified", saved) is True
            and probe.get("primal_audit_ok", True) is True and probe.get("audit_ok", True) is True
            and isinstance(audit, Mapping) and audit.get("valid", True) is True
            and audit.get("primal_verified", True) is True):
        raise ValueError("inconsistent probe witness")
    return True


def _saved_reply(i: int, mid: int, probe: dict | None, lower: Scalar | None,
                 trace: list[dict]) -> dict:
    if probe is None or probe.get("i", i) != i or probe.get("grid_idx", mid) != mid:
        raise ValueError(f"missing or mismatched probe at {(i, mid)}")
    found = probe_has_witness(probe, saved=True)
    if found and probe.get("overdue", False):
        raise ValueError("inconsistent probe evidence")
    _nonnegative(probe["wall_sec"], probe.get("step_sec", probe["wall_sec"]))
    upper = probe.get("u_best") if found else None
    if found and (upper is None or lower is None):
        raise ValueError("saved witness lacks numeric evidence for exact replay")
    inverted = (probe.get("inverted", False) or
                (upper is not None and _exact_fraction(upper) < _exact_fraction(lower)))
    # Preserve the historical status for audit. Its rounded 1.01 * L test
    # can accept a binary64 incumbent strictly above the rational threshold.
    hit = (found and not inverted
           and is_relative_gap_certified(upper, lower, R_CUT_EXACT))
    # Charge and retain even a contradictory witness. A void schedule must
    # never consume a subsequent reply or use the witness for certification.
    trace.append(dict(probe, hit=hit, inverted=inverted))
    return trace[-1]


def _probe_costs(trace: list[dict]) -> dict:
    return dict(probe_count=len(trace),
                wall_sec=math.fsum(p.get("step_sec", p["wall_sec"]) for p in trace),
                probe_wall_sec=math.fsum(p["wall_sec"] for p in trace))


def replay_screened_whole_on_block(rows: Sequence[dict], saved_whole_trace: Sequence[dict],
                                   k: int = 58, full_idx: int = 15) -> dict:
    """Replay completed bisections in initial upper-index order.

    Charge retained steps only (setup is separate). A counterfactual request
    absent from the frozen stream is an error, never an imputed miss.
    """
    out = zero_voi_screen_indices(rows, full_idx, k)
    lo, hi = out["lo"], out["hi"]
    retained = []
    if not out["short_circuit_fallback"]:
        pinned = set(out["pinned_by_policy"])
        stream = (p for p in saved_whole_trace if p["i"] not in pinned)
        for i in sorted(range(len(rows)), key=lambda j: (-hi[j], j)):
            if sorted(lo)[k - 1] == sorted(hi)[k - 1]:
                break
            while lo[i] < hi[i]:
                mid = (lo[i] + hi[i] - 1) // 2
                p = next(stream, None)
                if p is None or (p.get("i"), p.get("grid_idx")) != (i, mid):
                    raise ValueError(f"missing or mismatched Whole probe at {(i, mid)}")
                reply = _saved_reply(i, mid, p, rows[i].get("l_ref"), retained)
                if reply["inverted"]:
                    lo[:] = hi[:] = [full_idx] * len(rows)
                elif reply["hit"]:
                    hi[i] = mid
                else:
                    lo[i] = mid + 1
        out["cutoff_idx"] = sorted(hi)[k - 1]
    out.update(contradicted=any(p.get("inverted") for p in retained),
               **_probe_costs(retained))
    return out


def defer_df(lo: list[int], hi: list[int], k: int, full_idx: int,
             probe: Callable[[int, int], dict]) -> int:
    """Resolve rank k in place, returning the number of phase-one purchases.

    Visit full rows in archive order until fallback is decided. A first hit
    pauses the row. Then sort once by the updated upper endpoints (descending,
    archive order on ties) and resume those intervals depth-first. Test rank
    resolution after every reply, including midway through a cached row.

    Theorem B's pathwise weak dominance over Whole and Partial applies only
    on collapse paths (f >= r failures) in its common-depth first-hit search
    model with shared tie order, fixed common replies, equal nonnegative
    prices for corresponding steps and free cache restoration. For f < r
    reordering can cost extra. With n=59, k=57, F=15 and only the last two
    rows missing every probe, f=2 < 3 and DeferDF can buy 236 vs Whole's 228.
    """
    n = len(lo)
    if len(hi) != n or not n or not 1 <= k <= n + 1:
        raise ValueError("invalid DeferDF intervals or rank")
    if k == n + 1:
        return 0
    phase1_count = 0
    for phase in (1, 2):
        for i in sorted(range(n), key=lambda j: (-hi[j], j)):
            while lo[i] < hi[i] and (phase == 2 or hi[i] == full_idx):
                upper = sorted(hi)[k - 1]
                if sorted(lo)[k - 1] == upper:
                    return phase1_count
                if phase == 1:
                    if upper < full_idx:
                        break
                    phase1_count += 1
                mid = (lo[i] + hi[i] - 1) // 2
                reply = probe(i, mid)
                if reply.get("inverted"):
                    lo[:] = hi[:] = [full_idx] * n
                    return phase1_count
                if reply["hit"]:
                    hi[i] = mid
                else:
                    lo[i] = mid + 1
    return phase1_count


def deferred_hit_df_replay(rows: Sequence[dict], saved_probe_lookup: Mapping[tuple[int, int], dict],
                           k: int = 58, full_idx: int = 15) -> dict:
    """Replay DeferDF on fixed replies keyed by (row, grid index).

    Only invalid references start pinned. Wide brackets start at full even
    when the unconditional witness maps to a smaller index. Resuming a cached
    interval incurs no extra setup charge in this replay.
    """
    _integer(full_idx, 0)
    _integer(k)
    lo, hi, invalid = [], [], 0
    for row in rows:
        if row["ref_valid"] and (row.get("u_ref") is None or row.get("l_ref") is None):
            raise ValueError("saved reference lacks numeric evidence for exact replay")
        valid = row["ref_valid"] and _valid_bounds(row["u_ref"], row["l_ref"])
        verified = valid and is_relative_gap_certified(row["u_ref"], row["l_ref"], R_CUT_EXACT)
        idx = row["idx_wit"] if valid and verified else full_idx
        _integer(idx, 0)
        if idx > full_idx:
            raise ValueError("witness index beyond full domain")
        invalid += int(not valid)
        lo.append(0 if valid else full_idx)
        hi.append(idx)
    trace = []

    def probe(i: int, mid: int) -> dict:
        return _saved_reply(i, mid, saved_probe_lookup.get((i, mid)), rows[i].get("l_ref"), trace)

    phase1_count = defer_df(lo, hi, k, full_idx, probe)
    cutoff = sorted(hi)[k - 1] if k <= len(rows) else full_idx
    return dict(cutoff_idx=cutoff, lo=lo, hi=hi, trace=trace, n_invalid_ref=invalid,
                phase1_probe_count=phase1_count, contradicted=any(p.get("inverted") for p in trace),
                **_probe_costs(trace))


def stochastic_call_vs_clock_comparison(
    m: int, r: int, D: int, q_hit_depth_pmf: Sequence[float],
    mu_hit: float, mu_miss: float, n_mc: int = 20000, seed: int = 0,
) -> dict:
    """Conditional means under an explicit first-hit completion model.

    Both orders share the same tie order. Whole finishes D steps per record,
    pricing steps from the first hit onward as hits. Partial drops a record
    on the first hit. This absorbing-hit convention is an assumption about
    *costs* after discovery, which a first-hit PMF alone cannot identify.
    It need not hold for adaptive bisection in the recorded trials.

    Given f >= r failures, h = r(m-f)/(f+1) successes precede failure r in
    expectation (uniform spacing). Whole finishes exactly this prefix.
    Partial also spends D-1 misses on each remaining failure and up to D-1
    calls on each remaining success. The ratio threshold is the hits saved
    divided by the extra misses. Above it Whole is cheaper than Partial.
    DeferDF pays the same misses as Whole but only one hit per success
    before the rth failure. It never needs phase two on this event.
    """
    for value in (m, r, D, n_mc):
        _integer(value)
    _nonnegative(mu_hit, mu_miss)
    q = np.asarray(q_hit_depth_pmf, dtype=float)
    if (r > m or q.shape != (D + 1,) or not np.all((0 <= q) & (q <= 1))
            or not math.isclose(math.fsum(q), 1., abs_tol=1e-12, rel_tol=0)
            or q[-1] == 0):
        raise ValueError("invalid depth PMF or impossible conditioning event")
    f = np.arange(r, m + 1)
    w = np.asarray(_binomial_weights(m, float(q[-1]), r))
    w /= math.fsum(w)
    s = m - f
    h = r * s / (f + 1)
    success_mass = math.fsum(q[:-1])
    depths = q[:-1] / success_mass if success_mass else np.zeros(D)
    pre = float(np.arange(D) @ depths)  # misses before a success
    prefix_hits = float(w @ h)
    whole_miss = D * r + pre * prefix_hits
    whole_hit = (D - pre) * prefix_hits
    extra_miss = float(w @ ((D - 1) * (f - r) + pre * (s - h)))
    partial_hit = float(w @ (h + (1 - depths[-1]) * (s - h)))

    def means(wm: float, wh: float, pm: float, ph: float, dh: float) -> dict:
        return dict(whole_calls=wm + wh, partial_calls=pm + ph, defer_df_calls=wm + dh,
                    whole_wall=wm * mu_miss + wh * mu_hit,
                    partial_wall=pm * mu_miss + ph * mu_hit,
                    defer_df_wall=wm * mu_miss + dh * mu_hit,
                    defer_df_hits=dh, defer_df_misses=wm,
                    whole_hits=wh, partial_hits=ph, whole_misses=wm, partial_misses=pm)

    out = means(whole_miss, whole_hit, whole_miss + extra_miss, partial_hit, prefix_hits)
    out["critical_ratio"] = (max(0., (whole_hit - partial_hit) / extra_miss)
                             if extra_miss > 0 else math.inf)
    out["reversal_detected"] = (out["partial_calls"] < out["whole_calls"]
                                and out["partial_wall"] > out["whole_wall"])

    # Paired simulation, conditioned directly even for extremely rare tails.
    # The rth failure's uniform order statistic is Beta(r, f-r+1). Conditional
    # on it, each success independently precedes it with that probability.
    rng = np.random.default_rng(seed)
    failures = rng.choice(f, size=n_mc, p=w)
    before = rng.binomial(m - failures, rng.beta(r, failures - r + 1))
    defer_hits = float(before.mean())
    after = m - failures - before
    wm = np.full(n_mc, D * r)
    pm = (D - 1) * failures + r
    ph = before.copy()
    wc = D * (r + before)
    for j, mass in enumerate(depths):
        if not mass:
            continue
        frac = mass / math.fsum(depths[j:])
        left, right = rng.binomial(before, frac), rng.binomial(after, frac)
        wm += j * left
        pm += j * (left + right)
        if j < D - 1:
            ph += right
        before -= left
        after -= right
    wh = wc - wm
    out.update(mc=means(float(wm.mean()), float(wh.mean()), float(pm.mean()), float(ph.mean()),
                        defer_hits),
               n_mc=n_mc, seed=seed, all_miss_whole_calls=D*r, all_miss_defer_df_calls=D*r,
               all_miss_partial_calls=(D-1)*m+r)
    return out


def witness_min_gamma_unconditional(p_arc: np.ndarray, y_bin: np.ndarray | str,
                                    eps_fp: float = EPS_FP,
                                    prob_clamp: float = PROB_CLAMP) -> float:
    """Raw maximum disagreement log-odds, without an objective-gap test.

    This is the infimum before export padding. A disagreeing arc at equality
    is still fixed. Apply the strict padded inequality in the grid map once.
    """
    _nonnegative(eps_fp)
    if not 0 < prob_clamp < .5:
        raise ValueError("invalid probability clamp")
    p = np.asarray(p_arc, dtype=np.float64).ravel()
    y = np.asarray(list(y_bin) if isinstance(y_bin, str) else y_bin, dtype=float).ravel()
    if p.shape != y.shape or not np.all((y == 0) | (y == 1)) or not np.isfinite(p).all():
        raise ValueError("expected matching finite predictions and binary labels")
    p = np.clip(p, prob_clamp, 1. - prob_clamp)
    wrong = p[(p >= .5) != y]
    return float(np.max(np.abs(np.log(wrong / (1 - wrong))), initial=0.))


def witness_grid_index_unconditional(p_arc: np.ndarray, y_bin: np.ndarray | str,
                                     grid: Sequence[float] = OPTSET_GAMMA_GRID) -> int:
    """First outward-padded index including this feasible witness."""
    if not len(grid) or grid[-1] != math.inf or any(not a < b for a, b in zip(grid, grid[1:])):
        raise ValueError("expected an increasing grid ending in the unrestricted domain")
    gamma = witness_min_gamma_unconditional(p_arc, y_bin)
    return next((j for j, g in enumerate(grid) if g - EPS_FP > gamma), len(grid) - 1)


def _round_unit_up(exact: Fraction) -> float:
    """Smallest binary64 value at least as large as a rational in [0, 1]."""
    exact = _exact_fraction(exact)
    if not 0 <= exact <= 1:
        raise ValueError("expected a probability or unit loss")
    val = float(exact)
    if Fraction(val) < exact:
        val = min(1., math.nextafter(val, math.inf))
    return val


def _valid_bounds(upper: Scalar | None, lower: Scalar | None) -> bool:
    return (upper is not None and lower is not None and 0 < lower < math.inf
            and 0 < upper < math.inf and _exact_fraction(lower) <= _exact_fraction(upper))


def compute_ub_crc_loss_curve(
    l_ref: Scalar | None, u_ref: Scalar | None, ref_valid: bool,
    idx_ref_uncond: int | None, probe_witnesses: Sequence[tuple[int, Scalar | None]] = (),
    grid_len: int = 16, r_cut: Scalar = R_CUT_EXACT, m_sev: Scalar = M_SEV_EXACT,
    *, rounded: bool = False,
) -> np.ndarray:
    """Pathwise upper bounds from feasible incumbents and a common dual.

    For j <= m, z*_m <= z*_j <= u_j and L <= z*. Hence u_j/L >= z*_m/z*.
    Each witness bounds every later column, as does their prefix minimum.
    The unrestricted domain has zero true excess even with a missing dual.
    Keep Fraction cells for calibration. Use rounded=True only for display.
    """
    _integer(grid_len)
    _nonnegative(r_cut, m_sev)
    losses = np.full(grid_len, Fraction(1), dtype=object)
    losses[-1] = Fraction(0)
    if not ref_valid or not _valid_bounds(u_ref, l_ref):
        return losses.astype(float) if rounded else losses
    lower = _exact_fraction(l_ref)
    cutoff = (1 + _exact_fraction(r_cut)) * lower
    scale = _exact_fraction(m_sev) * lower

    def register(j: int, u: Scalar | None) -> None:
        if u is None or not 0 < u < math.inf:
            return
        _integer(j, 0)
        if j >= grid_len:
            raise ValueError("witness index outside grid")
        upper = _exact_fraction(u)
        if upper < lower:
            raise ValueError("probe incumbent contradicts the reference lower bound")
        if upper <= cutoff:
            loss = Fraction(0)
        elif scale == 0:
            loss = Fraction(1)
        else:
            loss = min(Fraction(1), (upper - cutoff) / scale)
        losses[j] = min(losses[j], loss)

    if idx_ref_uncond is not None:
        register(idx_ref_uncond, u_ref)
    for idx, upper in probe_witnesses:
        register(idx, upper)
    curve = np.minimum.accumulate(losses)
    return np.fromiter(map(_round_unit_up, curve), float) if rounded else curve


def calibrate_ub_crc(loss_matrix: np.ndarray, alpha: Scalar = ALPHA_EXACT) -> dict:
    """Smallest nested domain whose add-one upper risk passes the level."""
    _levels(alpha, 0)
    mat = np.asarray(loss_matrix)
    # Fraction comparisons cross-multiply too. Normalize before checking
    # monotonicity, even when a caller supplies its own exact loss matrix.
    mat = np.fromiter(map(_exact_fraction, mat.flat), object, count=mat.size).reshape(mat.shape)
    if (mat.ndim != 2 or not mat.size or not np.all((mat >= 0) & (mat <= 1))
            or np.any(mat[:, 1:] > mat[:, :-1]) or np.any(mat[:, -1] != 0)):
        raise ValueError("expected bounded non-increasing rows ending in zero")
    n, width = mat.shape
    curve = np.empty(width, dtype=np.float64)
    threshold = _exact_fraction(alpha)
    idx = width - 1
    for j, col in enumerate(mat.T):
        risk = sum(col, Fraction(1)) / (n + 1)
        if risk <= threshold and j < idx:
            idx = j
        curve[j] = _round_unit_up(risk)
    return dict(idx=idx, emp_risk_upper_at_idx=float(curve[idx]),
                emp_risk_upper_curve=curve, n_cal=n, alpha=alpha,
                fell_back_to_full=idx == width - 1)


def ub_crc_markov_tail_bound(alpha: Scalar = ALPHA_EXACT, m_sev: Scalar = M_SEV_EXACT,
                             r_cut: Scalar = R_CUT_EXACT, excess_tau: Scalar = R_TARGET_EXACT) -> float:
    """Bound P(z*_R/z* > 1+r_cut+tau) given expected clipped loss <= alpha.

    For 0 < tau <= m_sev this is min(1, alpha*m_sev/tau). Beyond saturation
    (including the binary limit), the event incurs unit loss. Probability
    alpha on arbitrarily bad outcomes attains alpha, precluding a smaller bound.
    """
    _nonnegative(alpha, m_sev, r_cut, excess_tau)
    if alpha > 1 or excess_tau == 0:
        raise ValueError("require alpha <= 1 and positive excess")
    if alpha == 0:
        return 0.
    ratio = _exact_fraction(m_sev) / _exact_fraction(excess_tau)
    exact = min(Fraction(1), _exact_fraction(alpha) * max(Fraction(1), ratio))
    return _round_unit_up(exact)


def ub_crc_sharp_tail_bound(n_cal: int, alpha: Scalar = ALPHA_EXACT,
                            m_sev: Scalar = M_SEV_EXACT,
                            excess_tau: Scalar = R_TARGET_EXACT) -> Fraction:
    """Sharp bound for z*_R / z* > 1.01 + s, with s = excess_tau.

    Under Theorem C, issued U <= (102/101) L_R <= (102/101) z*_R
    implies the same bound on {issued, U / z* > 1.02 + (102/101) s}.
    For n=59 and s=0.01 the default 1/3 bounds issued gaps above ~3.0099%.

    A passing column has calibration loss <= a-1. Each bad row contributes
    strictly more than b below saturation and exactly one above it. Allow
    one additional bad row for the test task, capped at the population size.
    """
    _integer(n_cal)
    _nonnegative(alpha, m_sev, excess_tau)
    if alpha > 1 or excess_tau == 0:
        raise ValueError("require alpha <= 1 and positive excess")
    total = int(n_cal) + 1
    a = total * _exact_fraction(alpha)
    if a < 1:
        return Fraction(0)
    tau, scale = _exact_fraction(excess_tau), _exact_fraction(m_sev)
    if tau >= scale:  # includes the binary limit
        return Fraction(math.floor(a), total)
    b = tau / scale
    return Fraction(min(total, max(1, math.ceil((a - 1) / b))), total)


def ub_crc_sharp_tail_metadata(n_cal: int, excess_above_rcut: Scalar) -> dict[str, Fraction]:
    """Exact strict ratio thresholds and bound for the registered UB-CRC contract."""
    s = _exact_fraction(excess_above_rcut)
    return dict(excess_above_rcut=s,
                restricted_opt_gap_threshold=1 + R_CUT_EXACT + s,
                online_delivery_gap_threshold=1 + R_TARGET_EXACT + D_RESTRICTED_EXACT * s,
                sharp_tail_bound=ub_crc_sharp_tail_bound(n_cal, excess_tau=s))


def ub_crc_online_delivery_loss(u_cert: Scalar | None, z_ref_lower: Scalar | None,
                                issued: bool, d: Scalar = D_RESTRICTED_EXACT,
                                r_target: Scalar = R_TARGET_EXACT,
                                m_sev: Scalar = M_SEV_EXACT) -> float:
    """Upper bound on clipped delivery loss, averaged over all tasks.

    This is an expected-loss contract. An issued incumbent can still miss
    the binary target. A missing or contradictory bound costs one if issued.
    """
    if not issued:
        return 0.
    if not _valid_bounds(u_cert, z_ref_lower):
        return 1.
    _nonnegative(d, r_target, m_sev)
    if d == 0:
        raise ValueError("delivery factor must be positive")
    excess = _exact_fraction(u_cert) / _exact_fraction(z_ref_lower) - 1 - _exact_fraction(r_target)
    if excess <= 0:
        return 0.
    if m_sev == 0:
        return 1.
    return _round_unit_up(min(Fraction(1), excess / (_exact_fraction(d) * _exact_fraction(m_sev))))


def ub_crc_aligned_binary_alpha(n_cal: int, delta: Scalar = DELTA_EXACT,
                                margin_s: Scalar = R_CUT_EXACT, m_sev: Scalar = M_SEV_EXACT) -> Fraction:
    """The formula guarantees the binary tail only for K >= 1 and 0 < s < M.

    Binary delivery additionally needs the tighter online factor
    (1 + r_target)/(1 + r_cut + s). The usual 102/101 is insufficient.
    """
    rank = conformal_rank(n_cal, delta)
    total = int(n_cal) + 1
    k = total - rank
    margin, scale = _exact_fraction(margin_s), _exact_fraction(m_sev)
    if k < 1 or not 0 < margin < scale:
        raise ValueError("require floor((n_cal + 1) delta) >= 1 and 0 < margin_s < m_sev")
    alpha = (1 + k * margin / scale) / total
    if ub_crc_sharp_tail_bound(n_cal, alpha, scale, margin) > _exact_fraction(delta):
        raise ValueError("aligned alpha exceeds the binary tail budget")
    return alpha


@dataclass(frozen=True)
class ExAnteContext:
    """Only planning, training and optional pre-probe calibration signals.

    Missing training forecasts default to no demonstrated localization gain.
    Service outcomes, target masks and grading references are never inputs.
    """

    proof_contract: Literal["global_det", "marginal_stat", "expected_risk"] = "marginal_stat"
    refs_owned: Literal["none", "train_only", "train_and_cal"] = "none"
    horizon_N: int = 48
    train_setup_sec: float = 0.
    cal_setup_sec: float = 0.
    score_cap_sec: float = 30.
    est_cold_sec: float = 30.
    est_retrieval_sec: float = 30.
    est_outside_sec: float = 30.
    est_loc_service_sec: float = 30.
    mean_lp_gap: float | None = None
    oof_expected_fix_frac: float | None = None
    p_fail_ref: float = 0.
    delta: float = .05
    n_cal: int = 60
    allow_ub_crc_fallback: bool = False
    stage2_n_unverified: int | None = None
    stage2_grid_fix_frac: float | None = None
    stage2_est_probe_cost_per_job: float = 0.
    stage2_est_probe_service_gain: float = 0.
    mu_miss: float = 0.
    mu_hit: float = 0.


@dataclass(frozen=True)
class PolicyDecision:
    policy: str
    reason: str
    unpaid_setup_per_job: float


@dataclass(frozen=True)
class ExAntePolicySelector:
    """Fixed gates for tight LPs (2%), low fixing (15%) and net gain (0.25s).

    The marginal and expected-loss contracts are distinct. Switching to
    expected loss requires explicit opt-in and conveys no marginal guarantee.
    """

    lp_gap_tight_thresh: float = .02
    min_expected_fix_frac: float = .15
    min_net_saving_sec: float = .25

    def select(self, ctx: ExAnteContext) -> PolicyDecision:
        c = ctx
        _integer(c.horizon_N)
        _integer(c.n_cal)
        _levels(c.delta, c.p_fail_ref)
        _nonnegative(c.train_setup_sec, c.cal_setup_sec, c.est_cold_sec, c.est_retrieval_sec,
                     c.est_outside_sec, c.est_loc_service_sec, c.score_cap_sec,
                     c.stage2_est_probe_cost_per_job, c.stage2_est_probe_service_gain,
                     c.mu_hit, c.mu_miss, self.lp_gap_tight_thresh, self.min_net_saving_sec)
        if (c.proof_contract not in ("global_det", "marginal_stat", "expected_risk")
                or c.refs_owned not in ("none", "train_only", "train_and_cal")
                or (c.oof_expected_fix_frac is not None and not 0 <= c.oof_expected_fix_frac <= 1)
                or not 0 <= self.min_expected_fix_frac <= 1
                or (c.stage2_grid_fix_frac is not None and not 0 <= c.stage2_grid_fix_frac <= 1)):
            raise ValueError("invalid contract, ownership or fixing fraction")
        if c.stage2_n_unverified is not None:
            _integer(c.stage2_n_unverified, 0)
            if c.stage2_n_unverified > c.n_cal:
                raise ValueError("more unverified records than calibration rows")
        owned = c.refs_owned != "none"
        outside = "retrieval" if owned else "cold"
        if c.proof_contract == "global_det":
            buy = c.horizon_N * max(0., c.est_cold_sec - c.est_retrieval_sec) > c.train_setup_sec
            return PolicyDecision("retrieval" if owned or buy else "cold", "global_det",
                                  c.train_setup_sec / c.horizon_N if buy and not owned else 0.)
        setup = ((0. if owned else c.train_setup_sec)
                 + (0. if c.refs_owned == "train_and_cal" else c.cal_setup_sec)) / c.horizon_N
        if setup >= min(c.score_cap_sec, max(c.est_outside_sec, 1e-9)):
            return PolicyDecision(outside, "setup_ceiling", setup)
        if c.mean_lp_gap is not None:
            _nonnegative(c.mean_lp_gap)
        if c.mean_lp_gap is not None and c.mean_lp_gap <= self.lp_gap_tight_thresh:
            return PolicyDecision(outside, "tight_lp", setup)
        if c.mean_lp_gap is None or c.oof_expected_fix_frac is None:
            return PolicyDecision(outside, "missing_training_forecast", setup)
        if c.oof_expected_fix_frac < self.min_expected_fix_frac:
            return PolicyDecision(outside, "low_fixing", setup)
        if setup + self.min_net_saving_sec > max(0., c.est_outside_sec - c.est_loc_service_sec):
            return PolicyDecision(outside, "insufficient_saving", setup)

        cost, gain = c.stage2_est_probe_cost_per_job, c.stage2_est_probe_service_gain
        if c.proof_contract == "expected_risk" or (c.allow_ub_crc_fallback and c.p_fail_ref >= c.delta):
            return PolicyDecision("ub_crc_grid" if cost >= gain else "ub_crc_probed",
                                  "expected_risk", setup)
        if (c.stage2_n_unverified is not None
                and c.stage2_n_unverified >= c.n_cal - conformal_rank(c.n_cal, c.delta) + 1):
            return PolicyDecision(outside, "fallback_zero_voi", setup)
        if c.stage2_grid_fix_frac is not None and cost + self.min_net_saving_sec >= gain:
            return PolicyDecision("grid", "probe_cost", setup)
        return PolicyDecision("screened_whole", "depth_first", setup)


@dataclass(frozen=True)
class ExAnteContextV2:
    """One frozen contract and sample size, with no formal probe or target outcomes.

    Forecasts come from training-only folds (30 fit, 20 simulated calibration,
    10 validation). The probe gain is the signed paired Grid minus probed
    service mean. The probe cost is the total additional acquisition expense.
    """

    contract: Literal["global_det", "binary_marginal", "ub_crc_expected"] = "binary_marginal"
    refs_owned: Literal["none", "train_only", "train_and_cal"] = "train_only"
    horizon_N: int = 200
    n_cal: int = 59
    train_setup_sec: float = 0.
    oof_sim_sec: float = 0.
    cal_setup_sec: float = 0.
    est_cold_sec: float | None = None
    est_retrieval_sec: float | None = None
    est_loc_grid_sec: float | None = None
    est_probe_gain_sec: float | None = None
    est_probe_cost_sec: float | None = None
    mean_lp_gap: float | None = None
    oof_expected_fix_frac: float | None = None
    stage2_n_pinned: int | None = None
    stage2_grid_fix_frac: float | None = None
    delta: Fraction = DELTA_EXACT
    alpha: Fraction = ALPHA_EXACT
    min_net_saving_sec: float = .25
    lp_gap_tight_thresh: float = .02
    min_expected_fix_frac: float = .15


@dataclass(frozen=True)
class PolicyDecisionV2:
    version: Literal["v2"]
    policy: str
    stage: int
    reason: str
    outside_policy: str
    outside_total_per_job: float | None
    unpaid_incremental_per_job: float
    incurred_setup_sec: float
    projected_total_per_job: float | None


@dataclass(frozen=True)
class ExAntePolicySelectorV2:
    """Price an acquisition plan at successive information checkpoints.

    Stage 0 has at most outside prices (prior quotes before buying training).
    Seeing training signals implies the training and OOF bills are sunk at
    Stage 1. Either calibration observable implies Stage 2, including when
    the policy then returns to Cold. Ownership waives archive purchases only.
    At Stage 1 a localization recommendation is a plan conditional on buying
    calibration. Only Stage 2 may use the actual pin count to override it.
    """

    n_cal: int = 59  # fixed before opening calibration, never optimized here

    def select(self, ctx: ExAnteContextV2) -> PolicyDecisionV2:
        c = ctx
        _integer(c.horizon_N)
        _integer(c.n_cal)
        if c.n_cal != self.n_cal:
            raise ValueError("calibration size differs from the frozen design")
        if (c.contract not in ("global_det", "binary_marginal", "ub_crc_expected")
                or c.refs_owned not in ("none", "train_only", "train_and_cal")):
            raise ValueError("invalid contract or reference ownership")
        _levels(c.alpha, 0)
        k = conformal_rank(c.n_cal, c.delta)
        _nonnegative(c.train_setup_sec, c.oof_sim_sec, c.cal_setup_sec,
                     c.min_net_saving_sec, c.lp_gap_tight_thresh)
        for value in (c.est_cold_sec, c.est_retrieval_sec, c.est_loc_grid_sec,
                      c.est_probe_cost_sec, c.mean_lp_gap):
            if value is not None:
                _nonnegative(value)
        for value in (c.min_expected_fix_frac, c.oof_expected_fix_frac, c.stage2_grid_fix_frac):
            if value is not None and not 0 <= _exact_fraction(value) <= 1:
                raise ValueError("invalid fixing fraction")
        if c.stage2_n_pinned is not None:
            _integer(c.stage2_n_pinned, 0)
            if c.stage2_n_pinned > c.n_cal:
                raise ValueError("more pins than calibration rows")

        N = int(c.horizon_N)
        zero = Fraction(0)
        train = _exact_fraction(c.train_setup_sec) if c.refs_owned == "none" else zero
        sim = _exact_fraction(c.oof_sim_sec)
        cal = _exact_fraction(c.cal_setup_sec) if c.refs_owned != "train_and_cal" else zero
        trained = any(x is not None for x in (
            c.est_loc_grid_sec, c.mean_lp_gap, c.oof_expected_fix_frac,
            c.est_probe_gain_sec, c.est_probe_cost_sec))
        calibrated = c.stage2_n_pinned is not None or c.stage2_grid_fix_frac is not None
        stage = 2 if calibrated else 1 if trained else 0
        incurred = (train + sim if stage >= 1 else zero) + (cal if stage == 2 else zero)
        cold = None if c.est_cold_sec is None else _exact_fraction(c.est_cold_sec)
        retrieval = None if c.est_retrieval_sec is None else _exact_fraction(c.est_retrieval_sec)
        gain = None if c.est_probe_gain_sec is None else _exact_fraction(c.est_probe_gain_sec)

        archive_fee = train / N if stage == 0 else zero
        if retrieval is not None and (cold is None or retrieval + archive_fee < cold):
            outside, service, unpaid = "retrieval", retrieval, archive_fee
        else:
            outside, service, unpaid = "cold", cold, zero
        price = None if service is None else service + unpaid

        def decision(policy: str, reason: str, incremental: Fraction,
                     service_sec: Fraction | None) -> PolicyDecisionV2:
            projected = None if service_sec is None else float(service_sec + incremental + incurred / N)
            return PolicyDecisionV2("v2", policy, stage, reason, outside,
                                    None if price is None else float(price),
                                    float(incremental), float(incurred), projected)

        def abstain(reason: str) -> PolicyDecisionV2:
            return decision(outside, reason, unpaid, service)

        if c.contract == "global_det":
            return abstain("global_det")
        binary = c.contract == "binary_marginal"
        if binary and c.stage2_n_pinned is not None and c.stage2_n_pinned >= c.n_cal + 1 - k:
            return abstain("fallback_pinned")
        if c.mean_lp_gap is not None and c.mean_lp_gap <= c.lp_gap_tight_thresh:
            return abstain("tight_lp")
        if (price is None or c.mean_lp_gap is None or c.oof_expected_fix_frac is None
                or c.est_loc_grid_sec is None):
            return abstain("missing_training_forecast")
        if c.oof_expected_fix_frac < c.min_expected_fix_frac:
            return abstain("low_fixing")

        grid = _exact_fraction(c.est_loc_grid_sec)
        minimum = _exact_fraction(c.min_net_saving_sec)
        fee = None if c.est_probe_cost_sec is None else _exact_fraction(c.est_probe_cost_sec) / N
        probe = gain is not None and fee is not None and gain > fee + minimum
        # At this checkpoint both actions share the incurred bill. Only
        # unpaid expenses affect the decision. The gain is one paired mean.
        remaining = cal / N if stage == 1 else zero
        net = gain - fee if probe else zero
        if stage < 2 and price - (grid + remaining - net) <= minimum:
            return abstain("insufficient_saving")
        if probe:
            return decision("screened_whole" if binary else "ub_crc_probed",
                            "probe_saving", remaining + fee, grid - gain)
        return decision("grid" if binary else "ub_crc_grid",
                        "probe_cost", remaining, grid)


def _positive_finite(value: float | None) -> bool:
    return value is not None and 0 < value < math.inf


def _eligible_cs_prediction(u: float | None, lower: float | None,
                            g_hat: float | None) -> float | None:
    if _valid_bounds(u, lower) and g_hat is not None and 0 <= g_hat < math.inf:
        return g_hat
    return None


def is_relative_gap_certified(u: Scalar, lower: Scalar, eps: Scalar = R_TARGET_EXACT,
                              tol: Scalar = TOL_EXACT) -> bool:
    """Certify 100 U <= 102 L by default, with a valid ordered bracket."""
    if not _valid_bounds(u, lower):
        return False
    _nonnegative(eps, tol)
    bound = _exact_fraction(lower)
    return _exact_fraction(u) - bound <= (_exact_fraction(eps) + _exact_fraction(tol)) * bound


def is_restricted_gap_certified(u: Scalar, lower_r: Scalar, r_cut: Scalar = R_CUT_EXACT,
                                r_target: Scalar = R_TARGET_EXACT) -> bool:
    """Check the restricted-domain inequality, 101 U <= 102 L_R by default."""
    if not _valid_bounds(u, lower_r):
        return False
    _nonnegative(r_cut, r_target)
    return ((1 + _exact_fraction(r_cut)) * _exact_fraction(u)
            <= (1 + _exact_fraction(r_target)) * _exact_fraction(lower_r))


def cs_warm_should_stop(u_best: float, l_best: float, g_hat: float | None,
                        kappa: float, eps: Scalar = R_TARGET_EXACT,
                        tol: Scalar = TOL_EXACT) -> str | None:
    """Return the callback reason, prioritizing deterministic certification."""
    if is_relative_gap_certified(u_best, l_best, eps, tol):
        return "deterministic_gap"
    prediction = _eligible_cs_prediction(u_best, l_best, g_hat)
    if kappa > 0 and prediction is not None and prediction < kappa:
        return "conformal_early_stop"
    return None


def compute_safe_cs_warm_score(ticks: Sequence[dict], l_ref: Scalar | None, u_ref: Scalar | None,
                               eps: Scalar = R_TARGET_EXACT, tol: Scalar = TOL_EXACT,
                               *, time_limit_sec: float = 30.) -> float:
    """Conservative strict-crossing score for a best-so-far incumbent trace.

    CS-Warm requires conditional exchangeability of the monitored paths
    given training history, including machine load, solver randomness and
    real clocks. Identical monitoring code alone cannot guarantee this.

    Deployment can cross only with ordered bounds and a finite nonnegative prediction.
    If a reference certifies the incumbent before any such dual, no unsafe
    crossing was possible and all later incumbents are safe. The infimum
    over this empty set is +inf. Otherwise include the discovery tick as in
    the sealed score and assign zero to unresolved traces. Freeze the prefix
    minimum at discovery, but validate the entire trace against the reference.
    """
    _nonnegative(eps, tol, time_limit_sec)
    if not _valid_bounds(u_ref, l_ref):
        return 0.
    l_ref, u_ref = _exact_fraction(l_ref), _exact_fraction(u_ref)
    last, best, dual, running = 0., math.inf, -math.inf, math.inf
    score = None
    for tick in ticks:
        elapsed = tick.get("elapsed")
        decision = tick.get("decision_sec", elapsed)
        u, lower = tick.get("u_best"), tick.get("l_best")
        if (elapsed is None or decision is None or not last <= elapsed <= decision <= time_limit_sec
                or tick.get("bound_scope") != "full_domain" or not _positive_finite(u)
                or lower is None or not -math.inf <= lower < math.inf):
            return 0.
        u = _exact_fraction(u)
        if lower != -math.inf:
            lower = _exact_fraction(lower)
        if not (l_ref <= u <= best and dual <= lower <= min(u, u_ref)):
            return 0.
        last, best, dual = decision, u, lower
        if lower > 0:
            prediction = _eligible_cs_prediction(u, lower, tick.get("g_hat"))
            if prediction is None:
                return 0.
            running = min(running, prediction)
        elif tick.get("g_hat") is not None:
            return 0.
        if score is None and (is_relative_gap_certified(u, l_ref, eps, tol)
                              or is_relative_gap_certified(u, lower, eps, tol)):
            score = running
    return 0. if score is None else score
