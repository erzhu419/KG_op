"""Study 3 inference from validated counts. All risks are in units of Delta."""

import math
from decimal import Context, Decimal, localcontext
from fractions import Fraction as Q
from functools import lru_cache, wraps

from scipy.special import ndtri

from .protocol import (
    A, ALPHA, B, B_S, B_T, CUBE_CONTROLS, D, FAMILY_SIZE, GROUPS, HORIZONS, K,
    M, MATERIALITY, MENU_CONTROLS, N, PRIMARY, REFERENCE_M, RHOS, RISKS, STUDY_ID, T,
)

# Delta is a display unit only. All comparisons below use normalized risks.
DELTA = (math.exp(-float(ndtri(.95)) ** 2 / 2) / math.sqrt(2 * math.pi)
         / .05 * (math.exp(B / 2) - math.exp(-B / 2)))
MATCHED = "matched_target_only"
_WORK = Context(prec=80)
_PI = Decimal("3.141592653589793238462643383279502884197169399375105820974944592307816406286208998628034825342117")
_B = Decimal(str(B))
_MARGIN = Decimal(str(MATERIALITY))
with localcontext(_WORK):
    _COSH = (_B.exp() + (-_B).exp()) / 2


def _guarded(function):
    """Keep all arithmetic local, including when helpers are called directly."""
    @wraps(function)
    def guarded(*args, **kwargs):
        with localcontext(_WORK):
            return function(*args, **kwargs)
    return guarded


def _dec(value):
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _outward(value, direction):
    """Enclose the endpoint in both binary64 and its JSON/Markdown spelling."""
    if value in ("inf", "-inf"):
        return value
    number = float(value)
    binary, printed = Decimal.from_float(number), Decimal(str(number))
    if ((direction == math.inf and min(binary, printed) < value)
            or (direction == -math.inf and max(binary, printed) > value)):
        return math.nextafter(number, direction)
    return number


def _interval(bounds):
    return [_outward(bounds[0], -math.inf), _outward(bounds[1], math.inf)]


def _direct_bounds_dec(bounds):
    """Allow one rounding step for callers supplying binary64 risk bounds.

    Replay passes the original Decimal endpoints from the error counts.
    """
    return [Decimal.from_float(math.nextafter(x, direction))
            if isinstance(x, float) and 0 < x < 1 else _dec(x)
            for x, direction in zip(bounds, (-math.inf, math.inf))]


@lru_cache(maxsize=None)
def f_cdf_dec(k):
    """F_{k,k}(exp(-2b)) = I_x(k/2, 1/2)/2, x = sech(b)^2.

    The beta duplication identity gives the smaller tail directly. Expand
    (1-t)^(-1/2) under its integral, avoiding cancellation even at k=6159.
    The terms are positive and each ratio is less than x < 0.86. Sum with
    guard digits before rounding to the working precision.
    """
    if type(k) is not int or k < 1:
        raise ValueError("positive integer degrees of freedom required")
    with localcontext(_WORK) as ctx:
        ctx.prec += 12
        cosh = (_B.exp() + (-_B).exp()) / 2
        x = cosh ** -2
        # B(1/2,1/2)=pi, B(1,1/2)=2, B(a+1,1/2)=a B(a,1/2)/(a+1/2).
        beta = _PI if k % 2 else Decimal(2)
        for j in range(1 if k % 2 else 2, k, 2):
            beta = beta * j / (j + 1)
        term = Decimal(1)
        total = term / k
        n = 0
        while True:
            n += 2
            term *= x * (n - 1) / n
            updated = total + term / (k + n)
            if updated == total:
                break
            total = updated
        result = cosh ** (-k) * total / beta
        ctx.prec = _WORK.prec
        return +result


E_DEC = f_cdf_dec(15)
E = float(E_DEC)


@_guarded
def half_width_dec(n_draws):
    return ((2 * FAMILY_SIZE / _dec(ALPHA)).ln() / (2 * n_draws)).sqrt()


def half_width(n_draws):
    return _outward(half_width_dec(n_draws), math.inf)


@lru_cache(maxsize=None)
@_guarded
def archive_error_bound_dec(M):
    """Theorem 1C (7), averaged over designs. P_g <= P_e."""
    a0 = (1 + _COSH ** -_dec(A)) / 2
    k_t = 2 * Decimal("0.125").exp() * (1 + 2 * _B * _dec(T).sqrt())
    return min(Decimal(1), (D - 1) * (k_t * a0 ** N) ** M)


def archive_error_bound(M):
    return _outward(archive_error_bound_dec(M), math.inf)


@_guarded
def _coefficient(L):
    return (Decimal("0.5") - E_DEC) * (L - 2) / (L - 1)


@_guarded
def matched_target_only_dec(L):
    return E_DEC + _coefficient(L) * (1 - Decimal(1) / L)


def matched_target_only(L):
    return float(matched_target_only_dec(L))


@_guarded
def transfer_bounds_dec(L, rho, M=M):
    # Preserve the exact binary64 input at continuous boundaries. The
    # preregistered grid is passed as literal decimals by build_summary.
    rho = Decimal.from_float(rho) if isinstance(rho, float) else _dec(rho)
    f = _coefficient(L)
    lower = E_DEC + f * (1 - rho) * (1 - Decimal(1) / L)
    return [lower, lower + f * rho * archive_error_bound_dec(M)]


def transfer_bounds(L, rho, M=M):
    return _interval(transfer_bounds_dec(L, rho, M))


@_guarded
def decision(best_ctrl_bounds, transfer_bounds):
    d_lo, d_hi, t_lo, t_hi = map(_dec, (*best_ctrl_bounds, *transfer_bounds))
    if d_lo - t_hi > _MARGIN:
        return "material_gain"
    if t_lo - d_hi > _MARGIN:
        return "material_loss"
    return "unresolved"


@_guarded
def _crossing(L, M, bounds, estimate):
    """All direct upper endpoints include a0, so the crossing numerator is nonnegative."""
    if L == 2:
        return None  # zero slope
    a0 = matched_target_only_dec(L)
    lo, hi = _direct_bounds_dec(bounds)
    u = 1 - Decimal(1) / L
    s_max = _coefficient(L) * u
    s_min = _coefficient(L) * (u - archive_error_bound_dec(M))
    return dict(
        point=None if estimate is None else _outward((a0 - _dec(estimate)) / s_max, math.inf),
        lower=_outward((a0 - hi) / s_max, -math.inf),
        upper=_outward((a0 - lo) / s_min, math.inf),
        material_gain_above=_outward((a0 - lo + _MARGIN) / s_min, math.inf),
        material_loss_below=_outward((a0 - hi - _MARGIN) / s_max, -math.inf),
    )


@_guarded
def _menu_lb(L, C):
    return Decimal(max(0, L - C - 1)) / (2 * L)


@_guarded
def _variance_ub(L, C):
    # One good group needs L-1 comparisons, one bad group needs only one.
    df = C // L - 1
    return Decimal(1) if df < 1 else (Decimal(L) / 2) * f_cdf_dec(df)


@lru_cache(maxsize=None)
@_guarded
def _cube_lb(C):
    return max(Decimal(0), 1 - (C * _B ** 2 / 4 + Decimal(2).ln()) / Decimal(K).ln()) / 2


@_guarded
def _cube_ub(C):
    u = 1 / _COSH.sqrt()
    return u ** C + (2 * K - 2) * ((1 + u) / 2) ** C


@_guarded
def _endpoints():
    genie = (1 - (1 - _COSH ** -B_T).sqrt()) / 2
    risk = transfer_bounds(K, 1)
    menu = _menu_lb(K, 80)
    cube = _cube_lb(80)
    return dict(
        positive=dict(L=K, rho=1, M=M, transfer=risk, archive_genie_lb=_outward(genie, -math.inf),
                      H1_direct_ub=_outward(_variance_ub(K, 12320), math.inf),
                      H256_menu_lb=_outward(menu, -math.inf), H256_cube_lb=_outward(cube, -math.inf),
                      H256_menu_rho_above=_crossing(K, M, [menu, menu], None)["upper"],
                      H256_cube_rho_above=_crossing(K, M, [cube, cube], None)["upper"],
                      H156_menu_lb=_outward(_menu_lb(K, 110), -math.inf), menu_crossing=[2, 156],
                      H26_cube_ub=_outward(_cube_ub(504), math.inf),
                      H220_cube_lb=_outward(_cube_lb(87), -math.inf),
                      cube_crossing=[27, 220]),
        negative=dict(L=2, information_value=0, transfer=E, matched_target_only=E,
                      scope="Fair polarity absorbs the group orientation at every ρ and horizon."),
        cheaper_reference=dict(M=REFERENCE_M, L=K, rho=1, H=64, C=80,
                               transfer=transfer_bounds(K, 1, REFERENCE_M),
                               menu_lb=_outward(menu, -math.inf)),
    )


@lru_cache(maxsize=None)
def _variance_moments(law, r):
    """Exact E[R^k], k=0,...,4. U=sum W_i^2, V=sum W_i."""
    raw = ([1, 0, 1, 0, 3, 0, 15, 0, 105] if law == "Gaussian"
           else [1, 0, 1, 0, 6, 0, 90, 0, 2520])
    # Convolve E[U^i V^j] with one extra (W^2,W) at a time.
    joint = {(i, j): int(i == j == 0) for i in range(5) for j in range(9 - 2 * i)}
    for _ in range(r):
        joint = {(i, j): sum(
            math.comb(i, u) * math.comb(j, v) * joint[i - u, j - v] * raw[2 * u + v]
            for u in range(i + 1) for v in range(j + 1)
        ) for i, j in joint}
    moments = [sum(math.comb(k, j) * Q(-1, r) ** j * joint[k - j, 2 * j]
                   for j in range(k + 1)) / (r - 1) ** k for k in range(5)]
    var = moments[2] - 1
    if moments[1] != 1 or var != (raw[4] - 1 + Q(2, r - 1)) / r:
        raise ArithmeticError("Unbiased sample variance fails Lemma 4 (12)-(13)")
    fourth = moments[4] - 4 * moments[3] + 6 * moments[2] - 3
    return raw[4], var, fourth / var ** 2 - 3


def lemma4_table():
    """Retain all exact scores. Rank before rounding."""
    rows = []
    for law in ("Gaussian", "Laplace"):
        for budget in (64, 128, 256):
            scores = {}
            for r in (2, 4, 8, 16, 32):
                kappa, var, gamma = _variance_moments(law, r)
                n = budget // r
                q = Q(1, n)
                a = 1 - 2 * q + 2 * q ** 2
                d = 1 - 2 * q + 3 * q ** 2 + gamma * (2 * q ** 2 - 3 * q ** 3)
                score = (1 - q) * a ** 2 / d / (1 + Q(2, (kappa - 1) * (r - 1))) ** 2
                # Normalize (11) directly, independently of (14).
                pairs = math.comb(n, 2)
                mean = pairs * ((1 - q) ** 2 + q ** 2)
                null = pairs * var ** 2 * ((1 - q) ** 2 + 2 * q ** 2 +
                                           gamma * (2 * (1 - q) ** 2 * q ** 2 + (n - 2) * q ** 4))
                if score != mean ** 2 / null * Q(2 * (kappa - 1) ** 2, budget ** 2):
                    raise ArithmeticError("Lemma 4 (11) and (14) disagree")
                scores[r] = score
            for r, value in scores.items():
                rows.append(dict(law=law, B=budget, r=r, rational=str(value),
                                 score=f"{float(value):.6f}", winner=value == max(scores.values())))
    return rows


@_guarded
def _confidence_intervals(replay):
    width = half_width_dec(replay["n_draws"])
    risks = []
    for row in replay["risks"]:
        risk = Decimal(row["errors"]) / replay["n_draws"]
        bounds = [max(Decimal(0), risk - width), min(Decimal(1), risk + width)]
        risks.append(dict(row, estimate=risk, bounds=bounds))
    return risks


@_guarded
def _advance(L, H, rho, M, estimates, unrestricted=False):
    C = B_T + (0 if math.isinf(H) else M * B_S // H)
    a0 = matched_target_only_dec(L)
    controls = {MATCHED: dict(estimate=a0, bounds=[a0, a0])}
    names = MENU_CONTROLS + (CUBE_CONTROLS if unrestricted else ())
    for name in names:
        if (L, C, name) in estimates:
            risk = estimates[L, C, name]
            controls[name] = dict(estimate=_dec(risk["estimate"]),
                                  bounds=_direct_bounds_dec(risk["bounds"]))
    best = dict(estimate=min(c["estimate"] for c in controls.values()),
                bounds=[min(c["bounds"][i] for c in controls.values()) for i in range(2)])
    menu = [_menu_lb(L, C), min(a0, _variance_ub(L, C))]
    cube = [_cube_lb(C), min(menu[1], _cube_ub(C))] if L == K else None
    if L == 2:
        basis, bounds, point = "exact_equivalence", [a0, a0], None
    elif len(controls) == 1:
        # No MC results here. The matched test alone need not attain D.
        basis, bounds, point = "analytical_D_menu", menu, None
    else:
        basis, bounds, point = "best_named", best["bounds"], best["estimate"]
    transfer = transfer_bounds_dec(L, rho, M)
    return dict(M=M, A_off=M * B_S, L=L, H="inf" if math.isinf(H) else H, C=C, rho=rho,
                D_menu=menu, D_cube=cube, controls=controls, best_named=best, basis=basis,
                transfer=transfer, transfer_width=_outward(transfer[1] - transfer[0], math.inf),
                rho_star=_crossing(L, M, bounds, point), decision_bounds=bounds,
                decision=decision(bounds, transfer))


@_guarded
def _economics(direct, transfer, H, cost):
    lo, hi = map(_dec, direct)
    t_lo, t_hi = map(_dec, transfer)
    gap = [lo - t_hi, hi - t_lo]

    def value(gain, price=0, divisor=1):
        if H == "inf":
            return "inf" if gain > 0 else "-inf" if gain < 0 else Decimal(-price) / divisor
        return (H * gain - price) / divisor

    weak, strict = [], []
    # Larger gain gives the earliest payback. Divide integers from the exact
    # decimal gap so no rounded reciprocal can move a weak or strict boundary.
    for gain in reversed(gap):
        if gain <= 0:
            weak.append("inf")
            strict.append("inf")
        else:
            numerator, denominator = gain.as_integer_ratio()
            whole, remainder = divmod(denominator, numerator)
            weak.append(whole + (remainder != 0))
            strict.append(whole + 1)
    return dict(G=_interval(gap), price_ceiling=_interval([value(g, divisor=cost) for g in gap]),
                net_value=_interval([value(g, price=1) for g in gap]),
                sunk_net=_interval([value(g) for g in gap]),
                payback_weak=weak, payback_strict=strict)


def _delayed(row, H):
    """Coupled calculation on the existing C=32 cell, without additional draws."""
    H = "inf" if math.isinf(H) else H
    return dict(M=row["M"], A_off=row["A_off"], L=row["L"], rho=row["rho"], C=B_T, H=H,
                D_menu=row["D_menu"], transfer=row["transfer"], controls=row["controls"],
                best_named=row["best_named"],
                named=_economics(row["best_named"]["bounds"], row["transfer"], H, row["A_off"]),
                **_economics(row["D_menu"], row["transfer"], H, row["A_off"]))


def _publish(value):
    """Convert analytical tables only after all decisions and economics are final."""
    if isinstance(value, dict):
        return {key: _publish(item) for key, item in value.items()}
    if isinstance(value, list):
        # In the risk tables only intervals are lists of two decimal values.
        if len(value) == 2 and all(isinstance(v, Decimal) for v in value):
            return _interval(value)
        return [_publish(item) for item in value]
    return float(value) if isinstance(value, Decimal) else value


def build_summary(replay):
    """Build JSON-compatible tables using only counts verified by the shard reader."""
    risks = _confidence_intervals(replay)
    estimates = {(r["L"], r["C"], r["control"]): dict(estimate=r["estimate"], bounds=r["bounds"])
                 for r in risks}
    if set(estimates) != set(RISKS) or len(risks) != FAMILY_SIZE:
        raise ValueError("Study 3 requires exactly 29 distinct stochastic risks")
    advance = [_advance(L, H, _dec(rho), m, estimates) for m in (M, REFERENCE_M)
               for L in GROUPS for H in HORIZONS for rho in RHOS]
    delayed = [_delayed(r, H) for r in advance if r["H"] == "inf" for H in HORIZONS]
    L, H, rho = PRIMARY
    primary = dict(menu_only=_advance(L, H, _dec(rho), M, estimates),
                   unrestricted=_advance(L, H, _dec(rho), M, estimates, unrestricted=True))
    return dict(
        replay, study_id=STUDY_ID, risks=_publish(risks), delta=DELTA,
        half_width=half_width(replay["n_draws"]),
        alpha=ALPHA, family_size=FAMILY_SIZE, materiality=MATERIALITY,
        archive_error_bounds={str(m): archive_error_bound(m) for m in (M, REFERENCE_M)},
        analytical_endpoints=_endpoints(), primary=_publish(primary), advance_access=_publish(advance),
        crossing_method="Unclipped strict cutoffs. Point uses observed best named risk and P_g=0.",
        delayed_access=_publish(delayed),
        timing=("An independent balanced partition and action labels are revealed after archive "
                "construction. The target simulator opens at reveal. Timing uses one coupled C=32 "
                "calculation. Prices use Delta units. Net uses p A_off = Delta and sunk uses p=0. "
                "Named comparisons are separate from analytical D."),
        code_check_label="CODE VERIFICATION ONLY. Zero errors permit no inference on bound tightness.",
        lemma4=lemma4_table(),
    )


def _fmt(value):
    if value is None:
        return "—"
    if isinstance(value, list):
        return "[" + ", ".join(_fmt(x) for x in value) + "]"
    return {"inf": "∞", "-inf": "−∞"}.get(value, str(value))


def _table(lines, header, rows):
    lines.extend(["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"])
    lines.extend("| " + " | ".join(map(_fmt, row)) + " |" for row in rows)
    lines.append("")


def _thresholds(row):
    s = row["rho_star"]
    if s is None:
        return [None] * 4
    return [s["point"], [s["lower"], s["upper"]], s["material_gain_above"], s["material_loss_below"]]


def render_report(summary):
    """Render the validated JSON tables without recomputing any decisions."""
    s = summary
    endpoints = s["analytical_endpoints"]
    p, neg, ref = (endpoints[k] for k in ("positive", "negative", "cheaper_reference"))
    errors = s["archive_error_bounds"]
    lines = [
        "# Study 3",
        "",
        "**SMOKE TEST ONLY. These counts check wiring.**" if s["smoke"] else "**Pre-registered analysis**",
        "",
        f"Study `{s['study_id']}` covers {s['num_shards']} shard{'s' if s['num_shards'] != 1 else ''}.",
        "",
    ]
    mode = s.get("mode", "smoke" if s["smoke"] else "official")
    lines.append(f"Execution mode `{mode}`.")
    if s.get("freeze_manifest_sha256"):
        lines.append(f"Freeze manifest SHA-256 `{s['freeze_manifest_sha256']}`.")
    lines.append("")
    provenance = s["provenance"]
    fields = ("protocol_sha256", "study3_producer_digest", "git_commit", "git_dirty",
              "python_version", "numpy_version", "scipy_version")
    _table(lines, ["Provenance", "Value"], ((k, f"`{provenance[k]}`") for k in fields if k in provenance))
    lines.extend([
        f"All risks and money amounts use Δ = {_fmt(s['delta'])} as one unit. "
        "A smaller risk is better. No deployment shares target histories.",
        "",
        "## 1. Analytical Theorem 3 endpoints",
        "",
        f"**Positive control** at L = 128, ρ = 1, M = 48. "
        f"The fixed archive risk lies in {_fmt(p['transfer'])}. "
        f"At H = 1 direct risk is at most {_fmt(p['H1_direct_ub'])} by the 96-per-action test. "
        f"Even a revealed support leaves archive risk at least {_fmt(p['archive_genie_lb'])}. "
        f"At H = 256 the menu and cube lower bounds are {_fmt(p['H256_menu_lb'])} and "
        f"{_fmt(p['H256_cube_lb'])}. The corresponding sufficient strict ρ cutoffs are "
        f"{_fmt(p['H256_menu_rho_above'])} and {_fmt(p['H256_cube_rho_above'])}.",
        "",
        f"The menu crossing lies in {_fmt(p['menu_crossing'])} by the H = 156 lower bound "
        f"{_fmt(p['H156_menu_lb'])}. The unrestricted crossing lies in {_fmt(p['cube_crossing'])} "
        f"by the signed MAP upper bound {_fmt(p['H26_cube_ub'])} at H = 26 and Fano lower bound "
        f"{_fmt(p['H220_cube_lb'])} at H = 220.",
        "",
        f"**Negative control** at L = 2. {neg['scope']} An independent archive can simulate "
        f"the same randomization. Archive information value is zero. Both fixed tests have risk "
        f"e = {_fmt(neg['transfer'])}. Direct optimization may improve on e.",
        "",
        f"**Cheaper reference** at L = 128, ρ = 1, M = 12. At H = 64, C = 80 its transfer risk "
        f"{_fmt(ref['transfer'])} lies below the menu lower bound {_fmt(ref['menu_lb'])}.",
        "",
        "## 2. Pre-registered primary interior comparison",
        "",
        "M = 48, L = 128, H = 64, C = 224 and ρ = 0.9. The unrestricted sensitivity includes "
        "all menu rules. Each best named interval uses the separate minima of the lower and "
        "upper endpoints, including matched_target_only exactly.",
        "",
        f"The simultaneous two-sided Hoeffding half-width over {s['family_size']} stochastic "
        f"risks is {_fmt(s['half_width'])} for N = {s['n_draws']:,} at α = {s['alpha']}. "
        "Intervals are clipped to [0, 1]. A gain requires the direct lower bound to exceed the "
        "transfer upper bound by more than 0.02. Reverse those bounds for a loss. All other "
        "comparisons are unresolved.",
        "",
    ])
    _table(lines, ["Class", "Best estimate", "Best bounds", "Transfer", "Decision"],
           ((name, r["best_named"]["estimate"], r["best_named"]["bounds"], r["transfer"], r["decision"])
            for name, r in s["primary"].items()))
    lines.extend(["ρ* uses strict crossings. The point uses the observed best named risk and P_g = 0. "
                  "The bounds cover both direct uncertainty and 0 ≤ P_g ≤ the Theorem 1C upper bound. "
                  "Decisions and paybacks use 80-digit decimal arithmetic. Published bounds round "
                  "outwards, including upper cutoffs for gain and lower cutoffs for loss. "
                  "Cutoffs outside [0, 1] remain literal. A dash indicates no point estimate or zero slope.", ""])
    _table(lines, ["Class", "ρ* point", "ρ* bounds", "Gain above", "Loss below"],
           ((name, *_thresholds(r)) for name, r in s["primary"].items()))

    lines.extend(["## 3. Full advance-access grid", "",
                  f"Theorem 1C (7) gives P_e ≤ {_fmt(errors['48'])} for M = 48 and "
                  f"P_e ≤ {_fmt(errors['12'])} for M = 12. The M = 48 width can be smaller "
                  "than floating point resolution. The table retains it separately. "
                  "Transfer uses 16 draws per group and the smaller unbiased sample variance.", ""])
    grid = s["advance_access"]
    cells = [r for r in grid if r["rho"] == 0]
    labels = {(r["M"], r["L"], r["H"], r["rho"]): r["decision"] for r in grid}
    _table(lines, ["M", "L", "ρ", "Transfer", "Width", "matched_target_only"],
           ((r["M"], r["L"], r["rho"], r["transfer"], r["transfer_width"],
             r["controls"][MATCHED]["estimate"]) for r in grid if r["H"] == 1))
    lines.extend(["### All stochastic direct risks", "",
                  "Each estimate is reused across ρ and matching capacities. The cube rules "
                  "enter only the predeclared unrestricted sensitivity.", ""])
    _table(lines, ["L", "C", "Control", "Errors", "Calls", "Estimate", "Bounds"],
           ((r["L"], r["C"], r["control"], r["errors"], r["calls"], r["estimate"], r["bounds"])
            for r in s["risks"]))
    lines.extend(["### Analytical optima and direct comparators", "",
                  "D denotes the direct infimum. Its intervals use analytical bounds only. "
                  "Simulated comparisons target the best named rule. Unsimulated cells use D_menu "
                  "and L = 2 uses the exact equivalence. Decision columns follow the ρ grid.", ""])
    headers = ["M", "L", "H", "C", "D menu", "D cube", "Basis", "Best estimate", "Best bounds"]
    _table(lines, headers,
           ((r["M"], r["L"], r["H"], r["C"], r["D_menu"], r["D_cube"], r["basis"],
             r["best_named"]["estimate"], r["best_named"]["bounds"]) for r in cells))
    _table(lines, ["M", "L", "H", "C", "ρ* point", "ρ* bounds", "Gain above", "Loss below"],
           ((r["M"], r["L"], r["H"], r["C"], *_thresholds(r)) for r in cells))
    _table(lines, ["M", "L", "H", "C", *(f"ρ = {rho}" for rho in RHOS)],
           ((r["M"], r["L"], r["H"], r["C"],
             *(labels[r["M"], r["L"], r["H"], rho] for rho in RHOS)) for r in cells))

    lines.extend(["## 4. Delayed-access economics", "", s["timing"], "",
                  "Offline capacity expires. G = D_menu(32) − R_A. Each payback interval gives "
                  "earliest and latest possible integer horizons at the illustrative price. "
                  "A nonpositive gain gives infinite payback. Infinite H uses signed limits. "
                  "A negative ceiling rules out recovery even at a zero price.", ""])
    delayed = s["delayed_access"]
    example = next(r for r in delayed if (r["M"], r["L"], r["rho"], r["H"]) == (M, K, 1, 4))
    lines.extend(["At M = 48, L = 128 and ρ = 1, one use cannot repay Δ. Four uses give "
                  f"net value in {_fmt(example['net_value'])} gap units.", ""])
    _table(lines, ["M", "L", "ρ", "G", "Weak payback", "Strict payback", "Named gap",
                   "Named weak payback", "Named strict payback"],
           ((r["M"], r["L"], r["rho"], r["G"], r["payback_weak"], r["payback_strict"],
             r["named"]["G"], r["named"]["payback_weak"], r["named"]["payback_strict"])
            for r in delayed if r["H"] == 1))
    _table(lines, ["M", "A_off", "L", "ρ", "H", "HG / A_off", "HG − 1", "Sunk HG",
                   "Named ceiling", "Named net", "Named sunk"],
           ((r["M"], r["A_off"], r["L"], r["rho"], r["H"], r["price_ceiling"], r["net_value"],
             r["sunk_net"], r["named"]["price_ceiling"], r["named"]["net_value"], r["named"]["sunk_net"])
            for r in delayed))

    lines.extend(["## 5. Independent archive MAP decoder", "", s["code_check_label"], ""])
    check = s["code_check"]
    if check is None:
        lines.extend(["Code check absent from this run.", ""])
    else:
        _table(lines, ["M", "Draws", "Errors"],
               ((r["M"], check["n_draws"], r["errors"]) for r in check["results"]))
    lines.extend(["## 6. Deterministic exact rational Lemma 4 check", "",
                  "Winners maximize the exact normalized moment score over all five depths. "
                  "These are finite-depth calculations for the true column.", ""])
    _table(lines, ["Winning depth", "B = 64", "B = 128", "B = 256"],
           ((law, *(r["r"] for r in s["lemma4"] if r["winner"] and r["law"] == law))
            for law in ("Gaussian", "Laplace")))
    _table(lines, ["Law", "Budget", "Depth", "Rational", "Score", "Winner"],
           ((r["law"], r["B"], r["r"], r["rational"], r["score"], "yes" if r["winner"] else "")
            for r in s["lemma4"]))
    return "\n".join(lines)
