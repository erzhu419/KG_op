"""Outward bounds for logarithms of positive, exact rational inputs."""

from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, Context
from fractions import Fraction
from math import ceil, inf, nextafter

from shared_rule_simopt.contracts.rule_contract import Number, exact_number


def log_interval(value: Number, precision: int = 64) -> tuple[Fraction, Fraction]:
    """Enclose ln(value) and preserve the endpoints for exact subsequent algebra."""
    value = exact_number(value)
    if value <= 0:
        raise ValueError("A logarithm requires a positive argument")

    def endpoint(rounding: str) -> Fraction:
        ctx = Context(prec=precision, rounding=rounding, Emin=MIN_EMIN, Emax=MAX_EMAX)
        x = ctx.divide(value.numerator, value.denominator)
        if x == 1:
            return Fraction(0)
        # ln always rounds to nearest, even in a directed context. Monotonicity
        # and the adjacent decimal on the requested side enclose the true log.
        nearest = ctx.ln(x)
        return Fraction(ctx.next_minus(nearest) if rounding == ROUND_FLOOR
                        else ctx.next_plus(nearest))

    return endpoint(ROUND_FLOOR), endpoint(ROUND_CEILING)


def ceil_scaled_log(argument: Number, scale: Number) -> int:
    """Resolve the integer ceiling of scale * ln(argument) from both sides."""
    scale = exact_number(scale)
    precision = 64
    while True:
        lower, upper = log_interval(argument, precision)
        count = ceil(scale * upper)
        if ceil(scale * lower) == count:
            return count
        # ln(1) is handled exactly. For any other positive rational the
        # logarithm is irrational, so a nonzero rational scale cannot give a tie.
        precision *= 2


def upper_float(value: Number) -> float:
    """Round a nonnegative bound up even when the nearest float rounds down."""
    value = exact_number(value)
    try:
        rounded = float(value)
    except OverflowError:
        return inf
    return nextafter(rounded, inf) if rounded < value else rounded
