"""Sixty daily closes of a non-saleable long book plus synthetic short swaps.

Money, order amounts and turnover are in initial NAV units. The entry book is
one, and the .15 cash reserve has a matching fixed principal liability. Finance
interest is debited from cash daily. Entry uses proportional targets if gross
must shrink to .50, or shares the extra gross in proportion to unused caps.
Thereafter, the *targets* are fractions of current positive net wealth. Actual
notionals drift with basket prices. Each basket is a daily equal-weight index.

Only close prices are observed. Signals at t fix signed dollar orders for close
t+1, after marking, carry and mandatory maintenance there. A deficiency cancels
pending orders permanently. Otherwise the only execution adjustment prevents
over-covering a short. On first drawdown crossing, full resets to a scaled .40
target supersede all band signals. Subsequent band checks use the new target.
Day 60 fills any surviving day-59 orders before unwinding, with no new signals.
The cost multiplier affects order fees. Forced slippage is a separate .005.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import hashlib
import math
import operator
import os
from pathlib import Path
import platform
import struct
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np


_METRICS = ("loss_bp", "max_drawdown_bp", "turnover", "margin_breach",
            "voluntary_stop", "band_breach", "mandate_shortfall",
            "terminal_wealth", "fees", "bankrupt")
_FLAGS = ("-std=c99", "-O3", "-shared", "-fPIC", "-ffp-contract=off",
          "-fexcess-precision=standard")


@lru_cache(maxsize=1)
def _kernel():
    """Compile once per source/flags/platform. Concurrent shard starts are safe."""
    source = Path(__file__).with_name("hedge.c")
    digest = hashlib.sha256(source.read_bytes())
    digest.update(repr((_FLAGS, platform.machine())).encode())
    cache = Path(tempfile.gettempdir()) / f"metaprior-hedging-{os.getuid()}"
    cache.mkdir(mode=0o700, exist_ok=True)
    stat = cache.lstat()
    if cache.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise PermissionError(f"expected a user-private kernel cache at {cache}")
    library = cache / f"{digest.hexdigest()}.so"
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=cache) as scratch:
            target = Path(scratch) / "hedge.so"
            subprocess.run(["gcc", *_FLAGS, str(source), "-o", str(target), "-lm"],
                           check=True)
            os.replace(target, library)

    kernel = ct.CDLL(str(library)).simulate
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    integer = np.ctypeslib.ndpointer(dtype=np.intc, flags=("C_CONTIGUOUS", "ALIGNED"))
    signature = np.ctypeslib.ndpointer(dtype=np.uint64, flags=("C_CONTIGUOUS", "ALIGNED"))
    kernel.argtypes = [ct.c_size_t, ct.c_size_t, real, real, integer, integer, real,
                       ct.c_double, ct.c_double, ct.c_int, ct.c_int, ct.c_int, real, signature,
                       ct.c_uint64]
    kernel.restype = ct.c_size_t
    return kernel


def _inputs(policies, paths, baskets, initial_rf, maint_frac, cost_multiplier):
    p = np.require(policies, dtype=np.float64, requirements=["C", "A"])
    rows = np.require(paths, dtype=np.float64, requirements=["C", "A"])
    if p.ndim != 2 or p.shape[1] != 37 or rows.ndim != 3 or rows.shape[1:] != (60, 55):
        raise ValueError("expected policies (k, 37) and joint daily paths (n, 60, 55)")
    members = tuple(tuple(operator.index(i) for i in group) for group in baskets)
    indices = [i for group in members for i in group]
    if len(members) != 12 or not all(members) or sorted(indices) != list(range(49)):
        raise ValueError("12 nonempty baskets must partition industry indices 0..48")
    gross = p[:, :12].sum(axis=1)
    if (not np.isfinite(p).all() or (gross < .40 - 1e-12).any()
            or (gross > .60 + 1e-12).any()):
        raise ValueError("target gross outside [.40, .60] or nonfinite policy")
    for values, lo, hi in ((p[:, :12], 0, .10), (p[:, 12:24], .0025, .0200),
                           (p[:, 24:36], .25, 1.0), (p[:, 36], .05, .20)):
        if (values < lo).any() or (values > hi).any():
            raise ValueError(f"policy control outside [{lo}, {hi}]")
    rf = np.require(np.broadcast_to(initial_rf, (len(rows),)),
                    dtype=np.float64, requirements=["C", "A"])
    if (not np.isfinite(rows).all() or not np.isfinite(rf).all()
            or (rows[:, :, :49] < -1).any() or (rows[:, :, 54] < -1).any()
            or (rf < -1).any()):
        raise ValueError("invalid return or lagged RF")
    if not all(math.isfinite(x) and x >= 0 for x in (maint_frac, cost_multiplier)):
        raise ValueError("maintenance and cost parameters must be finite and nonnegative")
    return p, rows, members, rf


def simulate_batch(policies, paths, baskets, *, initial_rf, maint_frac=.20,
                   cost_multiplier=1.0, liquidation=True, bands=True, stops=True,
                   deadline_ns=None):
    """Return (policies, scenarios) arrays. Supply day-one lagged RF per path
    or as one scalar. Subsequent closes use the preceding path row's RF.
    The liquidation switch disables only mandatory margin closeout.
    Nonpositive wealth and the final unwind always close remaining positions.
    """
    start = perf_counter_ns()
    completed = 0
    try:
        p, rows, members, rf = _inputs(policies, paths, baskets, initial_rf,
                                       maint_frac, cost_multiplier)
        indices = np.array([i for group in members for i in group], dtype=np.intc)
        sizes = np.array([len(group) for group in members], dtype=np.intc)
        n, k = len(rows), len(p)
        out = np.empty((n, k, len(_METRICS)), dtype=np.float64)
        hashes = np.empty((n, k), dtype=np.uint64)
        if deadline_ns is not None and perf_counter_ns() >= deadline_ns:
            raise TimeoutError("hedging dispatch deadline")
        completed = _kernel()(k, n, p, rows, indices, sizes, rf, maint_frac, cost_multiplier,
                              bool(liquidation), bool(bands), bool(stops), out, hashes,
                              0 if deadline_ns is None else deadline_ns)
        if completed != n * k or (deadline_ns is not None and perf_counter_ns() >= deadline_ns):
            raise TimeoutError("hedging path deadline")
        if not np.isfinite(out).all():
            raise FloatingPointError("nonfinite hedging result")
        result = {name: out[:, :, j].T for j, name in enumerate(_METRICS)}
        result["fingerprint"] = hashes.T
        return result
    except Exception as exc:
        exc.completed_calls = completed
        exc.wall_seconds = (perf_counter_ns() - start) * 1e-9
        raise


def _sum(values):
    # Explicit left-to-right accumulation, including on Python >= 3.12.
    total = 0.0
    for value in values:
        total += value
    return total


def simulate_reference(policy, path, baskets, *, initial_rf, maint_frac=.20,
                       cost_multiplier=1.0, liquidation=True, bands=True, stops=True):
    """Independent scalar implementation with an audit trail and a P&L ledger.

    The ledger reconstructs wealth from changes in the long book, cash interest,
    financing, swap and borrow flows and fees, without carrying collateral.
    """
    policies, paths, members, rf = _inputs([policy], [path], baskets, initial_rf,
                                           maint_frac, cost_multiplier)
    p = policies[0].tolist()
    targets, widths, resets, threshold = p[:12], p[12:24], p[24:36], p[36]
    turnover = fees = 0.0
    fingerprint = 14695981039346656037
    spread = .005 / 252
    debt = .15
    lag = float(rf[0])
    trace = []

    def record(day, reason, amounts):
        nonlocal turnover, fees, fingerprint
        for j, amount in enumerate(amounts):
            if amount == 0.0:
                continue
            size = abs(amount)
            turnover += size
            fees += float(cost_multiplier) * (.00001 + .0005 * size + .001 * size * size)
            if reason == 2:
                fees += .005 * size
            bits, = struct.unpack("=Q", struct.pack("=d", amount))
            for word in ((day * 5 + reason) * 12 + j, bits):
                fingerprint = ((fingerprint ^ word) * 1099511628211) & ((1 << 64) - 1)

    total = _sum(targets)
    held = [x * (.50 / total) if total >= .50
            else x + (.50 - total) * (.10 - x) / (1.20 - total) for x in targets]
    record(0, 0, held)
    cash = debt - fees
    wealth = 1.0 + cash - debt
    if wealth <= 0:
        record(0, 3, [-x for x in held])
        wealth = 1.0 - fees
    peak, max_dd = 1.0, 1.0 - wealth
    book = ledger = 1.0
    ledger_error = abs(wealth - (ledger - fees))
    entry_fees = fees
    long_positions = [1.0] * 49
    margin = stopped = breached = False
    shortfall = 0.0
    pending = [0.0] * 12
    for day, row in enumerate(paths[0].tolist(), 1):
        if wealth <= 0:
            break
        previous_book, previous_cash, previous_fees = book, cash, fees
        long_positions = [v * (1 + r) for v, r in zip(long_positions, row)]
        book = _sum(long_positions) / 49
        returns = [_sum(row[i] for i in group) / len(group) for group in members]
        payout = _sum(x * r for x, r in zip(held, returns))
        old_gross = _sum(held)
        held = [x * (1 + r) for x, r in zip(held, returns)]
        gross = _sum(held)
        carry = cash * lag + old_gross * (lag - spread) - debt * (lag + spread)
        cash += carry - payout
        margin_now = not margin and liquidation and gross > 0 and cash < maint_frac * gross
        executed = [0.0] * 12
        if margin_now:
            margin = True
            record(day, 2, [-x for x in held])
            held = [0.0] * 12
        elif not margin and book + cash - debt > 0:
            executed = [max(a, -x) for a, x in zip(pending, held)]
            record(day, 1, executed)
            held = [x + a for x, a in zip(held, executed)]
        cash -= fees - previous_fees
        gross = _sum(held)
        wealth = book + cash - debt
        peak = max(peak, wealth)
        dd = 1.0 - wealth / peak
        max_dd = max(max_dd, dd)
        shortfall += max(0.0, .40 * wealth - gross)
        pending = [0.0] * 12
        stop_now = band_now = False
        if wealth <= 0 or day == 60:
            paid = fees
            record(day, 3 if wealth <= 0 else 4, [-x for x in held])
            held = [0.0] * 12
            cash -= fees - paid
            wealth = book + cash - debt
            dd = 1.0 - wealth / peak
            max_dd = max(max_dd, dd)
        elif not margin:
            stop_now = stops and not stopped and dd >= threshold
            stopped |= stop_now
            scale = .40 / total if stopped else 1.0
            for j, target in enumerate(targets):
                drift = target * scale * wealth - held[j]
                if stop_now:
                    pending[j] = drift
                elif bands and abs(drift) > widths[j] * wealth:
                    band_now = breached = True
                    pending[j] = drift * resets[j]

        ledger += math.fsum((book - previous_book, previous_cash * lag,
                             old_gross * lag, -payout, -old_gross * spread,
                             -debt * lag, -debt * spread))
        error = abs(wealth - (ledger - fees))
        ledger_error = max(ledger_error, error)
        trace.append(dict(day=day, book=book, gross=_sum(held), collateral=cash,
                          wealth=wealth, drawdown=dd, fees=fees - previous_fees,
                          rf=lag, carry=carry, swap_payout=payout, ledger_error=error,
                          margin_breach=margin_now, voluntary_stop=stop_now,
                          band_breach=band_now, signals=tuple(pending),
                          executed=tuple(executed)))
        lag = row[54]

    return dict(loss_bp=(1.0 - wealth) * 10000.0, max_drawdown_bp=max_dd * 10000.0,
                turnover=turnover, margin_breach=margin, voluntary_stop=stopped,
                band_breach=breached, mandate_shortfall=shortfall / max(1, len(trace)),
                terminal_wealth=wealth, fees=fees, bankrupt=wealth <= 0,
                fingerprint=fingerprint, ledger_error=ledger_error,
                entry_fees=entry_fees, trace=trace)
