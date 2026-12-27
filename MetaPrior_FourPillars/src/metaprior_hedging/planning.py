"""Cost the fixed-origin experiment in policy paths, CPU seconds and bytes."""
from __future__ import annotations

from time import perf_counter, process_time

import numpy as np
from scipy.stats import nct, t
from scipy.optimize import brentq

from . import data_custodian as data
from .adapter import sampled_paths
from .menu_and_features import build_menu
from .simulator import simulate_batch
from .whitebox_controls import empirical_cvar


BUDGETS = (128, 256)
ARCHIVE = 24 * 256
TRUTH_ROWS = 4096
DEV_ORIGINS = 28
# Paid direct variants at every horizon. Persistent is specific to H0.
DIRECT = ("saa", "proxy", "neighbor", "gp", "cold", "zero_screen",
          "mean_scale-25", "mean_scale-50", "es-25", "es-50")
HORIZONS = (1, 4, 16, 64, 256, np.inf)
H0 = 4
# Fixed-call primary and rivals over the horizon curve, plus one common nominal.
MAX_OUTPUTS = 1 + len(BUDGETS) * (1 + len(HORIZONS) * len(DIRECT) + 1)


def source_canary(panel, origin, baskets, reference):
    """Section 6.2. Each trial includes window, menu, sampling, scoring and choice."""
    if origin.split != "source":
        raise PermissionError("Clock calibration is source-only")
    times = {}
    for budget in BUDGETS:
        wall, cpu = [], []
        for trial in range(220):
            start, tick = perf_counter(), process_time()
            past = data.history(panel, origin)
            menu = build_menu(past, reference)
            ids = np.argsort(menu.proxy_scores, kind="stable")[:budget // 16]
            paths = sampled_paths(past, origin.origin_id, f"g0-clock-{budget}-{trial}", range(16))
            out = simulate_batch(menu.policies[ids], paths, baskets, initial_rf=past[-1, -1])
            winner = int(ids[np.argmin(empirical_cvar(out["loss_bp"]))])
            if trial >= 20:
                cpu.append(process_time() - tick)
                wall.append(perf_counter() - start)
        times[str(budget)] = dict(
            final_trial_winner=winner, warmups=20, trials=len(wall), cap_seconds=float(np.quantile(wall, .95)),
            mean_cpu_seconds=float(np.mean(cpu)), calls_charged=220 * budget,
        )
    return times


def minimum_detectable_gain(replays, replay_sd_bp, margin_bp=6.25):
    """80% marginal power at one-sided .025 under a normal replay model."""
    critical = t.ppf(.975, replays - 1)
    shift = brentq(lambda x: nct.sf(critical, replays - 1, x) - .80, 0., 20.)
    return float(margin_bp + shift * replay_sd_bp / np.sqrt(replays))


def resource_plan(kernel_rate, truth_rate, unique_decisions=20):
    """Exact counts for a declared fixed-call matrix, with timing projections.

    Every direct entrant spends its maximum over the full horizon curve.
    Nominal is free. The primary decisions are reused. Retain
    one float64 loss per path. Separately price a single primary deployment.
    """
    if kernel_rate <= 0 or truth_rate <= 0 or unique_decisions < 1:
        raise ValueError("Expected positive throughputs and decision count")
    online = sum(BUDGETS)
    caps = {str(h): [b + int(ARCHIVE // h) for b in BUDGETS] for h in HORIZONS}
    per_direct = sum(map(sum, caps.values()))
    persistent = sum(caps[str(H0)])
    report = dict(
        direct_methods=DIRECT, unique_outputs_per_origin=unique_decisions,
        scope=("Fixed-call G1 and horizon curve at 128 and 256, persistent at H=4, one primary "
               "archive. Assumes full direct caps. Truth panels shared within replay. "
               "Kernel only for archive/online, sampling included for truth pairs. Excludes "
               "fitting, timed variants, extra archives, G2/G3, metadata and I/O."),
        truth_rows_per_decision=2 * TRUTH_ROWS, archive_paths_per_replay=ARCHIVE,
        development_origins=DEV_ORIGINS, primary_online_per_origin=online,
        direct_online_per_entrant_per_origin=per_direct,
        persistent_online_per_origin=persistent,
        kernel_paths_per_cpu_second=kernel_rate,
        paired_truth_paths_per_cpu_second=truth_rate,
        deployment={"archive": ARCHIVE, "online_per_use": BUDGETS,
                    "advance_direct_per_use": caps[str(H0)], "direct_by_horizon": caps},
    )
    for replays in (16, 80):
        archive = replays * ARCHIVE
        n = replays * DEV_ORIGINS
        primary = n * online
        direct = n * (per_direct * len(DIRECT) + persistent)
        truth_per_output = n * 2 * TRUTH_ROWS
        truth = truth_per_output * unique_decisions
        total = archive + primary + direct + truth
        report[str(replays)] = dict(
            archive_calls=archive, primary_calls=primary, direct_calls=direct,
            truth_calls_per_unique_output=truth_per_output, truth_calls=truth,
            total_calls=total, loss_storage_bytes=total * 8,
            truth_storage_bytes=truth * 8,
            estimated_cpu_hours=((archive + primary + direct) / kernel_rate
                                 + truth / truth_rate) / 3600,
        )
    return report
