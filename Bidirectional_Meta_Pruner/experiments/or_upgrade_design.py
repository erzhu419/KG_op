"""Shared formal and micro schedules and budget rules without solver imports."""

import math

GRAPHS = ("canad_r02.1", "sndlib_abilene", "sndlib_polska", "canad_r05.5",
          "canad_r07.5", "sndlib_pdh", "sndlib_geant", "sndlib_france",
          "canad_r08.9", "siouxfalls_hop_scaled")
SCIP_GRAPHS = ("canad_r05.5", "sndlib_geant", "sndlib_france", "canad_r08.9")
STAGES = ("stage1-train", "stage1-fit", "stage2-cal", "stage2-seal",
          "stage3-target-highs", "stage4-target-scip", "aggregate")
BUDGET_SEC = 28 * 3600
SHUTDOWN_MARGIN_SEC = 10
LAUNCH_BOOKKEEPING_SLACK_SEC = 5
SUPERVISOR_SLACK_SEC = SHUTDOWN_MARGIN_SEC + LAUNCH_BOOKKEEPING_SLACK_SEC
MIN_CAP_SEC = SUPERVISOR_SLACK_SEC + 1
WORKER_CAP_LADDER = (96, 64, 48, 32, 24, 16, 12, 8, 4, 2, 1)


def stage_counts(n_target=48):
    if n_target not in (32, 48):
        raise ValueError("target gate closed")
    return dict(zip(STAGES, (600, 10, 750, 10, 10 * n_target, 4 * n_target, 1)))


def target_workers(n_target, width):
    if type(width) is not int or width not in WORKER_CAP_LADDER:
        raise ValueError("invalid worker cap")
    counts = stage_counts(n_target)
    return {s: min(width, counts[s]) for s in STAGES[4:]}


def downstream_reserve_sec(stage, n_target, max_workers):
    """Hold the full per-worker floor even for later pools that might shrink."""
    if stage not in STAGES[4:]:
        return 0
    if (not isinstance(max_workers, dict)
            or any(type(w) is not int for w in max_workers.values())
            or max_workers != target_workers(n_target, max_workers.get(STAGES[4]))):
        raise ValueError("invalid sealed target worker caps")
    return MIN_CAP_SEC * sum(
        max_workers[s] for s in STAGES[STAGES.index(stage) + 1:])


def worker_cap_sec(spent_sec, total, size, workers, *, reserve_sec=0, pool_workers=None):
    """Fixed whole seconds. Even an uneven gated shard gets the same time per core."""
    if not (0 <= spent_sec < BUDGET_SEC and 1 <= workers <= size <= total and reserve_sec >= 0):
        raise ValueError("budget or shard outside protocol")
    remaining = BUDGET_SEC - math.ceil(spent_sec) - reserve_sec
    if pool_workers is None:
        cap = remaining * size // (total * workers)
    elif workers <= pool_workers <= total:
        cap = remaining // pool_workers
    else:
        raise ValueError("invalid worker pool")
    if cap < MIN_CAP_SEC:
        raise ValueError("insufficient worker-seconds for safe admission")
    return cap


def stage_items(stage, n_target=48, *, micro=False):
    gs = GRAPHS[:1] if micro else GRAPHS
    if stage == "aggregate":
        return [("all", 0)]
    if stage not in STAGES:
        raise ValueError("unknown stage")
    if stage == "stage4-target-scip" and not micro:
        gs = SCIP_GRAPHS
    counts = {}
    for g in gs:
        if stage == "stage1-train":
            counts[g] = 12 if micro else 60
        elif stage == "stage2-cal":
            counts[g] = 6 if micro else (99 if g in SCIP_GRAPHS else 59)
        elif stage.startswith(("stage3", "stage4")):
            counts[g] = n_target
        else:
            counts[g] = 1
    # Round robin by graph, including the hard pair in every complete round.
    return [(g, i) for i in range(max(counts.values())) for g in gs if i < counts[g]]
