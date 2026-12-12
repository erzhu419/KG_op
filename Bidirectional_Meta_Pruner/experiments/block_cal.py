"""Independent whole-record and partial calibration in one interleaved worker.

A probe changes only the issuing arm. Unresolved evidence advances the
algorithmic lower endpoint without establishing an exclusion. The grid arm
takes the shared initial witness directly. Replay never calls a solver.
"""
from hashlib import sha256
import math
from time import perf_counter

if __package__:
    from . import prospective_cal as old
else:
    import prospective_cal as old

ORDER_SEED = 45200000
WHOLE_FIRST = frozenset(sorted(range(8), key=lambda b: sha256(
    f"{ORDER_SEED}:{b}".encode()).digest())[:4])
ACTIVE = ("whole", "partial")
ARMS = (*ACTIVE, "grid")
LIMIT = 4940
K = old.RANK - 1


def _inputs(b, rows):
    if __package__:
        from . import block_data
    else:
        import block_data
    old._check(type(b) is int and 0 <= b < 8 and len(rows) == old.N, "Calibration roster")
    for i, row in enumerate(rows):
        block_data.validate_ref(b, i, row)
    return old._digest(rows)


def _prepare():
    if __package__:
        from . import block_data, block_primal
    else:
        import block_data, block_primal
    from src.stalactite import mcnf_localization as loc
    old._check(loc.OPTSET_GAMMA_GRID == old.GRID[:-1] + (math.inf,)
               and loc.EPS_FP == 1e-9 and loc.PROB_CLAMP == .001, "Grid changed")
    return block_data.instance, block_primal.probe, loc


def _audit(row, mid, p):
    """Check the actual fixing rule and the compact primal certificate."""
    a = p["audit"]
    solver = p["solver_probe_status"]
    old._check(solver in ("found", "unresolved", "proven_excluded")
               and a["valid"] is (p["raw_status"] == "found")
               and isinstance(a["reason"], str) and a["reason"]
               and (a["reason"] == "ok") == a["valid"]
               and (p["l_best"] is None or old._number(p["l_best"]))
               and all(a[k] is None or old._number(a[k]) for k in
                       ("cost", "solver_u", "max_violation", "integrality_error", "min_flow")),
               "Primal audit")
    if p["overdue"]:
        old._check(a["reason"] == "overdue" and p["l_best"] is None, "Late evidence")
    if not a["valid"]:
        excluded = not p["overdue"] and solver == "proven_excluded"
        old._check(p["u_best"] is None and
                   p["raw_status"] == ("proven_excluded" if excluded else "unresolved"),
                   "Rejected probe evidence")
    # Match the vector logarithm used by the actual export at a grid boundary.
    import numpy as np
    q = np.clip(np.asarray(row["p"], dtype=np.float64).ravel(), .001, 1.-.001)
    selected = np.abs(np.log(q/(1.-q))) >= old.GRID[mid] - 1e-9
    fixed = {i: "1" if q[i] >= .5 else "0" for i in np.flatnonzero(selected)}
    old._check(p["n_fix"] == len(fixed), "Probe mask")
    if a["valid"]:
        y = a["y"]
        old._check(not p["overdue"] and old._seconds(a["max_violation"])
                   and old._seconds(a["raw_violation"]) and old._seconds(a["repaired_violation"])
                   and max(a["raw_violation"], a["repaired_violation"]) == a["max_violation"] <= 1e-6
                   and old._number(a["cost"])
                   and old._seconds(a["integrality_error"]) and a["integrality_error"] <= 1e-6
                   and old._number(a["min_flow"]) and a["min_flow"] >= -a["max_violation"]
                   and a["cost"] == p["u_best"] and 0 < a["cost"] <= 1.01*row["l_ref"]
                   and isinstance(y, str) and len(y) == old.ARCS and set(y) <= {"0", "1"}
                   and all(y[i] == bit for i, bit in fixed.items()), "Invalid accepted witness")


class _Stream:
    def __init__(self, name, rows):
        self.name = name
        self.lo = [0 if r["ref_valid"] else old.FULL for r in rows]
        self.hi = [r["idx_wit"] for r in rows]
        self.depth = [0]*old.N
        self.trace = []
        self.instances = {}
        self.upper = sorted(self.hi)[K]
        self.done = sorted(self.lo)[K] == self.upper
        if name == "whole":
            self.order = sorted(range(old.N), key=lambda j: (-self.hi[j], j))

    def choose(self):
        if self.name == "whole":
            # The same record stays first until its entire bisection finishes.
            return next(j for j in self.order if self.lo[j] < self.hi[j])
        eligible = (j for j in range(old.N) if self.lo[j] < self.upper <= self.hi[j])
        return min(eligible, key=lambda j: (self.depth[j]+1, -self.hi[j], j))

    def consume(self, row, j, mid, p):
        old._check(self.depth[j] < 4 and type(p["i"]) is int
                   and type(p["grid_idx"]) is int, "Invalid probe index")
        _audit(row, mid, p)
        self.lo[j], self.hi[j] = old._advance(row, self.lo[j], self.hi[j], p)
        self.depth[j] += 1
        self.trace.append(p)
        if self.name == "partial" or self.lo[j] == self.hi[j]:
            self.upper = sorted(self.hi)[K]
            self.done = sorted(self.lo)[K] == self.upper

    def result(self):
        return dict(idx=self.upper, lo=self.lo, hi=self.hi, depth=self.depth, trace=self.trace,
                    setup_sec=self.setup, wall_sec=math.fsum(
                        [self.setup] + [p["step_sec"] for p in self.trace]))


def _execute(b, rows, reference, saved=None):
    live = saved is None
    if live:
        instance, probe, loc = _prepare()
    streams = {}
    for name in ARMS:
        start = perf_counter() if live else None
        s = streams[name] = _Stream(name, rows)
        if name == "grid":
            s.setup = 0.
        else:
            s.setup = perf_counter()-start if live else saved["arms"][name]["setup_sec"]
        old._check(old._seconds(s.setup) and s.setup <= LIMIT, "Arm setup clock")
    pair = ACTIVE if b in WHOLE_FIRST else ACTIVE[::-1]
    first = pair[0]
    order = []
    while not all(streams[name].done for name in ACTIVE):
        for name in pair:
            s = streams[name]
            if s.done:
                continue
            start = perf_counter() if live else None
            j = s.choose()
            mid = (s.lo[j]+s.hi[j]-1)//2
            if live:
                if j not in s.instances:
                    s.instances[j] = instance(b, j)
                p = probe(s.instances[j], rows[j], mid, loc)
                p.update(arm=name, turn=len(order))
            else:
                trace = saved["arms"][name]["trace"]
                old._check(len(trace) > len(s.trace), "Missing probe")
                p = trace[len(s.trace)]
                old._check(p["arm"] == name and type(p["turn"]) is int
                           and p["turn"] == len(order), "Interleaving changed")
            s.consume(rows[j], j, mid, p)
            order.append(name)
            if live:
                p["step_sec"] = perf_counter()-start
            old._check(old._seconds(p["step_sec"])
                       and p["step_sec"]+1e-8 >= p["wall_sec"], "Step clock")

        pair = pair[::-1]
    arms = {name: s.result() for name, s in streams.items()}
    old._check(math.fsum(arms[name]["wall_sec"] for name in ACTIVE) <= LIMIT,
               "Interleaved pair exceeded reservation")
    return dict(block=b, reference_sha256=reference, order_seed=ORDER_SEED, first=first,
                order=order, arms=arms, indices={name: a["idx"] for name, a in arms.items()})


def run(b, rows):
    """One scheduled worker for one block. Reconstruct each arm's instances independently."""
    return _execute(b, rows, _inputs(b, rows))


def finalize(b, rows, record):
    """Replay every recorded request in order and bind the full trace to this block."""
    old._check(isinstance(record, dict), "Missing calibration record")
    reference = _inputs(b, rows)
    expected = _execute(b, rows, reference, saved=record)
    digest = old._digest(record)
    old._check(old._digest(expected) == digest, "Changed calibration record")
    arms = expected["arms"]
    return dict(block=b, indices=expected["indices"], reference_sha256=reference,
                calibration_sha256=digest, k=old.RANK, n_cal=old.N,
                policy_wall_sec={name: a["wall_sec"] for name, a in arms.items()},
                probe_counts={name: len(a["trace"]) for name, a in arms.items()})
