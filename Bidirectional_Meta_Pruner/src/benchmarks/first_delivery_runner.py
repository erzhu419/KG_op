"""Verified first delivery, causal monitoring and in-training acquisition trials.

Only evidence on the supplied binary64 scale is compared exactly. Solver dual
validity is an assumption. No solver status or reference enters online decisions.
"""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
import math
import time

import numpy as np

from . import solver_backends as sb
from .optionc_loose_lp_families import mcnf_context_vector
from src.stalactite import or_upgrade as upgrade
from src.stalactite.or_upgrade import (
    OPTSET_GAMMA_GRID, _round_unit_up as _fraction_to_float_up, witness_grid_index_unconditional,
)

BOUND_SOURCES = {
    "full_domain": ("initial_full_lp", "native_full_dual"),
    "restricted_domain": ("native_restricted_dual",),
}


def valid_pair(u, lower):
    return upgrade._valid_bounds(u, lower)


def certified(u, lower, *, restricted=False, bound_scope="full_domain"):
    expected = "restricted_domain" if restricted else "full_domain"
    return bound_scope == expected and sb.delivery_gap_ok(u, lower, restricted)


def _fraction_to_float_down(exact: Fraction) -> float:
    """Largest binary64 value no greater than the exact unit loss."""
    exact = upgrade._exact_fraction(exact)
    if not 0 <= exact <= 1:
        raise ValueError("expected a unit loss")
    value = float(exact)
    return math.nextafter(value, -math.inf) if Fraction(value) > exact else value


def _severity(u, lower, upper, valid, *, issued=True):
    """Bracket excess over 2% and upper/lower clipped loss at d=102/101."""
    if not issued:
        return {"severity": [0., 0.], "loss": [0., 0.]}
    if not valid or not valid_pair(u, lower):
        return {"severity": [0., None], "loss": [0., 1.]}
    u = upgrade._exact_fraction(u)
    excess = [max(Fraction(0), u / upgrade._exact_fraction(z) - Fraction(102, 100))
              for z in (upper, lower)]
    losses = [min(Fraction(1), e * Fraction(1010, 102)) for e in excess]
    return {"severity": list(map(float, excess)),
            "loss": [_fraction_to_float_down(losses[0]), _fraction_to_float_up(losses[1])],
            "loss_exact": list(map(str, losses)), "severity_exact": list(map(str, excess))}


def grade_run(run, reference):
    """Offline only. Late terminal evidence never changes the first-service grade."""
    receipt = run["first_delivery"]
    l_ref, u_ref = reference["l_ref"], reference["u_ref"]
    if "instance_sha256" in reference and reference["instance_sha256"] != receipt["instance_sha256"]:
        raise ValueError("grading reference belongs to another instance")
    valid = reference["ref_valid"] and valid_pair(u_ref, l_ref)
    issued = receipt["issued"]
    u = receipt["u_verified"] if issued else None
    grade = "UNCERTIFIED"
    consistent = valid
    if issued:
        scope = receipt["bound_scope"]
        restricted = scope == "restricted_domain"
        lower = receipt["l_verified"]
        reason = receipt["cert_type"]
        stat = reason == "conformal_early_stop"
        deterministic = "deterministic_restricted" if restricted else "deterministic_global"
        if not (receipt["primal_verified"] and 0 <= receipt["issue_time_sec"] <= 30
                and receipt["l_source"] in BOUND_SOURCES.get(scope, ()) and valid_pair(u, lower)
                and (receipt["l_source"] != "initial_full_lp" or lower == receipt.get("initial_full_lp_bound"))
                and ((reason == deterministic and certified(
                    u, lower, restricted=restricted, bound_scope=scope))
                    or (stat and scope == "full_domain"
                        and cs_warm_should_stop(u, lower, receipt["pred_gap_at_issue"],
                                                run["kappa"]) == reason))):
            raise ValueError("inconsistent first-delivery evidence")
        # A restricted dual bounds a different optimum. Only a full-domain
        # dual must also be consistent with the independent primal witness.
        consistent = (valid and valid_pair(u, l_ref)
                      and (restricted or valid_pair(u_ref, lower)))
        grade = "AMBIGUOUS"
        if consistent:
            if certified(u, l_ref):
                grade = "GOOD"
            elif 100 * upgrade._exact_fraction(u) > 102 * upgrade._exact_fraction(u_ref):
                grade = "BAD"
    first = _severity(u, l_ref, u_ref, consistent, issued=issued)
    terminal_u = run.get("terminal_verified_u")
    terminal_verified = valid_pair(terminal_u, terminal_u)
    terminal = _severity(terminal_u, l_ref, u_ref, valid and terminal_verified)
    return dict(grade=grade, service_sec=receipt["issue_time_sec"] if grade == "GOOD" else 30.,
                first=first, terminal=terminal, terminal_verified=terminal_verified,
                terminal_loss_bracket=terminal["loss"], expected_delivery_loss=first["loss"][1])


def cs_warm_should_stop(u, lower, g_hat, kappa, *, bound_scope="full_domain"):
    if bound_scope != "full_domain" or not valid_pair(u, lower):
        return None
    if certified(u, lower):
        return "deterministic_gap"
    if g_hat is not None and math.isfinite(g_hat) and 0 <= g_hat < kappa:
        return "conformal_early_stop"
    return None


def compute_safe_cs_warm_score(ticks, l_ref, u_ref, *, limit=30.):
    """Include the discovery tick. A provably empty unsafe prefix scores +inf."""
    return upgrade.compute_safe_cs_warm_score(ticks, l_ref, u_ref, time_limit_sec=limit)


def cs_threshold(scores):
    rank = (len(scores) + 1) // 20
    if any(not 0 <= x <= math.inf for x in scores):
        raise ValueError("invalid calibration score")
    return sorted(scores)[rank - 1] if rank else 0.


class CSWarmFixed:
    """Event-time adapter for the sealed Clarke–Stellato LSTM.

    Each prediction uses the current verified prefix only. The last 20 rows
    suffice for the baseline's longest trailing window at its default dt.
    """

    def __init__(self, model, z_lp, kappa=0., *, calibrating=False, origin_mono=None):
        self.model, self.z_lp = model, z_lp
        self.origin_mono = origin_mono
        self.kappa = 0. if calibrating else kappa
        self.ticks = []
        self.state = None

    def __call__(self, elapsed, u, lower, nodes):
        if self.origin_mono is None:
            self.origin_mono = time.monotonic() - elapsed
        import torch
        from src.baselines.conformal_early_stopping import build_clarke_stellato_covariates

        tick = dict(elapsed=elapsed, u_best=u, l_best=lower, nodes=nodes,
                    bound_scope="full_domain", g_hat=None)
        self.ticks.append(tick)
        prefix = self.ticks[-round(5 / self.model.dt):]
        xs, gaps = build_clarke_stellato_covariates(
            *(np.array([r[k] for r in prefix]) for k in ("elapsed", "u_best", "l_best", "nodes")),
            self.z_lp, dt=self.model.dt)
        z = ((xs[-1] - self.model.feat_mu) / self.model.feat_sd).astype(np.float32)
        with torch.inference_mode():
            raw, self.state = self.model.net(torch.from_numpy(z[None, None]), self.state)
            if valid_pair(u, lower):
                tick["g_hat"] = float(gaps[-1] * torch.sigmoid(raw).item())
        reason = cs_warm_should_stop(u, lower, tick["g_hat"], self.kappa)
        tick["decision_sec"] = time.monotonic() - self.origin_mono
        return reason, tick["g_hat"]


def make_reference(inst, solver_seed, *, training=False):
    """Independent 60s reference. Do not import a competitor's discoveries."""
    ticks = []

    def observe(t, u, lower, nodes):
        ticks.append((t, u, lower, nodes))
        return None, None

    res = sb.solve_mcnf_unified(inst, time_limit=60., mip_rel_gap=1e-4,
                                solver_seed=solver_seed, stop_on_delivery=False,
                                cs_callback=observe if training else None)
    audit = res.in_budget_audit or {}
    lo, hi = res.in_budget_l_final, audit.get("cost")
    return dict(instance_id=inst.instance_id, instance_sha256=sb.instance_sha256(inst),
                seed=inst.seed, solver_seed=solver_seed, wall_sec=res.wall_sec,
                ref_valid=bool(valid_pair(hi, lo)), l_ref=lo, u_ref=hi,
                y_vec=audit.get("y_vec"), audit=audit, ticks=ticks,
                raw_l=res.l_final, raw_u=res.u_final, status=res.status)


def fit_predictor(rows, seed, micro=False):
    from src.stalactite.mcnf_localization import (
        extract_mcnf_predecision_features, train_mcnf_ensemble,
    )

    usable = [r for r in rows if r["y_vec"] is not None]
    if len(usable) < 5:
        raise ValueError("insufficient verified training witnesses")
    # Each standalone fit needs the labels. Only the index is exclusive to Retrieval.
    t = time.monotonic()
    ys = np.array([r["y_vec"] for r in usable], dtype=float)
    index_start = time.monotonic()
    ctx = np.stack([mcnf_context_vector(r["inst"]) for r in usable])
    mu, sd = ctx.mean(axis=0), np.maximum(ctx.std(axis=0), 1e-6)
    retrieval = dict(ys=ys, ctx=(ctx - mu) / sd, mu=mu, sd=sd)
    index_end = time.monotonic()
    features = [extract_mcnf_predecision_features(r["inst"]) for r in usable]
    ensemble = train_mcnf_ensemble(features, ys, seeds=[seed + s for s in (11, 48, 85)],
                                   include_backbone_prior=True, epochs=2 if micro else 160)
    return dict(ensemble=ensemble, retrieval=retrieval, retrieval_setup_sec=index_end - t,
                retrieval_index_sec=index_end - index_start,
                lp_values={r["instance_id"]: f.z_lp for r, f in zip(usable, features)})


def fit_cs(rows, bundle, seed, micro=False):
    from types import SimpleNamespace
    from src.baselines.conformal_early_stopping import fit_clarke_stellato_predictor

    traces, lps, upper = [], [], []
    for row in rows:
        if not row["ticks"] or not row["ref_valid"]:
            continue
        # Training only. Keep one causal observation per quarter second
        # plus the final state. Do not pad 60 sequences to a callback storm.
        ticks = row["ticks"]
        sampled = [v for i, v in enumerate(ticks)
                   if i == 0 or int(v[0] * 4) != int(ticks[i-1][0] * 4)]
        if sampled[-1] != ticks[-1]:
            sampled.append(ticks[-1])
        t, u, lower, nodes = np.array(sampled).T
        if not np.any((lower > 0) & (lower <= u)):
            continue
        traces.append(SimpleNamespace(times=t, u_series=u, l_series=lower, nodes_series=nodes))
        lps.append(bundle["lp_values"][row["instance_id"]])
        upper.append(row["u_ref"])
    if not traces:
        raise ValueError("no verified training prefix for CS")
    return fit_clarke_stellato_predictor(traces, lps, upper, None, seed=seed,
                                        epochs=2 if micro else 80, max_train_horizon=60.)


def calibration_row(row, bundle):
    from src.stalactite.mcnf_localization import extract_mcnf_predecision_features

    features = extract_mcnf_predecision_features(row["inst"])
    p = bundle["ensemble"].predict_p_arc(features)
    y = row["y_vec"]
    idx = (witness_grid_index_unconditional(p, np.array(y)) if y is not None
           else len(OPTSET_GAMMA_GRID) - 1)
    return dict(row, p_arc=p, idx_wit=idx, z_lp=features.z_lp)


def _mask(p, idx):
    from src.stalactite.mcnf_localization import export_optset_gamma_cuts

    if not 0 <= idx < len(OPTSET_GAMMA_GRID):
        raise ValueError("invalid grid index")
    return export_optset_gamma_cuts(p, OPTSET_GAMMA_GRID[idx])


def probe_row(row, grid_idx):
    """Run a fresh one-second restricted search. Even a binary miss may help CRC."""
    origin_mono = time.monotonic()
    inst = row["inst"]
    if row["instance_sha256"] != sb.instance_sha256(inst):
        raise ValueError("probe instance mismatch")
    lb, ub, n = _mask(row["p_arc"], grid_idx)
    res = sb.solve_mcnf_unified(inst, time_limit=1., mip_rel_gap=0., fixed_lb=lb,
                                fixed_ub=ub, restricted_domain=n > 0, stop_on_delivery=False,
                                solver_seed=row["solver_seed"], origin_mono=origin_mono)
    a = res.in_budget_audit or {}
    if a and not (a["primal_verified"] and a["elapsed_sec"] <= 1.
                  and res.first_delivery.mask_sha256 == sb.mask_sha256(lb, ub)):
        raise ValueError("unverified probe")
    inverted = bool(a and a["cost"] < row["l_ref"])
    return dict(u_best=a.get("cost"), inverted=inverted,
                wall_sec=time.monotonic() - origin_mono,
                primal_verified=bool(a), grid_idx=grid_idx, instance_id=inst.instance_id,
                instance_sha256=row["instance_sha256"], mask_sha256=sb.mask_sha256(lb, ub),
                elapsed_sec=a.get("elapsed_sec"), overdue=not a and res.wall_sec > 1.,
                status=res.status, audit=a)


def _retrieve(inst, archive, deadline):
    z = (mcnf_context_vector(inst) - archive["mu"]) / archive["sd"]
    peers = np.argsort(np.linalg.norm(archive["ctx"] - z, axis=1), kind="stable")[:3]
    best, warm = math.inf, None
    for i in peers:
        y = archive["ys"][i]
        cols, cost = sb._complete_warm_start_lp(inst, y, deadline=deadline)
        if cols is not None and cost < best:
            best, warm = cost, y
    return warm


def online_run(inst, arm, bundle, solver_seed, cutoff_idx=None, *, kappa=0.,
               calibrating=False, shared_input=None):
    """Stage 4 consumes only stage 3's frozen mask, hint and preprocessing time."""
    entered = time.monotonic()
    prior_elapsed_sec = 0. if shared_input is None else shared_input["pre_elapsed_sec"]
    if not 0 <= prior_elapsed_sec < math.inf:
        raise ValueError("invalid paired preprocessing duration")
    origin_mono = entered - prior_elapsed_sec
    monitor = None
    lp = None
    warm = None
    lb, ub = np.zeros(inst.n_arcs), np.ones(inst.n_arcs)
    if shared_input is None:
        try:
            if arm == "Retrieval":
                warm = _retrieve(inst, bundle["retrieval"], origin_mono + 30.)
            elif arm != "Cold":
                from src.stalactite.mcnf_localization import extract_mcnf_predecision_features

                feats = extract_mcnf_predecision_features(inst, deadline_monotonic=origin_mono + 30.)
                lp = feats.z_lp
                p = bundle["ensemble"].predict_p_arc(feats)
                warm = (p >= .5).astype(int)
                if arm == "CS-Warm-Fixed":
                    monitor = CSWarmFixed(bundle["cs"], lp, kappa, calibrating=calibrating,
                                          origin_mono=origin_mono)
                elif arm != "WarmFullDomain":
                    lb, ub, _ = _mask(p, cutoff_idx)
        except TimeoutError:
            if time.monotonic() - origin_mono < 30.:
                raise
        backend = "highs"
    else:
        if arm != shared_input["arm"] or shared_input["instance_sha256"] != sb.instance_sha256(inst):
            raise ValueError("unpaired backend input")
        lb, ub = np.array(shared_input["lb"]), np.array(shared_input["ub"])
        warm, lp = shared_input["warm"], shared_input["z_lp"]
        backend = "scip"
    restricted = bool(np.any(lb == ub))
    # Keep the common duration for paired replay only. No clock is restarted.
    pre = time.monotonic() - origin_mono
    result = sb.solve_mcnf_unified(
        inst, backend=backend, time_limit=30., mip_rel_gap=(1 if restricted else 2) / 102,
        fixed_lb=lb, fixed_ub=ub, warm_start_y=warm, restricted_domain=restricted,
        solver_seed=solver_seed, require_pyscipopt=backend == "scip", cs_callback=monitor,
        origin_mono=origin_mono, stop_on_delivery=True,
        initial_full_lp_bound=None if restricted else lp)
    receipt = asdict(result.first_delivery)
    if receipt["y_vec"] is not None:
        receipt["y_vec"] = list(receipt["y_vec"])
    terminal = result.terminal_audit or {}
    terminal_verified = bool(terminal.get("primal_verified"))
    inputs = dict(lb=lb.tolist(), ub=ub.tolist(), arm=arm, pre_elapsed_sec=pre, z_lp=lp,
                  warm=None if warm is None else list(map(int, warm)),
                  instance_sha256=sb.instance_sha256(inst))
    return dict(arm=arm, solver_seed=solver_seed, backend=backend, scip_binding=result.scip_binding,
                shared_input=inputs, first_delivery=receipt, z_lp=lp,
                fix_frac=result.n_fixed_binaries / inst.n_arcs, return_wall_sec=result.wall_sec,
                crossing_history=result.crossing_history,
                has_verified_incumbent=bool(result.in_budget_audit),
                terminal_verified=terminal_verified,
                terminal_verified_u=terminal["cost"] if terminal_verified else None,
                terminal_audit=terminal, terminal_raw_u=result.u_final, terminal_raw_l=result.l_final,
                status=result.status, n_primal_callbacks=result.n_primal_callbacks,
                n_dual_callbacks=result.n_dual_callbacks, warm_start_accepted=result.warm_start_accepted,
                warm_start_lp_obj=result.warm_start_lp_obj, kappa=kappa,
                ticks=monitor.ticks if monitor else [])


def solver_failed(run):
    """Separate solver errors and lack of any verified incumbent from a rejected hint."""
    receipt = run["first_delivery"]
    status = run.get("status", receipt.get("solver_status", "")).lower()
    if any(word in status for word in ("error", "fail", "infeasible", "unbounded", "invalid", "abnormal")):
        return True
    return not (receipt["issued"] or run.get("has_verified_incumbent")
                or run.get("terminal_verified_u") is not None)


# Calibration. Each acquisition sees only its own requested replies. In particular
# a binary miss does not exclude an index, nor does it discard a CRC incumbent.
BINARY_ORDERS = ("Grid", "Whole", "Partial", "Screened-Whole", "DeferDF")
CRC_ORDERS = ("UB-CRC-Grid", "UB-CRC-Probed")
CRC_PROBE_LIMIT = 3


def _cal_number(x):
    try:
        return upgrade._exact_fraction(x)
    except ValueError:
        return None


def calibrate(rows, order, probe=None):
    """Resolve one acquisition schedule over a fixed ordered archive.

    idx_wit is unconditional. Unverified 1% witnesses start at full for
    binary acquisition but remain useful to the separate CRC envelope.
    probe(i, j) buys a verified reply on row i at mask j. Every call is
    charged even if served from an identical frozen reply in a bootstrap.
    Theorem B compares DeferDF costs only on collapse paths under its
    fixed-reply search model. The second phase can cost more than Whole
    on a non-collapse path, and live clocks need not price steps equally.
    """
    start = time.perf_counter()
    n, full = len(rows), len(OPTSET_GAMMA_GRID) - 1
    if not n or order not in BINARY_ORDERS + CRC_ORDERS:
        raise ValueError("empty archive or unknown acquisition")
    h = (n + 1) // 20
    k = n + 1 - h
    lowers, uppers, indices, verified = [], [], [], []
    for row in rows:
        lower = _cal_number(row.get("l_ref"))
        upper = _cal_number(row.get("u_ref"))
        if not (row["ref_valid"] and lower and upper and 0 < lower <= upper):
            lower = upper = None
        j = row["idx_wit"] if lower else full
        if type(j) is not int or not 0 <= j <= full:
            raise ValueError("invalid unconditional witness index")
        lowers.append(lower)
        uppers.append(upper)
        indices.append(j)
        verified.append(upgrade.is_relative_gap_certified(upper, lower, upgrade.R_CUT_EXACT))

    invalid = lowers.count(None)
    out = dict(order=order, n_cal=n, k=k, invalid_ref=invalid,
               valid_wide_bracket=n - sum(verified) - invalid,
               verified_mapped_full=sum(v and j == full for v, j in zip(verified, indices)))
    trace = []
    callback_sec = 0.

    def request(i, j):
        nonlocal callback_sec
        before = time.perf_counter()
        reply = probe(i, j)
        callback_sec += time.perf_counter() - before
        row = rows[i]
        if (reply["instance_id"] != row["instance_id"] or reply["grid_idx"] != j
                or len(reply["mask_sha256"]) != 64 or not 0 <= reply["wall_sec"] < math.inf):
            raise ValueError("probe identity or clock mismatch")
        if "instance_sha256" in row and reply.get("instance_sha256") != row["instance_sha256"]:
            raise ValueError("probe instance hash mismatch")
        if "p_arc" in row:
            lb, ub, _ = _mask(row["p_arc"], j)
            if reply["mask_sha256"] != sb.mask_sha256(lb, ub):
                raise ValueError("probe mask mismatch")
        u = None
        if reply["u_best"] is not None and upgrade.probe_has_witness(reply, saved=False):
            u = _cal_number(reply["u_best"])
            if u is None or reply["overdue"]:
                raise ValueError("inconsistent probe witness")
        if u is not None and ("audit" in reply or "instance_sha256" in row):
            audit = reply.get("audit", {})
            if not (audit.get("primal_verified") and _cal_number(audit.get("cost")) == u
                    and 0 <= reply["elapsed_sec"] <= 1.
                    and audit.get("elapsed_sec") == reply["elapsed_sec"]):
                raise ValueError("probe audit mismatch")
        if u is not None and u < lowers[i]:
            if order != "DeferDF" and not reply.get("inverted"):
                raise ValueError("inconsistent probe witness")
            reply = dict(reply, inverted=True)
        hit = u is not None and not reply.get("inverted") and upgrade.is_relative_gap_certified(
            u, lowers[i], upgrade.R_CUT_EXACT)
        trace.append(dict(reply, i=i, hit=hit))
        return u

    if order in CRC_ORDERS:
        # Exact rational envelope through selection. Rounding is for display only.
        curves = [upgrade.compute_ub_crc_loss_curve(l, u, l is not None, j)
                  for j, l, u in zip(indices, lowers, uppers)]
        attempts = set()
        while True:
            risk = upgrade.calibrate_ub_crc(curves)
            cutoff = risk["idx"]
            if (order == "UB-CRC-Grid" or h == 0 or cutoff == 0
                    or len(attempts) == CRC_PROBE_LIMIT):
                break
            j = cutoff - 1
            eligible = [i for i in range(n) if lowers[i] and curves[i][j] > 0
                        and (i, j) not in attempts]
            if not eligible:
                break
            i = max(eligible, key=lambda i: curves[i][j])  # first archive slot on ties
            attempts.add((i, j))
            u = request(i, j)
            if trace[-1].get("inverted"):
                cutoff = full
                break
            if u is not None:
                witness = upgrade.compute_ub_crc_loss_curve(lowers[i], u, True, j)
                curves[i] = np.minimum(curves[i], witness)
        out.update(n_pinned=invalid, final_full=sum(c[-2] == 1 for c in curves),
                   emp_risk_upper_curve=risk["emp_risk_upper_curve"].tolist())
    else:
        hi = [j if v else full for j, v in zip(indices, verified)]
        # Screened-Whole conservatively freezes valid wide brackets.
        lo = [full if l is None or (order == "Screened-Whole" and not v) else 0
              for l, v in zip(lowers, verified)]
        depth = [0] * n

        def rank(endpoints):
            return sorted(endpoints)[k - 1] if h else full

        def buy(i, j):
            request(i, j)
            depth[i] += 1
            return trace[-1]

        def step(i):
            j = (lo[i] + hi[i] - 1) // 2
            buy(i, j)
            if trace[-1].get("inverted"):
                # A contradicted lower bound voids this schedule. Stop buying,
                # preserve the contradictory evidence and charge every request.
                lo[:] = hi[:] = [full] * n
            elif trace[-1]["hit"]:
                hi[i] = j
            else:
                lo[i] = j + 1

        pinned = n - sum(verified) if order == "Grid" else lo.count(full)
        out.update(n_pinned=pinned, short_circuit_fallback=pinned >= h)
        if order == "Partial":
            while rank(lo) != rank(hi):
                upper = rank(hi)
                choices = (i for i in range(n) if lo[i] < upper <= hi[i])
                step(min(choices, key=lambda i: (depth[i], -hi[i], i)))
        elif order == "DeferDF":
            out["phase1_probe_count"] = upgrade.defer_df(lo, hi, k, full, buy)
        elif order != "Grid":
            for i in sorted(range(n), key=lambda i: (-hi[i], i)):
                if rank(lo) == rank(hi):
                    break
                while lo[i] < hi[i]:
                    step(i)
        cutoff = rank(hi)
        out.update(lo=lo, hi=hi, depth=depth, final_full=hi.count(full))
    price = math.fsum(r["wall_sec"] for r in trace)
    overhead = max(0., time.perf_counter() - start - callback_sec)
    return dict(out, cutoff_idx=cutoff, trace=trace, probe_count=len(trace),
                contradicted=any(r.get("inverted", False) for r in trace),
                probe_wall_sec=price, scheduling_sec=overhead, wall_sec=price + overhead)


def voi_fold_indices(n_trn, seed, micro=False):
    """Cyclic P/A/V splits of a single frozen permutation, before fitting."""
    if n_trn != (12 if micro else 60):
        raise ValueError("expected 12 smoke or 60 formal training instances")
    size = n_trn // 6
    perm = np.random.default_rng(seed).permutation(n_trn)
    for f in range(3 if micro else 6):
        order = np.roll(perm, -f * size).tolist()
        yield dict(V=order[:size], A=order[size:3 * size], P=order[3 * size:])


def run_in_training_voi_cv(train_rows, n_cal=59, seed=419, micro=False):
    """One paired bootstrap archive per held-out training task.

    Only P is passed to fitting and retrieval. In each fold, A and V see
    the same fitted predictor. V references enter only after service for
    grading and the LP diagnostic. Training reference costs are external.
    """
    start = time.perf_counter()
    n = len(train_rows)
    if len({r["inst"].instance_id for r in train_rows}) != n or n_cal < 1:
        raise ValueError("expected distinct training instances and positive n_cal")
    schedules = ("Grid", "Screened-Whole") + CRC_ORDERS
    arms = ("Cold", "Retrieval") + schedules
    folds, outside_sec = [], 0.
    for f, split in enumerate(voi_fold_indices(n, seed, micro)):
        rng = np.random.default_rng([seed, f, 1])
        fit_seed = int(rng.integers(1, 2**31))
        model = fit_predictor([train_rows[i] for i in split["P"]], fit_seed, micro=micro)
        outside_sec += model["retrieval_setup_sec"]
        bank = {i: calibration_row(train_rows[i], model) for i in split["A"]}
        fold = dict(split, fold=f, fit_seed=fit_seed, jobs=[])
        cache = {}
        for v in split["V"]:
            draws = rng.choice(split["A"], size=n_cal, replace=True).tolist()
            archive = [bank[i] for i in draws]

            def acquire(i, j):
                # The cache is local to one fit. A repeated purchase still
                # costs the entire original step in its economic schedule.
                key = draws[i], j
                if key not in cache:
                    cache[key] = probe_row(archive[i], j)
                return cache[key]

            plans = {a: calibrate(archive, a, acquire) for a in schedules}
            row = train_rows[v]
            runs = {}
            for a in rng.permutation(arms).tolist():
                before = time.perf_counter()
                cutoff = plans[a]["cutoff_idx"] if a in plans else None
                runs[a] = online_run(row["inst"], a, model, row["solver_seed"],
                                     cutoff_idx=cutoff)
                if a in ("Cold", "Retrieval"):
                    outside_sec += time.perf_counter() - before

            scores = {}
            for a in arms:
                before = time.perf_counter()
                scores[a] = grade_run(runs[a], row)["service_sec"]
                if a in ("Cold", "Retrieval"):
                    outside_sec += time.perf_counter() - before
            z_lp, u = runs["Grid"]["z_lp"], row["u_ref"]
            valid_lp = row["ref_valid"] and z_lp is not None and 0 <= z_lp <= u < math.inf and u > 0
            job = dict(v=v, draws=draws, plans=plans, scores=scores, runs=runs,
                       lp_gap=(u - z_lp) / u if valid_lp else None,
                       ref_cost_sec=math.fsum(r["wall_sec"] for r in archive))
            fold["jobs"].append(job)
        fold["physical_probe_calls"] = len(cache)
        folds.append(fold)

    estimates = summarize_voi(folds, n_cal, seed, outside_sec)
    estimates["oof_sim_wall_sec"] = time.perf_counter() - start
    return dict(estimates, folds=folds)


def summarize_voi(folds, n_cal, seed, outside_sec):
    """Recompute forecasts from sealed in-training observations without re-solving."""
    jobs = [job for fold in folds for job in fold["jobs"]]
    gaps = [j["lp_gap"] for j in jobs if j["lp_gap"] is not None]
    arms = ("Cold", "Retrieval", "Grid", "Screened-Whole") + CRC_ORDERS

    def mean(fn):
        return math.fsum(fn(job) for job in jobs) / len(jobs)

    by_arm = {a: mean(lambda job: job["runs"][a]["return_wall_sec"]) for a in arms}
    estimates = dict(
        n_cal=n_cal, n_validation=len(jobs), seed=seed,
        mean_lp_gap=math.fsum(gaps) / len(gaps) if gaps else None, n_lp_valid=len(gaps),
        mean_return_by_arm=by_arm, mean_return_wall_sec=math.fsum(by_arm.values()) / len(arms),
        est_cold_sec=mean(lambda j: j["scores"]["Cold"]),
        est_retrieval_sec=mean(lambda j: j["scores"]["Retrieval"]),
        est_loc_grid_sec=mean(lambda j: j["scores"]["Grid"]),
        est_probe_gain_sec=mean(lambda j: j["scores"]["Grid"] - j["scores"]["Screened-Whole"]),
        est_probe_cost_sec=mean(lambda j: j["plans"]["Screened-Whole"]["wall_sec"]),
        oof_expected_fix_frac=mean(lambda j: j["runs"]["Grid"]["fix_frac"]),
        est_ub_grid_sec=mean(lambda j: j["scores"]["UB-CRC-Grid"]),
        est_ub_probe_gain_sec=mean(lambda j: j["scores"]["UB-CRC-Grid"]
                                   - j["scores"]["UB-CRC-Probed"]),
        est_ub_probe_cost_sec=mean(lambda j: j["plans"]["UB-CRC-Probed"]["wall_sec"]),
        oof_ub_expected_fix_frac=mean(lambda j: j["runs"]["UB-CRC-Grid"]["fix_frac"]),
        est_cal_ref_sec=mean(lambda j: j["ref_cost_sec"]),
        oof_outside_wall_sec=outside_sec)
    return estimates
