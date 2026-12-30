"""Registered functionals, conditional on the three fitted archives.

Paired statistics have shape (2, draws + 1), with the observed statistic in
column zero. Row zero resamples intact task clusters. Row one holds the tasks
fixed and resamples paired replays and banks. Only the bounds are combined.
"""
import numpy as np
from scipy.stats import norm

from . import gates_and_estimators as gates

DENOM_ZERO_TOL = 1e-20

RARE, COMMON, SUPPLY = REGIMES = ("2A_rare", "2A_common", "2B_supply120_nl")
R, A = "v22_focused_G_C_sqrt_R", "axis_aligned_tuned_rank_A"
AUTO, MC, JOINT = "v3_auto", "crude_mc", "v3_joint"
FREQ, SEVERITY = "v3_decoupled_p", "v3_decoupled_cvar"
ARCHIVE = "archive_only_policy_selection"
P, CV = "p_cv_adaptive", "cvar_99"
METRICS = (CV, P, "p_raw", "p_cv_old001")
GRID = ("grid_0.1", "grid_0.25", "grid_0.5", "grid_0.75")
SAFETY = (MC, AUTO, JOINT, "as_dis_sym0_nopilot", "rot_static_dis_nopilot")
# The two separately budgeted decoupled requests have distinct probability
# outputs. Freeze every deployed branch independently of the observed panels.
SCALAR = (MC, "antithetic_mc", R, A, "axis_aligned_matched_rank", "fixed_50_50_ra_mixture",
          AUTO, JOINT, "archive_projected_ce_is", "coord_projected_ce_is",
          "as_dis_sym0_nopilot", "rot_static_dis_nopilot", "cold_projected_ce_is",
          "cold_full_ce_is", "deo_murthy_ssis_published", "zerosim_proxy_best_is",
          SEVERITY, FREQ, *GRID)
PROBABILITY_FIELDS = ("p_raw", "p_cv_old001", "p_cv_v22", P, "target_frac_zero_is")


def reference_bank(loss, premiums, seed, draws):
    """Exact empirical tail means on common resampled blocks, including fractional VaR mass.

    Only the first ceil(.01*n) rows of each descending block can enter any
    resampled tail. This avoids allocating a draws by bank-size matrix.
    """
    x = np.asarray(loss, float).reshape(len(loss), -1)
    if len(x) % 8 or len(x) < 16 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Expected a finite nonnegative, eight-block nominal bank")
    counts = np.random.default_rng(seed).multinomial(8, np.full(8, 1/8), size=draws)
    counts = np.vstack([np.ones(8, dtype=int), counts])
    blocks = x.reshape(8, -1, x.shape[1])
    p = counts @ (blocks[:, :, 0] > 0).mean(axis=1) / 8
    tail = .01 * len(x)
    costs = []
    for column in blocks.transpose(2, 0, 1):
        top = -np.sort(-column, axis=1)[:, :int(np.ceil(tail))]
        order = np.argsort(-top.ravel())
        values = top.ravel()[order]
        ids = order // top.shape[1]
        # Telescoping spacings times the cumulative allocated tail mass.
        spacings = values - np.r_[values[1:], 0.]
        mass = np.cumsum(counts[:, ids], axis=1)
        costs.append(np.minimum(mass, tail) @ spacings / tail)
    cvar = np.column_stack(costs)
    ru = gates.eight_block_ru_reference(x[:, 0])
    return dict(n=len(x), p=p, p_se=np.std(x[:, 0] > 0, ddof=1) / np.sqrt(len(x)),
                cvar=cvar[:, 0], ru=ru,
                policy=cvar + premiums if x.shape[1] == 6 else None)


def _divide(x, y):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return np.divide(x, y)


def _interval(x):
    if not np.isfinite(x).all():
        return None, None, None
    lo, lower, upper, hi = np.quantile(x[1:], [.025, .05, .95, .975])
    return lower, upper, [lo, hi]


def _summary(x):
    """Envelope the two one-sided bounds and the two central intervals separately."""
    cluster, conditional = x
    cl, cu, ci = _interval(cluster)
    fl, fu, fi = _interval(conditional)
    valid = ci is not None and fi is not None
    return dict(estimate=float(cluster[0]) if np.isfinite(cluster[0]) else None,
                cluster_lcl95=cl, cluster_ucl95=cu, cluster_ci95=ci,
                conditional_fixed_task_lcl95=fl, conditional_fixed_task_ucl95=fu,
                conditional_fixed_task_ci95=fi,
                lcl95=min(cl, fl) if valid else None, ucl95=max(cu, fu) if valid else None,
                ci95=[min(ci[0], fi[0]), max(ci[1], fi[1])] if valid else None)


def _at_least(summary, limit, strict=False):
    lo = summary["lcl95"]
    return lo is not None and (lo > limit if strict else lo >= limit)


def _z(samples, reference, spread, direction=0):
    diff = samples.mean() - np.mean(reference)
    se = np.sqrt(np.sum(samples.var(axis=1, ddof=1) / samples.shape[1]
                        + np.square(spread))) / len(samples)
    if se > 0:
        return float(diff / se)
    return 0. if (direction * diff if direction else abs(diff)) <= 1e-10 else None


def holm(z_values):
    tests = {key: dict(z=z, p=2 * norm.sf(abs(z)) if z is not None else None)
             for key, z in z_values.items()}
    previous = 0.
    for i, key in enumerate(sorted(tests, key=lambda k: tests[k]["p"] or 0.)):
        test = tests[key]
        if test["p"] is not None:
            previous = min(1., max(previous, (len(tests) - i) * test["p"]))
        test["adjusted"] = previous if test["p"] is not None else None
        test["passed"] = test["adjusted"] is not None and previous > .05
    return dict(tests=tests, passed=bool(tests) and all(t["passed"] for t in tests.values()))


def _samples(rows, names, key):
    return np.array([[[r[key] for r in panel[name]] for name in names] for panel in rows])


def _integrity(rows, refs, prefix, tests, brackets, arms=SCALAR):
    p = np.array([r["p"][0] for r in refs])
    se = np.array([r["p_se"] for r in refs])
    for arm in arms:
        label = f"{prefix}/{arm}"
        for field in PROBABILITY_FIELDS:
            x = _samples(rows, [arm], field)[:, 0]
            tests[f"{label}/{field}"] = _z(x, 1 - p if field == "target_frac_zero_is" else p, se)
        bracket = {}
        for name, side, sign in ((CV, "upper", 1), ("cvar_upper", "lower", -1)):
            ref = [r["ru"][f"block_{side}_mean"] for r in refs]
            err = [np.sqrt(r["ru"][f"block_{side}_var"] / 8) for r in refs]
            bracket[name] = _z(_samples(rows, [arm], name)[:, 0], ref, err, sign)
        bracket["passed"] = (bracket[CV] is not None and bracket[CV] <= 2 and
                             bracket["cvar_upper"] is not None and bracket["cvar_upper"] >= -2)
        brackets[label] = bracket


def _integrity_gate(items, cfg):
    """Require every task, replay and output before applying a single Holm adjustment."""
    family = [(r, "scalar", 0, 12, SCALAR) for r in REGIMES]
    family.extend((r, "shift", 0, 12, SAFETY) for r in (RARE, SUPPLY))
    family.append((SUPPLY, "angle", 90, 32, SAFETY))
    budgets = [256] if cfg["mini"] else [128, 256, 512]
    issues, tests, brackets, required = [], {}, {}, set()
    fields = {*PROBABILITY_FIELDS, CV, "cvar_upper"}
    for regime, group, angle, size, arms in family:
        tasks = [x for x in items if x["regime"] == regime and x["group"] == group]
        prefix = f"{regime}/{group}/{angle}"
        required.update(f"{prefix}/{budget}/{arm}" for budget in budgets for arm in arms)
        if sorted(x["index"] for x in tasks) != list(range(1 if cfg["mini"] else size)):
            issues.append(f"{prefix} incomplete or duplicate tasks")
            continue
        panels = [x.get("panels", {}).get(str(angle), {}) for x in tasks]
        if any(set(p) != set(map(str, budgets)) for p in panels):
            issues.append(f"{prefix} unmatched budgets")
            continue
        refs = [x["reference"] for x in tasks]
        for budget in budgets:
            key = f"{prefix}/{budget}"
            rows = [p[str(budget)] for p in panels]
            if any(set(r) - set(arms) for r in rows):
                issues.append(f"{key} unexpected arms")
            complete_arms = []
            for arm in arms:
                if any(len(panel.get(arm, [])) != cfg["replays"][group] or any(
                        not fields.issubset(row) for row in panel[arm]) for panel in rows):
                    issues.append(f"{key}/{arm} missing arm, unmatched replays or missing outputs")
                else:
                    complete_arms.append(arm)
            _integrity(rows, refs, key, tests, brackets, complete_arms)
    expected = {f"{cell}/{field}" for cell in required for field in PROBABILITY_FIELDS}
    complete = not issues and set(tests) == expected and set(brackets) == required
    coverage = dict(passed=complete, issues=issues, expected_tests=len(expected),
                    observed_tests=len(tests), missing=sorted(expected - tests.keys()))
    if not complete:
        return dict(coverage=coverage, passed=False, holm=dict(passed=False, tests={}),
                    brackets={}, ledger=dict(passed=False))
    adjusted, ledger = holm(tests), _audit_ledgers(items)
    return dict(coverage=coverage, holm=adjusted, brackets=brackets, ledger=ledger,
                passed=ledger["passed"] and _passed(brackets) and adjusted["passed"])


def _replay_indices(rng, draws, n):
    indices = np.empty((draws + 1, n), dtype=int)
    indices[0] = np.arange(n)
    indices[1:] = rng.integers(n, size=(draws, n))
    return indices


def _resampling(seed, draws, nt, nr):
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(nt, np.full(nt, 1 / nt), size=draws)
    replays = [_replay_indices(rng, draws, nr) for _ in range(nt)]
    return counts, replays


def _task_draws(counts, within):
    """Combine task x (point + bank/replay draws) x arm statistics."""
    conditional = np.mean(within, axis=0)
    cluster = np.empty_like(conditional)
    cluster[0] = conditional[0]
    # Only observed task statistics participate in the population bootstrap.
    cluster[1:] = counts @ within[:, 0] / len(within)
    return np.stack((cluster, conditional))


def _paired_mse(values, truth, indices):
    """One reference and one paired replay sample per draw, including row zero."""
    with np.errstate(over="ignore", invalid="ignore"):
        return np.mean((values[:, indices] - truth[:, None])**2, axis=-1).T


def _performance(rows, refs, seed, draws):
    """Bootstrap V = reciprocal of the equal-task mean of method/MC MSE."""
    names = sorted(rows[0])
    mc = names.index(MC)
    nt, nr = len(rows), len(rows[0][MC])
    counts, replays = _resampling(seed, draws, nt, nr)
    result, distributions = {}, {}
    for metric in METRICS:
        x = _samples(rows, names, metric)
        ratios = np.empty((nt, draws + 1, len(names)))
        oracle_fraction = []
        for i, (ref, indices) in enumerate(zip(refs, replays, strict=True)):
            truth = np.asarray(ref["cvar" if metric == CV else "p"], float)
            if truth.shape != (draws + 1,):
                raise ValueError("Incomplete paired reference bank")
            mse = _paired_mse(x[i], truth, indices)
            denom = mse[:, mc, None]
            valid = np.isfinite(denom) & (denom > DENOM_ZERO_TOL)
            ratios[i] = _divide(mse, np.where(valid, denom, np.nan))
            with np.errstate(invalid="ignore", over="ignore"):
                oracle_fraction.append(_divide(np.var(truth[1:], ddof=1), np.min(mse[0])))
        mean = _task_draws(counts, ratios)
        result[metric], distributions[metric] = {}, {}
        for j, name in enumerate(names):
            risk = distributions[metric][name] = mean[:, :, j]
            task_ratios = [r if np.isfinite(r) else None for r in ratios[:, 0, j]]
            result[metric][name] = dict(vrf=_summary(_divide(1., risk)), mse_ratio=_summary(risk),
                                        task_ratios=task_ratios,
                                        worst=max(task_ratios) if None not in task_ratios else None)
        result[metric + "_reference_variance_over_best_mse"] = [
            x if np.isfinite(x) else None for x in oracle_fraction]
    result["fallback"] = {
        arm: dict(nominal_rate=np.mean(_samples(rows, [arm], "alpha_eff") == 1),
                  offline_rate=np.mean((_samples(rows, [arm], "alpha_eff") == 1)
                                       & (_samples(rows, [arm], "n0") == 0)),
                  abstention_rate=np.mean(_samples(rows, [arm], "abstained")))
        for arm in names}
    result["slope_diagnostics"] = {
        arm: dict(mean=_samples(rows, [arm], "fold_slopes").mean(axis=(0, 1, 2)),
                  zero_count=_samples(rows, [arm], "zero_slope_count").sum(),
                  total=2 * nt * nr)
        for arm in names}
    return result, distributions


def _basis(mse, supported):
    values = dict(auto=_summary(_divide(1., mse[AUTO])),
                  auto_over_R=_summary(_divide(mse[R], mse[AUTO])),
                  auto_over_A=_summary(_divide(mse[A], mse[AUTO])))
    return dict(values, selection_supported=supported,
                passed=bool(supported and _at_least(values["auto"], 1.5, True)
                            and _at_least(values["auto_over_R"], .90)
                            and _at_least(values["auto_over_A"], .90)))


def _decisions(rows, refs, tolerance, draws, seed):
    """Pair replay choices and all six policy costs within each fixed task."""
    if not tolerance > 0:
        raise ValueError("Missing positive calibration scale")
    names = sorted(rows[0])
    choices = _samples(rows, names, "choice")
    nt, na, nr = choices.shape
    counts, replays = _resampling(seed, draws, nt, nr)
    base = np.asarray([r["policy"][0] for r in refs])
    regret = np.take_along_axis(base[:, None, :], choices, axis=2) - base.min(axis=1)[:, None, None]
    within = np.empty((nt, draws + 1, na))
    gaps = np.sort(base, axis=1)[:, 1] - base.min(axis=1)
    policy_intervals = []
    for i, (ref, indices) in enumerate(zip(refs, replays, strict=True)):
        costs = np.asarray(ref["policy"])
        if costs.shape != (draws + 1, 6):
            raise ValueError("Incomplete paired policy bank")
        sampled = costs - costs.min(axis=1)[:, None]
        selected = choices[i][:, indices]
        within[i] = sampled[np.arange(draws + 1)[:, None], selected].mean(axis=-1).T
        # Simultaneous paired uncertainty for all policy differences on a task.
        diff = costs[:, :, None] - costs[:, None, :]
        radius = np.quantile(np.abs(diff[1:] - diff[0]).max(axis=(1, 2)), .95)
        policy_intervals.append(dict(costs=costs[0], simultaneous_gap_radius=radius))
    auto = names.index(AUTO)
    primary = _task_draws(counts, within)
    diagnostics, contrasts = {}, {}
    for i, name in enumerate(names):
        paired = primary[:, :, auto] - primary[:, :, i]
        contrasts[name] = paired / tolerance
        difference = _summary(paired)
        diagnostics[name] = dict(regret=_summary(primary[:, :, i]), task_regrets=within[:, 0, i],
                                 pcs=np.mean(regret[:, i] == 0), pcs_tol=np.mean(regret[:, i] <= tolerance),
                                 auto_minus_arm=difference, normalized=_summary(contrasts[name]),
                                 fixed_bank_diagnostic_ci95=difference["cluster_ci95"])
    ci = diagnostics[MC]["auto_minus_arm"]["ci95"]
    return dict(tolerance=tolerance, gaps=gaps, arms=diagnostics, policy_intervals=policy_intervals,
                passed=ci is not None and ci[1] < 0), contrasts


def _safety(panel):
    bounds = {f"{arm}/{field}": panel[field][arm]["mse_ratio"]["ucl95"]
              for arm, field in [(AUTO, CV), (JOINT, P)]}
    return dict(upper=bounds, passed=all(x is not None and x <= 1.25 for x in bounds.values()))


def _objective_report(report, route, common):
    comparisons = {}
    for arm, key, metrics in ((FREQ, "decoupled_p", (P,)), (SEVERITY, "decoupled_cvar", (CV,)),
                              (JOINT, "joint", (P, CV))):
        alpha = route[key]
        prediction = route["grid"][str(alpha)]
        comparisons[arm] = dict(
            alpha_star=alpha, fallback=report["fallback"][arm],
            risk={m: dict(predicted=prediction["p_cv" if m == P else "hinge"],
                          realized=report[m][arm]["mse_ratio"]) for m in metrics})
    jp, jc, dp = report[P][JOINT]["vrf"], report[CV][JOINT]["vrf"], report[P][FREQ]["vrf"]
    passed = (_at_least(jp, .80 if common else 1.20) and _at_least(jc, 3. if common else 2.50)
              and (not common or _at_least(dp, .95)))
    return dict(joint_p=jp, joint_cvar=jc, decoupled_p=dp, routes=route,
                comparisons=comparisons, passed=bool(passed))


def _passed(cells):
    return bool(cells) and all(c["passed"] for c in cells.values())


def _audit_ledgers(items):
    violations, maximum, calls, null_calls, per_arm = 0, 0., 0, 0, {}
    for item in items:
        for cell in item.get("controls", {}).values():
            null_calls += cell["simulator_calls"]
            violations += cell["ru_violations"]
            error = cell["weight_identity_error"]
            per_arm["exact_null"] = max(per_arm.get("exact_null", 0.), error)
            maximum = max(maximum, error)
        for panel in item.get("panels", {}).values():
            for budget, arms in panel.items():
                for arm, rows in arms.items():
                    for row in rows:
                        if arm == ARCHIVE:
                            if row["total_calls"] or row["n_calls_used"]:
                                raise ValueError("Archive-only baseline used a target call")
                            continue
                        B = int(budget)
                        policies = item["group"] == "rs"
                        if (row["n0"] + row["n2"] != B or row["n_calls_used"] != B
                                or row["total_calls"] != (6 if policies else 1) * B
                                or not 0 <= row["H"] <= row["n0"] or not 0 < row["alpha_eff"] <= 1):
                            raise ValueError("Invalid replay ledger")
                        calls += row["total_calls"]
                        error = max(abs(row["p_raw"] + row["target_frac_zero_is"] - row["mean_weight"]),
                                    row["weight_identity_error"])
                        per_arm[arm] = max(per_arm.get(arm, 0.), error)
                        maximum = max(maximum, error)
                        pairs = (zip(row["policy_cvar"], row["policy_cvar_upper"], strict=True)
                                 if policies else [(row[CV], row["cvar_upper"])])
                        violations += max(row["ru_violations"], sum(
                            not gates.check_replay_ru_inequality(x, y) for x, y in pairs))
    return dict(violations=violations, max_weight_identity_error=maximum, null_calls=null_calls,
                by_arm=per_arm, physical_target_calls=calls, passed=violations == 0 and maximum < 1e-12)


def scorecard(items, archives, cfg):
    """Reduce a complete ordered plan. The runner authenticates each plan entry first."""
    from .angle_sweep import ANGLES, angle_inference, prediction_row

    seed, draws = cfg["seeds"]["master"], cfg["bootstraps"]
    integrity = _integrity_gate(items, cfg)
    if not integrity["coverage"]["passed"]:
        gates_out = {f"S2-{i}": dict(passed=False, status="incomplete integrity family")
                     for i in range(2, 6)}
        gates_out["S2-1"] = integrity
        gates_out["S2-5"]["nulls"] = {}
        return dict(gates=gates_out, panels={}, all_passed=False)
    basis, objective, decisions, safety = {}, {}, {}, {}
    panels, contrasts, primary, predictions, nulls = {}, {}, {}, [], {}
    for item in items:
        if item["group"] == "null":
            for name, cell in item["controls"].items():
                if (cell["orthogonality"] >= 1e-12 or cell["cp_lcl95"] < .95
                        or max(cell["analytical_upper"].values()) >= 1.25
                        or max(cell["ratios"].values()) > 1.25 or not cell["invariance"]):
                    cell["passed"] = False
                nulls[f'{item["regime"]}/{item["index"]}/{name}'] = cell
    for regime in REGIMES:
        fitted = archives[regime]
        for group in ("scalar", "rs", "shift", "angle"):
            group_items = [x for x in items if x["regime"] == regime and x["group"] == group]
            if not group_items:
                continue
            refs = [x["reference"] for x in group_items]
            # Common seeds keep the two grid operating regimes and all angles and
            # budgets paired. The reference draw for a task is reused everywhere.
            bootstrap = [seed, int(regime == SUPPLY), ("scalar", "rs", "shift", "angle").index(group)]
            for angle in ANGLES if group == "angle" else (0,):
                for B in [256] if group == "rs" else cfg["budgets"]:
                    key = f"{regime}/{group}/{angle}/{B}"
                    rows = [x["panels"][str(angle)][str(B)] for x in group_items]
                    if group == "rs":
                        decisions[regime], contrasts[regime] = _decisions(
                            rows, refs, fitted["calibration"]["tolerance"], draws, bootstrap)
                        continue
                    report, risk = _performance(rows, refs, bootstrap, draws)
                    panels[key] = report
                    if group == "scalar":
                        route = fitted["decision"]["routes"][str(B)]
                        service = _objective_report(report, route, regime == COMMON)
                        report["predicted_vs_realized"] = service["comparisons"]
                        if B == 256:
                            primary[regime] = risk[CV]
                            basis[regime] = _basis(risk[CV], fitted["decision"]["selection_supported"])
                            basis[regime]["selected"] = fitted["decision"]["selected"]
                            objective[regime] = service
                    if group == "shift" or angle == 90:
                        safety[key] = _safety(report)
                    if group == "angle" and B == 256:
                        predictions.extend(prediction_row(t, angle, r[AUTO], r[MC], ref["cvar"], seed=seed)
                                           for t, (r, ref) in enumerate(zip(rows, refs, strict=True)))

    angle = angle_inference(predictions, [seed, 91], draws)
    for row in predictions:
        del row["bank_labels"]
    family = {a: sum(w * primary[r][a] for r, w in zip(REGIMES, (.25, .25, .50)))
              for a in primary[RARE]}
    aggregate = {a: _summary(_divide(1., risk)) for a, risk in family.items()}
    ranking = sorted((a for a in aggregate if a not in (*GRID, FREQ, SEVERITY)),
                     key=lambda a: -(aggregate[a]["estimate"] or 0))
    normalized = {a: _summary((contrasts[RARE][a] + contrasts[SUPPLY][a]) / 2)
                  for a in contrasts[RARE] if a not in (AUTO, SEVERITY)}
    supported = all(cell["selection_supported"] for cell in basis.values())
    gates_out = {
        "S2-1": integrity,
        "S2-2": dict(regimes=basis, family_vrf=aggregate, ranking=ranking,
                     family_comparisons=_basis(family, supported),
                     inference="Conditional on three fitted archives", passed=_passed(basis)),
        "S2-3": dict(regimes=objective, separate_budget="2B", joint_budget="B", passed=_passed(objective)),
        "S2-4": dict(regimes=decisions, normalized=normalized,
                     exact_ties=[a for a, v in normalized.items() if v["ci95"] == [0., 0.]],
                     strict_dominance=all(v["ci95"] is not None and v["ci95"][1] < 0
                                          for v in normalized.values()),
                     passed=_passed(decisions)),
        "S2-5": dict(nulls=nulls, shifts_and_endpoint=safety, prediction=angle, prediction_rows=predictions,
                     passed=_passed(nulls) and _passed(safety) and angle["passed"]),
    }
    return dict(gates=gates_out, panels=panels, all_passed=_passed(gates_out))
