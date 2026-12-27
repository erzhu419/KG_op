"""Source-only plausibility, mechanism and cost checks for the hedging track.

The diagnostic search covers all 24 source origins. It uses 64 proxy leaders
and a fixed grid of 16 indices per stratum plus the static rule. No selection
loss enters the independent headroom estimate. Failure to find headroom in
this subset cannot establish an upper bound on what any search could gain.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter, process_time

import numpy as np
import scipy

from . import data_custodian as data
from .adapter import book_outcomes as _book, frozen_reference, sampled_paths
from .checkpoints import checkpoint
from .menu_and_features import build_menu
from .planning import (BUDGETS, DIRECT, MAX_OUTPUTS, TRUTH_ROWS, minimum_detectable_gain,
                       resource_plan, source_canary)
from .simulator import _FLAGS, simulate_batch, simulate_reference
from .whitebox_controls import benchmark_enumeration, empirical_cvar


SELECTION_ROWS = 160
VALIDATION_ROWS = 1024
BLOCK_MEANS = (10, 5, 20)
VOL_FILTERS = (data.VOL_FILTER, "none")
CALIBRATION_LIMIT = .25
REFINEMENT = "calibration_refinement_1998"
HELD_FORWARD = "held_forward_1999_2000"
VALIDATION_STREAMS = {REFINEMENT: "g0-1998", HELD_FORWARD: "g0-1999-2000"}
ABLATIONS = {
    "no_bands": {"bands": False},
    "no_stop": {"stops": False},
    "no_margin": {"liquidation": False},
    "no_fees": {"cost_multiplier": 0.0},
    "no_fees_or_margin": {"cost_multiplier": 0.0, "liquidation": False},
}
TRIGGERS = ("band_breach", "voluntary_stop", "margin_breach")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def code_hashes():
    root = Path(__file__).resolve().parent
    scripts = root.parents[1] / "scripts"
    files = [*root.glob("*.py"), *root.glob("*.c"), *scripts.glob("run_hedging_*.py"),
             *(root.parent / "metaprior_sivar").glob("*.py")]
    return {str(f.relative_to(root.parents[1])): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(files)}


def _book_metrics(draws):
    daily, dd, terminal = (np.concatenate(x) for x in zip(*draws))
    return dict(annualized_vol=float(daily.std(ddof=1) * np.sqrt(252)),
                mean_abs_daily=float(abs(daily).mean()),
                daily_q05=float(np.quantile(daily, .05)),
                daily_loss_es95=float(empirical_cvar(-daily)),
                mean_max_drawdown=float(dd.mean()),
                loss_q95_60d=float(np.quantile(terminal, .95)))


def _validation_forecasts(panel, dates, actual, observed, vol_filter):
    stream = VALIDATION_STREAMS[REFINEMENT if dates[0].split == "validation" else HELD_FORWARD]
    forecasts = {}
    for length in BLOCK_MEANS:
        draws = []
        by_origin = {}
        for o, realized in zip(dates, actual):
            past = data.history(panel, o)
            origin_draws = []
            for start in range(0, VALIDATION_ROWS, 128):
                paths = sampled_paths(past, o.origin_id, stream,
                                      range(start, min(start + 128, VALIDATION_ROWS)), length,
                                      vol_filter=vol_filter)
                origin_draws.append(_book(paths))
            by_origin[o.origin_id] = dict(
                last_observation=str(panel.dates[o.index - data.EMBARGO - 1]),
                observed=_book_metrics([realized]), simulated=_book_metrics(origin_draws),
            )
            draws.extend(origin_draws)
        simulated = _book_metrics(draws)
        errors = {k: abs(observed[k] / simulated[k] - 1)
                  for k in ("annualized_vol", "mean_abs_daily")}
        forecasts[str(length)] = dict(
            simulated=simulated, relative_error=errors, by_origin=by_origin,
            observed_minus_simulated={k: observed[k] - simulated[k] for k in observed},
            realized_daily_exceedance=float(np.mean(
                np.concatenate([block[0] for block in actual]) < simulated["daily_q05"])),
            passed=max(errors.values()) <= CALIBRATION_LIMIT,
        )
    return forecasts


def _validate_period(panel, dates, label):
    """Pair the two filters by draw and gate all three primary block means."""
    actual = [_book(panel.rows[None, o.index:o.index + data.SESSIONS]) for o in dates]
    observed = _book_metrics(actual)
    forecasts = {v: _validation_forecasts(panel, dates, actual, observed, v)
                 for v in VOL_FILTERS}
    primary = forecasts[data.VOL_FILTER]
    return dict(label=label, origins=[o.origin_id for o in dates], observed=observed,
                paths_per_origin=VALIDATION_ROWS, vol_filter=data.VOL_FILTER,
                by_block_mean=primary, by_vol_filter=forecasts,
                passed=all(case["passed"] for case in primary.values()))


def validate_1998(panel):
    """Calibration refinement after the unfiltered and dynamic EWMA failures."""
    result = _validate_period(panel, data.origins(panel, "validation"), REFINEMENT)
    result["selection_history"] = (
        "Unfiltered and dynamic EWMA forecasts both failed the 1998 volatility screen. "
        "These outcomes informed the choice of a fixed forward volatility forecast."
    )
    return result


def _held_forward_origins(panel):
    """Quarterly source checks without changing the 24-origin archive calendar."""
    if panel.dates[-1] >= np.datetime64("2011-01-01"):
        raise ValueError("Held-forward calibration requires a source-only panel")
    dates = []
    for year in (1999, 2000):
        start, end = panel.dates.searchsorted(np.array(
            [f"{year}-01-01", f"{year + 1}-01-01"], dtype="datetime64[D]"))
        if end - start < 4 * data.SESSIONS:
            raise ValueError(f"Insufficient held-forward sessions in {year}")
        for quarter in range(4):
            index = int(start + quarter * data.SESSIONS)
            dates.append(data.Origin(str(panel.dates[index]), "source", index))
    return tuple(dates)


def validate_1999_2000(panel):
    """First held-forward screen with the generator and threshold frozen."""
    return _validate_period(panel, _held_forward_origins(panel), HELD_FORWARD)


def _calibration(panel):
    refinement = validate_1998(panel)
    held = validate_1999_2000(panel)
    # The CLI's compact summary reports the held-forward errors.
    return {REFINEMENT: refinement, HELD_FORWARD: held,
            "vol_filter": data.VOL_FILTER, "by_block_mean": held["by_block_mean"],
            "passed": refinement["passed"] and held["passed"]}


def _uniform_policy():
    return np.repeat([.50 / 12, .02, 1., .20], [12, 12, 12, 1])


def check_nonconvexity(baskets):
    # The illustrative .025 endpoint in §4.1 lies outside the menu. Also test
    # an admissible triple through the actual fee, carry and unwind ledger.
    bands = np.array([.010, .0175, .025])
    fees_bp = .1 * (bands < .02)
    j = min(range(12), key=lambda i: len(baskets[i]))
    path = np.zeros((1, 60, 55))
    path[0, 54, list(baskets[j])] = .30
    policies = np.tile(_uniform_policy(), (3, 1))
    policies[:, 12 + j] = [.005, .010, .015]
    result = simulate_batch(policies, path, baskets, initial_rf=0.)
    loss = result["loss_bp"][:, 0]
    gap = float(loss[1] - (loss[0] + loss[2]) / 2)
    return dict(bands=bands.tolist(), fee_loss_bp=fees_bp.tolist(),
                legal_bands=policies[:, 12 + j].tolist(), legal_losses_bp=loss.tolist(),
                midpoint_gap_bp=gap,
                passed=bool(fees_bp[1] > (fees_bp[0] + fees_bp[2]) / 2 and gap > 0
                            and np.array_equal(result["band_breach"][:, 0], [1, 1, 0])))


def check_accounting(baskets):
    """A closed-form flat ledger, both triggers, and an RF-varying drift path."""
    policy = _uniform_policy()
    paths = np.zeros((4, 60, 55))
    paths[1, 0, :49] = .15
    paths[2, 0, :49] = -.45
    paths[3, :, -1] = np.linspace(.0001, .0002, 60)
    paths[3, :, :49] = .01 * np.sin(np.arange(60 * 49).reshape(60, 49))
    batch = simulate_batch(policy[None], paths, baskets, initial_rf=0.)
    refs = [simulate_reference(policy, p, baskets, initial_rf=0.) for p in paths]
    fee = .00001 + .0005 * (.50 / 12) + .001 * (.50 / 12) ** 2
    expected = 1. - 24 * fee - (.15 + .50) * .005 * 60 / 252
    ledger = max(abs(refs[0]["terminal_wealth"] - expected),
                 max(r["ledger_error"] for r in refs))
    mismatch = max(abs(float(values[0, j]) - r[key])
                   for key, values in batch.items() if key != "fingerprint"
                   for j, r in enumerate(refs))
    return dict(max_conservation_error=ledger, max_kernel_error=mismatch,
                passed=bool(max(ledger, mismatch) <= 1e-12 and refs[1]["margin_breach"]
                            and refs[2]["voluntary_stop"]))


def _diagnostics(out):
    losses = out["loss_bp"]
    # 160 rows give exactly 8 tail paths. Stable order resolves boundary ties.
    worst = np.argsort(-losses, axis=1, kind="stable")[:, :losses.shape[1] // 20]
    triggers = {
        name: dict(overall=float(out[name].mean()),
                   tail=float(np.take_along_axis(out[name], worst, axis=1).mean()))
        for name in TRIGGERS
    }
    return dict(triggers=triggers, mean_fees_bp=float(out["fees"].mean() * 1e4),
                distinct_trade_sequences=len(np.unique(out["fingerprint"], axis=0)),
                distinct_liquidation_patterns=len(np.unique(out["margin_breach"], axis=0)),
                distinct_loss_vectors=len(np.unique(losses, axis=0)))


def truth_gain(losses, *, identical_decision=False):
    """Two shared independent panels of [incumbent, challenger] paths.

    Use the lower RU minimizer, with the other panel supplying its hinge.
    A paired influence estimate approximates scoring noise only, conditional
    on a fixed nominee. It cannot capture archive or nomination variability.
    """
    if identical_decision:
        return dict(ordinary_bp=0., conservative_bp=0., panel_disagreement_bp=0.,
                    paired_score_variance=0.)
    a, b = losses
    minima = empirical_cvar(losses)
    thresholds = np.quantile(losses[:, 1], .95, axis=1, method="inverted_cdf")
    cross = [z + np.maximum(x[1] - z, 0).mean() / .05
             for z, x in zip(thresholds, (b, a))]
    ordinary = minima[:, 0] - minima[:, 1]
    cons = float(minima[:, 0].mean() - np.mean(cross))
    merged = np.concatenate([a, b], axis=1)
    z = np.quantile(merged, .95, axis=1, keepdims=True, method="inverted_cdf")
    scores = z + np.maximum(merged - z, 0) / .05
    return dict(ordinary_bp=float(ordinary.mean()), conservative_bp=cons,
                panel_disagreement_bp=float(abs(ordinary[0] - ordinary[1])),
                paired_score_variance=float(np.var(scores[0] - scores[1], ddof=1)
                                            / scores.shape[1]))


def _fresh_panels(past, origin_id, policies, baskets):
    losses = np.empty((2, len(policies), TRUTH_ROWS))
    start = process_time()
    for i, tag in enumerate(("g0-A", "g0-B")):
        for offset in range(0, TRUTH_ROWS, 128):
            paths = sampled_paths(past, origin_id, tag, range(offset, min(offset + 128, TRUTH_ROWS)))
            out = simulate_batch(policies, paths, baskets, initial_rf=past[-1, -1])
            losses[i, :, offset:offset + 128] = out["loss_bp"]
    elapsed = process_time() - start
    pair = losses if len(policies) == 2 else np.repeat(losses, 2, axis=1)
    return dict(**truth_gain(pair, identical_decision=len(policies) == 1), calls_charged=losses.size, cpu_seconds=elapsed)


def _case(panel, origin, reference, baskets):
    if origin.split != "source":
        raise PermissionError("G0 challenger search is source-only")
    past = data.history(panel, origin)
    menu = build_menu(past, reference)
    proxy = np.argsort(menu.proxy_scores, kind="stable")
    pool = np.unique(np.r_[proxy[:64], np.arange(0, 2048, 32), menu.static_idx])
    policies = menu.policies[pool]
    paths = sampled_paths(past, origin.origin_id, "g0-search", range(SELECTION_ROWS))
    tick = perf_counter()
    start = process_time()
    base = simulate_batch(policies, paths, baskets, initial_rf=past[-1, -1])
    seconds = process_time() - start
    wall = perf_counter() - tick
    risks = empirical_cvar(base["loss_bp"])
    order = np.argsort(risks, kind="stable")
    winner = int(pool[order[0]])
    k = int(np.ceil(len(pool) * .05))
    leaders = np.argsort(menu.proxy_scores[pool], kind="stable")[:k]
    ablations = {}
    for label, options in ABLATIONS.items():
        out = simulate_batch(policies, paths, baskets, initial_rf=past[-1, -1], **options)
        score = empirical_cvar(out["loss_bp"])
        ranking = np.argsort(score, kind="stable")
        ablations[label] = dict(
            **_diagnostics(out), winner_changed=bool(ranking[0] != order[0]),
            winner_idx=int(pool[ranking[0]]), best_cvar_bp=float(score.min()),
            top5_overlap=len(np.intersect1d(order[:k], ranking[:k])) / k,
            changed_path_fraction=float(np.mean(out["loss_bp"] != base["loss_bp"])),
        )
    chosen = list(dict.fromkeys([menu.incumbent_idx, winner]))
    held_out = _fresh_panels(past, origin.origin_id, menu.policies[chosen], baskets)
    return dict(
        origin=origin.origin_id, trailing_vol=float(_book(past[None, -60:])[0].std(ddof=1)),
        menu=menu.metadata, candidates=len(pool), nominal=int(menu.incumbent_idx),
        static=int(menu.static_idx), winner=winner, held_out=held_out,
        top5_proxy_overlap=len(np.intersect1d(order[:k], leaders)) / k,
        selection_cvar_bp=float(risks.min()), **_diagnostics(base),
        ablations=ablations, kernel_cpu_seconds=seconds, kernel_wall_seconds=wall,
        kernel_paths=risks.size * len(paths),
        calls_charged=(1 + len(ablations)) * risks.size * len(paths) + held_out["calls_charged"],
    )


def _summary(cases):
    # Weight each origin equally. The paired scoring variance is illustrative
    # for the 24 fixed source nominees, not the variance of a development run.
    def average(values):
        return float(np.mean(list(values)))

    gains = [c["held_out"] for c in cases]
    ordinary = average(g["ordinary_bp"] for g in gains)
    sd = np.sqrt(sum(g["paired_score_variance"] for g in gains)) / len(gains)
    return dict(
        mean_ordinary_headroom_bp=ordinary,
        mean_conservative_headroom_bp=average(g["conservative_bp"] for g in gains),
        futility_recommended=ordinary < 5.0,
        interpretation="Diagnostic partial search only. No upper bound on attainable improvement.",
        fixed_nominee_scoring_sd_bp=float(sd),
        scoring_only_mde_bp={str(r): minimum_detectable_gain(r, sd) if sd else None for r in (16, 80)},
        mde_scope="80% marginal power over 6.25 bp, scoring noise only on fixed source nominees",
        mean_proxy_overlap=average(c["top5_proxy_overlap"] for c in cases),
        trigger_rates={name: {k: average(c["triggers"][name][k] for c in cases)
                              for k in ("overall", "tail")} for name in TRIGGERS},
        winner_change_rate={k: average(c["ablations"][k]["winner_changed"] for c in cases)
                            for k in ABLATIONS},
        min_distinct_trade_sequences=min(c["distinct_trade_sequences"] for c in cases),
        min_distinct_loss_vectors=min(c["distinct_loss_vectors"] for c in cases),
        trailing_vol_q75=float(np.quantile([c["trailing_vol"] for c in cases], .75)),
    )


def _setup(panel, source, baskets, reference):
    """Run the validation, the source clock and full enumeration once per audit."""
    from metaprior_sivar.protocol import hardware_metadata

    accounting = check_accounting(baskets)
    nonconvex = check_nonconvexity(baskets)
    validation = _calibration(panel)
    # The clock is calibrated before comparisons and frozen into the manifest.
    clock = source_canary(panel, source[0], baskets, reference)
    start = perf_counter()
    past = data.history(panel, source[0])
    menu = build_menu(past, reference)
    setup_seconds = perf_counter() - start
    enumeration = benchmark_enumeration(menu, past, baskets)
    enumeration["zero_call_setup_seconds"] = setup_seconds
    enumeration["including_setup_seconds"] = perf_counter() - start
    return dict(accounting=accounting, nonconvexity=nonconvex, validation=validation,
                clock=clock, enumeration=enumeration, hardware=hardware_metadata())


def run_g0(panel, *, checkpoint_dir=None, shard_index=0, num_shards=1):
    """Checkpoints are keyed by all frozen inputs, including the code and data pins."""
    from metaprior_sivar.protocol import HEDGING_TIMED_EXTRA, freeze_permutation

    if panel.dates[-1] >= np.datetime64("2011-01-01"):
        raise ValueError("G0 requires a custodian view ending in 2010")
    if not 0 <= shard_index < num_shards or (num_shards > 1 and checkpoint_dir is None):
        raise ValueError("Expected a zero-based shard and a shared checkpoint directory")
    source = data.origins(panel, "source")
    baskets = data.frozen_baskets(panel)
    reference = frozen_reference(panel, baskets)
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu = next((line.partition(":")[2].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    manifest = dict(
        code=code_hashes(), data=panel.metadata, reference_sha256=reference.digest,
        environment=dict(cpu=cpu, python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, flags=_FLAGS,
                         gcc=subprocess.check_output(["gcc", "-dumpfullversion"], text=True).strip()),
        baskets=[[panel.industry_names[i] for i in b] for b in baskets],
        validation={REFINEMENT: [o.origin_id for o in data.origins(panel, "validation")],
                    HELD_FORWARD: [o.origin_id for o in _held_forward_origins(panel)]},
        calibration_limit=CALIBRATION_LIMIT,
        vol_filter=data.VOL_FILTER, window=data.WINDOW, embargo=data.EMBARGO,
        ewma_decay=data.EWMA_DECAY, ewma_initial_sigma=data.EWMA_INITIAL_SIGMA,
        volatility_rescaling="fixed origin sigma / historical opening sigma / book residual std",
        support_permutation=freeze_permutation("hedging", reference.feature_names),
        block_mean=10, validation_block_means=BLOCK_MEANS, validation_vol_filters=VOL_FILTERS,
        source=[o.origin_id for o in source],
        development="2011-2017 sessions 1/61/121/181", confirmation="sealed",
        scenario_streams=[*VALIDATION_STREAMS.values(), "p4v2-g0-canary", "g0-search",
                          "g0-A", "g0-B"],
        validation_rows=VALIDATION_ROWS, selection_rows=SELECTION_ROWS, truth_panel_rows=TRUTH_ROWS,
        tie_break="smallest menu index", budgets=BUDGETS,
        controls=(*DIRECT, "nominal", "persistent", *HEDGING_TIMED_EXTRA),
        risk="upper .05 fractional RU of 60-session net terminal loss, initial NAV bp",
    )
    if checkpoint_dir is None:
        setup = _setup(panel, source, baskets, reference)
        cases = [_case(panel, o, reference, baskets) for o in source]
    else:
        root = Path(checkpoint_dir) / digest(manifest)
        setup = checkpoint(root / "setup.json", lambda: _setup(panel, source, baskets, reference))
        files = [root / f"{o.origin_id}.json" for o in source]
        for i in range(shard_index, len(source), num_shards):
            checkpoint(files[i], lambda o=source[i]: _case(panel, o, reference, baskets))
        completed = sum(f.is_file() for f in files)
        if completed != len(source):
            return dict(completed=completed, required=len(source))
        cases = [json.loads(f.read_text()) for f in files]
    clock = setup["clock"]
    manifest["clock"] = clock
    manifest["hardware"] = setup["hardware"]
    accounting, nonconvex = setup["accounting"], setup["nonconvexity"]
    validation, enumeration = setup["validation"], setup["enumeration"]
    summary = _summary(cases)
    manifest["trailing_vol_q75"] = summary["trailing_vol_q75"]
    manifest["validation_sha256"] = digest(validation)
    rate = sum(c["kernel_paths"] for c in cases) / sum(c["kernel_cpu_seconds"] for c in cases)
    truth_rate = (sum(c["held_out"]["calls_charged"] for c in cases)
                  / sum(c["held_out"]["cpu_seconds"] for c in cases))
    estimates = resource_plan(rate, truth_rate)
    estimates["kernel_paths_per_wall_second"] = (
        sum(c["kernel_paths"] for c in cases) / sum(c["kernel_wall_seconds"] for c in cases))
    estimates["all_decisions_distinct"] = resource_plan(rate, truth_rate, MAX_OUTPUTS)
    checks = dict(
        calibration=validation["passed"],
        calibration_refinement_1998=validation[REFINEMENT]["passed"],
        held_forward_1999_2000=validation[HELD_FORWARD]["passed"],
        accounting=accounting["passed"],
        nonconvexity=nonconvex["passed"],
        triggers=all(0 < r["overall"] < 1 for r in summary["trigger_rates"].values()),
        diversity=min(summary["min_distinct_trade_sequences"],
                      summary["min_distinct_loss_vectors"]) > 1,
    )
    passed = all(checks.values())
    return dict(
        passed=passed, eligible_for_dev=passed and not panel.metadata.get("synthetic", True),
        checks=checks, manifest=manifest, manifest_sha256=digest(manifest),
        validation=validation, accounting=accounting, nonconvexity=nonconvex,
        historical_enumeration=enumeration, cases=cases, summary=summary,
        resources=estimates, research_calls=dict(
            selection_ablation_and_scoring=sum(c["calls_charged"] for c in cases),
            canary=sum(v["calls_charged"] for v in clock.values()),
            historical=enumeration["calls_charged"], deterministic_c_paths=7,
            deterministic_python_paths=4,
            unhedged_validation_draws=(sum(map(len, manifest["validation"].values()))
                                       * len(BLOCK_MEANS) * len(VOL_FILTERS) * VALIDATION_ROWS),
        ),
    )
