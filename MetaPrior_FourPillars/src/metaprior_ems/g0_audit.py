"""Source-only validity audit, independent headroom diagnostic and cost model."""
from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.stats import nct, rankdata, t
from scipy.optimize import brentq

from metaprior_sivar.baselines import HORIZONS, IncumbentNeighborDuel, direct_budget
from metaprior_sivar.decoder import ResearchLedger
from metaprior_sivar.metrics import batch_risk, panel_risk, paired_gains, sample
from metaprior_sivar.protocol import freeze_permutation, hardware_metadata
from metaprior_sivar.sivar_race import SIVARRace, ridge_predict
from metaprior_sivar.streams import Stream
from .data_custodian import FIT_END, HOLDOUT, SHIFT, _fit_prefix, origin_ids
from .menu_and_features import build_context, fit_reference
from .simulator import EMSEvaluator, c_available

TOLERANCES = {"arrivals": .15, "median": .15, "p90": .20, "p95": .25}
# Paid SAA, adaptive top-proxy, neighbor, GP, cold full fit, optimal design,
# and five locked residual entrants (zero, two mean-scale and two ES).
DIRECT_PAID = 11
TRUTH_ROWS = 4096


def code_hash():
    package = Path(__file__).resolve().parent
    files = [path for root in (package, package.parent/"metaprior_sivar")
             for path in root.iterdir() if path.suffix in (".py", ".c")]
    files.extend((package.parents[1]/"scripts").glob("run_ems_*.py"))
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def _scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unexpected audit type {type(value).__name__}")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, default=_scalar).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False, default=_scalar) + "\n")
    tmp.replace(path)


def resource_estimate(calls_per_second, *, distinct=20, patients_per_trace=1, origins=48,
                      truth_rows=TRUTH_ROWS, online_calls=None, archive_calls=6144,
                      stress_cases=0, stress_distinct=2, clock_seconds_per_origin=0.):
    """Exact path counts given declared unique outputs. Time and bytes are scenarios.

    Count paid stress selections only. High load reuses the primary and shares
    ordinary panels with the permuted selection. The stress term bounds truth
    costs before subtracting any further base-panel cache hits.
    Float64 scalar plus patient value/weight pairs for uncompressed trace retention.
    With streaming, retain three float64 summary fields per distinct policy.
    """
    if (calls_per_second <= 0 or distinct < 1 or patients_per_trace < 1
            or stress_cases < 0 or not 1 <= stress_distinct <= 3):
        raise ValueError("positive throughput, decision and patient counts required")
    if online_calls is None:
        # Persistent H64, direct grid, primary and fourteen G2/secondary fits.
        online_calls = 14*256 + sum(b + direct_budget(b, 64) +
            DIRECT_PAID*sum(direct_budget(b, h) for h in HORIZONS) for b in (128, 256))
    result = {}
    for replays in (16, 80):
        outputs = replays * (origins*distinct + stress_cases*stress_distinct)
        truth = outputs * 2 * truth_rows
        ordinary = replays*stress_cases*stress_distinct*truth_rows
        online = replays * (origins*online_calls + stress_cases*(128+256))
        archive = replays * archive_calls
        total = truth + online + archive + ordinary
        timed = replays*origins*clock_seconds_per_origin/3600
        critical = t.ppf(.975, replays-1)
        mde = brentq(lambda d: nct.sf(critical, replays-1, d*np.sqrt(replays))-.8, 0, 5)
        result[str(replays)] = dict(replays=replays, origins=origins, distinct=distinct,
            truth_calls=truth, archive_calls=archive, online_calls=online, total_calls=total,
            stress_cases_per_replay=stress_cases, distinct_per_stress=stress_distinct,
            ordinary_calls=ordinary, kernel_cpu_hours=total/calls_per_second/3600,
            additional_clock_hours=timed, projected_cpu_hours=total/calls_per_second/3600+timed,
            retained_truth_bytes=truth*(8+16*patients_per_trace),
            summary_payload_bytes=outputs*24, mde_in_replay_sd=mde)
    return result


def truth_panels(c, evaluator, policies, replay_id, rows=TRUTH_ROWS, *, study_id="p4v2"):
    """One independent pair per unique decision in this origin and replay.

    Chunk by policies to bound memory on high-volume shifts. Keys are common.
    """
    unique = sorted(set(int(i) for i in policies))
    keys = [Stream(study_id, "ems", c.origin_id, replay_id, "truth-"+role).keys(rows)
            for role in ("A", "B")]
    results = {}
    with ResearchLedger() as ledger:
        for start in range(0, len(unique), 2):
            ids = unique[start:start+2]
            panels = [ledger.buy(evaluator, c, ids, k) for k in keys]
            for i, idx in enumerate(ids):
                (a, wa), (b, wb) = (sample(panel, i) for panel in panels)
                results[idx] = panel_risk(a, b, weights_a=wa, weights_b=wb)
            del panels
        if ledger.calls != len(unique)*2*rows:
            raise RuntimeError("truth ledger mismatch")
    return results, ledger.calls


def _summarize_days(days, borough):
    counts, times, zones, peaks = [], [], [], []
    for day, response in days:
        mask = day.scored_high
        counts.append(day.high_count)
        z = day.zone[mask]
        valid = np.isfinite(response)
        times.extend(response[valid])
        zones.extend(borough[z[valid]])
        # Peak number of distinct zones simultaneously active in a half hour.
        bins = (day.arrival[mask]-SHIFT)//1800
        peaks.append(max(len(np.unique(z[bins == i])) for i in range(16)))
    if not times:
        raise ValueError("no valid held-forward high-priority responses")
    median, p90, p95 = np.quantile(times, (.5, .9, .95))
    by_area = {str(b): float(np.median(np.array(times)[np.array(zones)==b]))
               for b in sorted(set(zones))}
    return dict(arrivals=float(np.mean(counts)), median=float(median), p90=float(p90),
                p95=float(p95), borough_median=by_area,
                disparity=max(by_area.values())-min(by_area.values()),
                peak_cooccurrence=float(np.mean(peaks)))


def validate(data, reference, evaluator, *, mini=False):
    """Quarterly held-forward check sharing the menu and keys across sensitivities."""
    engines = {
        "primary": evaluator,
        "fleet_minus_10": EMSEvaluator(fleet_factor=.9),
        "fleet_plus_10": EMSEvaluator(fleet_factor=1.1),
        "offload_15": EMSEvaluator(offload_mean=15),
        "offload_40": EMSEvaluator(offload_mean=40),
        "unlimited_servers": EMSEvaluator(unlimited_servers=True),
    }
    actual, predicted = [], {name: [] for name in engines}
    validation = data.validation_days
    dates = [(HOLDOUT + timedelta(days=i)).isoformat() for i in range(92)]
    if [day.date for day in validation] != dates:
        raise ValueError("expected all 92 Q4 validation dates in order")
    if data.audit.get("fit_end") != FIT_END.isoformat():
        raise PermissionError("EMS fitted inputs do not satisfy the 28-day release lag")
    for day in validation:
        actual.append((day, day.response[day.scored_high]))
        c = build_context(data, day.date, reference=reference)
        library = c.policy_metadata["library"]
        if any(d.date >= HOLDOUT.isoformat() for d in library.days):
            raise PermissionError("validation leak")
        keys = Stream("p4v2-g0", "ems", day.date, 0, "unweighted").keys(4 if mini else 32)
        for name, engine in engines.items():
            result = engine.eval_batch(c, [c.incumbent_idx], keys, mode="uniform")
            for index, (y, _) in zip(result.aux_metrics["day_index"], result.weighted_ru_data[0]):
                predicted[name].append((library.days[index], y))
    truth = _summarize_days(actual, data.borough)
    def score(days):
        forecast = _summarize_days(days, data.borough)
        errors = {k: abs(forecast[k]-truth[k])/truth[k] for k in TOLERANCES}
        return dict(forecast=forecast, relative_errors=errors,
                    passed=all(errors[k] <= v for k, v in TOLERANCES.items()), calls=len(days))

    results = {name: score(days) for name, days in predicted.items()}
    primary = results.pop("primary")
    return dict(observed=truth, tolerances=TOLERANCES, dates=dates, **primary,
                sensitivities=results, total_calls=sum(map(len, predicted.values())))


def _rewire(links):
    """Seeded double-edge swaps on the feature graph only. Keep physical routing fixed."""
    edges = list(links)
    gen = Stream("p4v2-g0", "ems", "geometry", 0, "rewire").generator()
    for _ in range(10 * len(edges)):
        i, j = gen.choice(len(edges), 2, replace=False)
        a, b = edges[i]
        x, y = edges[j]
        if len({a, b, x, y}) < 4:
            continue
        if gen.integers(2):
            x, y = y, x
        left, right = tuple(sorted((a, x))), tuple(sorted((b, y)))
        if left not in edges and right not in edges:
            edges[i], edges[j] = left, right
    if set(edges) == set(links):
        raise ValueError("corridor rewiring produced the original graph")
    return tuple(sorted(edges))


def _rank_quality(truth, fitted):
    """Held-out rank correlation and top-quartile precision, lower is better."""
    n = max(1, len(truth)//4)
    top = [set(np.argsort(x, kind="stable")[:n]) for x in (truth, fitted)]
    rho = (float(np.corrcoef(rankdata(truth), rankdata(fitted))[0, 1])
           if np.ptp(truth) and np.ptp(fitted) else None)
    return dict(spearman=rho, precision_at_quartile=len(top[0] & top[1])/n)


def _graph_controls(c, rewired, evaluator, ids, test, keys, gen):
    """Fit on disjoint sites and paths. The first half of test sites are proxy neighbors."""
    if not all(np.array_equal(c.policy_metadata[k], rewired.policy_metadata[k])
               for k in ("stock", "reserve", "trigger")):
        raise ValueError("rewiring must change only the feature graph")
    train = gen.choice(np.setdiff1d(np.arange(c.menu_size), ids), len(ids), replace=False)
    train_keys = Stream("p4v2-g0", "ems", c.origin_id, 0, "ranking-fit").keys(len(keys))
    main = [j for j, name in enumerate(c.feature_names) if not name.startswith("corridor_")]
    width = min(c.features.shape[1], rewired.features.shape[1])
    designs = dict(physical=c.features[:, :width], main_effects=c.features[:, main],
                   rewired=rewired.features[:, :width])
    results, calls = {}, 0
    for name, engine in (("mutual_aid", evaluator), ("no_mutual_aid", EMSEvaluator(mutual_aid=False))):
        train_batch = engine.eval_batch(c, train, train_keys)
        calls += train_batch.calls_charged
        if name == "no_mutual_aid":
            test = engine.eval_batch(c, ids, keys)
            calls += test.calls_charged
        def targets(batch):
            return np.column_stack((batch.scalar_losses.var(1, ddof=1), batch_risk(batch)))
        y, truth = targets(train_batch), targets(test)
        results[name] = {}
        for label, x in designs.items():
            fit = ridge_predict(x, train, y)[ids]
            results[name][label] = {
                scope: {metric: _rank_quality(truth[:n, j], fit[:n, j])
                        for j, metric in enumerate(("variance", "cvar"))}
                for scope, n in (("all", len(ids)), ("proxy_neighborhood", len(ids)//2))}
    return dict(results=results, additional_calls=calls, train_sites=len(train),
                held_out_sites=len(ids), graph_columns=width)


def _headroom(c, rewired, evaluator, mini):
    if c.split != "source":
        raise PermissionError("G0 headroom is source-only")
    by_proxy = np.argsort(c.proxy_scores, kind="stable")
    gen = Stream("p4v2-g0", "ems", c.origin_id, 0, "diverse").generator()
    n = 4 if mini else 64
    ids = np.r_[by_proxy[:n], gen.choice(by_proxy[n:], n, replace=False)]
    keys = Stream("p4v2-g0", "ems", c.origin_id, 0, "selection").keys(8 if mini else 128)
    batch = evaluator.eval_batch(c, ids, keys)
    scores = batch_risk(batch)
    candidate = int(ids[np.argmin(scores)])
    nearby = int(ids[np.argmin(scores[:n])])
    controls = _graph_controls(c, rewired, evaluator, ids, batch, keys, gen)
    risks, calls = truth_panels(c, evaluator, [candidate, nearby, c.incumbent_idx], 0,
                                16 if mini else TRUTH_ROWS, study_id="p4v2-g0")
    gains = paired_gains(risks[candidate], risks[c.incumbent_idx],
                         identical=candidate == c.incumbent_idx)
    restricted = paired_gains(risks[nearby], risks[c.incumbent_idx],
                              identical=nearby == c.incumbent_idx)
    return dict(origin=c.origin_id, selected=candidate, incumbent=c.incumbent_idx,
                proxy_neighborhood=dict(size=n, selected=nearby, g_minus=restricted.g_minus,
                                        g_ord=restricted.g_ord),
                ranking_controls=controls,
                g_minus=gains.g_minus, g_ord=gains.g_ord, selection_calls=batch.calls_charged,
                scoring_calls=calls, fingerprint_count=len(np.unique(
                    batch.aux_metrics["fingerprint"], axis=0)),
                relocation_count=int(batch.aux_metrics["relocations"].sum()),
                cross_zone_fraction=float(batch.aux_metrics["spillovers"].sum() /
                                          max(1, batch.aux_metrics["dispatch_count"].sum())),
                effective_days=c.policy_metadata["library"].effective_days,
                fallback=c.policy_metadata["library"].fallback)


def _canary(data, c, ref, evaluator, mini):
    """Time complete direct batch trials including common menu construction."""
    warm, trials = (2, 12) if mini else (20, 200)
    caps = {}
    for b in (128, 256):
        durations = []
        for i in range(warm+trials):
            start = perf_counter()
            context = build_context(data, c.origin_id, reference=ref)
            # The named direct rule buys two policies on B/2 common shifts,
            # including both weighted RU scores and the final tie decision.
            result = IncumbentNeighborDuel().run(context, evaluator, b, replay_id=i,
                                                 study_id="p4v2-g0-canary")
            if result.fallback or result.calls_charged != b:
                raise RuntimeError("incomplete G0 direct canary")
            if i >= warm:
                durations.append(perf_counter()-start)
        caps[str(b)] = float(np.quantile(durations, .95))
    return dict(warmups=warm, trials=trials, p95_seconds=caps,
                method="IncumbentNeighborDuel", includes_setup=True, includes_ru=True,
                calls=(warm+trials)*(128+256))


def run_g0(data, *, mini=None):
    if mini is None:
        mini = data.synthetic
    if mini and not data.synthetic:
        raise ValueError("reduced audit is fixture-only")
    ref = fit_reference(data)
    ev = EMSEvaluator()
    validation = validate(data, ref, ev, mini=mini)
    source = origin_ids("source")
    c = build_context(data, source[0], reference=ref)
    cutoff = (date.fromisoformat(c.origin_id)-timedelta(days=28)).isoformat()
    truncated = replace(data, days={k:d for k,d in data.days.items() if k <= cutoff})
    prefix = build_context(truncated, c.origin_id, reference=ref)
    # Refit on the first validation prefix independently of the later source
    # library test. In particular this reconstructs the feature reference.
    early = _fit_prefix(data)
    full_oct = build_context(data, HOLDOUT.isoformat(), reference=ref)
    early_oct = build_context(early, HOLDOUT.isoformat(), reference=fit_reference(early))
    prefix_ok = (early.audit["source_vintage"]["model_sha256"]
                 == data.audit["source_vintage"]["model_sha256"]
                 and np.array_equal(full_oct.features, early_oct.features)
                 and np.array_equal(full_oct.proxy_scores, early_oct.proxy_scores)
                 and np.array_equal(c.features, prefix.features)
                 and np.array_equal(c.proxy_scores, prefix.proxy_scores)
                 and all(np.array_equal(c.policy_metadata[k], prefix.policy_metadata[k])
                         for k in ("stock", "reserve", "trigger")))
    ids = [c.incumbent_idx, 512, 1024, 1536]
    keys = Stream("p4v2-g0", "ems", c.origin_id, 0, "order").keys(8 if mini else 128)
    before = ev.eval_batch(c, ids, keys)
    after = ev.eval_batch(c, ids[::-1], keys[::-1])
    diff = float(abs(before.scalar_losses-after.scalar_losses[::-1, ::-1]).max())
    identical = all(np.array_equal(y, yy) and np.array_equal(w, ww)
                    for row, other in zip(before.weighted_ru_data, after.weighted_ru_data[::-1])
                    for (y, w), (yy, ww) in zip(row, other[::-1]))
    warm = bool(np.all(np.ptp(before.aux_metrics["warm_fingerprint"], axis=0) == 0))
    ledgers = [SIVARRace(range(4)).run(c, ev, b, study_id="p4v2-g0") for b in (64,128,256)]
    balanced = all(r.fallback is None and r.calls_charged == b
                   for r,b in zip(ledgers, (64,128,256)))
    alternate = replace(data, corridors=_rewire(data.corridors))
    graph_ref = fit_reference(alternate)
    headroom = [_headroom(build_context(data, o, reference=ref),
                          build_context(alternate, o, reference=graph_ref), ev, mini)
                for o in source[::12 if mini else 6]]
    diversity = (all(item["fingerprint_count"] > 1 for item in headroom)
                 and any(item["relocation_count"] > 0 for item in headroom))
    canary = _canary(data, c, ref, ev, mini)
    cps = (before.calls_charged+after.calls_charged)/(before.wall_seconds+after.wall_seconds)
    n = int(np.ceil(np.mean(before.aux_metrics["high_count"])))
    validity = (validation["passed"] and c_available() and balanced and warm and identical
                and diff == 0 and diversity and prefix_ok)
    # Clock calls are uncapped. Substitute throughput for unknown archive CPU.
    clock = sum((2*DIRECT_PAID + 6)*cap + (DIRECT_PAID+3)*6144/cps/64
                for cap in canary["p95_seconds"].values())
    g0_calls = (validation["total_calls"] + before.calls_charged + after.calls_charged
                + sum(r.calls_charged for r in ledgers) + canary["calls"]
                + sum(x["selection_calls"] + x["scoring_calls"]
                      + x["ranking_controls"]["additional_calls"] for x in headroom))
    info = dict(code_hash=code_hash(), data=data.audit, synthetic=data.synthetic,
                source_vintage=data.audit.get("source_vintage"),
                calibration=validation, online_calls=[r.calls_charged for r in ledgers],
                calls_conserved=balanced, crn_max_abs_diff=diff, weighted_identical=identical,
                common_warmup=warm, prefix_invariant=prefix_ok, total_g0_calls=g0_calls,
                distinct_behavior=diversity, source_headroom=headroom,
                recommend_futility=bool(np.mean([d["g_minus"] for d in headroom]) < 15),
                backend=before.aux_metrics["backend"], calls_per_second=cps, canary=canary,
                cpu=platform.processor() or platform.machine(), numpy=np.__version__,
                features=c.feature_names, diagnostics=c.policy_metadata["diagnostics"],
                support_permutation=freeze_permutation("ems", c.feature_names),
                hardware=hardware_metadata(), rewired_links=alternate.corridors,
                load_q75=data.high_load_threshold, source_origins=source, fleet=data.fleet,
                resource_assumptions=dict(patients_per_trace=n, unit="float64",
                    roster="all fixed-call arms plus four stress strata and separate timed allowance",
                    stress="three paid stresses, two outputs per law, high load reuses primary",
                    storage="truth trace or three-number summary payload only, excludes JSON overhead",
                    cpu="single-thread policy paths, excludes fitting and I/O, timed arms at cap"),
                projections={str(k): resource_estimate(cps, distinct=k, patients_per_trace=n,
                               stress_cases=3*48, clock_seconds_per_origin=clock)
                             for k in (1, 20)},
                checks_passed=bool(validity), passed=bool(validity and not data.synthetic))
    info["manifest_sha256"] = digest(info)
    return info
