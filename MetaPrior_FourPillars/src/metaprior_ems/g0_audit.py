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
from scipy.stats import nct, t
from scipy.optimize import brentq

from metaprior_sivar.baselines import HORIZONS, direct_budget
from metaprior_sivar.metrics import batch_risk, panel_risk, paired_gains, sample
from metaprior_sivar.sivar_race import SIVARRace
from metaprior_sivar.streams import Stream
from .data_custodian import SHIFT, origin_ids
from .menu_and_features import build_context, fit_reference
from .simulator import EMSEvaluator, c_available

TOLERANCES = {"arrivals": .15, "median": .15, "p90": .20, "p95": .25}
# One nominal, uniform SAA, adaptive top-proxy, neighbor, GP, cold full fit,
# and five locked residual entrants (zero, two mean-scale and two ES).
DIRECT_PAID = 10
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

    Float64 scalar plus patient value/weight pairs for uncompressed trace retention.
    With streaming, retain three float64 summary fields per distinct policy.
    """
    if (calls_per_second <= 0 or distinct < 1 or patients_per_trace < 1
            or stress_cases < 0 or not 1 <= stress_distinct <= 3):
        raise ValueError("positive throughput, decision and patient counts required")
    if online_calls is None:
        # Persistent H64, direct grid, primary and ten G2/secondary fits.
        online_calls = 10*256 + sum(b + direct_budget(b, 64) +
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
    results, calls = {}, 0
    for start in range(0, len(unique), 2):
        ids = unique[start:start+2]
        panels = [evaluator.eval_batch(c, ids, k) for k in keys]
        calls += sum(p.calls_charged for p in panels)
        for i, idx in enumerate(ids):
            (a, wa), (b, wb) = (sample(panel, i) for panel in panels)
            results[idx] = panel_risk(a, b, weights_a=wa, weights_b=wb)
        del panels
    if calls != len(unique)*2*rows:
        raise RuntimeError("truth ledger mismatch")
    return results, calls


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
    """Quarterly held-forward check. Historical timings never enter the generator."""
    actual, predicted = [], []
    validation = data.validation_days
    if not validation:
        raise ValueError("missing Q4 validation")
    for day in validation:
        actual.append((day, day.response[day.scored_high]))
        c = build_context(data, day.date, reference=reference, allow_confirmation=False)
        library = c.policy_metadata["library"]
        if any(d.date >= "2021-10-01" for d in library.days):
            raise PermissionError("validation leak")
        keys = Stream("p4v2-g0", "ems", day.date, 0, "unweighted").keys(4 if mini else 32)
        result = evaluator.eval_batch(c, [c.incumbent_idx], keys, mode="uniform")
        for day_idx, (y, _) in zip(result.aux_metrics["day_index"], result.weighted_ru_data[0]):
            predicted.append((library.days[day_idx], y))
    truth, forecast = (_summarize_days(days, data.borough) for days in (actual, predicted))
    errors = {k: abs(forecast[k]-truth[k])/truth[k] for k in TOLERANCES}
    return dict(observed=truth, forecast=forecast, relative_errors=errors,
                tolerances=TOLERANCES, passed=all(errors[k] <= v for k, v in TOLERANCES.items()),
                dates=[d.date for d in validation], calls=len(predicted))


def _headroom(c, evaluator, mini):
    if c.split != "source":
        raise PermissionError("G0 headroom is source-only")
    by_proxy = np.argsort(c.proxy_scores, kind="stable")
    gen = Stream("p4v2-g0", "ems", c.origin_id, 0, "diverse").generator()
    n = 4 if mini else 64
    ids = np.r_[by_proxy[:n], gen.choice(by_proxy[n:], n, replace=False)]
    keys = Stream("p4v2-g0", "ems", c.origin_id, 0, "selection").keys(8 if mini else 128)
    batch = evaluator.eval_batch(c, ids, keys)
    candidate = int(ids[np.argmin(batch_risk(batch))])
    risks, calls = truth_panels(c, evaluator, [candidate, c.incumbent_idx], 0,
                                16 if mini else TRUTH_ROWS, study_id="p4v2-g0")
    gains = paired_gains(risks[candidate], risks[c.incumbent_idx],
                         identical=candidate == c.incumbent_idx)
    return dict(origin=c.origin_id, selected=candidate, incumbent=c.incumbent_idx,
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
    warm, trials = (1, 2) if mini else (20, 200)
    caps = {}
    for b in (128, 256):
        durations = []
        for i in range(warm+trials):
            start = perf_counter()
            context = build_context(data, c.origin_id, reference=ref)
            keys = Stream("p4v2-g0", "ems", c.origin_id, i, "canary").keys(b//8)
            ids = np.argsort(context.proxy_scores, kind="stable")[:8]
            evaluator.eval_batch(context, ids, keys)
            if i >= warm:
                durations.append(perf_counter()-start)
        caps[str(b)] = float(np.quantile(durations, .95))
    return dict(warmups=warm, trials=trials, p95_seconds=caps,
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
    prefix_ok = (np.array_equal(c.features, prefix.features)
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
    headroom = [_headroom(build_context(data, o, reference=ref), ev, mini)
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
    g0_calls = (validation["calls"] + before.calls_charged + after.calls_charged
                + sum(r.calls_charged for r in ledgers) + canary["calls"]
                + sum(x["selection_calls"]+x["scoring_calls"] for x in headroom))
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
                load_q75=data.high_load_threshold, source_origins=source, fleet=data.fleet,
                resource_assumptions=dict(patients_per_trace=n, unit="float64",
                    roster="all fixed-call arms plus four stress strata and separate timed allowance",
                    stress="three full strata and 12 high-load origins assumed, two distinct outputs",
                    storage="truth trace or three-number summary payload only, excludes JSON overhead",
                    cpu="single-thread policy paths, excludes fitting and I/O, timed arms at cap"),
                projections={str(k): resource_estimate(cps, distinct=k, patients_per_trace=n,
                               stress_cases=3*48+12, clock_seconds_per_origin=clock)
                             for k in (1, 20)},
                checks_passed=bool(validity), passed=bool(validity and not data.synthetic))
    info["manifest_sha256"] = digest(info)
    return info
