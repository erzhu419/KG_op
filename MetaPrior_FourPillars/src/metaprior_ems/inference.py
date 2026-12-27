"""Fixed-origin EMS development inference. Only whole replays are independent.

All contrasts are signed as gains, including negative harm. Lower limits on
those contrasts are equivalent to negated upper limits on harm. A checkpoint
cannot establish structural determinism, so sample constants remain unresolved.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from scipy.stats import t
from metaprior_sivar.protocol import (DIRECT, ProtocolManifest, check_values, decision_schedule,
                                      panel_gains, secondary_names, verify_purchases)
from metaprior_sivar.streams import Stream
from metaprior_sivar.metrics import holm, iut, joint_power, paired_bootstrap, student_limits

from .data_custodian import origin_ids


STRESSES = ("high_load", "fleet", "offload", "permuted")


def protocol_manifest(high_origins, *, synthetic=False, depths=()):
    """Fix the schedule from as-of loads, before buying the first archive."""
    origins = origin_ids("dev")
    high = tuple(high_origins)
    if high != tuple(o for o in origins if o in high):
        raise ValueError("unexpected EMS high-load dates")
    if synthetic:  # Explicit mini-manifest. Include all stress cells if possible.
        origins = (high or origins)[:1]
        high = high[:1]
    g1, curve = set(), set()
    for budget in (128, 256):
        for access in ("delayed", "H64"):
            methods = ("nominal", *DIRECT) + (("persistent",) if access == "H64" else ())
            g1.update(f"G1/{budget}/{access}/{m}" for m in methods)
            g1.update(f"G1/{budget}/clock/{access}/{m}" for m in (*methods, "batched"))
        if not synthetic:
            curve.update(f"horizon/{budget}/H{h}/{m}" for h in (1, 4, 16, 256)
                         for m in ("nominal", *DIRECT))
    g2 = ("cold", "cold_var_only", "random", "mean", "signed", "multitask",
          "one_shot", "duel96", "challenger")
    return ProtocolManifest(
        "ems", synthetic, origins, high, frozenset(g1), frozenset("G2/"+k for k in g2),
        frozenset(f"G3/{b}/{s}{suffix}" for b in (128, 256) for s in STRESSES
                  for suffix in ("", "/delay")),
        frozenset(f"{b}/primary/clock" for b in (128, 256)), frozenset(curve),
        tuple("secondary/"+k for k in (*secondary_names(depths), "all_patients")),
        tuple(decision_schedule("ems", synthetic, depths)), 16 if synthetic else 4096)


def required_margins(manifest):
    margins = {k: 18.75 if "/delayed/" in k else 15. for k in manifest.expected_g1_contrasts}
    margins.update({k: 3.75 if k.split("/")[-1] in
                    ("cold", "cold_var_only", "random", "mean", "signed") else 0.
                    for k in manifest.expected_g2_contrasts})
    margins.update(dict.fromkeys(manifest.expected_g3_contrasts, -30.))
    return margins


def expected_battery(manifest, replay):
    battery = {}
    for stress in STRESSES:
        ids = manifest.high_origins if stress == "high_load" else manifest.expected_origins
        battery[stress] = {"eligible": list(ids)}
        for budget in (128, 256):
            rng = Stream("p4v2", "ems", stress, replay, f"battery-{budget}").generator()
            battery[stress][str(budget)] = str(rng.choice(ids)) if ids else None
    return battery


def _verify_gains(row, actions):
    for label, pair in row["contrasts"].items():
        family, key = label.split("/", 1)
        law = "base"
        if family in ("G1", "horizon"):
            budget, access, method = key.split("/", 2)
            left = actions[budget+"/primary"+("/clock" if access == "clock" else "")]
            right = actions[budget+"/delayed/nominal" if method == "nominal" else key]
        elif family == "G3":
            budget, stress, *suffix = key.split("/")
            law = stress if stress in ("fleet", "offload") else "base"
            left, right = actions[f"G3/{budget}/{stress}"], 0
            if suffix:
                panels = row["panel_risks"][law]
                delay = panels["0"]["ordinary_delay"] - panels[str(left)]["ordinary_delay"]
                check_values(pair, (delay, delay), label)
                continue
        elif key == "challenger":
            left, right = actions["256/primary/nominee"], actions["random/nominee"]
        else:
            left = actions["256/primary"]
            right = actions["256/delayed/cold" if key == "cold" else key]
        check_values(pair, panel_gains(row["panel_risks"][law], left, right), label)


def validate_checkpoint(record, manifest, *, clock_caps=None):
    if (manifest is None or manifest.track != "ems"
            or manifest != protocol_manifest(manifest.high_origins, synthetic=manifest.synthetic,
                                              depths=manifest.depths)
            or record.get("synthetic") is not manifest.synthetic
            or record.get("protocol_sha256") != manifest.sha256
            or set(record.get("origins", {})) != set(manifest.expected_origins)
            or record.get("margins") != required_margins(manifest)
            or type(record.get("replay_id")) is not int):
        raise ValueError("incomplete EMS protocol, origins or margins")
    battery = expected_battery(manifest, record["replay_id"])
    if record.get("battery") != battery:
        raise ValueError("incomplete EMS stress battery")
    actions = verify_purchases(record, manifest, clock_caps=clock_caps)
    common = (manifest.expected_g1_contrasts | manifest.expected_g2_contrasts |
              manifest.horizons | set(manifest.secondary))
    for origin, row in record["origins"].items():
        stresses = {k for k in manifest.expected_g3_contrasts
                    if origin in battery[k.split("/")[2]]["eligible"]}
        if set(row.get("contrasts", {})) != common | stresses:
            raise ValueError(f"incomplete EMS comparison cells at {origin}")
        pairs = np.asarray(list(row["contrasts"].values()), dtype=float)
        if (pairs.shape != (len(common | stresses), 2) or not np.isfinite(pairs).all()
                or np.any(pairs[:, 0] > pairs[:, 1])):
            raise ValueError("invalid EMS paired gains")
        if (set(row.get("timeouts", {})) != manifest.expected_timeout_keys
                or any(type(v) is not bool for v in row["timeouts"].values())):
            raise ValueError("incomplete EMS timeout records")
        _verify_gains(row, actions[origin])
        hit = any(battery[k.split("/")[2]][k.split("/")[1]] == origin
                  and row["contrasts"][k][0] < -120 for k in stresses if not k.endswith("/delay"))
        if row.get("catastrophe") is not hit:
            raise ValueError("inconsistent EMS catastrophic event")


def _json(value):
    if isinstance(value, dict):
        return {k: _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _calendar(values, origins):
    """Weight origins equally even after deleting months of different sizes."""
    months = np.array([origin[:7] for origin in origins])
    blocks = {}
    for month in np.unique(months):
        keep = months == month
        blocks[str(month)] = dict(origins=int(keep.sum()), mean=values[:, keep].mean())
    deleted = {}
    for width in (1, 2):
        for start in range(1, 14 - width):
            group = [f"2023-{i:02d}" for i in range(start, start + width)]
            if not all(m in blocks for m in group):
                continue
            keep = ~np.isin(months, group)
            if keep.any():
                means = values[:, keep].mean(axis=1)
                deleted["+".join(group)] = dict(mean=means.mean(), lower=student_limits(means)[0])
    return dict(months=blocks, deleted=deleted)


def _frontier(summaries):
    """Separate finite advance horizons from delayed access, the infinite limit."""
    out = {}
    for b in (128, 256):
        table, cleared = {}, []
        for h in (1, 4, 16, 64, 256, "infinity"):
            tag = "delayed" if h == "infinity" else f"H{h}"
            family = "G1" if h in (64, "infinity") else "horizon"
            prefix = f"{family}/{b}/{tag}/"
            panel = {k: v for k,v in summaries.items() if k.startswith(prefix)}
            if not panel or any("lower" not in v for v in panel.values()):
                continue
            worst = min(panel, key=lambda k: panel[k]["g_minus"])
            lower = float(np.min([v["lower"] for v in panel.values()]))
            table[str(h)] = dict(smallest_mean=panel[worst]["g_minus"],
                                 comparator=worst.split("/")[-1], lower=lower)
            cleared.append((h, lower > 15))
        if len(cleared) == 6:
            suffix = next((h for j,(h,_) in enumerate(cleared)
                           if all(ok for _, ok in cleared[j:])), None)
            out[str(b)] = dict(horizons=table, first_sustained_clearance=suffix,
                failed_or_unresolved=[h for h,ok in cleared if not ok],
                recrossings=[h for j,(h,ok) in enumerate(cleared) if j and not ok
                             and cleared[j-1][1]])
    return out


def summarize(records, *, futility: bool, manifest=None, clock_caps=None):
    """Reduce complete checkpoints from the single planned look or final dev run.

    A false stop at 16 only allows development to continue. A false stop at
    80 is conditional on the registered contrasts supplied by the runner.
    Neither decision evaluates confirmation or opens a data seal.
    """
    n = 16 if futility else 80
    # Validate each full purchase before retaining only the inference inputs.
    reduced = []
    for record in records:
        validate_checkpoint(record, manifest, clock_caps=clock_caps)
        reduced.append(dict(replay_id=record["replay_id"], origins={
            o: {k: row[k] for k in ("contrasts", "timeouts", "catastrophe")}
            for o, row in record["origins"].items()}))
    records = sorted(reduced, key=lambda row: row["replay_id"])
    if [r["replay_id"] for r in records] != list(range(n)):
        raise ValueError(f"expected each of the {n} development replays exactly once")
    margins = required_margins(manifest)
    required = sorted(k for k in margins if not futility or k.startswith("G1/"))
    if not required:
        raise ValueError("missing required contrasts")
    samples = defaultdict(lambda: defaultdict(list))
    timeouts = defaultdict(list)
    events = 0
    for record in records:
        hit = False
        for origin, row in record["origins"].items():
            for name, pair in row["contrasts"].items():
                if not futility or name in required:
                    samples[name][origin].append(pair)
            if not futility:
                hit |= bool(row["catastrophe"])
                for name, flag in row["timeouts"].items():
                    timeouts[name].append(bool(flag))
        events += int(hit)

    summaries, means, reasons, unresolved = {}, {}, [], []
    ordinary_breaches = []
    for name in sorted(set(samples) | set(required)):
        cells = samples[name]
        if not cells or any(len(v) != n for v in cells.values()):
            summaries[name] = dict(status="missing or inconsistent origin subset")
            if name in margins:
                unresolved.append(name)
            continue
        keys = sorted(cells)
        paired = np.asarray([cells[o] for o in keys], dtype=float)
        if paired.shape != (len(keys), n, 2) or not np.isfinite(paired).all():
            raise ValueError(f"invalid gain pair for {name}")
        minus, ordinary = paired.T
        x = means[name] = minus.mean(axis=1)
        lower, upper = student_limits(x, alpha=.01 if futility else .025)
        item = summaries[name] = dict(origins=len(keys), margin=margins.get(name),
                                      g_minus=x.mean(), g_ord=ordinary.mean(),
                                      sd=x.std(ddof=1), upper=upper)
        if not np.isfinite(upper) and name in margins:
            unresolved.append(name)
        if futility:
            if upper < margins[name]:
                reasons.append(f"99% upper limit below margin for {name}")
            continue
        centered = x - x.mean()
        skew = (centered ** 3).mean() / np.mean(centered**2)**1.5 if np.ptp(x) else None
        item.update(lower=lower, skew=skew, worst_harm=-minus.min(),
                    worst_ordinary_harm=-ordinary.min(), calendar=_calendar(minus, keys))
        if name.startswith("G3/") and not name.endswith("/delay") and -ordinary.min() > 120:
            ordinary_breaches.append(name)

    out = dict(stage="futility16" if futility else "dev80", replays=n,
               contrasts=summaries, unresolved=unresolved, reasons=reasons)
    if futility:
        # No early success, no G2/G3 looks and no futility inference from a constant.
        return _json(dict(out, stop=bool(reasons)))

    out["advance_frontier"] = _frontier(summaries)
    secondary = sorted(k for k in means if k.startswith("secondary/"))
    if secondary:
        # Preserve unresolved cells in the family with p=1.
        p = [t.sf(x.mean()*np.sqrt(n)/x.std(ddof=1), n-1) if np.ptp(x) else 1.
             for x in (means[k] for k in secondary)]
        for name, adjusted in zip(secondary, holm(p)):
            summaries[name]["holm_p"] = adjusted
    rates = {name: np.mean(flags) for name, flags in timeouts.items()}
    out.update(timeout_rates=rates, catastrophic_replays=events,
               ordinary_panel_breaches=ordinary_breaches,
               zero_event_upper=1 - .025 ** (1/n) if events == 0 else None,
               zero_event_pass_probability={str(p): (1-p)**n for p in (0., .001, .005, .01, .025, .05)})
    if any(rate > .01 for rate in rates.values()):
        reasons.append("primary timed cell above 1% timeouts")
    if events or ordinary_breaches:
        reasons.append("catastrophic harm veto")
    if unresolved:
        reasons.append("incomplete or constant required contrasts")

    observed = [k for k in required if k in means]
    student_pass = bootstrap_pass = False
    power = None
    if observed:
        matrix = np.column_stack([means[k] for k in observed])
        target = np.asarray([margins[k] for k in observed])
        low = np.quantile(paired_bootstrap(matrix, seed=104), .025, axis=0)
        for k, limit in zip(observed, low):
            summaries[k]["bootstrap_lower"] = limit
        if not unresolved:
            student_pass = iut(matrix, target)
            bootstrap_pass = bool(np.all(low > target))
            power = joint_power(matrix, target, seed=105)
            if not student_pass:
                reasons.append("required Student conjunction failed")
            if student_pass != bootstrap_pass:
                reasons.append("bootstrap sensitivity changed the conclusion")
            if power < .80:
                reasons.append("projected continuous joint power below 80%")
    out.update(student_iut=student_pass, bootstrap_iut=bootstrap_pass,
               continuous_joint_power=power, stop=bool(reasons))
    return _json(out)
