"""Final development look on 80 paired, origin-averaged financial replays."""
from __future__ import annotations

import numpy as np
from scipy.stats import t

from metaprior_sivar.metrics import holm, joint_power, paired_bootstrap, student_limits
from .planning import ARCHIVE, BUDGETS, HORIZONS


G2_MARGINS = dict(cold=1.25, mean=1.25, random=1.25, signed=1.25,
                  multitask=0., one_shot=0., duel96=0., challenger=0.)
SECONDARY = ("mean_score", "unnormalized", "log_variance")


def _limit(x, margin, *, upper=False):
    """A sample constant alone cannot establish structural determinism."""
    lower, higher = student_limits(x)
    bound = higher if upper else lower
    mean = x.mean()
    sd = x.std()
    return dict(mean_bp=float(mean), margin_bp=margin,
                bound_bp=float(bound) if np.isfinite(bound) else None,
                sd_bp=float(x.std(ddof=1)),
                skew=float(np.mean(((x - mean) / sd)**3)) if np.ptp(x) and sd else None)


def _calendar(records, years, label, x, upper):
    """Delete calendar blocks within each replay, keeping equal origin weights."""
    pairs = np.asarray([[r["calendar"][year].get(label, (0., 0)) for year in years]
                        for r in records], dtype=float)
    if pairs.shape != (len(records), len(years), 2) or not np.isfinite(pairs).all():
        raise ValueError(f"Invalid annual sums or counts for {label}")
    sums, counts = pairs[:, :, 0], pairs[:, :, 1]
    count = counts[0]
    if (np.any(counts != count) or np.any(count < 0) or np.any(count != np.floor(count))
            or np.any(sums[:, count == 0]) or not count.sum()
            or not np.allclose(sums.sum(axis=1) / count.sum(), x, rtol=1e-10, atol=1e-10)):
        raise ValueError(f"Annual cells disagree with fixed-origin means for {label}")

    # High volatility can be absent in a year, or confined to one deleted block.
    annual, deleted = {}, {}
    for i, year in enumerate(years):
        annual[year] = dict(origins=int(count[i]),
                            mean_bp=float(sums[:, i].mean() / count[i]) if count[i] else None)
        for width in (1, 2):
            block = years[i:i + width]
            if len(block) < width or int(block[-1]) - int(year) != width - 1:
                continue
            remaining = int(count.sum() - count[i:i + width].sum())
            item = deleted["+".join(block)] = dict(origins=remaining, mean_bp=None, bound_bp=None)
            if remaining:
                keep = np.ones(len(years), dtype=bool)
                keep[i:i + width] = False
                means = sums[:, keep].sum(axis=1) / remaining
                lower, higher = student_limits(means)
                bound = higher if upper else lower
                item.update(mean_bp=float(means.mean()),
                            bound_bp=float(bound) if np.isfinite(bound) else None)
    return dict(years=annual, deleted=deleted)


def _frontier(records):
    """Advance uses a 5 bp margin even in the infinite-horizon limit.

    The actual delayed-access G1 test separately charges 5 bp per four uses.
    """
    out = {}
    for budget in BUDGETS:
        table, cleared = {}, []
        for horizon in HORIZONS:
            h = horizon if np.isfinite(horizon) else "inf"
            prefix = f"H{h}/{budget}/"
            cells = {}
            for key in sorted(records[0]["horizon_gains_bp"]):
                if key.startswith(prefix):
                    x = np.array([r["horizon_gains_bp"][key] for r in records])
                    archive, direct = np.mean([r["horizon_risks_bp"][key] for r in records], axis=0)
                    cells[key.removeprefix(prefix)] = dict(
                        **_limit(x, 5.), archive_risk_bp=float(archive), direct_risk_bp=float(direct))
            if not cells:
                raise ValueError(f"Missing horizon {prefix}")
            best = min(cells, key=lambda k: cells[k]["mean_bp"])
            mean = cells[best]["mean_bp"]
            bounds = [item["bound_bp"] for item in cells.values()]
            lower = None if None in bounds else min(bounds)
            table[str(h)] = dict(comparator=best, smallest_mean_bp=mean, lower_bp=lower,
                                 methods=cells)
            if h != "inf":
                table[str(h)].update(
                    price_ceiling_bp_per_call=h * mean / ARCHIVE,
                    lower_ceiling_bp_per_call=None if lower is None else h * lower / ARCHIVE)
            cleared.append((h, lower is not None and lower > 5.))
        first = next((h for i, (h, _) in enumerate(cleared)
                      if all(ok for _, ok in cleared[i:])), None)
        losses = [h for h, _ in cleared if table[str(h)]["smallest_mean_bp"] < 0]
        out[str(budget)] = dict(
            horizons=table, first_sustained_clearance=first,
            last_observed_loss=losses[-1] if losses else None,
            failed_or_unresolved=[h for h, ok in cleared if not ok],
            recrossings=[h for i, (h, ok) in enumerate(cleared)
                         if i and not ok and cleared[i-1][1]])
    return out


def summarize(records):
    """Summarize validated checkpoints. No development outcome opens confirmation."""
    n = len(records)
    if n != 80:
        raise ValueError("Final development analysis requires 80 complete replays")
    required, unresolved, reasons = [], [], []
    years = sorted(records[0].get("calendar", {}))
    if (any(sorted(r.get("calendar", {})) != years for r in records)
            or not set(years).issubset(str(y) for y in range(2011, 2018))):
        raise ValueError("Expected the same development years in every replay")

    def contrast(label, x, margin, *, upper=False):
        item = _limit(x, margin, upper=upper)
        if years:
            item["calendar"] = _calendar(records, years, label, x, upper)
        if item["bound_bp"] is None:
            unresolved.append(label)
        # Use a common greater-is-better sign only inside the joint tests.
        sign = -1 if upper else 1
        required.append((x*sign, margin*sign, sign, item))
        return item

    g1, g2, g3 = {}, {}, {}
    for key in sorted(records[0]["g1_gains_bp"]):
        x = np.array([r["g1_gains_bp"][key] for r in records])
        margin = 6.25 if "delayed" in key.split("/")[0] else 5.
        g1[key] = contrast("G1/"+key, x, margin)
        g1[key]["ordinary_bp"] = float(np.mean([r["g1_ordinary_bp"][key] for r in records]))
    p = []
    for key in (*G2_MARGINS, *SECONDARY):
        x = np.array([r["g2_gains_bp"][key] for r in records])
        if key in G2_MARGINS:
            g2[key] = contrast("G2/"+key, x, G2_MARGINS[key])
        else:
            g2[key] = _limit(x, 0.)
            if years:
                g2[key]["calendar"] = _calendar(records, years, "G2/"+key, x, False)
            p.append(t.sf(x.mean()*np.sqrt(n)/x.std(ddof=1), n-1) if np.ptp(x) else 1.)
        g2[key]["ordinary_bp"] = float(np.mean([r["g2_ordinary_bp"][key] for r in records]))
    for key, adjusted in zip(SECONDARY, holm(p)):
        g2[key]["holm_p"] = float(adjusted)

    breaches = []
    for key in sorted(records[0]["g3"]):
        cells = [r["g3"][key] for r in records]
        count = cells[0]["origins"]
        if any(c["origins"] != count for c in cells):
            raise ValueError(f"Stress origin count changed for {key}")
        g3[key] = dict(origins=count, catastrophic_replays=sum(c["catastrophe"] for c in cells))
        if not count:
            unresolved.append("G3/"+key)
            g3[key]["status"] = "empty stress stratum"
            continue
        for field in ("harm_bp", "net_return_harm_bp"):
            x = np.array([c[field] for c in cells])
            g3[key][field] = contrast(f"G3/{key}/{field}", x, 10., upper=True)
        for field in ("worst_harm_bp", "worst_ordinary_harm_bp"):
            g3[key][field] = max(c[field] for c in cells)
        if g3[key]["worst_ordinary_harm_bp"] > 50:
            breaches.append(key)
    events = sum(any(c["catastrophe"] for c in r["g3"].values()) for r in records)
    rates = {str(b): float(np.mean([r["timeouts"][str(b)] for r in records])) for b in BUDGETS}
    if events or breaches:
        reasons.append("catastrophic harm veto")
    if any(rate > .01 for rate in rates.values()):
        reasons.append("primary timed cell above 1% timeouts")

    # Resample whole paired portfolios using identical indices across all gates.
    matrix = np.column_stack([x for x, _, _, _ in required])
    margins = np.array([m for _, m, _, _ in required])
    low = np.quantile(paired_bootstrap(matrix, seed=204), .025, axis=0)
    for limit, (_, _, sign, item) in zip(low, required):
        item["bootstrap_bound_bp"] = float(sign*limit)
    power = None
    student_pass = bootstrap_pass = False
    if unresolved:
        reasons.append("incomplete or constant required contrasts")
    else:
        student_pass = all(sign*item["bound_bp"] > m for _, m, sign, item in required)
        bootstrap_pass = bool(np.all(low > margins))
        power = joint_power(matrix, margins, seed=205)
        if not student_pass:
            reasons.append("required Student conjunction failed")
        if student_pass != bootstrap_pass:
            reasons.append("bootstrap sensitivity changed the conclusion")
        if power < .80:
            reasons.append("projected continuous joint power below 80%")
    return dict(
        replays=n, lower_97_5=g1, g2=g2, g3=g3, advance_frontier=_frontier(records),
        timeout_rates=rates, catastrophic_replays=events, ordinary_panel_breaches=breaches,
        zero_event_upper=1-.025**(1/n) if events == 0 else None,
        zero_event_pass_probability={str(q): (1-q)**n for q in (0., .001, .005, .01, .025, .05)},
        unresolved=unresolved, student_iut=student_pass, bootstrap_iut=bootstrap_pass,
        continuous_joint_power=power, reasons=reasons, stop=bool(reasons), confirmation="sealed")
