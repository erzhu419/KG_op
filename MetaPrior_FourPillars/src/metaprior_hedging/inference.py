"""Final development look on 80 paired, origin-averaged financial replays."""
from __future__ import annotations

from datetime import date
from types import MappingProxyType

import numpy as np
from scipy.stats import t

from metaprior_sivar.metrics import holm, joint_power, paired_bootstrap, student_limits
from metaprior_sivar.phase0 import _summarize
from metaprior_sivar.protocol import (DIRECT, HEDGING_TIMED_EXTRA, ProtocolManifest, SECONDARY,
                                      check_values, decision_schedule, panel_gains, secondary_names,
                                      verify_purchases)
from metaprior_sivar.streams import Stream
from .planning import ARCHIVE, BUDGETS, HORIZONS, H0


G2_MARGINS = MappingProxyType(dict(cold=1.25, cold_var_only=1.25, mean=1.25,
                                   random=1.25, signed=1.25, multitask=0., one_shot=0.,
                                   duel96=0., challenger=0.))


def _required_cells():
    gates, curve = set(), set()
    for h in HORIZONS:
        methods = ("nominal", *DIRECT) + (("persistent",) if h == H0 else ())
        access = "delayed" if h == np.inf else f"advance_H{h}"
        for budget in BUDGETS:
            curve.update(f"H{h}/{budget}/{m}" for m in methods)
            if h in (H0, 64, np.inf):
                gates.update(f"{access}/{budget}/{m}" for m in methods)
                gates.update(f"timed_{access}/{budget}/{m}" for m in (*methods, *HEDGING_TIMED_EXTRA))
    return frozenset(gates), frozenset(curve)


G1, CURVE = _required_cells()
G2 = frozenset(G2_MARGINS).union(SECONDARY)
G3 = frozenset(f"{b}/{s}" for b in BUDGETS for s in ("high_vol", "double_cost", "maint_25", "permuted"))


def protocol_manifest(origins, high_origins, *, synthetic=False, depths=()):
    """Real dates come exclusively from custodian sessions 1, 61, 121 and 181."""
    ids, high = tuple(origins), tuple(high_origins)
    if synthetic:
        # First eligible high-volatility date on the seeded weekday fixture.
        if ids != ("2011-06-20",) or high != ids:
            raise ValueError("invalid synthetic mini-manifest")
    elif ([date.fromisoformat(o).year for o in ids] !=
          [y for y in range(2011, 2018) for _ in range(4)]):
        raise ValueError("expected 28 development origins")
    if ids != tuple(sorted(set(ids))) or high != tuple(o for o in ids if o in high):
        raise ValueError("invalid development calendar or stress subset")
    return ProtocolManifest("hedging", synthetic, ids, high, G1, frozenset(G2_MARGINS),
                            G3, frozenset(map(str, BUDGETS)), CURVE, secondary_names(depths),
                            tuple(decision_schedule("hedging", synthetic, depths)),
                            16 if synthetic else 4096)


def _finite_pair(pair):
    return (isinstance(pair, (list, tuple)) and len(pair) == 2
            and all(type(v) in (float, int) and np.isfinite(v) for v in pair))


def _verify_gains(row, actions):
    base = row["panel_risks"]["base"]
    for key, pair in row["g1"].items():
        access, budget, _ = key.split("/")
        buyer = ("timed_" if access.startswith("timed_") else "") + "primary/" + budget
        check_values(pair, panel_gains(base, actions[buyer], actions[key]), key)
    for key, pair in row["g2"].items():
        if key == "challenger":
            left, right = "primary/256/nominee", "random/nominee"
        else:
            left, right = "primary/256", "delayed/256/cold" if key == "cold" else key
        check_values(pair, panel_gains(base, actions[left], actions[right]), key)
    for key, pair in row["horizon"].items():
        horizon, budget, method = key.split("/")
        access = "delayed" if horizon == "Hinf" else "advance_"+horizon
        left, right = actions["primary/"+budget], actions[f"{access}/{budget}/{method}"]
        check_values(pair, panel_gains(base, left, right), key)
        check_values(row["horizon_risks"][key],
                     (base[str(left)]["within"], base[str(right)]["within"]), key)
    for key, cell in row["g3"].items():
        _, stress = key.split("/")
        law = stress if stress in ("double_cost", "maint_25") else "base"
        panel = row["panel_risks"][law]
        idx = actions["G3/"+key]
        if type(cell.get("policy_idx")) is not int or cell["policy_idx"] != idx:
            raise ValueError("invalid G3 decision")
        minus, ordinary = panel_gains(panel, idx, 0)
        net = panel["0"]["mean_pnl_bp"] - panel[str(idx)]["mean_pnl_bp"]
        check_values((cell["harm_bp"], cell["ordinary_harm_bp"], cell["net_return_harm_bp"]),
                     (-minus, -ordinary, net), key)


def validate_checkpoint(result, manifest):
    """Rebuild every portfolio mean from the scheduled cells before discarding ledgers."""
    if (manifest is None or manifest.track != "hedging"
            or manifest != protocol_manifest(manifest.expected_origins, manifest.high_origins,
                                              synthetic=manifest.synthetic, depths=manifest.depths)
            or result.get("synthetic") is not manifest.synthetic
            or result.get("protocol_sha256") != manifest.sha256
            or set(result.get("origins", {})) != set(manifest.expected_origins)
            or type(result.get("replay_id")) is not int):
        raise ValueError("Incomplete hedging protocol or origin schedule")
    battery = {}
    for key in manifest.expected_g3_contrasts:
        budget, stress = key.split("/")
        ids = manifest.high_origins if stress == "high_vol" else manifest.expected_origins
        rng = Stream("p4v2", "hedging", stress, result["replay_id"], f"battery-{budget}").generator()
        battery[key] = dict(eligible=list(ids), drawn_origin=str(rng.choice(ids)) if ids else None)
    if result.get("battery") != battery:
        raise ValueError("Incomplete hedging stress battery")
    actions = verify_purchases(result, manifest)
    families = dict(g1=manifest.expected_g1_contrasts,
                    g2=manifest.expected_g2_contrasts.union(manifest.secondary),
                    horizon=manifest.horizons, horizon_risks=manifest.horizons)
    for origin, row in result["origins"].items():
        for family, keys in families.items():
            if set(row.get(family, {})) != keys:
                raise ValueError(f"Incomplete {family} at {origin}")
            if any(not _finite_pair(pair) or (family != "horizon_risks" and pair[0] > pair[1])
                   for pair in row[family].values()):
                raise ValueError(f"Invalid {family} pair at {origin}")
        if (set(row.get("timeouts", {})) != manifest.expected_timeout_keys
                or any(type(flag) is not bool for flag in row["timeouts"].values())):
            raise ValueError("Incomplete timeout records")
        expected = {key for key, draw in battery.items() if origin in draw["eligible"]}
        if set(row.get("g3", {})) != expected:
            raise ValueError("Incomplete G3 contrasts")
        for key, cell in row["g3"].items():
            for field in ("harm_bp", "ordinary_harm_bp", "net_return_harm_bp"):
                if type(cell.get(field)) not in (int, float) or not np.isfinite(cell[field]):
                    raise ValueError("Invalid stress harm")
            hit = battery[key]["drawn_origin"] == origin and cell["harm_bp"] > 50
            if cell.get("catastrophe") is not hit:
                raise ValueError("Invalid G3 event")
        _verify_gains(row, actions[origin])
    reduced = dict(origins={o: result["origins"][o] for o in manifest.expected_origins},
                   battery=battery)
    _summarize(reduced)
    reduced.pop("origins")
    for key, value in reduced.items():
        if result.get(key) != value:
            raise ValueError(f"Incomplete or inconsistent {key}")
    return reduced


def validated_portfolios(records, manifest, n):
    portfolios = []
    for i, result in enumerate(records):
        if result.get("replay_id") != i:
            raise ValueError("Expected each replay exactly once in order")
        portfolios.append(validate_checkpoint(result, manifest))
    if len(portfolios) != n:
        raise ValueError(f"Expected {n} complete replays")
    return portfolios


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
            for key in sorted(CURVE):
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


def summarize(records, *, manifest=None):
    """Summarize validated checkpoints. No development outcome opens confirmation."""
    n = 80
    records = validated_portfolios(records, manifest, n)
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
    for key in sorted(manifest.expected_g1_contrasts):
        x = np.array([r["g1_gains_bp"][key] for r in records])
        margin = 6.25 if "delayed" in key.split("/")[0] else 5.
        g1[key] = contrast("G1/"+key, x, margin)
        g1[key]["ordinary_bp"] = float(np.mean([r["g1_ordinary_bp"][key] for r in records]))
    p = []
    for key in (*G2_MARGINS, *manifest.secondary):
        x = np.array([r["g2_gains_bp"][key] for r in records])
        if key in G2_MARGINS:
            g2[key] = contrast("G2/"+key, x, G2_MARGINS[key])
        else:
            g2[key] = _limit(x, 0.)
            if years:
                g2[key]["calendar"] = _calendar(records, years, "G2/"+key, x, False)
            p.append(t.sf(x.mean()*np.sqrt(n)/x.std(ddof=1), n-1) if np.ptp(x) else 1.)
        g2[key]["ordinary_bp"] = float(np.mean([r["g2_ordinary_bp"][key] for r in records]))
    for key, adjusted in zip(manifest.secondary, holm(p)):
        g2[key]["holm_p"] = float(adjusted)

    breaches = []
    for key in sorted(manifest.expected_g3_contrasts):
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
